"""Committed refresh and indexed selection/visibility on real Qt widgets."""
import os
import pytest

if os.environ.get("ANYFEM_RUN_QT_TESTS") != "1":
    pytest.skip("set ANYFEM_RUN_QT_TESTS=1", allow_module_level=True)
pytest.importorskip("PySide6")
from PySide6.QtCore import Qt, QItemSelectionModel
from anyfem import commands as cmd
from anyfem.model.records import JobRecord, MeshRecord
from test_qt_geometry_actions import qapp, window, geometry


def selected_refs(tree):
    return [index.data(Qt.UserRole) for index in tree.selectionModel().selectedRows()
            if hasattr(index.data(Qt.UserRole), "kind")]


def test_command_refreshes_once_at_committed_revision(window, qapp, monkeypatch):
    calls=[]
    badges=[]
    sync_group=window.tree._sync_group
    def record_group(label, rows):
        if label in {"Jobs", "Results", "Meshes"}:
            badges.append(label)
        return sync_group(label, rows)
    monkeypatch.setattr(window.tree, "_sync_group", record_group)
    original=window.tree.refresh
    def refresh():
        calls.append(window.session.revision.sequence)
        original()
    monkeypatch.setattr(window.tree,"refresh",refresh)
    sequence=window.session.revision.sequence
    identifier=window.run(cmd.AddPoint(4,5))
    assert calls == [sequence+1]
    assert sorted(badges) == ["Jobs", "Meshes", "Results"]
    assert identifier in window.tree._rows["Points"]
    assert window._actions["Undo"].isEnabled()
    qapp.processEvents()
    assert calls == [sequence+1]
    window.undo()
    assert identifier not in window.tree._rows["Points"]
    window.redo()
    assert identifier in window.tree._rows["Points"]
    qapp.processEvents()
    assert calls == [sequence+1,sequence+2,sequence+3]


def test_failed_transaction_keeps_tree_and_recovers_queued_refresh(window,qapp,monkeypatch):
    identifier=window.run(cmd.AddPoint(1,2))
    revision=window.session.revision
    calls=[];original=window.tree.refresh
    def refresh():
        calls.append(window.session.revision.id);original()
    monkeypatch.setattr(window.tree,"refresh",refresh)
    # A stale UI refresh token must never authorize displaying trial state.
    window._last_refreshed_revision=None
    with pytest.raises(RuntimeError,match="refused"):
        with window.session.transaction("refused"):
            extra=window.commands.run(cmd.AddPoint(8,9))
            assert extra not in window.tree._rows["Points"]
            raise RuntimeError("refused")
    assert window.session.revision is revision
    assert identifier in window.tree._rows["Points"]
    assert extra not in window.tree._rows["Points"]
    qapp.processEvents()
    assert calls == [revision.id]
    assert extra not in window.tree._rows["Points"]


def test_bare_stack_still_refreshes_synchronously(window):
    identifier=window.commands.run(cmd.AddPoint(2,3))
    assert identifier in window.tree._rows["Points"]


def test_badge_updates_do_not_traverse_geometry_and_expose_stale(window,monkeypatch):
    tree=window.tree
    current=window.session.revision.model_hash
    window.project.jobs["j"]=JobRecord("",id="j",name="Finished",model_hash=current,result_artifact_id="r")
    window.project.mesh_records["m"]=MeshRecord("Mesh",current,"input","mesh",id="m")
    checked = []
    def is_stale(job):
        checked.append(job.id)
        return job.model_hash != window.session.revision.model_hash
    monkeypatch.setattr(window, "_job_is_stale", is_stale)
    tree.refresh()
    assert checked == ["j"]
    checked.clear()
    def forbidden(*args,**kwargs):raise AssertionError("geometry traversal")
    monkeypatch.setattr(tree,"refresh",forbidden)
    monkeypatch.setattr(tree,"generated_entity_owners",forbidden)
    tree.refresh_job_states();tree.refresh_mesh_states()
    assert checked == ["j"]
    assert tree._rows["Jobs"]["j"][1].text()=="queued"
    assert tree._rows["Results"]["r"][1].text()==""
    assert tree._rows["Meshes"]["m"][1].text()=="completed"
    window.project.jobs["j"].model_hash="old"
    window.project.mesh_records["m"].source_model_hash="old"
    tree.refresh_job_states();tree.refresh_mesh_states()
    assert "stale" in tree._rows["Jobs"]["j"][1].text()
    assert tree._rows["Results"]["r"][1].text()=="stale"
    assert "stale" in tree._rows["Meshes"]["m"][1].text()


def test_definition_and_copied_series_keep_child_ids_order_and_limit(window, monkeypatch):
    from anyfem.ui.qt import tree as tree_module

    monkeypatch.setattr(tree_module, "LOAD_CASE_CHILD_LIMIT", 2)
    project = window.project
    project.load_case("Source")
    definition = project.add_load_series("Record", (0., 1., 2.))
    copied = project.add_load_case_series("Copy", (0., 1., 2.), template="Source")
    window.tree.refresh()
    rows = window.tree._rows["Load cases"]
    for key, cases, label in ((definition.id, project.series_children("Record"), "steps"),
                              ("series:Copy", copied, "cases")):
        item, status = rows[key]
        assert status.text() == f"series, 3 {label}"
        assert item.rowCount() == 3
        assert [item.child(i).data(Qt.UserRole) for i in range(2)] == [
            ("load_cases", case.id) for case in cases[:2]
        ]
        assert item.child(2).text() == "... 1 more"
        assert item.child(2).data(Qt.UserRole) is None
        assert not any(case.id in rows for case in cases)


def test_picking_a_set_and_one_member_prioritizes_the_direct_pick(window):
    _, (point, edge, _) = geometry(window)
    region = window.geometry_actions.new_set((point, edge), "Pair")
    tree = window.tree
    row = tree._rows["Sets"][region.id][0]
    tree.selectionModel().select(row.index(), QItemSelectionModel.ClearAndSelect | QItemSelectionModel.Rows)
    tree.selectionModel().select(row.child(1).index(), QItemSelectionModel.Select | QItemSelectionModel.Rows)
    assert window.selection.ordered_items == (edge, point)
    assert window.viewport._collection_refs == {edge, point}


def test_index_selects_all_duplicates_and_survives_search_and_rebuild(window):
    vertices,refs=geometry(window)
    point=refs[0]
    region=window.geometry_actions.new_set((point,),"Repeated point")
    tree=window.tree
    window.selection.set_mode("vertex");window.selection.select(point)
    assert selected_refs(tree).count(point)==2
    ordered=window.selection.ordered_items
    tree.search("99999999")
    assert not selected_refs(tree)
    assert window.selection.ordered_items==ordered
    tree.search("")
    assert selected_refs(tree).count(point)==2
    record=tree._rows["Sets"][region.id][0]
    tree._refreshing=True
    tree.selectionModel().select(record.index(),QItemSelectionModel.Select|QItemSelectionModel.Rows)
    tree._refreshing=False
    tree.sync_from_selection()
    assert tree.selectionModel().isSelected(record.index())
    window.selection.clear()
    assert not selected_refs(tree)
    # An external selection clear deliberately dismisses collection highlights.
    assert not tree.selectionModel().isSelected(record.index())
    window._delete_tree_items((f"region:{region.id}",))
    window.selection.select(point)
    assert selected_refs(tree).count(point)==1


def test_unchanged_selection_and_visibility_emit_no_model_changes(window,monkeypatch):
    vertices,refs=geometry(window)
    point=refs[0]
    region=window.geometry_actions.new_set((point,refs[1]),"Mixed")
    tree=window.tree
    window.selection.set_mode("vertex");window.selection.select(point)
    selected=[];changed=[]
    tree.selectionModel().selectionChanged.connect(lambda *args:selected.append(args))
    tree._model.dataChanged.connect(lambda *args:changed.append(args))
    tree.sync_from_selection();tree.refresh_visibility()
    assert not selected and not changed
    window.viewport.visibility.set_hidden((point,))
    tree.refresh_visibility()
    assert all(item.toolTip()=="Hidden in viewport" for item in tree._ref_rows[point])
    assert tree._rows["Sets"][region.id][0].toolTip()=="Partly hidden in viewport"
    changed.clear()
    tree.refresh_visibility()
    assert not changed
    tree.refresh()
    assert all(item.toolTip()=="Hidden in viewport" for item in tree._ref_rows[point])
    window.viewport.visibility.set_hidden((point,),False)
    tree.refresh_visibility()
    assert all(not item.toolTip() for item in tree._ref_rows[point])
    assert not tree._rows["Sets"][region.id][0].toolTip()


def test_exposed_feature_duplicates_and_project_replacement(window):
    feature=window.run(cmd.AddFeature("generator.plate",parameters={"length":2,"width":1}))
    tree=window.tree
    point=next(ref for ref,owner in tree.generated_entity_owners().items()
               if owner==feature.feature_id and ref.kind=="vertex")
    window.geometry_actions.new_set((point,),"Generated point")
    window.selection.set_mode("vertex");window.selection.select(point)
    assert selected_refs(tree).count(point)==1
    tree.toggle_feature_topology((feature.feature_id,))
    assert selected_refs(tree).count(point)==2
    tree.toggle_feature_topology((feature.feature_id,))
    assert selected_refs(tree).count(point)==1
    from anyfem import Project
    window._set_project(Project("Replacement"))
    assert not tree._ref_rows
    identifier=window.run(cmd.AddPoint(9,8))
    replacement=window.project.geometry.entity_ref("vertex",identifier)
    window.selection.select(replacement)
    assert selected_refs(tree)==[replacement]


def test_refresh_keeps_unchanged_children_and_updates_same_size_set(window, monkeypatch):
    from anyfem.ui.qt import tree as tree_module

    _, (point, edge, face) = geometry(window)
    region = window.geometry_actions.new_set((point, face), "Pair")
    window.run(cmd.AddWetSurface(face, name="Hull"))
    window.run(cmd.AddLoadSeries("History", times=(0., 1.)))
    tree = window.tree
    row = tree._rows["Sets"][region.id][0]
    child = row.child(0)
    changes = []
    tree._model.rowsInserted.connect(lambda *_: changes.append("insert"))
    tree._model.rowsRemoved.connect(lambda *_: changes.append("remove"))
    resolve = tree_module.set_geometry_references
    resolutions = []

    def record(project, identifier):
        resolutions.append(identifier)
        return resolve(project, identifier)

    monkeypatch.setattr(tree_module, "set_geometry_references", record)
    tree.refresh()
    assert not changes and row.child(0) is child
    assert resolutions == [region.id]
    window.viewport.visibility.set_hidden((point,))
    tree.refresh_visibility()
    assert row.toolTip() == "Partly hidden in viewport"
    window.run(cmd.EditGeometrySet(region.id, references=(edge, face)))
    assert row.child(0).data(Qt.UserRole) == edge
    assert not row.toolTip()
    window.undo()
    assert row.child(0).data(Qt.UserRole) == point
    assert row.toolTip() == "Partly hidden in viewport"


def test_refresh_indexes_attributes_from_rows_without_searching_by_id(window, monkeypatch):
    from anyfem.model.attributes import Support

    _, (point, edge, _) = geometry(window)
    support = window.run(cmd.AddSupport(Support("Rest", edge, {"ux": 0.})))
    window.run(cmd.AddPointLoad(point, force=(0, 0, 12)))
    tree = window.tree
    window.viewport.visibility.set_hidden((point, edge))
    with monkeypatch.context() as patch:
        patch.setattr(cmd, "_attribute_container", lambda *_: pytest.fail("repeated project search"))
        tree.refresh()
    assert tree._rows["Supports"][support.id][0].toolTip() == "Hidden in viewport"
    assert next(iter(tree._rows["Loads"].values()))[0].toolTip() == "Hidden in viewport"
    assert tree.collection_references(("supports", support.id)) == (edge,)


def test_bulk_selection_groups_adjacent_rows_only_within_each_parent(window):
    ids = window.run_many([cmd.AddPoint(i, 0) for i in range(8)])
    points = tuple(window.project.geometry.entity_ref("vertex", i) for i in ids)
    window.geometry_actions.new_set(points, "All points")
    tree = window.tree
    window.selection.set_mode("vertex")
    window.selection.restore(reversed(points))
    assert window.selection.ordered_items == points[::-1]
    assert len(tree.selectionModel().selection()) == 2  # point branch and set
    assert selected_refs(tree) == list(points) * 2
    window.selection.apply(points[2:5], "remove")
    assert selected_refs(tree) == list(points[:2] + points[5:]) * 2
    window.selection.clear()
    assert not tree.selectionModel().hasSelection()
    window._actions["Select all"].trigger()
    assert window.selection.ordered_items == points
    assert selected_refs(tree) == list(points) * 2
