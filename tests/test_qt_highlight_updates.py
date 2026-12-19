"""One final Qt highlight submission without losing filter/hover updates."""
import os
from types import SimpleNamespace

import pytest

if os.environ.get("ANYFEM_RUN_QT_TESTS") != "1":
    pytest.skip("set ANYFEM_RUN_QT_TESTS=1", allow_module_level=True)
pytest.importorskip("PySide6")

from anyfem.presentation.viewport import SceneViewport
from anyfem.selection import Selection, entity_tag
from test_qt_geometry_actions import qapp, window, geometry


def record_highlights(view, monkeypatch):
    calls = []
    original = view.canvas.set_highlight
    def record(tags, *args, **kwargs):
        values = tuple(tags)
        calls.append(values)
        return original(values, *args, **kwargs)
    monkeypatch.setattr(view.canvas, "set_highlight", record)
    return calls


def test_plain_selection_submits_once_but_empty_dismissal_still_updates_tree(window, qapp, monkeypatch):
    vertices, refs = geometry(window)
    window.selection.set_mode("face")
    calls = record_highlights(window.viewport, monkeypatch)
    dismissed = []
    original = window.tree.dismiss_feature_selection
    monkeypatch.setattr(window.tree, "dismiss_feature_selection", lambda: (dismissed.append(1), original())[-1])
    window.selection.restore([refs[2]])
    assert calls == [(entity_tag(refs[2]),)]
    assert dismissed
    calls.clear()
    window.viewport.dismiss_feature_highlight()
    assert calls == [] and len(dismissed) == 2


def test_tree_pick_submits_only_the_final_mode_and_highlight(window, monkeypatch):
    from PySide6.QtCore import QItemSelectionModel

    _, (point, _, face) = geometry(window)
    window.selection.set_mode("face")
    window.selection.select(face)
    view = window.viewport
    calls = record_highlights(view, monkeypatch)
    row = window.tree._rows["Points"][point.id][0]
    window.tree.selectionModel().select(
        row.index(), QItemSelectionModel.ClearAndSelect | QItemSelectionModel.Rows
    )
    assert calls == [(entity_tag(point),)]
    assert window.selection.ordered_items == (point,)
    assert view._canvas_filter_kinds == {"geometry.vertex"}
    assert view._collection_refs == {point}
    # The complete collection is already in the selection. No scene scan.
    with monkeypatch.context() as patch:
        patch.setattr(view, "_scene", object())
        assert view._highlight_tags() == [entity_tag(point)]


def test_collection_only_union_and_clearing_submit_once(window, qapp, monkeypatch):
    vertices, refs = geometry(window)
    window.selection.set_mode("face")
    window.selection.restore([refs[2]])
    calls = record_highlights(window.viewport, monkeypatch)
    def unexpected(*args):
        pytest.fail("collection-only highlight must not resolve feature ownership")
    monkeypatch.setattr("anygeometry.feature_entity_owners", unexpected)
    window.viewport.set_collection_highlight([refs[1]])
    assert calls == [tuple(sorted(entity_tag(ref) for ref in refs[1:]))]
    calls.clear()
    window.viewport.set_collection_highlight([refs[1]])
    assert calls == []
    window.viewport.dismiss_feature_highlight()
    assert calls == [(entity_tag(refs[2]),)]
    assert window.viewport._collection_refs == frozenset()


def test_feature_and_collection_union_is_one_submission_and_recomputes_for_new_scene(window, qapp, monkeypatch):
    vertices, refs = geometry(window)
    window.selection.set_mode("face")
    window.selection.restore([refs[2]])
    monkeypatch.setattr("anygeometry.feature_entity_owners", lambda model: {refs[0]: "feature"})
    calls = record_highlights(window.viewport, monkeypatch)
    window.viewport.set_feature_highlight(["feature"])
    assert calls == [tuple(sorted(entity_tag(ref) for ref in (refs[0], refs[2])))]
    calls.clear()
    window.viewport.set_collection_highlight([refs[1]])
    assert calls == [tuple(sorted(entity_tag(ref) for ref in refs))]
    calls.clear()
    window.viewport.set_feature_highlight(["feature"])
    assert calls == []
    window.viewport.show(window.viewport._visibility_scene.copy())
    assert calls == [tuple(sorted(entity_tag(ref) for ref in refs))]


def test_filter_change_keeps_central_hover_and_selection_config_update(window, qapp, monkeypatch):
    vertices, refs = geometry(window)
    window.selection.set_mode("face")
    window.selection.restore([refs[2]])
    view = window.viewport
    view._hovered = refs[2]
    view._hover_key = entity_tag(refs[2])
    view.canvas.set_preselection(view._hover_key)
    calls = record_highlights(view, monkeypatch)
    window.selection.set_mode("edge")
    assert len(calls) == 1
    assert view._canvas_filter_kinds == frozenset({"geometry.edge"})
    assert view._hovered is None and view._hover_key is None
    # Explicit viewer preselection historically clears on the next hover
    # delivery; changing the filter must preserve that existing distinction.
    view._handle_hover(None)
    assert view.canvas.preselected_key is None


def test_base_highlight_hook_preserves_legacy_selection_tags():
    from anygeometry.entities import EntityRef
    view = SceneViewport()
    view.initialize_state(Selection("face"))
    view._commercial_selection = False
    calls = []
    view.canvas = SimpleNamespace(set_highlight=lambda tags: calls.append(tuple(tags)))
    ref = EntityRef("face", 7)
    view.selection.restore([ref])
    view._apply_highlight()
    assert calls == [(entity_tag(ref),)]


def test_quick_tools_reuse_display_but_restore_previews_and_boundary_lines(window, monkeypatch):
    from anyfem import selection
    from anyfem.ui.scene import Scene

    _, refs = geometry(window)
    view = window.viewport
    window.selection.set_mode("face")
    original = view._scene
    calls = []
    build = view._selection_config
    monkeypatch.setattr(view, "_selection_config", lambda: (calls.append(1), build())[1])
    for mode, ref in zip(("vertex", "edge", "face"), refs):
        window.quick_selection_actions[mode].trigger()
        window.selection.select(ref)
        assert view._scene is original
        assert view._canvas_filter_kinds == {f"geometry.{mode}"}
        assert view.highlighted_tags() == {entity_tag(ref)}
    assert len(calls) == 3

    view._begin_interaction_scene()
    window._quick_select("vertex")
    assert not view._interaction_scene_active
    view.show(Scene())
    window._quick_select("face")
    assert view._scene.faces
    visits = []
    resolve = selection.plate_boundary_edge_ids

    def boundaries_for(*args):
        visits.append(1)
        return resolve(*args)

    monkeypatch.setattr(selection, "plate_boundary_edge_ids", boundaries_for)
    window._quick_select("plate_edge")
    assert len(visits) == 1
    boundaries = view._scene
    assert window.selection.filter.eligible_ids
    window.quick_selection_actions["plate_edge"].trigger()
    assert view._scene is boundaries
    window.selection.set_mode("face")  # another panel can change the filter first
    window._quick_select("edge")
    assert view._scene is not boundaries


def test_geometry_draw_shares_one_overlay_without_polluting_cache(window, monkeypatch):
    from anyfem.application import workflow
    from anyfem import commands

    _, refs = geometry(window)
    window.run(commands.AddPointLoad(refs[0], force=(0, 0, 12)))
    calls = []
    original = workflow.build_attribute_overlay

    def overlay(*args, **kwargs):
        calls.append(kwargs["case_name"])
        return original(*args, **kwargs)

    monkeypatch.setattr(workflow, "build_attribute_overlay", overlay)
    monkeypatch.setattr(window.tree, "generated_entity_owners", lambda: pytest.fail("cached owners"))
    window.show_geometry()
    assert calls == [window.active_case()]
    full, moving = window.viewport._scene, window.viewport._interaction_scene
    assert len(full.arrows) == len(moving.arrows) > 0
    assert full.arrows is not moving.arrows
    assert not any(scene.arrows for scene in window._geometry_scene_cache[1:3])
    window._set_show_attributes(False)
    assert not window.viewport._scene.arrows and not window.viewport._interaction_scene.arrows
    assert len(calls) == 1


def test_quick_pick_after_case_change_replaces_the_displayed_loads(window):
    from anyfem import commands

    _, refs = geometry(window)
    window.run_many([commands.AddLoadCase("Empty"), commands.AddPointLoad(refs[0], force=(0, 0, 12))])
    cases = window.panels["Loads & BC"].case
    cases.setText("default")
    window.show_geometry()
    assert window.viewport._scene.arrows
    cases.setText("Empty")
    window.quick_selection_actions["edge"].trigger()
    assert not window.viewport._scene.arrows
    assert not window.viewport._interaction_scene.arrows


def test_only_detail_dependent_geometry_builds_a_second_scene(window, monkeypatch):
    from anyfem import commands
    from anyfem.application import workflow

    ids = window.run_many([commands.AddPoint(x, y) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))])
    calls = []
    build = workflow.build_geometry_scene

    def record(*args, **kwargs):
        calls.append(kwargs["curve_samples"])
        return build(*args, **kwargs)

    monkeypatch.setattr(workflow, "build_geometry_scene", record)
    window.run(commands.AddPlate(ids))
    assert len(calls) == 1
    assert len(window.viewport._scene.faces) == len(window.viewport._interaction_scene.faces) == 1
    calls.clear()
    arc = window.run(commands.AddArc(*ids[:3]))
    assert len(calls) == 2 and calls[0] > calls[1]
    for scene, samples in zip((window.viewport._scene, window.viewport._interaction_scene), calls):
        assert len(next(line.points for line in scene.lines if line.ref.id == arc)) == samples
