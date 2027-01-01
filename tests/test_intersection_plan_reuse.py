"""The Intersections view and mesh jobs share one intersection plan; ANYgeometry decides whether it fits."""
import json
import re
from dataclasses import replace

import anygeometry
import numpy as np
import pytest

from anyfem.document import DocumentSession
from anyfem.mesh_jobs import MeshJobResult, MeshSettings, MeshTaskManager, run_mesh_job
from anyfem.model.materials import MaterialSpec
from anyfem.model.project import Project
from anyfem.model.sections import BeamSection
from anyfem.native_meshing import NativeMeshSettings
from anyfem.plan_handover import PlanHandover, PlanShelf
from anyfem.presentation.intersections import (SharedIntersections, geometry_intersections, intersect_snapshot_project,
                                               shared_intersections)

from test_internal_intersections import plate
from test_mesh_process import final, run


@pytest.fixture
def project():
    made = Project("shared plan")
    made.add_material(MaterialSpec("steel", constants={"elastic_modulus": 210e9, "poisson_ratio": .3}))
    made.add_plate_section("plate", .01, "steel")
    made.add_beam_section(BeamSection(name="bar", profile="Flatbar", material="steel", flange_width=.05,
                                      flange_thickness=.02))
    for points in (((0, 0, 0), (4, 0, 0), (4, 4, 0), (0, 4, 0)), ((2, -1, -1), (2, 5, -1), (2, 5, 1), (2, -1, 1))):
        made.assign_plate(plate(made, points), "plate")
    geometry = made.geometry
    made.assign_beam(geometry.add_line(*geometry.add_points(((1, 1, 0), (1, 3, 0)))), "bar")
    return made


@pytest.fixture
def planned(monkeypatch):
    """Counts how often crossings are really searched for."""
    calls, real = [], anygeometry.plan_intersections
    def spy(geometry, operands, **options):
        calls.append(geometry)
        return real(geometry, operands, **options)
    monkeypatch.setattr(anygeometry, "plan_intersections", spy)
    return calls


def mesh(project, request, size=1., **settings):
    """One mesh job on its own copy of the project, as the worker process gets it."""
    from anyfem.native_meshing import NativeMeshingCancellation
    snapshot = DocumentSession(project).snapshot()
    return run_mesh_job(snapshot.thaw(), snapshot.revision.model_hash,
                        replace(MeshSettings.create(size, element_order="linear", **settings), intersection_plan=request),
                        lambda *_: None, NativeMeshingCancellation())


def same_mesh(first, second):
    nodes, others = first.mesh.nodes, second.mesh.nodes
    assert list(nodes) == list(others) and all(np.array_equal(nodes[i], others[i]) for i in nodes)
    assert repr(first.mesh.quads) == repr(second.mesh.quads)
    assert first.mesh_hash == second.mesh_hash and first.mesh_input_hash == second.mesh_input_hash
    assert without_uuids(first.structural_preparation) == without_uuids(second.structural_preparation)


def without_uuids(value):
    """Every working model without a request has a random UUID."""
    return re.sub(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}", "", json.dumps(value, sort_keys=True, default=repr))


def lines(found):
    return [sorted(np.round(line, 9).tolist() for line in kind) for kind in
            (found.plate_lines, found.beam_lines, found.plate_edges)] + [found.points.tolist(), found.plate_points.tolist()]


def test_a_second_size_reuses_the_plan_of_the_first_mesh(project, planned):
    plain = [mesh(project, None, size) for size in (1., .5)]
    assert all(result.intersection_plan is None and "intersections" not in result.execution for result in plain)
    shelf = PlanShelf(); planned.clear()
    first = mesh(project, shelf.request(project))
    shelf.offer(first.intersection_plan)
    assert len(planned) == 1 and first.execution["intersections"] == "calculated"
    second = mesh(project, shelf.request(project), .5)
    assert len(planned) == 1 and second.execution["intersections"] == "reused" and second.intersection_plan is None
    same_mesh(first, plain[0]); same_mesh(second, plain[1])


def test_the_view_supplies_the_mesh_and_the_mesh_supplies_the_view(project, planned):
    expected, plain = geometry_intersections(project), mesh(project, None)
    for view_first in (True, False):
        shelf = PlanShelf(); planned.clear()
        view = lambda: intersect_snapshot_project(project=project, plan_request=shelf.request(project))
        if view_first:
            found = view(); shelf.offer(found.plan); result = mesh(project, shelf.request(project))
            assert result.execution["intersections"] == "reused"
        else:
            result = mesh(project, shelf.request(project)); shelf.offer(result.intersection_plan); found = view()
            assert found.plan is None
        assert len(planned) == 1 and isinstance(found, SharedIntersections)
        assert lines(found.lines) == lines(expected) and found.lines.complete
        same_mesh(result, plain)


def test_edits_give_a_new_name_and_an_old_plan_is_dropped(project):
    shelf = PlanShelf(); before = shelf.request(project)
    assert shelf.request(project) == before
    made = mesh(project, before).intersection_plan
    project.assign_plate(plate(project, ((3, -1, -1), (3, 5, -1), (3, 5, 1), (3, -1, 1))), "plate")
    after = shelf.request(project)
    assert after.working_id != before.working_id
    shelf.offer(made); assert shelf.request(project).packet is None
    kept = shelf.request(project)
    assert kept.working_id == after.working_id and kept.steps == made.steps
    shelf.offer(None); assert shelf.request(project) == kept


@pytest.mark.parametrize("change", ["section", "seam", "project"])
def test_everything_the_plan_depends_on_gives_a_new_name(project, change):
    shelf = PlanShelf(); before = shelf.request(project)
    if change == "section":
        project.edge_sections.pop(next(iter(project.edge_sections)))
    elif change == "seam":
        project.native_mesh_settings = NativeMeshSettings.create(1., element_order="linear", backend="quad_first",
                                                                 parameters={"seam_policy": "ring_split"})
    else:
        project.geometry = project.geometry.clone(preserve_identity=True)
    assert shelf.request(project).working_id != before.working_id


@pytest.mark.parametrize("damage", ["geometry", "bytes", "checksum"])
def test_a_plan_that_does_not_fit_is_refused_and_found_again(project, planned, damage):
    shelf = PlanShelf(); request = shelf.request(project)
    packet = mesh(project, request).intersection_plan
    if damage == "geometry":
        project.assign_plate(plate(project, ((3, -1, -1), (3, 5, -1), (3, 5, 1), (3, -1, 1))), "plate")
    elif damage == "bytes":
        packet = replace(packet, data=packet.data[:-9] + b"000000000")
    else:
        packet = replace(packet, source_checksum="0" * 64)
    plain = mesh(project, None); planned.clear()
    result = mesh(project, replace(request, packet=packet, kept=()))
    assert len(planned) == 1 and result.execution["intersections"].startswith("calculated (saved result refused")
    assert result.intersection_plan is not None
    same_mesh(result, plain)


def test_the_view_keeps_its_own_calculation_when_a_mesh_asks_something_else(project):
    unused = project.geometry.add_line(*project.geometry.add_points(((3, 1, 0), (3, 3, 0))))
    project.geometry.add_member((unused,))                        # drawn as a beam in the view, not meshed
    handover = PlanHandover(PlanShelf().request(project))
    assert shared_intersections(project, handover) is None and handover.produced is None
    found = intersect_snapshot_project(project=project, plan_request=handover.request)
    assert found.plan.data is None and lines(found.lines) == lines(geometry_intersections(project))


def test_the_view_keeps_its_own_calculation_for_a_model_with_a_seam_policy(project):
    project.native_mesh_settings = NativeMeshSettings.create(1., element_order="linear", backend="quad_first",
                                                             parameters={"seam_policy": "ring_split"})
    assert shared_intersections(project, PlanHandover(PlanShelf().request(project))) is None


def box_girder():
    """One Sheet of four plates, a bulkhead across it and a deck through its side."""
    made = Project(); geometry = made.geometry
    corners = geometry.add_points(((0, 0, 0), (0, 2, 0), (0, 2, 2), (0, 0, 2)))
    geometry.add_sheet(geometry.extrude(geometry.add_polyline(corners, close=True), (6, 0, 0)))
    plate(made, ((3, -1, -1), (3, 3, -1), (3, 3, 3), (3, -1, 3)))
    plate(made, ((1, 1.5, 1), (5, 1.5, 1), (5, 4, 1), (1, 4, 1)))
    return made


def pipe_through_a_plate():
    made = Project(); geometry = made.geometry
    ring = geometry.add_points(((1, 0, -1), (0, 1, -1), (-1, 0, -1), (0, -1, -1)))
    middle = geometry.add_points([(x * .5 ** .5, y * .5 ** .5, -1) for x, y in ((1, 1), (-1, 1), (-1, -1), (1, -1))])
    arcs = [geometry.add_arc(a, m, b) for a, m, b in zip(ring, middle, ring[1:] + ring[:1])]
    geometry.add_sheet(geometry.extrude(arcs, (0, 0, 2)))
    plate(made, ((-3, -3, 0), (3, -3, 0), (3, 3, 0), (-3, 3, 0)))
    return made


@pytest.mark.parametrize("model", [box_girder, pipe_through_a_plate])
def test_the_view_shows_the_same_lines_for_sheets_and_curved_plates(model):
    project = model()
    found = intersect_snapshot_project(project=project, plan_request=PlanShelf().request(project))
    expected = geometry_intersections(project)
    assert found.plan is not None and len(expected.plate_lines) > 0
    assert lines(found.lines) == lines(expected) and found.lines.note == expected.note


def test_an_unexpected_owner_error_is_a_refusal(project, planned, monkeypatch):
    from anygeometry import GeometryError, plan_adoption
    shelf = PlanShelf(); shelf.offer(mesh(project, shelf.request(project)).intersection_plan); planned.clear()
    def broken(*args, **options):
        raise GeometryError("not a refusal")
    monkeypatch.setattr(plan_adoption, "adopt_intersection_plan", broken)
    result = mesh(project, shelf.request(project))
    text = result.execution["intersections"]
    assert len(planned) == 1 and re.fullmatch(r"calculated \((\d+) of \1 steps reused; saved result refused: error\)", text), text
    planned.clear(); result = mesh(project, replace(shelf.request(project), steps=None, kept=()))
    assert len(planned) == 1 and result.execution["intersections"] == "calculated (saved result refused: error)"


def test_a_plan_that_fails_after_it_was_applied_is_not_used_again(project, planned, monkeypatch):
    from anyfem import thread_route
    shelf = PlanShelf(); shelf.offer(mesh(project, shelf.request(project)).intersection_plan)
    monkeypatch.setattr(thread_route, "_genuine_proof", lambda geometry: "no proof")
    with pytest.raises(Exception, match="reused intersection plan failed") as failure:
        mesh(project, shelf.request(project))
    monkeypatch.undo()
    shelf.job_failed("another reason"); assert shelf.request(project).packet is not None
    shelf.job_failed(str(failure.value)); assert shelf.request(project).packet is None
    assert mesh(project, shelf.request(project)).execution["intersections"] == "calculated"


def test_an_evidence_run_searches_for_itself(project, planned):
    from anyfem._preparation_context import _collect_preparation_evidence
    shelf = PlanShelf(); shelf.offer(mesh(project, shelf.request(project)).intersection_plan); planned.clear()
    with _collect_preparation_evidence() as rows:
        result = mesh(project, shelf.request(project))
    assert len(planned) == 1 and len(rows) == 1 and result.execution["intersections"] == "calculated"


def test_an_evidence_run_after_an_edit_calculates_every_step(project, planned):
    from anyfem._preparation_context import _collect_preparation_evidence
    shelf = PlanShelf(); shelf.offer(mesh(project, shelf.request(project)).intersection_plan); add_plate(project)
    request = shelf.request(project); assert request.steps
    with _collect_preparation_evidence():
        assert mesh(project, request).execution["intersections"] == "calculated"
    assert "steps reused" in mesh(project, request).execution["intersections"]


def test_a_refusal_in_the_view_reads_the_same_with_and_without_a_request():
    project = Project()
    for shift in (0, 1):                                          # two plates on top of each other
        plate(project, ((shift, 0, 0), (4 + shift, 0, 0), (4 + shift, 4, 0), (shift, 4, 0)))
    found = intersect_snapshot_project(project=project, plan_request=PlanShelf().request(project))
    assert found.plan.data is None and found.lines.note == geometry_intersections(project).note


def test_a_result_without_plan_and_survey_gives_the_reason_alone_too(monkeypatch):
    from anyfem.plan_handover import PlanHandover
    project = Project()
    for shift in (0, 1):
        plate(project, ((shift, 0, 0), (4 + shift, 0, 0), (4 + shift, 4, 0), (shift, 4, 0)))
    assert not geometry_intersections(project).refusal                  # the survey shows what there is
    monkeypatch.setattr(PlanHandover, "survey", lambda *given: None)
    found = geometry_intersections(project)
    assert found.refusal and found.note.endswith(f"could not be calculated: {found.refusal}") and found.panels is None and not found.complete


def test_an_older_anygeometry_meshes_without_handing_over(project, monkeypatch):
    monkeypatch.setattr("anyfem.plan_handover._owner", lambda: None)
    result = mesh(project, PlanShelf().request(project))
    assert result.intersection_plan is None and result.execution["intersections"] == "calculated"


def test_the_request_never_enters_a_hash_and_is_checked(project):
    settings = MeshSettings.create(1., element_order="linear")
    asked = replace(settings, intersection_plan=PlanShelf().request(project))
    assert asked.input_hash == settings.input_hash and asked == settings
    with pytest.raises(TypeError, match="intersection_plan"):
        replace(settings, intersection_plan=object())


def test_worker_processes_hand_the_plan_over(project):
    shelf = PlanShelf(); results = []
    for size in (1., .5):
        settings = replace(MeshSettings.create(size, element_order="linear"), intersection_plan=shelf.request(project))
        event = final(run(MeshTaskManager(executor="process"), project, settings))
        assert isinstance(event.payload, MeshJobResult), event
        results.append(event.payload); shelf.offer(event.payload.intersection_plan)
    assert [result.execution["intersections"] for result in results] == ["calculated", "reused"]
    same_mesh(results[1], mesh(project, None, .5))


def add_plate(project, x=3.):
    project.assign_plate(plate(project, ((x, -1, -1), (x, 5, -1), (x, 5, 1), (x, -1, 1))), "plate")


def test_a_mesh_after_an_edit_calculates_only_the_changed_steps(project, planned):
    shelf = PlanShelf(); shelf.offer(mesh(project, shelf.request(project)).intersection_plan)
    assert shelf.request(project).packet and shelf.request(project).steps       # the steps in case it does not fit
    add_plate(project); request = shelf.request(project)
    assert request.packet is None and request.steps
    planned.clear(); result = mesh(project, request)
    same, total = map(int, re.fullmatch(r"calculated \((\d+) of (\d+) steps reused\)", result.execution["intersections"]).groups())
    assert len(planned) == 1 and 0 < same < total
    same_mesh(result, mesh(project, None))
    shelf.offer(result.intersection_plan)
    assert mesh(project, shelf.request(project)).execution["intersections"] == "reused"


def test_the_view_updates_after_an_edit_and_passes_the_steps_on(project, planned):
    shelf = PlanShelf()
    view = lambda: intersect_snapshot_project(project=project, plan_request=shelf.request(project))
    shelf.offer(view().plan); add_plate(project); found = view()
    assert lines(found.lines) == lines(geometry_intersections(project)) and found.plan.data is not None
    shelf.offer(found.plan); add_plate(project, 3.5)
    assert "steps reused" in mesh(project, shelf.request(project)).execution["intersections"]


def test_a_view_that_calculates_on_its_own_also_updates(project):
    """With a seam policy the view does not share the plan, only its own steps."""
    project.native_mesh_settings = NativeMeshSettings.create(1., element_order="linear", backend="quad_first",
                                                             parameters={"seam_policy": "ring_split"})
    shelf = PlanShelf(); request = shelf.request(project)
    found = intersect_snapshot_project(project=project, plan_request=request).plan
    assert found.data is None and found.steps
    shelf.offer(found); assert shelf.request(project).packet is None
    add_plate(project); handover = PlanHandover(shelf.request(project))
    assert lines(geometry_intersections(project, handover)) == lines(geometry_intersections(project))
    assert "steps reused" in handover.outcome


def test_steps_of_an_earlier_state_are_kept_but_its_plan_is_not(project):
    shelf = PlanShelf(); made = mesh(project, shelf.request(project)).intersection_plan
    add_plate(project); shelf.request(project); shelf.offer(made)
    request = shelf.request(project)
    assert request.packet is None and request.steps == made.steps
    project.geometry = project.geometry.clone(preserve_identity=True)       # as after an undo
    assert shelf.request(project).steps == made.steps
    other = PlanShelf(); other.request(project); other.offer(made)          # not asked for there
    assert other.request(project).steps is None


@pytest.mark.parametrize("steps", [b"", b"something else", "damaged"])
def test_unreadable_steps_are_calculated_again(project, steps):
    if steps == "damaged":
        steps = mesh(project, PlanShelf().request(project)).intersection_plan.steps
        steps = steps[:-1] + bytes([steps[-1] ^ 1])
    result = mesh(project, replace(PlanShelf().request(project), steps=steps, kept=()))
    assert result.execution["intersections"] == "calculated" and result.intersection_plan.steps
    same_mesh(result, mesh(project, None))


@pytest.mark.parametrize("error", [OSError("the network drive is gone"), MemoryError()])
def test_steps_that_cannot_be_packed_do_not_fail_a_finished_mesh(project, monkeypatch, error):
    def broken(store):
        raise error
    monkeypatch.setattr(anygeometry.IntersectionReuse, "to_bytes", broken)
    made = mesh(project, PlanShelf().request(project)).intersection_plan
    assert made.data is not None and made.steps is None


def test_an_owner_without_steps_still_shares_plans(project, monkeypatch):
    monkeypatch.delattr(anygeometry, "IntersectionReuse")
    shelf = PlanShelf(); made = mesh(project, shelf.request(project)).intersection_plan
    assert made.data is not None and made.steps is None
    shelf.offer(made); assert mesh(project, shelf.request(project)).execution["intersections"] == "reused"


@pytest.mark.parametrize("error", [OSError("the network drive is gone"), MemoryError()])
def test_steps_that_cannot_be_opened_do_not_fail_a_job(project, monkeypatch, error):
    def broken(data):
        raise error
    monkeypatch.setattr(anygeometry.IntersectionReuse, "from_bytes", broken)
    result = mesh(project, replace(PlanShelf().request(project), steps=b"steps"))
    assert result.execution["intersections"] == "calculated" and result.intersection_plan.data is not None


def test_another_project_gets_neither_the_steps_nor_late_results_of_the_last_one(project):
    shelf = PlanShelf(); made = mesh(project, shelf.request(project)).intersection_plan
    shelf.offer(made)
    other = Project("another"); plate(other, ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)))
    first = shelf.request(other)
    assert first.packet is None and first.steps is None
    shelf.offer(made)                                                       # it finished after the change of project
    assert shelf.request(other) == first
    assert shelf.request(project).steps is None


def test_the_shelf_does_not_grow_with_every_edit(project):
    from anyfem.plan_handover import NAMES_KEPT
    shelf = PlanShelf()
    for i in range(NAMES_KEPT + 5):
        project.geometry.add_point(10. + i, 0, 0)
        shelf.request(project)
    assert len(shelf._given) == NAMES_KEPT


def test_a_plan_that_does_not_fit_leaves_the_steps_and_the_record_says_both(project, planned):
    shelf = PlanShelf(); shelf.offer(mesh(project, shelf.request(project)).intersection_plan)
    request = shelf.request(project)
    planned.clear()
    result = mesh(project, replace(request, packet=replace(request.packet, data=request.packet.data[:-9])))
    assert len(planned) == 1
    assert re.fullmatch(r"calculated \((\d+) of \1 steps reused; saved result refused: \w+\)", result.execution["intersections"])
    same_mesh(result, mesh(project, None))


def test_a_view_that_does_not_take_the_plan_takes_its_steps(project):
    shelf = PlanShelf(); shelf.offer(mesh(project, shelf.request(project)).intersection_plan)
    request = shelf.request(project)
    handover = PlanHandover(request)
    assert request.packet and lines(geometry_intersections(project, handover)) == lines(geometry_intersections(project))
    assert "steps reused" in handover.outcome


@pytest.mark.parametrize("name", ["encode_intersection_plan", "adopt_intersection_plan"])
def test_no_room_for_a_plan_does_not_fail_a_job(project, monkeypatch, name):
    from anygeometry import plan_adoption
    shelf = PlanShelf(); shelf.offer(mesh(project, shelf.request(project)).intersection_plan)
    request, expected = shelf.request(project), mesh(project, None)
    def broken(*args, **options):
        raise MemoryError
    monkeypatch.setattr(plan_adoption, name, broken)
    if name == "encode_intersection_plan":
        request = replace(request, packet=None)
    result = mesh(project, request)
    assert "steps reused" in result.execution["intersections"]
    same_mesh(result, expected)
    view = intersect_snapshot_project(project=project, plan_request=request)
    assert lines(view.lines) == lines(geometry_intersections(project))


def test_a_first_mesh_never_mentions_steps(project):
    """One calculation can use a step twice, here for two beams on the same line."""
    geometry = project.geometry
    for _ in range(2):
        project.assign_beam(geometry.add_line(*geometry.add_points(((1, -3, 5), (1, -2, 5)))), "bar")
        project.assign_beam(geometry.add_line(*geometry.add_points(((.5, -2.5, 5), (1.5, -2.5, 5)))), "bar")
    handover = PlanHandover(PlanShelf().request(project))
    geometry_intersections(project, handover); handover.searched()
    report = handover._store.report
    assert sum(getattr(report, kind).reused for kind in ("face_pair", "axis_face", "axis_axis", "arrangement"))
    assert handover.outcome == "calculated"


def test_no_room_for_a_store_does_not_fail_a_first_mesh(project, monkeypatch):
    import anygeometry

    class Full(anygeometry.IntersectionReuse):
        def __init__(self, *args, **options):
            raise MemoryError
    expected = mesh(project, None)
    monkeypatch.setattr(anygeometry, "IntersectionReuse", Full)
    result = mesh(project, PlanShelf().request(project))
    assert result.execution["intersections"] == "calculated" and result.intersection_plan.steps is None
    same_mesh(result, expected)


def test_after_a_failure_while_an_applied_plan_is_checked_the_next_mesh_calculates(project, monkeypatch):
    from anyfem import thread_route
    shelf = PlanShelf(); shelf.offer(mesh(project, shelf.request(project)).intersection_plan)

    def broken(geometry):
        raise MemoryError
    with monkeypatch.context() as patched:
        patched.setattr(thread_route, "_genuine_proof", broken)
        with pytest.raises(Exception, match="not checked: MemoryError") as failure:
            mesh(project, shelf.request(project))
    shelf.job_failed(failure.value)
    result = mesh(project, shelf.request(project))
    assert result.execution["intersections"] == "calculated"
    same_mesh(result, mesh(project, None))


def test_an_empty_store_of_an_earlier_calculation_is_no_earlier_step(project):
    from anygeometry import IntersectionReuse
    geometry = project.geometry
    for _ in range(2):
        project.assign_beam(geometry.add_line(*geometry.add_points(((1, -3, 5), (1, -2, 5)))), "bar")
        project.assign_beam(geometry.add_line(*geometry.add_points(((.5, -2.5, 5), (1.5, -2.5, 5)))), "bar")
    handover = PlanHandover(replace(PlanShelf().request(project), steps=IntersectionReuse().to_bytes()))
    geometry_intersections(project, handover); handover.searched()
    assert handover._store.report.axis_axis.reused and handover.outcome == "calculated"


def test_a_result_that_was_on_its_way_cannot_bring_a_failed_plan_back(project):
    from anyfem.plan_handover import PROOF_FAILED
    shelf = PlanShelf()
    request = shelf.request(project)
    late = mesh(project, request).intersection_plan
    shelf.offer(late)
    shelf.job_failed(f"{PROOF_FAILED}: injected")
    shelf.offer(late)                                    # for example a view that was started before
    after = shelf.request(project)
    assert after.packet is None and after.steps is None and after.working_id != request.working_id


def test_hits_within_one_calculation_are_not_called_an_update(project):
    geometry = project.geometry
    shelf = PlanShelf(); shelf.offer(mesh(project, shelf.request(project)).intersection_plan)
    geometry.set_document_settings(tolerance=replace(geometry.tolerance, angular=2 * geometry.tolerance.angular))
    for _ in range(2):
        project.assign_beam(geometry.add_line(*geometry.add_points(((1, -3, 5), (1, -2, 5)))), "bar")
        project.assign_beam(geometry.add_line(*geometry.add_points(((.5, -2.5, 5), (1.5, -2.5, 5)))), "bar")
    handover = PlanHandover(shelf.request(project))
    geometry_intersections(project, handover); handover.searched()
    assert re.fullmatch(r"calculated \(\d+ of \d+ steps reused\)", handover.outcome), handover.outcome


def test_a_second_search_in_one_job_replaces_the_count_of_the_first(project):
    """Automatic prepares the model again when it falls back to quad-first."""
    shelf = PlanShelf(); shelf.offer(mesh(project, shelf.request(project)).intersection_plan)
    crossing = [project.geometry.add_point(*point) for point in ((3, -1, -1), (3, 5, -1), (3, 5, 1), (3, -1, 1))]
    project.assign_plate(project.geometry.add_plate(crossing), "plate")
    handover = PlanHandover(replace(shelf.request(project), packet=None))
    for _ in range(2):
        geometry_intersections(project, handover); handover.searched()
        assert re.fullmatch(r"calculated \(\d+ of \d+ steps reused\)", handover.outcome), handover.outcome


def test_a_plan_that_failed_while_the_mesh_was_cancelled_is_not_used_again(project, monkeypatch):
    from types import SimpleNamespace
    from anyfem import mesh_jobs
    from anyfem.application.workflow import WorkbenchWorkflow
    from anyfem.plan_handover import PROOF_FAILED, plan_shelf
    manager = MeshTaskManager(executor="thread")

    def failing(*_):
        manager.cancel()
        raise RuntimeError(f"{PROOF_FAILED}: injected")
    monkeypatch.setattr(mesh_jobs, "run_mesh_job", failing)
    events = run(manager, project, MeshSettings.create(1., element_order="linear"))
    assert final(events).kind == "cancelled" and final(events).message == "mesh generation cancelled"
    app = SimpleNamespace(mesh_task_manager=SimpleNamespace(poll=lambda: events), _mesh_submissions={},
                          project=SimpleNamespace(mesh_records={}))
    shelf = plan_shelf(app); request = shelf.request(project)
    WorkbenchWorkflow._poll_mesh_jobs(app)
    assert shelf.request(project).working_id != request.working_id


def test_a_search_that_a_late_child_ends_leaves_no_count_of_an_earlier_one(project, monkeypatch):
    shelf = PlanShelf(); shelf.offer(mesh(project, shelf.request(project)).intersection_plan)
    handover = PlanHandover(replace(shelf.request(project), packet=None))
    geometry_intersections(project, handover); handover.searched()
    assert "steps reused" in handover.outcome

    class Ended(Exception):
        pass

    def ended(*args, **options):
        raise Ended
    monkeypatch.setattr(anygeometry, "plan_intersections", ended)
    with pytest.raises(Ended):
        handover.plan(None, (), None)
    handover.searched()
    assert handover.outcome == "calculated"


def stopped(project, request, after=1):
    """A calculation of the view that is stopped when it has sent its steps ``after`` times; what it had sent."""
    sent = []
    def progress(value):
        if not isinstance(value, str):
            sent.append(value)
            if len(sent) == after:
                raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        intersect_snapshot_project(project=project, plan_request=request, progress=progress)
    return sent


def test_a_stopped_calculation_leaves_its_steps(project, monkeypatch):
    monkeypatch.setattr("anyfem.plan_handover.INTERIM_SECONDS", 0.)
    for x in (.5, 1.5, 2.5, 3.5):
        plate(project, ((0, x, -1), (4, x, -1), (4, x, 1), (0, x, 1)))
    shelf = PlanShelf(); sent = stopped(project, shelf.request(project), 6)
    assert all(packet.data is None and packet.steps for packet in sent)
    assert len(sent[-1].steps) > len(sent[0].steps)
    for packet in sent: shelf.interim(packet)
    add_plate(project); request = shelf.request(project)
    assert request.steps == sent[-1].steps and request.packet is None
    handover = PlanHandover(request); assert lines(shared_intersections(project, handover)) == lines(geometry_intersections(project))
    assert int(re.search(r"(\d+) of \d+ steps reused", handover.outcome)[1]) >= 5


def test_steps_on_the_way_never_replace_more_steps_or_reach_another_project(project):
    shelf = PlanShelf(); request = shelf.request(project)
    shelf.offer(intersect_snapshot_project(project=project, plan_request=request).plan); whole = shelf._steps
    shelf.interim(replace(shelf.request(project).packet, data=None, steps=whole[:-1])); assert shelf._steps == whole
    late = replace(shelf.request(project).packet, data=None, steps=whole + b"x")
    shelf.interim(late); assert shelf._steps == late.steps and shelf.request(project).packet.data      # the plan stays
    shelf.clear(); shelf.interim(late); assert shelf._steps is None


def test_an_anygeometry_that_keeps_its_steps_until_the_end_still_calculates(project, monkeypatch):
    monkeypatch.setattr("anyfem.plan_handover.INTERIM_SECONDS", 0.)
    monkeypatch.delattr(anygeometry.IntersectionReuse, "send_interim")
    sent = []
    found = intersect_snapshot_project(project=project, plan_request=PlanShelf().request(project), progress=sent.append)
    assert found.lines.complete and found.plan.steps and all(isinstance(value, str) for value in sent)


def reopened(project, folder):
    """The project as another start of the application has it: saved, opened, and with a new shelf."""
    from anyfem.io.project_file import load_project, save_project
    return load_project(save_project(project, folder / "saved.anyfem")), PlanShelf()


def view(project, shelf, **options):
    """One calculation of the view; its lines and what it says about the steps."""
    handover = PlanHandover(shelf.request(project), **options)
    found = shared_intersections(project, handover)
    shelf.offer(handover.produced)
    return lines(found), handover.outcome


def steps_reused(outcome):
    same, both = map(int, re.search(r"(\d+) of (\d+) steps reused", outcome).groups())
    return same, both


@pytest.mark.parametrize("first", ["view", "mesh"])
def test_a_project_that_is_opened_again_finds_its_steps(project, tmp_path, first):
    shelf = PlanShelf()
    if first == "view":
        assert view(project, shelf)[1] == "calculated"
    else:
        mesh(project, shelf.request(project))
    again, shelf = reopened(project, tmp_path)
    found, outcome = view(again, shelf)
    same, both = steps_reused(outcome); assert same == both > 0
    assert found == lines(geometry_intersections(project))
    again, shelf = reopened(project, tmp_path); result = mesh(again, shelf.request(again))
    same, both = steps_reused(result.execution["intersections"]); assert same == both
    same_mesh(result, mesh(project, None))


def test_an_edit_after_opening_calculates_only_its_own_steps_and_keeps_them(project, tmp_path):
    view(project, PlanShelf()); again, shelf = reopened(project, tmp_path); add_plate(again)
    found, outcome = view(again, shelf); same, both = steps_reused(outcome); assert 0 < same < both
    assert found == lines(geometry_intersections(again))
    last, shelf = reopened(again, tmp_path); same, both = steps_reused(view(last, shelf)[1]); assert same == both


def test_an_example_that_is_opened_again_finds_its_steps_but_not_the_changes_made_to_it(project):
    from anyfem.model.project import Project as Fresh
    def opened():
        shelf, made = PlanShelf(), Fresh("example")
        for points in (((0, 0, 0), (4, 0, 0), (4, 4, 0), (0, 4, 0)), ((2, -1, -1), (2, 5, -1), (2, 5, 1), (2, -1, 1))):
            plate(made, points)
        shelf.clear(example="cross"); return made, shelf
    made, shelf = opened(); assert view(made, shelf)[1] == "calculated"
    from anyfem.plan_handover import steps_folder
    kept = {item.name: item.read_bytes() for item in steps_folder().iterdir()}; assert len(kept) == 2
    plate(made, ((0, 1, -1), (4, 1, -1), (4, 1, 1), (0, 1, 1))); view(made, shelf)
    changed = [name for name, data in kept.items() if (steps_folder() / name).read_bytes() != data]; assert len(changed) == 1
    second, shelf = opened(); assert second.document_id != made.document_id
    same, both = steps_reused(view(second, shelf)[1]); assert same == both
    assert len(list(steps_folder().iterdir())) == 3         # the second document has its own file now, for when it is saved


@pytest.mark.parametrize("damage", ["cut", "other", "folder"])
def test_kept_steps_that_cannot_be_read_are_calculated_and_written_again(project, tmp_path, damage):
    from pathlib import Path
    shelf = PlanShelf(); found, _ = view(project, shelf); file = Path(shelf.request(project).kept[0]); good = file.read_bytes()
    if damage == "cut":
        file.write_bytes(good[:-1])
    elif damage == "other":
        file.write_bytes(b"steps of another program")
    else:
        file.unlink(); file.mkdir()                          # neither readable nor replaceable
    again, shelf = reopened(project, tmp_path); assert view(again, shelf) == (found, "calculated")
    assert file.is_dir() if damage == "folder" else len(file.read_bytes()) == len(good)


def test_a_place_that_cannot_be_written_does_not_fail_a_job(project, tmp_path, monkeypatch):
    (tmp_path / "file").write_text("not a folder"); monkeypatch.setenv("ANYFEM_CACHE_DIR", str(tmp_path / "file"))
    shelf = PlanShelf(); found, outcome = view(project, shelf)
    assert outcome == "calculated" and found == lines(geometry_intersections(project)) and shelf.request(project).packet


def test_after_a_failed_proof_the_kept_steps_are_replaced_and_not_used(project):
    from pathlib import Path
    from anyfem.plan_handover import PROOF_FAILED
    shelf = PlanShelf(); view(project, shelf); file = Path(shelf.request(project).kept[0]); good = file.read_bytes()
    shelf.job_failed(f"{PROOF_FAILED}: injected"); shelf.clear()             # opened again before the next calculation
    assert not shelf.request(project).trust_kept and PlanShelf().request(project).trust_kept
    file.write_bytes(good); before = file.stat().st_mtime_ns
    assert mesh(project, shelf.request(project)).execution["intersections"] == "calculated"
    assert file.stat().st_mtime_ns > before and len(file.read_bytes()) == len(good)


def test_the_worker_deletes_the_files_behind_a_failed_proof(project, monkeypatch):
    from pathlib import Path
    from anyfem import thread_route
    shelf = PlanShelf(); shelf.clear(example="cross"); shelf.offer(mesh(project, shelf.request(project)).intersection_plan)
    files = [Path(name) for name in shelf.request(project).kept]; assert len(files) == 2 and all(file.exists() for file in files)
    with monkeypatch.context() as patched:
        patched.setattr(thread_route, "_genuine_proof", lambda geometry: "no proof")
        with pytest.raises(Exception, match="reused intersection plan failed"):
            mesh(project, shelf.request(project))
    assert not any(file.exists() for file in files)          # so another ANYfem does not use them either


@pytest.mark.skipif("os.name != 'nt'", reason="elsewhere a file in use can be deleted")
def test_a_file_that_is_read_at_that_moment_is_emptied(project, monkeypatch):
    import os
    from anyfem.plan_handover import _read
    shelf = PlanShelf(); view(project, shelf); request = shelf.request(project)
    def refused(_path): raise PermissionError("in use")
    monkeypatch.setattr(os, "unlink", refused)
    with open(request.kept[0], "rb"):
        PlanHandover(request).forget()
    assert _read(request.kept[0]) == b"" and view(project, PlanShelf())[1] == "calculated"


def test_what_a_link_names_is_not_emptied(project, monkeypatch, tmp_path):
    import os
    other = tmp_path / "other"; other.write_bytes(b"not ours"); request = replace(PlanShelf().request(project), kept=(str(other),))
    def refused(_path): raise PermissionError("denied")
    monkeypatch.setattr(os, "unlink", refused); monkeypatch.setattr(os.path, "islink", lambda _path: True)
    PlanHandover(request).forget(); assert other.read_bytes() == b"not ours"


def test_a_changed_example_does_not_get_into_the_examples_file_after_a_failed_proof(project):
    from pathlib import Path
    from anyfem.plan_handover import PROOF_FAILED
    shelf = PlanShelf(); shelf.clear(example="cross"); view(project, shelf)
    own, example = map(Path, shelf.request(project).kept); good = example.read_bytes()
    add_plate(project); shelf.job_failed(f"{PROOF_FAILED}: injected"); assert view(project, shelf)[1] == "calculated"
    assert example.read_bytes() == good and own.read_bytes() != good


def test_the_limit_is_restored_when_a_file_is_used(project, folder, tmp_path, monkeypatch):
    from anyfem import plan_handover
    monkeypatch.setattr(plan_handover, "FOLDER_LIMIT", 10**9); view(project, PlanShelf()); again, shelf = reopened(project, tmp_path)
    import os
    def refused(*_args, **_options): raise PermissionError("denied")
    monkeypatch.setattr(os, "utime", refused); monkeypatch.setattr(plan_handover, "FOLDER_LIMIT", 1); same, both = steps_reused(view(again, shelf)[1]); assert same == both
    assert len(names(folder)) == 2                           # its own file and the one that somebody writes


def test_a_long_calculation_keeps_its_steps_on_the_way(project, monkeypatch, tmp_path):
    monkeypatch.setattr("anyfem.plan_handover.INTERIM_SECONDS", 0.); monkeypatch.setattr("anyfem.plan_handover.KEEP_SECONDS", 0.)
    stopped(project, PlanShelf().request(project), 2)        # as when the application is closed
    again, shelf = reopened(project, tmp_path); same, both = steps_reused(view(again, shelf)[1]); assert 0 < same < both


@pytest.fixture
def folder(monkeypatch):
    """A folder with room for 35 bytes: three files of 10, the first one used last, two unfinished ones and others' files."""
    import os
    from anyfem import plan_handover
    monkeypatch.setattr(plan_handover, "FOLDER_LIMIT", 35)
    folder = plan_handover.steps_folder()
    for number, used in ((0, 5000), (1, 1001), (2, 1002)):
        plan_handover._keep(b"x" * 10, folder / f"{number:032x}.steps"); os.utime(folder / f"{number:032x}.steps", (used, used))
    for name in (*OTHERS, f"{9:032x}-left.tmp", f"{9:032x}-busy.tmp"):
        (folder / name).write_bytes(b"x")
        if "busy" not in name:
            os.utime(folder / name, (1, 1))
    return folder


OTHERS = {"left.tmp", "notes.tmp", "other.steps", "note.txt"}


def names(folder):
    """The numbers of the kept files and the unfinished ones; nothing else was touched."""
    found = {item.name for item in folder.iterdir()}; assert OTHERS <= found
    return {int(name[:32], 16) if name.endswith(".steps") else name[33:] for name in found - OTHERS}


def test_the_folder_stays_within_its_limit_and_drops_what_was_not_used(folder):
    from anyfem.plan_handover import _keep
    assert names(folder) == {0, 1, 2, "left.tmp", "busy.tmp"}
    _keep(b"y" * 10, folder / f"{3:032x}.steps"); assert names(folder) == {0, 2, 3, "busy.tmp"}
    _keep(b"y" * 11, folder / f"{2:032x}.steps"); assert names(folder) == {2, 3, "busy.tmp"}         # both versions had to fit
    assert (folder / f"{2:032x}.steps").read_bytes() == b"y" * 11
    _keep(b"z" * 50, folder / f"{4:032x}.steps"); assert 4 not in names(folder)


def test_a_file_that_cannot_be_dropped_still_counts(folder, monkeypatch):
    from pathlib import Path
    from anyfem.plan_handover import _keep
    unlink = Path.unlink

    def busy(self, *args, **options):
        if self.suffix == ".steps":
            raise PermissionError("in use")
        return unlink(self, *args, **options)
    monkeypatch.setattr(Path, "unlink", busy)
    _keep(b"y" * 10, folder / f"{3:032x}.steps")
    assert names(folder) == {0, 1, 2, "busy.tmp"}            # room was made as far as possible, and nothing written


def test_nothing_is_written_to_a_disk_that_is_nearly_full(project, folder, monkeypatch):
    import shutil
    from types import SimpleNamespace
    from anyfem import plan_handover
    monkeypatch.setattr(shutil, "disk_usage", lambda _path: SimpleNamespace(free=plan_handover.FREE_SPACE + 9))
    plan_handover._keep(b"y" * 10, folder / f"{3:032x}.steps"); assert 3 not in names(folder)
    plan_handover._keep(b"y" * 9, folder / f"{3:032x}.steps"); assert 3 in names(folder)
    monkeypatch.setattr(plan_handover, "FOLDER_LIMIT", 10**9); before = names(folder)
    assert mesh(project, PlanShelf().request(project)).execution["intersections"] == "calculated" and names(folder) == before


def test_a_file_that_is_too_large_is_not_read(project, tmp_path):
    from pathlib import Path
    from anyfem import plan_handover
    shelf = PlanShelf(); view(project, shelf); file = Path(shelf.request(project).kept[0])
    with open(file, "r+b") as stream:
        stream.truncate(plan_handover.FILE_LIMIT + 1)
    import tracemalloc
    tracemalloc.start()
    with pytest.raises(OSError, match="too large"):
        plan_handover._read(file)
    peak = tracemalloc.get_traced_memory()[1]; tracemalloc.stop(); assert peak < 1024 * 1024
    again, shelf = reopened(project, tmp_path); assert view(again, shelf)[1] == "calculated"


def test_running_out_of_memory_beside_a_kept_file_costs_nothing(project, tmp_path, monkeypatch):
    import os
    view(project, PlanShelf()); again, shelf = reopened(project, tmp_path)

    def full(*_args, **_options):
        raise MemoryError
    monkeypatch.setattr(os, "utime", full)
    same, both = steps_reused(view(again, shelf)[1]); assert same == both


def test_a_project_cannot_name_itself_like_an_example(project):
    shelf = PlanShelf(); shelf.clear(example="tripod"); example = shelf.request(project).kept[1]
    project.document_id = "example tripod"; assert example not in PlanShelf().request(project).kept


def test_a_mesh_job_in_the_applications_process_leaves_the_files_alone(project):
    from pathlib import Path
    view(project, PlanShelf()); request = PlanShelf().request(project); file = Path(request.kept[0]); before = file.stat().st_mtime_ns
    add_plate(project); settings = replace(MeshSettings.create(1., element_order="linear"), intersection_plan=request)
    manager = MeshTaskManager(executor="thread"); events = run(manager, project, settings)
    assert final(events).kind == "completed" and file.stat().st_mtime_ns == before
    assert final(events).payload.execution["intersections"] == "calculated"         # the file has steps, and nobody looked


def test_only_the_worker_touches_the_kept_files(project, monkeypatch):
    from pathlib import Path
    from anyfem import plan_handover
    shelf = PlanShelf()
    def no(*_args, **_options): raise AssertionError("file access in the application's process")
    with monkeypatch.context() as patched:
        for name in ("read_bytes", "open", "mkdir", "stat"):
            patched.setattr(Path, name, no)
        patched.setattr(plan_handover, "_keep", no)
        request = shelf.request(project)
        shelf.interim(plan_handover.PlanPacket(request.working_id, None, None, b"steps")); shelf.job_failed("another reason"); shelf.clear()
    project.document_id = "../../../outside"
    assert Path(shelf.request(project).kept[0]).parent == plan_handover.steps_folder()


def sagging(geometry, up=0.):
    """A NURBS plate with a straight outline at z = 1 and its middle at z = -1, or ``up`` higher."""
    from anygeometry.nurbs import CurveOnSurface, NurbsCurve, NurbsSurface
    knots, at = (0., 0., 0., 1., 1., 1.), (-1., 0., 1.)
    surface = NurbsSurface(2, 2, knots, knots, tuple(tuple((x, y, up + (-7. if x == y == 0. else 1.)) for y in at) for x in at))
    chart = [(0., 0.), (1., 0.), (1., 1.), (0., 1.)]
    corners = geometry.add_points([surface.evaluate(*place) for place in chart])
    return geometry.add_face([geometry.add_curve(corners[i - 1], corners[i], CurveOnSurface(
        surface, NurbsCurve(1, (0., 0., 1., 1.), (chart[i - 1], chart[i])))) for i in (1, 2, 3, 0)], surface=surface)


APPROXIMATE = "Crossings that are approximate, and may be incomplete: "


@pytest.mark.parametrize("more", ["nothing", "beam", "plates"])
def test_a_crossing_with_a_nurbs_plate_is_never_missing_without_a_word(more):
    made = Project("bulge"); geometry = made.geometry; patch = sagging(geometry)
    deck = plate(made, ((-.9, -.9, 0), (.9, -.9, 0), (.9, .9, 0), (-.9, .9, 0)))
    if more == "beam":
        geometry.add_member([geometry.add_line(*geometry.add_points(((5, 5, 0), (5, 5, 1))))])
    elif more == "plates":
        for points in (((4, 0, 0), (6, 0, 0), (6, 2, 0), (4, 2, 0)), ((5, 0, -1), (5, 2, -1), (5, 2, 1), (5, 0, 1))):
            plate(made, points)
    for found in (geometry_intersections(made), intersect_snapshot_project(project=made, plan_request=PlanShelf().request(made)).lines):
        assert not found.complete and found.note == APPROXIMATE + f"face {patch} with face {deck}" and not found.unknown_edges
        assert len(found.plate_lines) == (more == "plates") and all(line[:, 0].min() > 3 for line in found.plate_lines)
        x, y, z = np.concatenate(found.approximate_plate_lines).T
        # The plate is z = 1 - 2 (1 - x^2) (1 - y^2): it meets the deck in one closed line around the middle.
        assert np.abs(z).max() < 2e-4 and np.abs((1 - x * x) * (1 - y * y) - .5).max() < 4e-4
        around = np.sort(np.arctan2(y, x)); assert np.diff(around, append=around[0] + 2 * np.pi).max() < .3
    far = Project("far"); sagging(far.geometry, 50.); plate(far, ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)))
    assert geometry_intersections(far).complete


def test_a_warped_plate_shows_where_a_plate_and_a_beam_cross_it():
    made = Project("warped"); geometry = made.geometry
    corners = geometry.add_points(((0, 0, 0), (2, 0, 0), (2, 2, .5), (0, 2, 0)))         # z = x y / 8
    warped = geometry.add_face([geometry.add_line(corners[i - 1], corners[i]) for i in (1, 2, 3, 0)])
    wall = plate(made, ((1, -1, -1), (1, 3, -1), (1, 3, 1), (1, -1, 1)))
    beam = geometry.add_line(*geometry.add_points(((1.5, 1.5, -1), (1.5, 1.5, 1)))); geometry.add_member([beam])
    for found in (geometry_intersections(made), intersect_snapshot_project(project=made, plan_request=PlanShelf().request(made)).lines):
        assert not found.complete and found.note.startswith(APPROXIMATE) and not found.unknown_edges
        assert set(found.note[len(APPROXIMATE):].split("; ")) == {f"face {warped} with face {wall}", f"beam on edge {beam} with face {warped}"}
        assert not found.plate_lines and not len(found.points)
        (line,), (point,) = found.approximate_plate_lines, found.approximate_points
        x, y, z = line.T; assert np.abs(x - 1).max() < 2e-4 and np.abs(z - x * y / 8).max() < 2e-4
        assert np.sort(y[[0, -1]]) == pytest.approx([0, 2], abs=3e-4) and point == pytest.approx([1.5, 1.5, .28125], abs=3e-4)


def test_approximate_crossings_are_named_and_not_outlined(monkeypatch):
    from types import SimpleNamespace
    survey = anygeometry.survey_intersections; made = Project("bulge"); sagging(made.geometry)
    first, second = sorted(made.geometry.faces)[0], plate(made, ((-.9, -.9, 0), (.9, -.9, 0), (.9, .9, 0), (-.9, .9, 0)))

    def approximate(count, refused):
        item = SimpleNamespace(operands=(("face", first), ("face", second)), reason="NURBS")

        def found(*args, **options):
            result = survey(*args, **options); names = {field: getattr(result, field) for field in result.__dataclass_fields__}
            return SimpleNamespace(**names | {"approximate": (item,) * count, "refused": (item,) * refused})
        monkeypatch.setattr(anygeometry, "survey_intersections", found)
        return geometry_intersections(made)
    words = APPROXIMATE; pair = f"face {first} with face {second}"
    found = approximate(1, 0); assert found.note == words + pair and not found.complete and not found.unknown_edges
    found = approximate(5, 1); assert found.note == f"Crossings not calculated: {pair} (NURBS). {words}{pair}; {pair}; {pair}; and 2 more"
    assert found.unknown_edges and not approximate(0, 0).note


def test_without_the_survey_a_nurbs_plate_is_never_called_complete(monkeypatch):
    made = Project("bulge"); sagging(made.geometry); plate(made, ((-.9, -.9, 0), (.9, -.9, 0), (.9, .9, 0), (-.9, .9, 0)))
    monkeypatch.setattr(anygeometry, "survey_intersections", lambda *_a, **_o: (_ for _ in ()).throw(anygeometry.GeometryError("mode")))
    found = geometry_intersections(made); assert not found.complete and "NURBS" in found.note


def test_the_steps_of_a_refused_model_are_kept_too(project, tmp_path):
    plate(project, ((3, 3, 0), (3.5, 3, 0), (3.5, 3.5, 0), (3, 3.5, 0)))
    outcomes = []
    for _ in range(2):
        again, shelf = reopened(project, tmp_path); handover = PlanHandover(shelf.request(again))
        assert "overlap in one plane" in geometry_intersections(again, handover).note and handover.produced.steps
        outcomes.append(handover.outcome)
    assert outcomes[0] == "calculated"; same, both = steps_reused(outcomes[1]); assert 0 < same <= both


@pytest.mark.parametrize("past", [1e-5, 0.])
def test_a_beam_that_ends_just_past_its_touch_on_a_column_is_joined_saved_and_reopened(project, planned, tmp_path, past):
    """A beam whose end stands for a contact up to 0.1 mm before it gives a plan that cannot be packed. Such a model was refused
    before ANYgeometry 3193ff48. It is meshed, saved and reopened as any other; only its crossings are searched for each time."""
    import math

    from anygeometry import Cylinder

    from anyfem.io.project_file import load_project, save_project

    geometry, ring = project.geometry, [math.pi / 4 + k * math.pi / 4 for k in range(8)]
    rims = [[geometry.add_point(20. + math.cos(a), math.sin(a), z) for a in ring] for z in (0., 4.)]
    arcs = [[geometry.add_arc(rim[2 * k], rim[2 * k + 1], rim[(2 * k + 2) % 8]) for k in range(4)] for rim in rims]
    sides = [geometry.add_line(rims[0][2 * k], rims[1][2 * k]) for k in range(4)]
    for k in range(4):
        start = ring[2 * k] - math.pi / 4
        project.assign_plate(geometry.add_face(
            [arcs[0][k], sides[(k + 1) % 4], arcs[1][k], sides[k]],
            surface=Cylinder((20., 0., 0.), (0., 0., 1.), (math.cos(start), math.sin(start), 0.), 1., 4.)), "plate")
    beam = geometry.add_line(*geometry.add_points(((21., -3., 2.), (21., past, 2.))))
    project.assign_beam(beam, "bar")

    shelf = PlanShelf()
    first = mesh(project, shelf.request(project))
    end = first.mesh.nodes_of_edge[beam][-1]
    assert any(end in nodes for nodes in first.mesh.shells.values())       # the end is a node of the column
    assert "beam_end_warning" not in first.mesh.structural_preparation
    save_project(project, tmp_path / "touch.anyfem")
    again = mesh(load_project(tmp_path / "touch.anyfem"), PlanShelf().request(project))
    same_mesh(first, again)
    planned.clear()
    if first.intersection_plan is not None:
        shelf.offer(first.intersection_plan)
    same_mesh(first, mesh(project, shelf.request(project)))
    assert len(planned) == (1 if past else 0)
    drawn = intersect_snapshot_project(project=project, plan_request=PlanShelf().request(project)).lines
    assert drawn.complete and min(np.linalg.norm(np.asarray(drawn.points) - (21., 0., 2.), axis=1)) < 2e-5
