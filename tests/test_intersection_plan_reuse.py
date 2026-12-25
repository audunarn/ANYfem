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
    shelf.offer(None); assert shelf.request(project) == after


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
    result = mesh(project, replace(request, packet=packet))
    assert len(planned) == 1 and result.execution["intersections"].startswith("calculated (saved result refused")
    assert result.intersection_plan is not None
    same_mesh(result, plain)


def test_the_view_keeps_its_own_calculation_when_a_mesh_asks_something_else(project):
    unused = project.geometry.add_line(*project.geometry.add_points(((3, 1, 0), (3, 3, 0))))
    project.geometry.add_member((unused,))                        # drawn as a beam in the view, not meshed
    handover = PlanHandover(PlanShelf().request(project))
    assert shared_intersections(project, handover) is None and handover.produced is None
    found = intersect_snapshot_project(project=project, plan_request=handover.request)
    assert found.plan is None and lines(found.lines) == lines(geometry_intersections(project))


def test_a_refusal_in_the_view_reads_as_before():
    project = Project()
    for shift in (0, 1):                                          # two plates on top of each other
        plate(project, ((shift, 0, 0), (4 + shift, 0, 0), (4 + shift, 4, 0), (shift, 4, 0)))
    found = intersect_snapshot_project(project=project, plan_request=PlanShelf().request(project))
    assert found.plan is None and found.lines.note == geometry_intersections(project).note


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
