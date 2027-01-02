"""A mesh the mesher refuses is tried once more without the seams at shared points; the mesh says so.

The model is a stiffened column on a plate: every stiffener line starts two seams in the plate by default, and none with
ANYgeometry's seam policy ``shared_vertex``, because it stands on the corner of two strips of the column.
"""
from __future__ import annotations

import json
import math
from dataclasses import replace

import numpy as np
import pytest
from anygeometry import EllipticArc
from anygeometry.surfaces import Cylinder
from anymesher.errors import MeshError, StructuredElementLimitExceeded

from anyfem import seam_retry
from anyfem.application.controller import default_project
from anyfem.io.project_file import load_project, project_to_dict
from anyfem.jobs import _cancellation_token
from anyfem.mesh_execution import MeshExecutionPolicy
from anyfem.mesh_jobs import MeshSettings, run_mesh_job
from anyfem.model import project as project_module
from anyfem.native_meshing import NativeMeshSettings
from anyfem.structural_preparation import StructuralPreparationError, prepare_structural_connectivity


def column(beams=True, size=1., **parameters):
    project = default_project()
    g, webs, R, H, turn = project.geometry, 4, 2., 2., .3
    angles = [turn + 2 * math.pi * k / webs for k in range(webs)]
    rings = [[g.add_point(R * math.cos(a), R * math.sin(a), z) for a in angles] for z in (0., H)]
    x, y = (R * math.cos(turn), R * math.sin(turn), 0.), (-R * math.sin(turn), R * math.cos(turn), 0.)
    arcs = [[g.add_curve(ring[k], ring[(k + 1) % webs], EllipticArc((0., 0., z), x, y, angles[k] - turn, 2 * math.pi / webs))
             for k in range(webs)] for ring, z in zip(rings, (0., H))]
    lines = [g.add_line(a, b) for a, b in zip(*rings)]
    support = dict(origin=(0., 0., -1.), axis=(0., 0., 1.), radial_direction=x, radius=R, height=H + 2.,
                   sweep_angle=2 * math.pi)
    faces = [g.add_face((arcs[0][k], lines[(k + 1) % webs], arcs[1][k], lines[k]), corners=(0, 1, 2, 3),
                        surface=Cylinder(**support, start_angle=(0. if k < webs // 2 else math.pi) - math.pi / webs))
             for k in range(webs)]
    faces.append(g.add_plate(g.add_points(((-5, -4, 0), (5, -4, 0), (5, 4, 0), (-5, 4, 0)))))
    for face in faces:
        project.assign_plate(face, "plate")
    if beams:
        for line in lines:
            project.assign_beam(line, "stiffener")
    project.set_native_mesh_settings(NativeMeshSettings.create(
        size, element_order="linear", backend="quad_first", parameters=parameters))
    return project


def plate_with_a_post():
    """Two seams as well, where the post stands on the plate alone; this meshes."""
    project = default_project()
    g = project.geometry
    project.assign_plate(g.add_plate(g.add_points(((0, 0, 0), (4, 0, 0), (4, 4, 0), (0, 4, 0)))), "plate")
    project.assign_beam(g.add_line(*g.add_points(((2, 2, 0), (2, 2, 3)))), "stiffener")
    project.set_native_mesh_settings(NativeMeshSettings.create(1., element_order="linear", backend="quad_first"))
    return project


@pytest.fixture
def mesher(monkeypatch):
    """The real mesher, which refuses the first ``refuse`` models it gets; ``seen``: the seams of each."""
    class Mesher:
        refuse, seen, error = 1, [], MeshError("face 5: a corner of 5 degrees")
    state, real = Mesher(), project_module.call_naming_source_faces
    state.seen = []

    def call(action, mapping, source, revision, working, *args, **options):
        state.seen.append(len(seam_retry.seams(working)))
        if len(state.seen) <= state.refuse:
            raise state.error
        return real(action, mapping, source, revision, working, *args, **options)
    monkeypatch.setattr(project_module, "call_naming_source_faces", call)
    return state


def test_the_corner_of_a_few_degrees_beside_a_stiffener_is_gone():
    """The fault of the public tripod with beams on its heave plate, without any help from this file."""
    project = column()
    mesh = project.generate_mesh()
    record = project._last_mesh_preparation["seam_retry"]
    assert record["refusal"] == "QuadQualityRejected" and "corner angle 8.59 < 15 deg" in record["reason"]
    assert mesh.num_elements > 20


@pytest.mark.parametrize("stored", [None, "ring_split"])
def test_a_refused_mesh_is_made_without_the_seams_and_says_so(mesher, stored):
    project = column(**({} if stored is None else {"seam_policy": stored}))
    project.generate_mesh()
    assert len(mesher.seen) == 2 and mesher.seen[0] > 0 and mesher.seen[1] == 0
    record = {"policy": "shared_vertex", "stored_policy": stored, "reason": "face 5: a corner of 5 degrees",
              "refusal": "MeshError"}
    assert project._last_mesh_preparation["seam_retry"] == record
    assert project._last_mesh_execution["seam_retry"]["refusal_seconds"] > 0.
    assert dict(project.native_mesh_settings.parameters).get("seam_policy") == stored   # the model itself is unchanged


def test_a_mesh_that_is_not_refused_has_one_pass_and_no_record(mesher):
    mesher.refuse = 0
    project = plate_with_a_post()
    project.generate_mesh()
    assert len(mesher.seen) == 1 and mesher.seen[0] > 0
    assert "seam_retry" not in project._last_mesh_preparation
    assert "seam_retry" not in project._last_mesh_execution


def test_the_first_refusal_comes_back_when_the_second_pass_is_refused_too(mesher):
    mesher.refuse = 9
    with pytest.raises(MeshError) as caught:
        column().generate_mesh()
    assert caught.value is mesher.error and len(mesher.seen) == 2
    assert any("also tried without seams at shared points: MeshError" in note for note in caught.value.__notes__)


@pytest.mark.parametrize("case", ["no beams", "already stored", "element limit"])
def test_there_is_no_second_pass(mesher, case):
    if case == "element limit":
        mesher.error = StructuredElementLimitExceeded(5, 4)
    project = column(beams=case != "no beams", **({"seam_policy": "shared_vertex"} if case == "already stored" else {}))
    with pytest.raises(MeshError) as caught:
        project.generate_mesh()
    assert caught.value is mesher.error and len(mesher.seen) == 1


def test_a_model_with_the_same_seams_is_not_meshed_again(mesher, monkeypatch):
    monkeypatch.setattr(seam_retry, "RETRY_POLICY", "baseline")
    with pytest.raises(MeshError) as caught:
        column().generate_mesh()
    assert caught.value is mesher.error and len(mesher.seen) == 1


def test_a_refused_preparation_is_not_tried_again(monkeypatch):
    calls = []

    def refuse(*args, **options):
        calls.append(options["seam_policy"])
        raise StructuralPreparationError("no")
    monkeypatch.setattr(project_module, "prepare_structural_connectivity", refuse)
    with pytest.raises(project_module.ProjectError):
        column().generate_mesh()
    assert calls == [None]


def test_an_anygeometry_without_the_policy_leaves_the_first_refusal(mesher, monkeypatch):
    monkeypatch.setattr(seam_retry, "RETRY_POLICY", "unknown")
    with pytest.raises(MeshError) as caught:
        column().generate_mesh()
    assert caught.value is mesher.error and len(mesher.seen) == 1


@pytest.mark.parametrize("answer", (True, False))
def test_cancelling_in_the_second_preparation_is_not_reported_as_a_refusal(mesher, answer):
    class Stopped(RuntimeError):
        pass

    def check(stage):
        if mesher.seen:
            if answer:
                return True
            raise Stopped
    with pytest.raises(Exception) as caught:
        column().generate_mesh(cancellation_check=check)
    assert caught.value is not mesher.error and len(mesher.seen) == 1


def test_beams_of_an_older_project_are_members_only_after_the_first_look(mesher):
    """Their members are made when the mesh is asked for, which is no change by the caller."""
    project = column(beams=False)
    g = project.geometry
    for edge in [edge for edge in g.edges.values() if abs(np.ptp([g.vertex_position(v)[2] for v in (edge.start, edge.end)])) > 1]:
        project.edge_sections[edge.id] = "stiffener"
    assert not g.members
    project.generate_mesh()
    assert len(g.members) == 4 and len(mesher.seen) == 2


@pytest.mark.parametrize("answer", (True, False))
def test_cancelling_at_the_end_of_a_second_preparation_that_gained_nothing(mesher, monkeypatch, answer):
    from anygeometry import CancellationSignal
    monkeypatch.setattr(seam_retry, "RETRY_POLICY", "baseline")
    signal, real = CancellationSignal(), project_module.prepare_structural_connectivity
    calls = []

    def prepare(*args, **options):
        made = real(*args, **options)
        calls.append(1)
        if len(calls) == 2:
            signal.cancel()
        return made
    monkeypatch.setattr(project_module, "prepare_structural_connectivity", prepare)
    check = signal if answer else lambda stage: signal.cancelled
    with pytest.raises(Exception, match="(?i)cancel") as caught:
        column().generate_mesh(cancellation_check=check)
    assert caught.value is not mesher.error


def test_a_cancellation_signal_stays_one():
    from anygeometry import CancellationSignal
    from anymesher import MeshAutomationOptions
    signal = CancellationSignal()
    signal.cancel()
    with pytest.raises(Exception, match="(?i)cancel"):
        plate_with_a_post().generate_mesh(cancellation_check=signal, automation=MeshAutomationOptions())


def test_both_passes_get_the_same_refinements(mesher):
    from anymesher import Refinement
    zone = [Refinement(name="zone", center=(0., 0., 0.), radius=1., size=.5)]
    meshes = []
    for given in (zone, iter(zone)):
        mesher.seen.clear()
        meshes.append(column().generate_mesh(refinements=given))
        assert len(mesher.seen) == 2
    assert meshes[0].num_elements == meshes[1].num_elements


def test_refinements_are_read_when_the_beams_are_known():
    project = default_project()
    g = project.geometry
    project.assign_plate(g.add_plate(g.add_points(((0, 0, 0), (4, 0, 0), (4, 4, 0), (0, 4, 0)))), "plate")
    project.edge_sections[g.add_line(*g.add_points(((2, 2, 0), (2, 2, 3))))] = "stiffener"      # as in an older project
    seen = []

    def given():
        seen.append(len(g.members))
        yield from ()
    project.generate_mesh(1., order="linear", strategy="quad_first", refinements=given())
    assert seen == [1]


def test_an_error_of_the_callers_refinements_is_no_refusal(mesher):
    def given():
        raise MeshError("the caller's own")
        yield
    with pytest.raises(MeshError, match="the caller's own"):
        column().generate_mesh(refinements=given())
    assert not mesher.seen


def job(project, **options):
    return run_mesh_job(project, "m", replace(MeshSettings.create(
        1., element_order="linear", strategy="quad_first", execution_policy=MeshExecutionPolicy.off()), **options),
        lambda *a: None, _cancellation_token())


def test_the_plan_of_the_second_pass_does_not_replace_the_one_on_the_shelf(mesher, monkeypatch):
    from anyfem.plan_handover import PlanHandover, PlanShelf
    project, shelf = column(), PlanShelf()
    result = job(project, intersection_plan=shelf.request(project))
    shelf.offer(result.intersection_plan)
    assert "seam_retry" in result.structural_preparation
    request = shelf.request(project)
    assert request.packet is not None and request.steps is not None
    project._mesh_preparation_cache = None
    adopted = []
    real = PlanHandover.adopt
    monkeypatch.setattr(PlanHandover, "adopt", lambda *a: adopted.append(real(*a)) or adopted[-1])
    mesher.refuse, mesher.seen = 1, []
    again = job(project, intersection_plan=request)
    assert len(adopted) == 1 and adopted[0] is not None and len(mesher.seen) == 2   # the plan of the model's own policy
    assert again.mesh_hash == result.mesh_hash
    assert again.execution["intersections"].startswith("calculated (") and "refused" not in again.execution["intersections"]


def test_a_mesh_of_the_second_pass_has_no_baseline_for_a_local_update(mesher):
    from anyfem.regional_dispatch import capture_regional_baseline
    project = column()
    mesh = project.generate_mesh()
    assert capture_regional_baseline(project, None, mesh) is None


def test_the_record_says_so_and_the_project_is_the_same_after_reopening(tmp_path):
    session = column().mesh_session()
    session.generate_mesh(MeshSettings.create(1., element_order="linear", strategy="quad_first"))
    record = list(session.project.mesh_records.values())[-1].structural_preparation["seam_retry"]
    assert record["policy"] == "shared_vertex" and "8.59" in record["reason"]
    again = load_project(session.save(tmp_path / "a.anyfem"))
    assert json.dumps(project_to_dict(again), sort_keys=True) == json.dumps(project_to_dict(session.project), sort_keys=True)
    assert list(again.mesh_records.values())[-1].structural_preparation["seam_retry"] == record


@pytest.mark.parametrize("call", (1, 2))
@pytest.mark.parametrize("answer", (True, MeshError("the caller's own"), ValueError("the caller's own")))
def test_what_the_caller_says_while_the_mesher_works_is_no_refusal(call, answer):
    """A cancellation or an error of the callback ends the request, in the first pass and in the second."""
    passes = []

    def check(stage):
        if stage == "mesh element generation":
            passes.append(stage)
        if len(passes) == call and stage == ("quad-first:seed" if answer is True else "mesh element generation"):
            if answer is True:
                return True
            raise answer
    project = column()
    with pytest.raises((ValueError, RuntimeError)) as caught:
        project.generate_mesh(cancellation_check=check)
    assert len(passes) == call and "corner angle" not in str(caught.value)
    assert answer is True or caught.value is answer


def test_the_second_preparation_counts_against_the_time_budget(mesher, monkeypatch):
    from anymesher import MeshAutomationOptions
    now = [0.]
    monkeypatch.setattr(seam_retry, "perf_counter", lambda: now[0])
    real = project_module.prepare_structural_connectivity

    def slow(*args, **options):
        now[0] += 6.
        return real(*args, **options)
    monkeypatch.setattr(project_module, "prepare_structural_connectivity", slow)
    with pytest.raises(MeshError) as caught:
        column().generate_mesh(automation=MeshAutomationOptions(max_seconds=10.))
    assert caught.value is mesher.error and len(mesher.seen) == 1
    assert any("time budget is spent" in note for note in caught.value.__notes__)


@pytest.mark.parametrize("calls, seconds", ((0, 20.), (1, 6.)))
def test_time_that_is_spent_in_the_callback_counts_too(mesher, monkeypatch, calls, seconds):
    from anymesher import MeshAutomationOptions
    now = [0.]
    monkeypatch.setattr(seam_retry, "perf_counter", lambda: now[0])

    def check(stage):
        if stage == "mesh element generation" and len(mesher.seen) >= calls:
            now[0] += seconds if len(mesher.seen) == calls else 0.
            now[0] += 0. if calls == 0 else 6.
    with pytest.raises(MeshError) as caught:
        column().generate_mesh(cancellation_check=check, automation=MeshAutomationOptions(max_seconds=10.))
    assert caught.value is mesher.error and len(mesher.seen) == 1
    assert any("time budget is spent" in note for note in caught.value.__notes__)


def test_a_refusal_after_a_dropped_answer_of_the_caller_is_a_cancellation():
    from anymesher import MeshAutomationOptions
    passes = []

    def check(stage):
        passes.extend([stage] if stage == "mesh element generation" else [])
        return len(passes) == 2
    with pytest.raises(MeshError, match="cancelled"):
        column().generate_mesh(cancellation_check=check, automation=MeshAutomationOptions(strict_method=True),
                               quad_t3_minimum_angle=55.)


@pytest.mark.parametrize("what", ("geometry", "settings"))
def test_a_model_that_was_changed_during_the_first_pass_is_not_meshed_again(mesher, what):
    project = column()

    def check(stage):
        if stage == "mesh element generation":
            if what == "geometry":
                project.geometry.add_point(9., 9., 9.)
            else:
                project.set_native_mesh_settings(NativeMeshSettings.create(.75, element_order="linear", backend="quad_first"))
    with pytest.raises(MeshError) as caught:
        project.generate_mesh(cancellation_check=check)
    assert caught.value is mesher.error and len(mesher.seen) == 1


def test_an_answer_of_the_caller_that_the_mesher_drops_still_ends_the_second_pass():
    from anymesher import MeshAutomationOptions
    passes = []

    def check(stage):
        passes.extend([stage] if stage == "mesh element generation" else [])
        return len(passes) == 2
    project = column()
    names = ("_mesh_preparation_cache", "_mesh_preparation_qualification", "_last_mesh_preparation")
    before = [getattr(project, name) for name in names]
    with pytest.raises(MeshError, match="cancelled"):
        project.generate_mesh(cancellation_check=check, automation=MeshAutomationOptions(strict_method=True))
    assert len(passes) == 2
    assert [getattr(project, name) for name in names] == before         # nothing is left of a mesh that is discarded


def test_plates_without_beams_are_prepared_once(monkeypatch):
    """The seams of two plates alone are none the retry can leave out."""
    project, calls, real = default_project(), [], project_module.prepare_structural_connectivity
    g = project.geometry
    project.assign_plate(g.add_plate(g.add_points(((0, 0, 0), (6, 0, 0), (6, 5, 0), (0, 5, 0)))), "plate")
    project.assign_plate(g.add_plate(g.add_points(((1, 1, 0), (4, 1.3, 0), (4, 1.3, 2), (1, 1, 2)))), "plate")

    def prepare(*args, **options):
        calls.append(1)
        return real(*args, **options)
    monkeypatch.setattr(project_module, "prepare_structural_connectivity", prepare)
    with pytest.raises(MeshError, match="corner"):
        project.generate_mesh(1., order="linear", strategy="quad_first")
    assert len(calls) == 1


def test_a_limit_on_the_number_of_elements_is_no_reason_to_try_again(monkeypatch):
    """Seams hardly change the estimate, which follows the area of the plates."""
    from anyfem.mesh_controls import StructuredMeshControls
    calls, real = [], project_module.prepare_structural_connectivity

    def prepare(*args, **options):
        calls.append(1)
        return real(*args, **options)
    monkeypatch.setattr(project_module, "prepare_structural_connectivity", prepare)
    with pytest.raises(MeshError, match="maximum_estimated_elements=50"):
        plate_with_a_post().generate_mesh(.5, order="linear", strategy="mapped",
                                          structured_controls=StructuredMeshControls(maximum_estimated_elements=50))
    assert len(calls) == 1


@pytest.mark.parametrize("model", ("plates", "stored_policy", "beam_alone"))
def test_where_no_second_try_is_possible_the_options_arrive_untouched(monkeypatch, model):
    """The same objects, and nothing is kept for a second try."""
    project = plate_with_a_post() if model == "stored_policy" else default_project()
    g = project.geometry
    if model == "plates":
        project.assign_plate(g.add_plate(g.add_points(((0, 0, 0), (4, 0, 0), (4, 4, 0), (0, 4, 0)))), "plate")
    elif model == "beam_alone":
        project.assign_beam(g.add_line(*g.add_points(((2, 2, 0), (2, 2, 3)))), "stiffener")
    else:
        project.set_native_mesh_settings(NativeMeshSettings.create(
            1., element_order="linear", backend="quad_first", parameters={"seam_policy": seam_retry.RETRY_POLICY}))
    options = {"cancellation_check": lambda stage: False, "refinements": iter(()), "automation": object(), "strategy": "quad_first"}
    size, seen = 1.25, []
    monkeypatch.setattr(project, "_generate_mesh_once", lambda *args, **given: seen.append((args, given)))
    monkeypatch.setattr(seam_retry, "Attempt", lambda *args: pytest.fail("kept something for a second try"))
    project.generate_mesh(size, **options)
    (args, given), = seen
    assert args == (size,) and given.keys() == options.keys()
    assert all(given[name] is value for name, value in options.items())


@pytest.mark.parametrize("known_by", ("edge_sections", "section_assignments"))
def test_beams_are_known_before_the_first_pass(mesher, known_by):
    """From the older map or from the stored assignments; each alone is enough for the second try."""
    project = column(beams=known_by == "section_assignments")
    if known_by == "edge_sections":
        g = project.geometry
        for edge in [edge for edge in g.edges.values() if abs(np.ptp([g.vertex_position(v)[2] for v in (edge.start, edge.end)])) > 1]:
            project.edge_sections[edge.id] = "stiffener"
    else:
        project.edge_sections.clear()
        project.edge_assignment_ids.clear()
    project.generate_mesh()
    assert len(mesher.seen) == 2
