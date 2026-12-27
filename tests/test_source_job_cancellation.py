"""Exercise the mesh job's separate progress and numerical cancellation paths."""
import time
from types import SimpleNamespace

import pytest

from anyfem.mesh_jobs import MeshSettings, _cancellation_token, mesh_job_entry
from anygeometry import is_cancellation_signal


class _ReachedRemap(Exception):
    pass


class _CustomToken:
    def __init__(self):
        self.stages = []

    def raise_if_cancelled(self, stage):
        self.stages.append(stage)


@pytest.mark.parametrize("native", [True, False])
def test_automatic_source_job_polls_owner_signal_and_reports_stages(monkeypatch, native):
    import anymesher
    import anymesher.approximation_policy as policy
    import anymesher.recovery as recovery
    from anyfem.model import project as project_module
    from test_mesh_general_update import panel

    project, _, _, _ = panel("extruded")
    project.native_mesh_settings = None
    token = _cancellation_token() if native else _CustomToken()
    observed = []
    progress = []

    def observe(operation, check):
        assert is_cancellation_signal(check) == native
        if native:
            assert check is token.geometry_cancellation
        else:
            check(operation)
            assert operation in token.stages
        observed.append(operation)

    def resolution(*args, cancellation_check, **kwargs):
        observe("resolution", cancellation_check)
        return SimpleNamespace(mode="not_applicable")

    def selection(*args, cancellation_check, **kwargs):
        observe("selection", cancellation_check)
        return object(), {"selected": True}

    def generation(*args, cancellation_check, **kwargs):
        observe("generation", cancellation_check)
        return SimpleNamespace(mesh=anymesher.Mesh())

    def remap(*args, cancellation_check, **kwargs):
        observe("remap", cancellation_check)
        raise _ReachedRemap

    monkeypatch.setattr(policy, "resolve_geometry_approximation", resolution)
    monkeypatch.setattr(recovery, "select_curvilinear_recovery_policy", selection)
    monkeypatch.setattr(anymesher, "generate_automatic_mesh_result", generation)
    monkeypatch.setattr(project_module, "remap_mesh_to_source", remap)
    with pytest.raises(_ReachedRemap):
        project.mesh_session().generate_mesh(
            MeshSettings.create(.25, strategy="auto", element_order="linear"),
            cancellation=token, progress=lambda stage, message, fraction: progress.append((stage, message)))
    assert observed == ["resolution", "selection", "generation", "remap"]
    assert ("generation", "generating mesh elements") in progress
    assert any(stage == "preparation" for stage, _ in progress)


class _WaitingSourceProject:
    native_mesh_settings = None

    def automatic_source_mesh_candidate(self, strategy, order):
        return strategy == "auto" and order == "linear"

    def generate_mesh(self, *args, cancellation_check, _source_cancellation, **kwargs):
        assert is_cancellation_signal(_source_cancellation)
        cancellation_check("mesh element generation")
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            if _source_cancellation():
                raise RuntimeError("child source owner observed cancellation")
            time.sleep(.01)
        raise AssertionError("child cancellation did not reach its numerical signal")

def _nurbs_plate(beam):
    """One doubly curved NURBS plate with a stated approximation error, optionally with a stiffener on an edge."""
    from anyfem.model import Material
    from anyfem.model.project import Project
    from anyfem.model.sections import BeamSection
    from anyfem.native_meshing import NativeMeshSettings
    from anygeometry import GeometryModel
    from anygeometry.nurbs import CurveOnSurface, NurbsCurve, NurbsSurface

    line = (0., 0., 1., 1.)
    surface = NurbsSurface(1, 1, line, line, (((0., 0., 0.), (0., 1., 0.)), ((1., 0., 0.), (1., 1., .1))))
    corners = ((0., 0.), (1., 0.), (1., 1.), (0., 1.))
    model = GeometryModel()
    curves = [CurveOnSurface(surface, NurbsCurve(1, line, (corners[i], corners[(i + 1) % 4]))) for i in range(4)]
    points = [model.add_point(*curve.exact_point(0)) for curve in curves]
    edges = [model.add_curve(points[i], points[(i + 1) % 4], curve) for i, curve in enumerate(curves)]
    model.add_sheet((model.add_face(edges, surface=surface),))
    project = Project(geometry=model)
    project.native_mesh_settings = NativeMeshSettings(
        target_size=.5, element_order="linear", parameters=(("geometry_approximation_error", .025),))
    if beam:
        project.add_material(Material("S355", 2.1e11, .3, 7850.))
        project.add_beam_section(BeamSection("FB", "T-bar", "S355", .1, .01, .05, .01))
        project.assign_beam(edges[0], "FB")
    return project


class _ReachedGeneration(Exception):
    pass


def _window_settings(strategy):
    """What the mesh window sends: always a recovery policy, and frontal placement for the Native method."""
    from anyfem.mesh_controls import MeshControls
    from anymesher import MeshAutomationOptions

    controls = MeshControls(point_placement="frontal_delaunay", metric_mode="isotropic_spatial")
    return MeshSettings.create(.5, strategy=strategy, element_order="linear", automation=MeshAutomationOptions(),
                               controls=controls if strategy == "native" else None)


def _generation_check(monkeypatch, project, strategy, token):
    """The check ANYfem gives the mesher for this job."""
    import anymesher

    def generation(*args, cancellation_check, **kwargs):
        seen.append(cancellation_check)
        raise _ReachedGeneration

    seen = []
    monkeypatch.setattr(anymesher, "generate_automatic_mesh_result", generation)
    with pytest.raises(_ReachedGeneration):
        project.mesh_session().generate_mesh(
            _window_settings(strategy), cancellation=token, progress=lambda *args: None)
    return seen[0]


@pytest.mark.parametrize("beam, strategy", [(True, "auto"), (True, "native"), (False, "quad_first"), (False, "native")])
def test_every_curved_plate_is_meshed_with_the_owner_signal(monkeypatch, beam, strategy):
    token = _cancellation_token()
    assert _generation_check(monkeypatch, _nurbs_plate(beam), strategy, token) is token.geometry_cancellation


def test_a_token_without_a_signal_still_gives_the_mesher_the_stage_callback(monkeypatch):
    token = _CustomToken()
    check = _generation_check(monkeypatch, _nurbs_plate(True), "auto", token)
    assert not is_cancellation_signal(check)
    check("own stage")
    assert "own stage" in token.stages


@pytest.mark.parametrize("spline_edge", [False, True])
def test_flat_plates_keep_the_stage_callback(monkeypatch, spline_edge):
    """Also one whose edge is a spline: its transfer to the source is the curved one, its face is flat."""
    from anyfem.model.project import Project, has_curved_free_form_face, source_publication_required
    from anyfem.native_meshing import NativeMeshSettings
    from anygeometry import GeometryModel, Plane
    from anygeometry.nurbs import NurbsSurface
    from anygeometry.support_curves import PlaneNurbsCurve

    model = GeometryModel()
    points = [model.add_point(*point) for point in ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0))]
    if spline_edge:
        plane = Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.))
        wall = NurbsSurface(2, 1, (0., 0., 0., 1., 1., 1.), (0., 0., 1., 1.), tuple(
            ((x, y, -1.), (x, y, 1.)) for x, y in ((0., 1.), (.5, 1.2), (1., 1.))))
        edges = [model.add_line(points[i], points[(i + 1) % 4]) for i in (0, 1, 3)]
        edges.insert(2, model.add_curve(points[3], points[2], PlaneNurbsCurve.from_plane(plane, wall)))
        model.add_sheet((model.add_face(edges, surface=plane),))
    else:
        model.add_plate(points)
    assert source_publication_required(model) is spline_edge
    assert not has_curved_free_form_face(model)
    project = Project(geometry=model)
    project.native_mesh_settings = NativeMeshSettings(
        target_size=.5, element_order="linear", parameters=(("geometry_approximation_error", .025),))
    assert not is_cancellation_signal(_generation_check(monkeypatch, project, "native", _cancellation_token()))


@pytest.mark.parametrize("beam, strategy", [(False, "auto"), (True, "auto"), (True, "native"), (False, "quad_first")])
def test_cancelling_while_a_curved_plate_is_meshed_ends_the_job_with_its_reason(monkeypatch, beam, strategy):
    import anymesher.hybrid as hybrid
    from anyfem.native_meshing import NativeMeshCancelled

    token = _cancellation_token()
    attempts = hybrid._mesh_native_face_attempts
    calls = []

    def cancel_first(*args, **kwargs):
        calls.append(args[2])
        token.cancel("the user pressed Cancel")
        return attempts(*args, **kwargs)

    monkeypatch.setattr(hybrid, "_mesh_native_face_attempts", cancel_first)
    project = _nurbs_plate(beam)
    with pytest.raises(NativeMeshCancelled, match="the user pressed Cancel"):
        project.mesh_session().generate_mesh(
            _window_settings(strategy), cancellation=token, progress=lambda *args: None)
    assert len(calls) == 1
    assert not project.mesh_records


@pytest.mark.parametrize("timeout", [False, True])
def test_a_refusal_or_a_timeout_keeps_its_own_error(monkeypatch, timeout):
    """A refusal without a cancellation, and a spent time budget even when Cancel came at the same moment."""
    import anymesher
    from anymesher.errors import MeshError
    from anymesher.recovery import MeshRecoveryIncomplete

    token = _cancellation_token()
    error = MeshRecoveryIncomplete if timeout else MeshError

    def refused(*args, **kwargs):
        if timeout:
            token.cancel("the user pressed Cancel")
        raise error("no mesh for this plate")

    monkeypatch.setattr(anymesher, "generate_automatic_mesh_result", refused)
    with pytest.raises(error, match="no mesh for this plate"):
        _nurbs_plate(False).mesh_session().generate_mesh(
            _window_settings("quad_first"), cancellation=token, progress=lambda *args: None)


def test_process_mesh_entry_forwards_cancellation_to_a_polling_source():
    from anyfem.job_process import WorkerProcessError, run_in_worker_process

    token = _cancellation_token()

    def progress(record):
        if record.stage == "generation":
            token.cancel("cancel during source generation")

    with pytest.raises(WorkerProcessError, match="child source owner observed cancellation"):
        run_in_worker_process(
            function=mesh_job_entry, snapshot=None, project_override=_WaitingSourceProject(),
            kwargs={"settings": MeshSettings.create(.25, strategy="auto", element_order="linear"),
                    "model_hash": "child-mesh-test"},
            token=token, progress=progress)


def test_regional_source_job_keeps_the_parent_token_and_progress(monkeypatch):
    from dataclasses import replace

    from anyfem import mesh_general_update as general
    from anyfem.mesh_jobs import RegionalJobInput, run_mesh_job
    from anyfem.native_meshing import NativeMeshCancelled
    from test_mesh_general_update import panel

    project, _, _, _ = panel("extruded")
    project.native_mesh_settings = None
    token = _cancellation_token()
    stages = []

    def generation(self, *args, cancellation_check, _source_cancellation, **kwargs):
        assert _source_cancellation is token.geometry_cancellation
        assert not _source_cancellation()
        cancellation_check("mesh element generation")
        assert _source_cancellation()
        cancellation_check("final source check")

    def report(stage, message, fraction):
        stages.append(stage)
        if stage == "generation":
            token.cancel("regional source cancelled")

    plan = SimpleNamespace(is_noop=False, patched_face=None, reuse_candidates=())
    monkeypatch.setattr(general, "plan_general_update", lambda *args, **kwargs: plan)
    monkeypatch.setattr(general.rm, "_decode", lambda _: object())
    monkeypatch.setattr(general, "_published_mesh_digest", lambda _: "parent")
    monkeypatch.setattr(type(project), "generate_mesh", generation)
    request = RegionalJobInput({"schema": general.SCHEMA, "mesh": "parent"}, {}, 0, 0)
    settings = replace(MeshSettings.create(.25, strategy="auto", element_order="linear"), regional=request)
    with pytest.raises(NativeMeshCancelled, match="regional source cancelled"):
        run_mesh_job(project, "regional-mesh", settings, report, token)
    assert "preparation" in stages and "generation" in stages
