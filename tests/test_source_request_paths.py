"""Full mesh requests and refusal boundaries shared by the workbench and workers."""
from copy import deepcopy

import pytest
import anymesher
from anygeometry import to_dict
from anymesher.errors import MeshError

from anyfem.mesh_jobs import MeshSettings, _exception_diagnostic
from anyfem.model.project import ProjectError
from anyfem.native_meshing import NativeMeshCancelled, NativeMeshSettings, NativeMeshingCancellation
from anyfem.native_meshing_backend import NativeProjectMeshingSession
from test_mesh_general_update import panel
from test_mesh_publication_numbers import plates
from test_native_meshing_backend import _component_request


def test_workbench_bound_and_refused_update_keep_numbered_parent():
    app, _, _ = plates()
    parent = app.generate_mesh(.5, strategy="auto", geometry_approximation_error=.0025)
    project = app.project
    assert dict(project.native_mesh_settings.parameters)["geometry_approximation_error"] == .0025
    assert project._last_mesh_preparation["geometry_approximation_error"] == .0025
    state = deepcopy((project.mesh_numbering, project.mesh_records, project.section_assignments))
    for action in (app.update_mesh, app.update_mesh_async, app.preview_regional_update):
        with pytest.raises(ValueError, match="full mesh generation"):
            action(.4, geometry_approximation_error=.001)
    assert app.mesh is parent
    assert (project.mesh_numbering, project.mesh_records, project.section_assignments) == state


def test_automatic_component_qualifies_before_predicted_native_generation(monkeypatch):
    import anyfem.native_meshing_backend as backend

    project, _, face, _ = panel("nurbs")
    settings = NativeMeshSettings.create(.25, backend="automatic")
    component = project.geometry.handle("sheet", next(iter(project.geometry.sheets)))
    issued = []
    qualify = anymesher.qualify_model_closure_source_publication

    def observe(source, closure, **kwargs):
        issued.append(closure)
        return qualify(source, closure, **kwargs)

    def stop(working, **options):
        assert options["face_ids"] == (face,)
        assert "geometry_approximation_error" not in options
        assert len(issued) == 1 and issued[0].working_model is working
        raise MeshError("owner refused selected cells")

    monkeypatch.setattr(anymesher, "qualify_model_closure_source_publication", observe)
    monkeypatch.setattr(backend, "generate_hybrid_mesh_result", stop)
    before = to_dict(project.geometry)
    with NativeProjectMeshingSession(project, settings) as session:
        request = _component_request(session, component, settings=settings)
        with pytest.raises(MeshError, match="owner refused") as failure:
            session.generate_component(request)
        assert _exception_diagnostic(failure.value)["stage"] == "generation"
        assert to_dict(project.geometry) == before
        project.geometry.add_point(5, 6, 7)
        edited = to_dict(project.geometry)
        with pytest.raises(RuntimeError, match="stale result"):
            session.generate_component(request)
        assert len(issued) == 1
        assert to_dict(project.geometry) == edited


def test_fresh_qualification_refusal_and_cancellation_preserve_active_baseline(monkeypatch):
    project, _, _, _ = panel("extruded")
    project.native_mesh_settings = None
    session = project.mesh_session()
    settings = MeshSettings.create(.25, strategy="auto", element_order="linear")
    parent = session.generate_mesh(settings)
    baseline = project.mesh_records[session.mesh_record_id].summary["regional_baseline"]
    assert baseline

    def state():
        return deepcopy((project.mesh_numbering, project.mesh_records,
                         project.section_assignments, to_dict(project.geometry)))

    before = state()
    monkeypatch.delattr(anymesher, "qualify_model_closure_source_publication")
    with pytest.raises(ProjectError, match="curved source publication"):
        session.generate_mesh(settings)
    assert session.mesh is parent and state() == before
    token = NativeMeshingCancellation()
    token.cancel()
    with pytest.raises(NativeMeshCancelled):
        session.generate_mesh(settings, cancellation=token)
    assert session.mesh is parent and state() == before


def test_workbench_async_captures_bound_without_forcing_controls(monkeypatch):
    from test_mesh_publication_numbers import Workbench

    project, _, _, _ = panel("nurbs")
    project.native_mesh_settings = None
    project.element_order = "linear"
    app = Workbench(project)
    queued = []
    monkeypatch.setattr(app.mesh_task_manager, "submit", lambda *args: queued.append(args))
    record = app.generate_mesh_async(.25, strategy="auto", geometry_approximation_error=.0025)
    (job, snapshot, settings), = queued
    assert job == record.id
    assert settings.controls is settings.structured_controls is settings.automation is None
    stored = snapshot.thaw().native_mesh_settings
    assert dict(stored.parameters)["geometry_approximation_error"] == .0025
    assert not any(k.startswith(("native_", "structured_")) for k, _ in stored.parameters)


def test_project_rejects_source_edit_between_generation_and_remap(monkeypatch):
    from types import SimpleNamespace
    from anymesher import Mesh

    project, _, _, _ = panel("nurbs")
    state = deepcopy((project.mesh_numbering, project.section_assignments, project.mesh_records))
    edited = []

    def change_source(working, **kwargs):
        assert working is not project.geometry
        project.geometry.add_point(5, 6, 7)
        edited.append(to_dict(project.geometry))
        return SimpleNamespace(mesh=Mesh())

    monkeypatch.setattr(anymesher, "generate_automatic_mesh_result", change_source)
    with pytest.raises(ProjectError, match="stale result rejected"):
        project.generate_mesh(.25, strategy="quad_first", geometry_approximation_error=.0025)
    assert edited == [to_dict(project.geometry)]
    assert project._mesh_preparation_cache is project._mesh_preparation_qualification is None
    assert (project.mesh_numbering, project.section_assignments, project.mesh_records) == state


def test_automatic_refuses_unavailable_source_query_before_connect(monkeypatch):
    import anymesher.material_source_transfer as routing

    project, _, _, _ = panel("nurbs")
    project.native_mesh_settings = None
    before = to_dict(project.geometry)
    monkeypatch.delattr(routing, "requires_material_source_transfer")
    with pytest.raises(ProjectError, match="routing query"):
        project.generate_mesh(.25, strategy="auto", order="linear")
    assert to_dict(project.geometry) == before
    assert project._mesh_preparation_cache is None
