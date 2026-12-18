"""Development comparison with ANYmesher's imprinted spline wall, including CONNECT."""
from copy import deepcopy

import pytest
from anygeometry import GeometryError, apply_imprint, plan_imprint, query_intersection, to_dict
from anymesher.errors import MeshError

from anyfem import Project, steel
from anyfem.mesh_execution import MeshExecutionPolicy
from anyfem.mesh_jobs import MeshSettings, _exception_diagnostic, run_mesh_job
from anyfem.native_meshing import NativeMeshSettings, NativeMeshingCancellation


def mixed():
    project = Project("imprinted spline")
    geometry = project.geometry
    support = geometry.add_plate(geometry.add_points(
        ((0, 0, 0), (3, 0, 0), (3, 2, 0), (0, 2, 0))))
    start, control, end = geometry.add_points(
        ((0.5, 0.5, 0.0), (1.5, 1.5, 0.0), (2.5, 0.5, 0.0)))
    spline = geometry.add_spline(start, (control,), end)
    wall = geometry.extrude((spline,), (0.0, 0.0, 1.0))[0]
    geometry.add_sheet((support,))
    geometry.add_sheet((wall,))
    result = query_intersection(geometry, geometry.handle("face", support),
                                geometry.handle("face", wall))
    apply_imprint(geometry, plan_imprint(geometry, result, policy="connect"), policy="connect")
    project.add_material(steel("S355", .01))
    project.add_plate_section("plate", .01, "S355")
    project.assign_plates(tuple(geometry.faces), "plate")
    return project


@pytest.mark.parametrize("entry", ["project", "job"])
@pytest.mark.parametrize("error", [None, .0025])
def test_mixed_refusal(entry, error, monkeypatch):
    import anymesher

    project = mixed()
    assert sorted(project.geometry.faces) == [2, 3, 4]
    assert project.automatic_source_mesh_candidate("auto", "linear")
    options = {} if error is None else {"geometry_approximation_error": error}
    if entry == "job" and options:
        project.native_mesh_settings = NativeMeshSettings.create(.25, parameters=options)

    def state():
        return deepcopy((to_dict(project.geometry), project.section_assignments,
                         project.mesh_numbering, project.mesh_records))

    before = state()
    calls = []
    qualify = anymesher.qualify_model_closure_source_publication

    def observe(source, closure, **kwargs):
        assert source is project.geometry
        assert not closure.working_model.attachments
        calls.append(closure)
        return qualify(source, closure, **kwargs)

    monkeypatch.setattr(anymesher, "qualify_model_closure_source_publication", observe)
    with pytest.raises((GeometryError, MeshError)) as refusal:
        if entry == "job":
            settings = MeshSettings.create(.25, strategy="auto", element_order="linear",
                                           execution_policy=MeshExecutionPolicy.off())
            run_mesh_job(project, "model", settings, lambda *_: None, NativeMeshingCancellation())
        else:
            project.generate_mesh(.25, strategy="auto", order="linear",
                                  execution_policy=MeshExecutionPolicy.off(), **options)
    details = _exception_diagnostic(refusal.value)
    print(entry, error, details.get("stage"), details["type"], details["message"])
    assert state() == before
    assert project._mesh_preparation_cache is project._mesh_preparation_qualification is None
    assert len(calls) == 1
    assert calls[0].working_model.attachments
    assert "automatic_fallback" not in project._last_mesh_execution
    if error is None:
        assert details["stage"] == "automatic approximation"
        assert "clearance" in details["message"]
    else:
        assert details["stage"] == "generation"
        assert "planar source curve family" in details["message"]


@pytest.mark.parametrize("error", [None, .0025])
def test_imprinted_deck_component_refuses_without_publishing(error):
    from anyfem.native_meshing import ComponentUpdateKind
    from anyfem.native_meshing_backend import NativeProjectMeshingSession

    project = mixed()
    geometry = project.geometry
    sheet, = (key for key, value in geometry.sheets.items()
              if {geometry.face_uses[i].face_id for i in value.face_use_ids} == {3, 4})
    component = geometry.handle("sheet", sheet)
    before = deepcopy((to_dict(geometry), project.section_assignments,
                       project.mesh_numbering, project.mesh_records))
    parameters = {} if error is None else {"geometry_approximation_error": error}
    settings = NativeMeshSettings.create(.25, backend="automatic", parameters=parameters)
    with NativeProjectMeshingSession(project, settings, max_background_jobs=1) as session:
        assert session.request_remesh(component) == (component,)
        assert session.runtime.wait_for_idle(timeout=180)
        events = session.runtime.poll_events()
        print(error, [(e.kind, e.backend, e.message) for e in events])
        assert session.runtime.publication(component) is None
        assert events[-1].kind == ComponentUpdateKind.FAILED
        assert "during generation" in events[-1].message
        assert "owner-proved cell authority" in events[-1].message
    assert (to_dict(geometry), project.section_assignments,
            project.mesh_numbering, project.mesh_records) == before
