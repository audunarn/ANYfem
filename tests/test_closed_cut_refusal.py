"""A flat plate that goes through the middle of a curved free-form plate cannot be meshed yet: the program says so at once.

Before, the mesher got such a model and refused it after up to 39 minutes, in words that name no plate."""
import time

import pytest
from anygeometry import EntityRef
from anygeometry.nurbs import CurveOnSurface, NurbsCurve, NurbsSurface

from anyfem.application.controller import default_project
from anyfem.commands import CommandStack, DeleteEntity
from anyfem.model import project as project_module
from anyfem.model.project import ProjectError
from anyfem.model.sections import rectangular_bar

KNOTS = (0.,) * 5 + (1.,) * 5
CHART = ((0., 0.), (1., 0.), (1., 1.), (0., 1.))


def dome(project):
    """4 x 4 m, its four edges at z = 0, its top about 1.2 m above them."""
    surface = NurbsSurface(4, 4, KNOTS, KNOTS, tuple(tuple(
        (float(i), float(j), 1.6 if 0 < i < 4 and 0 < j < 4 else 0.) for j in range(5)) for i in range(5)))
    model = project.geometry
    points = model.add_points([tuple(map(float, surface.evaluate(*at))) for at in CHART])
    edges = [model.add_curve(points[i], points[(i + 1) % 4], CurveOnSurface(
        surface, NurbsCurve(1, (0., 0., 1., 1.), (CHART[i], CHART[(i + 1) % 4])))) for i in range(4)]
    face = model.add_face(edges, surface=surface)
    project.assign_plate(face, "plate")
    return face


def flat(project, *corners):
    face = project.geometry.add_plate(project.geometry.add_points(corners))
    project.assign_plate(face, "plate")
    return face


def deck(project, z=.6, low=-1., high=5.):
    return flat(project, (low, low, z), (high, low, z), (high, high, z), (low, high, z))


@pytest.fixture
def mesher_is_not_asked(monkeypatch):
    stage_of = project_module.source_stage

    def asked(stage, *arguments, **options):
        if stage == "uncut source qualification":       # comes before the connections are planned
            return stage_of(stage, *arguments, **options)
        raise AssertionError("the mesher got the model")
    monkeypatch.setattr(project_module, "source_stage", asked)


def stiffener(project):
    model = project.geometry
    project.add_beam_section(rectangular_bar("bar", .1, .01, next(iter(project.materials))))
    edge = model.add_line(*model.add_points(((-1., 4.6, .6), (5., 4.6, .6))))
    model.add_member([edge])
    project.assign_beam(edge, "bar")


def bulkhead(project):
    flat(project, (4.5, -2., -1.), (4.5, 6., -1.), (4.5, 6., 3.), (4.5, -2., 3.))


@pytest.mark.parametrize("beside, options", [
    (None, {}), (stiffener, {}), (bulkhead, {}), (stiffener, {"strategy": "auto", "order": "linear"}), (stiffener, {"strategy": "native"})])
def test_a_deck_through_a_dome_is_refused_by_name_before_the_mesher(mesher_is_not_asked, beside, options):
    project = default_project()
    gone = deck(project, 9.)
    curved, level = dome(project), deck(project)
    CommandStack(project).run(DeleteEntity(EntityRef("face", gone)))  # the numbers in the working model are then not those of the project
    if beside is not None:
        beside(project)
    began = time.perf_counter()
    with pytest.raises(ProjectError) as refusal:
        project.generate_mesh(.5, **options)
    text = str(refusal.value)
    assert f"plate {level} goes through the curved plate {curved} " in text
    assert "cannot be meshed yet" in text
    assert time.perf_counter() - began < 60.


def test_a_part_meshed_by_itself_is_refused_too(monkeypatch):
    from types import SimpleNamespace

    import anyfem.native_meshing_backend as backend
    from anyfem.native_meshing import CertificationMode, MeshBackend, NativeMeshingCancellation, NativeMeshSettings

    def asked(*arguments, **options):
        raise AssertionError("the mesher got the model")
    monkeypatch.setattr(backend, "_call_naming_source_faces", asked)
    monkeypatch.setattr(backend, "source_stage", asked)
    project = default_project()
    curved, level = dome(project), deck(project)
    sheets = sorted(project.geometry.sheets)
    flat(project, (10., 0., 0.), (11., 0., 0.), (11., 1., 0.), (10., 1., 0.))
    other = next(iter(set(project.geometry.sheets) - set(sheets)))
    project.add_beam_section(rectangular_bar("bar", .1, .01, next(iter(project.materials))))
    edge = project.geometry.add_line(*project.geometry.add_points(((10., 10., 0.), (12., 10., 0.))))
    member = project.geometry.add_member([edge])
    project.assign_beam(edge, "bar")
    project.set_native_triangulation_backend("python")
    settings = NativeMeshSettings.create(1., element_order="linear", backend="native", certification_mode="interactive",
                                         parameters={"geometry_approximation_error": .01, "recombine": False})
    with backend.NativeProjectMeshingSession(project, settings, max_background_jobs=1) as session:
        def request_of(kind, identifier):
            component = project.geometry.handle(kind, identifier)
            return SimpleNamespace(cancellation=NativeMeshingCancellation(), snapshot=session.capture_component(component),
                                   component=component, settings=settings, controls=(), backend=MeshBackend.NATIVE,
                                   certification_mode=CertificationMode.INTERACTIVE, changes=None)

        for sheet in sheets:
            with pytest.raises(ProjectError, match=f"plate {level} goes through the curved plate {curved} "):
                session.generate_component(request_of("sheet", sheet))
        # a beam or a plate that has no part in the cut can be meshed by itself
        for part in (("member", member), ("sheet", other)):
            with pytest.raises(AssertionError, match="the mesher got the model"):
                session.generate_component(request_of(*part))


def reaches_the_mesher(project):
    with pytest.raises(AssertionError, match="the mesher got the model"):
        project.generate_mesh(.5)


@pytest.mark.parametrize("parts", [(dome,), (deck,), (dome, lambda p: deck(p, 3.)),
                                   (dome, lambda p: deck(p, .6, 10., 14.))])
def test_other_models_go_to_the_mesher_as_before(mesher_is_not_asked, parts):
    project = default_project()
    for part in parts:
        part(project)
    reaches_the_mesher(project)
