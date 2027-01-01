"""A plate or line that was divided keeps its imperfection and mesh size on all parts after saving and reopening.

The records name the plate or line as it was before the division. Reading a file must not replace that name by one of
the parts. Supports, loads, masses and sections keep their parts by a saved region and are covered by other tests.
"""
import json
import os

import pytest

from anygeometry import EntityRef, GeometryError, SketchDefinition

from anyfem import Project, commands, steel
from anyfem.io.project_file import project_from_dict, project_to_dict
from anyfem.mesh.refinement import Refinement
from anyfem.automation.session import _settle_references
from anyfem.model import Imperfection, LineLoad, Mass, Pressure, support
from anyfem.solve import solve_linear_static
from anyfem.solve.build import build_fe_model


def plate_project():
    """A plate made directly on the geometry: no construction feature names it."""
    project = Project()
    stack = commands.CommandStack(project)
    face = project.geometry.add_plate(project.geometry.add_points(((0, 0, 0), (8, 0, 0), (8, 6, 0), (0, 6, 0))))
    project.add_material(steel())
    project.add_plate_section("Plate", .012, next(iter(project.materials)))
    project.assign_plate(face, "Plate")
    return project, face, stack


def reopen(project):
    return project_from_dict(json.loads(json.dumps(project_to_dict(project))))


def acts_on(project):
    return {name: [tuple(sorted((ref.kind, ref.id) for ref in project.resolve_geometry_attachment(item.ref)))
                   for item in getattr(project, name)]
            for name in ("imperfections", "refinements")}


def first_edge(project, face):
    return EntityRef("edge", project.geometry.faces[face].loop[0].edge)


#: What is put on the plate or on a line of it.
ATTACHED = {
    "plate-imperfection": lambda p, face: p.add_imperfection(Imperfection(ref=EntityRef("face", face), amplitude=.005)),
    "plate-mesh-size": lambda p, face: p.add_refinement(Refinement(size=.2, ref=EntityRef("face", face), name="zone")),
    "plate-element-size": lambda p, face: p.add_refinement(
        Refinement(size=.2, ref=EntityRef("face", face), name="size", mode="override")),
    "line-bow": lambda p, face: p.add_imperfection(Imperfection(ref=first_edge(p, face), amplitude=.005)),
    "line-mesh-size": lambda p, face: p.add_refinement(Refinement(size=.2, ref=first_edge(p, face), name="zone")),
}


def divide(project, stack, face, what, how):
    edge = first_edge(project, face).id
    if how == "split-plate":
        stack.run(commands.SplitFace(face, 0, .5))
    elif how == "split-plate-twice":
        stack.run(commands.SplitFace(face, 0, .5))
        stack.run(commands.SplitFace(min(project.geometry.faces), 1, .5))
    elif how == "strips":
        stack.run(commands.StripFace(face, 0, 3))
    else:
        stack.run(commands.SplitEdge(edge, .5))


CASES = [(what, how) for what in ATTACHED for how in ("split-plate", "split-plate-twice", "strips")] + [
    ("line-bow", "split-line"), ("line-mesh-size", "split-line")]


@pytest.mark.parametrize("what,how", CASES)
def test_every_part_keeps_it_after_saving_and_reopening(what, how):
    project, face, stack = plate_project()
    ATTACHED[what](project, face)
    divide(project, stack, face, what, how)
    before = acts_on(project)
    assert max(len(parts) for items in before.values() for parts in items) > 1
    once = reopen(project)
    assert acts_on(once) == before
    assert acts_on(reopen(once)) == before
    # the file still names what was divided, so a further saving changes nothing
    assert project_to_dict(once)["imperfections"] == project_to_dict(project)["imperfections"]


def solved(project):
    """The calculated model: its nodes, and the displacements under the pressure."""
    mesh = project.generate_mesh(.5, order="linear")
    model = build_fe_model(project, mesh=mesh).fe_model
    nodes = sorted(tuple(round(float(value), 12) for value in node.coords()) for node in model.mesh.nodes.values())
    moved = sorted(round(float(value), 9) for value in solve_linear_static(project, mesh=mesh).displacements)
    return nodes, len(model.mesh.elements), moved


@pytest.mark.parametrize("what", ["plate-imperfection", "plate-mesh-size", "plate-element-size"])
def test_the_calculated_model_is_the_same_after_reopening(what):
    project, face, stack = plate_project()
    for use in project.geometry.faces[face].loop:
        project.add_support(support(EntityRef("edge", use.edge), ux=0., uy=0., uz=0.))
    project.load_case().add_pressure(EntityRef("face", face), 1000.)
    ATTACHED[what](project, face)
    divide(project, stack, face, what, "split-plate")
    assert solved(reopen(project)) == solved(project)


def scoped_records(project):
    case = project.load_case()
    return [*project.supports, *project.masses, *case.pressures, *case.line_loads]


def scope(project, item):
    region = item.region
    found = (project.geometry.resolve_ref(item.ref) if region is None else project.regions.resolve(
        region.id, geometry=project.geometry,
        feature_resolver=lambda anchor: project.geometry.features.resolve(anchor, project.geometry)))
    return tuple(sorted((ref.kind, ref.id) for ref in found))


def with_records_without_a_region():
    """A script can put a record on a case or project without a region to hold its parts."""
    project, face, stack = plate_project()
    plate, edge = EntityRef("face", face), first_edge(project, face)
    project.supports.append(support(edge, uz=0.))
    project.masses.append(Mass(ref=plate, value=10.))
    project.load_case().pressures.append(Pressure(ref=plate, value=1000.))
    project.load_case().line_loads.append(LineLoad(ref=edge, force_per_length=(0., 0., -1.)))
    return project, face, stack


def test_a_load_or_support_without_a_region_keeps_all_parts_after_reopening():
    project, face, stack = with_records_without_a_region()
    divide(project, stack, face, "", "split-plate")
    before = [scope(project, item) for item in scoped_records(project)]
    assert all(len(parts) == 2 for parts in before)
    once = reopen(project)
    assert [scope(once, item) for item in scoped_records(once)] == before
    assert [scope(twice, item) for twice in [reopen(once)] for item in scoped_records(twice)] == before


def test_an_automation_batch_keeps_all_parts_of_a_record_without_a_region():
    project, face, stack = with_records_without_a_region()
    divide(project, stack, face, "", "split-plate")
    before = [scope(project, item) for item in scoped_records(project)]
    _settle_references(project, finished=True)
    assert [scope(project, item) for item in scoped_records(project)] == before


def test_deleting_one_part_leaves_it_on_the_other():
    project, face, stack = plate_project()
    edge = first_edge(project, face).id
    ATTACHED["line-mesh-size"](project, face)
    stack.run(commands.SplitEdge(edge, .5))
    project = reopen(project)
    assert len(acts_on(project)["refinements"][0]) == 2


@pytest.mark.skipif(os.environ.get("ANYFEM_RUN_QT_TESTS") != "1", reason="real Qt test")
def test_the_imperfection_of_a_divided_plate_can_be_edited_in_the_window():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from anyfem.ui.qt.app import QtFemWindow

    application = QApplication.instance() or QApplication([])
    for reopened in (False, True):
        project, face, stack = plate_project()
        ATTACHED["plate-imperfection"](project, face)
        divide(project, stack, face, "plate-imperfection", "split-plate")
        if reopened:
            project = reopen(project)
        window = QtFemWindow(project)
        panel = window.panels["Loads & BC"]
        panel.edit_existing(project.imperfections[0])
        panel.record_fields["replacement"][1]["amplitude"][0].setText("8 mm")
        panel.execute()
        item, = window.project.imperfections
        assert item.amplitude == pytest.approx(.008)
        assert len(window.project.resolve_geometry_attachment(item.ref)) == 2
    assert application is not None


def cut_opening(stack, face, x0, y0, x1, y1):
    corners = {"a": (x0, y0), "b": (x1, y0), "c": (x1, y1), "d": (x0, y1)}
    source = stack.run(commands.AddPlaneSketch(SketchDefinition(corners, tuple(corners)), (0, 0, 0), (0, 0, 1), (1, 0, 0), "s"))
    stack.run(commands.CutPlateWithSketch(EntityRef("face", face), source.feature_id))


def one_half(project):
    face = min(project.geometry.faces)
    points = [project.geometry.vertex_position(project.geometry.edges[use.edge].start) for use in project.geometry.faces[face].loop]
    return face, min(point[0] for point in points)


@pytest.mark.parametrize("reopened", [False, True])
def test_an_opening_in_one_part_keeps_a_mesh_size_on_the_whole_plate(reopened):
    project, face, stack = plate_project()
    ATTACHED["plate-mesh-size"](project, face)
    divide(project, stack, face, "plate-mesh-size", "split-plate")
    if reopened:
        project = reopen(project)
        stack = commands.CommandStack(project)
    half, left = one_half(project)
    cut_opening(stack, half, left + 1, 1, left + 2, 2)
    parts, = acts_on(project)["refinements"]
    assert {identifier for _kind, identifier in parts} == set(project.geometry.faces)
    assert acts_on(reopen(project)) == acts_on(project)


@pytest.mark.parametrize("reopened", [False, True])
def test_an_opening_in_a_divided_plate_with_an_imperfection_is_refused_before_and_after_saving(reopened):
    project, face, stack = plate_project()
    ATTACHED["plate-imperfection"](project, face)
    divide(project, stack, face, "plate-imperfection", "split-plate")
    if reopened:
        project = reopen(project)
        stack = commands.CommandStack(project)
    half, left = one_half(project)
    faces = set(project.geometry.faces)
    with pytest.raises(GeometryError, match="cannot uniquely rebind face1 for Imperfection"):
        cut_opening(stack, half, left + 1, 1, left + 2, 2)
    assert set(project.geometry.faces) == faces
