"""A drawn opening that crosses a plate's edge: only the part on the plate is cut, and the result meshes and carries loads.

Owner decision 2026-12-30. The geometry itself is tested in ANYgeometry (tests/test_opening_over_edge.py).
"""
from importlib.util import find_spec
import json

import numpy as np
import pytest

from anygeometry import EntityRef, SketchDefinition, SketchEntity, SketchWire

if find_spec("anygeometry._opening_over_edge") is None:
    pytest.skip("needs an ANYgeometry that cuts openings over an edge", allow_module_level=True)

from shapely.geometry import LineString, Point, Polygon, box  # noqa: E402

from anyfem import Project, commands, solve_linear_static, steel  # noqa: E402
from anyfem.io.project_file import project_from_dict, project_to_dict  # noqa: E402
from anyfem.mesh.refinement import Refinement  # noqa: E402
from anyfem.model import BeamSection, support  # noqa: E402
from anyfem.solve.build import build_fe_model  # noqa: E402

PLATE = box(0, 0, 8, 6)
PLANE = {"plane": {"origin": [0, 0, 0], "normal": [0, 0, 1], "x_axis": [1, 0, 0]}}


def polygon(*points):
    names = [f"p{i}" for i in range(len(points))]
    return SketchDefinition(dict(zip(names, points)), tuple(names)), Polygon(points)


def rectangle(x0, y0, x1, y1):
    return polygon((x0, y0), (x1, y0), (x1, y1), (x0, y1))


def circle(x, y, r):
    return (SketchDefinition(points={"c": (x, y), "r": (x+r, y)}, version=2, entities=(SketchEntity("k", "circle", ("c", "r")),),
                             wires=(SketchWire("opening", ("k",), True),)), Point(x, y).buffer(r, quad_segs=5000))


def slot(x, y, half, r, turned=False):
    at = (lambda u, v: (x-v, y+u)) if turned else (lambda u, v: (x+u, y+v))
    points = {"a": at(-half, -r), "b": at(half, -r), "m": at(half+r, 0), "c": at(half, r), "d": at(-half, r), "n": at(-half-r, 0)}
    return (SketchDefinition(points=points, version=2, entities=(
        SketchEntity("low", "line", ("a", "b")), SketchEntity("right", "arc", ("b", "m", "c")),
        SketchEntity("high", "line", ("c", "d")), SketchEntity("left", "arc", ("d", "n", "a"))),
        wires=(SketchWire("opening", ("low", "right", "high", "left"), True),)),
        LineString([at(-half, 0), at(half, 0)]).buffer(r, quad_segs=5000))


CASES = {
    "rectangle-edge": (rectangle(3, -1, 5, 1.5), 1), "rectangle-corner": (rectangle(7, 5, 9, 7), 1),
    "rectangle-across": (rectangle(3, -1, 4, 7), 2),
    "polygon-edge": (polygon((2.5, -1), (5.5, -1), (4, 2)), 1), "polygon-corner": (polygon((7, 7), (6.5, 4.5), (9, 5)), 1),
    "polygon-across": (polygon((-1, 2.5), (9, 3), (9, 4), (-1, 3.5)), 2),
    "circle-edge": (circle(4, 0, 1.2), 1), "circle-corner": (circle(8, 6, 1.2), 1), "circle-across": (circle(4, 3, 3.4), 2),
    "slot-edge": (slot(4, 0, 1, .5, True), 1), "slot-corner": (slot(8, 6, 1, .5), 1), "slot-across": (slot(4, 3, 4, .5, True), 2),
}


def plate_project(authored=False):
    project = Project()
    stack = commands.CommandStack(project)
    corners = ((0, 0, 0), (8, 0, 0), (8, 6, 0), (0, 6, 0))
    if authored:
        for corner in corners:
            stack.run(commands.AddPoint(*corner))
        stack.run(commands.AddPlate(tuple(sorted(project.geometry.vertices))))
        face = next(iter(project.geometry.faces))
    else:
        face = project.geometry.add_plate(project.geometry.add_points(corners))
    project.add_material(steel())
    project.add_plate_section("Plate", .012, next(iter(project.materials)))
    project.assign_plate(face, "Plate")
    return project, face, stack


def cut(stack, face, definition, name="Opening"):
    source = stack.run(commands.AddPlaneSketch(definition, (0, 0, 0), (0, 0, 1), (1, 0, 0), name))
    return source, stack.run(commands.CutPlateWithSketch(EntityRef("face", face), source.feature_id))


def edge_at(project, a, b):
    """The edge or edges that lie on a side of the plate."""
    made = []
    line = LineString([a, b])
    for identifier, edge in project.geometry.edges.items():
        ends = [project.geometry.vertex_position(v)[:2] for v in (edge.start, edge.end)]
        if all(line.distance(Point(*end)) < 1e-9 for end in ends):
            made.append(identifier)
    return made


def elements(mesh, face=None):
    chosen = mesh.shells if face is None else {i: mesh.shells[i] for i in mesh.elements_of_face[face]}
    return [Polygon([mesh.nodes[node][:2] for node in item[:4 if len(item) in (4, 8, 9) else 3]]) for item in chosen.values()]


def now(project, reference):
    return project.geometry.resolve_ref(reference)


@pytest.mark.parametrize("name", CASES)
def test_the_part_on_the_plate_is_cut_and_the_mesh_follows_the_notch(name):
    (definition, shape), count = CASES[name]
    project, face, stack = plate_project()
    root = EntityRef("face", face)
    project.load_case().add_pressure(root, 1000.)
    cut(stack, face, definition)
    pieces = [ref.id for ref in now(project, root)]
    assert len(pieces) == count and set(project.geometry.faces) == set(pieces)
    assert project.face_sections == {piece: "Plate" for piece in pieces}
    mesh = project.generate_mesh(.5)
    left = PLATE.difference(shape)
    parts = [part for part in getattr(left, "geoms", [left])]
    assert len(parts) == count
    made = elements(mesh)
    # straight sides are followed exactly; along an arc the elements have chords, no more than their depth away
    round_part = any(entity.kind != "line" for entity in definition.entities)
    assert sum(item.area for item in made) == pytest.approx(left.area, rel=.02 if round_part else 1e-9)
    assert all(item.is_valid and left.buffer(.06 if round_part else 1e-7).covers(item) for item in made)
    drawn = [np.asarray(mesh.nodes[node][:2]) for piece in pieces for loop in (project.geometry.faces[piece].loop,)
             for use in loop for node in mesh.nodes_of_edge[use.edge]]
    on_notch = [point for point in drawn if PLATE.contains(Point(*point))]
    assert on_notch and max(shape.boundary.distance(Point(*point)) for point in on_notch) < 1e-6
    # the pressure acts on all pieces
    built = build_fe_model(project, mesh, require_supports=False)
    assert pressure_force(built, mesh) == pytest.approx(1000.*sum(item.area for item in made), rel=1e-6)


def line_force(built):
    """The sum of the applied nodal forces in z."""
    return sum(float(item[2]) for item in built.load_case.nodal_loads.values())


def pressure_force(built, mesh):
    areas = dict(zip(mesh.shells, (item.area for item in elements(mesh))))
    return sum(abs(float(value))*areas[identifier] for identifier, value in built.load_case.pressure_loads.items())


def loaded_plate(authored, beam):
    project, face, stack = plate_project(authored)
    low, = edge_at(project, (0, 0), (8, 0))
    high, = edge_at(project, (0, 6), (8, 6))
    if beam:
        project.add_beam_section(BeamSection(name="bar", profile="Flatbar", material=next(iter(project.materials)),
                                             flange_width=.1, flange_thickness=.02, web_direction=(0., 0., 1.)))
        project.assign_beam(low, "bar")
    project.add_support(support(EntityRef("edge", high), ux=0., uy=0., uz=0., rx=0., ry=0., rz=0.))
    project.load_case().add_line_load(EntityRef("edge", low), (0., 0., -100.))
    return project, face, stack, EntityRef("edge", low)


@pytest.mark.parametrize("authored", [False, True])
@pytest.mark.parametrize("beam", [False, True])
def test_a_line_load_on_the_cut_edge(authored, beam):
    project, face, stack, low = loaded_plate(authored, beam)
    (definition, _shape), _count = CASES["rectangle-edge"]
    cut(stack, face, definition)
    parts = now(project, low)
    assert len(parts) == 3
    mesh = project.generate_mesh(.5)
    built = build_fe_model(project, mesh)
    # the beam spans the notch and still carries the load there; without a beam nothing is there to carry it
    assert line_force(built) == pytest.approx(-100.*(8 if beam else 6))
    assert [bool(mesh.nodes_of_edge.get(part.id)) for part in parts] == [True, beam, True]
    assert (len(mesh.beams) > 0) == beam
    solution = solve_linear_static(project, mesh=mesh)
    assert solution is not None


def test_supports_and_mesh_sizes_on_the_cut_edge():
    project, face, stack = plate_project()
    low, = edge_at(project, (0, 0), (8, 0))
    project.add_support(support(EntityRef("edge", low), ux=0., uy=0., uz=0., rx=0., ry=0., rz=0.))
    project.refinements.append(Refinement(size=.2, ref=EntityRef("edge", low)))
    project.load_case().add_pressure(EntityRef("face", face), 1000.)
    cut(stack, face, CASES["rectangle-edge"][0][0])
    mesh = project.generate_mesh(.5)
    built = build_fe_model(project, mesh)
    held = {node for node, point in mesh.nodes.items() if abs(point[1]) < 1e-9}
    assert held and all(not 3+1e-9 < mesh.nodes[node][0] < 5-1e-9 for node in held)
    assert solve_linear_static(project, mesh=mesh) is not None and built is not None


def test_what_acts_only_on_the_part_cut_away_is_an_error():
    project, face, stack = plate_project()
    corner = next(v for v in project.geometry.vertices if tuple(project.geometry.vertex_position(v)) == (8., 6., 0.))
    project.load_case().add_point_load(EntityRef("vertex", corner), force=(0., 0., -1.))
    cut(stack, face, CASES["rectangle-corner"][0][0])
    mesh = project.generate_mesh(.5)
    with pytest.raises(ValueError):
        build_fe_model(project, mesh, require_supports=False)


@pytest.mark.parametrize("authored", [False, True])
def test_edit_undo_redo_save_and_reload(authored):
    project, face, stack = plate_project(authored)
    root = EntityRef("face", face)
    low, = edge_at(project, (0, 0), (8, 0))
    project.load_case().add_pressure(root, 1000.)
    project.load_case().add_line_load(EntityRef("edge", low), (0., 0., -100.))
    shapes = [rectangle(3, -1, 4, 2), rectangle(3, -1, 4, 7), rectangle(5, 2, 6, 3), rectangle(4, -1, 6, 7), rectangle(4, -1, 6, 1)]
    source, _cut = cut(stack, face, shapes[0][0])

    def check(model, shape):
        pieces = [ref.id for ref in now(model, root)]
        left = PLATE.difference(shape)
        assert set(model.geometry.faces) == set(pieces) and len(pieces) == len(getattr(left, "geoms", [left]))
        assert model.face_sections == {piece: "Plate" for piece in pieces}
        mesh = model.generate_mesh(.5)
        assert sum(item.area for item in elements(mesh)) == pytest.approx(left.area, rel=1e-9)
        built = build_fe_model(model, mesh, require_supports=False)
        edge = 8 if shape.bounds[1] > 0 else 8-(shape.bounds[2]-shape.bounds[0])
        assert pressure_force(built, mesh) == pytest.approx(1000.*left.area) and line_force(built) == pytest.approx(-100.*edge)
    check(project, shapes[0][1])
    states = [json.dumps(project_to_dict(project)["geometry"], sort_keys=True)]
    for definition, shape in shapes[1:]:
        stack.run(commands.EditFeature(source.feature_id, parameters=definition.to_parameters() | PLANE))
        check(project, shape)
        copy = project_from_dict(json.loads(json.dumps(project_to_dict(project))))
        check(copy, shape)
        states.append(json.dumps(project_to_dict(project)["geometry"], sort_keys=True))
    for _definition, shape in shapes[-2::-1]:
        stack.undo()
        check(project, shape)
    for _definition, shape in shapes[1:]:
        stack.redo()
        check(project, shape)


def test_what_acts_on_one_piece_is_not_spread_when_the_pieces_are_joined():
    project, face, stack = plate_project()
    source, feature = cut(stack, face, rectangle(3, -1, 4, 7)[0])
    first = feature.outputs["face/0"]
    project.load_case().add_pressure(first, 1000.)
    stack.run(commands.EditFeature(source.feature_id, parameters=rectangle(5, -1, 6, 7)[0].to_parameters() | PLANE))
    piece, = now(project, first)
    mesh = project.generate_mesh(.5)
    built = build_fe_model(project, mesh, require_supports=False)
    assert pressure_force(built, mesh) == pytest.approx(1000.*sum(item.area for item in elements(mesh, piece.id)))
    before = json.dumps(project_to_dict(project), sort_keys=True)
    with pytest.raises(ValueError, match="joins parts of a plate, and a Pressure"):
        stack.run(commands.EditFeature(source.feature_id, parameters=rectangle(3, -1, 4, 1)[0].to_parameters() | PLANE))
    assert json.dumps(project_to_dict(project), sort_keys=True) == before


def test_what_needs_one_plate_refuses_a_cut_right_across():
    from anyfem.model.imperfections import Imperfection
    project, face, stack = plate_project()
    project.imperfections.append(Imperfection(EntityRef("face", face), amplitude=.002, waves=(2, 1)))
    source = stack.run(commands.AddPlaneSketch(rectangle(3, -1, 4, 7)[0], (0, 0, 0), (0, 0, 1), (1, 0, 0), "Opening"))
    before = json.dumps(project_to_dict(project), sort_keys=True)
    with pytest.raises(ValueError, match="Imperfection"):
        stack.run(commands.CutPlateWithSketch(EntityRef("face", face), source.feature_id))
    assert json.dumps(project_to_dict(project), sort_keys=True) == before


def test_an_opening_inside_is_still_a_hole():
    project, face, stack = plate_project()
    cut(stack, face, circle(4, 3, 1)[0])
    assert list(project.geometry.faces) == [face] and len(project.geometry.faces[face].holes) == 1


def test_refusals_are_named_and_change_nothing():
    for (definition, _shape), reason in ((rectangle(-1, -1, 9, 7), "covers the whole plate"),
                                         (rectangle(20, 20, 21, 21), "does not cut any of the plate"),
                                         (circle(4, 1, 1), "in a point")):
        project, face, stack = plate_project()
        source = stack.run(commands.AddPlaneSketch(definition, (0, 0, 0), (0, 0, 1), (1, 0, 0), "Opening"))
        before = json.dumps(project_to_dict(project), sort_keys=True)
        with pytest.raises(ValueError, match=reason):
            stack.run(commands.CutPlateWithSketch(EntityRef("face", face), source.feature_id))
        assert json.dumps(project_to_dict(project), sort_keys=True) == before
