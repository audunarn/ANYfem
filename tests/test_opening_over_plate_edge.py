"""A drawn opening that crosses a plate's edge: only the part on the plate is cut, and the result meshes and carries loads.

Owner decision 2026-12-30. The geometry itself is tested in ANYgeometry (tests/test_opening_over_edge.py).
"""
from importlib.util import find_spec
import json

import numpy as np
import pytest

from anygeometry import EntityRef, GeometryError, SketchDefinition, SketchEntity, SketchWire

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
    along = sorted(mesh.nodes[node][0] for node in held)
    steps = [b-a for a, b in zip(along, along[1:]) if not (a > 3-1e-9 and b < 5+1e-9)]
    assert len(steps) >= 6/.25 and max(steps) <= .25                    # near the .2 that the edge was given, on both parts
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


# --- what names the plate or its edge goes to every piece ---------------------------------------------------------------------------
SHAPES = {"inside": rectangle(3, 2, 4, 3), "over": rectangle(3, -1, 4, 3), "across": rectangle(3, -1, 4, 7)}


@pytest.mark.parametrize("authored", [False, True])
@pytest.mark.parametrize("order", [("inside", "over", "across", "inside"), ("across", "over", "inside", "across")])
def test_everything_that_names_the_plate_follows_every_piece(authored, order):
    from anyfem.application.output_requests import freeze_output_requests
    from anyfem.model.records import OutputRequest
    from anyfem.model.regions import ManualRegion, Region, RegionRef
    project, face, stack = plate_project(authored)
    root = EntityRef("face", face)
    low = EntityRef("edge", edge_at(project, (0, 0), (8, 0))[0])
    case = project.load_case()
    case.add_pressure(root, 1000.)
    case.add_surface_traction(root, (1., 0., 0.))
    case.add_line_load(low, (0., 0., -100.))
    project.add_support(support(low, ux=0.))
    project.refinements += [Refinement(size=.3, ref=root, mode="override"), Refinement(size=.25, ref=low)]
    plate = project.regions.add(Region("My plate", "geometry", "face", ManualRegion((root,))))
    line = project.regions.add(Region("My edge", "geometry", "edge", ManualRegion((low,))))
    project.output_requests["s"] = OutputRequest(("S",), RegionRef(plate.id), "element", id="s")
    project.output_requests["u"] = OutputRequest(("U",), RegionRef(line.id), "node", id="u")
    source, _feature = cut(stack, face, SHAPES[order[0]][0])

    def check(model, name):
        shape = SHAPES[name][1]
        pieces, parts = set(now(model, root)), set(now(model, low))
        assert {item.id for item in pieces} == set(model.geometry.faces) and len(pieces) == (2 if name == "across" else 1)
        assert len(parts) == (1 if name == "inside" else 3)
        assert [set(model.resolve_geometry_attachment(item.ref)) for item in model.refinements] == [pieces, parts]
        find = lambda region: set(model.regions.resolve(
            region.id, geometry=model.geometry, feature_resolver=lambda ref: model.geometry.features.resolve(ref, model.geometry)))
        assert (find(plate), find(line)) == (pieces, parts)
        mesh = model.generate_mesh(.5)
        left = PLATE.difference(shape)
        built = build_fe_model(model, mesh, require_supports=False)
        assert pressure_force(built, mesh) == pytest.approx(1000.*left.area)
        assert sum(float(item[0]) for item in built.load_case.nodal_loads.values()) == pytest.approx(left.area)
        assert line_force(built) == pytest.approx(-100.*(8 if name == "inside" else 7))
        frozen = freeze_output_requests(model, ["s", "u"], mesh, mesh_id="m")
        assert set(frozen[0]["element_ids"]) == set(mesh.shells) and len(frozen) == 2
        assert set(frozen[1]["node_ids"]) == {node for node, place in mesh.nodes.items() if abs(place[1]) < 1e-9}
    check(project, order[0])
    for name in order[1:]:
        stack.run(commands.EditFeature(source.feature_id, parameters=SHAPES[name][0].to_parameters() | PLANE))
        check(project, name)
        check(project_from_dict(json.loads(json.dumps(project_to_dict(project)))), name)


def test_a_mesh_size_of_the_plate_goes_to_all_pieces_after_reload():
    project, face, stack = plate_project()
    low = EntityRef("edge", edge_at(project, (0, 0), (8, 0))[0])
    project.add_refinement(Refinement(size=.2, ref=EntityRef("face", face)))
    project.add_refinement(Refinement(size=.2, ref=low))
    cut(stack, face, SHAPES["across"][0])
    copy = project_from_dict(json.loads(json.dumps(project_to_dict(project))))
    for index, count in ((0, 2), (1, 3)):
        found = [set(model.resolve_geometry_attachment(model.refinements[index].ref)) for model in (project, copy)]
        assert found[0] == found[1] and len(found[0]) == count
    assert len(copy.generate_mesh(.5).shells) == len(project.generate_mesh(.5).shells)


@pytest.mark.parametrize("what", ["imperfection", "Refinement"])
def test_a_plate_divided_without_an_opening_keeps_both_parts_when_reopened(what):
    """Both parts keep what is on the plate (decision 352). A mesh size follows them through openings; an
    imperfection cannot, and the opening is refused, as before the project was saved."""
    from anyfem.model import plate_mode

    project, face, _stack = plate_project()
    if what == "imperfection":
        project.add_imperfection(plate_mode(EntityRef("face", face), .002))
    else:
        project.add_refinement(Refinement(size=.2, ref=EntityRef("face", face)))
    parts = commands.CommandStack(project).run(commands.SplitFace(face, axis=0, fraction=.5))
    copy = project_from_dict(json.loads(json.dumps(project_to_dict(project))))
    (item,) = copy.imperfections if what == "imperfection" else copy.refinements
    assert {ref.id for ref in copy.resolve_geometry_attachment(item.ref)} == set(parts)
    if what == "imperfection":
        assert item.amplitude == .002
    stack = commands.CommandStack(copy)
    for part in parts:
        x, y, _z = copy.geometry.face_point(part, .5, .5)
        opening = rectangle(float(x) - 1, float(y) - 1, float(x) + 1, float(y) + 1)[0]
        if what == "imperfection":
            source = stack.run(commands.AddPlaneSketch(opening, (0, 0, 0), (0, 0, 1), (1, 0, 0), f"Opening {part}"))
            kept = project_to_dict(copy)
            with pytest.raises(GeometryError, match="Remove the imperfection"):
                stack.run(commands.CutPlateWithSketch(EntityRef("face", part), source.feature_id))
            assert project_to_dict(copy) == kept
        else:
            cut(stack, part, opening, name=f"Opening {part}")
            assert {ref.id for ref in copy.resolve_geometry_attachment(copy.refinements[0].ref)} == set(copy.geometry.faces)
    project_from_dict(json.loads(json.dumps(project_to_dict(copy))))


@pytest.mark.parametrize("name", ["over", "across"])
def test_a_fixed_number_of_divisions_is_kept_on_the_parts_that_are_left(name):
    project, face, stack = plate_project()
    low, = edge_at(project, (0, 0), (8, 0))
    project.seeding_overrides[low] = 32
    cut(stack, face, SHAPES[name][0])
    mesh = project.generate_mesh(.5)
    parts = [part.id for part in now(project, EntityRef("edge", low)) if mesh.nodes_of_edge.get(part.id)]
    assert sorted(len(mesh.nodes_of_edge[part])-1 for part in parts) == [12, 16]              # 3 m and 4 m of 8 m


def test_a_load_on_a_piece_between_two_openings_stays_there():
    """One opening like a fork leaves three pieces; the middle one joins the left one when the left prong is moved off the plate."""
    def fork(a, b):
        return polygon((a, -1), (b, -1), (b, 7), (5, 7), (5, -1), (6, -1), (6, 8), (a, 8))[0]
    project, face, stack = plate_project()
    source, feature = cut(stack, face, fork(2, 3))
    middle = next(ref for ref in feature.outputs.values() if elements_x(project, ref) == pytest.approx((3, 5)))
    project.load_case().add_pressure(middle, 1000.)
    before = json.dumps(project_to_dict(project), sort_keys=True)
    with pytest.raises(ValueError, match="joins parts of a plate, and a Pressure"):
        stack.run(commands.EditFeature(source.feature_id, parameters=fork(-3, -2).to_parameters() | PLANE))
    assert json.dumps(project_to_dict(project), sort_keys=True) == before
    stack.run(commands.EditFeature(source.feature_id, parameters=fork(2.5, 3.5).to_parameters() | PLANE))
    assert elements_x(project, now(project, project.load_case().pressures[0].ref)[0]) == pytest.approx((3.5, 5))


@pytest.mark.parametrize("authored", [False, True])
def test_what_is_on_a_piece_that_an_edit_divides_is_on_both_its_parts(authored):
    """A leg of the opening comes in from the side and divides the right piece.  The left piece is beside it all the time."""
    def leg(y):
        return polygon((4, -1), (6, -1), (6, y), (9, y), (9, y+1), (6, y+1), (6, 12), (4, 12))[0]
    project, face, stack = plate_project(authored)
    source, feature = cut(stack, face, leg(8))
    left, right = (ref for _key, ref in sorted(feature.outputs.items()))
    project.add_plate_section("Thick", .05, next(iter(project.materials)))
    project.assign_plate(right.id, "Thick")
    project.load_case().add_pressure(right, 1000.)
    project.add_refinement(Refinement(size=.3, ref=right, mode="override"))
    for y, count, area in ((2, 2, 2*5), (8, 1, 2*6), (3, 2, 2*5)):
        stack.run(commands.EditFeature(source.feature_id, parameters=leg(y).to_parameters() | PLANE))
        for model in (project, project_from_dict(json.loads(json.dumps(project_to_dict(project))))):
            mesh = model.generate_mesh(.5)
            assert pressure_force(build_fe_model(model, mesh, require_supports=False), mesh) == pytest.approx(1000.*area)
            assert sorted(model.face_sections.values()) == ["Plate"]+["Thick"]*count
            assert len(model.resolve_geometry_attachment(model.refinements[0].ref)) == count


def elements_x(project, reference):
    face = project.geometry.faces[now(project, reference)[0].id]
    x = [project.geometry.vertex_position(vertex)[0] for use in face.loop
         for vertex in (project.geometry.edges[use.edge].start, project.geometry.edges[use.edge].end)]
    return min(x), max(x)


def test_a_line_load_on_two_edges_when_one_of_them_is_cut():
    from anyfem.model.regions import ManualRegion, Region, RegionRef
    project, face, stack = plate_project()
    low = EntityRef("edge", edge_at(project, (0, 0), (8, 0))[0])
    high = EntityRef("edge", edge_at(project, (0, 6), (8, 6))[0])
    region = project.regions.add(Region("Both sides", "geometry", "edge", ManualRegion((low, high))))
    project.load_case().add_line_load(low, (0., 0., -100.), region=RegionRef(region.id))
    cut(stack, face, CASES["rectangle-edge"][0][0])
    built = build_fe_model(project, project.generate_mesh(.5), require_supports=False)
    assert line_force(built) == pytest.approx(-100.*(6+8))


@pytest.mark.parametrize("authored", [False, True])
def test_a_second_opening_in_one_piece(authored):
    project, face, stack = plate_project(authored)
    first, feature = cut(stack, face, rectangle(3, -1, 4, 7)[0])
    second, _feature = cut(stack, feature.outputs["face/0"].id, rectangle(1, -1, 2, 7)[0])
    assert len(project.geometry.faces) == 3
    stack.run(commands.EditFeature(first.feature_id, parameters=rectangle(3.2, -1, 4.2, 7)[0].to_parameters() | PLANE))
    stack.run(commands.EditFeature(second.feature_id, parameters=rectangle(1.1, -1, 2.1, 7)[0].to_parameters() | PLANE))
    assert sum(item.area for item in elements(project.generate_mesh(.5))) == pytest.approx(36)
    assert set(project.face_sections) == set(project.geometry.faces)


# --- stiffeners inside the plate --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("definition", [rectangle(3, 2, 5, 4)[0], rectangle(3, -1, 5, 2)[0], rectangle(3, -1, 5, 7)[0],
                                        rectangle(-1, 2, 9, 4)[0]], ids=["inside", "over", "across, along it", "across, crossing it"])
def test_a_stiffener_goes_on_through_the_opening(definition):
    """As for an opening inside the plate, where nothing has changed: the beam is whole, and has no plate where the opening is."""
    project, face, stack = plate_project()
    ends = project.geometry.add_points([(4, 0, 0), (4, 6, 0)])
    beam = project.geometry.add_line(*ends)
    project.add_beam_section(BeamSection(name="bar", profile="Flatbar", material=next(iter(project.materials)),
                                         flange_width=.1, flange_thickness=.02, web_direction=(0., 0., 1.)))
    project.assign_beam(beam, "bar")
    cut(stack, face, definition)
    mesh = project.generate_mesh(.5)
    assert now(project, EntityRef("edge", beam)) and set(project.edge_sections) >= {
        part.id for part in now(project, EntityRef("edge", beam))}
    length = sum(np.linalg.norm(np.subtract(mesh.nodes[item[0]], mesh.nodes[item[1]])) for item in mesh.beams.values())
    assert length == pytest.approx(6)


# --- a section, a load or a fixed division that is given to one part --------------------------------------------------------------
@pytest.mark.parametrize("many", [False, True])
@pytest.mark.parametrize("authored", [False, True])
def test_another_section_on_one_piece_stays_there(authored, many):
    project, face, stack = plate_project(authored)
    source, feature = cut(stack, face, SHAPES["across"][0])
    left, right = (now(project, ref)[0].id for ref in feature.outputs.values())
    project.add_plate_section("Thick", .1, next(iter(project.materials)))
    before = json.dumps(project_to_dict(project), sort_keys=True)
    if many:
        project.assign_plates([left], "Thick")
    else:
        stack.run(commands.AssignPlate(left, "Thick"))
    assert (project.face_sections[left], project.face_sections[right]) == ("Thick", "Plate")
    copy = project_from_dict(json.loads(json.dumps(project_to_dict(project))))
    assert (copy.face_sections[left], copy.face_sections[right]) == ("Thick", "Plate")
    if not many:
        stack.undo()
        assert json.dumps(project_to_dict(project), sort_keys=True) == before
        stack.redo()
    stack.run(commands.EditFeature(source.feature_id, parameters=rectangle(3.5, -1, 4.5, 7)[0].to_parameters() | PLANE))
    left, right = (now(project, ref)[0].id for ref in feature.outputs.values())
    assert (project.face_sections[left], project.face_sections[right]) == ("Thick", "Plate")
    with pytest.raises(ValueError, match="joins parts of a plate, and a section"):
        stack.run(commands.EditFeature(source.feature_id, parameters=SHAPES["inside"][0].to_parameters() | PLANE))
    stack.run(commands.AssignPlate(left, "Plate"))
    stack.run(commands.EditFeature(source.feature_id, parameters=SHAPES["inside"][0].to_parameters() | PLANE))
    whole, = project.geometry.faces
    assert project.face_sections == {whole: "Plate"} and not project.resolve_section_assignments(strict=True)
    stack.run(commands.EditFeature(source.feature_id, parameters=SHAPES["across"][0].to_parameters() | PLANE))
    assert list(project.face_sections.values()) == ["Plate", "Plate"]


def plate_on(project, low):
    """A second plate on the other side of the edge."""
    geometry = project.geometry
    start, end = geometry.edges[low.id].start, geometry.edges[low.id].end
    far, near = geometry.add_points(((8, -3, 0), (0, -3, 0)))
    lines = [geometry.add_line(a, b) for a, b in ((end, far), (far, near), (near, start))]
    project.assign_plate(geometry.add_face([low.id, *lines]), "Plate")


@pytest.mark.parametrize("neighbour", ["none", "plain", "with an opening"])
def test_a_beam_section_on_one_part_of_a_cut_edge_stays_there(neighbour):
    project, face, stack, low = loaded_plate(False, True)
    if neighbour != "none":
        plate_on(project, low)
    if neighbour == "with an opening":
        cut(stack, next(other for other in project.geometry.faces if other != face), rectangle(1, -2, 2, -1)[0])
    project.seeding_overrides[low.id] = 24
    cut(stack, face, SHAPES["across"][0])
    parts = [part.id for part in now(project, low)]
    old = {project.edge_sections[part] for part in parts}
    material = next(iter(project.materials))
    project.add_beam_section(BeamSection(name="big", profile="Flatbar", material=material, flange_width=.2, flange_thickness=.03,
                                         web_direction=(0., 0., 1.)))
    stack.run(commands.AssignBeam(parts[0], "big"))
    assert project.edge_sections[parts[0]] == "big" and {project.edge_sections[part] for part in parts[1:]} == old
    mesh = project.generate_mesh(.5)
    assert [len(mesh.nodes_of_edge[part])-1 for part in parts] == [9, 3, 12]                  # 24 on the 3, 1 and 4 m


def test_the_same_beam_section_on_all_parts_again_is_one_section_when_the_opening_moves_away():
    """The notch leaves one plate, but it divides the edge with the beam."""
    project, face, stack, low = loaded_plate(False, True)
    source, _feature = cut(stack, face, SHAPES["over"][0])
    material = next(iter(project.materials))
    project.add_beam_section(BeamSection(name="big", profile="Flatbar", material=material, flange_width=.2, flange_thickness=.03,
                                         web_direction=(0., 0., 1.)))
    part = now(project, low)[0].id
    stack.run(commands.AssignBeam(part, "big"))
    stack.run(commands.AssignBeam(part, "bar"))
    stack.run(commands.EditFeature(source.feature_id, parameters=SHAPES["inside"][0].to_parameters() | PLANE))
    assert {project.edge_sections[ref.id] for ref in now(project, low)} == {"bar"}
    assert len(project.generate_mesh(.5).shells) > 100


@pytest.mark.parametrize("what", ["Refinement", "region", "LineLoad", "Support", "fixed number of divisions"])
@pytest.mark.parametrize("definition", [rectangle(-1, -1, 2, 1)[0], SHAPES["across"][0]], ids=["corner", "across"])
@pytest.mark.parametrize("neighbour", [False, True])
def test_what_acts_on_the_part_left_of_an_edge_does_not_grow_with_it(neighbour, definition, what):
    from anyfem.model.regions import ManualRegion, Region
    from anyfem.opening_loads import in_opening
    project, face, stack = plate_project()
    low = EntityRef("edge", edge_at(project, (0, 0), (8, 0))[0])
    if neighbour:
        plate_on(project, low)
    source, feature = cut(stack, face, definition)
    piece = {use.edge for ref in feature.outputs.values() for use in project.geometry.faces[ref.id].loop}
    part = next(ref for ref in now(project, low) if ref.id in piece)
    assert not in_opening(project, part)
    if what == "Refinement":
        project.add_refinement(Refinement(size=.25, ref=part))
    elif what == "region":
        project.regions.add(Region("Right part", "geometry", "edge", ManualRegion((part,))))
    elif what == "LineLoad":
        project.load_case().add_line_load(part, (0., 0., -100.))
    elif what == "Support":
        project.add_support(support(part, ux=0.))
    else:
        project.seeding_overrides[part.id] = 12
    before = json.dumps(project_to_dict(project), sort_keys=True)
    with pytest.raises(ValueError, match=f"joins parts of a plate, and a {what}"):
        stack.run(commands.EditFeature(source.feature_id, parameters=SHAPES["inside"][0].to_parameters() | PLANE))
    assert json.dumps(project_to_dict(project), sort_keys=True) == before


def test_a_part_with_its_own_fixed_divisions_keeps_them():
    project, face, stack = plate_project()
    low, = edge_at(project, (0, 0), (8, 0))
    project.seeding_overrides[low] = 24
    source, _feature = cut(stack, face, SHAPES["across"][0])
    first, last = (part.id for part in now(project, EntityRef("edge", low)) if project.geometry.faces_using_edge(part.id))
    assert project.geometry.edge_length(first) == pytest.approx(3)
    project.seeding_overrides[first] = 8
    mesh = project.generate_mesh(.5)
    assert [len(mesh.nodes_of_edge[part])-1 for part in (first, last)] == [8, 12]
    stack.run(commands.EditFeature(source.feature_id, parameters=rectangle(3.5, -1, 4.5, 7)[0].to_parameters() | PLANE))
    mesh = project.generate_mesh(.5)
    first, last = (now(project, EntityRef("edge", part))[0].id for part in (first, last))
    assert [len(mesh.nodes_of_edge[part])-1 for part in (first, last)] == [8, 10]             # 3.5 of 8 m at 24 on 8 m


@pytest.mark.parametrize("opening", [False, True])
def test_a_fixed_division_of_an_edge_that_was_split_by_hand_is_refused_as_before(opening):
    project, face, stack = plate_project()
    low, = edge_at(project, (0, 0), (8, 0))
    project.seeding_overrides[low] = 24
    _vertex, parts = project.geometry.split_edge(low)
    if opening:                                                     # it is inside the plate, and has nothing to do with the edge
        cut(stack, face, SHAPES["inside"][0])
    project.seeding_overrides[parts[0]] = 11
    with pytest.raises(ValueError, match=f"no edge {low}"):
        project.generate_mesh(.5)


# --- a line load that loses a part ------------------------------------------------------------------------------------------------
def test_the_user_is_told_what_a_line_load_loses(tmp_path):
    from anyfem.opening_loads import lost_line_loads, told_warnings
    project, face, stack, _low = loaded_plate(False, False)
    assert lost_line_loads(project) == ()
    cut(stack, face, CASES["rectangle-edge"][0][0])
    lost, = lost_line_loads(project)
    assert (lost.length, lost.whole, lost.per_length) == pytest.approx((2, 8, 100))
    assert "2 m of the 8 m" in str(lost) and "200 N of 800 N is not applied" in str(lost)
    said = []
    solution = solve_linear_static(project, target_size=.5, progress=lambda text, *_rest: said.append(str(text)))
    assert any(text.startswith("warning: ") and "200 N of 800 N" in text for text in said), said
    assert "200 N of 800 N" in told_warnings(solution.info)[0]
    stack.undo()
    assert lost_line_loads(project) == ()


def test_nothing_is_said_where_a_beam_carries_the_load_or_the_opening_is_inside():
    from anyfem.opening_loads import lost_line_loads
    project, face, stack, _low = loaded_plate(False, True)
    cut(stack, face, CASES["rectangle-edge"][0][0])
    assert lost_line_loads(project) == ()
    project, face, stack, _low = loaded_plate(False, False)
    cut(stack, face, rectangle(3, 2, 5, 4)[0])
    assert lost_line_loads(project) == ()
    assert "load_warning" not in solve_linear_static(project, target_size=.5).info


@pytest.fixture(scope="module")
def notched():
    project, face, stack, low = loaded_plate(False, False)
    project.load_case("pressure").add_pressure(EntityRef("face", face), 1.)
    project.add_load_series("Pulse", [0., 1.]).add_line_load(low, (0., 0., -100.))
    cut(stack, face, CASES["rectangle-edge"][0][0])
    project.add_combination("Double", {"default": 2.})
    project.add_combination("Steps", {case.name: 1. for case in project.series_children("Pulse")})
    project.add_combination("Against", {"default": 1., project.series_children("Pulse")[0].name: -1.})
    project.add_combination("Without", {"default": 0., "pressure": 1.})
    return project, project.generate_mesh(.75)


def solved(solve, project, mesh, **options):
    said = []
    solution = solve(project, mesh=mesh, progress=lambda text, *_rest: said.append(str(text)), **options)
    return solution, [text for text in said if text.startswith("warning: ") and "is not applied" in text]


@pytest.mark.parametrize("options, words", [
    (lambda p: {"load_case": p.series_children("Pulse")[0].name}, "200 N of 800 N"),
    (lambda p: {"combination": "Double"}, "times 2, in load case default lies in an opening"),
    (lambda p: {"combination": "Double"}, "400 N of 1600 N"),
    (lambda p: {"combination": "Steps"}, "times 2, in load cases Pulse"), (lambda p: {"combination": "Steps"}, "400 N of 1600 N"),
    (lambda p: {"combination": "Against"}, "times -1, in load case Pulse"),
    (lambda p: {"combination": "Without"}, None), (lambda p: {"load_case": "pressure"}, None)])
def test_the_message_is_about_the_load_that_was_solved(notched, options, words):
    solution, said = solved(solve_linear_static, *notched, **options(notched[0]))
    if words is None:
        assert not said and "load_warning" not in solution.info
    else:
        assert len(said) == 1 and words in said[0] and words in solution.info["load_warning"]


def test_the_message_for_several_cases_is_about_those_cases(notched):
    from anyfem.solve.run import solve_linear_static_many
    solution, said = solved(solve_linear_static_many, *notched, load_cases=["pressure"])
    assert not said and "load_warning" not in solution.info
    solution, said = solved(solve_linear_static_many, *notched, load_cases=["pressure", "default"])
    assert len(said) == 1 and "200 N of 800 N" in solution.info["load_warning"]
    assert ["load_warning" in shape.info for shape in solution.shapes] == [False, True]


def test_the_message_for_streamed_and_prepared_cases(notched):
    from anyfem import iter_linear_static_batches
    project, mesh = notched
    said = []
    tell = lambda text, *_rest: said.append(str(text))
    lost = lambda: [text for text in said if text.startswith("warning: ") and "is not applied" in text]
    assert list(iter_linear_static_batches(project, mesh=mesh, load_cases=["pressure"], progress=tell)) and not lost()
    steps = [case.name for case in project.series_children("Pulse")]
    assert list(iter_linear_static_batches(project, mesh=mesh, load_cases=steps, progress=tell)) and len(lost()) == 1
    from anyfem.solve.prepared_static import prepare_linear_static_evaluator
    from anyfem.solve.static_batch import StaticLoadRequest
    requests = ["default", "pressure", StaticLoadRequest("double", combination="Double")]
    said.clear()
    streamed = list(iter_linear_static_batches(project, mesh=mesh, load_cases=requests, batch_size=2, progress=tell))
    assert len(lost()) == 1 and "200 N of 800 N" in lost()[0]      # each line load once in a run
    said.clear()
    with prepare_linear_static_evaluator(project, mesh=mesh, progress=tell) as evaluator:
        assert not lost()
        prepared = list(evaluator.iter_batches(["pressure"], progress=tell))
        assert not lost() and prepared[0].load_warnings == (None,)
        prepared = list(evaluator.iter_batches(requests, batch_size=2, progress=tell))
        assert len(lost()) == 1 and "200 N of 800 N" in lost()[0]      # each line load once in a run
    for blocks in (streamed, prepared):
        first, none, double = (text for block in blocks for text in block.load_warnings)
        assert "200 N of 800 N" in first and none is None and "400 N of 1600 N" in double


def test_a_built_model_without_the_message_is_solved(notched):
    """A caller can put a built model together itself."""
    from dataclasses import fields, make_dataclass

    from anyfem.solve.run import solve_linear_static_many

    project, mesh = notched
    built = build_fe_model(project, mesh)
    names = [field.name for field in fields(built) if field.name != "load_warning"]
    own = make_dataclass("Own", names)(*(getattr(built, name) for name in names))
    for batch in (solve_linear_static_many(project, built=model, load_cases=["default", "pressure"]) for model in (built, own)):
        assert any("load_warning" in item.info for item in batch.shapes)


def test_a_case_and_a_combination_with_the_same_name_have_their_own_message():
    from anyfem import iter_linear_static_batches
    from anyfem.solve.static_batch import StaticLoadRequest
    project, face, stack, _low = loaded_plate(False, False)
    cut(stack, face, CASES["rectangle-edge"][0][0])
    project.add_combination("default", {"default": 2.})
    said = []
    blocks = list(iter_linear_static_batches(
        project, mesh=project.generate_mesh(.75), load_cases=["default", StaticLoadRequest("double", combination="default")],
        progress=lambda text, *_rest: said.append(str(text))))
    told = [text for text in said if "is not applied" in text]
    assert len(told) == 1 and "200 N of 800 N" in told[0]
    assert ["200 N of 800 N" in blocks[0].load_warnings[0], "400 N of 1600 N" in blocks[0].load_warnings[1]] == [True, True]


@pytest.mark.parametrize("dense", [False, True])
def test_the_message_for_load_patterns_has_the_factors_of_the_request(notched, dense):
    from anyfem.solve.prepared_static_response import PatternLoadRequest, prepare_linear_static_response_evaluator
    project, mesh = notched
    said = []
    tell = lambda text, *_rest: said.append(str(text))
    lost = lambda: [text for text in said if text.startswith("warning: ") and "is not applied" in text]
    given = lambda line, pressure: (line, pressure) if dense else {"line": line, "pressure": pressure}
    requests = [PatternLoadRequest("a", given(0., 1.)), PatternLoadRequest("b", given(2., 0.)), PatternLoadRequest("c", given(-1., 3.))]
    for baseline, forces in ((None, [None, 400, 200]), ("default", [200, 600, None])):
        said.clear()
        with prepare_linear_static_response_evaluator(project, mesh=mesh, patterns={"line": "default", "pressure": "pressure"},
                                                      baseline_load_case=baseline, progress=tell) as evaluator:
            assert not lost()                                       # no pattern is in use yet
            blocks = list(evaluator.iter_batches(requests, progress=tell))
        warnings = [text for block in blocks for text in block.load_warnings]
        assert [text and f"{force} N of {4*force} N" in text for text, force in zip(warnings, forces) if force] == [
            True]*sum(force is not None for force in forces)
        assert [text is None for text in warnings] == [force is None for force in forces]
        assert [text.removeprefix("warning: ") for text in lost()] == [text for text in warnings if text][:1]


def test_the_message_for_load_patterns_is_about_the_load_that_is_solved(notched):
    """A canonical request goes before the factors, a copy of a load with another size counts with that size, and each run tells."""
    from dataclasses import replace
    from anyfem.solve.prepared_static_response import PatternLoadRequest as Request, prepare_linear_static_response_evaluator
    project, mesh = notched
    original = project.load_cases["default"]
    double = replace(original, name="double", line_loads=[replace(original.line_loads[0], force_per_length=(0., 0., -200.))])
    said = []
    tell = lambda text, *_rest: said.append(str(text))
    with prepare_linear_static_response_evaluator(
            project, mesh=mesh, patterns={"one": original, "two": double, "pressure": "pressure"}) as evaluator:
        block, = evaluator.iter_batches(["default", "pressure", Request("a", {"pressure": 1.}, canonical_request="default"),
                                         Request("b", {"one": 1.}, canonical_request="pressure"), Request("c", {"one": -1., "two": 1.})])
        for solved_as, load in ((2, 0), (3, 1), (4, 0)):
            np.testing.assert_allclose(block.displacements[:, solved_as], block.displacements[:, load], atol=1e-15)
        assert [text and "200 N of 800 N" in text for text in block.load_warnings] == [True, None, True, None, True]
        for _run in range(2):
            said.clear()
            block, = evaluator.iter_batches([Request("same", {"one": 1.}), Request("same", {"one": 2.})], progress=tell)
            told = [text for text in said if "is not applied" in text]
            assert len(told) == 1 and "200 N of 800 N" in told[0]
            assert ["200 N of 800 N" in block.load_warnings[0], "400 N of 1600 N" in block.load_warnings[1]] == [True, True]
        said.clear()
        blocks = list(evaluator.iter_batches([Request(f"t{t}", {"one": 1.+t}, time=float(t)) for t in range(3)], progress=tell))
        assert len([text for text in said if "is not applied" in text]) == 1
        assert [f"{200*(t+1)} N of" in text for block in blocks for t, text in enumerate(block.load_warnings)] == [True]*3


def test_the_message_for_copies_of_a_load_and_for_streams_beside_each_other():
    from dataclasses import replace
    from anyfem.load_assignment import attribute_targets
    from anyfem.model.coordinates import CoordinateSystem
    from anyfem.opening_loads import MOST_MESSAGES
    from anyfem.solve.prepared_static_response import PatternLoadRequest as Request, prepare_linear_static_response_evaluator
    project, mesh = notched.__wrapped__()
    base = project.load_cases["default"]
    line, = base.line_loads
    frame = project.add_coordinate_system(CoordinateSystem("Reversed", axis=(0., 0., -1.)))

    def copied(name, **changes):
        return replace(base, name=name, line_loads=[replace(line, **changes)])
    part = next(ref for ref in attribute_targets(project, line) if ref != line.ref)
    patterns = {"base": base, "reversed": copied("reversed", coordinate_system_id=frame.id), "same place": copied("same place", ref=part),
                "pressure": "pressure", "again": replace(base, name="again"),
                "opposite": copied(base.name, force_per_length=-np.asarray(line.force_per_length))}
    history = project.add_load_series("Long", [float(i) for i in range(MOST_MESSAGES+2)])
    history.add_line_load(line.ref, line.force_per_length, region=line.region)
    steps = [case.name for case in project.series_children("Long")]

    def told(said):
        return [text for text in said if "is not applied" in text or "more line loads" in text]
    with prepare_linear_static_response_evaluator(project, mesh=mesh, patterns=patterns) as evaluator:
        block, = evaluator.iter_batches(["default", Request("a", {"base": 1., "reversed": -1.}), Request("b", {"base": 1., "same place": -1.}),
                                         Request("c", {"base": 1., "reversed": 1.})])
        np.testing.assert_allclose(block.displacements[:, 1], 2*block.displacements[:, 0], atol=1e-15)
        assert not np.any(block.displacements[:, 2:])
        # each load is told as it is defined; it is no sum of forces
        assert [text.count("200 N of 800 N") for text in block.load_warnings] == [1, 2, 2, 2]
        block, = evaluator.iter_batches([Request("a", {"base": 1., "reversed": 0.}), Request("b", {"base": 1., "pressure": 2.})])
        assert all("in load case default lies" in text and text.count("200 N") == 1 for text in block.load_warnings)
        # the same load under another name, that is not used here
        block, = evaluator.iter_batches([Request("a", {"base": 1., "again": 0.}), Request("b", {"base": 1., "again": 1.})])
        assert "in load case default lies" in block.load_warnings[0]
        assert "times 2, in load cases default and again lies" in block.load_warnings[1]
        for time in (None, 0.):                                     # two loads of one case with the same text
            said = []
            block, = evaluator.iter_batches([Request("a", {"base": 1., "opposite": 1.}, time=time)],
                                            progress=lambda text, *_rest: said.append(str(text)))
            assert not np.any(block.displacements) and block.load_warnings[0].count("200 N of 800 N") == len(told(said)) == 2
        timed = [replace(base, name="timed", time=float(i), line_loads=[replace(line, id="timed", envelope={"expression": "1+t"})])
                 for i in range(MOST_MESSAGES+2)]
        for canonical in (steps, timed):                            # the steps of one load do not take the place of another one
            said = []
            blocks = list(evaluator.iter_batches([Request(str(i), {}, canonical_request=item) for i, item in enumerate([*canonical, base])],
                                                 progress=lambda text, *_rest: said.append(str(text))))
            assert len(told(said)) == 2 and "load case default lies" in told(said)[1]
            assert all(text for block in blocks for text in block.load_warnings)
        said = []                                                   # a load that begins later in time, and the same loads again
        list(evaluator.iter_batches([Request("a", {"base": 1.}, time=0.), Request("b", {"opposite": 1.}, time=1.), Request("c", {"base": 1.}),
                                     Request("d", {"reversed": 1.})], progress=lambda text, *_rest: said.append(str(text))))
        assert ["load case default" in told(said)[0], "load case default" in told(said)[1], "load case reversed" in told(said)[2],
                len(told(said))] == [True, True, True, 3]
        said = []                                                   # canonical loads with one name and other sizes
        list(evaluator.iter_batches([Request("a", {}, canonical_request=base),
                                     Request("b", {}, canonical_request=copied(base.name, force_per_length=(0., 0., -200.)))],
                                    progress=lambda text, *_rest: said.append(str(text))))
        assert ["200 N of 800 N" in told(said)[0], "400 N of 1600 N" in told(said)[1], len(told(said))] == [True, True, 2]
        logs = [], []                                               # two streams, one step of each at a time
        first, second = (evaluator.iter_batches([Request("0", {"pressure": 1.}, time=0.), Request("1", {"base": size}, time=1.)],
                                                batch_size=1, progress=lambda text, *_rest, log=log: log.append(str(text)))
                         for log, size in zip(logs, (2., 3.)))
        for _step in range(2):
            next(first), next(second)
        assert ["400 N" in told(logs[0])[0], "600 N" in told(logs[1])[0], len(told(logs[0])), len(told(logs[1]))] == [True, True, 1, 1]
        said = []                                                   # one load with many sizes
        many = [Request(str(i), {"base": 1.+i}) for i in range(MOST_MESSAGES+10)]
        blocks = list(evaluator.iter_batches(many, progress=lambda text, *_rest: said.append(str(text))))
        assert len(told(said)) == 1
        assert [f"{200*(i+1)} N of" in text for i, text in enumerate(text for block in blocks for text in block.load_warnings)] == [
            True]*len(many)


def test_the_progress_log_of_many_load_cases():
    """Two loads that say the same are both told, of a series the first step, and of many line loads twenty."""
    from dataclasses import replace
    from anyfem.opening_loads import MOST_MESSAGES
    from anyfem.solve.run import solve_linear_static_many
    project, mesh = notched.__wrapped__()
    base = project.load_cases["default"]
    line, = base.line_loads
    two = replace(base, name="two", line_loads=[line, replace(line, id="other")])
    solution, said = solved(solve_linear_static_many, project, mesh, load_cases=[two])
    assert len(said) == 2 and solution.shapes[0].info["load_warning"].count("200 N of 800 N") == 2
    series = project.load_cases["Pulse"]
    old, = series.line_loads
    series.line_loads.clear()
    series.add_line_load(old.ref, old.force_per_length, region=old.region, envelope={"expression": "1+t"})
    steps = [case.name for case in project.series_children("Pulse")]
    solution, said = solved(solve_linear_static_many, project, mesh, load_cases=steps)
    assert len(said) == 1 and "200 N of 800 N" in said[0]
    assert "400 N of 1600 N" in solution.shapes[1].info["load_warning"]
    many = [replace(base, name=f"case {i}", line_loads=[replace(line, id=f"load {i}")]) for i in range(MOST_MESSAGES+5)]
    log = []
    solution = solve_linear_static_many(project, mesh=mesh, load_cases=many, progress=lambda text, *_rest: log.append(str(text)))
    assert sum("is not applied" in text for text in log) == MOST_MESSAGES and sum("more line loads" in text for text in log) == 1
    assert all("200 N of 800 N" in shape.info["load_warning"] for shape in solution.shapes)


@pytest.mark.parametrize("name", ["solve_linear_static", "solve_nonlinear_static", "solve_arc_length", "solve_buckling",
                                  "solve_capacity", "solve_transient"])
def test_every_analysis_saves_and_reports_the_message(name):
    from anyfem.io.result_artifact import build_result_artifact_inputs
    from anyfem.post.report import report_markdown
    from anyfem.solve import run
    from anyfesolver import ArcLengthControl
    options = {"solve_nonlinear_static": {"num_steps": 1}, "solve_buckling": {"num_modes": 1}, "solve_capacity": {"num_steps": 1},
               "solve_arc_length": {"control": ArcLengthControl(max_steps=2)}, "solve_transient": {"dt": .01, "t_end": .02}}
    project, face, stack = plate_project()
    for start, end in (((0, 0), (0, 6)), ((8, 0), (8, 6))):
        edge, = edge_at(project, start, end)
        project.add_support(support(EntityRef("edge", edge), ux=0., uy=0., uz=0., rx=0., ry=0., rz=0.))
    project.load_case().add_line_load(EntityRef("edge", edge_at(project, (0, 0), (8, 0))[0]), (-100., 0., -100.))
    cut(stack, face, SHAPES["across"][0])
    words = "1 m of the 8 m of the line load of 141.421 N/m"
    solution, said = solved(getattr(run, name), project, project.generate_mesh(1.), **options.get(name, {}))
    assert len(said) == 1 and words in said[0] and words in solution.info["load_warning"]
    assert words in build_result_artifact_inputs(solution)["summary"]["load_warning"]
    assert words in report_markdown(solution)


# --- finished holes ---------------------------------------------------------------------------------------------------------------
def test_a_finished_round_hole_over_a_slanted_edge_is_refused():
    project = Project()
    stack = commands.CommandStack(project)
    face = project.geometry.add_plate(project.geometry.add_points([(0, 0, 0), (10, 0, 0), (7, 10, 0), (2, 10, 0)]))
    length = float(np.hypot(3, 10))
    before = json.dumps(project_to_dict(project), sort_keys=True)
    with pytest.raises(ValueError, match="not strictly inside"):
        stack.run(commands.NeutralTrimHole(face, (8.5-10/length*.599, 5-3/length*.599, 0.), .6))
    assert json.dumps(project_to_dict(project), sort_keys=True) == before


def test_a_finer_zone_round_a_whole_plate_that_gets_a_notch_is_refused_with_a_reason():
    """The mesher lays out such a zone from the four sides of the plate. A size for the plate itself needs none."""
    project, face, stack = plate_project()
    project.add_refinement(Refinement(size=.25, ref=EntityRef("face", face), name="finer"))
    source, _feature = cut(stack, face, SHAPES["over"][0])
    with pytest.raises(ValueError, match="mesh size 'finer' is a zone round plate .* has not four sides"):
        project.generate_mesh(.5)
    project.refinements[0] = Refinement(size=.25, ref=project.refinements[0].ref, name="finer", mode="override")
    assert len(project.generate_mesh(.5).shells) > 500
    stack.run(commands.EditFeature(source.feature_id, parameters=SHAPES["across"][0].to_parameters() | PLANE))
    project.refinements[0] = Refinement(size=.25, ref=project.refinements[0].ref, name="finer")
    assert len(project.generate_mesh(.5).shells) > 500


@pytest.mark.parametrize("undo", [False, True])
def test_the_only_opening_is_deleted_and_one_over_the_edge_is_drawn(undo):
    project, face, stack = plate_project()
    root = EntityRef("face", face)
    source, opening = cut(stack, face, rectangle(3, 2, 5, 4)[0])
    stack.run(commands.DeleteFeature(opening.feature_id))
    stack.run(commands.DeleteFeature(source.feature_id))
    if undo:
        for step in (stack.undo, stack.undo, stack.redo, stack.redo):
            step()
    definition, shape = CASES["rectangle-edge"][0]
    cut(stack, now(project, root)[0].id, definition)
    mesh = project.generate_mesh(.5)
    assert sum(part.area for part in elements(mesh)) == pytest.approx(PLATE.difference(shape).area)
    assert set(project.face_sections.values()) == {"Plate"}


@pytest.mark.parametrize("name", ["rectangle-edge", "rectangle-across"])
def test_the_panels_of_other_plates_are_checked_and_named_after_a_cut(name):
    """A cut leaves gaps in the numbers of the edges, and right across of the plates; the mesh is made on a copy without gaps."""
    pytest.importorskip("anybuckling.panels")
    from anyfem.application.panel_check import calculate, load_choices, payload_of
    from anyfem.panel_buckling import RP_C201
    from anyfem.plan_handover import PlanShelf
    from anyfem.presentation.intersections import geometry_intersections, intersect_snapshot_project
    project, face, stack = plate_project()
    g = project.geometry
    deck = ((20, 0, 0), (24, 0, 0), (24, 2, 0), (20, 2, 0))
    top, low = g.add_points(deck), g.add_points([(x, y, -1) for x, y, _z in deck])
    other = g.add_plate(top)                    # held by a plate along each side
    walls = [g.add_plate((top[k], top[(k + 1) % 4], low[(k + 1) % 4], low[k])) for k in range(4)]
    for number in (other, *walls):
        project.assign_plate(number, "Plate")
    for number in (face, other):
        project.load_case().add_pressure(EntityRef("face", number), 1000.)
    for number in (face, *walls):
        for use in g.faces[number].loop:
            project.add_support(support(EntityRef("edge", use.edge), ux=0., uy=0., uz=0.))

    def use_of_the_other():
        def told(view):
            return [(sorted({number for number, _cell in panel.cells}), panel.status, panel.refused, panel.thickness) for panel in view.panels]
        own = told(geometry_intersections(project).panels)
        assert told(intersect_snapshot_project(project=project, plan_request=PlanShelf().request(project)).lines.panels) == own
        assert sorted(number for cells, *_rest in own for number in cells) == sorted(g.faces)
        assert [status for cells, status, *_rest in own if cells == [other]] == ["ready"]
        mesh = project.generate_mesh(.5, order="linear")
        found = mesh._anyfem_panels
        assert not found.problem and not any(found.reasons)
        for panel, elements in zip(found.panels, found.elements):
            number, = {number for number, _cell in panel.cells}
            assert sorted(elements) == sorted(mesh.elements_of_face[number])
        solution = solve_linear_static(project, mesh=mesh)
        run = calculate(payload=payload_of(solution), loads=load_choices(solution)[:1], method=RP_C201)
        result, = [result for panel, result in zip(run.panels, run.results) if panel["plate"] == other]
        return result[0].use

    before = use_of_the_other()
    assert before > 0
    cut(stack, face, CASES[name][0][0])
    assert sorted(g.edges) != list(range(1, len(g.edges) + 1))
    assert (sorted(g.faces) != list(range(1, len(g.faces) + 1))) == (name == "rectangle-across")
    assert use_of_the_other() == pytest.approx(before, rel=1e-9)
