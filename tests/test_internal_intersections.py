"""Internal intersections: where other plates and beams meet the inside of a plate."""
from __future__ import annotations

import numpy as np
import pytest

from anyfem import Project
from anyfem.model.regions import EntityRef
from anyfem.presentation.colour_modes import colour_scene
from anyfem.presentation.intersections import (
    IntersectionSet, geometry_intersections, mesh_intersections, topology_intersections,
)
from anyfem.ui.scene import FacePatch, Scene, build_geometry_scene
from anyfem.ui.visualization import VisualizationStyle
from anymesher.mesh import Mesh

DECK = [(0, 0, 0), (4, 0, 0), (4, 4, 0), (0, 4, 0)]


def plate(project, points):
    geometry = project.geometry
    return geometry.add_plate([geometry.add_point(*point) for point in points])


def beam(project, start, end):
    geometry = project.geometry
    edge = geometry.add_line(geometry.add_point(*start), geometry.add_point(*end))
    project.edge_sections[edge] = "beam"
    return edge


def spans(result, kind):
    """Unordered end points of every line of one kind."""
    return {tuple(sorted((tuple(np.round(line[0], 6) + 0.), tuple(np.round(line[-1], 6) + 0.))))
            for line in getattr(result, kind)}


def points(result):
    return {tuple(np.round(point, 6) + 0.) for point in result.points}


def test_crossing_plates_give_one_plate_line():
    p = Project("cross"); plate(p, DECK); plate(p, [(2, -1, -1), (2, 5, -1), (2, 5, 1), (2, -1, 1)])
    result = geometry_intersections(p)
    assert result.complete and spans(result, "plate_lines") == {((2, 0, 0), (2, 4, 0))}
    assert len(result.plate_lines) == 1 and not result.beam_lines and not len(result.points)


def test_plate_landing_inside_another_plate_is_internal():
    p = Project("tee"); plate(p, DECK); plate(p, [(2, 1, 0), (2, 3, 0), (2, 3, 1), (2, 1, 1)])
    assert spans(geometry_intersections(p), "plate_lines") == {((2, 1, 0), (2, 3, 0))}


def test_corner_between_two_plates_is_an_outline_not_an_internal_line():
    p = Project("corner"); plate(p, DECK); plate(p, [(0, 0, 0), (4, 0, 0), (4, 0, 2), (0, 0, 2)])
    result = geometry_intersections(p)
    assert result.complete and not result.plate_lines and not result.beam_lines


@pytest.mark.parametrize("bulkhead", (False, True))
def test_flat_seam_counts_only_when_a_third_plate_meets_it(bulkhead):
    p = Project("seam")
    plate(p, [(0, 0, 0), (2, 0, 0), (2, 4, 0), (0, 4, 0)])
    plate(p, [(2, 0, 0), (4, 0, 0), (4, 4, 0), (2, 4, 0)])
    if bulkhead:
        plate(p, [(2, 0, 0), (2, 4, 0), (2, 4, 1), (2, 0, 1)])
    assert spans(geometry_intersections(p), "plate_lines") == ({((2, 0, 0), (2, 4, 0))} if bulkhead else set())


def shared_seam(third=False, second_z=0., one_edge=True):
    """Two plates with a common side; ``third`` adds a plate on it.

    ``one_edge``: all use the same edge; otherwise each has its own between the same two points."""
    p = Project("shared"); g = p.geometry
    a, b = g.add_point(2, 0, 0), g.add_point(2, 4, 0)
    seam = g.add_line(a, b)
    rings = [((0, 0, 0), (0, 4, 0)), ((4, 0, second_z), (4, 4, second_z))] + [((2, 0, 1), (2, 4, 1))] * third
    for start, end in rings:
        c, d = g.add_point(*start), g.add_point(*end)
        if one_edge:
            g.add_face([seam, g.add_line(b, d), g.add_line(d, c), g.add_line(c, a)])
        else:
            g.add_plate([a, b, d, c])
    return p, seam


@pytest.mark.parametrize("one_edge", (True, False))
@pytest.mark.parametrize("query", (topology_intersections, geometry_intersections))
def test_shared_edges(query, one_edge):
    from functools import partial
    line, shared_seam = {((2, 0, 0), (2, 4, 0))}, partial(globals()["shared_seam"], one_edge=one_edge)
    assert spans(query(shared_seam()[0]), "plate_lines") == set()
    assert spans(query(shared_seam(third=True)[0]), "plate_lines") == line
    flat, edge = shared_seam(); flat.edge_sections[edge] = "beam"
    assert spans(query(flat), "beam_lines") == line           # the beam lies inside one flat plate field
    corner, edge = shared_seam(second_z=2.); corner.edge_sections[edge] = "beam"
    assert spans(query(corner), "beam_lines") == set()        # a beam in a corner is on the outline


def test_shared_edge_result_says_it_is_not_the_full_answer():
    p = Project("cross"); plate(p, DECK); plate(p, [(2, -1, -1), (2, 5, -1), (2, 5, 1), (2, -1, 1)])
    result = topology_intersections(p)
    assert not result.complete and not result.plate_lines


def test_beam_along_a_plate_is_thin_line_and_beam_on_its_edge_is_not_internal():
    p = Project("along"); plate(p, DECK); beam(p, (1, 1, 0), (3, 1, 0))
    assert spans(geometry_intersections(p), "beam_lines") == {((1, 1, 0), (3, 1, 0))}
    p = Project("edge"); plate(p, DECK); beam(p, (0, 0, 0), (4, 0, 0))
    assert not geometry_intersections(p).beam_lines


def test_line_without_section_is_not_a_beam():
    p = Project("line"); plate(p, DECK); beam(p, (1, 1, 0), (3, 1, 0)); p.edge_sections.clear()
    assert not geometry_intersections(p).beam_lines


@pytest.mark.parametrize("start", (-1, 0))
def test_beam_through_or_ending_inside_a_plate_is_a_point(start):
    p = Project("pillar"); plate(p, DECK); beam(p, (2, 2, start), (2, 2, 1))
    result = geometry_intersections(p)
    assert points(result) == {(2, 2, 0)} and not result.beam_lines


def test_point_on_a_drawn_line_or_on_the_outline_is_not_repeated():
    p = Project("on line"); plate(p, DECK); beam(p, (1, 2, 0), (3, 2, 0)); beam(p, (2, 2, -1), (2, 2, 1))
    assert not len(geometry_intersections(p).points)
    p = Project("outline"); plate(p, DECK); beam(p, (0, 2, 0), (-1, 2, 0))
    assert not len(geometry_intersections(p).points)


def test_plate_corner_touching_a_plate_is_a_plate_point():
    p = Project("touch"); plate(p, DECK); plate(p, [(2, 2, 0), (3, 2, 1), (2, 2, 1)])
    result = geometry_intersections(p)
    assert not len(result.points) and np.allclose(result.plate_points, [(2, 2, 0)])
    scene = colour_scene(build_geometry_scene(p), p, "intersections", intersections=result)
    assert scene.points[-1].color == dict(scene.legend["entries"])["Other plates inside a plate"]
    assert not any("Beam ends" in text for text, _colour in scene.legend["entries"])


def test_query_leaves_the_project_unchanged():
    from anygeometry.serialization import to_dict
    p = Project("unchanged"); plate(p, DECK); beam(p, (1, 1, 0), (3, 1, 0))
    before, members = to_dict(p.geometry), len(p.geometry.members)
    geometry_intersections(p); topology_intersections(p)
    assert to_dict(p.geometry) == before and len(p.geometry.members) == members


def test_overlapping_plates_are_named_and_hide_no_other_crossing():
    p = Project("overlap")
    deck = plate(p, [(0, 0, 0), (6, 0, 0), (6, 4, 0), (0, 4, 0)])
    plate(p, [(2, 1, -1), (2, 3, -1), (2, 3, 1), (2, 1, 1)])
    p.geometry.add_line(*p.geometry.add_points(((1, 1, 0), (1, 3, 0))))
    before = geometry_intersections(p)
    lying = plate(p, [(4, 1, 0), (5, 1, 0), (5, 3, 0), (4, 3, 0)])
    result = geometry_intersections(p)
    assert before.complete and not before.unknown_edges and not result.complete
    assert spans(result, "plate_lines") == spans(before, "plate_lines") == {((2, 1, 0), (2, 3, 0))}
    assert result.note == f"Crossings not calculated: face {deck} with face {lying} (they overlap in one plane)"
    assert len(result.unknown_edges) == 8                       # the outlines of both


def test_a_model_refused_for_meshing_only_shows_every_crossing():
    p = Project("warped")
    plate(p, [(0, 0, 0), (6, 0, 0), (6, 4, 0), (0, 4, 0)])
    plate(p, [(2, 1, -1), (2, 3, -1), (2, 3, 1), (2, 1, 1)])
    p.edge_sections[p.geometry.add_line(*p.geometry.add_points(((40, 0, 0), (41, 0, 0))))] = "far away"
    before = geometry_intersections(p)
    ring = p.geometry.add_points(((20, 0, 4), (22, 0, 5), (22, 2, 4), (20, 2, 5)))         # warped, and nothing meets it
    p.geometry.add_face([p.geometry.add_line(ring[i - 1], ring[i]) for i in range(4)])
    result = geometry_intersections(p)
    assert spans(result, "plate_lines") == spans(before, "plate_lines") == {((2, 1, 0), (2, 3, 0))}
    assert result.complete and not result.note and not result.unknown_edges


def test_a_surface_that_cannot_be_calculated_hides_only_its_own_crossings():
    p = Project("turned")
    g = p.geometry
    plate(p, [(-3, -3, 0), (3, -3, 0), (3, 3, 0), (-3, 3, 0)])
    plate(p, [(-1, 0, -1), (1, 0, -1), (1, 0, 1), (-1, 0, 1)])
    faces = [face for start in ((2, 0, -1), (-2, 0, -1), (0, 2, -1), (0, -2, -1))
             for face in g.revolve([g.add_line(*g.add_points((start, tuple(.8 * v for v in start[:2]) + (1,))))],
                                   (0, 0, 0), (0, 0, 1), .5, 1)]
    result = geometry_intersections(p)
    assert spans(result, "plate_lines") == {((-1, 0, 0), (1, 0, 0))} and not result.complete
    assert result.note.count("face ") >= 3 and "and 1 more" in result.note and len(faces) == 4


def test_plates_with_unknown_crossings_are_outlined_in_the_view():
    from anyfem.presentation.colour_modes import UNKNOWN_CROSSINGS, colour_scene
    from anyfem.ui.scene import build_geometry_scene
    p, _edge = shared_seam(third=True)
    scene = build_geometry_scene(p)
    def view():
        return colour_scene(scene, p, "intersections", intersections=geometry_intersections(p))
    assert UNKNOWN_CROSSINGS not in {line.color for line in view().lines} | {colour for _, colour in view().legend["entries"]}
    plate(p, [(3, 1, 0), (3.5, 1, 0), (3.5, 3, 0), (3, 3, 0)])
    result = view()
    assert sum(line.color == UNKNOWN_CROSSINGS for line in result.lines) == 8
    assert ("Plates not fully calculated", UNKNOWN_CROSSINGS) in result.legend["entries"]
    assert "overlap in one plane" in result.legend["note"]


def test_an_anygeometry_without_a_survey_keeps_the_shared_edges(monkeypatch):
    import anygeometry
    monkeypatch.setattr(anygeometry, "survey_intersections", None)         # a name that is taken away is loaded again when it is asked for
    p, _edge = shared_seam(third=True)
    plate(p, [(1, 1, 0), (3, 1, 0), (3, 3, 0), (1, 3, 0)])     # overlaps the deck over an area
    result = geometry_intersections(p)
    assert not result.complete and result.note.startswith("Only shared edges are shown")
    assert spans(result, "plate_lines") == {((2, 0, 0), (2, 4, 0))}


def grid_mesh(with_bulkhead=True, with_beam=True, pillar=True):
    """A 4 x 2 deck, a bulkhead at x=2 and a beam along y=1."""
    nodes, quads = {}, {}
    def node(x, y, z):
        key = next((n for n, q in nodes.items() if np.allclose(q, (x, y, z))), None)
        if key is None:
            key = len(nodes) + 1; nodes[key] = np.array([x, y, z], dtype=float)
        return key
    for x in range(4):
        for y in range(2):
            quads[len(quads) + 1] = tuple(node(*q) for q in ((x, y, 0), (x+1, y, 0), (x+1, y+1, 0), (x, y+1, 0)))
    if with_bulkhead:
        for y in range(2):
            quads[len(quads) + 1] = tuple(node(*q) for q in ((2, y, 0), (2, y+1, 0), (2, y+1, 1), (2, y, 1)))
    beams = {}
    if with_beam:
        beams = {100 + x: (node(x, 1, 0), node(x+1, 1, 0)) for x in range(4)}
        beams[110] = (node(0, 0, 0), node(1, 0, 0))            # on the outline
    if pillar:
        beams[120] = (node(1, 1, 0), node(1, 1, 1))            # ends on the beam line: no point
    return Mesh(nodes=nodes, quads=quads, beams=beams)


def test_mesh_lines_follow_the_connected_elements():
    result = mesh_intersections(grid_mesh())
    assert result.complete
    assert spans(result, "plate_lines") == {((2, 0, 0), (2, 1, 0)), ((2, 1, 0), (2, 2, 0))}
    assert spans(result, "beam_lines") == {((x, 1, 0), (x+1, 1, 0)) for x in range(4)}
    assert not len(result.points)
    alone = mesh_intersections(grid_mesh(with_bulkhead=False, with_beam=False))
    assert not alone.plate_lines and not alone.beam_lines and points(alone) == {(1, 1, 0)}


def test_mesh_offset_and_tied_beams_are_drawn_on_the_plate():
    from anymesher.mesh import Coupling
    mesh = grid_mesh(with_bulkhead=False, with_beam=False, pillar=False)
    at = {tuple(q): n for n, q in mesh.nodes.items()}
    mesh.nodes.update({50: np.array([1., 1, .2]), 51: np.array([2., 1, .2]),      # stands off two plate nodes
                       60: np.array([.5, .5, .1]), 61: np.array([1.5, .5, .1]),   # tied inside two elements
                       70: np.array([3.5, .5, 0]), 71: np.array([3.5, .5, 1])})   # pillar tied inside an element
    mesh.beams.update({200: (50, 51), 201: (60, 61), 202: (70, 71)})
    def tie(node, x):
        ring = tuple(at[q] for q in ((x, 0, 0), (x+1, 0, 0), (x+1, 1, 0), (x, 1, 0)))
        return Coupling(node, ring, (.25,)*4, (0., 0., 0.))
    mesh.couplings.update({1: Coupling.node_to_node(50, at[1, 1, 0], (0, 0, .2)),
                           2: Coupling.node_to_node(51, at[2, 1, 0], (0, 0, .2)),
                           3: tie(60, 0), 4: tie(61, 1), 5: tie(70, 3)})
    result = mesh_intersections(mesh)
    assert spans(result, "beam_lines") == {((1, 1, 0), (2, 1, 0)), ((.5, .5, 0), (1.5, .5, 0))}
    assert points(result) == {(3.5, .5, 0)}


def test_quadratic_mesh_lines_follow_the_mid_side_nodes():
    at = lambda x, y: (x, y, x * (2. - x))                     # a deck curved along x
    nodes, ids, quads = {}, {}, {}
    def node(*position):
        return ids.setdefault(position, len(ids) + 1)
    def element(corner):
        ring = [corner(*q) for q in ((0, 0), (2, 0), (2, 2), (0, 2), (1, 0), (2, 1), (1, 2), (0, 1))]
        quads[len(quads) + 1] = tuple(node(*position) for position in ring)
    element(lambda u, v: at(u, v)); element(lambda u, v: at(u, v + 2.))
    element(lambda u, v: (*at(u, 2.)[:2], at(u, 2.)[2] + v))   # a web standing on the seam y=2
    first = ids[at(1, 2.)]                                     # node 0 is a real node of an imported mesh
    ids = {position: 0 if identifier == first else identifier for position, identifier in ids.items()}
    quads = {element: tuple(0 if n == first else n for n in ring) for element, ring in quads.items()}
    nodes = {identifier: np.array(position, dtype=float) for position, identifier in ids.items()}
    seam = tuple(ids[at(x, 2.)] for x in (0, 1, 2))
    web = Mesh(nodes=nodes, quads=quads, order="quadratic")
    assert [sorted(line.tolist()) for line in mesh_intersections(web).plate_lines] == [[[0, 2, 0], [1, 2, 1], [2, 2, 0]]]
    deck = Mesh(nodes=nodes, quads={1: quads[1], 2: quads[2]}, beams={9: seam}, order="quadratic")
    result = mesh_intersections(deck)
    assert [sorted(line.tolist()) for line in result.beam_lines] == [[[0, 2, 0], [1, 2, 1], [2, 2, 0]]] and not len(result.points)


def test_plate_edges_are_every_plate_boundary_once_except_joints():
    p = Project("edges"); g = p.geometry
    a, b, c, d, e, f = (g.add_point(*q) for q in ((0, 0, 0), (2, 0, 0), (4, 0, 0), (4, 4, 0), (2, 4, 0), (0, 4, 0)))
    g.add_plate([a, b, e, f]); g.add_plate([b, c, d, e])
    beam(p, (0, 0, 3), (4, 0, 3))                                       # not on any plate
    found = topology_intersections(p)
    assert len(found.plate_edges) == len(found.edge_ids) == 7           # the seam once, the free beam never
    g.add_plate([b, e, g.add_point(2, 4, 1), g.add_point(2, 0, 1)])     # now the seam is a joint
    found = topology_intersections(p)
    assert len(found.plate_edges) == 9 and spans(found, "plate_lines") == {((2, 0, 0), (2, 4, 0))}
    assert not spans(found, "plate_edges") & spans(found, "plate_lines")
    assert spans(geometry_intersections(p), "plate_edges") == spans(found, "plate_edges")


def test_mesh_plate_edges_are_outlines_corners_and_seams():
    mesh = grid_mesh(with_beam=False, pillar=False)
    free = {((x, y, 0), (x+1, y, 0)) for x in range(4) for y in (0, 2)} | {
        ((x, y, 0), (x, y+1, 0)) for x in (0, 4) for y in range(2)}
    web = {((2, 0, 1), (2, 1, 1)), ((2, 1, 1), (2, 2, 1)), ((2, 0, 0), (2, 0, 1)), ((2, 2, 0), (2, 2, 1))}
    assert spans(mesh_intersections(mesh), "plate_edges") == free | web
    flat = grid_mesh(with_bulkhead=False, with_beam=False, pillar=False)
    assert spans(mesh_intersections(flat), "plate_edges") == free
    assert "seams in one plane" in mesh_intersections(flat).note        # no element says which plate it is
    flat.elements_of_face = {1: [1, 2, 3, 4], 2: [5, 6, 7, 8]}          # two plates in one plane
    assert not mesh_intersections(flat).note
    assert spans(mesh_intersections(flat), "plate_edges") == free | {((2, 0, 0), (2, 1, 0)), ((2, 1, 0), (2, 2, 0))}


def tube():
    from anyfem.commands import AddFeature, CommandStack
    p = Project("tube")
    CommandStack(p).run(AddFeature(kind="generator.cylinder", parameters={
        "radius": 1., "height": 2., "circumferential_segments": 12, "longitudinal_spacing": 1., "ring_spacing": 1.}))
    return p


def test_seams_of_a_generated_part_appear_only_when_it_is_exploded():
    from anyfem.selection import collapsed_plate_groups
    p = tube(); base = build_geometry_scene(p, show_beam_sections=False); found = topology_intersections(p)
    def heights(parts):
        scene = colour_scene(base, p, "intersections", intersections=found, parts=parts)
        edges = [line.points for line in scene.lines if line.width == VisualizationStyle().plate_edge_width]
        return {(round(float(e[0][2]), 6), round(float(e[-1][2]), 6)) for e in edges}, len(edges)
    levels, count = heights(collapsed_plate_groups(p))
    assert levels == {(0., 0.), (2., 2.)}                               # only the two open ends
    feature = p.geometry.features.records[0].feature_id
    assert collapsed_plate_groups(p, {feature}) == []
    assert heights(())[1] == len(found.plate_edges) > count


def test_corners_inside_a_generated_part_stay_visible():
    found = IntersectionSet(plate_edges=(np.eye(3)[:2], np.eye(3)[1:]), edge_seams=((1, 2), None))
    p = Project("corner"); plate(p, DECK); base = build_geometry_scene(p)
    count = lambda parts: len(colour_scene(base, p, "intersections", intersections=found, parts=parts).lines)
    assert count([{1, 2}]) == 1 and count([{1}, {2}]) == 2 and count(()) == 2


FOUND = IntersectionSet(
    plate_edges=(np.array([[0., 0, 0], [4, 0, 0]]), np.array([[4., 0, 0], [4, 4, 0]])), edge_ids=(1, 99),
    plate_lines=(np.array([[2., 0, 0], [2, 4, 0]]),), beam_lines=(np.array([[1., 1, 0], [3, 1, 0]]),),
    points=np.array([[1., 3, 0]]))


def test_scene_is_a_wireframe_of_three_line_types_and_keeps_the_cache():
    p = Project("scene"); face = plate(p, DECK); beam(p, (1, 1, 0), (3, 1, 0))
    base = build_geometry_scene(p, show_beam_sections=False); lines = list(base.lines)
    scene = colour_scene(base, p, "intersections", intersections=FOUND)
    assert all(patch.wireframe for patch in scene.faces) and not any(patch.wireframe for patch in base.faces)
    assert [patch.ref for patch in scene.faces] == [EntityRef("face", face)]        # still selectable
    style = VisualizationStyle()
    assert [(line.color, line.width) for line in scene.lines] == [
        (style.plate_edge_color, style.plate_edge_width)] * 2 + [
        (style.plate_intersection_color, style.plate_intersection_width),
        (style.beam_intersection_color, style.beam_intersection_width)]
    assert style.plate_intersection_width > style.beam_intersection_width > style.plate_edge_width
    assert all(line.annotation and line.draw_overlay for line in scene.lines)
    # A plate edge that the ordinary view lets you pick stays pickable; an edge it hides does not appear.
    assert [line.ref for line in scene.lines] == [EntityRef("edge", 1), None, None, None]
    assert [marker.color for marker in scene.points] == [style.beam_intersection_color]
    assert base.lines == lines and scene.legend["title"] == "Internal intersections" and not scene.legend["note"]


def test_each_line_type_follows_its_own_colour_and_thickness():
    p = Project("style"); plate(p, DECK)
    style = VisualizationStyle(plate_edge_color="#111111", plate_edge_width=3, plate_intersection_color="#222222",
                               plate_intersection_width=2, beam_intersection_color="#333333", beam_intersection_width=9)
    scene = colour_scene(build_geometry_scene(p), p, "intersections", intersections=FOUND, style=style)
    # The thinner of the two intersection types is drawn last, so it stays visible on a shared line.
    assert [(line.color, line.width) for line in scene.lines[1:]] == [("#111111", 3), ("#333333", 9), ("#222222", 2)]
    assert [colour for _text, colour in scene.legend["entries"][:3]] == ["#111111", "#222222", "#333333"]
    for name in ("plate_edge_width", "plate_intersection_width", "beam_intersection_width"):
        for wrong in (0, 13):
            with pytest.raises(ValueError):
                VisualizationStyle(**{name: wrong})


def test_beam_bodies_are_not_drawn_or_picked_in_the_wireframe():
    p = Project("bodies"); plate(p, DECK)
    base = build_geometry_scene(p)
    base.faces.append(FacePatch(EntityRef("edge", 1), [np.eye(3)], ["#c1663a"]))
    scene = colour_scene(base, p, "intersections", intersections=FOUND)
    assert [patch.ref.kind for patch in scene.faces] == ["face"]


def test_model_without_plates_says_so():
    p = Project("frame"); beam(p, (0, 0, 0), (1, 0, 0))
    scene = colour_scene(build_geometry_scene(p, show_beam_sections=False), p, "intersections", intersections=topology_intersections(p))
    assert not scene.lines and "No plates" in scene.legend["note"]
    bodies = Scene(faces=[FacePatch(EntityRef("edge", 1), [np.eye(3)], ["#c1663a"])])
    assert "No plates" in colour_scene(bodies, p, "intersections", intersections=IntersectionSet()).legend["note"]


def test_legend_never_presents_a_partial_result_as_complete():
    p = Project("partial"); plate(p, DECK); base = build_geometry_scene(p)
    partial = IntersectionSet(complete=False, note="Calculating plate crossings")
    assert "Calculating" in colour_scene(base, p, "intersections", intersections=partial).legend["note"]
    assert "Not calculated" in colour_scene(base, p, "intersections").legend["note"]


def warped_plate(project, points):
    geometry = project.geometry; ring = geometry.add_points(points)
    return geometry.add_face([geometry.add_line(a, b) for a, b in zip(ring, ring[1:] + ring[:1])])


def flat_and_warped():
    """A deck, a flat plate across it at x = 1, a warped one across it near x = 3, and an upright beam at x = 2 and a level one at y = 2."""
    p = Project("both"); deck = plate(p, ((0, 0, 0), (4, 0, 0), (4, 4, 0), (0, 4, 0))); plate(p, ((1, -1, -1), (1, 5, -1), (1, 5, 1), (1, -1, 1)))
    warped = warped_plate(p, ((3, -1, -1), (3, 5, -1), (3.4, 5, 1), (3, -1, 1)))
    for a, b in (((2, 1, -1), (2, 1, 1)), ((2.5, 2, .5), (4, 2, .5))):
        p.geometry.add_member((p.geometry.add_line(*p.geometry.add_points((a, b))),))
    return p, deck, warped


@pytest.mark.parametrize("given_up", [False, True])
@pytest.mark.parametrize("marks", [True, False])
def test_only_crossings_with_the_warped_plate_are_approximate(monkeypatch, given_up, marks):
    """Also what the survey keeps of a pair that it gives up on, which it names in ``refused`` alone; and with a survey of an
    ANYgeometry that does not mark its approximate lines."""
    import anygeometry
    from dataclasses import fields, replace
    from types import SimpleNamespace
    survey = anygeometry.survey_intersections

    def refuse(*args, **options):
        found = survey(*args, **options)
        assert found.approximate and not found.refused
        if given_up:
            found = replace(found, approximate=(), refused=found.approximate)
        assert found.approximate_lines and found.approximate_contacts
        return found if marks else SimpleNamespace(**{item.name: getattr(found, item.name) for item in fields(found)
                                                      if item.name not in ("approximate_lines", "approximate_contacts")})
    if given_up or not marks:
        monkeypatch.setattr(anygeometry, "survey_intersections", refuse)
    p, _deck, _warped = flat_and_warped(); found = geometry_intersections(p)
    assert {x for line in found.plate_lines for x in line[:, 0]} == {1.} and found.points.tolist() == [[2, 1, 0]]
    near = np.vstack(found.approximate_plate_lines); assert near[:, 0].min() > 2.9 and np.ptp(near[:, 1]) == pytest.approx(4, abs=1e-6)
    assert len(found.approximate_points) == 1 and 3 < found.approximate_points[0][0] < 3.4 and not len(found.approximate_beam_lines)
    assert bool(found.unknown_edges) == given_up


def test_an_exact_line_is_not_dashed_when_its_pair_is_refused_for_another_place(monkeypatch):
    """The names of a pair do not tell which lines are approximate; the marks of the survey do.  An exact contact is a dot, as before."""
    import anygeometry
    from dataclasses import replace
    survey = anygeometry.survey_intersections

    def refuse(*args, **options):
        found = survey(*args, **options); reason, = {item.reason for item in found.approximate}
        paths = {(path.owners, path.source_edge): path for item in found.arrangements if item.face_id == deck
                 for path in item.paths if len(path.owners) > 1}
        exact = tuple(paths.values()); assert exact and not {warped} & {face for path in exact for face in path.owners}
        pairs = [tuple(("face", face) for face in path.owners) for path in exact]
        pairs += [(("member", member), ("face", contact.face_id)) for contact in found.contacts if contact.face_id == deck
                  for member, _at in contact.member_parameters]
        return replace(found, arrangements=(), loose=((deck, exact), *found.loose),
                       refused=tuple(anygeometry.RefusedIntersection(pair, reason) for pair in pairs))
    monkeypatch.setattr(anygeometry, "survey_intersections", refuse)
    p, deck, warped = flat_and_warped(); found = geometry_intersections(p)
    assert {x for line in found.plate_lines for x in line[:, 0]} == {1.} and found.points.tolist() == [[2, 1, 0]]
    assert np.vstack(found.approximate_plate_lines)[:, 0].min() > 2.9 and len(found.approximate_points) == 1


def test_a_side_of_a_warped_plate_on_a_flat_one_is_exact():
    p = Project("side"); plate(p, ((0, 0, 0), (4, 0, 0), (4, 4, 0), (0, 4, 0))); warped_plate(p, ((3, 1, 0), (3, 3, 0), (3.4, 3, 1), (3, 1, 1)))
    plate(p, ((20, 0, 0), (24, 0, 0), (24, 4, 0), (20, 4, 0))); plate(p, ((21, 0, 0), (25, 0, 0), (25, 4, 0), (21, 4, 0)))       # no plan
    found = geometry_intersections(p); assert "approximate" in found.note and not found.approximate_plate_lines
    assert {x for line in found.plate_lines for x in line[:, 0]} == {3.}


def test_a_beam_that_meets_a_warped_plate_at_the_end_of_their_line_has_a_cross():
    p = Project("end"); plate(p, ((0, 2, -1), (4, 2, -1), (4, 2, .5), (0, 2, .5)))
    warped_plate(p, ((3, -1, -1), (3, 5, -1), (3.4, 5, 1), (3, -1, 1)))
    p.geometry.add_member((next(edge for edge, item in p.geometry.edges.items() if {
        tuple(p.geometry.vertex_position(at)) for at in (item.start, item.end)} == {(0., 2., .5), (4., 2., .5)}),))
    found = geometry_intersections(p); line, = found.approximate_plate_lines; point, = found.approximate_points
    assert min(np.linalg.norm(line[[0, -1]] - point, axis=1)) < 1e-6 and not len(found.points)


def test_a_beam_through_a_flat_and_a_warped_plate_at_one_point_has_a_dot_and_a_cross():
    p = Project("one point"); plate(p, ((0, 0, .125), (4, 0, .125), (4, 4, .125), (0, 4, .125)))
    warped_plate(p, ((0, 0, 0), (2, 0, .25), (2, 2, 0), (0, 2, .25)))
    p.geometry.add_member((p.geometry.add_line(*p.geometry.add_points(((1, 1, -1), (1, 1, 1)))),))
    found = geometry_intersections(p)
    for (point,) in (found.points, found.approximate_points):
        assert np.allclose(point, (1, 1, .125))


def test_a_line_that_is_also_found_exactly_is_exact():
    from anyfem.presentation.intersections import _Lines
    near, exact = np.array(((3., 0, 0), (3, 4, 0))), np.array(((1., 0, 0), (1, 4, 0)))
    lines = _Lines(); lines.add(near, True); lines.add(exact); assert len(lines.approximate()) == 1
    lines.add(near[::-1]); assert len(lines.result()) == 2 and not lines.approximate()


def test_dashes_cover_the_line_with_gaps_and_never_become_too_many():
    from anyfem.presentation.intersections import DASHES_LIMIT, crosses, dashed
    turn = np.linspace(0, 2 * np.pi, 65); circle = np.column_stack((np.cos(turn), np.sin(turn), 0 * turn))
    for line, size in ((np.array(((0, 0, 0), (10, 0, 0.))), 12), (circle, 3.), (np.array(((0, 0, 0), (.001, 0, 0.))), 12)):
        dashes = dashed([line], size); length = np.linalg.norm(np.diff(line, axis=0), axis=1).sum()
        assert len(dashes) == max(2, round(length / size * 12 + .6))
        assert line is circle or np.allclose(dashes[0][0], line[0]) and np.allclose(dashes[-1][-1], line[-1])
        drawn = sum(np.linalg.norm(np.diff(dash, axis=0), axis=1).sum() for dash in dashes)
        assert .3 * length < drawn < .6 * length
        around = dashes[1:] + dashes[:1] if line is circle else dashes[1:]          # a closed line has a gap where it closes
        gaps = [np.linalg.norm(two[0] - one[-1]) for one, two in zip(dashes, around)]; assert min(gaps) > .9 * max(gaps) > 0
    inner = np.concatenate(dashed([circle], 3.)); assert np.abs(np.linalg.norm(inner, axis=1) - 1).max() < 2e-3
    many = [np.array(((0, i, 0), (10., i, 0))) for i in range(1000)]; assert 2000 <= len(dashed(many, 10.)) <= DASHES_LIMIT
    for nothing in (np.zeros((2, 3)), np.ones((5, 3))):
        assert len(dashed([nothing], 1.)) == len(dashed([nothing], 0.)) == 2
    assert dashed((), 1.) == [] and crosses(np.empty((0, 3)), 1.) == []
    assert all(np.allclose(line.mean(axis=0), (1, 2, 3)) for line in crosses(np.array([(1., 2, 3)]), 5.))


def test_approximate_crossings_are_dashed_and_crossed_without_the_legend():
    from dataclasses import replace as changed
    from anyfem.presentation.colour_modes import colour_scene
    from anyfem.ui.scene import build_geometry_scene
    p = Project("dashes"); plate(p, ((0, 0, 0), (4, 0, 0), (4, 4, 0), (0, 4, 0))); found = geometry_intersections(p)
    scene, line, point = build_geometry_scene(p), np.array(((1., 0, 0), (1, 4, 0))), np.array([(2., 2, 0)])

    def view(**fields):
        return colour_scene(scene, p, "intersections", intersections=changed(found, **fields))
    roles = lambda result: [item.role for item in result.lines if item.role != "plate_edge"]
    plain = view(plate_lines=(line,), points=point); assert roles(plain) == ["plate_intersection"] and len(plain.points) == 1
    assert not any("pproximate" in text for text, _colour in plain.legend["entries"])
    near = view(approximate_plate_lines=(line,), approximate_points=point); assert not near.points
    assert roles(near).count("plate_intersection") >= 2 and roles(near).count("beam_intersection") == 3
    assert [text for text, _colour in near.legend["entries"]][-2:] == ["Approximate (dashed line)", "Approximate (cross)"]
    beam = view(approximate_beam_lines=(line,), approximate_plate_points=point, approximate_points=point); assert not beam.points
    assert [text for text, _colour in beam.legend["entries"]][-2:] == ["Approximate (cross)", "Approximate (dashed line or cross)"]
    joints = view(plate_edges=(), edge_ids=(), edge_seams=(), plate_lines=found.plate_edges, approximate_points=point)
    assert all(np.ptp(item.points, axis=0).min() > 0 for item in joints.lines if item.role == "beam_intersection")
    short = view(approximate_plate_lines=(np.array(((1., 1, 0), (1.01, 1, 0))),)); assert roles(short) == ["plate_intersection"] * 5     # and a cross
    assert short.legend["entries"][-1][0] == "Approximate (dashed line or cross)"
