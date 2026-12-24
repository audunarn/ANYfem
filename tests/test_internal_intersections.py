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
from anyfem.ui.scene import build_geometry_scene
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
    assert scene.points[-1].color == dict(scene.legend["entries"])["Other plates (thick)"]
    assert not any("Beam ends" in text for text, _colour in scene.legend["entries"])


def test_query_leaves_the_project_unchanged():
    from anygeometry.serialization import to_dict
    p = Project("unchanged"); plate(p, DECK); beam(p, (1, 1, 0), (3, 1, 0))
    before, members = to_dict(p.geometry), len(p.geometry.members)
    geometry_intersections(p); topology_intersections(p)
    assert to_dict(p.geometry) == before and len(p.geometry.members) == members


def test_refusal_keeps_shared_edges_and_states_the_reason():
    p, _edge = shared_seam(third=True)
    plate(p, [(1, 1, 0), (3, 1, 0), (3, 3, 0), (1, 3, 0)])     # overlaps the deck over an area
    result = geometry_intersections(p)
    assert not result.complete and result.note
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


def test_scene_draws_plates_thick_beams_thin_and_keeps_the_cache():
    p = Project("scene"); face = plate(p, DECK); plate(p, [(2, -1, -1), (2, 5, -1), (2, 5, 1), (2, -1, 1)])
    base = build_geometry_scene(p)
    colours = [tuple(patch.colors) for patch in base.faces]
    found = IntersectionSet(plate_lines=(np.array([[2., 0, 0], [2, 4, 0]]),),
                            beam_lines=(np.array([[1., 1, 0], [3, 1, 0]]),), points=np.array([[1., 3, 0]]))
    scene = colour_scene(base, p, "intersections", intersections=found)
    added = scene.lines[len(base.lines):]
    assert len(added) == 2 and added[0].width >= 2 * added[1].width
    assert added[0].color != added[1].color
    assert all(line.ref is None and line.annotation and line.draw_overlay for line in added)
    assert all(line.width < added[1].width for line in scene.lines[:len(base.lines)])
    assert len(scene.points) == len(base.points) + 1 and scene.points[-1].ref is None
    assert scene.points[-1].color not in {marker.color for marker in scene.points[:-1]}
    assert [marker.ref for marker in scene.points[:-1]] == [marker.ref for marker in base.points]
    assert [tuple(patch.colors) for patch in base.faces] == colours
    assert [patch.ref for patch in scene.faces] == [patch.ref for patch in base.faces]
    assert EntityRef("face", face) in [patch.ref for patch in scene.faces]
    assert scene.legend["title"] == "Internal intersections" and not scene.legend["note"]


def test_legend_never_presents_a_partial_result_as_complete():
    p = Project("partial"); plate(p, DECK); base = build_geometry_scene(p)
    partial = IntersectionSet(complete=False, note="Calculating plate crossings")
    assert "Calculating" in colour_scene(base, p, "intersections", intersections=partial).legend["note"]
    assert "Not calculated" in colour_scene(base, p, "intersections").legend["note"]
