"""Plate panels from the intersection plan: every case is a small model with a known answer."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from anyfem import Project, steel
from anyfem.commands import NeutralTrimHole
from anyfem.model.sections import BeamSection, PlateSection
from anyfem.plan_handover import PlanShelf
from anyfem.presentation.intersections import geometry_intersections, intersect_snapshot_project
from anyfem.presentation.panels import _slabs, describe_panel, describe_plate, panel_at

DECK = ((0, 0, 0), (4, 0, 0), (4, 2, 0), (0, 2, 0))
NEXT = ((4, 0, 0), (7, 0, 0), (7, 2, 0), (4, 2, 0))


def model():
    made = Project("panels")
    made.materials["S355"] = steel("S355", .012)
    made.materials["S235"] = steel("S235", .012)
    for name, thickness, material in (("P", .012, "S355"), ("P again", .012, "S355"), ("Q", .02, "S355"), ("soft", .012, "S235"),
                                      ("lost", .012, "gone")):
        made.plate_sections[name] = PlateSection(name, thickness, material)
    for name, web in (("stiffener", .2), ("girder", .6), ("like a stiffener", .25)):
        made.beam_sections[name] = BeamSection(name, "T-bar", "S355", web, .01, .1, .01)
    made.beam_sections["flat"] = BeamSection("flat", "Flatbar", "S355", 0., 0., .01, .12)
    made.beam_sections["flat, lying"] = BeamSection("flat, lying", "Flatbar", "S355", 0., 0., .12, .01, rotation_deg=90.)
    made.beam_sections["leaning"] = BeamSection("leaning", "T-bar", "S355", .6, .01, .1, .01, rotation_deg=30.)
    return made


def points(project, places):
    geometry, found = project.geometry, []
    for place in places:
        near = [number for number in geometry.vertices if np.allclose(geometry.vertex_position(number), place, rtol=0., atol=1e-9)]
        found.append(near[0] if near else geometry.add_point(*place))
    return found


def plate(project, places, section="P"):
    face = project.geometry.add_plate(points(project, places))
    if section:
        project.face_sections[face] = section
    return face


def beam(project, start, end, section="stiffener"):
    edge = project.geometry.add_line(*points(project, (start, end)))
    project.geometry.add_member((edge,))
    if section:
        project.edge_sections[edge] = section
    return edge


def panels(project):
    """By both routes of the view, which must agree."""
    found = geometry_intersections(project).panels
    shared = intersect_snapshot_project(project=project, plan_request=PlanShelf().request(project)).lines.panels
    assert not found.error and found.panels == shared.panels and found.undivided == shared.undivided
    return found


def sizes(found):
    return sorted((round(panel.length, 9), round(panel.width, 9)) for panel in found.panels if panel.shape == "rectangle")


def one(found):
    assert len(found.panels) == 1
    return found.panels[0]


def supported(project, places=DECK):
    """Plates round the outline, so that no edge is free."""
    for a, b in zip(places, places[1:] + places[:1]):
        plate(project, (a, b, (b[0], b[1], b[2] - 1), (a[0], a[1], a[2] - 1)))


def of(found, face):
    return [panel for panel in found.panels if any(owner == face for owner, _cell in panel.cells)]


def test_a_plate_held_on_all_sides_is_ready():
    p = model(); face = plate(p, DECK); supported(p)
    panel, = of(panels(p), face)
    assert (panel.status, panel.shape, panel.length, panel.width) == ("ready", "rectangle", 4., 2.)
    assert (panel.thickness, panel.material, panel.openings) == (.012, "S355", 0)
    assert [side.kinds for side in panel.sides] == [("plate",)] * 4 and len({side.plates for side in panel.sides}) == 4


def test_a_plate_that_nothing_meets_is_one_panel():
    p = model(); face = plate(p, DECK)
    beam(p, (0, 0, 5), (4, 0, 5))                                           # clear of the plate
    found = panels(p); panel = one(found)
    assert (panel.shape, panel.length, panel.width) == ("rectangle", 4., 2.) and panel.refused == ("a free edge",)
    assert [side.kinds for side in panel.sides] == [("free",)] * 4 and area(found, 0) == pytest.approx(8.)
    NeutralTrimHole(face, (2, 1, 0), .5).do(p)
    found = panels(p)
    assert one(found).openings == 1 and area(found, 0) == pytest.approx(8 - np.pi / 4, rel=2e-3)


@pytest.mark.parametrize("held, ready", [("long", True), ("long and one end", True), ("long and part of an end", True), ("short", False),
                                         ("one long", False), ("long but for a part", False)])
def test_a_free_short_side_is_an_end_of_the_panel(held, ready):
    long, ends = [((0, 0, 0), (4, 0, 0)), ((4, 2, 0), (0, 2, 0))], [((4, 0, 0), (4, 2, 0)), ((0, 2, 0), (0, 0, 0))]
    p = model(); face = plate(p, DECK)
    for a, b in {"long": long, "long and one end": long + ends[:1], "long and part of an end": long + [((4, 0, 0), (4, 1, 0))], "short": ends,
                 "one long": long[:1] + ends, "long but for a part": long[:1] + [((4, 2, 0), (1, 2, 0))] + ends}[held]:
        plate(p, (a, b, (*b[:2], -1), (*a[:2], -1)))
    panel, = of(panels(p), face)
    assert (panel.length, panel.width, panel.unclear) == (4., 2., ()) and panel.refused == (() if ready else ("a free edge",))
    assert any("free" in side.kinds for side in panel.sides)
    assert held != "long and part of an end" or ("free", "plate") in {side.kinds for side in panel.sides}


@pytest.mark.parametrize("more, ready", [(0., False), (1.8e-6, False), (1.96e-6, True), (1e-5, True)])
def test_a_nearly_square_panel_does_not_depend_on_the_order_of_its_corners(more, ready):
    """Opposite sides differ by 1e-7, as after rounding; the sides held are the longer ones, and the others are free."""
    corners, found = ((0, 0, 0), (2 + more, 0, 0), (2 + more + 1e-7, 2, 0), (0, 2, 0)), set()
    for order in (1, -1):
        for start in range(4):
            p = model(); ring = (corners[start:] + corners[:start])[::order]; face = plate(p, ring)
            for a, b in (corners[:2], corners[2:]):
                plate(p, (a, b, (*b[:2], -1), (*a[:2], -1)))
            panel, = of(panels(p), face); assert panel.shape == "rectangle"; found.add(panel.refused)
    assert found == {() if ready else ("a free edge",)}


def test_a_free_side_of_a_square_and_of_an_opening_is_no_end():
    square = ((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0)); p = model(); face = plate(p, square)
    for a, b in zip(square, square[1:]):
        plate(p, (a, b, (*b[:2], -1), (*a[:2], -1)))
    panel, = of(panels(p), face); assert panel.refused == ("a free edge",) and panel.length == panel.width
    p = model(); face = plate(p, DECK); supported(p); NeutralTrimHole(face, (2, 1, 0), .5).do(p)
    panel, = of(panels(p), face); assert "a free edge" in panel.refused


def test_a_strip_between_stiffeners_ends_at_a_free_edge():
    """The 4 x 2 m plate with a stiffener along it: both strips have a free long side.  Three make a middle strip that has none."""
    p = model(); plate(p, DECK)
    for y in (.5, 1., 1.5):
        beam(p, (0, y, 0), (4, y, 0))
    found = panels(p).panels; assert sorted(panel.status for panel in found) == ["ready", "ready", "refused", "refused"]
    for panel in found:
        assert (panel.status == "ready") == (sum(side.kinds == ("beam",) for side in panel.sides) == 2)


def test_a_lone_pipe_keeps_its_outline():
    p = model(); pipe(p); found = panels(p); panel = one(found)
    assert panel.refused == ("a curved plate", "a free edge") and area(found, 0) == pytest.approx(4 * np.pi, rel=.01)


def test_a_stiffener_divides_and_a_free_edge_is_refused():
    p = model(); plate(p, DECK); edge = beam(p, (0, 1, 0), (4, 1, 0))
    found = panels(p)
    assert sizes(found) == [(4., 1.), (4., 1.)]
    for panel in found.panels:
        assert panel.refused == ("a free edge",) and panel.status == "refused" and not panel.unclear
        side, = (side for side in panel.sides if side.kinds == ("beam",))
        assert side.beams == (edge,) and side.length == 4. and side.roles == ()


@pytest.mark.parametrize("start, end", [((0, 1, 0), (2.5, 1, 0)), ((1, 1, 0), (2.5, 1, 0))])
def test_a_beam_that_ends_inside_leaves_one_panel(start, end):
    p = model(); face = plate(p, DECK); supported(p); beam(p, start, end)
    panel, = of(panels(p), face)
    assert (panel.length, panel.width) == (4., 2.) and panel.refused == ("a beam that ends inside",) and len(panel.cells) > 1


def test_a_beam_on_a_part_of_a_seam_ends_inside_the_joined_panel():
    p = model(); face = plate(p, DECK); plate(p, NEXT); supported(p, ((0, 0, 0), (7, 0, 0), (7, 2, 0), (0, 2, 0)))
    beam(p, (4, 0, 0), (4, 1.2, 0))
    panel, = of(panels(p), face)
    assert (panel.status, panel.shape, panel.refused) == ("refused", "rectangle", ("a beam that ends inside",))
    assert (panel.length, panel.width) == pytest.approx((7., 2.))


def test_a_plate_that_ends_inside_leaves_one_panel():
    p = model(); face = plate(p, DECK); supported(p); plate(p, ((2, 0, -1), (2, 1.2, -1), (2, 1.2, 0), (2, 0, 0)))
    panel, = of(panels(p), face)
    assert (panel.length, panel.width) == (4., 2.) and panel.refused == ("a plate that ends inside",)


@pytest.mark.parametrize("section, reasons", [("P", ()), ("P again", ()), ("Q", ("two thicknesses",)), ("soft", ("two materials",)),
                                              (None, ("a plate without a thickness",)), ("lost", ("two materials",))])
def test_plates_in_one_plane_are_one_panel(section, reasons):
    p = model(); first = plate(p, DECK); second = plate(p, NEXT, section)
    supported(p, ((0, 0, 0), (7, 0, 0), (7, 2, 0), (0, 2, 0)))
    panel, = of(panels(p), first)
    assert {face for face, _cell in panel.cells} == {first, second} and panel.shape == "rectangle"
    assert (panel.length, panel.width) == pytest.approx((7., 2.)) and panel.refused == reasons


def test_a_missing_material_is_refused():
    p = model(); face = plate(p, DECK, "lost"); supported(p)
    panel, = of(panels(p), face)
    assert panel.refused == ("a plate without a material",)


def test_a_beam_on_the_seam_keeps_the_panels_apart():
    p = model(); plate(p, DECK); plate(p, NEXT); beam(p, (4, 0, 0), (4, 2, 0))
    assert sizes(panels(p)) == [(3., 2.), (4., 2.)]


@pytest.mark.parametrize("rise, kind", [(.4, "knuckle"), (1.2, "plate")])
def test_a_small_knuckle_is_unclear_and_a_corner_is_a_support(rise, kind):
    p = model(); first = plate(p, DECK); plate(p, ((4, 0, 0), (7, 0, rise), (7, 2, rise), (4, 2, 0)))
    panel, = of(panels(p), first)
    side, = (side for side in panel.sides if side.kinds != ("free",))
    assert side.kinds == (kind,) and (panel.status == "unclear") == (kind == "knuckle") and "a free edge" in panel.refused
    assert bool(panel.unclear) == (kind == "knuckle")


@pytest.mark.parametrize("start, end, shape, reason", [
    ((0, 0, 0), (4, 2, 0), "triangle", "a triangle"), ((0, .6, 0), (4, 1.4, 0), "quadrilateral", "four sides, but not a rectangle")])
def test_other_shapes_are_refused(start, end, shape, reason):
    p = model(); face = plate(p, DECK); supported(p); beam(p, start, end)
    found = of(panels(p), face)
    assert [panel.shape for panel in found] == [shape] * 2 and all(panel.refused == (reason,) for panel in found)
    assert all(panel.length is None and panel.width is None for panel in found)


def test_an_opening_is_refused_and_not_filled():
    p = model(); face = plate(p, DECK); supported(p); NeutralTrimHole(face, (2, 1, 0), .5).do(p)
    found = panels(p); panel, = of(found, face)
    assert panel.openings == 1 and set(panel.refused) == {"an opening", "a free edge"}
    index = found.panels.index(panel)
    assert area(found, index) == pytest.approx(8 - np.pi / 4, rel=2e-3)
    assert panel_at(found, (2, 1, 5), (0, 0, -1), lambda number, *_place: number == face) is None
    assert panel_at(found, (.5, 1, 5), (0, 0, -1))[:2] == (face, index)


def area(found, index):
    total = 0.
    for polygon, owner in zip(found.fills(), found.fill_panels):
        if owner == index:
            total += np.linalg.norm(np.cross(polygon - polygon[0], np.roll(polygon, -1, axis=0) - polygon[0]).sum(axis=0)) / 2
    return total


def test_a_beam_that_only_meets_the_plate_in_a_point_is_refused_in_its_own_panel():
    p = model(); face = plate(p, DECK); supported(p); beam(p, (0, 1, 0), (4, 1, 0)); beam(p, (2, .5, 0), (2, .5, -1))
    assert sorted(panel.refused for panel in of(panels(p), face)) == [(), ("a beam that meets it in a point",)]


def test_a_beam_that_meets_the_seam_of_two_joined_plates_is_refused():
    p = model(); face = plate(p, DECK); plate(p, NEXT); supported(p, ((0, 0, 0), (7, 0, 0), (7, 2, 0), (0, 2, 0)))
    beam(p, (4, 1, 0), (4, 1, -1))
    panel, = of(panels(p), face)
    assert len({number for number, _cell in panel.cells}) == 2 and panel.refused == ("a beam that meets it in a point",)


def test_a_beam_that_meets_a_stiffener_does_not_touch_the_panels():
    p = model(); face = plate(p, DECK); supported(p); beam(p, (0, 1, 0), (4, 1, 0)); beam(p, (2, 1, 0), (2, 1, -1))
    assert [panel.refused for panel in of(panels(p), face)] == [(), ()]


def test_the_corner_of_a_plate_that_touches_is_refused_in_its_own_panel():
    p = model(); face = plate(p, DECK); supported(p); beam(p, (0, 1, 0), (4, 1, 0))
    plate(p, ((2, 1.5, 0), (2.5, 1.5, 1), (1.5, 1.5, 1)))
    assert sorted(panel.refused for panel in of(panels(p), face)) == [(), ("a plate that touches it in a point",)]


def pipe(p):
    g = p.geometry
    ring = points(p, ((1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0)))
    middle = points(p, [(x * .5 ** .5, y * .5 ** .5, 0) for x, y in ((1, 1), (-1, 1), (-1, -1), (1, -1))])
    for face in g.extrude([g.add_arc(a, m, b) for a, m, b in zip(ring, middle, ring[1:] + ring[:1])], (0, 0, 2)):
        p.face_sections[face] = "P"


def test_curved_plates_are_refused_with_their_outline():
    p = model(); pipe(p)
    plate(p, ((-3, -3, 1), (3, -3, 1), (3, 3, 1), (-3, 3, 1)))
    found = panels(p)
    curved = [index for index, panel in enumerate(found.panels) if panel.shape == "curved plate"]
    assert all("a curved plate" in found.panels[index].refused for index in curved)
    # The seams of the pipe are no supports: two rings, above and below the plate, each of four quarters.
    assert len(curved) == 2 and all(len(found.panels[index].cells) == 4 for index in curved)
    assert sum(area(found, index) for index in curved) == pytest.approx(2 * np.pi * 2, rel=.01) and not found.whole
    flat = [panel for panel in found.panels if panel.shape != "curved plate"]
    assert sorted(panel.openings for panel in flat) == [0, 1] and not any(panel.unclear for panel in flat)
    disc = next(panel for panel in flat if not panel.openings)
    assert disc.refused == ("a curved side",) and set(kind for side in disc.sides for kind in side.kinds) == {"plate"}


# ---------------------------------------------------------------------- stiffener or girder
def roles(found, edge):
    return {role for panel in found.panels for side in panel.sides if side.beams == (edge,) for role in side.roles or ("",)}


@pytest.mark.parametrize("other, first, second", [
    ("girder", "stiffener", "girder"), ("like a stiffener", "equal", "equal"), ("flat", "girder", "stiffener"),
    ("leaning", "equal", "equal")])
def test_the_deeper_beam_carries_the_other(other, first, second):
    p = model(); plate(p, DECK); one_edge, two_edge = beam(p, (0, 1, 0), (4, 1, 0)), beam(p, (2, 0, 0), (2, 2, 0), other)
    found = panels(p)
    assert len(found.panels) == 4 and roles(found, one_edge) == {first} and roles(found, two_edge) == {second}


def test_a_lying_flat_bar_counts_by_its_height():
    p = model(); plate(p, DECK); standing, lying = beam(p, (0, 1, 0), (4, 1, 0), "flat"), beam(p, (2, 0, 0), (2, 2, 0), "flat, lying")
    found = panels(p)
    assert roles(found, standing) == {"equal"} == roles(found, lying)       # 0.12 m each, once it is turned


def test_beams_that_meet_beside_a_plate_say_nothing_about_it():
    p = model(); plate(p, DECK); a, b = beam(p, (0, 1, 0), (6, 1, 0)), beam(p, (5, 1, 0), (3, 1.9, 0), "girder")
    assert "girder" not in roles(panels(p), a) | roles(panels(p), b)


def test_a_shallow_crossing_is_a_crossing_and_a_small_bend_is_none():
    p = model(); plate(p, DECK); low, high = beam(p, (0, .5, 0), (4, 1.5, 0)), beam(p, (0, 1, 0), (4, 1, 0), "girder")   # 14 degrees
    found = panels(p)
    assert roles(found, low) == {"stiffener"} and roles(found, high) == {"girder"}
    p = model(); plate(p, DECK); one_edge, two_edge = beam(p, (0, 1, 0), (2, 1, 0)), beam(p, (2, 1, 0), (4, 1.4, 0), "girder")
    found = panels(p)
    assert roles(found, one_edge) == {""} == roles(found, two_edge)         # one follows the other


@pytest.mark.parametrize("on_an_edge", [False, True])
def test_the_depth_is_measured_square_to_the_plate(on_an_edge):
    p = model()                                                             # a girder that lies down is .1 m high
    p.beam_sections["lying"] = BeamSection("lying", "T-bar", "S355", .6, .01, .1, .01, web_direction=(1., 0., 0.))
    plate(p, DECK)
    if on_an_edge:
        plate(p, ((2, 0, 0), (2, 2, 0), (2, 2, -1), (2, 0, -1)))
    low, lying = beam(p, (0, 1, 0), (4, 1, 0)), beam(p, (2, 0, 0), (2, 2, 0), "lying")
    if on_an_edge:                                                          # the line of the wall: a plate and a beam
        low = beam(p, (0, .5, 0), (4, .5, 0))
    found = panels(p)
    assert roles(found, low) == {"girder"}
    if not on_an_edge:
        assert roles(found, lying) == {"stiffener"}
    p.beam_sections["lying"] = BeamSection("lying", "T-bar", "S355", .6, .01, .1, .01, web_direction=(0., 1., 0.))
    assert roles(panels(p), low) == {"equal"}                               # no web direction along the beam: not known


def test_depth_is_the_height_of_the_whole_profile():
    p = model(); plate(p, DECK)
    p.beam_sections["tilted"] = BeamSection("tilted", "Flatbar", "S355", 0., 0., .25, .14, rotation_deg=4.)     # .157 m high
    p.beam_sections["bar"] = BeamSection("bar", "Flatbar", "S355", 0., 0., .01, .1)
    p.beam_sections["1.5 times"] = BeamSection("1.5 times", "Flatbar", "S355", 0., 0., .01, .15)
    low, high = beam(p, (0, 1, 0), (4, 1, 0), "bar"), beam(p, (2, 0, 0), (2, 2, 0), "tilted")
    for name in ("tilted", "1.5 times"):
        p.edge_sections[high] = name; found = panels(p)
        assert roles(found, low) == {"stiffener"} and roles(found, high) == {"girder"}


@pytest.mark.parametrize("end, role", [((4, 1.8, 0), True), ((0, 1.2, 0), False)])
def test_beams_that_leave_one_point_together_are_no_continuation(end, role):
    p = model(); plate(p, DECK); start = (0, 1, 0) if role else (2, 1, 0)
    high, low = beam(p, start, (4, 1, 0), "girder"), beam(p, start, end)
    found = panels(p)
    assert roles(found, high) == ({"girder"} if role else {""}) and roles(found, low) == ({"stiffener"} if role else {""})


def test_two_lines_of_the_plan_from_one_point_are_two_beams():
    p = model(); plate(p, DECK)
    high, low = beam(p, (0, 1, 0), (4, 1, 0), "girder"), beam(p, (0, 1, 0), (4, 1.000002, 0))
    found = panels(p); assert len(found.panels) == 3
    assert roles(found, high) == {"girder"} and roles(found, low) == {"stiffener"}


def test_beams_that_run_together_may_cross_elsewhere():
    p = model(); g = p.geometry; plate(p, DECK); a, b, c, d, e, f = points(
        p, ((0, 1, 0), (1, 1, 0), (2, 1.5, 0), (3, .5, 0), (2, .5, 0), (3, 1.5, 0)))
    shared = g.add_line(a, b); one, two = [shared], [shared]
    for lines, ends in ((one, (b, c, d)), (two, (b, e, f))):
        lines += [g.add_line(*pair) for pair in zip(ends, ends[1:])]
    for lines, name in ((one, "girder"), (two, "stiffener")):
        g.add_member(tuple(lines)); p.edge_sections.update({edge: name for edge in lines[1:]})
    p.edge_sections[shared] = "girder"
    found = panels(p)
    assert roles(found, one[1]) == {"girder"} and roles(found, two[1]) == {"stiffener"}


@pytest.mark.parametrize("apart", [4e-7, 6e-8])
def test_two_lines_close_to_each_other_are_both_drawn(apart):
    p = model(); plate(p, DECK); edges = [beam(p, (0, y, 0), (4, y, 0)) for y in (1., 1. + apart)]
    found = panels(p); assert len(found.panels) == 3 and roles(found, edges[0]) == {""} == roles(found, edges[1])
    assert sum(kind == "beam" for kind in found.line_kinds) == 2


def test_an_unclear_role_is_not_said_to_be_similar_depth():
    p = model(); plate(p, DECK); beam(p, (0, 1, 0), (4, 1, 0)); beam(p, (2, 0, 0), (2, 2, 0), "leaning")
    text = describe_panel(panels(p).panels[0], p)
    assert "beam with unclear role" in text and "similar" not in text


def test_depth_is_that_of_the_part_at_the_crossing():
    p = model(); g = p.geometry; plate(p, DECK); low = beam(p, (0, 1, 0), (4, 1, 0))
    ends = points(p, ((2, 0, 0), (2, 2, 0), (2, 5, 0))); high, beyond = g.add_line(*ends[:2]), g.add_line(*ends[1:])
    g.add_member((high, beyond)); p.edge_sections[high], p.edge_sections[beyond] = "girder", "stiffener"
    found = panels(p)
    assert roles(found, low) == {"stiffener"} and roles(found, high) == {"girder"}


@pytest.mark.parametrize("bent", [False, True])
def test_depth_is_that_of_the_part_along_the_edge_of_the_plate(bent):
    p = model(); g = p.geometry; plate(p, DECK); low = beam(p, (2, 0, 0), (2, 2, 0))
    ends = points(p, ((-1, 0, 0), (5, 0, 0), (9, 3 if bent else 0, 0)))     # not the plate's own edge, but along it
    along, beyond = g.add_line(*ends[:2]), g.add_line(*ends[1:])
    g.add_member((along, beyond)); p.edge_sections[along], p.edge_sections[beyond] = "girder", "stiffener"
    found = panels(p)
    assert roles(found, low) == {"stiffener"} and roles(found, along) == {"girder"}


def test_a_flange_without_thickness_has_no_height():
    from anyfem.plate_panels import _Beams
    p = model(); p.beam_sections["bare"] = BeamSection("bare", "T-bar", "S355", .14, .01, .5, 0., rotation_deg=4.)
    plate(p, DECK); edge = beam(p, (0, 1, 0), (4, 1, 0), "bare")
    assert _Beams(p, p.geometry).depth((edge,), (0., 0., 1.)) == pytest.approx(.14 * np.cos(np.radians(4)) + .01 * np.sin(np.radians(4)))


def test_a_beam_along_a_small_knuckle_holds_the_panel():
    p = model(); face = plate(p, DECK); plate(p, ((4, 0, 0), (7, 0, .4), (7, 2, .4), (4, 2, 0)))
    beam(p, (4, 0, 0), (4, 2, 0))
    panel, = of(panels(p), face)
    assert not panel.unclear and ("beam",) in [side.kinds for side in panel.sides]


def test_a_special_contact_concerns_only_its_own_plates():
    from anygeometry import plan_intersections
    from anygeometry.batch_intersections import _InteriorContactPlan
    from anygeometry.r4_skew_incidence import SkewContact
    from anyfem.plate_panels import find_panels
    p = model(); face, other = plate(p, DECK), plate(p, tuple((x + 9, y, z) for x, y, z in DECK)); supported(p)
    contact = SkewContact((other, 99), 0, (), (), (), ())
    plan = plan_intersections(p.geometry, [p.geometry.handle("face", number) for number in p.geometry.faces], policy="connect")
    plan = _InteriorContactPlan(**{name: getattr(plan, name) for name in plan.__dataclass_fields__}, skew_contacts=(contact,))
    found = find_panels(p, p.geometry, plan)
    assert [bool(panel.unclear) for panel in of(found, face) + of(found, other)] == [False, True]


def test_every_doubt_of_anygeometry_has_a_reason():
    import re
    from anygeometry import plate_fields
    from anyfem.plate_panels import DOUBTS
    assert set(DOUBTS) == set(re.findall(r"^``(\w+)``  ", plate_fields.__doc__, re.M))


def test_the_web_direction_of_a_beam_is_that_of_the_model():
    p = grid(); beam(p, (5.5, 0, 0), (5.5, 2, 0), "girder")
    plate(p, ((1, 1.2, 0), (2, 1.2, 0), (2, 1.2, 1), (1, 1.2, 1)))
    from anyfem.plate_panels import _Beams
    beams = _Beams(p, p.geometry)
    for edge in p.edge_sections:
        for one, two in zip(beams.frame(edge), p.beam_section_frame(edge)[1:]):
            assert np.array_equal(one, two)


def test_a_very_shallow_crossing_that_the_plan_resolves():
    p = model(); plate(p, DECK); low, high = beam(p, (0, .9986, 0), (4, 1.0014, 0)), beam(p, (0, 1, 0), (4, 1, 0), "girder")
    found = panels(p)
    assert len(found.panels) == 4 and roles(found, low) == {"stiffener"} and roles(found, high) == {"girder"}


@pytest.mark.parametrize("degrees, kind", [(19.99, "knuckle"), (20., "plate"), (160., "plate"), (160.01, "knuckle")])
def test_twenty_degrees_is_no_small_knuckle(degrees, kind):
    p = model(); face = plate(p, DECK); x, z = 4 + 3 * np.cos(np.radians(degrees)), 3 * np.sin(np.radians(degrees))
    plate(p, ((4, 0, 0), (x, 0, z), (x, 2, z), (4, 2, 0)))
    panel, = of(panels(p), face)
    assert {side.kinds for side in panel.sides} == {("free",), (kind,)}


def test_a_beam_that_carries_one_and_is_carried_by_another_is_a_girder():
    p = model(); p.beam_sections["deep"] = BeamSection("deep", "T-bar", "S355", 1.2, .01, .1, .01)
    plate(p, DECK); middle = beam(p, (0, 1, 0), (4, 1, 0), "girder")
    small, deep = beam(p, (1, 0, 0), (1, 2, 0)), beam(p, (3, 0, 0), (3, 2, 0), "deep")
    found = panels(p)
    assert (roles(found, small), roles(found, middle), roles(found, deep)) == ({"stiffener"}, {"girder"}, {"girder"})


def test_a_beam_without_a_section_is_unclear():
    p = model(); face = plate(p, DECK); supported(p); beam(p, (0, 1, 0), (4, 1, 0), None)
    found = geometry_intersections(p).panels                                # the mesh route leaves this beam out
    assert [panel.unclear for panel in of(found, face)] == [("a beam without a section",)] * 2


# ---------------------------------------------------------------------- crossings that are not known
def test_panels_of_a_plate_with_unknown_crossings_are_unclear():
    p = model(); first = plate(p, DECK); supported(p); apart = plate(p, ((20, 0, 0), (22, 0, 0), (22, 2, 0), (20, 2, 0)))
    supported(p, ((20, 0, 0), (22, 0, 0), (22, 2, 0), (20, 2, 0)))
    lying = plate(p, ((1, .5, 0), (2, .5, 0), (2, 1.5, 0), (1, 1.5, 0)))
    found = panels(p)
    for panel in found.panels:
        concerned = {face for face, _cell in panel.cells} & {first, lying}
        assert (panel.status == "unclear") == bool(concerned)
    assert of(found, apart)[0].status == "ready"
    assert {first, lying} <= set(found.undivided) | {face for panel in found.panels for face, _cell in panel.cells}


def refuse_calls(monkeypatch, module, name, wanted):
    """Let ANYgeometry refuse one operand by itself, before any crossing with it is looked for."""
    from anygeometry import GeometryError
    original = getattr(module, name)

    def replaced(model, number, *args, **options):
        if number == wanted:
            raise GeometryError("not qualified")
        return original(model, number, *args, **options)
    monkeypatch.setattr(module, name, replaced)


def refused_first(monkeypatch):
    from anygeometry import GeometryError, batch_intersections
    import anygeometry
    def refuse(*_args, **_options):
        raise GeometryError("no plan")
    for module in (anygeometry, batch_intersections):
        monkeypatch.setattr(module, "plan_intersections", refuse, raising=False)


def test_a_beam_refused_by_itself_may_cross_any_plate(monkeypatch):
    from anygeometry import arrangement_geometry
    p = model(); face = plate(p, DECK); supported(p); edge = beam(p, (2, 1, -1), (2, 1, 1))
    refused_first(monkeypatch)
    assert of(geometry_intersections(p).panels, face)[0].refused == ("a beam that meets it in a point",)
    refuse_calls(monkeypatch, arrangement_geometry, "freeze_edge", edge)
    found = geometry_intersections(p)
    assert "not qualified" in found.note and found.panels.panels
    assert all(panel.status == "unclear" for panel in found.panels.panels)


def test_a_plate_refused_by_itself_may_cross_any_other(monkeypatch):
    from anygeometry import intersection_survey
    from anygeometry.material_arrangement import MaterialDomain
    from anygeometry import GeometryError
    p = model(); face = plate(p, DECK); supported(p); wall = plate(p, ((2, 0, -1), (2, 2, -1), (2, 2, 1), (2, 0, 1)))
    refused_first(monkeypatch)
    assert len(of(geometry_intersections(p).panels, face)) == 2
    original = MaterialDomain.from_model.__func__

    def from_model(cls, geometry, number):
        if number == wall:
            raise GeometryError("not qualified")
        return original(cls, geometry, number)
    monkeypatch.setattr(MaterialDomain, "from_model", classmethod(from_model))

    def bilinear(geometry, number):
        raise GeometryError("not qualified")
    from anygeometry import boundary_contacts
    monkeypatch.setattr(boundary_contacts, "bilinear_boundary", bilinear)
    found = geometry_intersections(p)
    assert "not qualified" in found.note and found.panels.undivided == (wall,) and of(found.panels, face)
    assert all(panel.status == "unclear" for panel in found.panels.panels)


def test_folds_that_add_up_are_unclear():
    p = model(); x, z, slope = 0., 0., 0.; strips = []
    for _ in range(4):                                                      # each is in one plane with the next, .08 um on 1 m
        ahead = x + 1, z + slope
        strips.append(plate(p, ((x, 0, z), (ahead[0], 0, ahead[1]), (ahead[0], 2, ahead[1]), (x, 2, z))))
        (x, z), slope = ahead, slope + 8e-8
    panel, = of(panels(p), strips[0])
    assert len(panel.cells) == 4 and panel.unclear == ("plates that are not quite in one plane",)


@pytest.mark.parametrize("order", [(0, 1, 2), (1, 0, 2), (2, 1, 0)])
def test_the_order_of_the_plates_does_not_matter_for_a_fold(order):
    p = model(); ring = ((-1, 8e-8), (0, 0), (1, 0), (2, 8e-8)); made = {}  # slopes of -8e-8, 0 and 8e-8
    for index in order:
        (x, z), (x2, z2) = ring[index], ring[index + 1]
        made[index] = plate(p, ((x, 0, z), (x2, 0, z2), (x2, 2, z2), (x, 2, z)))
    panel, = of(panels(p), made[1])
    assert len(panel.cells) == 3 and panel.unclear == ("plates that are not quite in one plane",)


def test_a_bowed_side_is_not_straight():
    p = model(); y, slope, bowed = 0., 0., [(0., 0., 0.)]
    for index in range(5):
        y += 2 * slope; slope += 8e-8; bowed.append((2. * (index + 1), y, 0.))
    outline = (*bowed, (10., 4., 0.), (0., 4., 0.)); face = plate(p, outline); supported(p, outline)
    panel, = of(panels(p), face); assert len(panel.sides) == 4
    assert panel.shape == "curved outline" and panel.refused and panel.length is None


@pytest.mark.parametrize("height, touches", [(0., True), (1e-3, False)])
@pytest.mark.parametrize("survey", [False, True])
def test_a_warped_plate_that_stands_on_one_corner(height, touches, survey):
    p = model(); deck = plate(p, DECK); supported(p)
    ring = points(p, [(x, y, z + height) for x, y, z in ((1, .5, 0), (3, .5, 1), (3, 1.5, 2), (1, 1.5, 1.5))])
    p.geometry.add_face([p.geometry.add_line(ring[i], ring[(i + 1) % 4]) for i in range(4)])
    if survey:                                                              # two plates that overlap have no plan
        plate(p, tuple((x + 20, y, z) for x, y, z in DECK)); plate(p, tuple((x + 21, y, z) for x, y, z in DECK))
    panel, = of(panels(p), deck)
    assert panel.refused == (("a plate that touches it in a point",) if touches else ())
    assert panel.unclear == (("crossings of this plate that are only approximate",) if touches and survey else ())


@pytest.mark.parametrize("bow", [.04, -.04, 1.])
def test_a_curved_side_is_drawn_where_it_is(bow):
    from anygeometry import Plane
    p = model(); g = p.geometry; a, b, c, d, top = points(p, ((0, 0, 0), (4, 0, 0), (4, 2, 0), (0, 2, 0), (2, 2 + bow, 0)))
    face = g.add_face([g.add_line(a, b), g.add_line(b, c), g.add_arc(c, top, d), g.add_line(d, a)],
                      surface=Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.))); p.face_sections[face] = "P"
    found = panels(p)
    assert panel_at(found, (2, 2 + bow - .006, 5), (0, 0, -1)) and not panel_at(found, (2, 2 + bow + .006, 5), (0, 0, -1))


@pytest.mark.parametrize("pulls", [(.2, .2), (.12, 0.), (0., .3), (.2, -.2), (.03, .5)])
def test_a_shallow_spline_is_drawn_where_it_is(pulls):
    from anygeometry import Plane
    p = model(); g = p.geometry; a, b, c, d = points(p, ((0, 0, 0), (4, 0, 0), (4, 2, 0), (0, 2, 0)))
    one, two = points(p, ((3.9, 2 + pulls[0], 0), (3.2, 2 + pulls[1], 0)))
    side = g.add_spline(c, (one, two), d)
    face = g.add_face([g.add_line(a, b), g.add_line(b, c), side, g.add_line(d, a)], surface=Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)))
    p.face_sections[face] = "P"; found = panels(p)
    drawn = next(line for line in found.lines() if len(line) > 2)
    for place in g.sample_edge(side, np.linspace(0, 1, 201)):
        steps = np.diff(drawn, axis=0); part = np.clip(((place - drawn[:-1]) * steps).sum(1) / (steps ** 2).sum(1), 0, 1)
        assert np.linalg.norm(drawn[:-1] + part[:, None] * steps - place, axis=1).min() < .0095


@pytest.mark.parametrize("size, offset, relative", [(75., 3e-6, 1e-8), (10000., 5e-8, None)])
@pytest.mark.parametrize("beside", [False, True])
def test_a_large_plate_does_not_hide_a_contact_on_a_small_one(size, offset, relative, beside):
    from anygeometry import GeometryModel
    p = model()
    if relative:
        p.geometry = GeometryModel(tolerance=replace(p.geometry.tolerance, relative_length=relative))
    deck = plate(p, DECK); supported(p); s = offset                     # a warped plate stands on the deck beside its corner
    ring = points(p, ((s, s, 0), (2, .5, 1), (2, 1.5, 2), (.5, 1.5, 1.5)))
    p.geometry.add_face([p.geometry.add_line(ring[i], ring[(i + 1) % 4]) for i in range(4)])
    assert {panel.status for panel in of(geometry_intersections(p).panels, deck)} == {"refused"}
    if beside:                                                              # in the plane of the deck, at its short side
        plate(p, ((4, 0, 0), (4 + size, 0, 0), (4 + size, 2, 0), (4, 2, 0)))
    else:
        plate(p, ((0, 0, -50), (size, 0, -50), (size, size, -50), (0, size, -50)))
    assert {panel.status for panel in of(geometry_intersections(p).panels, deck)} == {"refused"}


def test_a_far_plate_does_not_loosen_the_tolerance():
    from anygeometry import GeometryModel
    p = model(); p.geometry = GeometryModel(tolerance=replace(p.geometry.tolerance, length=1e-11, relative_length=1e-13))
    deck = plate(p, DECK); supported(p); near = 5e-9
    ring = points(p, ((near, near, 0), (2, .5, 1), (2, 1.5, 2), (.5, 1.5, 1.5)))
    p.geometry.add_face([p.geometry.add_line(ring[i], ring[(i + 1) % 4]) for i in range(4)])
    for far in (False, True):
        if far:
            plate(p, tuple((x + 20, y, z) for x, y, z in DECK))
        panel, = of(panels(p), deck)
        assert panel.refused == ("a plate that touches it in a point",)


def test_a_plate_that_cannot_be_divided_is_named():
    p = model(); plate(p, DECK)
    ring = points(p, ((20, 0, 4), (22, 0, 5), (22, 2, 4), (20, 2, 5)))      # warped
    face = p.geometry.add_face([p.geometry.add_line(ring[i - 1], ring[i]) for i in range(4)])
    found = panels(p)
    assert found.undivided == (face,) and "could not be divided" in describe_plate(found, face) and not of(found, face)
    assert len(found.panels) == 1 and not describe_plate(found, 1)


def freely_curved(project, x=0.):
    from anygeometry.nurbs import CurveOnSurface, NurbsCurve, NurbsSurface
    knots, uv = (0., 0., 1., 1.), ((0., 0.), (1., 0.), (1., 1.), (0., 1.))
    corners = ((x, 0., 0.), (x + 1, 0., 0.), (x + 1, 1., .125), (x, 1., 0.))
    support = NurbsSurface(1, 1, knots, knots, ((corners[0], corners[3]), (corners[1], corners[2])))
    g = project.geometry; ring = g.add_points(corners)
    face = g.add_face([g.add_curve(ring[i], ring[(i + 1) % 4], CurveOnSurface(support, NurbsCurve(1, knots, (uv[i], uv[(i + 1) % 4]))))
                       for i in range(4)], surface=support)
    project.face_sections[face] = "P"
    return face


@pytest.mark.parametrize("with_beam", [False, True])
def test_a_freely_curved_plate_is_never_ready(with_beam):
    p = model(); face = freely_curved(p); flat = plate(p, tuple((x + 9, y, z) for x, y, z in DECK))
    supported(p, tuple((x + 9, y, z) for x, y, z in DECK))
    if with_beam:
        beam(p, (9, 1, 0), (13, 1, 0))
    found = panels(p); mine = of(found, face)
    assert (mine or face in found.undivided) and all("a curved plate" in panel.refused for panel in mine)
    # With a beam anywhere, the planner can miss a crossing with the part that bulges past the outline.
    assert all(("crossings with beams are not certain on a freely curved plate" in panel.unclear) == with_beam for panel in mine)
    assert {panel.status for panel in of(found, flat)} == {"ready"}


@pytest.mark.parametrize("with_survey", [True, False])
def test_no_plate_is_ready_where_a_freely_curved_one_can_bulge_through_it(monkeypatch, with_survey):
    import anygeometry
    from test_intersection_plan_reuse import sagging
    p = model(); sagging(p.geometry); near = plate(p, tuple((x / 4 - .5, y / 2 - .5, z) for x, y, z in DECK))
    supported(p, tuple((x / 4 - .5, y / 2 - .5, z) for x, y, z in DECK)); beam(p, (20, 0, 0), (21, 0, 0))
    if not with_survey:                                                     # a plan does not say what it may have missed
        monkeypatch.setattr(anygeometry, "survey_intersections", lambda *_a, **_o: (_ for _ in ()).throw(anygeometry.GeometryError("mode")))
    found = geometry_intersections(p).panels
    assert of(found, near) and all(panel.status == "unclear" for panel in of(found, near))


def test_no_plate_with_an_approximate_crossing_is_ready(monkeypatch):
    import anygeometry
    survey = anygeometry.survey_intersections
    p = model(); freely_curved(p, 50.); face, other = plate(p, DECK), plate(p, tuple((x + 9, y, z) for x, y, z in DECK))
    supported(p); supported(p, tuple((x + 9, y, z) for x, y, z in DECK))

    def approximate(*args, **options):
        return replace(survey(*args, **options), approximate=(anygeometry.RefusedIntersection((("face", face), ("face", 99)), "NURBS"),))
    assert {panel.status for panel in of(geometry_intersections(p).panels, face)} == {"ready"}
    monkeypatch.setattr(anygeometry, "survey_intersections", approximate); found = geometry_intersections(p).panels
    assert {panel.unclear for panel in of(found, face)} == {("crossings of this plate that are only approximate",)}
    assert {panel.status for panel in of(found, other)} == {"ready"}


def test_a_beam_on_an_outer_edge_supports_it():
    p = model(); g = p.geometry; face = plate(p, DECK)
    for use, name in zip(g.faces[face].loop, ("girder", "stiffener", "girder", "stiffener")):
        g.add_member((use.edge,)); p.edge_sections[use.edge] = name
    panel = one(panels(p))
    assert panel.status == "ready" and [side.kinds for side in panel.sides] == [("beam",)] * 4
    assert sorted(role for side in panel.sides for role in side.roles) == ["girder", "girder", "stiffener", "stiffener"]


def test_an_error_in_the_panels_does_not_cost_the_lines(monkeypatch):
    from anyfem.presentation import panels as module
    monkeypatch.setattr(module, "find_panels", lambda *_: 1 / 0)
    p = model(); plate(p, DECK); plate(p, ((2, 0, -1), (2, 2, -1), (2, 2, 1), (2, 0, 1)))
    found = geometry_intersections(p)
    assert len(found.plate_lines) == 1 and found.complete and "ZeroDivisionError" in found.panels.error and not found.panels.panels


# ---------------------------------------------------------------------- after an edit
def grid():
    p = model(); plate(p, DECK); plate(p, NEXT); supported(p, ((0, 0, 0), (7, 0, 0), (7, 2, 0), (0, 2, 0)))
    for y in (.5, 1., 1.5):
        beam(p, (0, y, 0), (4, y, 0)); beam(p, (4, y, 0), (7, y, 0))
    beam(p, (2, 0, 0), (2, 2, 0), "girder")
    return p


def add_wall(p):
    plate(p, ((1, 0, 0), (1, 2, 0), (1, 2, 1), (1, 0, 1)))


def add_short_beam(p):
    beam(p, (5, .5, 0), (5, .8, 0))


def move_a_point(p):
    p.geometry.move_point(points(p, ((7, 2, 0),))[0], 8, 2, 0)


@pytest.mark.parametrize("edit", [add_wall, add_short_beam, move_a_point])
def test_after_an_edit_the_panels_are_those_of_a_full_calculation(edit):
    p, shelf = grid(), PlanShelf()
    before = intersect_snapshot_project(project=p, plan_request=shelf.request(p))
    shelf.offer(before.plan); edit(p)
    after = intersect_snapshot_project(project=p, plan_request=shelf.request(p)).lines.panels
    full = intersect_snapshot_project(project=p, plan_request=PlanShelf().request(p)).lines.panels
    assert after.panels == full.panels != before.lines.panels.panels and not after.error
    assert np.array_equal(after.fill_points, full.fill_points) and after.line_kinds == full.line_kinds
    assert np.array_equal(after.line_points, full.line_points)


def test_new_sections_change_the_panels_of_a_plan_that_is_kept():
    p, shelf = grid(), PlanShelf()
    first = intersect_snapshot_project(project=p, plan_request=shelf.request(p)); shelf.offer(first.plan)
    p.face_sections[1] = "Q"
    again = intersect_snapshot_project(project=p, plan_request=shelf.request(p))
    assert any("two thicknesses" in panel.refused for panel in again.lines.panels.panels)
    assert not any("two thicknesses" in panel.refused for panel in first.lines.panels.panels)


# ---------------------------------------------------------------------- the drawing
def test_a_line_belongs_to_the_plates_that_it_lies_on():
    p = model(); left, right = plate(p, DECK), plate(p, NEXT); found = panels(p); one(found)
    for points, faces in zip(found.lines(), found.line_plates):
        x = points[:, 0].mean()
        assert faces == ((left,) if x < 4 else (right,))
    beam(p, (4, 0, 0), (4, 1, 0)); found = panels(p)
    assert (left, right) in found.line_plates                               # the beam on the seam


def test_every_polygon_lies_the_same_way_round():
    found = panels(grid())
    for polygon, face in zip(found.fills(), found.fill_plates):
        if face == 1:
            assert np.cross(polygon[1] - polygon[0], polygon[2] - polygon[1])[2] > 0


def test_slabs_cover_a_concave_outline_with_a_hole():
    ring = np.array(((0, 0), (4, 0), (4, 3), (2, 1.5), (0, 3)), dtype=float)
    hole = np.array(((1, .5), (1, 1), (3, 1), (3, .5)), dtype=float)
    made = _slabs([ring, hole], (.3, 2.7))
    total = sum(.5 * np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]) for q in made)
    assert total == pytest.approx(12 - 3 - 1)


def test_the_text_names_the_sides_and_the_reasons():
    p = model(); face = plate(p, DECK); beam(p, (0, 1, 0), (4, 1, 0)); beam(p, (2, 0, 0), (2, 2, 0), "girder")
    text = describe_panel(of(panels(p), face)[0], p)
    assert "rectangle" in text and "stiffener (stiffener)" in text and "girder (girder)" in text and "Refused: a free edge" in text


# ---------------------------------------------------------------------- the examples of the study
@pytest.mark.parametrize("name, count, ready", [("floating_barge_large", 254, 248), ("drawing_barge_60m", 768, 768)])
def test_the_barges_have_the_panels_of_the_study(name, count, ready):
    from anyfem.application import examples
    p = getattr(examples, name)()
    found = intersect_snapshot_project(project=p, plan_request=PlanShelf().request(p)).lines.panels
    assert len(found.panels) == count and sum(panel.status == "ready" for panel in found.panels) == ready
    assert not found.undivided and not found.whole and all(not panel.unclear for panel in found.panels)


def test_a_panel_beside_a_seam_that_differs_can_be_described():
    from dataclasses import replace
    from anygeometry import survey_intersections
    from anyfem.plate_panels import find_panels
    p = model(); plate(p, ((0, 0, 0), (4, 0, 0), (4, 2, 0), (0, 2, 0)))
    second = plate(p, ((4, 0, 0), (7, 0, 0), (7, 2, 0), (4, 2, 0))); beam(p, (4, 1, 0), (9, 1, 0))
    g = p.geometry
    everything = [g.handle(kind, item) for kind, items in (("face", g.faces), ("member", g.members)) for item in items]
    survey = survey_intersections(g, everything, policy="connect")
    alone = tuple(item for item in survey.arrangements if item.face_id == second)       # the first plate is not divided at the beam
    found = find_panels(p, g, replace(survey, arrangements=alone))
    texts = [describe_panel(panel, p) for panel in of(found, second)]
    assert len(texts) == 2 and all("m: seam that differs between its two plates\n" in text for text in texts)
    assert all("Unclear: a seam that differs between its two plates" in text for text in texts)
