"""Plate panels from the intersection plan: every case is a small model with a known answer."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from anygeometry import EllipticArc, OrientedEdge, Plane
from anygeometry.operations import trim_face
from anyfem import Project, steel
from anyfem.application.leg_example import LegDimensions, tripod_leg_section
from anyfem.commands import NeutralTrimHole
from anyfem.model.sections import BeamSection, PlateSection
from anyfem.plan_handover import PlanShelf
from anyfem.plate_panels import _Beams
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
    assert panel.openings == 1 and panel.refused == ("an opening", "an opening that is not a rectangle along its sides", "a free edge")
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


def test_a_curved_plate_with_a_slanted_end_is_a_strip():
    """Its sides along the pipe are straight, and the sloping plate cuts its end.  Its length is that of the longer straight side.

    Here that is less than the width, so that the free end is a free long side."""
    p = model(); pipe(p)
    for x, y in ((1, 0), (0, 1), (-1, 0), (0, -1)):
        beam(p, (x, y, 0), (x, y, 2))
    plate(p, ((-3, -3, .5), (3, -3, 1.5), (3, 3, 1.5), (-3, 3, .5)))
    curved = [panel for panel in panels(p).panels if panel.cylinder is not None]
    assert [(panel.shape, panel.refused) for panel in curved] == [("curved strip", ("a free edge",))] * 8
    assert sorted(panel.length for panel in curved) == pytest.approx(sorted(
        max(side.length for side in panel.sides if side.straight) for panel in curved))
    assert all(panel.width == pytest.approx(np.pi / 2) and panel.cylinder.rise == pytest.approx(1 / 6, rel=.01) for panel in curved)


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
    drawn = geometry_intersections(p); found = drawn.panels
    if with_survey:
        assert of(found, near) and all(panel.status == "unclear" for panel in of(found, near))
    else:                                                                   # the planner finds the bulge and refuses, so there is nothing to divide
        assert found is None and "meets the interior of the curved" in drawn.refusal and "could not be calculated" in drawn.note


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


# ---------------------------------------------------------------------- openings
BESIDE = "beside an opening"
WAYS = {"flat": ((0, 0, 0), (1, 0, 0), (0, 1, 0)), "vertical": ((5, -3, 1), (0, 1, 0), (0, 0, 1)),
        "rotated": ((30.1, -7.3, 2.7), (2 / 3, 2 / 3, 1 / 3), (-2 / 3, 1 / 3, 2 / 3))}


def on(way):
    """Places of the drawing plane of a field in the model, square to it with ``z``."""
    origin, one, two = (np.array(item, dtype=float) for item in WAYS[way])
    return lambda x, y, z=0.: tuple((origin + x * one + y * two + z * np.cross(one, two)).tolist())


def field(p, at=on("flat"), length=4., width=2., held=("plate",) * 4):
    ring = ((0, 0), (length, 0), (length, width), (0, width)); face = plate(p, [at(*place) for place in ring])
    for (a, b), kind in zip(zip(ring, ring[1:] + ring[:1]), held):
        if kind == "plate":
            plate(p, (at(*a), at(*b), at(*b, -1), at(*a, -1)))
        elif kind:
            beam(p, at(*a), at(*b), kind)
    return face


def cut(p, face, *openings, at=on("flat"), bar=None):
    """Openings ``(x, y, width, height, radius)`` from their corner; the edges of each, first its left one and then clockwise."""
    g, made = p.geometry, []
    for x, y, wide, high, r in openings:
        x2, y2, k = x + wide, y + high, r * (1 - .5 ** .5)
        ring = (((x, y + r), (x, y2 - r)), ((x, y2 - r), (x + k, y2 - k), (x + r, y2)), ((x + r, y2), (x2 - r, y2)),
                ((x2 - r, y2), (x2 - k, y2 - k), (x2, y2 - r)), ((x2, y2 - r), (x2, y + r)), ((x2, y + r), (x2 - k, y + k), (x2 - r, y)),
                ((x2 - r, y), (x + r, y)), ((x + r, y), (x + k, y + k), (x, y + r)))
        made.append([(g.add_line if len(step) == 2 else g.add_arc)(*points(p, [at(*place) for place in step]))
                     for step in ring if r or len(step) == 2])
    trim_face(g, face, [[OrientedEdge(edge, True) for edge in loop] for loop in made])
    for edge in (edge for loop in made for edge in loop if bar):
        g.add_member((edge,)); p.edge_sections[edge] = bar
    return made


def beside(found, face, void):
    """The parts of a field round its openings, after what holds for every such field."""
    parts = of(found, face)
    for panel in parts:
        assert panel.shape == "rectangle" and panel.openings == 0 and panel.status != "ready" and BESIDE in panel.refused
        assert len(panel.sides) == 4 and "an opening" not in panel.refused and any("open" in side.kinds for side in panel.sides)
        assert sorted(round(side.length, 9) for side in panel.sides) == sorted([round(panel.length, 9), round(panel.width, 9)] * 2)
        assert all(np.allclose(a.end, b.start, rtol=0., atol=1e-9) for a, b in zip(panel.sides, panel.sides[1:] + panel.sides[:1]))
    whole = sum(area(found, index) for index, panel in enumerate(found.panels) if panel in parts)
    assert whole == pytest.approx(void, rel=1e-3)
    return parts


def pairs(parts):
    return sorted((round(panel.length, 9), round(panel.width, 9)) for panel in parts)


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("radius", [0., .25])
@pytest.mark.parametrize("bar", [None, "flat"])
def test_a_field_with_an_opening_is_four_rectangles(way, radius, bar):
    p, at = model(), on(way); face = field(p, at); edges, = cut(p, face, (1, .5, 1.5, .8, radius), at=at, bar=bar)
    found = panels(p); parts = beside(found, face, 8 - 1.5 * .8 + (4 - np.pi) * radius ** 2)
    assert pairs(parts) == [(1., .8), (1.5, .8), (4., .5), (4., .7)]
    for panel in parts:
        assert (panel.thickness, panel.material, panel.unclear) == (.012, "S355", ())
        assert panel.refused == ((BESIDE,) if bar else (BESIDE, "a free edge"))
        long, short = ([side for side in panel.sides if abs(side.length - size) < 1e-9] for size in (panel.length, panel.width))
        if panel.length == pytest.approx(4.):
            kinds = sorted(side.kinds for side in long)
            assert kinds == ([("beam", "open"), ("plate",)] if bar else [("free", "open"), ("plate",)])
            mine, = (side for side in long if "open" in side.kinds)
            assert len(mine.beams) == ((3 if radius else 1) if bar else 0)          # with the bars round the corners
        else:                                               # the edge of the opening is a short side, but no end of the plate
            assert [side.kinds for side in long] == [("open",)] * 2
            assert sorted(side.kinds for side in short) == [("beam",) if bar else ("free",), ("plate",)]
            assert {edge for side in panel.sides for edge in side.beams} <= set(edges)


def test_each_part_is_picked_and_filled_on_its_own():
    p = model(); face = field(p); cut(p, face, (1, .5, 1.5, .8, .25)); found = panels(p)
    pick = lambda x, y: panel_at(found, (x, y, 5), (0, 0, -1), lambda number, *_place: number == face)      # noqa: E731
    size = lambda x, y: tuple(round(value, 9) for value in (                                                # noqa: E731
        found.panels[pick(x, y)[1]].length, found.panels[pick(x, y)[1]].width))
    for x, beyond in ((.5, (1., .8)), (3, (1.5, .8))):                      # both sides of both lines, left and right of the opening
        assert (size(x, .499), size(x, .501), size(x, 1.299), size(x, 1.301)) == ((4., .5), beyond, beyond, (4., .7))
    assert pick(1.75, .9) is None and pick(1.1, .6) is None and pick(1.75, .501) is None and pick(1.001, .9) is None
    for x, y, strip in ((1.02, .52, .5), (2.48, .52, .5), (1.02, 1.28, .7), (2.48, 1.28, .7)):
        assert size(x, y) == (4., strip)                                    # the plate in a rounded corner is drawn with the strip


def test_a_new_line_is_drawn_and_named():
    from anyfem.presentation.panels import LINE_LOOKS
    p = model(); face = field(p); cut(p, face, (1, .5, 1.5, .8, .25), bar="flat"); found = panels(p)
    lines = [line for line, kind in zip(found.lines(), found.line_kinds) if kind == "open"]
    along = [line for line in lines if abs(line[0, 1] - line[-1, 1]) < 1e-9]
    assert "open" in dict((kind, text) for kind, text, *_ in LINE_LOOKS) and "unclear" not in found.line_kinds
    assert sum(np.ptp(line[:, 0]) for line in along) == pytest.approx(2 * (4 - 1.5))       # and across, over the corners:
    assert sum(np.ptp(line[:, 1]) for line in lines) == pytest.approx(4 * .25) and len(lines) == 8
    assert sum(kind == "stiffener" or kind == "beam" for kind in found.line_kinds) == 8     # the bars, where they are
    panel = next(panel for panel in of(found, face) if panel.length > 3 and panel.width > .6); text = describe_panel(panel, p)
    assert "rectangle 4 m x 0.7 m" in text and "beam (flat), open to the panel beside it" in text and "Refused: beside an opening" in text
    panel = next(panel for panel in of(found, face) if panel.width > .75); assert ", 1 m: open to the panel beside it" in describe_panel(panel, p)


@pytest.mark.parametrize("lean, wanted", [(.5, [(1.5, .5), (1.5, .7), (2., 1.), (2., 1.5)]), (.2, [(1., .8), (1.5, .8), (4., .5), (4., .7)])])
def test_the_lines_go_along_the_beams_only_between_real_plates(lean, wanted):
    """The other two sides are knuckles of 27 and of 11 degrees; with small ones the lines go along the longer side."""
    p = model(); face = field(p, held=(None, "stiffener", None, "stiffener")); cut(p, face, (1, .5, 1.5, .8, 0.))
    for y, out in ((0, -1), (2, 3)):
        plate(p, ((0, y, 0), (4, y, 0), (4, out, -lean), (0, out, -lean)))
    assert pairs(beside(panels(p), face, 8 - 1.2)) == wanted


def test_a_part_between_two_openings_has_the_edges_of_both():
    p = model(); face = field(p); _bare, edges = cut(p, face, (.5, .5, 1, .5, 0.), (2.5, .3, 1, 1.4, .2))
    for edge in edges:
        p.geometry.add_member((edge,)); p.edge_sections[edge] = "flat"
    middle, = (panel for panel in of(panels(p), face) if pairs([panel]) == [(1., .5)])
    assert sorted(side.kinds for side in middle.sides) == [("beam",), ("free",), ("open",), ("open",)] and middle.refused == (BESIDE, "a free edge")


@pytest.mark.parametrize("bar", [None, "flat"])
def test_a_plate_that_fills_an_opening_leaves_none_unless_there_is_a_beam_round_it(bar):
    """In the same plane and of one thickness: a bare seam is no dividing line."""
    p = model(); face = field(p); edges, = cut(p, face, (1, .5, 1.5, .8, 0.), bar=bar); insert = p.geometry.add_face(edges)
    p.face_sections[insert] = p.face_sections[face]; found = panels(p); parts = of(found, face)
    if bar is None:
        panel, = parts; assert (panel.status, panel.openings, pairs(parts)) == ("ready", 0, [(4., 2.)])
        assert {owner for owner, _cell in panel.cells} == {face, insert}
    else:
        beside(found, face, 8 - 1.2); assert pairs(parts) == [(1., .8), (1.5, .8), (4., .5), (4., .7)] and pairs(of(found, insert)) == [(1.5, .8)]


def test_a_free_end_of_the_plate_is_still_an_end_beside_an_opening():
    p = model(); face = field(p, held=("plate", None, "plate", "plate")); cut(p, face, (1, .5, 1.5, .8, 0.), bar="flat")
    parts = beside(panels(p), face, 8 - 1.2); right, = (panel for panel in parts if pairs([panel]) == [(1.5, .8)])
    assert sorted(side.kinds for side in right.sides) == [("beam",), ("free",), ("open",), ("open",)] and right.refused == (BESIDE,)


def round_opening(p, face):
    NeutralTrimHole(face, (2, 1, 0), .5).do(p)


def with_a_beam(*ends):
    def made(p, face):
        cut(p, face, (1, .5, 1.5, .8, .25)); beam(p, *ends)
    return made


@pytest.mark.parametrize("opening", [round_opening, with_a_beam((2.5, .9, 0), (3.5, .9, 0))])
def test_any_other_opening_stays_one_panel(opening):
    """Which openings that are is for ``anygeometry.plate_openings``, and tested there."""
    p = model(); face = field(p); opening(p, face); found = panels(p); panel, = of(found, face)
    assert panel.openings >= 1 and "an opening" in panel.refused and BESIDE not in panel.refused and panel.shape == "rectangle"
    assert "open" not in found.line_kinds and "open" not in {kind for side in panel.sides for kind in side.kinds}


@pytest.mark.parametrize("start, end, sizes_there", [
    ((3, 1, 0), (3.5, 1.1, 0), [(1.5, .8)]), ((3, 1, 0), (3.5, 1.6, 0), [(1.5, .8), (4., .7)]),        # within one, and over a line
    ((3, 1.3, 0), (3.5, 1.3, 0), []), ((3, 0, 0), (3, .3, 0), [(4., .5)])])                              # on a new line; from the outline
def test_a_beam_that_ends_inside_is_reported_where_it_lies(start, end, sizes_there):
    p = model(); face = field(p); cut(p, face, (1, .5, 1.5, .8, .25)); beam(p, start, end)
    parts = beside(panels(p), face, 8 - 1.2 + (4 - np.pi) * .0625)
    assert len(parts) == 4 and pairs([panel for panel in parts if "a beam that ends inside" in panel.refused]) == sizes_there
    on_a_side = [panel for panel in parts if any({"beam", "open"} <= set(side.kinds) for side in panel.sides)]
    assert pairs(on_a_side) == ([] if sizes_there else [(1.5, .8), (4., .7)])                           # it lies on their side, in neither


@pytest.mark.parametrize("place, radius, sizes_there", [
    ((3, 1), .25, [(1.5, .8)]), ((3, .5), 0., [(1.5, .8), (4., .5)]), ((1.03, .53), .25, [(4., .5)])])  # the last in a rounded corner
def test_a_point_inside_is_reported_where_it_lies(place, radius, sizes_there):
    p = model(); face = field(p); cut(p, face, (1, .5, 1.5, .8, radius)); beam(p, (*place, 0), (*place, -.5))
    parts = beside(panels(p), face, 8 - 1.2 + (4 - np.pi) * radius ** 2)
    assert len(parts) == 4 and pairs([panel for panel in parts if "a beam that meets it in a point" in panel.refused]) == sizes_there


def halves(p, seam, section):
    """The 4 x 2 m field with the opening (1, .5) to (2.5, 1.3), corners of .25 m, of two plates that meet at ``x = seam``."""
    g, edges, faces = p.geometry, {}, []
    def edge(*step):
        ends = points(p, [(*place, 0) for place in step]); key = frozenset((ends[0], ends[-1]))
        if key not in edges:
            edges[key] = (g.add_line if len(ends) == 2 else g.add_arc)(*ends)
        return edges[key]
    k = .25 * (1 - .5 ** .5); deep = .25 - (.0625 - (1.25 - seam) ** 2) ** .5 if seam < 1.25 else 0.     # of the corner, at the seam
    low, high = (seam, .5 + deep), (seam, 1.3 - deep)
    mid = lambda angle, y: (1.25 + .25 * np.cos(angle), y + .25 * np.sin(angle))                             # noqa: E731
    if deep:                                                                # the seam ends in both corners on the left
        a = np.arctan2(.25 - deep, seam - 1.25)                             # angle of the end of the seam, from the middle of the upper one
        left = [((1, .75), (1, 1.05)), ((1, 1.05), mid((np.pi + a) / 2, 1.05), high)], [(low, mid(-(np.pi + a) / 2, .75), (1, .75))]
        right = [(high, mid((a + np.pi / 2) / 2, 1.05), (1.25, 1.3)), ((1.25, 1.3), (2.25, 1.3))], [
            ((2.25, .5), (1.25, .5)), ((1.25, .5), mid(-(a + np.pi / 2) / 2, .75), low)]
    else:
        left = [((1, .75), (1, 1.05)), ((1, 1.05), (1 + k, 1.3 - k), (1.25, 1.3)), ((1.25, 1.3), high)], [
            (low, (1.25, .5)), ((1.25, .5), (1 + k, .5 + k), (1, .75))]
        right = [(high, (2.25, 1.3))], [((2.25, .5), low)]
    end = [((2.25, 1.3), (2.5 - k, 1.3 - k), (2.5, 1.05)), ((2.5, 1.05), (2.5, .75)), ((2.5, .75), (2.5 - k, .5 + k), (2.25, .5))]
    top, foot = (seam, 2), (seam, 0)
    for steps, name in (((((0, 0), foot), (foot, low), *left[1], *left[0], (high, top), (top, (0, 2)), ((0, 2), (0, 0))), "P"),
                        (((foot, (4, 0)), ((4, 0), (4, 2)), ((4, 2), top), (top, high), *right[0], *end, *right[1], (low, foot)), section)):
        faces.append(g.add_face([edge(*step) for step in steps], surface=Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.))))
        p.face_sections[faces[-1]] = name
    return faces


@pytest.mark.parametrize("section", ["P", "Q"])
@pytest.mark.parametrize("seam", [3.3, 1.7, 1.1])                           # beside the opening, through it and through its corners
def test_a_field_of_two_plates_with_an_opening(seam, section):
    p = model()
    if seam > 2.5:
        left = plate(p, ((0, 0, 0), (seam, 0, 0), (seam, 2, 0), (0, 2, 0)))
        right = plate(p, ((seam, 0, 0), (4, 0, 0), (4, 2, 0), (seam, 2, 0)), section)
        cut(p, left, (1, .5, 1.5, .8, .25))
    else:
        left, right = halves(p, seam, section)
    supported(p, tuple((x, y, 0) for x, y in ((0, 0), (4, 0), (4, 2), (0, 2)))); found = panels(p)
    parts = [panel for panel in found.panels if BESIDE in panel.refused]; assert len(parts) == 4 and not {left, right} - {
        face for panel in parts for face, _cell in panel.cells}
    for panel in parts:
        pair, there = pairs([panel])[0], {face for face, _cell in panel.cells}
        assert there == {(4., .5): {left, right}, (4., .7): {left, right}, (1., .8): {left},
                         (1.5, .8): {left, right} if seam > 2.5 else {right}}[pair]
        thick = {left: .012, right: .02 if section == "Q" else .012}; mine = {thick[face] for face in there}
        assert ("two thicknesses" in panel.refused) == (len(mine) == 2) and panel.thickness == (mine.pop() if len(mine) == 1 else None)
    corner = (4 - np.pi) * .0625
    assert sum(area(found, index) for index, panel in enumerate(found.panels) if panel in parts) == pytest.approx(8 - 1.2 + corner, rel=1e-3)
    for polygon, owner in zip(found.fills(), found.fill_plates):            # each part is drawn on the plate where it lies
        assert owner not in (left, right) or np.all((polygon[:, 0] - seam) * (1 if owner == right else -1) > -1e-9)
    for line, kind, faces in zip(found.lines(), found.line_kinds, found.line_plates):
        if kind == "open" and np.ptp(line[:, 0]) > 1e-6:
            assert faces == ((left,) if line[:, 0].mean() < seam else (right,)) and not line[:, 0].min() + 1e-9 < seam < line[:, 0].max() - 1e-9


def test_an_approximate_crossing_leaves_every_part_unclear(monkeypatch):
    import anygeometry
    survey = anygeometry.survey_intersections
    p = model(); freely_curved(p, 50.); face = field(p); cut(p, face, (1, .5, 1.5, .8, .25))

    def approximate(*args, **options):
        return replace(survey(*args, **options), approximate=(anygeometry.RefusedIntersection((("face", face), ("face", 99)), "NURBS"),))
    assert {panel.status for panel in of(geometry_intersections(p).panels, face)} == {"refused"}
    monkeypatch.setattr(anygeometry, "survey_intersections", approximate); parts = of(geometry_intersections(p).panels, face)
    assert len(parts) == 4 and {panel.status for panel in parts} == {"unclear"} and all(BESIDE in panel.refused for panel in parts)


# ---------------------------------------------------------------------- the examples of the study
@pytest.mark.parametrize("name, count, ready", [("floating_barge_large", 272, 248), ("drawing_barge_60m", 768, 768)])
def test_the_barges_have_the_panels_of_the_study(name, count, ready):
    from anyfem.application import examples
    p = getattr(examples, name)()
    found = intersect_snapshot_project(project=p, plan_request=PlanShelf().request(p)).lines.panels
    assert len(found.panels) == count and sum(panel.status == "ready" for panel in found.panels) == ready
    assert not found.undivided and not found.whole and all(not panel.unclear for panel in found.panels)
    others = [panel for panel in found.panels if panel.status != "ready"]
    assert all(panel.refused == (BESIDE,) for panel in others) and pairs(others) == sorted([(2.5, .7), (1.4, .7)] * ((count - ready) // 2))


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


def test_a_large_plate_far_away_takes_no_line_of_a_small_one():
    """The openings are 4 mm apart. A place on the large plate is 10 mm wide, on the other one about 1 mm."""
    from anygeometry import GeometryModel
    drawn = []
    for far in (False, True):
        p = model(); p.geometry = GeometryModel(tolerance=replace(p.geometry.tolerance, relative_length=1e-5))
        face = plate(p, ((0, 0, 0), (12, 0, 0), (12, 8, 0), (0, 8, 0))); cut(p, face, (1, .5, 1, 1, 0.), (1, 1.504, 1, 1, 0.))
        if far:
            plate(p, ((0, 0, 50), (100, 0, 50), (100, 100, 50), (0, 100, 50)))
        view = geometry_intersections(p).panels; assert not view.error
        drawn.append(sorted(tuple(sorted(tuple(np.round(point, 6)) for point in line)) for line in view.lines() if np.max(line[:, 2]) < 1))
    assert drawn[0] == drawn[1] and sum(all(abs(point[1] - 1.504) < 1e-6 for point in line) for line in drawn[0]) >= 3


@pytest.mark.parametrize("order", [1, -1])
def test_two_edges_are_both_drawn_whichever_plate_comes_first(order):
    """They are 4 mm apart: one place on the large plate, two on the small one."""
    from anygeometry import GeometryModel
    p = model(); p.geometry = GeometryModel(tolerance=replace(p.geometry.tolerance, relative_length=1e-5))
    for low, high in ((0., 8.), (8.004, 108.))[::order]:
        plate(p, ((0, low, 0), (12, low, 0), (12, high, 0), (0, high, 0)))
    view = geometry_intersections(p).panels; assert not view.error
    assert sorted({round(float(line[0][1]), 6) for line in view.lines() if line[0][1] == line[-1][1]}) == [0., 8., 8.004, 108.]


@pytest.mark.parametrize("length", [1., 100., 900., 9000.])
def test_a_little_recess_of_a_long_plate_is_not_filled(length):
    from anyfem.presentation.panels import _convex
    a, b, step, near = .45 * length, .45 * length + .005, .005, .0005
    recess = [(b, 20.), (b, 20. - step + near), (b, 20. - step), (b - near, 20. - step), (a + near, 20. - step), (a, 20. - step),
              (a, 20. - step + near), (a, 20.)]
    outline = [(0., 0.), (length, 0.), (length, 20.)]
    assert not _convex(np.array([*outline, *recess, (0., 20.)])) and _convex(np.array([*outline, (b, 20.), (a, 20.), (0., 20.)]))


@pytest.mark.parametrize("turn", [False, True])
@pytest.mark.parametrize("first", [5e-8, 1e-8, 0.])
def test_an_almost_upright_line_is_not_drawn_beyond_its_ends(first, turn):
    """The second point is too close to the first one, along the first axis, for a slab of its own."""
    corners = np.array([(200., 15.), (200. + first, 20.), (200. + 5e-7, 550.), (310., 650.), (200., 660.)])
    corners = corners[::-1] if turn else corners
    made = _slabs([corners]); low, high = corners.min(axis=0), corners.max(axis=0)
    assert made and all(np.all(item >= low - 1e-6) and np.all(item <= high + 1e-6) for item in made)
    x, y = corners.T; size = abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2
    assert sum(np.trapezoid(item[[3, 2], 1] - item[[0, 1], 1], item[[0, 1], 0]) for item in made) == pytest.approx(size, abs=1e-3)


# ---------------------------------------------------------------------- what must not be left out
@pytest.mark.parametrize("bar, together", [("stiffener", False), (None, False), (None, True)])
def test_every_beam_on_a_line_counts_also_one_with_an_edge_of_its_own(bar, together):
    """A beam along a part of the edge of the plate, on another edge of the model than the beam of the whole side; or one that turns back."""
    p = model(); face = field(p, held=(None, "plate", None, "plate")); g = p.geometry
    low, high = sorted((use.edge for use in g.faces[face].loop if g.edges[use.edge].start + 1 == g.edges[use.edge].end and
                        g.vertex_position(g.edges[use.edge].start)[1] == g.vertex_position(g.edges[use.edge].end)[1]),
                       key=lambda edge: g.vertex_position(g.edges[edge].start)[1])
    extra = g.add_line(*points(p, ((4, 0, 0), (1, 0, 0)))) if together else beam(p, (1, 0, 0), (3, 0, 0), bar)
    for chain in ((low, extra) if together else (low,), (high,)):
        g.add_member(chain); p.edge_sections[chain[0]] = "stiffener"
    panel, = of(panels(p), face); assert extra in {edge for side in panel.sides for edge in side.beams}
    assert (panel.status, panel.unclear) == (("ready", ()) if bar else ("unclear", ("a beam without a section",)))


def test_a_beam_that_turns_back_square_to_its_far_end_is_seen():
    p = model(); face = field(p, held=(None, "plate", "plate", "plate")); g = p.geometry
    a, b, c, d = points(p, ((0, 0, 0), (4, 0, 0), (3, 0, 0), (0, -5, 0)))
    low = next(use.edge for use in g.faces[face].loop if {g.edges[use.edge].start, g.edges[use.edge].end} == {a, b})
    chain = low, g.add_line(b, c), g.add_line(c, d); g.add_member(chain)
    for edge in chain[::2]:
        p.edge_sections[edge] = "stiffener"
    panel, = of(panels(p), face); assert (panel.status, panel.unclear) == ("unclear", ("a beam without a section",))


@pytest.mark.parametrize("section", [None, "flat"])
def test_a_beam_along_a_plate_that_holds_the_panel_is_named_and_needs_a_section(section):
    p = model(); face = field(p); beam(p, (1, 0, 0), (2, 0, 0), section); panel, = of(panels(p), face)
    assert (panel.status, panel.unclear) == (("ready", ()) if section else ("unclear", ("a beam without a section",)))
    assert f"another plate, with beam ({section})" in describe_panel(panel, p)


def test_a_beam_that_touches_an_end_of_the_panel_is_not_inside_it():
    """A free short side is an end like one that is held: what meets the plate in a point there is no reason, as the guide says."""
    p = model(); face = field(p, held=("plate", None, "plate", None)); beam(p, (4, 1, 0), (4, 1, 1)); panel, = of(panels(p), face)
    assert (panel.status, [side.kinds for side in panel.sides].count(("free",))) == ("ready", 2)


def test_a_field_that_is_nearly_a_rectangle_says_so():
    p = model(); face = plate(p, ((0, 0, 0), (4, 0, 0), (4.000000306, 3.4, 0), (.000000306, 3.40000072, 0)))
    cut(p, face, (1, 1, 1, 1, 0.))
    panel, = of(panels(p), face); assert panel.shape == "rectangle"
    assert panel.refused[:2] == ("an opening", "an outline that is not quite a rectangle")


def oblique(p, face):
    trim_face(p.geometry, face, [[OrientedEdge(p.geometry.add_line(a, b), True) for a, b in zip(ring, ring[1:] + ring[:1])]
                                 for ring in [points(p, ((1, .6, 0), (1.1, 1.3, 0), (2, 1.2, 0), (1.9, .5, 0)))]])


@pytest.mark.parametrize("opening, reason", [
    (lambda p, face: cut(p, face, (1, .3, 1, .7, .2), (2, 1, 1, .7, .2)), "openings with rectangles round them that touch each other or the edge of the plate"),
    (with_a_beam((2.5, .9, 0), (3.5, .9, 0)), "a line that ends at an opening or in a rounded corner of it"),
    (oblique, "an opening that is not a rectangle along its sides")])
def test_why_a_field_is_not_divided_round_its_openings_is_said(opening, reason):
    p = model(); face = field(p); opening(p, face); panel, = of(panels(p), face)
    assert panel.refused[:2] == ("an opening", reason) and reason in describe_panel(panel, p)


def test_no_reason_of_the_geometry_kernel_is_left_out(monkeypatch):
    import re
    import anygeometry.plate_openings as kernel
    from anyfem.plate_panels import NOT_DIVIDED
    table = kernel.__doc__.split("====\n")[1]; codes = set(re.findall(r"^``(\w+)``", table, re.M))
    assert len(codes) >= 8 and codes == set(NOT_DIVIDED)
    real = kernel.round_openings
    monkeypatch.setattr(kernel, "round_openings", lambda *args, **more: tuple(replace(item, parts=(), reason="new") for item in real(*args, **more)))
    p = model(); face = field(p); cut(p, face, (1, .5, 1.5, .8, 0.)); panel, = of(panels(p), face)
    assert panel.refused[:2] == ("an opening", "an opening that the plate could not be divided around")


def drawn_twice(found):
    """Lengths that two straight lines of the view have in common, with their kinds."""
    lines = [(line[0], line[-1], kind) for line, kind in zip(found.lines(), found.line_kinds) if len(line) == 2]; twice = []
    for number, (a, b, kind) in enumerate(lines):
        long = np.linalg.norm(b - a); along = (b - a) / long
        for c, d, other in lines[number + 1:]:
            if max(np.linalg.norm(q - a - (q - a) @ along * along) for q in (c, d)) < 1e-6:
                low, high = sorted(((c - a) @ along, (d - a) @ along))
                if min(high, long) - max(low, 0.) > 1e-6:
                    twice.append((round(float(min(high, long) - max(low, 0.)), 6), kind, other))
    return twice


def test_an_open_line_is_drawn_once_where_the_panels_on_its_sides_have_other_plates():
    p = model(); small = plate(p, ((0, 0, 0), (.75, 0, 0), (.75, .5, 0), (0, .5, 0)))
    face = plate(p, ((.75, 0, 0), (4, 0, 0), (4, 2, 0), (0, 2, 0), (0, .5, 0), (.75, .5, 0))); cut(p, face, (1, .5, 1.5, .8, 0.))
    found = panels(p); assert len(of(found, face)) == 4 and len(of(found, small)) == 1 and not drawn_twice(found)
    along = [line for line, kind in zip(found.lines(), found.line_kinds) if kind == "open" and np.allclose(line[:, 1], .5)]
    assert sum(np.ptp(line[:, 0]) for line in along) == pytest.approx(2.5)


def test_a_line_of_the_model_is_drawn_once_beside_a_field_with_an_opening():
    """The panel beyond the bar has it in one piece, the parts have a piece each; the bar has one colour."""
    p = model(); face = field(p, held=("plate", "plate", "stiffener", "plate")); cut(p, face, (1, .5, 1.5, .8, .25))
    beyond = plate(p, ((0, 2, 0), (4, 2, 0), (4, 3, 0), (0, 3, 0))); found = panels(p)
    assert len(of(found, face)) == 4 and len(of(found, beyond)) == 1 and not drawn_twice(found)


def test_a_beam_and_a_plate_that_touch_in_one_point_are_both_named():
    p = model(); face = field(p); beam(p, (2, 1, 0), (2, 1, 1)); plate(p, ((2, 1, 0), (2.5, 1, -1), (1.5, 1, -1)))
    panel, = of(panels(p), face); assert panel.refused == ("a beam that meets it in a point", "a plate that touches it in a point")


def test_a_ring_girder_is_measured_only_near_each_panel(monkeypatch):
    project = tripod_leg_section(LegDimensions(bays=1, stiffeners_per_turn=36))
    measured, asked, distance, along = [], [], _Beams._distance, _Beams.along

    def asking(beams, member, points, tolerance):
        asked.append((beams, member, points, tolerance, along(beams, member, points, tolerance)))
        return asked[-1][-1]
    monkeypatch.setattr(_Beams, "_distance", lambda self, *place: measured.append(place) or distance(self, *place))
    monkeypatch.setattr(_Beams, "along", asking)
    assert len(geometry_intersections(project).panels.panels) == 36
    assert len(asked) == 2 * 36 and len(measured) <= 3 * 2 * 36        # three places on the two sides of each panel; before 7632
    for beams, member, points, tolerance, found in asked:               # the same as with every arc measured
        places = points[1], points[len(points) // 2], points[-2]
        assert found == [edge for edge in beams.edges[member] if any(distance(beams, edge, at) <= tolerance for at in places)]


_FAR = 100000000024.242
@pytest.mark.parametrize("wide, start, sweep, at, tolerance, off", [
    (1., 1e13, 6., .8343098958333334, 1e-8, 0.),                                            # the curve itself is 1.1e-6 outside its box
    (1e5, np.nextafter(_FAR, 0), 2 * np.spacing(_FAR), .5, 0., 0.),                         # 1.2e-5 outside, more than its whole length
    (1e5, np.pi - 1e-7, 2e-7, .5, 0., 0.),
    (1., 0., np.pi / 2, 1., 0., 1e-170)])                                                   # a distance that is rounded to zero
def test_the_rounding_of_a_curve_does_not_change_its_edges(wide, start, sweep, at, tolerance, off):
    project = Project("arc")
    curve = EllipticArc((0, 0, 0), (wide, 0, 0), (0, 1, 0), start, sweep)
    first, last = (project.geometry.add_point(*curve.evaluate(end)) for end in (0., 1.))
    arc = project.geometry.add_curve(first, last, curve)
    beams = _Beams(project, project.geometry)
    place = tuple(curve.evaluate(at) + [0, 0, off])
    assert beams._distance(arc, place) <= tolerance
    beams.edges[1] = [arc, project.geometry.add_line(last, project.geometry.add_point(9, 9, 9))]
    assert beams.along(1, (place,) * 3, tolerance) == [arc]


def test_the_box_of_a_curve_decides_nothing_near_the_tolerance():
    random, tolerance, near = np.random.default_rng(1), 1e-6, 0
    for size in (1., 1e3, 1e6):
        project = Project("arcs")
        geometry = project.geometry
        for _ in range(20):
            center, u, v = random.normal(size=(3, 3)) * [[size], [2.], [2.]]
            curve = EllipticArc(center, u, v, random.uniform(-7, 7), random.uniform(.05, 6))
            ends = [geometry.add_point(*curve.evaluate(at)) for at in (0., 1.)]
            edge, beams = geometry.add_curve(*ends, curve), _Beams(project, geometry)
            for at in random.uniform(0, 1, 5):
                away = random.normal(size=3)
                for far in (0., .5, .999, 1.001, 1.9, 2.1, 5., 1e6):
                    point = tuple(curve.evaluate(at) + far * tolerance * away / np.linalg.norm(away))
                    lies = beams._distance(edge, point) <= tolerance
                    near += lies
                    assert beams._lies_on(edge, point, tolerance) == lies
    assert near > 500
