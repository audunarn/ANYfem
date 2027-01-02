"""Curved plates with slanted ends in the buckling check: a part of a tube with webs along it, cut on a slope and closed by a flange there."""
import math
from dataclasses import replace
from functools import cache
from types import SimpleNamespace

import numpy as np
import pytest
from anygeometry import EntityRef
from anygeometry.entities import OrientedEdge
from anygeometry.exact_curves import EllipticArc
from anygeometry.surfaces import Cylinder, Plane
from anyfem.model.attributes import LoadCase, Pressure
from anyfem.model.sections import BeamSection
from anyfem.panel_buckling import (RP_C201, SEMI_ANALYTICAL, SLANTED, STEEP, MembraneOperator, _measures, _places, check_panels, panel_edges, panel_frames,
                                   panel_loads, stress_breaks)
from anyfem.panel_mesh import _differs, attributes, polygon_measures
from anyfem.solve.build import build_fe_model
from test_plate_panels import model

panels = pytest.importorskip("anybuckling.panels")
R, T, STEP = 2., .02, math.tau / 24


class Tube:
    """``cuts``: height and rise of every cut; or ``slope`` and ``low``: rise of the upper and the lower cut for each metre away from the axis.  ``stiffened``: lines with a flat bar for a web."""

    def __init__(self, slope=.5, low=0., length=3., order="quadratic", size=.27, sector=3, stiffened=(), flange=True, cuts=None, turn=None):
        project = self.project = model()
        project.plate_sections = {"P": replace(project.plate_sections["P"], thickness=T)}
        g, at, angles = project.geometry, np.eye(3) if turn is None else turn, [STEP * j for j in range(sector + 1)]
        world = lambda *point: tuple((at @ np.array(point, dtype=float)).tolist())          # noqa: E731
        rows = []
        for height, rise in cuts or ((0., low), (length, slope)):
            points = [[g.add_point(*world(r * math.cos(a), r * math.sin(a), height + rise * r * math.cos(a))) for a in angles] for r in (R, R + .2)]
            rows.append((*points, [g.add_curve(points[0][j], points[0][j + 1], EllipticArc(
                world(0, 0, height), world(R, 0, rise * R), world(0, R, 0), angles[j], STEP)) for j in range(sector)]))
        part, skin = g.add_part(name="Tube"), []
        lines = [[g.add_line(one[0][j], two[0][j]) for one, two in zip(rows, rows[1:])] for j in range(sector + 1)]
        for row, (one, two) in enumerate(zip(rows, rows[1:])):
            for j in range(sector):
                loop = (OrientedEdge(one[2][j], True), OrientedEdge(lines[j + 1][row], True), OrientedEdge(two[2][j], False), OrientedEdge(lines[j][row], False))
                skin.append(g.add_face_from_loop(loop, (0, 1, 2, 3), surface=Cylinder(
                    world(0, 0, -3), world(0, 0, 1), world(1, 0, 0), R, length + 6, start_angle=angles[j] - .26, sweep_angle=math.tau)))
            for j in set(range(sector + 1)) - set(stiffened):
                project.face_sections[g.add_plate((one[0][j], two[0][j], two[1][j], one[1][j]))] = "P"
        for (height, rise), row in list(zip(cuts or ((0., low), (length, slope)), rows))[1:] if flange else ():
            across = [g.add_line(row[0][j], row[1][j]) for j in range(sector + 1)]
            for j in range(sector):
                outer = g.add_line(row[1][j], row[1][j + 1])
                loop = OrientedEdge(across[j], True), OrientedEdge(outer, True), OrientedEdge(across[j + 1], False), OrientedEdge(row[2][j], False)
                project.face_sections[g.add_face_from_loop(loop, (0, 1, 2, 3), surface=Plane(world(0, 0, height), world(R, 0, rise * R), world(0, R, 0)))] = "P"
        self.skin = skin
        g.add_sheet(skin, part_id=part, name="Skin")
        project.face_sections.update(dict.fromkeys(skin, "P"))
        if stiffened:
            g.add_members([[OrientedEdge(edge, True) for edge in lines[j]] for j in stiffened], part_id=part)
            section = BeamSection("bar", material="S355", profile="Flatbar", flange_width=.01, flange_thickness=.1)
            project.beam_sections["bar"] = replace(section, eccentricity=.5 * T + section.centroid_from_attachment()[1])
            project.edge_sections.update({edge: "bar" for j in stiffened for edge in lines[j]})
        project.set_element_order(order)
        self.mesh = project.generate_mesh(target_size=size)
        found = self.mesh._anyfem_panels
        assert not found.problem, found.problem
        # The load only makes the model one that can be built; the movements are given below.
        project.load_cases = {"default": LoadCase("default", pressures=[Pressure(EntityRef("face", skin[0]), 1.)])}
        self.found = replace(found, attributes=attributes(project))
        self.frames = panel_frames(project, self.found)
        self.turn, self.curved = at, [number for number, panel in enumerate(found.panels) if panel.cylinder is not None]
        self.curved.sort(key=lambda number: self.middle(number)[1])

    def middle(self, number):
        """Height of the middle of the frame, and its angle."""
        cylinder = self.found.panels[number].cylinder
        place = self.turn.T @ (np.array(cylinder.centre) + np.array(cylinder.outward))
        return float(place[2]), math.atan2(place[1], place[0])

    def loads(self, *fields, pressure=0.):
        """For movements ``field(x, y, z) -> (u, v, w)`` in the directions of the tube, and a pressure from outside, in every case."""
        self.built = build_fe_model(self.project, self.mesh, require_supports=False)
        self.operator = MembraneOperator(self.built, self.found, self.frames)
        nodes = self.built.fe_model.mesh.nodes.values()
        moved = np.zeros((6 * len(nodes), len(fields)))
        for node in nodes:
            place = self.turn.T @ np.array([node.x, node.y, node.z])
            for case, field in enumerate(fields):
                moved[node.dofs[:3], case] = self.turn @ np.array(field(*place), dtype=float)
        g, pressed = self.project.geometry, {}
        for face in self.skin:
            inward = -g.evaluate_face_many(face, [[.5, .5]])[0]
            inward = inward - inward @ self.turn[:, 2] * self.turn[:, 2]
            pressed.update(dict.fromkeys(self.mesh.elements_of_face[face], pressure * float(np.sign(np.asarray(g.face_normal(face, .5, .5)) @ inward))))
        case = SimpleNamespace(name="case", nodal_loads={}, element_loads={}, pressure_loads=pressed if pressure else {}, gravity=None)
        return replace(panel_loads(self.operator, self.found, self.frames, moved, [case] * len(fields), self.mesh), attributes=None)

    def check(self, loads, **options):
        return check_panels(self.project, self.found, self.frames, loads, **options)


tube = cache(Tube)
STRAIN = 4e-4


def squeezed(x, y, z):
    return 0, 0, -STRAIN * z


def squeezed_more_and_more(x, y, z):
    return 0, 0, -STRAIN * z * z / 2


def turned(x, y, z):
    return -STRAIN * z * y / R, STRAIN * z * x / R, 0


def stress(strain):
    return 210e3 / (1 - .3 ** 2) * strain


# ---------------------------------------------------------------------- what such a panel is
@pytest.mark.parametrize("turn", [None, np.array([[0, 0, 1.], [1, 0, 0], [0, 1, 0]])])
def test_a_cut_plate_is_a_strip_as_long_as_its_longer_straight_side(turn):
    leg = Tube(turn=turn)
    for j, number in enumerate(leg.curved):
        panel, frame = leg.found.panels[number], leg.frames[number]
        high, low = (3 + .5 * R * math.cos(STEP * at) for at in (j, j + 1))
        assert panel.shape == "curved strip" and panel.status == "ready" and not leg.found.reasons[number]
        assert panel.length == pytest.approx(high) == panel.cylinder.straight and panel.width == pytest.approx(R * STEP)
        assert panel.cylinder.rise == pytest.approx(high - low) and frame.length == pytest.approx(high)
        assert sorted(_places(panel, frame)) == ["end", "first", "last", "start"]
        (start, end), sides = panel_edges(leg.project, leg.found, leg.frames)[0][number]
        assert {start, end} == {"free", "plate"} and sides == ("plate", "plate")


def test_a_rectangle_is_still_one():
    leg = tube(slope=0.)
    assert {leg.found.panels[number].shape for number in leg.curved} == {"curved rectangle"}
    assert all(leg.found.panels[number].cylinder.straight is None for number in leg.curved)


def test_both_ends_of_a_short_strip_can_be_in_its_lower_half():
    """The lower end is below the other everywhere, though the middles of both are nearer to the lower end of the panel."""
    frame = SimpleNamespace(cylinder=SimpleNamespace(straight=10.), unrolled=np.array, origin=np.zeros(3), along=np.array([1., 0, 0]),
                            across=np.array([0, 1., 0]), length=12., width=1.)
    corners = [(0., 0, 0), (0., 1, 0), (.5, 1, 0), (.5, 0, 0)]                # an end that goes up to 12 between its corners
    sides = tuple(SimpleNamespace(start=one, end=two) for one, two in zip(corners, corners[1:] + corners[:1]))
    assert _places(SimpleNamespace(sides=sides), frame) == ("start", "last", "end", "first")


# ---------------------------------------------------------------------- its elements
@pytest.mark.parametrize("order, size", [("linear", .6), ("linear", .27), ("quadratic", .6), ("quadratic", .27)])
def test_its_elements_must_fill_it(order, size):
    leg = tube(order=order, size=size, low=-.4)
    number = leg.curved[1]
    panel, elements = leg.found.panels[number], leg.found.elements[number]
    assert _differs(panel, elements, leg.mesh) == ""
    for wrong in (elements[1:], elements[:-1], elements + elements[:1], elements[:-1] + elements[:1]):
        assert _differs(panel, wrong, leg.mesh)
    assert _differs(panel, leg.found.elements[leg.curved[0]], leg.mesh)
    assert _differs(leg.found.panels[leg.curved[2]], elements, leg.mesh)


def test_a_node_beside_its_cylinder_or_its_end_is_found():
    leg = Tube(order="linear")
    number = leg.curved[1]
    panel, elements, mesh = leg.found.panels[number], leg.found.elements[number], leg.mesh
    from anyfem.panel_mesh import strip_border
    border = strip_border(panel, elements, mesh)
    end = next(nodes for name, nodes in zip(_places(panel, leg.frames[number]), border) if name == "end" and len(nodes) > 2)
    nodes, axis, outward = dict(mesh.nodes), np.array(panel.cylinder.axis), np.array(panel.cylinder.outward)
    for step in (.02 * axis, 1e-3 * outward):
        moved = SimpleNamespace(nodes={**nodes, end[1]: tuple(np.add(nodes[end[1]], step))}, quads=mesh.quads, tris=mesh.tris)
        assert _differs(panel, elements, moved)


def test_measures_of_an_element_with_curved_sides():
    x = np.array([(0, 0), (2, 0), (2, 1), (0, 1)], dtype=float)
    area, middle, second = _measures(x, 4)
    assert area == pytest.approx(2) and middle == pytest.approx((1, .5)) and second == pytest.approx(np.array([[8 / 3, 1], [1, 2 / 3]]))
    bowed = np.vstack([x, (1, 0), (2, .5), (1, 1.3), (0, .5)])           # a parabola on top: 2/3 of its height times its width more
    area, middle, second = _measures(bowed, 4)
    at = np.linspace(-1, 1, 20001)
    top = 1 + .3 * (1 - at ** 2)
    assert area == pytest.approx(2.4) and middle == pytest.approx((1, np.trapezoid(top ** 2 / 2, at) / 2.4))
    assert second[1, 1] == pytest.approx(np.trapezoid(top ** 3 / 3, at))
    assert _measures(bowed[[3, 2, 1, 0, 6, 5, 4, 7]], 4)[2] == pytest.approx(second)


# ---------------------------------------------------------------------- its stresses
@pytest.mark.parametrize("low", [0., -.5])
@pytest.mark.parametrize("order, size, near, sideways", [("linear", .6, .025, .07), ("linear", .2, .002, .002), ("quadratic", .6, 3e-3, 3e-3), ("quadratic", .27, 1e-4, 1e-4)])
def test_known_stresses_are_found_again(order, size, near, sideways, low):
    """Even, growing along the axis, and shear.  The mean is that in the middle of the rectangle round the strip, as the check takes it."""
    leg = tube(order=order, size=size, low=low, slope=.9)
    loads, one = leg.loads(squeezed, squeezed_more_and_more, turned), stress(STRAIN)
    for number in leg.curved:
        height, _angle = leg.middle(number)
        frame = leg.frames[number]
        way = float(np.sign(frame.along @ leg.turn[:, 2]))
        assert loads.along[number, 0] == pytest.approx(one, rel=3e-3) and loads.along[number, 1] == pytest.approx(one * height, rel=3e-3)
        assert loads.across[number, :2] == pytest.approx(.3 * loads.along[number, :2], rel=3e-3)
        assert abs(loads.shear[number, 2]) == pytest.approx(one * .35, rel=near)
        assert way * loads.slopes[0, 0, number, 1] == pytest.approx(one * frame.length, rel=near)
        assert np.abs(loads.slopes[0, :, number, 0]).max() < sideways * one and abs(loads.slopes[0, 1, number, 1]) < sideways * one * height
        assert np.abs(loads.slopes[2, :, number, 2]).max() < sideways * one


def test_the_highest_stress_in_the_strip_is_never_left_out():
    """With a stress that grows along it, what the check is told at the end of the strip is at least what there is."""
    leg = tube(slope=.9, low=-.5)
    loads = leg.loads(squeezed_more_and_more)
    for number in leg.curved:
        height, _angle = leg.middle(number)
        there = loads.along[number, 0] + np.abs(loads.slopes[0, :, number, 0]).sum() / 2
        assert there >= stress(STRAIN) * (height + leg.frames[number].length / 2) * (1 - 1e-4)


def test_the_stress_goes_on_between_strips():
    leg = tube()
    even = stress_breaks(leg.found, leg.frames, leg.loads(squeezed_more_and_more))
    assert even[leg.curved].max() < 1e-3
    loads = leg.loads(squeezed)
    loads.across[leg.curved[1]] += 50.
    broken = stress_breaks(leg.found, leg.frames, loads)[leg.curved, 0]
    assert broken.min() > .1


# ---------------------------------------------------------------------- its check
@pytest.mark.parametrize("method", [RP_C201, SEMI_ANALYTICAL])
def test_it_is_checked_as_a_rectangle_of_the_longer_side(method):
    leg = tube(cuts=((-3., 0.), (0., .3), (3., .5), (6., 0.)))             # the strips in the middle have plates at both ends
    loads = leg.loads(squeezed, pressure=.05e6)
    results = leg.check(loads, method=method)
    middle = [number for number in leg.curved if 0 < leg.middle(number)[0] < 3.5]
    assert len(middle) == 3
    for number in middle:
        result, panel = results[number][0], leg.found.panels[number]
        assert result.reasons == () and SLANTED in result.notes and STEEP not in result.warnings
        values = [(float(mean[number, 0]) * 1e6, *(loads.slopes[kind, :, number, 0] * 1e6).tolist())
                  for kind, mean in enumerate((loads.along, loads.across, loads.shear, loads.pressure))]
        (ends, sides), = [panel_edges(leg.project, leg.found, leg.frames)[0][number]]
        made = panels.Panel(panel.cylinder.straight, R * STEP, T, ends, sides, E=210e9, nu=.3, fy=345e6, cylinder=panels.Cylinder(R, "front"))
        ask = {} if method == RP_C201 else {"method": panels.SEMI_ANALYTICAL}
        by_hand, = panels.check_panel(made, [panels.PanelLoad(*values, pressure_spread=float(loads.beyond[number, 0]) * 1e6)], gamma_M=1.15, **ask)
        assert result.use == pytest.approx(by_hand.uf, rel=1e-9) and 0 < result.use
        assert loads.pressure[number, 0] == pytest.approx(.05, rel=1e-6)


def test_a_very_small_slant_changes_nothing():
    straight, slanted = (tube(slope=slope, order="linear") for slope in (0., 2e-6))
    assert {slanted.found.panels[number].shape for number in slanted.curved} == {"curved strip"}
    one, two = ([leg.check(leg.loads(squeezed, squeezed_more_and_more, pressure=.05e6))[number] for number in leg.curved] for leg in (straight, slanted))
    for first, second in zip(one, two):
        for a, b in zip(first, second):
            assert a.use == pytest.approx(b.use, rel=1e-4) and a.governs == b.governs and a.warnings == b.warnings


def test_a_steep_cut_or_a_short_side_gets_a_warning():
    leg = Tube(slope=1.4, length=6., sector=8, size=.27, order="linear", flange=False)
    results = leg.check(leg.loads(squeezed))
    for number in leg.curved:
        result = results[number][0]
        assert result.reasons == () and (STEEP in result.warnings) == (leg.found.panels[number].cylinder.rise > R * STEP)
    assert {STEEP in results[number][0].warnings for number in leg.curved} == {True, False}


def test_where_the_plate_ends_is_said():
    """The middle strip goes on beside both straight sides and at neither end; beyond the webs at the edges there is nothing."""
    leg = tube()
    ending = leg.loads(squeezed).ending
    assert [ending[number] for number in leg.curved] == [(2, 1), (2, 0), (2, 1)]
    two = Tube(cuts=((0., 0.), (3., .5), (6., 0.)))                     # the flange holds the plate, which goes on past it
    ending = two.loads(squeezed).ending
    assert len(two.curved) == 6 and sorted(ending[number] for number in two.curved) == [(1, 0), (1, 0), (1, 1), (1, 1), (1, 1), (1, 1)]


def test_with_stiffeners_it_is_refused():
    leg = Tube(stiffened=(1,))
    results = leg.check(leg.loads(squeezed))
    first, second, third = (results[number][0].reasons for number in leg.curved)
    assert "slanted ends of a curved plate with stiffeners" in first and "slanted ends of a curved plate with stiffeners" in second and third == ()


def test_a_stiffened_rectangle_beside_a_strip_is_refused():
    leg = Tube(slope=0., stiffened=(1, 2), flange=False)
    edges, reasons = panel_edges(leg.project, leg.found, leg.frames)
    first, middle, last = leg.curved
    assert reasons[middle] == ()
    frames = list(leg.frames)
    frames[last] = replace(frames[last], cylinder=replace(frames[last].cylinder, straight=3.))
    edges, reasons = panel_edges(leg.project, leg.found, frames)
    assert reasons[middle] == ("the plate on the other side of a stiffener: a curved plate with slanted ends",)
    assert reasons[last] == ("slanted ends of a curved plate with stiffeners",)


def test_a_support_or_plate_inside_is_found_and_the_flange_is_none():
    leg = Tube(order="linear")
    loads = leg.loads(squeezed)
    assert not any(loads.reasons[number] for number in leg.curved)
    number, mesh = leg.curved[1], leg.mesh
    from anyfem.panel_buckling import _panel_nodes
    _nodes, inside = _panel_nodes(leg.frames[number], leg.found.elements[number], mesh)
    boundary = leg.built.fe_model.boundary_conditions
    from anyfesolver import BoundaryCondition
    boundary.append(BoundaryCondition("inside", [min(inside)], {"ux": 0., "uy": 0., "uz": 0.}))
    again = MembraneOperator(leg.built, leg.found, leg.frames)
    assert again.reasons == {number: "a support or a rigid connection on the plate between its sides"}


def test_polygon_and_element_measures_agree():
    corners = np.array([(0, 0), (1.3, .1), (1.1, .9), (-.1, .7)])
    vector, moment = polygon_measures(np.column_stack([corners, np.zeros(4)]), np.zeros(3))
    area, middle, _second = _measures(corners, 4)
    assert area == pytest.approx(np.linalg.norm(vector)) and middle == pytest.approx(moment[:2] / area)
