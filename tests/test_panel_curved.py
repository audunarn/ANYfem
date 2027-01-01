"""Panels on a cylinder in the buckling check: where they are, their stresses, pressure and sides."""
import math
from dataclasses import replace
from functools import cache

import numpy as np
import pytest
from anygeometry import EntityRef
from anygeometry.entities import OrientedEdge
from anygeometry.exact_curves import EllipticArc
from anygeometry.surfaces import Cylinder
from anyfem.model.attributes import LineLoad, LoadCase, Pressure, Support, WetPressure, WetSurface, fixed
from anyfem.model.sections import BeamSection
from anyfem.panel_buckling import (RP_C201, SEMI_ANALYTICAL, MembraneOperator, PanelStiffener, check_panels, combined, own_bending_taken_out,
                                   panel_edges, panel_frames, solution_loads)
from anyfem.panel_mesh import _differs
from anyfem.panel_own_bending import without_own_bending
from anyfem.solve.run import solve_linear_static_many
from test_plate_panels import model, plate

pytest.importorskip("anybuckling.panels")
R, T, TURN, BAY = 2., .02, 24, 1.5          # radius, thickness, stiffeners per turn, length of the span
P, F = .1e6, 1e6                            # Pa from outside, N/m along the axis
TINY = "Flatbar", dict(flange_width=.001, flange_thickness=.02)
TILTED = np.linalg.qr(np.array([[1., .3, -.5], [.2, 1., .4], [.6, -.1, 1.]]))[0]
TILTED = TILTED * np.linalg.det(TILTED)


class Leg:
    """A closed cylinder with one plate for each panel, stiffeners along it and ring girders round it, if asked for.

    ``down``: the cylinder of a plate is stored from the top down; then the normals of the plates point inwards.  ``seam``: degrees from the first corner of a plate to where its angle begins.
    """

    def __init__(self, *, down=False, seam=-15., turn=None, stiffener=TINY, girder=None, order="quadratic", size=.27, bays=1, sector=TURN, radius=R,
                 thickness=T, bay=BAY, per_turn=TURN, free=False, hinged=False, poisson=None, flush=False, webs=(), tangent=False, chord=None):
        project = self.project = model()
        project.plate_sections = {"P": replace(project.plate_sections["P"], thickness=thickness)}
        steel_ = project.materials["S355"]
        if poisson is not None:
            project.materials["S355"] = replace(steel_, constants={**steel_.constants, "poisson_ratio": poisson})
        g, at = project.geometry, (np.eye(3) if turn is None else turn)
        self.radius, self.at, self.bays, self.sector = radius, at, bays, sector
        world = lambda *point: tuple((at @ np.array(point, dtype=float)).tolist())      # noqa: E731
        step, closed = math.tau / per_turn, sector == per_turn
        columns = sector if closed else sector + 1
        around = [(math.cos(step * j), math.sin(step * j)) for j in range(columns)]
        points = [[g.add_point(*world(radius * c, radius * s, bay * i)) for c, s in around] for i in range(bays + 1)]
        self.rings = rings = [[g.add_curve(row[j], row[(j + 1) % columns], EllipticArc(world(0, 0, bay * i), world(radius, 0, 0), world(0, radius, 0), step * j, step))
                               for j in range(sector)] for i, row in enumerate(points)]
        self.lines = lines = [[g.add_line(points[i][j], points[i + 1][j]) for i in range(bays)] for j in range(columns)]
        part, self.faces = g.add_part(name="Leg"), []
        for i in range(bays):
            for j in range(sector):
                loop = [OrientedEdge(rings[i][j], True), OrientedEdge(lines[(j + 1) % columns][i], True), OrientedEdge(rings[i + 1][j], False),
                        OrientedEdge(lines[j][i], False)]
                base = (0, 0, bays * bay + 1.) if down else (0, 0, -1.)
                if down:
                    loop = [OrientedEdge(item.edge, not item.forward) for item in reversed(loop)]
                surface = Cylinder(world(*base), world(0, 0, 1), world(1, 0, 0), radius, (-1 if down else 1) * (bays * bay + 2.),
                                   start_angle=step * j + math.radians(seam), sweep_angle=math.tau)
                self.faces.append(g.add_face_from_loop(tuple(loop), (0, 1, 2, 3), surface=surface))
        g.add_sheet(self.faces, part_id=part, name="Skin")
        project.face_sections = dict.fromkeys(self.faces, "P")
        for j in webs:                      # thin flat plates outside, instead of a stiffener
            inside = [g.add_point(*world((radius + .2) * around[j][0], (radius + .2) * around[j][1], bay * i)) for i in range(bays + 1)]
            for i in range(bays):
                face = g.add_plate((points[i][j], points[i + 1][j], inside[i + 1], inside[i]))
                project.face_sections[face] = "web"
        if tangent:                         # a flat plate that goes on from the first line
            beside = [g.add_point(*world(radius, -.5, bay * i)) for i in range(bays + 1)]
            project.face_sections[g.add_plate((points[0][0], points[1][0], beside[1], beside[0]))] = "P"
            behind = [g.add_point(*world(radius + .2, -.5, bay * i)) for i in range(2)]
            project.face_sections[g.add_plate((beside[0], beside[1], behind[1], behind[0]))] = "P"
        if chord:                           # a flat plate inside, between two lines
            project.face_sections[g.add_plate((points[0][chord[0]], points[1][chord[0]], points[1][chord[1]], points[0][chord[1]]))] = "P"
        if webs:
            project.plate_sections["web"] = replace(project.plate_sections["P"], name="web", thickness=.001)
            lines = []
        if lines or girder:
            g.add_members([[OrientedEdge(edge, True) for edge in row] for row in (*lines, *(rings if girder else ()))], part_id=part)
        for name, item, rows in (("stiffener", stiffener, lines), *([("girder", girder, rings)] if girder else ())):
            section = BeamSection(name, material=project.plate_sections["P"].material, profile=item[0], **item[1])
            project.beam_sections[name] = replace(section, eccentricity=0. if free or flush else .5 * thickness + section.centroid_from_attachment()[1])
            project.edge_sections.update({edge: name for row in rows for edge in row})
        if hinged:                          # both ends keep their place across the axis and can turn
            for i, row in enumerate((rings[0], rings[-1])):
                for edge in row:
                    project.supports.append(Support(f"end {edge}", EntityRef("edge", edge), {"ux": 0., "uy": 0.} | ({} if i else {"uz": 0.})))
        elif free:                            # the lower end is held along the axis only, and two points of it against turning and moving
            for edge in rings[0]:
                project.supports.append(Support(f"end {edge}", EntityRef("edge", edge), {"uz": 0.}))
            for j, names in ((0, ("uy",)), (columns // 4, ("ux",)), (columns // 2, ("uy",))):
                project.supports.append(Support(f"point {j}", EntityRef("vertex", points[0][j]), dict.fromkeys(names, 0.)))
        else:
            for edge in rings[0]:
                project.supports.append(fixed(EntityRef("edge", edge), name=f"fixed {edge}"))
        project.set_element_order(order)
        self.mesh = project.generate_mesh(target_size=size)
        self.found = self.mesh._anyfem_panels
        assert not self.found.problem, self.found.problem
        self.frames = panel_frames(project, self.found)

    def outside(self, pressure, faces=None):
        """A pressure from outside on the plates, whichever way their normals point."""
        g, made = self.project.geometry, []
        for number, face in enumerate(self.faces):
            if faces is None or number in faces:
                point, normal = (np.asarray(item, dtype=float) for item in (g.evaluate_face_many(face, [[.5, .5]])[0], g.face_normal(face, .5, .5)))
                axis = self.at[:, 2]
                made.append(Pressure(EntityRef("face", face), -pressure * float(np.sign(normal @ (point - point @ axis * axis)))))
        return made

    def solve(self, *cases):
        self.project.load_cases = {case.name: case for case in cases}
        solution = solve_linear_static_many(self.project, mesh=self.mesh, load_cases=[case.name for case in cases], load_tolerance=None)
        self.operator = MembraneOperator(solution.built, self.found, self.frames)
        self.shapes = solution.shapes
        return solution_loads(self.operator, self.found, self.frames, solution.shapes, self.mesh)

    def squeeze(self, force):
        """A force along the axis on the whole upper edge, N/m."""
        down = self.at @ np.array([0., 0., -force])
        return [LineLoad(EntityRef("edge", edge), tuple(down.tolist())) for edge in self.rings[-1]]

    def level(self, number):
        """Height of the middle of a panel, and its angle."""
        cylinder = self.found.panels[number].cylinder
        place = self.at.T @ (np.array(cylinder.centre) + np.array(cylinder.outward))
        return float(place[2]), math.atan2(place[1], place[0]) % math.tau

    def over_places(self, loads):
        """Everything known of the loads, panel by panel from the lower end and round the axis, whatever the numbers of the panels are."""
        turned = np.array([np.sign(frame.along @ self.at[:, 2]) for frame in self.frames])[:, None]          # which way along the axis is not given
        order = sorted(range(len(self.frames)), key=lambda number: tuple(round(value, 6) for value in self.level(number)))
        return np.concatenate([loads.along[order], loads.across[order], loads.shear[order], loads.pressure[order], loads.beyond[order],
                               *(loads.slopes * turned)[:, :, order].reshape(8, len(order), -1)])

    def check(self, loads, **options):
        return check_panels(self.project, self.found, self.frames, loads, **options)


@cache
def long_cylinder(order, size=.27, **options):
    """Outside pressure, and a force along the axis, on a cylinder that can move in and out at both ends."""
    leg = Leg(order=order, size=size, free=True, **dict(options))
    return leg, leg.solve(LoadCase("pressure", pressures=leg.outside(P)), LoadCase("force", line_loads=leg.squeeze(F)))


@pytest.mark.parametrize("order, size", [("linear", .27), ("quadratic", .27), ("linear", .6), ("quadratic", .6)])
def test_a_long_cylinder_has_the_ring_stress_and_the_stress_along_it(order, size):
    """Two rows of elements between the stiffeners, and one."""
    leg, loads = long_cylinder(order, size)
    assert len(leg.frames) == TURN and not any(leg.found.reasons) and not any(loads.reasons) and not loads.case_reasons
    assert bool(loads.one_row) == (size > .5)
    steel = TURN * .001 * .02 / (math.tau * R * T)                          # the stiffeners take their part
    assert loads.across[:, 0] == pytest.approx(P * R / T / 1e6, rel=.01) and loads.along[:, 1] == pytest.approx(F / T / (1 + steel) / 1e6, rel=.002)
    assert loads.across[:, 1] == pytest.approx(0, abs=.05) and loads.along[:, 0] == pytest.approx(0, abs=.05)
    assert loads.shear == pytest.approx(0, abs=.05) and np.nanmax(np.abs(loads.slopes)) < .1
    assert loads.pressure[:, 0] == pytest.approx(P / 1e6, rel=1e-12) and not loads.pressure[:, 1].any()           # positive towards the axis
    # What the ring force leaves of the pressure
    left = P - loads.across[:, 0] * 1e6 * T / R
    assert np.abs(left).max() < .01 * P


VARIANTS = {"stored from the top": dict(down=True), "begins elsewhere": dict(seam=-200.), "over the seam of the angle": dict(turn="half a panel"),
            "tilted": dict(turn="tilted"), "tilted, stored from the top": dict(turn="tilted", down=True)}


@pytest.mark.parametrize("order", ["linear", "quadratic"])
@pytest.mark.parametrize("name", VARIANTS)
def test_it_does_not_matter_how_the_cylinder_is_stored(order, name):
    """Fixed at the lower end, and with pressure on some plates only, so that every stress is there and varies."""
    half = math.pi / TURN
    turns = {"half a panel": np.array([[math.cos(half), -math.sin(half), 0.], [math.sin(half), math.cos(half), 0.], [0., 0., 1.]]), "tilted": TILTED}
    options = dict(VARIANTS[name])
    options["turn"] = turns.get(options.get("turn"))
    one, other = (uneven(Leg(order=order, flush=True, **given)) for given in ({}, options))
    assert other == pytest.approx(one, abs=1e-9 * np.abs(one).max())


def uneven(leg):
    some = {0, 1, 5}
    loads = leg.solve(LoadCase("some", pressures=leg.outside(P, some), line_loads=leg.squeeze(F)[:7]))
    assert not any(loads.reasons) and not loads.case_reasons
    found = leg.over_places(loads)
    assert np.abs(found).max() > 20
    return found


HEAVY = "Flatbar", dict(flange_width=.014, flange_thickness=.15)


def hinged_span(shear):
    """Mean plate stress of a hinged span from its bending, MPa: a beam on the ring stiffness E t s / R^2 of the smeared skin, in a series."""
    n, (height, thick), length, turn = np.arange(1, 2000, 2), (.15, .014), 1.5, 48
    elastic, spacing = 210e9, math.tau * R / turn
    web, skin = height * thick, spacing * T
    axis = web * (height + T) / 2 / (web + skin)
    inertia = thick * height ** 3 / 12 + web * ((height + T) / 2 - axis) ** 2 + skin * axis ** 2 + spacing * T ** 3 / 12
    wave, ring = n * math.pi / length, elastic * T * spacing / R ** 2
    soft = elastic * inertia * wave ** 2 / (elastic / 2 * web * 5 / 6) if shear else 0.       # Poisson's ratio is zero
    moment = elastic * inertia * wave ** 2 * (4 * P * spacing / math.pi / n) / (elastic * inertia * wave ** 4 + ring * (1 + soft))
    return float((axis / inertia * moment * 2 / (n * math.pi)).sum() / 1e6)


@pytest.mark.parametrize("order, rows, near", [("linear", 1, .045), ("linear", 2, .03), ("quadratic", 1, .03)])
def test_the_bending_of_a_span_is_that_of_a_beam_on_the_ring_stiffness_of_the_skin(order, rows, near):
    for inside in (True, False):                # the stiffeners stand where the normals of the plates point
        leg = Leg(order=order, size=math.tau * R / 48 / rows, down=inside, hinged=True, poisson=0., stiffener=HEAVY, per_turn=48, sector=48)
        before = leg.solve(LoadCase("pressure", pressures=leg.outside(P)))
        whole = without_own_bending(leg.operator, leg.found, leg.frames, leg.shapes, before, leg.mesh)
        sign = 1 if inside else -1
        assert whole.own.mean[:, 0] == pytest.approx(sign * hinged_span(True), rel=near)
        assert before.along[:, 0] == pytest.approx(whole.own.mean[:, 0], rel=.02)               # no force along the axis, so all of it is bending
        after, taken, _change, left = own_bending_taken_out(whole)
        assert np.array_equal(after.across, before.across) and np.array_equal(after.pressure, before.pressure)          # the ring stress stays
        if inside:                              # compression: it stays
            assert np.array_equal(after.along, before.along) and not taken.any() and (left > 1).all()
        else:                                   # tension: it does not count
            assert after.along[:, 0] == pytest.approx(0, abs=.05) and np.array_equal(taken, before.along - after.along)


def test_tension_from_the_bending_never_hides_compression():
    """Also where it is at one end of the span only."""
    from anyfem.panel_buckling import OwnBending, PanelLoads
    mean, change = np.array([[2., -2., 1., -1., 0., 3.]]), np.array([[1., 1., 6., -6., 4., 2.]])
    nothing = np.zeros_like(mean)
    corners = np.array([[mean - change / 2, mean + change / 2]] * 2)
    own = OwnBending(mean, np.stack([change, nothing]), np.array([False]), np.array([0.]), {}, np.array([True]), corners[None])
    slopes = np.zeros((4, 2, *mean.shape))
    after = own_bending_taken_out(PanelLoads(nothing, nothing, nothing, nothing, slopes, ((),), own=own))[0]
    for place in np.linspace(-.5, .5, 11):
        rest = mean + change * place            # of the bending there
        assert (after.along + after.slopes[0, 0] * place >= np.maximum(-rest, 0) - 1e-12).all()
    assert after.along[0, 0] == 0 and after.along[0, 1] == 2 and not after.slopes[0, 0, 0, 0]


def test_bending_of_one_stiffener_never_hides_tension_from_that_of_the_other():
    from anyfem.panel_buckling import OwnBending, PanelLoads
    corners = np.random.default_rng(3).uniform(-100, 100, (2, 2, 1, 400))           # first and last side, start and end
    corners[:, :, 0, 0] = [[-100, -100], [100, 100]]
    mean, nothing = corners.mean(axis=(0, 1)), np.zeros((1, 400))
    own = OwnBending(mean, np.zeros((2, 1, 400)), np.array([False]), np.array([0.]), {}, np.array([True]), corners[None])
    loads = PanelLoads(nothing, nothing, nothing, nothing, np.zeros((4, 2, 1, 400)), ((),), own=own)
    after, _taken, _change, left = own_bending_taken_out(loads)
    for side in (0, 1):
        for end in (0, 1):
            put_back = after.along + after.slopes[0, 0] * (end - .5) + after.slopes[0, 1] * (side - .5)
            assert (put_back >= np.maximum(-corners[side, end], 0) - 1e-9).all()
    assert (after.along[0, 0], *after.slopes[0, :, 0, 0]) == pytest.approx((50, 0, -100)) and left[0, 0] == 100
    alone = own_bending_taken_out(loads, variation=False)[0]
    assert alone.along[0, 0] == pytest.approx(50)
    twice = combined(loads, [[2.] + [0.] * 399])
    assert own_bending_taken_out(twice)[0].along[0, 0] == pytest.approx(100)


def test_the_bending_is_measured_at_each_stiffener():
    """Pressure on the panels of one half only: the stiffeners beside its edge do not bend alike."""
    leg = Leg(order="linear", size=math.tau * R / 48 / 2, hinged=True, poisson=0., stiffener=HEAVY, per_turn=48, sector=48)
    before = leg.solve(LoadCase("half", pressures=leg.outside(P, set(range(24)))))
    own = without_own_bending(leg.operator, leg.found, leg.frames, leg.shapes, before, leg.mesh).own
    for number, frame in enumerate(leg.frames):
        angle = lambda point: round(math.atan2(*(leg.at.T @ point)[1::-1]) % math.tau / (math.tau / 48)) % 48          # noqa: E731
        for side in (0, 1):
            at = angle(frame.rolled(frame.origin + side * frame.width * frame.across))
            other = next(item for item, near in enumerate(leg.frames) if item != number and at in (
                angle(near.rolled(near.origin)), angle(near.rolled(near.origin + near.width * near.across))))
            there = 0 if angle(leg.frames[other].rolled(leg.frames[other].origin)) == at else 1
            assert own.corners[:2, side, :, number, 0] == pytest.approx(own.corners[:2, there, :, other, 0], abs=1e-9)           # of the same stiffener
            assert own.corners[2, side, :, number, 0] == pytest.approx(own.corners[2, there, :, other, 0], abs=.01)                # with the ring force of its own panel
    assert np.abs(own.corners[:, 1] - own.corners[:, 0]).max() > .3 * np.abs(own.corners).max()


def test_shear_of_the_web_does_not_hide_tension_at_an_end():
    """A beam with any bending at its ends and an even or uneven load, solved by hand: the estimates hold the linear part of its stress."""
    from anyfem.panel_own_bending import _end_stresses
    random, x = np.random.default_rng(5), np.linspace(0, 1, 4001)
    elastic, inertia = 2.1e5, 1.2e-4
    for number in range(200):
        length, axis, soft = random.uniform(1, 6), random.choice([-1, 1]) * .03, random.uniform(.01, 1)
        start, end, load, change = random.uniform(-1, 1, 4) * (5e-4, 5e-4, .05, .05 * (number % 2))
        # t' with  E I t''' = -load  and the given ends; then t, and w' = E I t'' / (G A) - t
        part = lambda at: -(load * at ** 2 / 2 + change * (at ** 3 / 6 - at ** 2 / 4)) * length ** 2 / elastic / inertia        # noqa: E731
        bend = start + (end - start - part(1.)) * x + part(x)
        total = lambda value: np.concatenate([[0.], np.cumsum((value[1:] + value[:-1]) / 2) * (x[1] - x[0]) * length])           # noqa: E731
        turned = random.uniform(-1e-3, 1e-3) + total(bend)
        moved = -total(turned) + soft * length ** 2 / 12 * (bend - bend[0])
        made = _end_stresses([turned[:1], turned[-1:]], [moved[:1], moved[-1:]], length, elastic, axis, inertia, soft, np.array([change]))[:, :, 0]
        slope, mean = np.polyfit(x - .5, bend * elastic * axis, 1)
        ends, near = (mean - slope / 2, mean + slope / 2), 1e-3 * np.abs(bend * elastic * axis).max()               # of the sums by steps
        assert made[2] == pytest.approx(ends, abs=near)
        assert (made.min(axis=0) <= np.add(ends, near)).all()


def test_girders_that_move_apart_make_the_load_uneven():
    """One ring moves in more than the other, under an even pressure: the ring force changes along the span, and the web takes shear."""
    from anyfem.panel_own_bending import _end_stresses
    elastic, length, axis, inertia, thick, radius, spacing = 2.1e5, 2., .0315, 1.19e-4, .022, 6., math.tau * 6 / 48
    stiff, shear, ring = elastic * inertia, elastic / 2.6 * 5 / 6 * .3 * .014, elastic * thick * spacing / radius ** 2
    soft, x = 12 * stiff / shear / length ** 2, np.linspace(0, length, 2001)
    # With t the turning and V the shear force:  w' = V/GA - t,  E I t'' = V,  V' = k w - p s
    system = np.array([[0, -1, 0, 1 / shear], [0, 0, 1, 0], [0, 0, 0, 1 / stiff], [ring, 0, 0, 0]])              # w, t, t', V
    value, vector = np.linalg.eig(system)
    modes = np.array([(vector * np.exp(value * (at - length / 2))) for at in x])
    for start, end, pressure in ((0., .006, .05), (.006, 0., .05), (.002, .006, .14)):
        rest = np.array([pressure * spacing / ring, 0, 0, 0])
        for hinged in (True, False):
            row = 2 if hinged else 1                            # without a moment, or without turning
            part = np.linalg.solve(np.array([modes[0, 0], modes[-1, 0], modes[0, row], modes[-1, row]]), np.array([start, end, 0, 0]) - [rest[0], rest[0], 0, 0])
            w, t, bend, _force = (modes @ part).real.T + rest[:, None]
            slope, mean = np.polyfit(x / length - .5, bend * elastic * axis, 1)
            ends = mean - slope / 2, mean + slope / 2
            uneven = -ring * np.polyfit(x / length - .5, w, 1)[0]                   # of the force round the cylinder
            made = _end_stresses([t[:1], t[-1:]], [w[:1], w[-1:]], length, elastic, axis, inertia, soft, np.array([uneven]))[:, :, 0]
            near = .01 * np.abs(bend * elastic * axis).max()
            assert made[2] == pytest.approx(ends, abs=near) and (made.min(axis=0) <= np.add(ends, near)).all()


def test_a_panel_without_elements_refuses_only_itself():
    leg = Leg(order="linear", size=.6, hinged=True, stiffener=HEAVY)
    loads = leg.solve(LoadCase("pressure", pressures=leg.outside(P)))
    found = replace(leg.found, elements=((), *leg.found.elements[1:]), reasons=("a panel without elements", *leg.found.reasons[1:]))
    made = without_own_bending(MembraneOperator(leg.shapes[0].built, found, leg.frames), found, leg.frames, leg.shapes,
                               solution_loads(MembraneOperator(leg.shapes[0].built, found, leg.frames), found, leg.frames, leg.shapes, leg.mesh), leg.mesh)
    results = check_panels(leg.project, found, leg.frames, made)
    assert results[0][0].use is None and "a panel without elements" in results[0][0].reasons and loads.along.shape == made.along.shape
    whole = without_own_bending(leg.operator, leg.found, leg.frames, leg.shapes, loads, leg.mesh)
    assert np.array_equal(made.own.corners[..., 1:, :], whole.own.corners[..., 1:, :]) and np.abs(made.own.mean[1:]).min() > 1


def test_a_flat_plate_inside_is_something_that_stands_on_the_plate():
    """With one element between two lines of the cylinder all its nodes are on it."""
    for chord, wrong in ((None, 0), ((1, 3), 4)):                # the panels on both sides of the two lines
        leg = Leg(order="linear", size=1.5, stiffener=HEAVY, sector=6, bay=3., chord=chord)
        leg.solve(LoadCase("force", line_loads=leg.squeeze(F)))
        found = [leg.operator.reasons.get(number) for number in curved(leg)]
        assert found.count("something that stands on the plate between its sides") == wrong and found.count(None) == 6 - wrong


def test_a_flat_plate_between_two_lines_of_the_cylinder_is_not_on_it():
    from anyfem.panel_buckling import _Beside
    leg, _loads = long_cylinder("linear", .6)
    first = min(range(TURN), key=lambda number: leg.level(number)[1])
    face, own = leg.found.panels[first].cells[0][0], leg.found.elements[first]
    near = next(number for number in range(TURN) if number != first and set(leg.mesh.quads[own[0]]) & {node for name in leg.found.elements[number] for node in leg.mesh.quads[name]})
    other = leg.project.geometry.faces[leg.found.panels[near].cells[0][0]]
    from types import SimpleNamespace
    from anygeometry.surfaces import Plane
    faces = dict(leg.project.geometry.faces.items())
    faces[other.id] = SimpleNamespace(surface=Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)))
    flat = SimpleNamespace(geometry=SimpleNamespace(faces=faces))
    assert face != other.id
    # On another cylinder, and on the same one stored in another way
    kept = other.surface
    for surface, sides in ((Cylinder((R / 2, 0., 0.), (0., 0., 1.), (1., 0., 0.), R / 2, 1.), 1), (Cylinder(tuple(kept.origin), tuple(kept.axis), (1., 0., 0.), R * (1 + 1e-5), 1.), 1),
                           (Cylinder((0., 0., 9.), (0., 0., -1.), (0., 1., 0.), R, 20.), 0)):
        faces[other.id] = SimpleNamespace(surface=surface)
        assert _Beside(leg.mesh, flat).ending(own, leg.frames[first])[1] == sides
    # On one that is flat there, but not stored as a plane, and past an arc whose chord it shares
    faces[other.id] = SimpleNamespace(surface=object())
    assert _Beside(leg.mesh, flat).ending(own, leg.frames[first])[1] == 1
    beside, corners = _Beside(leg.mesh), [leg.mesh.nodes[node] for node in leg.mesh.quads[own[0]]]
    middle, normal = np.mean(corners, axis=0), leg.frames[first].cylinder.turned_back(leg.frames[first].normal, np.mean(corners, axis=0))
    flat_one = SimpleNamespace(cylinder=object())
    beside.place = lambda _name, _frame: None
    curved_one = _Beside(leg.mesh, leg.project)
    curved_one.place = beside.place
    assert not curved_one._follows(own[0], flat_one, normal, middle - leg.at[:, 2], leg.at[:, 2], True)          # its chord only looks tangent
    assert [beside._follows(own[0], flat_one, normal, middle - leg.at[:, 2], leg.at[:, 2], straight) for straight in (True, False)] == [True, False]
    faces[other.id] = SimpleNamespace(surface=Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)))
    assert _Beside(leg.mesh, leg.project).ending(own, leg.frames[first])[1] == 0 and _Beside(leg.mesh, flat).ending(own, leg.frames[first])[1] == 1


def test_the_elements_must_fill_the_panel():
    leg, _loads = long_cylinder("quadratic")
    panel, own, other = leg.found.panels[3], leg.found.elements[3], leg.found.elements[4]
    assert _differs(panel, own, leg.mesh) == ""
    assert "another area" in _differs(panel, own[1:], leg.mesh)
    assert "another area" in _differs(panel, (*own, other[0]), leg.mesh)
    assert "another place" in _differs(panel, other, leg.mesh)
    assert _differs(panel, (*own[1:], other[0]), leg.mesh)              # the right number, one of them of another panel
    assert _differs(panel, (*own[1:], own[1]), leg.mesh)                # one is there twice
    # ANYgeometry allows a little skew; the nodes lie on the sides as they are
    cylinder = panel.cylinder
    top = max(np.dot(side.start, cylinder.axis) for side in panel.sides)
    def skewed(point):
        flat = cylinder.unrolled(np.array(point, dtype=float))
        share = (flat @ cylinder.axis - top) / cylinder.length + 1
        return tuple(cylinder.rolled(flat + 3e-7 * share * np.cross(cylinder.axis, cylinder.outward)).tolist())
    from types import SimpleNamespace
    moved = SimpleNamespace(nodes={node: skewed(place) for node, place in leg.mesh.nodes.items()}, quads=leg.mesh.quads, tris=leg.mesh.tris)
    leaning = replace(panel, sides=tuple(replace(side, start=skewed(side.start), end=skewed(side.end)) for side in panel.sides))
    assert _differs(leaning, own, moved) == "" and _differs(panel, own, moved)
    wrong = replace(leg.found, reasons=("elements that leave a gap", *leg.found.reasons[1:]))
    made = solution_loads(MembraneOperator(leg.shapes[0].built, wrong, leg.frames), wrong, leg.frames, leg.shapes, leg.mesh)
    assert check_panels(leg.project, wrong, leg.frames, made)[0][0].reasons == ("elements that leave a gap",)


@cache
def plain(order="linear"):
    """A part of a cylinder without stiffeners: a flat plate stands on every line along it, and another goes on from its first line."""
    leg = Leg(order=order, size=.27, webs=tuple(range(5)), sector=4, tangent=True)
    return leg, leg.solve(LoadCase("both ways", pressures=leg.outside(P), line_loads=leg.squeeze(F)), LoadCase("more", line_loads=leg.squeeze(8 * F)),
                          LoadCase("along", line_loads=leg.squeeze(F)))


def curved(leg):
    return sorted((number for number, frame in enumerate(leg.frames) if frame is not None and frame.cylinder is not None), key=lambda number: leg.level(number)[1])


def by_hand(leg, loads, number, case, method=None):
    """The mean stresses and the applied pressure, given to ANYbuckling without the code of this check."""
    from anybuckling import panels
    given = {name: (float(value[number, case]) * 1e6, *(float(change) * 1e6 for change in loads.slopes[at, :, number, case])) for at, (name, value) in
             enumerate((("sigma_x", loads.along), ("sigma_y", loads.across), ("tau_xy", loads.shear), ("pressure", loads.pressure)))}
    panel = panels.Panel(length=BAY, width=math.tau * R / TURN, thickness=T, ends=("free", "free"), sides=("plate", "plate"), E=210e9, nu=.3, fy=345e6,          # S355, 20 mm
                         cylinder=panels.Cylinder(R, "front"))
    result, = panels.check_panel(panel, [panels.PanelLoad(**given, pressure_spread=float(loads.beyond[number, case]) * 1e6)], gamma_M=1.15)
    return result


def test_a_curved_plate_without_stiffeners_is_checked_with_its_notes_and_warnings():
    leg, loads = plain()
    numbers, results = curved(leg), leg.check(loads)
    assert len(numbers) == 4 and not any(loads.reasons[number] for number in numbers)
    for number in numbers:
        both, more, along = results[number]
        assert more.use > 1 > along.use > 0
        for result in results[number]:
            hand = by_hand(leg, loads, number, result.case)
            assert result.use == pytest.approx(hand.uf, rel=1e-12) and result.information == pytest.approx(hand.information, rel=1e-12) and len(hand.information) == 1
            assert result.inputs["radius"] == pytest.approx(R) and any("not checked: the shell as a whole" in note for note in result.notes)
            assert any("checked as a flat one" in note for note in result.notes) and not any("RP-C202" in text for text in result.warnings)
            assert [text for text in result.warnings if "too optimistic" in text] == [text for text in hand.warnings if "too optimistic" in text]
        high, = leg.check(combined(loads, [[40., 0., 0.]]))[number]
        assert high.use > 1 and all(any("too optimistic" in text for text in result.warnings) for result in (both, high))           # above 1 too
    slopes = loads.slopes.copy()
    slopes[1] = 0
    one_way = leg.check(replace(loads, across=0 * loads.across, slopes=slopes))
    assert not any("too optimistic" in text for number in numbers for text in one_way[number][2].warnings)


def test_it_is_said_where_the_plate_does_not_go_on():
    leg, loads = plain()
    first, second, _third, last = curved(leg)
    assert [loads.ending[number] for number in (first, second, last)] == [(2, 0), (2, 0), (2, 1)]           # a flat plate goes on from the first
    results = leg.check(combined(loads, [[1., 0., 0.], [0., 1., 0.]]))
    for number, where in ((first, "both of its ends:"), (last, "both of its ends and one of its straight sides:")):
        assert all(any(f"does not go on in the same direction past {where}" in text for text in result.warnings) for result in results[number])      # above 1 too
    unknown = leg.check(replace(loads, ending=None))[first][0]
    assert any("it is not known whether the plate goes on" in text for text in unknown.warnings)


def test_a_plate_that_turns_back_over_the_panel_does_not_go_on():
    leg, loads = plain()
    first = curved(leg)[0]
    from anyfem.panel_buckling import _Beside
    from copy import copy
    frame, mesh = leg.frames[first], copy(leg.mesh)
    flat = {name for name, nodes in mesh.quads.items() if all(abs(mesh.nodes[node][0] - R) < 1e-9 for node in nodes)}
    assert flat and loads.ending[first] == (2, 0)
    mesh.nodes = {node: (place[0], abs(place[1]), place[2]) if abs(place[0] - R) < 1e-9 else place for node, place in mesh.nodes.items()}
    assert _Beside(mesh).ending(leg.found.elements[first], frame) == (2, 1)


def test_a_stiffener_goes_on_into_a_bay_that_is_no_panel():
    """As one with an opening: its plates have no cylinder of their own among the panels, but lie on it."""
    leg = Leg(order="linear", size=.6, stiffener=HEAVY, bays=2, girder=("T-bar", dict(web_height=.4, web_thickness=.01, flange_width=.1, flange_thickness=.01)), per_turn=40, sector=5)
    low = [number for number in curved(leg) if leg.level(number)[0] < BAY]
    found = replace(leg.found, panels=tuple(panel if number in low else replace(panel, cylinder=None, shape="curved plate", refused=("an opening",))
                                            for number, panel in enumerate(leg.found.panels)))
    edges, _reasons = panel_edges(leg.project, found, [frame if number in low else None for number, frame in enumerate(leg.frames)])
    assert all(item.continues == (False, True) for number in low[1:-1] for item in edges[number][1])


def test_webs_that_lean_a_little_each_way_go_on(monkeypatch):
    leg = Leg(order="linear", size=.6, stiffener=HEAVY, bays=2, girder=("T-bar", dict(web_height=.4, web_thickness=.01, flange_width=.1, flange_thickness=.01)), per_turn=40, sector=5)
    as_it_is, upper = leg.project.beam_section_frame, {row[1] for row in leg.lines}

    def leaning(_self, edge, **options):
        axis, sideways, up = as_it_is(edge, **options)
        lean = math.radians(3 if edge in upper else -3)
        return axis, math.cos(lean) * sideways - math.sin(lean) * up, math.cos(lean) * up + math.sin(lean) * sideways
    monkeypatch.setattr(type(leg.project), "beam_section_frame", leaning)
    edges, _reasons = panel_edges(leg.project, leg.found, leg.frames)
    number = curved(leg)[2]
    assert sum(any(item.continues) for item in edges[number][1]) == 2


@pytest.mark.parametrize("turned", [False, True])           # the stiffeners stand where the normals of the plates point
def test_a_stiffener_on_the_other_side_of_the_plate_does_not_go_on(turned, monkeypatch):
    girder = "T-bar", dict(web_height=.4, web_thickness=.01, flange_width=.1, flange_thickness=.01)
    leg = Leg(order="linear", size=.6, stiffener=HEAVY, bays=2, girder=girder, per_turn=40, sector=5)
    if turned:
        as_it_is, upper = leg.project.beam_section_frame, {row[1] for row in leg.lines}
        monkeypatch.setattr(type(leg.project), "beam_section_frame", lambda _self, edge, **options: tuple(
            item * (-1 if at and edge in upper else 1) for at, item in enumerate(as_it_is(edge, **options))))
    edges, _reasons = panel_edges(leg.project, leg.found, leg.frames)
    for number in curved(leg)[2:3] + curved(leg)[7:8]:
        low = leg.level(number)[0] < BAY
        assert all(item.continues == ((False, not turned) if low else (not turned, False)) for item in edges[number][1])


def test_pressure_is_read_on_the_cylinder_and_not_on_the_chords():
    leg, _loads = long_cylinder("quadratic", .6)
    cylinder = leg.found.panels[2].cylinder
    points = np.random.default_rng(1).uniform(-.1, .1, (20, 3)) + cylinder.centre + 1.97 * np.array(cylinder.outward)
    moved = cylinder.surface(points)
    offset = moved - cylinder.centre
    assert np.linalg.norm(offset - np.outer(offset @ cylinder.axis, cylinder.axis), axis=1) == pytest.approx(R, abs=1e-12)
    assert np.cross(points - cylinder.centre, offset) @ cylinder.axis == pytest.approx(0, abs=1e-12)
    assert (moved - points) @ cylinder.axis == pytest.approx(0, abs=1e-12)


def test_one_row_reads_a_pressure_on_the_cylinder():
    """It would be 1 % lower on the chords of the elements."""
    leg, _loads = long_cylinder("quadratic", .6)
    project = leg.project
    project.wet_surfaces[:] = [WetSurface(EntityRef("face", face), name=f"{face}", fluid_side="away_from_point", interior_point=(0., 0., .7)) for face in leg.faces]
    loads = leg.solve(LoadCase("outside", wet_pressures=[WetPressure(expression=f"{P / R ** 2}*(x*x + y*y)")]))
    assert loads.one_row and not any(loads.reasons) and not loads.case_reasons
    assert loads.pressure == pytest.approx(P / 1e6, rel=1e-9) and np.abs(loads.slopes[3]).max() < 1e-9 and loads.beyond.max() < 1e-9


def test_a_panel_that_is_wider_than_long_is_not_turned_and_is_refused():
    leg = Leg(order="linear", size=.2, webs=tuple(range(3)), sector=2, bay=.4)
    loads, numbers = leg.solve(LoadCase("force", line_loads=leg.squeeze(F))), curved(leg)
    assert len(numbers) == 2
    for number in numbers:
        panel, result = leg.found.panels[number], leg.check(loads)[number][0]
        assert (panel.length, panel.width) == pytest.approx((.4, math.tau * R / TURN)) and result.use is None and result.reasons


def test_a_flat_panel_beside_a_curved_one_is_checked_as_flat():
    leg, loads = plain()
    flat = [number for number, panel in enumerate(leg.found.panels) if panel.status == "ready" and panel.cylinder is None]
    assert len(flat) == 1 and not loads.reasons[flat[0]] and flat[0] not in loads.ending
    for result in leg.check(loads)[flat[0]][::2]:
        assert result.use is not None and not result.information and "radius" not in result.inputs and not any("curved" in text for text in result.notes + result.warnings)


def test_in_the_middle_of_a_leg_the_plate_goes_on_on_all_sides():
    from anyfem.application.leg_example import LegDimensions, tripod_leg_section
    from anyfem.panel_buckling import _Beside
    project = tripod_leg_section(LegDimensions(bays=3, stiffeners_per_turn=8, target_size=1.))
    mesh = project.generate_mesh()
    found, beside = mesh._anyfem_panels, _Beside(mesh)
    frames = panel_frames(project, found)
    ends = {(round(panel.cylinder.centre[2]), beside.ending(own, frame)) for panel, own, frame in zip(found.panels, found.elements, frames)}
    assert ends == {(-14, (1, 0)), (-10, (0, 0)), (-6, (1, 0))}


def test_the_sides_of_a_stiffened_panel():
    """Stiffeners outside and inside; each panel is a plate of its own."""
    for inside in (True, False):
        leg = Leg(order="linear", size=.6, down=inside, stiffener=HEAVY, bays=2, girder=("T-bar", dict(web_height=.4, web_thickness=.01, flange_width=.1, flange_thickness=.01)),
                  per_turn=40, sector=5)
        edges, reasons = panel_edges(leg.project, leg.found, leg.frames)
        assert len(curved(leg)) == 10 and not any(reasons[number] for number in curved(leg)[2:8]) and (leg.found.panels[0].cells[0][0] != leg.found.panels[1].cells[0][0])
        for number in curved(leg)[2:8]:         # not the outer ones, with a side that is free
            ends, sides = edges[number]
            assert set(ends) == {"girder"} and all(type(item) is PanelStiffener and item.front is inside for item in sides)
            assert all(item.other_width == pytest.approx(math.tau * R / 40) for item in sides)
            on = (False, True) if leg.level(number)[0] < BAY else (True, False)               # into the other bay, on a plate of its own
            assert all(item.continues == on for item in sides)


def test_weight_along_the_axis_is_taken_and_weight_across_it_refused():
    from types import SimpleNamespace
    from anyfem.panel_buckling import _other_loads
    leg, _loads = long_cylinder("linear")
    case = lambda *gravity: SimpleNamespace(nodal_loads={}, pressure_loads={}, gravity=np.array(gravity))         # noqa: E731
    assert not _other_loads(leg.found, leg.frames, [case(0., 0., -9.81)], leg.mesh)
    assert len(_other_loads(leg.found, leg.frames, [case(0., 9.81, 0.)], leg.mesh)) == len(leg.frames)


def test_a_force_on_a_node_counts_in_the_directions_of_the_cylinder_there():
    from types import SimpleNamespace
    from anyfem.panel_buckling import _inside, _other_loads
    leg, _loads = long_cylinder("linear")
    number = 5
    node = next(node for name in leg.found.elements[number] for node in leg.mesh.quads[name] if _inside(leg.frames[number], leg.mesh.nodes[node]))
    x, y, _z = leg.mesh.nodes[node]
    inwards, round_ = -np.array([x, y, 0.]) / R, np.array([-y, x, 0.]) / R
    wrong = lambda force: set(_other_loads(leg.found, leg.frames, [SimpleNamespace(nodal_loads={node: force}, pressure_loads={})], leg.mesh))        # noqa: E731
    assert wrong(inwards) == {(number, 0)} and not wrong(round_) and not wrong(np.array([0., 0., 1.])) and wrong(round_ + 1e-3 * inwards) == {(number, 0)}


def test_an_older_anybuckling_says_what_is_missing(monkeypatch):
    from anybuckling import panels
    leg, loads = plain()
    monkeypatch.delattr(panels, "Cylinder")
    result = leg.check(loads)[curved(leg)[0]][0]
    assert result.use is None and "needs a newer ANYbuckling" in result.reasons[0]


def test_the_stress_breaks_are_those_between_panels_of_one_cylinder():
    from anyfem.panel_buckling import stress_breaks
    leg, loads = long_cylinder("linear")
    assert stress_breaks(leg.found, leg.frames, loads).max() < 1e-3
    number, across = 7, loads.across.copy()
    across[number] += 10.
    broken = stress_breaks(leg.found, leg.frames, replace(loads, across=across))[:, 0]
    near = [other for other in range(TURN) if abs((leg.level(other)[1] - leg.level(number)[1] + math.pi) % math.tau - math.pi) < 1.5 * math.tau / TURN]
    assert len(near) == 3 and set(np.flatnonzero(broken > .1)) == set(near)
