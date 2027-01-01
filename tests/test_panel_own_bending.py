"""The stiffeners' own bending under the pressure, taken out of the plate stress along them."""
import gc
import weakref
from collections import defaultdict
from dataclasses import replace
from functools import cache
from types import SimpleNamespace

import numpy as np
import pytest
from anygeometry import EntityRef
from anyfem.model.attributes import LoadCase, Pressure, Support, WetPressure, WetSurface
from anyfem.model.formulations import ShellFormulationPolicy
from anyfem.panel_buckling import (MembraneOperator, OwnBending, check_panels, combined, own_bending_taken_out, panel_edges, panel_frames,
                                   solution_loads)
from anyfem.panel_mesh import element_corners, polygon_measures
from anyfem.panel_own_bending import _move, moved_loads, stiffened_direction, without_own_bending
from anyfem.solve.run import solve_linear_static_many
from test_plate_panels import beam, model, plate

S, L, T, P = .625, 25 / 9, .006, 14077.35                   # the hand case: spacing, span, thickness, pressure
HW, TW, BF, TF = .120, .007, .025, .007


def theory():
    """Mean plate stress of a simply supported span under the pressure on the plate side, MPa, and of the axial force: beam theory."""
    stiffener, sheet = HW * TW + BF * TF, S * T
    high = T / 2 + (HW * TW * HW / 2 + BF * TF * (HW + TF / 2)) / stiffener
    axis = stiffener * high / (stiffener + sheet)
    inertia = (TW * HW ** 3 / 12 + HW * TW * (T / 2 + HW / 2 - high) ** 2 + BF * TF ** 3 / 12 + BF * TF * (T / 2 + HW + TF / 2 - high) ** 2
               + stiffener * (high - axis) ** 2 + sheet * axis ** 2 + S * T ** 3 / 12)
    return P * S * L * L / 8 * axis / inertia / 1e6 * 2 / 3


class Strips:
    """Strips of plate with stiffeners between them and thin walls below their outer edges, where they are held; pressure positive on
    the plate side."""

    def __init__(self, ends, order="quadratic", rows=1, turned=False, count=8, pushed=0., cantilever=False):
        project = self.project = model()
        project.plate_sections = {"P": replace(project.plate_sections["P"], thickness=T), "thin": replace(project.plate_sections["P"], thickness=.002, name="thin")}
        project.beam_sections = {"stiffener": replace(project.beam_sections["stiffener"], web_height=HW, web_thickness=TW, flange_width=BF,
                                                      flange_thickness=TF, offset_mode="automatic", web_direction=(0., 0., 1.))}
        width, at = count * S, (lambda x, y: (y, x, 0)) if turned else (lambda x, y: (x, y, 0))
        corners = [at(0, 0), at(L, 0), at(L, width), at(0, width)]
        self.face = plate(project, corners[::-1] if turned else corners)
        for one, two in zip(corners, corners[1:] + corners[:1]):
            if cantilever and one[0] == two[0] == L:
                continue
            plate(project, (one, two, (*two[:2], -.3), (*one[:2], -.3)), "thin")
        for row in range(1, count):
            beam(project, at(0, S * row), at(L, S * row))
        project.set_element_order(order)
        ux, uy, rx, ry = ("uy", "ux", "ry", "rx") if turned else ("ux", "uy", "rx", "ry")
        held = {"fixed": ({ux: 0., "uz": 0., rx: 0., ry: 0.},) * 2, "simple": ({ux: 0., "uz": 0., rx: 0.}, {"uz": 0., rx: 0.})}[ends]
        if cantilever:
            held = held[0], {}
        if pushed:                          # the ends move towards each other
            held = held[0], {**held[1], ux: -pushed}
        geometry = project.geometry
        for edge, item in geometry.edges.items():
            if any(abs(geometry.vertex_position(vertex)[2]) > 1e-9 for vertex in (item.start, item.end)):
                continue
            one, two = (np.array(geometry.vertex_position(vertex)) @ np.array([at(1, 0), at(0, 1)]).T for vertex in (item.start, item.end))
            for x, how in zip((0, L), held):
                if how and abs(one[0] - x) + abs(two[0] - x) < 1e-9:
                    project.supports.append(Support(f"end {x} {edge}", EntityRef("edge", edge), dict(how)))
            for y in (0, width):
                if not pushed and not cantilever and abs(one[1] - y) + abs(two[1] - y) < 1e-9:
                    project.supports.append(Support(f"side {y} {edge}", EntityRef("edge", edge), {rx: 0., "uz": 0.}))
        corner = next(vertex for vertex in geometry.vertices if np.allclose(geometry.vertex_position(vertex), 0))
        project.supports.append(Support("held", EntityRef("vertex", corner), {uy: 0.}))
        self.up = float(geometry.faces[self.face].surface.normal[2])
        self.mesh = project.generate_mesh(target_size=S / rows)
        self.found = self.mesh._anyfem_panels
        self.frames = panel_frames(project, self.found)
        self.inner = [number for number, frame in enumerate(self.frames)
                      if frame is not None and abs(frame.normal[2]) > .5 and abs((frame.origin + (frame.along * frame.length + frame.across * frame.width) / 2)[0 if turned else 1] - width / 2) < S]

    def case(self, name, pressure):
        return LoadCase(name, pressures=[Pressure(EntityRef("face", self.face), self.up * pressure)] if pressure else [])

    def solve(self, *cases):
        self.project.load_cases = {case.name: case for case in cases}
        solution = solve_linear_static_many(self.project, mesh=self.mesh, load_cases=[case.name for case in cases], load_tolerance=None)
        operator = MembraneOperator(solution.built, self.found, self.frames)
        return operator, solution.shapes, solution_loads(operator, self.found, self.frames, solution.shapes, self.mesh)

    def without(self, *cases):
        operator, shapes, loads = self.solve(*cases)
        return loads, self.cleaned(operator, shapes, loads)

    def cleaned(self, operator, shapes, loads):
        """As the check uses them; ``own`` is what was taken out, ``whole`` the loads that the check gets."""
        return self.taken_out(without_own_bending(operator, self.found, self.frames, shapes, loads, self.mesh))

    def taken_out(self, whole):
        self.whole = whole
        after, self.own, self.change, self.left = own_bending_taken_out(self.whole)
        return after

    def strip(self, number):
        """Place of a panel across the stiffeners."""
        frame = self.frames[number]
        return (frame.origin + (frame.along * frame.length + frame.across * frame.width) / 2)[1]


def of_case(strips, pressures, name="some"):
    """Pressure on these panels only, one value for each element."""
    if not strips.project.wet_surfaces:
        strips.project.wet_surfaces = [WetSurface(EntityRef("face", strips.face), "water", fluid_side="negative_normal")]
    return LoadCase(name, wet_pressures=[WetPressure(surfaces=(strips.project.wet_surfaces[0].id,), mapping_key="element", mapping={
        element: pressure * strips.up for number, pressure in pressures.items() for element in strips.found.elements[number]})])


@cache
def solved(order, rows):
    """One model with all the cases that the tests below ask of it, solved together: without Numba, each solution of 8-node elements costs
    many seconds."""
    strips = Strips("simple", order, rows=rows)
    one, two = strips.inner
    cases = [strips.case("water", P), strips.case("none", 0.)] + (
        [strips.case("suction", -P), strips.case("same", P), strips.case("more", 3 * P)] if rows == 1 else
        [of_case(strips, pressures, name) for name, pressures in {
            "first wet": {one: 5 * P}, "first sucked": {one: -5 * P}, "some, more": {one: .1 * P, two: 10 * P},
            "some suction, more": {one: -.1 * P, two: 10 * P}}.items()])
    operator, shapes, loads = strips.solve(*cases)
    return strips, {case.name: place for place, case in enumerate(cases)}, operator, shapes, loads, without_own_bending(
        operator, strips.found, strips.frames, shapes, loads, strips.mesh)


def only(loads, places):
    """These cases of the loads.  All that a test may change is a copy."""
    new = {place: column for column, place in enumerate(places)}
    pick = lambda values: None if values is None else values[..., places]
    marks = lambda found: frozenset((number, new[case]) for number, case in found if case in new)
    reasons = lambda found: {(number, new[case]): why for (number, case), why in found.items() if case in new}
    own = loads.own if loads.own is None else OwnBending(
        pick(loads.own.mean), pick(loads.own.slopes), loads.own.across.copy(), loads.own.most.copy(), reasons(loads.own.reasons))
    return replace(loads, **{name: pick(getattr(loads, name)) for name in ("along", "across", "shear", "pressure", "slopes", "beyond")}, own=own,
                   case_reasons=reasons(loads.case_reasons), estimated=marks(loads.estimated), open_side=marks(loads.open_side))


def shared(*names, order="quadratic", rows=1):
    """``(strips, operator, solutions, loads before, loads after)`` of these cases of ``solved``; the strips say the rest, as after ``cleaned``."""
    strips, at, operator, shapes, loads, whole = solved(order, rows)
    places = [at[name] for name in names]
    return strips, operator, [shapes[place] for place in places], only(loads, places), strips.taken_out(only(whole, places))


@pytest.mark.parametrize("order, near", [("quadratic", .05), ("linear", .12)])
@pytest.mark.parametrize("side", [1, -1])
def test_a_simply_supported_span_keeps_no_stress_at_all(order, near, side):
    strips, _operator, _shapes, before, after = shared("water" if side > 0 else "suction", order=order)
    assert before.along[strips.inner, 0] == pytest.approx(side * theory(), rel=near)        # the axial force is zero, so all of it is bending
    assert after.along[strips.inner, 0] == pytest.approx(0, abs=1e-6)
    assert after.slopes[0, :, strips.inner, 0] == pytest.approx(0, abs=1e-5)
    assert strips.own[strips.inner, 0] == pytest.approx(before.along[strips.inner, 0], abs=1e-6)


def test_a_free_end_has_the_same_bending_between_its_ends():
    strips = Strips("fixed", cantilever=True)
    before, after = strips.without(strips.case("water", P))
    assert strips.own[strips.inner, 0] == pytest.approx(theory(), rel=.05) and not strips.whole.own.reasons
    assert before.along[strips.inner, 0] == pytest.approx(-2 * theory(), rel=.15)              # on average q L2 / 6, the other way


@pytest.mark.parametrize("order", ["quadratic", "linear"])
def test_a_fixed_span_has_nothing_in_its_mean(order):
    strips = Strips("fixed", order, rows=2)
    before, after = strips.without(strips.case("water", P))
    assert before.along[strips.inner, 0] == pytest.approx(0, abs=.05) and strips.own[strips.inner, 0] == pytest.approx(0, abs=.05)
    assert after.along[strips.inner, 0] == pytest.approx(0, abs=1e-6)


def test_stiffeners_across_the_long_side():
    """Wide apart, so that the panel is longer across the stiffeners than along them: the stress along them is ``across``."""
    global S, L
    kept, S, L = (S, L), 1.2, 1.
    try:
        strips = Strips("simple", rows=2)
        edges, _why = panel_edges(strips.project, strips.found, strips.frames)
        assert {stiffened_direction(edges[number]) for number in strips.inner} == {1}
        before, after = strips.without(strips.case("water", P))
        assert (np.abs(before.across[strips.inner, 0]) > .3).all() and after.across[strips.inner, 0] == pytest.approx(0, abs=1e-6)
        assert np.array_equal(before.along, after.along)
    finally:
        S, L = kept


@pytest.mark.parametrize("order", ["quadratic", "linear"])
@pytest.mark.parametrize("field", [lambda x, y: 1., lambda x, y: x, lambda x, y: y * y - x])
def test_the_moved_forces_are_those_of_the_pressure(monkeypatch, order, field):
    strips, _operator, shapes, _before, _after = shared("water", order=order, rows=2)
    case = shapes[0].built.load_case
    middle = {element: np.mean(element_corners(strips.mesh, element), axis=0) for element in case.pressure_loads}
    monkeypatch.setattr(case, "pressure_loads", {element: P * field(*point[:2]) for element, point in middle.items()})
    (made,), reasons = moved_loads(strips.project, strips.found, strips.frames, [case], strips.mesh)
    assert not reasons and set(made.pressure_loads) == set(case.pressure_loads)             # also the outer panels, with a wall at one side
    force, moment, size = np.zeros(3), np.zeros(3), 0.
    for element, value in made.pressure_loads.items():
        area, first = polygon_measures(element_corners(strips.mesh, element), np.zeros(3))
        one = value * area
        force, moment, size = force + one, moment + np.cross(first / np.linalg.norm(area), one), size + np.linalg.norm(one)
    for node, load in made.nodal_loads.items():
        assert not load[3:].any()
        force, moment = force + load[:3], moment + np.cross(strips.mesh.nodes[node], load[:3])
    assert np.abs(force).max() < 1e-12 * size and np.abs(moment).max() < 1e-12 * size


def test_nothing_changes_without_pressure(monkeypatch):
    import anyfesolver
    strips, operator, shapes, loads, after = shared("water", "none")
    assert np.array_equal(after.along[:, 1], loads.along[:, 1]) and np.array_equal(after.slopes[..., 1], loads.slopes[..., 1]) and not strips.own[:, 1].any()
    for name in ("across", "shear", "pressure"):
        assert np.array_equal(getattr(after, name), getattr(loads, name))
    monkeypatch.setattr(anyfesolver, "solve_linear_many", None)                             # nothing to solve
    alone = strips.cleaned(operator, shapes[1:], only(loads, [1]))
    assert np.array_equal(alone.along[:, 0], loads.along[:, 1])


def test_a_given_movement_of_a_support_is_not_taken_out():
    strips = Strips("simple", pushed=1e-3)
    operator, shapes, loads = strips.solve(strips.case("water", P), strips.case("none", 0.))
    after = strips.cleaned(operator, shapes[:1], only(loads, [0]))
    assert operator.moved
    wanted = loads.along[strips.inner, 1]
    assert (wanted > 70).all() and after.along[strips.inner, 0] == pytest.approx(wanted, abs=.3)
    assert abs(strips.own[strips.inner, 0]).max() < 2 * theory()


def results(strips, loads, **options):
    return [check_panels(strips.project, strips.found, strips.frames, loads, **options)[number][0] for number in strips.inner]


def test_the_result_says_what_was_taken_out():
    strips, _operator, _shapes, before, _after = shared("suction")
    for result, old in zip(results(strips, strips.whole), results(strips, before)):
        assert result.own_bending == pytest.approx(-theory(), rel=.05)
        assert any("MPa of the stiffeners' own bending" in note for note in result.notes)
        assert not any("counts twice" in text for text in result.warnings + result.notes)
        assert old.own_bending is None and any("counts twice: this was not asked for" in text for text in old.warnings + old.notes)


def test_combinations_take_the_same_part():
    strips, _operator, _shapes, before, _after = shared("water", "more")
    factors = [[1., 0.], [1.5, -.5], [.25, .25]]
    one, taken, _change, left = own_bending_taken_out(combined(strips.whole, factors))
    two = combined(before, factors)
    assert taken == pytest.approx(two.along - one.along, abs=1e-9) and taken[strips.inner, 1] == pytest.approx(0, abs=1e-6)
    assert taken[strips.inner, 0] == pytest.approx(theory(), rel=.05) and left[strips.inner].max() < 1e-9


def test_where_it_cannot_be_done_the_stress_stays_and_the_result_says_so(monkeypatch):
    strips, operator, shapes, loads, _after = shared("water")
    lost, beside = strips.inner
    pressures = shapes[0].built.load_case.pressure_loads
    monkeypatch.setitem(pressures, strips.found.elements[lost][0], (P,) * 8)            # one value for each node
    after = strips.cleaned(operator, shapes, loads)
    reasons = strips.whole.own.reasons
    kept = {number for number, _case in reasons}
    assert {lost, beside} < kept and len(kept) == 3                         # the panel and the one on each side of it
    assert np.array_equal(after.along[sorted(kept)], loads.along[sorted(kept)]) and not strips.own[sorted(kept)].any()
    assert "next to it is a pressure that is not one number" in reasons[beside, 0][0]
    assert (strips.own[[number for number in range(8) if number not in kept], 0] > 5).sum() >= 3
    result = check_panels(strips.project, strips.found, strips.frames, strips.whole)[beside][0]
    assert result.own_bending is None and any("counts twice" in text for text in result.warnings + result.notes)


def test_a_case_that_is_not_solved_leaves_the_stress(monkeypatch):
    import anyfesolver
    strips, operator, shapes, loads, _after = shared("water")
    monkeypatch.setattr(anyfesolver, "solve_linear_many", lambda model, cases, **options: (np.zeros((len(shapes[0].displacements), 1)), {"status": "failed"}))
    after = strips.cleaned(operator, shapes, loads)
    assert np.array_equal(after.along, loads.along) and "did not converge" in strips.whole.own.reasons[strips.inner[0], 0][0]


def test_a_dry_panel_keeps_the_compression_from_the_panel_beside_it():
    """RP-C201 adds nothing for a panel without pressure."""
    strips, _operator, _shapes, before, after = shared("first wet", rows=2)
    wet, dry = strips.inner
    assert before.along[dry, 0] > .15 * 5 * theory() and before.pressure[dry, 0] == 0
    assert after.along[dry, 0] == before.along[dry, 0] and np.array_equal(after.slopes[0, :, dry, 0], before.slopes[0, :, dry, 0])
    assert after.along[wet, 0] == pytest.approx(0, abs=1e-6)
    asked, plain = (check_panels(strips.project, strips.found, strips.frames, loads)[dry][0] for loads in (strips.whole, before))
    assert asked.use == plain.use and asked.own_bending == 0 and any("under pressure stays" in note for note in asked.notes)


def test_tension_from_the_panel_beside_it_does_not_count():
    """The flange of the stiffener has compression from it, which the check does not see."""
    strips, _operator, _shapes, before, after = shared("first sucked", rows=2)
    wet, dry = strips.inner
    assert before.along[dry, 0] < -.15 * 5 * theory() and after.along[dry, 0] == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("pressure, theirs", [(0., 0.), (.1, 2.), (.1, 10.)])
def test_compression_in_a_corner_stays_beside_a_mean_tension_from_the_panel_beside_it(pressure, theirs):
    """Only as much of it as the pressure of the panel itself can cause is taken out there, and the mean tension does not count."""
    from anyfem.panel_buckling import OwnBending, PanelLoads
    mean, slopes = np.array([[-3.]]), np.array([[[[8.]], [[4.]]]] + [[[[0.]], [[0.]]]] * 3)            # from -9 to +3 MPa
    none = np.zeros((1, 1))
    own = OwnBending(mean, slopes[0], np.array([False]), np.array([theirs / .1]), {})
    loads = PanelLoads(mean + 50, none, none, none + pressure, slopes.copy(), ((),), own=own)
    after, taken, change, left = own_bending_taken_out(loads)
    highest = lambda item: item.along[0, 0] + np.abs(item.slopes[0, :, 0, 0]).sum() / 2
    assert highest(loads) == 53 and after.along[0, 0] >= 50 and highest(after) >= 53 - min(theirs, 3.) - 1e-12
    if not theirs:                              # 3 MPa more everywhere than with the tension
        assert after.along == loads.along + 3 and taken[0, 0] == -3 and change[0, 0] == 0 and left[0, 0] == 6 and np.array_equal(after.slopes, loads.slopes)


def test_no_more_compression_is_taken_out_than_the_own_pressure_gives():
    for part, name in ((.1, "some, more"), (-.1, "some suction, more")):
        strips, _operator, _shapes, before, after = shared(name, rows=2)
        wet, _wetter = strips.inner
        removed = strips.own[wet, 0] + np.abs(before.slopes[0, :, wet, 0] - after.slopes[0, :, wet, 0]).sum() / 2       # in a corner
        assert before.along[wet, 0] > 10 and removed == pytest.approx(max(part, 0) * theory() * 1.10, rel=1e-6)         # suction gives tension


def test_a_combination_says_both_what_was_taken_out_and_what_was_not():
    strips, _operator, _shapes, before, _after = shared("water", "same")
    number = strips.inner[0]
    own = strips.whole.own
    own.mean[number, 1], own.slopes[:, number, 1] = 0, 0
    own.reasons[number, 1] = ("its load case did not converge",)
    result = check_panels(strips.project, strips.found, strips.frames, combined(strips.whole, [[1., 1.]]))[number][0]
    assert result.own_bending == pytest.approx(theory(), rel=.05)
    assert any("did not converge" in text for text in result.warnings + result.notes)


def test_a_pressure_that_changes_sign_over_the_panel_is_reported():
    strips, _operator, _shapes, loads, _after = shared("water", "none", rows=2)
    loads = combined(loads, [[0., 1.]])
    number = strips.inner[0]
    loads.slopes[3, 1, number, 0] = .1
    result = results(strips, loads)[0]
    assert loads.pressure[number, 0] == 0 and result.own_bending is None and any("counts twice" in text for text in result.warnings + result.notes)


def shares(nodes, quads, tris, pressures, holds):
    found, (x, y, _z) = defaultdict(lambda: np.zeros(3)), np.eye(3)
    _move(pressures, SimpleNamespace(nodes=nodes, quads=quads, tris=tris), np.zeros(3), (x, 1.), (y, 1.), holds, found)
    return found


def test_the_ends_of_a_stiffener_under_a_triangle():
    nodes = {0: (0, 0, 0), 1: (1, 0, 0), 2: (0, 1, 0), 3: (1, 1, 0)}
    found = shares(nodes, {}, {1: (0, 1, 2)}, {1: 1.}, [(True, (0, 1)), (True, (2, 3))])
    assert [found[node][2] for node in range(4)] == pytest.approx([5 / 24, 3 / 24, 3 / 24, 1 / 24])          # the integrals over the triangle


def test_a_share_stays_beside_the_element():
    nodes = {5 * row + place: (place / 4, row, 0) for row in range(2) for place in range(5)}
    found = shares(nodes, {1: (0, 1, 6, 5)}, {}, {1: 16.}, [(True, (0, 4)), (False, (np.arange(5) / 4, [5, 6, 7, 8, 9]))])
    assert [found[node][2] for node in range(5, 10)] == pytest.approx([1, 1, 0, 0, 0])


def test_a_wet_surface_that_was_replaced_does_not_refuse_other_panels():
    strips = Strips("simple", count=4)
    wall = next(face for face in strips.project.geometry.faces if face != strips.face)
    strips.project.add_wet_surface(WetSurface(EntityRef("face", wall), "wall"))
    gone = weakref.ref(strips.project.wet_surfaces[0])
    case = LoadCase("wall", wet_pressures=[WetPressure(value=1000., surfaces=(gone().id,))])
    operator, shapes, before = strips.solve(case, strips.case("floor", P))
    strips.project.wet_surfaces[0] = replace(gone())
    gc.collect()
    after = solution_loads(operator, strips.found, strips.frames, shapes, strips.mesh)
    assert gone() is None and after.case_reasons == before.case_reasons
    assert results(strips, after)[0].use == results(strips, before)[0].use is not None


@pytest.mark.parametrize("places", [(0., .5, 1.), (0., .1, .3, .35, 1.)])
def test_the_share_of_a_side_has_a_new_formula_at_each_of_its_nodes(places):
    """A triangle over several nodes of a side without a stiffener, against the sum over many points."""
    count = len(places)
    nodes = {0: (0, 0, 0), 1: (1, 0, 0), 2: (0, 1, 0), **{3 + at: (place, 1, 0) for at, place in enumerate(places)}}
    found = shares(nodes, {}, {1: (0, 1, 2)}, {1: 1.}, [(True, (0, 1)), (False, (np.array(places), list(range(3, 3 + count))))])
    x = (np.arange(200000) + .5) / 200000                                       # the strip of the triangle at x, over y from 0 to 1 - x
    expected = [np.mean((1 - x) ** 2 / 2 * np.interp(x, places, np.eye(count)[at])) for at in range(count)]
    assert [found[3 + at][2] for at in range(count)] == pytest.approx(expected, abs=1e-8)
    if count == 3:
        assert expected == pytest.approx(np.array([17, 14, 1]) / 192, abs=1e-8)


def test_a_dry_panel_whose_change_of_stress_is_not_known_keeps_its_compression_too():
    strips = Strips("simple", count=4, order="linear")
    strips.project.shell_formulation_policy = ShellFormulationPolicy.qualified_q4_only()
    wet, dry = strips.inner
    operator, shapes, before = strips.solve(of_case(strips, {wet: 150 * P}))
    before.slopes[:3, :, dry] = np.nan                          # as with too few elements to show it
    before = replace(before, coarse=frozenset({dry}))
    after = strips.cleaned(operator, shapes, before)
    assert before.along[dry, 0] > 50 and np.isnan(before.slopes[0, :, dry, 0]).any()
    assert after.along[dry, 0] == pytest.approx(before.along[dry, 0], rel=1e-9) and strips.left[dry, 0] > 50
    given, found = (check_panels(strips.project, strips.found, strips.frames, loads, variation=False)[dry][0] for loads in (before, strips.whole))
    assert found.use == pytest.approx(given.use, rel=1e-9) and any("under pressure stays" in note for note in found.notes)


def test_a_change_that_is_taken_out_is_reported_without_a_mean():
    strips = Strips("simple", count=4)
    before, _after = strips.without(strips.case("floor", P))
    wet, nothing = strips.inner[0], np.zeros_like(before.along)
    slopes = np.zeros_like(before.slopes)
    slopes[0, 0, wet, 0] = 20.
    own = OwnBending(nothing, slopes[0].copy(), np.zeros(len(nothing), bool), np.full(len(nothing), 1000.))
    loads = replace(before, along=nothing, across=nothing, shear=nothing, beyond=nothing, slopes=slopes, own=own)
    found = check_panels(strips.project, strips.found, strips.frames, loads)[wet][0]
    assert found.own_bending == 0 and any("+0.0 MPa" in note and "10.0 MPa" in note and "is taken out" in note for note in found.notes)
    mean = check_panels(strips.project, strips.found, strips.frames, loads, variation=False)[wet][0]
    assert not any("own bending" in note or "stays in the stress" in note for note in mean.notes)       # not used there
    changing = replace(loads, own=None, pressure=nothing, slopes=np.concatenate([np.zeros_like(slopes[:3]), np.full_like(slopes[:1], .01)]))
    counted = [any("counts twice" in text for text in (*result.notes, *result.warnings)) for result in
               (check_panels(strips.project, strips.found, strips.frames, changing, variation=choice)[wet][0] for choice in (True, False))]
    assert counted == [True, False]                             # no pressure is checked without the variation
