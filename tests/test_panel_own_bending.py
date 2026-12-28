"""The stiffeners' own bending under the pressure, taken out of the plate stress along them."""
from dataclasses import replace

import numpy as np
import pytest
from anygeometry import EntityRef
from anyfem.model.attributes import LoadCase, Pressure, Support
from anyfem.panel_buckling import MembraneOperator, check_panels, combined, panel_edges, panel_frames, solution_loads
from anyfem.panel_mesh import element_corners, polygon_measures
from anyfem.panel_own_bending import moved_loads, stiffened_direction, without_own_bending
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
        return loads, without_own_bending(operator, self.found, self.frames, shapes, loads, self.mesh)


@pytest.mark.parametrize("order, near", [("quadratic", .05), ("linear", .12)])
@pytest.mark.parametrize("side", [1, -1])
def test_a_simply_supported_span_keeps_no_stress_at_all(order, near, side):
    strips = Strips("simple", order)
    before, after = strips.without(strips.case("water", side * P))
    assert before.along[strips.inner, 0] == pytest.approx(side * theory(), rel=near)        # the axial force is zero, so all of it is bending
    assert after.along[strips.inner, 0] == pytest.approx(0, abs=1e-6)
    assert after.slopes[0, :, strips.inner, 0] == pytest.approx(0, abs=1e-5)
    assert after.own[strips.inner, 0] == pytest.approx(before.along[strips.inner, 0], abs=1e-6)


def test_a_free_end_has_the_same_bending_between_its_ends():
    strips = Strips("fixed", cantilever=True)
    before, after = strips.without(strips.case("water", P))
    assert after.own[strips.inner, 0] == pytest.approx(theory(), rel=.05) and not after.own_reasons
    assert before.along[strips.inner, 0] == pytest.approx(-2 * theory(), rel=.15)              # on average q L2 / 6, the other way


@pytest.mark.parametrize("order", ["quadratic", "linear"])
def test_a_fixed_span_has_nothing_in_its_mean(order):
    strips = Strips("fixed", order, rows=2)
    before, after = strips.without(strips.case("water", P))
    assert before.along[strips.inner, 0] == pytest.approx(0, abs=.05) and after.own[strips.inner, 0] == pytest.approx(0, abs=.05)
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
def test_the_moved_forces_are_those_of_the_pressure(order, field):
    strips = Strips("simple", order, rows=2)
    _operator, shapes, _loads = strips.solve(strips.case("water", P))
    case = shapes[0].built.load_case
    middle = {element: np.mean(element_corners(strips.mesh, element), axis=0) for element in case.pressure_loads}
    case.pressure_loads = {element: P * field(*point[:2]) for element, point in middle.items()}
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
    strips = Strips("simple")
    operator, shapes, loads = strips.solve(strips.case("water", P), strips.case("none", 0.))
    after = without_own_bending(operator, strips.found, strips.frames, shapes, loads, strips.mesh)
    assert np.array_equal(after.along[:, 1], loads.along[:, 1]) and np.array_equal(after.slopes[..., 1], loads.slopes[..., 1]) and not after.own[:, 1].any()
    for name in ("across", "shear", "pressure"):
        assert np.array_equal(getattr(after, name), getattr(loads, name))
    monkeypatch.setattr(anyfesolver, "solve_linear_many", None)                             # nothing to solve
    only = without_own_bending(operator, strips.found, strips.frames, shapes[1:], replace(loads, **{
        name: getattr(loads, name)[..., 1:] for name in ("along", "across", "shear", "pressure", "slopes", "beyond")}), strips.mesh)
    assert np.array_equal(only.along[:, 0], loads.along[:, 1])


def test_a_given_movement_of_a_support_is_not_taken_out():
    strips = Strips("simple", pushed=1e-3)
    operator, shapes, loads = strips.solve(strips.case("water", P))
    after = without_own_bending(operator, strips.found, strips.frames, shapes, loads, strips.mesh)
    assert operator.moved
    wanted = Strips("simple", pushed=1e-3).solve(strips.case("none", 0.))[2].along[strips.inner, 0]
    assert (wanted > 70).all() and after.along[strips.inner, 0] == pytest.approx(wanted, abs=.3)
    assert abs(after.own[strips.inner, 0]).max() < 2 * theory()


def results(strips, loads, **options):
    return [check_panels(strips.project, strips.found, strips.frames, loads, **options)[number][0] for number in strips.inner]


def test_the_result_says_what_was_taken_out():
    strips = Strips("simple")
    before, after = strips.without(strips.case("water", -P))
    for result, old in zip(results(strips, after), results(strips, before)):
        assert result.own_bending == pytest.approx(-theory(), rel=.05)
        assert any("MPa of the stiffeners' own bending" in note for note in result.notes)
        assert not any("counts twice" in text for text in result.warnings + result.notes)
        assert old.own_bending is None and any("counts twice: this was not asked for" in text for text in old.warnings + old.notes)


def test_combinations_take_the_same_part():
    strips = Strips("simple")
    before, after = strips.without(strips.case("water", P), strips.case("more", 3 * P))
    factors = [[1., 0.], [1.5, -.5], [.25, .25]]
    one, two = combined(after, factors), combined(before, factors)
    assert one.own == pytest.approx(two.along - one.along, abs=1e-9) and one.own[strips.inner, 1] == pytest.approx(0, abs=1e-6)


def test_where_it_cannot_be_done_the_stress_stays_and_the_result_says_so():
    strips = Strips("simple")
    operator, shapes, loads = strips.solve(strips.case("water", P))
    lost, beside = strips.inner
    pressures = shapes[0].built.load_case.pressure_loads
    pressures[strips.found.elements[lost][0]] = (P,) * 8                    # one value for each node
    after = without_own_bending(operator, strips.found, strips.frames, shapes, loads, strips.mesh)
    kept = {number for number, _case in after.own_reasons}
    assert {lost, beside} < kept and len(kept) == 3                         # the panel and the one on each side of it
    assert np.array_equal(after.along[sorted(kept)], loads.along[sorted(kept)]) and not after.own[sorted(kept)].any()
    assert "next to it is a pressure that is not one number" in after.own_reasons[beside, 0]
    assert (after.own[[number for number in range(8) if number not in kept], 0] > 5).sum() >= 3
    result = check_panels(strips.project, strips.found, strips.frames, after)[beside][0]
    assert result.own_bending is None and any("counts twice" in text for text in result.warnings + result.notes)


def test_a_case_that_is_not_solved_leaves_the_stress(monkeypatch):
    import anyfesolver
    strips = Strips("simple")
    operator, shapes, loads = strips.solve(strips.case("water", P))
    monkeypatch.setattr(anyfesolver, "solve_linear_many", lambda model, cases, **options: (np.zeros((len(shapes[0].displacements), 1)), {"status": "failed"}))
    after = without_own_bending(operator, strips.found, strips.frames, shapes, loads, strips.mesh)
    assert np.array_equal(after.along, loads.along) and "did not converge" in after.own_reasons[strips.inner[0], 0]
