"""One row of elements between two stiffeners (owner, 2026-12-28): stresses from the elements' own nodal forces, pressure from the
loads themselves, and 10 % added to the usage factor for linear elements."""
from __future__ import annotations

from collections import defaultdict
from copy import copy
from dataclasses import fields, replace
from types import SimpleNamespace

import numpy as np
import pytest
from anygeometry import EntityRef

from anyfem.model.attributes import Combination, Envelope, LoadCase, Pressure, Support, WetPressure, WetSurface
from anyfem.model.regions import RegionRef
from anyfem.panel_buckling import ESTIMATED, OPEN_SIDE, UNCERTAIN, MembraneOperator, PanelFrame, PanelLoads, _Beside, _estimated_pressure, _unknown_load, check_panels, combined, panel_frames, panel_loads
from anyfem.panel_mesh import element_corners, polygon_measures
from anyfem.panel_pressure import CHANGED, FORCES, NOT_NOTED, PER_ELEMENT, TRIANGLES, sources
from anyfem.presentation.definitions import region_from_selection
from anyfem.selection import MeshEntityRef
from anyfem.solve.build import _build_combination, _build_load_case, build_fe_model
from anyfem.model.formulations import ShellFormulationPolicy
from test_panel_buckling import bent_plate, strip
from test_panel_own_bending import Strips

WIDTH = .6


def test_the_change_of_the_stresses_is_exact_with_elements_of_8_nodes():
    project, found, frames, loads, number = bent_plate(1., width=WIDTH)
    assert len(found.elements[number]) == 3                                     # one row of three
    assert number not in loads.coarse and number not in loads.linear
    frame, mean, slopes = frames[number], loads.along[number, 0], loads.slopes[:, :, number, 0]
    assert mean == pytest.approx(75., abs=1e-6)
    assert abs(slopes[0, 1]) == pytest.approx(70., abs=1e-6) and np.sign(slopes[0, 1]) == -np.sign(frame.across[1])
    slopes[0, 1] = 0
    assert slopes == pytest.approx(np.zeros((4, 2)), abs=1e-6)


def test_one_row_gives_the_result_of_more_rows():
    fine, coarse = ([check_panels(project, found, frames, loads)[number][0] for project, found, frames, loads, number in (bent_plate(size, width=WIDTH),)][0]
                    for size in (.2, 1.))
    assert coarse.use == pytest.approx(fine.use, rel=1e-6) and coarse.before is None and coarse.governs == fine.governs
    assert not any("added" in note for note in coarse.notes)


def cut(mesh, found, number, only=None):
    """Each four-sided element of a panel (or some of them) as two triangles with 3 or 6 nodes, the diagonals in turn."""
    new, parts = max((*mesh.quads, *mesh.tris, *mesh.beams, *mesh.couplings, *mesh.nodes)) + 1, {}
    for turn, element in enumerate(found.elements[number][:only]):
        nodes = mesh.quads.pop(element)
        corners, middles = [[*own[turn % 2:], *own[:turn % 2]] for own in (list(nodes[:4]), list(nodes[4:]))]
        one, two = corners[:3], [corners[0], *corners[2:]]
        if middles:
            mesh.nodes[new + 1] = (np.array(mesh.nodes[corners[0]]) + mesh.nodes[corners[2]]) / 2
            one, two = [*one, *middles[:2], new + 1], [*two, new + 1, *middles[2:]]
        mesh.tris[element], mesh.tris[new], parts[element] = tuple(one), tuple(two), new
        new += 2
    all_of = lambda names: [name for element in names for name in ((element, parts[element]) if element in parts else (element,))]
    for key in ("elements_of_face", "elements_of_sheet"):
        setattr(mesh, key, {owner: all_of(names) for owner, names in getattr(mesh, key).items()})
    return replace(found, elements=tuple(tuple(all_of(names)) for names in found.elements))


def triangles(order, only=None):
    """``floor`` with triangles in its panel."""
    project, mesh, found, frames, number, _make = floor(order=order)
    project.shell_formulation_policy = ShellFormulationPolicy.qualified_q4_only()
    return project, mesh, cut(mesh, found, number, only), frames, number


def bent_elements(seed, order):
    """The stresses of a panel with one row under any displacements, against each element's own forces put together by hand."""
    if order.startswith("triangles"):
        project, mesh, found, frames, number = triangles(order.split()[1])
    else:
        project, mesh, found, frames, number, _make = floor(order=order)
    built = build_fe_model(project, mesh)
    operator = MembraneOperator(built, found, frames)
    moved = np.random.default_rng(seed).normal(size=(6 * len(mesh.nodes), 2)) * 1e-4
    return built, mesh, found, frames[number], number, panel_loads(operator, found, frames, moved, [built.load_case] * 2, mesh), moved


@pytest.mark.parametrize("order, nodes", [("linear", 4), ("quadratic", 8), ("triangles linear", 3), ("triangles quadratic", 6)])
def test_the_change_is_the_work_of_the_nodal_forces(order, nodes):
    """Force of the panel on a field with the strain x, y or both, about the middle of the panel: one sum over all nodal forces."""
    built, mesh, found, frame, number, loads, moved = bent_elements(1, order)
    middle = frame.origin + frame.along * frame.length / 2 + frame.across * frame.width / 2
    force = np.zeros((6 * len(mesh.nodes), 2))
    for name in found.elements[number]:
        shell = built.fe_model.mesh.elements[name]
        assert len(shell.node_ids) == nodes
        dofs = list(shell.get_dof_mapping(built.fe_model.mesh))
        force[dofs] += np.asarray(shell.compute_stiffness_matrix(built.fe_model.mesh, built.fe_model.materials[shell.material_name])) @ moved[dofs]
    up = np.cross(frame.along, frame.across)
    for row, by, field in ((0, 0, lambda x, y: (x * x / 2, 0, 0)), (0, 1, lambda x, y: (x * y, -x * x / 2, -x)), (1, 0, lambda x, y: (-y * y / 2, x * y, y)),
                           (1, 1, lambda x, y: (0, y * y / 2, 0)), (2, 0, lambda x, y: (0, x * x / 2, x / 2)), (2, 1, lambda x, y: (y * y / 2, 0, -y / 2))):
        work = np.zeros(2)
        for name, place in mesh.nodes.items():
            x, y = (np.array(place) - middle) @ np.array([frame.along, frame.across]).T
            u, v, turn = field(x, y)
            dofs = built.node_dofs(name)
            work += (u * frame.along + v * frame.across) @ force[dofs[:3]] + turn * up @ force[dofs[3:]]
        side = (frame.length, frame.width)[by]
        assert loads.slopes[row, by, number] == pytest.approx(-12 * work / (frame.length * frame.width * side * .012) / 1e6, rel=1e-6)


def floor(size=1., width=WIDTH, order="quadratic", side="positive_normal"):
    """A 3 x 0.6 m plate held by upright plates, with one row of elements; ``make`` gives its loads for a load case."""
    project = strip(width, stiff=False)
    del project.plate_sections["lost"]
    faces = project.geometry.faces
    ground = next(face for face in faces if abs(faces[face].surface.normal[2]) > .5)
    upright = [face for face in faces if face != ground]
    project.add_support(Support("held", EntityRef("face", upright[0]), {"ux": 0., "uy": 0., "uz": 0.}))
    project.load_cases["default"] = LoadCase("default", pressures=[Pressure(EntityRef("face", upright[1]), 1.)])
    project.ground = ground
    project.add_wet_surface(WetSurface(ref=EntityRef("face", ground), name="floor", fluid_side=side))
    project.set_element_order(order)
    mesh = project.generate_mesh(target_size=size)
    found = mesh._anyfem_panels
    frames = panel_frames(project, found)
    number = next(number for number, frame in enumerate(frames) if frame is not None and abs(frame.normal[2]) > .5)

    def make(*cases):
        built = build_fe_model(project, mesh)
        made = [_build_load_case(project, mesh, case) for case in cases]
        assert not any(_unknown_load(case) for case in made)
        return panel_loads(MembraneOperator(built, found, frames), found, frames, np.zeros((6 * len(mesh.nodes), len(cases))), made, mesh)
    return project, mesh, found, frames, number, make


def edges(loads, number, case=0):
    """Pressure at the two long sides, kPa, the first at the frame's start; and what does not follow the plane."""
    mean, change = loads.pressure[number, case] * 1e3, loads.slopes[3, 1, number, case] * 1e3
    return mean - change / 2, mean + change / 2, loads.beyond[number, case] * 1e3


def wet(expression="10000 + 5000*y", **options):
    return LoadCase("water", wet_pressures=[WetPressure(expression=expression, **options)])


@pytest.mark.parametrize("order", ["linear", "quadratic"])
@pytest.mark.parametrize("side, sign", [("positive_normal", -1), ("negative_normal", 1)])
def test_the_pressure_over_the_panel_comes_from_the_load(order, side, sign):
    project, mesh, found, frames, number, make = floor(order=order, side=side)
    assert len(found.elements[number]) == 3
    one, other, beyond = edges(make(wet()), number)
    first, last = (10., 13.) if frames[number].across[1] > 0 else (13., 10.)        # kPa at y = 0 and 0.6
    assert (one, other) == pytest.approx((sign * first, sign * last), rel=1e-9) and beyond == 0


def test_every_part_of_the_pressure_counts():
    """A plate pressure, one for each plate, and two fields with a scale and an envelope in one case."""
    project, mesh, found, frames, number, make = floor()
    plate = EntityRef("face", project.ground)
    case = LoadCase("all", time=1., pressures=[Pressure(plate, 2e3), Pressure(plate, -500.)], wet_pressures=[
        WetPressure(expression="1000*y", scale=5.), WetPressure(mapping={project.ground: 7e3}, scale=2.),
        WetPressure(expression="4000*y", envelope=Envelope(0., 2.))])
    loads = make(case)
    ends = sorted(edges(loads, number)[:2])
    acting = -14. + 1.5                     # kPa, against the normal of the plate, on which the fluid lies
    factor = case.envelope_factor(case.wet_pressures[-1].envelope)
    assert ends == pytest.approx(sorted((acting, acting - .6 * (5. + 4. * factor))), rel=1e-9)
    twice = combined(loads, [[2.]])
    assert sorted(edges(twice, number)[:2]) == pytest.approx([2 * value for value in ends], rel=1e-9)


def test_a_waterline_within_the_panel():
    """Dry in the middle of the element, which the solver sees as no pressure, but not at the side."""
    project, mesh, found, frames, number, make = floor()
    loads = make(wet("1e5*max(0, y - 0.4)"))
    one, other, beyond = edges(loads, number)
    highest = max(abs(one), abs(other)) + beyond
    assert highest >= 20. * (1 - 1e-9) and highest < 30.                                     # 20 kPa at the side
    assert check_panels(project, found, frames, loads)[number][0].use > check_panels(project, found, frames, make(LoadCase("none")))[number][0].use


def strips(rows=1):
    """Four strips of plate side by side, each with one row of elements (or more); the panel is the second one."""
    made = Strips("simple", count=4, rows=rows)
    project, mesh = made.project, made.mesh
    project.ground = made.face
    project.load_cases = {"default": made.case("default", 1.)}
    project.wet_surfaces.clear()
    project.add_wet_surface(WetSurface(ref=EntityRef("face", made.face), name="floor", fluid_side="positive_normal"))
    operator = MembraneOperator(build_fe_model(project, mesh), made.found, made.frames)

    def make(*cases):
        return panel_loads(operator, made.found, made.frames, np.zeros((6 * len(mesh.nodes), len(cases))), [_build_load_case(project, mesh, case) for case in cases], mesh)
    return project, mesh, made.found, made.frames, min(made.inner, key=made.strip), make


def by_element(project, mesh, value, scale=1.):
    """The pressure of a field in the middle of each element of the floor, as one value for each."""
    middle = {name: np.mean(element_corners(mesh, name), axis=0) for name in mesh.elements_of_face[project.ground]}
    return LoadCase("given", wet_pressures=[WetPressure(mapping={name: value(*point) for name, point in middle.items()}, mapping_key="element", scale=scale)])


@pytest.mark.parametrize("text, value", [("1e4", lambda x, y, z: 1e4), ("4e4*y", lambda x, y, z: 4e4 * y), ("1e4 + 5e3*x + 2e4*y", lambda x, y, z: 1e4 + 5e3 * x + 2e4 * y),
                                         ("1e5*max(0, y - 1.)", lambda x, y, z: 1e5 * max(0, y - 1.))])
def test_the_change_of_a_pressure_for_each_element_is_estimated_from_those_beside_it(text, value):
    """Highest and lowest value of the panel and the elements beside it (owner, 2026-12-28): never less than the field itself has."""
    project, mesh, found, frames, number, make = strips()
    loads = make(by_element(project, mesh, value), wet(text))
    assert (number, 0) in loads.estimated and not any(case for _number, case in loads.estimated)
    given, known = check_panels(project, found, frames, loads)[number]
    assert ESTIMATED in given.notes and ESTIMATED not in known.notes
    assert given.use >= known.use * (1 - 1e-9) and (text != "1e4" or given.use == pytest.approx(known.use, rel=1e-9))
    highest = [abs(loads.pressure[number, case]) + np.abs(loads.slopes[3, :, number, case]).sum() / 2 + loads.beyond[number, case] for case in (0, 1)]
    assert highest[0] >= highest[1] * (1 - 1e-9)
    both = combined(loads, [[1., 1.], [0., 1.]])
    assert (number, 0) in both.estimated and (number, 1) not in both.estimated


@pytest.mark.parametrize("only", [None, 1])
def test_a_pressure_for_each_element_of_triangles_is_refused_with_its_own_reason(only, monkeypatch):
    """Beside the outer side of a plate the estimate could be far too low; an equation is known everywhere."""
    project, mesh, found, frames, number, _make = strips()
    project.shell_formulation_policy = ShellFormulationPolicy.qualified_q4_only()
    found = cut(mesh, found, number, only)
    operator, cases = MembraneOperator(build_fe_model(project, mesh), found, frames), []
    for case in (by_element(project, mesh, lambda x, y, z: 1e4), by_element(project, mesh, lambda x, y, z: 0.), wet("1e4")):
        cases.append(_build_load_case(project, mesh, case))
    loads = panel_loads(operator, found, frames, np.zeros((6 * len(mesh.nodes), len(cases))), cases, mesh)
    given, dry, known = check_panels(project, found, frames, loads)[number]
    assert given.reasons == (TRIANGLES,) and dry.use is not None and known.use is not None
    monkeypatch.setattr("anyfem.panel_buckling._uneven", lambda *_: True)                       # elements of other shapes, two pressures
    twice = replace(by_element(project, mesh, lambda x, y, z: 1e4), wet_pressures=by_element(project, mesh, lambda x, y, z: 1e4).wet_pressures * 2)
    loads = panel_loads(operator, found, frames, np.zeros((6 * len(mesh.nodes), 1)), [_build_load_case(project, mesh, twice)], mesh)
    assert loads.case_reasons[number, 0] == (TRIANGLES,)


def test_a_pressure_for_each_element_has_a_warning_at_a_free_edge():
    """A waterline just inside the outermost panel is not seen in the middle of its elements; the usage factor stays as it is."""
    project, mesh, found, frames, inside, make = strips()
    plate = set(mesh.elements_of_face[project.ground])
    own = [number for number, names in enumerate(found.elements) if set(names) <= plate and frames[number] is not None]
    across = lambda number: np.mean([mesh.nodes[node][1] for name in found.elements[number] for node in mesh.quads[name]])
    order = sorted(own, key=across)
    top = max(place[1] for place in mesh.nodes.values())
    wide = top / len(order)
    line = lambda x, y, z: 1e6 * max(0., y - (top - .4 * wide))
    loads = make(by_element(project, mesh, lambda x, y, z: 1e4), by_element(project, mesh, line), wet("1e4"), by_element(project, mesh, lambda x, y, z: 0.),
                 by_element(project, mesh, lambda x, y, z: 1e4 if y < wide else 0.))
    last = order[-1]
    assert (last, 0) in loads.open_side and not {(last, 2), (last, 3)} & loads.open_side
    aside = next(number for number, frame in enumerate(frames) if frame is not None and number not in own)
    assert not any(key[0] == aside for key in loads.open_side)                                  # not on the surface with the pressure
    assert loads.pressure[last, 4] == 0 and (last, 4) in loads.open_side                       # dry in its middle, wet elsewhere
    results = check_panels(project, found, frames, loads)[last]
    assert [OPEN_SIDE in result.warnings for result in results] == [case in (0, 4) for case in range(5)] and results[0].use <= 1
    plain = check_panels(project, found, frames, replace(loads, open_side=frozenset()))[last]
    assert [replace(item, warnings=(), notes=()) for item in plain] == [replace(item, warnings=(), notes=()) for item in results]
    mean = check_panels(project, found, frames, loads, variation=False)[last][0]
    assert OPEN_SIDE not in mean.warnings                                                      # nothing is estimated there
    both = combined(loads, [[1., 0., 0., 0., 0.], [0., 0., 1., 0., 0.]])
    assert (last, 0) in both.open_side and (last, 1) not in both.open_side
    heavy = check_panels(project, found, frames, combined(loads, [[1e3, 0., 0., 0., 0.]]))[last][0]
    assert heavy.use > 1 and heavy.warnings == (OPEN_SIDE,)                                       # it can be higher still
    for number in own:              # a panel with plate all around has no such side
        beside = _Beside(mesh)
        assert ((number, 0) in loads.open_side) == (not all(beside.shown(name, frames[number]) for name in found.elements[number]))


def test_a_side_with_half_of_it_covered_is_open():
    from types import SimpleNamespace
    square = lambda x, y, size: [(x, y, 0.), (x + size, y, 0.), (x + size, y + size, 0.), (x, y + size, 0.)]
    places, elements = [], {}

    def add(name, corners):
        for place in corners:
            if place not in places:
                places.append(place)
        elements[name] = tuple(places.index(place) for place in corners)
    middles = [(1., 0., 0.), (2., 1., 0.), (1., 2., 0.), (0., 1., 0.)]
    add(1, square(0., 0., 2.) + middles)
    for name, corner in ((2, (-2., 0.)), (3, (2., 0.)), (4, (0., -2.))):
        add(name, square(*corner, 2.))
    add(5, square(0., 2., 1.))
    frame = SimpleNamespace(origin=np.zeros(3), along=np.array([1., 0, 0]), across=np.array([0, 1., 0]), normal=np.array([0, 0, 1.]), width=2.)
    mesh = lambda: SimpleNamespace(quads=elements, tris={}, nodes=dict(enumerate(places)))
    assert not _Beside(mesh()).shown(1, frame)
    add(6, square(1., 2., 1.))
    assert _Beside(mesh()).shown(1, frame)


def test_the_estimate_by_hand():
    project, mesh, found, frames, number, make = strips()
    own, sides = found.elements[number], defaultdict(set)
    for name in mesh.elements_of_face[project.ground]:
        nodes = mesh.quads[name][:4]
        for pair in zip(nodes, (*nodes[1:], nodes[0])):
            sides[frozenset(pair)].add(name)
    beside = sorted(set().union(*(users for users in sides.values() if users & set(own))) - set(own))
    assert len(beside) >= 2
    pressures = {**dict.fromkeys(mesh.elements_of_face[project.ground], 9e5), **dict.fromkeys(own, 1e4), **dict.fromkeys(beside, 1.2e4), beside[0]: 3e4, beside[1]: 7e3}
    loads = make(LoadCase("given", wet_pressures=[WetPressure(mapping=pressures, mapping_key="element")]))
    assert abs(loads.pressure[number, 0]) == pytest.approx(.01) and loads.beyond[number, 0] == pytest.approx(.02) and not loads.slopes[3, :, number, 0].any()


def test_a_dry_panel_beside_a_wet_one_can_have_pressure_at_its_side():
    project, mesh, found, frames, number, make = strips()
    own = set(found.elements[number])
    loads = make(LoadCase("given", wet_pressures=[WetPressure(mapping={name: 0. if name in own else 1e4 for name in mesh.elements_of_face[project.ground]}, mapping_key="element")]),
                 LoadCase("dry", wet_pressures=[WetPressure(mapping=dict.fromkeys(own, 0.), mapping_key="element")]))
    assert loads.pressure[number, 0] == 0 and loads.beyond[number, 0] == pytest.approx(.01) and (number, 0) in loads.estimated
    assert loads.beyond[number, 1] == 0 and (number, 1) not in loads.estimated


def test_a_plate_with_nothing_beside_it_is_refused():
    """One row between two walls: no value beside it in its plane."""
    project, mesh, found, frames, number, make = floor()
    given, known = check_panels(project, found, frames, make(by_element(project, mesh, lambda x, y, z: 1e4), wet()))[number]
    assert given.reasons == (PER_ELEMENT,) and known.use is not None


def test_two_pressures_for_each_element_that_cancel():
    project, mesh, found, frames, number, make = floor()
    each = {element: 1e4 * (at + 1) for at, element in enumerate(found.elements[number])}
    parts = [WetPressure(mapping=each, mapping_key="element", scale=scale) for scale in (1., -1.)]
    loads = make(LoadCase("two", wet_pressures=parts), LoadCase("off", wet_pressures=[replace(parts[0], scale=0.)]))
    results = check_panels(project, found, frames, loads)[number]
    assert results[0].use == results[1].use is not None and not loads.estimated


def test_a_pressure_that_cannot_be_evaluated_again_refuses_its_own_panels_only():
    project, mesh, found, frames, number, make = floor()
    wall = next(face for face in project.geometry.faces if face != project.ground)
    project.add_wet_surface(WetSurface(ref=EntityRef("face", wall), name="wall", fluid_side="positive_normal"))
    upright = next(at for at, panel in enumerate(found.panels) if panel.cells[0][0] == wall)
    loads = make(wet("10000/(z*z)", surfaces=(project.wet_surfaces[-1].id,)))        # z = 0 at the lower side of the wall
    assert upright in loads.one_row and any("evaluated again" in why for why in loads.case_reasons[upright, 0])
    assert not loads.case_reasons.get((number, 0)) and loads.pressure[number, 0] == 0


def test_a_pressure_with_the_factor_zero_is_no_pressure():
    project, mesh, found, frames, number, make = floor()
    loads = make(wet("10000/(y*y)", scale=0.))                  # at y = 0 it cannot be evaluated
    assert not loads.case_reasons and loads.pressure[number, 0] == 0


def test_a_direction_that_is_not_clear_refuses_its_own_panels_only():
    project, mesh, found, frames, number, make = floor()
    upright = next(at for at, panel in enumerate(found.panels) if panel.cells[0][0] != project.ground)
    middle = tuple(frames[upright].origin)                      # in the plane of the wall
    project.add_wet_surface(WetSurface(ref=EntityRef("face", found.panels[upright].cells[0][0]), name="wall", fluid_side="away_from_point",
                                       interior_point=middle))
    loads = make(wet("10000*(z+0.25)**2*(z-0.25)**2", surfaces=(project.wet_surfaces[-1].id,)))        # 0 in the middle of each element
    assert not loads.case_reasons.get((number, 0)) and loads.pressure[number, 0] == 0
    assert any("evaluated again" in why for why in loads.case_reasons[upright, 0])


@pytest.mark.parametrize("size, order", [(2., "linear"), (.6, "linear"), (1., "quadratic")])
def test_the_change_of_the_stress_is_that_of_statics(size, order):
    """One panel cut out, under a moment in its plane at both ends.  The stress in the Gauss points of these linear elements is up to
    17 % too low."""
    project, mesh, found, frames, number, _make = floor(size=size, order=order)
    built, frame, own = build_fe_model(project, mesh), frames[number], found.elements[number]
    axes, nodes = np.stack((frame.along, frame.across)).T, sorted({node for name in own for node in mesh.quads[name]})
    middle, at = frame.origin + axes @ (np.array([frame.length, frame.width]) / 2), {node: 6 * row for row, node in enumerate(nodes)}
    stiffness, force = np.zeros((6 * len(nodes),) * 2), np.zeros(6 * len(nodes))
    for name in own:
        element = built.fe_model.mesh.elements[name]
        dofs = np.concatenate([at[node] + np.arange(6) for node in element.node_ids])
        stiffness[np.ix_(dofs, dofs)] += np.asarray(element.compute_stiffness_matrix(built.fe_model.mesh, built.fe_model.materials[element.material_name]))
    for node in nodes:
        x, y = (mesh.nodes[node] - middle) @ axes
        if abs(abs(x) - frame.length / 2) < 1e-6 and abs(abs(y) - frame.width / 2) < 1e-6:
            force[at[node]:at[node] + 3] = frame.along * np.sign(x * y) * 100e6 * found.panels[number].thickness * frame.width / 6
    moved = np.linalg.pinv(stiffness, rcond=1e-12) @ force
    assert np.abs(stiffness @ moved - force).max() < 1e-9 * np.abs(force).max()
    every = np.zeros((6 * len(mesh.nodes), 1))
    for node in nodes:
        every[built.node_dofs(node), 0] = moved[at[node]:at[node] + 6]
    loads = panel_loads(MembraneOperator(built, found, frames), found, frames, every, [built.load_case], mesh)
    assert abs(loads.slopes[0, 1, number, 0]) == pytest.approx(200., rel=1e-6)


def test_a_peak_between_the_two_sides_counts():
    project, mesh, found, frames, number, make = floor()
    for place in (.075, .15, .225, .3):
        loads = make(wet(f"600000*max(0, 1 - abs(y - {place})/0.04)"))
        assert abs(loads.pressure[number, 0]) + np.abs(loads.slopes[3, :, number, 0]).sum() / 2 + loads.beyond[number, 0] >= .6 - 1e-9


def test_the_solver_gets_an_untouched_load_case():
    """Anything added to it switches off the solver's fast assembly of the loads."""
    from anyfesolver.boundary import LoadCase as SolverCase
    project, mesh, *_rest = floor()
    plate = Pressure(EntityRef("face", project.ground), 2e3)
    made = _build_load_case(project, mesh, LoadCase("all", pressures=[plate], wet_pressures=wet().wet_pressures))
    assert set(vars(made)) == set(vars(SolverCase("empty")))


def test_the_notes_end_with_their_load_case():
    import gc
    from anyfem import panel_pressure
    project, mesh, *_rest = floor()
    made = _build_load_case(project, mesh, wet())
    assert len(panel_pressure.sources(made)) == 1 and not panel_pressure.sources(copy(made))
    before = len(panel_pressure._SOURCES)
    del made
    gc.collect()
    assert len(panel_pressure._SOURCES) == before - 1


def test_a_copy_of_a_load_case_is_refused_with_its_reason():
    project, mesh, found, frames, number, _make = floor()
    built, case = build_fe_model(project, mesh), copy(_build_load_case(project, mesh, wet()))
    loads = panel_loads(MembraneOperator(built, found, frames), found, frames, np.zeros((6 * len(mesh.nodes), 1)), [case], mesh)
    assert check_panels(project, found, frames, loads)[number][0].reasons == (NOT_NOTED,)


def test_a_pressure_that_was_changed_is_refused():
    project, mesh, found, frames, number, _make = floor()
    built, case = build_fe_model(project, mesh), _build_load_case(project, mesh, wet())
    operator = MembraneOperator(built, found, frames)
    result = lambda item: check_panels(project, found, frames, panel_loads(operator, found, frames, np.zeros((6 * len(mesh.nodes), 1)), [item], mesh))[number][0]
    assert result(case).use is not None
    for change in (1.0001, float("nan")):
        other = copy(case)
        other.pressure_loads = {**case.pressure_loads, found.elements[number][1]: case.pressure_loads[found.elements[number][1]] * change}
        assert result(other).use is None
    project.wet_surfaces.clear()                                # what was solved stays known
    assert result(case).use is not None


def test_more_rows_do_not_read_the_loads_again(monkeypatch):
    project, mesh, found, frames, number, make = floor(size=.2)
    monkeypatch.setattr("anyfem.panel_buckling.pressure_over", lambda *_args: pytest.fail("not for more than one row"))
    ends = sorted(edges(make(wet()), number)[:2])
    assert ends == pytest.approx([-13., -10.], rel=1e-9)


@pytest.mark.parametrize("load, along", [(wet(), 0.), (LoadCase("none"), 60.)])
def test_10_percent_is_added_for_linear_elements_and_said(load, along):
    results = {}
    for order in ("linear", "quadratic"):
        project, _mesh, found, frames, number, make = floor(order=order)
        loads = make(load)
        loads.along[number] = along
        assert (number in loads.linear) == (order == "linear")
        results[order], = check_panels(project, found, frames, loads)[number]
        for factor in (1., 2.):             # a combination keeps it
            assert (number in combined(loads, [[factor]]).linear) == (order == "linear")
    linear, quadratic = results["linear"], results["quadratic"]
    assert quadratic.before is None and linear.before == pytest.approx(quadratic.use, rel=1e-9) and linear.use == linear.before * 1.1
    assert max(linear.checks.values()) == linear.before                         # the checks keep their own values
    note, = (note for note in linear.notes if "added" in note)
    assert note == (f"10% is added to the usage factor, from {linear.before:.3f} to {linear.use:.3f}: with one row of linear elements over the "
                    "panel the calculated stresses can be too low")


def test_more_rows_of_linear_elements_add_nothing():
    project, _mesh, found, frames, number, make = floor(size=.2, order="linear")
    result, = check_panels(project, found, frames, make(wet()))[number]
    assert result.use > 0 and result.before is None and not any("added" in note for note in result.notes)


@pytest.mark.parametrize("order, only", [("linear", None), ("quadratic", None), ("linear", 1), ("quadratic", 1)])
def test_one_row_with_triangles_is_checked(order, only):
    """With 6 nodes as elements with 8 nodes; with 3 nodes, one is enough, never as an ordinary pass (owner, 2026-12-30)."""
    results = {}
    for cut_up in (False, True):
        if cut_up:
            project, mesh, found, frames, number = triangles(order, only)
        else:
            project, mesh, found, frames, number, _make = floor(order=order)
        built = build_fe_model(project, mesh)
        moved = np.zeros((6 * len(mesh.nodes), 1))                          # a constant strain: all elements show it exactly
        for node, place in mesh.nodes.items():
            moved[built.node_dofs(node)[:3], 0] = -2e-4 * (np.array(place) @ frames[number].along) * frames[number].along
        loads = panel_loads(MembraneOperator(built, found, frames), found, frames, moved, [built.load_case], mesh)
        assert not loads.coarse and number in loads.one_row and (number in loads.linear) == (order == "linear")
        assert (number in loads.three_nodes) == (cut_up and order == "linear") == (number in combined(loads, [[.5], [1.]]).three_nodes)
        results[cut_up], = check_panels(project, found, frames, loads)[number]
    plain, made = results[False], results[True]
    assert made.use == pytest.approx(plain.use, rel=1e-6) and made.use > .01 and made.governs == plain.governs
    assert (made.before is None) == (order == "quadratic") and not plain.uncertain and UNCERTAIN not in plain.warnings
    assert made.uncertain == (UNCERTAIN in made.warnings) == (order == "linear")


def test_something_between_the_sides_is_seen_with_one_row_too():
    """A support on the whole plate: the nodes in the middle of the elements' sides are between the panel's sides."""
    project = floor()[0]
    project.add_support(Support("pillar", EntityRef("face", project.ground), {"uz": 0.}))
    project.set_element_order("quadratic")
    mesh = project.generate_mesh(target_size=1.)
    found, built = mesh._anyfem_panels, build_fe_model(project, mesh)
    frames = panel_frames(project, found)
    loads = panel_loads(MembraneOperator(built, found, frames), found, frames, np.zeros((6 * len(mesh.nodes), 1)), [built.load_case], mesh)
    number = next(number for number, frame in enumerate(frames) if frame is not None and abs(frame.normal[2]) > .5)
    result, = check_panels(project, found, frames, loads)[number]
    assert result.use is None and "between its sides" in " ".join(result.reasons)


def lifting(project, ground, surfaces=2):
    """Two equal fields on a floor, no pressure in the middle of the elements and 600 kPa at the sides; the fluid is above."""
    project.wet_surfaces[:] = [WetSurface(EntityRef("face", ground), fluid_side="away_from_point", interior_point=(0, 0, 1)) for _ in range(surfaces)]
    return LoadCase("q", wet_pressures=[WetPressure(expression="1000000*(y-0.3)", surfaces=(item.id,)) for item in project.wet_surfaces])


def test_an_edited_wet_surface_does_not_change_a_result():
    project, mesh, found, frames, number, _make = floor()
    case = lifting(project, project.ground)
    built = build_fe_model(project, mesh, load_case=case)
    operator, results = MembraneOperator(built, found, frames), []
    for height in (1, -1):
        project.wet_surfaces[0].interior_point[2] = height
        loads = panel_loads(operator, found, frames, np.zeros((6 * len(mesh.nodes), 1)), [built.load_case], mesh)
        results.append(check_panels(project, found, frames, loads)[number][0])
    assert results[0].use == results[1].use > 1 and results[1].inputs["pressure"] == pytest.approx(.6)


def test_an_edited_pressure_does_not_change_a_result():
    project, mesh, found, frames, number, make = floor()
    project.wet_surfaces[:] = [WetSurface(EntityRef("face", project.ground)) for _ in range(2)]
    given = {project.ground: 1e5}
    case = LoadCase("q", wet_pressures=[WetPressure(mapping=given, surfaces=(item.id,)) for item in project.wet_surfaces])
    built = build_fe_model(project, mesh, load_case=case)
    before = sources(built.load_case)
    case.wet_pressures[0].mapping[project.ground] = 9e5
    assert sources(built.load_case) == before
    loads = panel_loads(MembraneOperator(built, found, frames), found, frames, np.zeros((6 * len(mesh.nodes), 1)), [built.load_case], mesh)
    result = check_panels(project, found, frames, loads)[number][0]
    assert result.use is not None and result.inputs["pressure"] == pytest.approx(.2)


@pytest.mark.parametrize("size", [1., .2])
@pytest.mark.parametrize("broken", ["__copy__", "__deepcopy__", "note"])
def test_a_note_that_cannot_be_made_does_not_stop_the_build(broken, size, monkeypatch):
    """The build of a model does not depend on the check of its panels; a pressure that was not noted refuses it."""
    def fail(*_given):
        raise RuntimeError("no copy")

    project, mesh, found, frames, number, _make = floor(size=size)
    surface = type("Own", (WetSurface,), {broken: fail})(EntityRef("face", project.ground))
    project.wet_surfaces[:] = [surface]
    case = LoadCase("q", wet_pressures=[WetPressure(value=1000., surfaces=(surface.id,))])
    if broken == "note":
        monkeypatch.setattr("anyfem.panel_pressure._surface", fail)
    built = build_fe_model(project, mesh, load_case=case)
    assert all(built.load_case.pressure_loads[element] == -1000. for element in found.elements[number])
    loads = panel_loads(MembraneOperator(built, found, frames), found, frames, np.zeros((6 * len(mesh.nodes), 1)), [built.load_case], mesh)
    result = check_panels(project, found, frames, loads)[number][0]
    assert (result.use is None and "evaluated again" in result.reasons[0]) if broken == "note" else result.use is not None


def highest(loads, number, case):
    return abs(loads.pressure[number, case]) + np.abs(loads.slopes[3, :, number, case]).sum() / 2 + loads.beyond[number, case]


def flat_mesh(places, rows, split=(), turned=()):
    """Elements between these places along x and y, numbered along x first; some as two triangles, some with the normal turned."""
    nodes = {one * 100 + two: np.array([x, y, 0.]) for one, y in enumerate(rows) for two, x in enumerate(places)}
    quads, tris, number = {}, {}, 0
    for one in range(len(rows) - 1):
        for two in range(len(places) - 1):
            corners = [one * 100 + two, one * 100 + two + 1, one * 100 + two + 101, one * 100 + two + 100]
            corners = corners[::-1] if number in turned else corners
            if number in split:
                tris[number], tris[1000 + number] = tuple(corners[:3]), (corners[0], *corners[2:])
            else:
                quads[number] = tuple(corners)
            number += 1
    return SimpleNamespace(nodes=nodes, quads=quads, tris=tris)


@pytest.mark.parametrize("places, rows, own, split, turned", [
    ((0, 1, 2, 3), (0, .6, 1.2, 1.8), (3, 4, 5), (), ()),                                    # nothing beyond the ends
    ((0, 1, 2, 3), (0, .6, 1.2), (0, 1, 2), (), ()),                                        # nor at one side
    ((0, 1, 2, 3, 4, 5), (0, .6, 1.2, 1.8), (6, 7, 8), (), ()),
    ((0, .3, 1.6, 2, 3), (0, .6, .7, 1.9), (0, 1, 2, 3), (), ()),                              # narrow elements beside it
    ((-.1, 0, 1.4, 3, 3.1), (-.1, 0, .6, .75), (5, 6), (), ()),
    ((0, 1, 2, 3), (0, .6, 1.2, 1.8), (3, 4, 5), (), (1, 4, 8)),                             # normals the other way
    ((0, 1, 2, 3), (0, .6, 1.2, 1.8), (3, 4, 5), (0, 1, 7), (1, 6)),                         # triangles beside it
])
def test_the_estimate_is_never_below_a_pressure_that_varies_evenly(places, rows, own, split, turned):
    mesh, beside = flat_mesh(places, rows, split, turned), None
    corners = np.array([mesh.nodes[node] for name in own for node in mesh.quads[name]])
    low, high = corners.min(axis=0), corners.max(axis=0)
    frame, beside = PanelFrame(low, *np.eye(3), high[0] - low[0], high[1] - low[1]), _Beside(mesh)
    area = np.array([polygon_measures(element_corners(mesh, name), low)[0][2] for name in own])
    for level, along, across in ((0, 4500, 0), (0, 0, 9000), (1e4, 3000, -8000), (0, -2000, 5000), (5e3, 0, 0)):
        def value(name):
            corners = element_corners(mesh, name)
            x, y, _z = corners.mean(axis=0)
            return (level + along * x + across * y) * np.sign(polygon_measures(corners, low)[0][2])
        rest = {name: value(name) for name in (*mesh.quads, *mesh.tris)}
        own_values = np.array([rest[name] for name in own]) * np.sign(area)
        mean = own_values @ np.abs(area) / np.abs(area).sum()
        most = _estimated_pressure(rest, beside, frame, own, mean / 1e6)
        ends = [level + along * x + across * y for x in (low[0], high[0]) for y in (low[1], high[1])]
        true = max(max(ends) - mean, mean - min(ends)) / 1e6
        assert most >= true * (1 - 1e-9) - 1e-15 and (along or across or most == pytest.approx(0, abs=1e-12))


def test_a_mesh_with_one_row_each_way_and_nothing_beside_it_shows_no_change():
    mesh = flat_mesh((0, 1, 2, 3), (0, .6))
    frame = PanelFrame(np.zeros(3), *np.eye(3), 3., .6)
    assert _estimated_pressure(dict.fromkeys(mesh.quads, 1e4), _Beside(mesh), frame, (0, 1, 2), .01) is None
    assert _estimated_pressure(dict.fromkeys(mesh.quads, 0.), _Beside(mesh), frame, (0, 1, 2), 0.) == 0


def test_a_plate_at_a_small_angle_does_not_show_the_pressure():
    mesh = flat_mesh((0, 1, 2, 3), (0, .6, 20.6))
    for node in range(200, 204):
        mesh.nodes[node][2] = 20 * np.sin(np.radians(.05))
    frame = PanelFrame(np.zeros(3), *np.eye(3), 3., .6)
    assert _estimated_pressure({name: 1e4 + 1e3 * name for name in mesh.quads}, _Beside(mesh), frame, (0, 1, 2), .011) is None


def test_the_end_of_a_plate_under_a_pressure_for_each_element():
    """No element beyond the end, where the pressure is highest."""
    project, mesh, found, frames, number, make = strips()
    axis = int(np.argmax(np.abs(frames[number].along)))
    loads = make(by_element(project, mesh, lambda *place: 4500 * place[axis]), wet(f"4500*{'xyz'[axis]}"))
    given, known = check_panels(project, found, frames, loads)[number]
    assert (number, 0) in loads.estimated and highest(loads, number, 0) >= highest(loads, number, 1) * (1 - 1e-9) and given.use >= known.use * (1 - 1e-9)


def test_a_field_beside_a_pressure_for_each_element_keeps_its_own_change():
    """High between the middles of the elements, where neither the solver nor the elements show it."""
    project, mesh, found, frames, number, make = strips()
    middle = frames[number].origin + frames[number].along * frames[number].length / 2 + frames[number].across * frames[number].width / 2
    axis, half = int(np.argmax(np.abs(frames[number].across))), frames[number].width / 2
    text = f"1e4 + 4e4*(({'xyz'[axis]} - {float(middle[axis])!r})/{float(half)!r})**2"
    field = wet(text).wet_pressures[0]
    each = lambda value: by_element(project, mesh, lambda *place: value).wet_pressures[0]
    loads = make(LoadCase("field", wet_pressures=[field]), LoadCase("zero", wet_pressures=[field, each(0.)]), LoadCase("small", wet_pressures=[each(1.), field]))
    alone, zero, small = check_panels(project, found, frames, loads)[number]
    assert highest(loads, number, 0) > .045 and zero.use == pytest.approx(alone.use, rel=1e-9) and small.use == pytest.approx(alone.use, rel=1e-3)
    assert small.use >= alone.use and ESTIMATED in small.notes and ESTIMATED not in alone.notes + zero.notes


@pytest.mark.parametrize("change", [lambda value: value * .01, lambda value: value * 1.0001, lambda value: 0.])
def test_a_solved_pressure_for_each_element_that_was_changed_is_refused(change):
    project, mesh, found, frames, number, _make = strips()
    built, case = build_fe_model(project, mesh), _build_load_case(project, mesh, by_element(project, mesh, lambda x, y, z: 1e4 + 1e3 * y))
    operator = MembraneOperator(built, found, frames)
    result = lambda: check_panels(project, found, frames, panel_loads(operator, found, frames, np.zeros((6 * len(mesh.nodes), 1)), [case], mesh))[number][0]
    assert result().use is not None
    for element in case.pressure_loads:
        case.pressure_loads[element] = change(case.pressure_loads[element])
    assert result().reasons == (CHANGED,)


@pytest.mark.parametrize("last", [False, True])
def test_a_field_that_cannot_be_evaluated_refuses_in_any_order(last):
    project, mesh, found, frames, number, make = strips()
    axis, frame = int(np.argmax(np.abs(frames[number].across))), frames[number]
    side = float(frame.origin[axis])
    parts = [wet(f"1000/({'xyz'[axis]} - {side!r})**2").wet_pressures[0], by_element(project, mesh, lambda x, y, z: 1e4).wet_pressures[0]]
    result = check_panels(project, found, frames, make(LoadCase("both", wet_pressures=parts[::-1] if last else parts)))[number][0]
    assert result.use is None and "evaluated again" in result.reasons[0]


def test_a_pressure_that_cannot_be_noted_refuses_only_where_it_acts():
    project, mesh, found, frames, number, _make = floor()
    wall = next(face for face in project.geometry.faces if face != project.ground)
    project.add_wet_surface(WetSurface(EntityRef("face", wall), "wall"))

    class Field:
        def __init__(self, field):
            self.field = field

        def __getattr__(self, name):
            return getattr(self.__dict__["field"], name)

        def __deepcopy__(self, memo):
            raise RuntimeError("no copy")

    class Own(WetPressure):
        @property
        def field(self):
            return Field(super().field)

    case = LoadCase("wall", wet_pressures=[Own(value=1000., surfaces=(project.wet_surfaces[-1].id,)), WetPressure(value=500., surfaces=(project.wet_surfaces[0].id,))])
    built = build_fe_model(project, mesh)
    made = _build_load_case(project, mesh, case)
    loads = panel_loads(MembraneOperator(built, found, frames), found, frames, np.zeros((6 * len(mesh.nodes), 1)), [made], mesh)
    results = check_panels(project, found, frames, loads)
    assert results[number][0].use is not None
    walls = [at for at, panel in enumerate(found.panels) if any(face == wall for face, _cell in panel.cells)]
    assert walls and all("evaluated again" in " ".join(loads.case_reasons.get((at, 0), ())) for at in walls if at in loads.one_row)


def test_the_note_of_the_estimate_needs_the_estimate():
    project, mesh, found, frames, number, make = strips()
    loads = make(by_element(project, mesh, lambda x, y, z: 1e4 + 2e4 * y))
    for variation in (True, False):
        assert (ESTIMATED in check_panels(project, found, frames, loads, variation=variation)[number][0].notes) == variation


def test_the_fields_of_the_loads_keep_their_order():
    """Earlier ones stay in place, because they can be given by position."""
    assert [item.name for item in fields(PanelLoads)][-7:] == ["linear", "one_row", "own", "four_nodes", "estimated", "three_nodes", "open_side"]


@pytest.mark.parametrize("ends", [(-1, 3), ()])
@pytest.mark.parametrize("outer", [(1.75, .25), (.25, 1.75), (1, 1)])
@pytest.mark.parametrize("along, across", [(1, 2), (1, -2), (-1, 2), (-3, .5), (0, 1), (1, 0)])
def test_the_estimate_reaches_the_corners_of_skewed_elements(along, across, outer, ends):
    """Two in the panel, and the side between them runs from 1.75 m to .25 m."""
    lines = {-1: outer[0], 0: 1.75, 1: .25, 2: outer[1]}
    nodes = {100 * (row + 1) + at: np.array([x, float(row), 0.]) for row, seam in lines.items() for at, x in enumerate(sorted((*ends, 0, seam, 2)))}
    count, first = 2 + len(ends), len(ends) // 2
    quads = {count * row + at: (100 * row + at, 100 * row + at + 1, 100 * row + at + 101, 100 * row + at + 100) for row in range(3) for at in range(count)}
    mesh = SimpleNamespace(nodes=nodes, quads=quads, tris={})
    frame, own = PanelFrame(np.zeros(3), *np.eye(3), 2., 1.), (count + first, count + first + 1)
    value = lambda x, y: 1e4 * (4 + along * x + across * y)
    rest = {name: value(*element_corners(mesh, name).mean(axis=0)[:2]) for name in quads}
    areas = [np.linalg.norm(polygon_measures(element_corners(mesh, name), np.zeros(3))[0]) for name in own]
    mean = np.average([rest[name] for name in own], weights=areas)
    corners = [value(x, y) for x in (0, 2) for y in (0, 1)]
    assert _estimated_pressure(rest, _Beside(mesh), frame, own, mean / 1e6) * 1e6 >= max(max(corners) - mean, mean - min(corners)) * (1 - 1e-9)


def test_a_narrow_plate_at_a_small_angle_does_not_show_the_pressure():
    mesh = flat_mesh((0, 1, 2, 3), (0, .6, .65))
    for node in range(200, 204):
        mesh.nodes[node][2] = .05 * np.sin(np.radians(.05))
    frame, values = PanelFrame(np.zeros(3), *np.eye(3), 3., .6), {name: 1e4 + 1e3 * name for name in mesh.quads}
    assert _estimated_pressure(values, _Beside(mesh), frame, (0, 1, 2), .011) is None
    for node in range(200, 204):
        mesh.nodes[node][2] = 1e-9                                                              # as rounded coordinates
    assert _estimated_pressure(values, _Beside(mesh), frame, (0, 1, 2), .011) is not None


def test_a_pressure_for_each_element_beside_a_panel_counts_whether_the_panel_is_in_its_scope_or_not():
    """The solver gets the same pressures."""
    project, mesh, found, frames, number, make = strips()
    own = set(found.elements[number])
    whole = by_element(project, mesh, lambda x, y, z: 14e3)
    mapping = whole.wet_pressures[0].mapping
    zero = LoadCase("zero", wet_pressures=[replace(whole.wet_pressures[0], surfaces=(project.wet_surfaces[0].id,), mapping={name: 0. if name in own else value for name, value in mapping.items()})])
    rest = {name: value for name, value in mapping.items() if name not in own}
    project.mesh_numbering = replace(project.mesh_numbering, active_mesh_id="this")
    region = region_from_selection(project, "others", tuple(MeshEntityRef("element", name) for name in rest), "element", mesh_id="this")
    project.regions.add(region)
    project.add_wet_surface(replace(project.wet_surfaces[0], id="others", name="others", region=RegionRef(region.id)))
    part = LoadCase("part", wet_pressures=[replace(whole.wet_pressures[0], mapping=rest, surfaces=("others",))])
    one, two = check_panels(project, found, frames, make(zero, part))[number]
    assert one.use > 0 and ESTIMATED in one.notes and two.use == pytest.approx(one.use, rel=1e-9) and ESTIMATED in two.notes


@pytest.mark.parametrize("names", [("map", "field"), ("field", "map")])
def test_a_combination_with_a_pressure_for_each_element_in_any_order(names):
    project, mesh, found, frames, number, _make = strips()
    each = by_element(project, mesh, lambda x, y, z: 1e4 + 1e3 * y)
    for name, case in (("map", each), ("field", wet("5000"))):
        project.load_cases[name] = replace(case, name=name)
    project.combinations["both"] = Combination("both", {name: 1. for name in names})
    built = build_fe_model(project, mesh)
    made = _build_combination(project, mesh, built.fe_model, "both", _register=False)
    single = _build_load_case(project, mesh, LoadCase("one", wet_pressures=[each.wet_pressures[0], wet("5000").wet_pressures[0]]))
    loads = panel_loads(MembraneOperator(built, found, frames), found, frames, np.zeros((6 * len(mesh.nodes), 4)),
                        [made, single, *(_build_load_case(project, mesh, project.load_cases[name]) for name in ("map", "field"))], mesh)
    both, one, only_map, only_field = check_panels(project, found, frames, loads)[number]
    assert both.use == pytest.approx(one.use, rel=1e-12) and both.use > max(only_map.use, only_field.use) * 1.1


def test_a_field_is_needed_beside_the_panel_only_in_the_middle_of_an_element():
    """It has no value at the far side of the elements beside it, and the solver does not need one there."""
    project, mesh, found, frames, number, make = strips()
    axis, frame = int(np.argmax(np.abs(frames[number].across))), frames[number]
    near = [element_corners(mesh, name)[:, axis] for at in range(len(found.panels)) if at != number for name in found.elements[at]]
    side = max(float((frame.origin + frame.across * frame.width)[axis]), float(frame.origin[axis]))
    far = float(min(corners.max() for corners in near if corners.min() > side - 1e-6))
    parts = [wet(f"1000/({'xyz'[axis]} - {far!r})**2").wet_pressures[0], by_element(project, mesh, lambda x, y, z: 1e4).wet_pressures[0]]
    result = check_panels(project, found, frames, make(LoadCase("both", wet_pressures=parts)))[number][0]
    assert result.use is not None and ESTIMATED in result.notes


def element_scope(project, name, elements):
    """A wet surface of these elements of the floor."""
    project.mesh_numbering = replace(project.mesh_numbering, active_mesh_id="this")
    region = region_from_selection(project, name, tuple(MeshEntityRef("element", element) for element in elements), "element", mesh_id="this")
    project.regions.add(region)
    project.add_wet_surface(replace(project.wet_surfaces[0], id=name, name=name, region=RegionRef(region.id)))
    return region


def test_a_scope_that_is_edited_after_the_solve_changes_nothing():
    """A field and an opposite value for each element: the solver's pressure is zero in the middle of each."""
    project, mesh, found, frames, number, _make = strips()
    built, names = build_fe_model(project, mesh), sorted(name for elements in found.elements for name in elements)
    region = element_scope(project, "all", names)
    against = by_element(project, mesh, lambda x, y, z: -4e4 - 8e4 * y).wet_pressures[0]
    parts = [replace(item, surfaces=("all",)) for item in (wet("4e4 + 8e4*y").wet_pressures[0], against)]
    case = _build_load_case(project, mesh, LoadCase("both", wet_pressures=parts))
    operator = MembraneOperator(built, found, frames)
    result = lambda: check_panels(project, found, frames, panel_loads(operator, found, frames, np.zeros((6 * len(mesh.nodes), 1)), [case], mesh))[number][0]
    before = result().use
    far = found.elements[max((at for at in range(len(found.panels)) if at != number), key=lambda at: np.linalg.norm(frames[at].origin - frames[number].origin))]
    left = region_from_selection(project, "all", tuple(MeshEntityRef("element", name) for name in far), "element", mesh_id="this")
    project.regions.replace(replace(left, id=region.id))
    assert before > 1 and result().use == before


def test_a_triangle_with_its_middle_beside_the_end_of_the_side():
    nodes = {name: np.array([*place, 0.]) for name, place in {1: (0., 0.), 2: (3., 0.), 3: (1., 1.), 4: (0., 1.), 5: (4., 0.), 6: (4., 1.), 7: (5., 2.5), 8: (3., -1.), 9: (4., -1.)}.items()}
    mesh = SimpleNamespace(nodes=nodes, quads={1: (1, 2, 3, 4), 2: (2, 5, 6, 3), 4: (8, 9, 5, 2)}, tris={3: (4, 3, 7)})
    value = lambda x, y: 1e3 * (10 + x + 2 * y)
    rest = {name: value(*element_corners(mesh, name).mean(axis=0)[:2]) for name in (1, 2, 3, 4)}
    areas = [np.linalg.norm(polygon_measures(element_corners(mesh, name), np.zeros(3))[0]) for name in (1, 2)]
    mean = np.average([rest[1], rest[2]], weights=areas)
    corners = [value(x, y) for x in (0, 4) for y in (0, 1)]
    most = _estimated_pressure(rest, _Beside(mesh), PanelFrame(np.zeros(3), *np.eye(3), 4., 1.), (1, 2), mean / 1e6) * 1e6
    assert max(max(corners) - mean, mean - min(corners)) * (1 - 1e-9) <= most < 2e4


def test_a_pressure_for_each_element_far_away_changes_nothing():
    """And a field beside the panel that cannot be noted stays without influence."""
    project, mesh, found, frames, number, _make = strips()
    distance = lambda at: np.linalg.norm((frames[at].origin - frames[number].origin))
    others = sorted((at for at in range(len(found.panels)) if at != number), key=distance)
    element_scope(project, "near", [name for at in others[:-1] for name in found.elements[at]])
    element_scope(project, "far", found.elements[others[-1]])

    class Own(WetPressure):
        @property
        def field(self):
            raise RuntimeError("no copy")

    near = Own(value=1000., surfaces=("near",))
    far = WetPressure(mapping={name: 2000. for name in found.elements[others[-1]]}, mapping_key="element", surfaces=("far",))
    built = build_fe_model(project, mesh)
    field = WetPressure(value=1000., surfaces=("near",))
    cases = [_build_load_case(project, mesh, LoadCase(str(at), wet_pressures=parts)) for at, parts in enumerate(([field], [field, far]))]
    for case, parts in zip(cases, ([near], [near, far])):           # the notes of a pressure that ANYfem solved with, but cannot copy
        from anyfem import panel_pressure
        panel_pressure._SOURCES.pop(id(case))
        panel_pressure.note_wet_pressures(project, LoadCase("again", wet_pressures=parts), 1., case, lambda _case, _load: 1.)
        panel_pressure.note_complete(case)
    loads = panel_loads(MembraneOperator(built, found, frames), found, frames, np.zeros((6 * len(mesh.nodes), 2)), cases, mesh)
    one, two = check_panels(project, found, frames, loads)[number]
    assert one.use is not None and two.use == one.use and ESTIMATED not in two.notes


def test_elements_beside_half_a_side_of_an_element_of_8_nodes_count():
    """Two smaller triangles at its middle node."""
    places = {1: (0., 0.), 2: (1., 0.), 3: (1., .6), 4: (0., .6), 5: (.5, 0.), 6: (1., .3), 7: (.5, .6), 8: (0., .3), 9: (.25, 1.), 10: (.75, 1.), 11: (1.4, .3), 12: (1.4, .8)}
    mesh = SimpleNamespace(nodes={name: np.array([*place, 0.]) for name, place in places.items()}, quads={1: (1, 2, 3, 4, 5, 6, 7, 8), 6: (2, 11, 12, 3)},
                           tris={2: (4, 7, 9), 3: (7, 3, 10)})
    frame, beside = PanelFrame(np.zeros(3), *np.eye(3), 1., .6), _Beside(mesh)
    assert [sorted(other for other, _corners in others) for others in beside.sides(1, frame)] == [[], [6], [2, 3], []]
    assert _estimated_pressure({1: 0., 2: 5e4, 3: 5e4, 6: 0.}, beside, frame, (1,), 0.) >= .05
    whole = _Beside(SimpleNamespace(nodes=mesh.nodes | {20: np.array([0., 1.2, 0.]), 21: np.array([1., 1.2, 0.]), 22: np.array([.5, 1.2, 0.]), 23: np.array([0., .9, 0.]), 24: np.array([1., .9, 0.])},
                                    quads={1: mesh.quads[1], 2: (4, 3, 21, 20, 7, 24, 22, 23)}, tris={}))
    assert [[other for other, _corners in others] for others in whole.sides(1, frame)] == [[], [], [2], []]              # once


def test_maps_that_cancel_leave_the_field_alone():
    project, mesh, found, frames, number, make = strips()
    field = wet("1000.1").wet_pressures[0]
    up, down = (by_element(project, mesh, lambda x, y, z: value).wet_pressures[0] for value in (1e5, -1e5))
    alone, both = check_panels(project, found, frames, make(LoadCase("field", wet_pressures=[field]), LoadCase("both", wet_pressures=[field, up, down])))[number]
    assert alone.use is not None and both.use == pytest.approx(alone.use, rel=1e-6) and ESTIMATED not in both.notes


def test_a_map_over_the_whole_floor_counts_only_where_it_has_a_value():
    project, mesh, found, frames, number, _make = strips()
    names = mesh.elements_of_face[project.ground]
    far = max((at for at in range(len(found.panels)) if at != number and set(found.elements[at]) <= set(names)),
              key=lambda at: np.linalg.norm(frames[at].origin - frames[number].origin))
    each = WetPressure(mapping={name: 2000. * (name in found.elements[far]) for name in names}, mapping_key="element", surfaces=(project.wet_surfaces[0].id,))
    case = _build_load_case(project, mesh, LoadCase("each", wet_pressures=[each]))
    from anyfem import panel_pressure
    assert panel_pressure.known_for_each_element(mesh, case) == set(found.elements[far])


@pytest.mark.parametrize("top", [(15., 2.), (20., 2.), (200., 2.)])
def test_two_elements_beside_an_element_show_the_change_in_both_directions(top):
    """A narrow one at one side, and a triangle whose middle is far along the other."""
    places = {1: (0., 0.), 2: (1., 0.), 3: (1., 1.), 4: (0., 1.), 5: (1.1, 0.), 6: (1.1, 1.), 7: top}
    mesh = SimpleNamespace(nodes={name: np.array([*place, 0.]) for name, place in places.items()}, quads={1: (1, 2, 3, 4), 2: (2, 5, 6, 3)}, tris={3: (4, 3, 7)})
    rest = {name: 1e3 * (10 + element_corners(mesh, name).mean(axis=0)[1]) for name in (1, 2, 3)}
    assert _estimated_pressure(rest, _Beside(mesh), PanelFrame(np.zeros(3), *np.eye(3), 1., 1.), (1,), rest[1] / 1e6) >= .0005 * (1 - 1e-9)


def test_a_map_beside_large_fields_that_cancel_keeps_its_value():
    project, mesh, found, frames, number, make = strips()
    each = by_element(project, mesh, lambda x, y, z: 6e4 + 1e4 * y).wet_pressures[0]
    against = [wet(text).wet_pressures[0] for text in ("1e14", "-1e14")]
    alone, three = check_panels(project, found, frames, make(LoadCase("map", wet_pressures=[each]), LoadCase("all", wet_pressures=[*against, each])))[number]
    assert alone.use > 1 and three.use == pytest.approx(alone.use, rel=1e-3)


def test_a_curved_element_beside_the_panel_does_not_show_the_pressure():
    """Its corners are in the plane, its middle nodes are not."""
    places = {1: (0, 0, 0), 2: (1, 0, 0), 3: (1, 1, 0), 4: (0, 1, 0), 5: (2, 0, 0), 6: (2, 1, 0), 7: (1, 2, 0), 8: (0, 2, 0), 9: (.5, 1, 0), 10: (1, 1.5, .2), 11: (.5, 2, .2), 12: (0, 1.5, .2)}
    nodes = {name: np.array(place, dtype=float) for name, place in places.items()}
    mesh = SimpleNamespace(nodes=nodes, quads={1: (1, 2, 3, 4), 2: (2, 5, 6, 3), 3: (4, 3, 7, 8, 9, 10, 11, 12)}, tris={})
    frame, rest = PanelFrame(np.zeros(3), *np.eye(3), 1., 1.), {1: 1e4, 2: 1e4, 3: 2e4}
    assert _estimated_pressure(rest, _Beside(mesh), frame, (1,), .01) is None
    for name in (10, 11, 12):
        nodes[name][2] = 0.
    assert _estimated_pressure(rest, _Beside(mesh), frame, (1,), .01) == pytest.approx(.01)


def area_middle(corners):
    """Of a flat element in the plane z = 0."""
    x, y = corners[:, 0], corners[:, 1]
    twice = x * np.roll(y, -1) - np.roll(x, -1) * y
    return np.array([((x + np.roll(x, -1)) * twice).sum(), ((y + np.roll(y, -1)) * twice).sum()]) / (3 * twice.sum())


@pytest.mark.parametrize("middle", [lambda corners: corners.mean(axis=0)[:2], area_middle])
def test_a_value_can_be_of_the_middle_of_the_corners_or_of_the_area(middle):
    """The field of a load is taken in the first, the pressure of waves in the second."""
    places = {1: (0., 0.), 2: (1., 0.), 3: (1., 1.), 4: (0., 1.), 5: (1.4, .15), 6: (1.4, .85), 7: (.85, 1.4), 8: (.15, 1.4)}
    mesh = SimpleNamespace(nodes={name: np.array([*place, 0.]) for name, place in places.items()}, quads={1: (1, 2, 3, 4), 2: (2, 5, 6, 3), 3: (4, 3, 7, 8)}, tris={})
    value = lambda x, y: 7e4 * (.25 + x + y)
    rest = {name: value(*middle(element_corners(mesh, name))) for name in mesh.quads}
    assert _estimated_pressure(rest, _Beside(mesh), PanelFrame(np.zeros(3), *np.eye(3), 1., 1.), (1,), rest[1] / 1e6) * 1e6 >= 7e4 * (1 - 1e-9)


def test_two_triangles_at_one_side_show_the_change_in_both_directions():
    places = {1: (0., 0.), 2: (1., 0.), 3: (1., 1.), 4: (0., 1.), 5: (.5, 0.), 6: (1., .5), 7: (.5, 1.), 8: (0., .5), 9: (.25, 1.6), 10: (.75, 1.6)}
    mesh = SimpleNamespace(nodes={name: np.array([*place, 0.]) for name, place in places.items()}, quads={1: (1, 2, 3, 4, 5, 6, 7, 8)}, tris={2: (4, 7, 9), 3: (7, 3, 10)})
    value = lambda x, y: 1e3 * (20 + 3 * x + 5 * y)
    rest = {name: value(*element_corners(mesh, name).mean(axis=0)[:2]) for name in (1, 2, 3)}
    assert _estimated_pressure(rest, _Beside(mesh), PanelFrame(np.zeros(3), *np.eye(3), 1., 1.), (1,), rest[1] / 1e6) * 1e6 >= 4e3 * (1 - 1e-9)


def test_maps_that_cancel_in_a_combination_have_no_note():
    project, mesh, found, frames, number, make = strips()
    each = by_element(project, mesh, lambda x, y, z: 6.25e4)
    result = check_panels(project, found, frames, combined(make(each, replace(each, name="again")), np.array([[1., -1.], [1., 0.]])))[number]
    assert result[0].use == 0 and ESTIMATED not in result[0].notes and ESTIMATED in result[1].notes


@pytest.mark.parametrize("size", [None, .2])
@pytest.mark.parametrize("module, name, known", [("prescribed_pressure", "PrescribedPressureHistory", False), ("wave_surface_pressure", "WaveSurfacePressureHistory", False),
                                                 ("floating_history", "FloatingCoupledLoadHistory", False), ("pressure_history", "MappedPressureHistory", True), (None, "Other", False)])
def test_a_pressure_that_reaches_the_solver_as_forces_is_refused(module, name, known, size):
    """The elements show none, and forces on the nodes can cancel.  Only the histories with a pressure for each element are taken."""
    from importlib import import_module
    from anyfem import panel_pressure
    if size:
        project, mesh, found, frames, number, _make = floor(size=size)
    else:
        project, mesh, found, frames, number, _make = strips()
    kind = type(name, (), {}) if module is None else getattr(import_module("anyloads." + module), name)
    load = SimpleNamespace(history=object.__new__(kind), mapping=None, mapping_key="face", scale=1., surfaces=(project.wet_surfaces[0].id,))
    built, case = build_fe_model(project, mesh), _build_load_case(project, mesh, LoadCase("nothing"))
    panel_pressure.note_wet_pressures(project, SimpleNamespace(wet_pressures=[load]), 1., case, lambda _case, _load: 1.)
    panel_pressure.note_complete(case)
    results = check_panels(project, found, frames, panel_loads(MembraneOperator(built, found, frames), found, frames, np.zeros((6 * len(mesh.nodes), 1)), [case], mesh))
    wet = set(mesh.elements_of_face[project.ground])
    on = [at for at in range(len(found.panels)) if wet & set(found.elements[at])]
    assert number in on and (results[number][0].use is not None) == known
    assert all((FORCES in results[at][0].reasons) != known for at in on)
    assert not any(FORCES in results[at][0].reasons for at in range(len(found.panels)) if at not in on)


def cannot_be_made():
    raise RuntimeError("cannot be made again")


def lost_after_transport(case, *notes):
    """The case as another process gets it, where none of its notes can be read."""
    from anyfem import panel_pressure
    for note in notes:
        kind = type("Unreadable", (type(note),), {"__reduce__": lambda self: (cannot_be_made, ())})
        panel_pressure._noted(case).append(kind(**{item.name: getattr(note, item.name) for item in fields(note)}))
    sent = panel_pressure.notes_to_send(case)
    panel_pressure._noted(case).clear()
    panel_pressure.notes_arrived(case, sent)
    assert len(sources(case)) == len(notes) and all(isinstance(item, panel_pressure._Lost) and "cannot be made again" in item.reason for item in sources(case))
    return case


def surface_of(*targets):
    from anyfem.panel_pressure import _Surface
    return _Surface(targets, "positive_normal", None, "some", "some")


@pytest.mark.parametrize("size", [1., .2])
@pytest.mark.parametrize("kind", ["quadratic", "linear", "triangles quadratic", "triangles linear"])
@pytest.mark.parametrize("anywhere", [False, True])
def test_a_note_that_cannot_be_read_refuses_every_panel_it_can_concern(kind, size, anywhere):
    """Forces on the nodes can cancel, and then nothing but the note says that there is a pressure."""
    from anyfem.panel_pressure import _Forces, _Seal
    project, mesh, found, frames, number, _make = floor(size=size, order=kind.split()[-1])
    if kind.startswith("triangles"):
        project.shell_formulation_policy = ShellFormulationPolicy.qualified_q4_only()
        found = cut(mesh, found, number)
    built = build_fe_model(project, mesh)
    lost = lost_after_transport(_build_load_case(project, mesh, LoadCase("lost")),
                                _Seal("x") if anywhere else _Forces((surface_of(EntityRef("face", project.ground)),)))
    loads = panel_loads(MembraneOperator(built, found, frames), found, frames, np.zeros((6 * len(mesh.nodes), 2)), [lost, _build_load_case(project, mesh, LoadCase("nothing"))], mesh)
    results = check_panels(project, found, frames, loads)
    on = {at for at in range(len(found.panels)) if anywhere or set(mesh.elements_of_face[project.ground]) & set(found.elements[at])}
    why = lambda at: [reason for reason in results[at][0].reasons if "cannot be evaluated again" in reason]
    assert number in on and all(results[at][0].use is None and len(why(at)) == (results[at][1].use is not None) for at in on)        # others have a free edge
    assert not any(why(at) for at in range(len(found.panels)) if at not in on) and results[number][1].use is not None


@pytest.mark.parametrize("kind", ["each", "field", "forces"])
@pytest.mark.parametrize("rows", [1, 2])
def test_a_note_that_cannot_be_read_beside_a_panel_counts_with_one_row(rows, kind):
    """There the change of a pressure that is known for each element only comes from the elements beside the panel too."""
    from anyfem.model.regions import MeshEntityRef as ElementRef
    from anyfem.panel_pressure import _Each, _Forces, _Wet
    project, mesh, found, frames, number, _make = strips(rows)
    shared = lambda at: {node for name in found.elements[at] for node in mesh.quads[name]}
    flat = [at for at, frame in enumerate(frames) if frame is not None and abs(frame.normal[2]) > .5]
    beside = next(at for at in flat if at != number and shared(at) & shared(number))
    away = next(at for at in flat if at != beside and not shared(at) & shared(beside))
    on = surface_of(*(ElementRef(None, "element", name) for name in found.elements[beside])),
    note = {"each": _Each(on, None), "field": _Wet(on, None, None, {}, 1.), "forces": _Forces(on)}[kind]
    lost = lost_after_transport(_build_load_case(project, mesh, LoadCase("lost")), note)
    loads = panel_loads(MembraneOperator(build_fe_model(project, mesh), found, frames), found, frames, np.zeros((6 * len(mesh.nodes), 1)), [lost], mesh)
    results = check_panels(project, found, frames, loads)
    assert results[beside][0].use is None and (results[number][0].use is None) == (rows == 1 and kind == "each") and results[away][0].use is not None


def unreadable(case, note):
    """The note is added to the case, and all its notes are sent to another process, where this one cannot be read."""
    from anyfem import panel_pressure
    kind = type("Unreadable", (type(note),), {"__reduce__": lambda self: (cannot_be_made, ())})
    noted = panel_pressure._noted(case)
    noted.append(kind(**{item.name: getattr(note, item.name) for item in fields(note)}))
    for _process in range(2):                   # there and on to a third
        sent = panel_pressure.notes_to_send(case)
        noted.clear()
        panel_pressure.notes_arrived(case, sent)
    assert sum(isinstance(item, panel_pressure._Lost) and "cannot be made again" in item.reason for item in noted) == 1
    return case


@pytest.mark.parametrize("rows", [1, 2])
def test_a_plate_pressure_whose_note_cannot_be_read_refuses_only_the_panels_on_its_elements(rows):
    from anyfem.panel_pressure import _Plate
    project, mesh, found, frames, number, _make = strips(rows)
    flat = [at for at, frame in enumerate(frames) if frame is not None and abs(frame.normal[2]) > .5]
    lost = unreadable(_build_load_case(project, mesh, LoadCase("lost")), _Plate(frozenset(found.elements[number]), 1e4))
    loads = panel_loads(MembraneOperator(build_fe_model(project, mesh), found, frames), found, frames, np.zeros((6 * len(mesh.nodes), 1)), [lost], mesh)
    results = check_panels(project, found, frames, loads)
    refused = {at for at in range(len(found.panels)) if any("cannot be evaluated again" in reason for reason in results[at][0].reasons)}
    assert refused == {number} and all(results[at][0].use is not None for at in flat if at != number)


@pytest.mark.parametrize("kind", ["forces", "plate", "field"])
def test_a_note_that_cannot_be_read_beside_a_pressure_for_each_element(kind):
    """Forces on the nodes are no part of the pressure on the elements, so those of a panel beside them still show how it changes.  With the
    other kinds it is not known how much of the pressure there is the part that is known for each element only."""
    from anyfem.model.regions import MeshEntityRef as ElementRef
    from anyfem.panel_pressure import _Forces, _Plate, _Wet
    project, mesh, found, frames, number, _make = strips()
    shared = lambda at: {node for name in found.elements[at] for node in mesh.quads[name]}
    beside = next(at for at, frame in enumerate(frames) if at != number and frame is not None and abs(frame.normal[2]) > .5 and shared(at) & shared(number))
    on = surface_of(*(ElementRef(None, "element", name) for name in found.elements[beside])),
    note = {"forces": _Forces(on), "plate": _Plate(frozenset(found.elements[beside]), 1.), "field": _Wet(on, None, None, {}, 1.)}[kind]
    case = lambda: _build_load_case(project, mesh, by_element(project, mesh, lambda x, y, z: 1e4 + 1e3 * y))
    whole, lost = case(), unreadable(case(), note)
    loads = panel_loads(MembraneOperator(build_fe_model(project, mesh), found, frames), found, frames, np.zeros((6 * len(mesh.nodes), 2)), [whole, lost], mesh)
    results = check_panels(project, found, frames, loads)
    assert results[number][0].use is not None and results[beside][1].use is None
    assert results[number][1].use == (results[number][0].use if kind == "forces" else None)


def test_the_notes_of_a_load_case_are_complete_and_its_own():
    from anyfem import panel_pressure
    project, mesh, *_rest = floor()
    one, other = (_build_load_case(project, mesh, LoadCase(name, wet_pressures=[WetPressure(expression=text) for text in texts]))
                  for name, texts in (("one", ("1e4", "5e3*(y - .3)")), ("other", ("1e4",))))
    sent = panel_pressure.notes_to_send(one)
    complete = sources(one)

    def arrived(case, notes):
        panel_pressure._noted(case).clear()
        panel_pressure.notes_arrived(case, notes)
        return sources(case)

    assert len(complete) == 2 and [type(note) for note in arrived(one, sent)] == [type(note) for note in complete]
    seal, notes = sent
    for case, wrong in ((one, (seal, notes[:1])), (one, (seal, ())), (one, (seal, notes[::-1])), (one, None), (other, sent)):
        note, = arrived(case, wrong)
        assert isinstance(note, panel_pressure._Lost) and note.surfaces is None and "not complete" in note.reason


@pytest.mark.parametrize("module", ["dumps", "loads"])
def test_a_note_that_is_lost_for_lack_of_memory_says_so(module, monkeypatch):
    """The error itself has no text."""
    from anyfem import job_process, panel_pressure
    project, mesh, found, frames, number, _make = floor()
    case, original, calls = _build_load_case(project, mesh, wet()), getattr(job_process, module), []

    def once(value):
        calls.append(1)
        if len(calls) == 1:
            raise MemoryError
        return original(value)

    monkeypatch.setattr(job_process, module, once)
    sent = panel_pressure.notes_to_send(case)
    panel_pressure._noted(case).clear()
    panel_pressure.notes_arrived(case, sent)
    note, = sources(case)
    assert note.reason.endswith("MemoryError") and note.surfaces is not None


def test_several_maps_on_elements_of_uneven_shape_are_refused():
    """Their values can be of different places in the elements."""
    project, mesh, found, frames, number, make = strips()
    one = by_element(project, mesh, lambda x, y, z: 1e4 + 1e3 * y).wet_pressures[0]
    cases = LoadCase("one", wet_pressures=[one]), LoadCase("two", wet_pressures=[one, one])
    assert all(result.use is not None for result in check_panels(project, found, frames, make(*cases))[number])
    beside = _Beside(mesh)
    side = next(other for name in found.elements[number] for others in beside.sides(name, frames[number]) for other, _corners in others if other not in found.elements[number])
    corners, own = mesh.quads[side][:4], {node for name in found.elements[number] for node in mesh.quads[name]}
    free = next(node for node in corners if node not in own)
    mesh.nodes[free] = mesh.nodes[free] + .02 * frames[number].along
    from anyfem.panel_buckling import _uneven
    assert _uneven(beside, frames[number], (side,)) and not _uneven(beside, frames[number], found.elements[number])
    near = {*found.elements[number], *(other for name in found.elements[number] for others in beside.sides(name, frames[number]) for other, _corners in others)}
    far = replace(one, mapping={name: value * (name not in near) for name, value in one.mapping.items()})
    results = check_panels(project, found, frames, make(*cases, LoadCase("far", wet_pressures=[one, far])))[number]
    assert results[0].use is not None and results[1].use is None and "uneven" in results[1].reasons[0]
    assert results[2].use == results[0].use                      # the second one is not on the panel or beside it

