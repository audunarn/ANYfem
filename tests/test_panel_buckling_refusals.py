"""Loads, meshes and edits that must not end in a usage factor that is too low (independent review of 28 December 2026)."""
from __future__ import annotations

from copy import copy
from dataclasses import replace

import numpy as np
import pytest

from anyfem.panel_buckling import MembraneOperator, check_panels, combined, panel_frames, panel_loads
from anyfem.panel_mesh import PreparedPanels
from anyfem.solve.build import build_fe_model
from test_panel_buckling import loads_of, replace_lists, strip
from test_plate_panels import beam

pytest.importorskip("anybuckling")


def solved(project, size=.25, **options):
    """A model with its operator, ready for any load case; nothing is solved."""
    from anygeometry import EntityRef
    from anyfem.model.attributes import LoadCase, Pressure, Support
    project.plate_sections.pop("lost", None)
    upright = [face for face in project.geometry.faces if abs(project.geometry.faces[face].surface.normal[2]) < .5]
    project.add_support(Support("held", EntityRef("face", upright[0]), {"ux": 0., "uy": 0., "uz": 0.}))
    project.load_cases["default"] = LoadCase("default", pressures=[Pressure(EntityRef("face", upright[1]), 1.)])
    mesh = project.generate_mesh(target_size=size, **options)
    built = build_fe_model(project, mesh)
    found = mesh._anyfem_panels
    frames = panel_frames(project, found)
    flat = [number for number, frame in enumerate(frames) if frame is not None and abs(frame.normal[2]) > .5]
    return project, mesh, built, found, frames, flat, MembraneOperator(built, found, frames)


def with_loads(made, **changes):
    project, mesh, built, found, frames, _flat, operator = made
    case = copy(built.load_case)
    case.pressure_loads, case.nodal_loads = {}, {}
    for name, value in changes.items():
        setattr(case, name, value)
    loads = panel_loads(operator, found, frames, np.zeros((6 * len(mesh.nodes), 1)), [case], mesh)
    return loads, check_panels(project, found, frames, loads)


def test_a_thickness_edit_before_a_new_mesh_reaches_the_panels():
    project = strip()
    project.generate_mesh(target_size=.25)
    project.plate_sections["P"] = replace(project.plate_sections["P"], thickness=.006)
    found = project.generate_mesh(target_size=.25)._anyfem_panels
    assert project._last_mesh_execution["preparation_cache_hit"]
    assert {panel.thickness for panel in found.panels} == {.006}


def test_a_beam_edit_before_a_new_mesh_reaches_the_panels():
    def crossed():                      # which one is the girder follows from the heights of the webs
        project = strip()
        beam(project, (1.5, 0, 0), (1.5, 2, 0), "girder")
        return project

    def turned(project):
        names = {"girder": "stiffener", "stiffener": "girder"}
        for edge, name in list(project.edge_sections.items()):
            project.edge_sections[edge] = names[name]

    project, fresh = crossed(), crossed()
    before = project.generate_mesh(target_size=.25)._anyfem_panels
    again = project.generate_mesh(target_size=.25)._anyfem_panels
    turned(project)
    turned(fresh)
    after = project.generate_mesh(target_size=.25)._anyfem_panels
    assert project._last_mesh_execution["preparation_cache_hit"]
    wanted = fresh.generate_mesh(target_size=.25)._anyfem_panels
    assert again == before and after == wanted and after.panels != before.panels


@pytest.mark.parametrize("edit", ["thickness", "beam", "stiffener height"])
def test_an_edit_after_the_mesh_is_refused(edit):
    project = strip()
    found = project.generate_mesh(target_size=.25)._anyfem_panels
    frames = panel_frames(project, found)
    loads = loads_of(found, frames, along=50.)
    assert any(result.use is not None for result, in check_panels(project, found, frames, loads))
    if edit == "thickness":
        project.plate_sections["P"] = replace(project.plate_sections["P"], thickness=.006)
    elif edit == "beam":
        project.edge_sections = {edge: "like a stiffener" for edge in project.edge_sections}
    else:
        project.beam_sections["stiffener"] = replace(project.beam_sections["stiffener"], web_height=.1)
    assert all(result.use is None for result, in check_panels(project, found, frames, loads))


def test_a_model_solved_with_another_thickness_is_refused():
    project, mesh, built, found, frames, flat, _operator = solved(strip())
    other = replace(found, panels=tuple(replace(panel, thickness=.02) for panel in found.panels))
    operator = MembraneOperator(built, other, frames)
    assert all("thickness" in operator.reasons[number] for number in flat)


@pytest.mark.parametrize("rows", [[25., -50., 25.], [-25., 50., -25.]])
def test_a_pressure_that_a_plane_does_not_follow_still_counts(rows):
    made = solved(strip(stiff=False), size=1.)
    number, = made[5]
    operator = made[6]
    own = [index for index, panel in enumerate(operator.panel) if panel == number]
    assert len(own) == 6
    pushes = {int(operator.element[index]): 1e3 * rows[int(operator.place[index][0])] for index in own}
    loads, results = with_loads(made, pressure_loads=pushes)
    def largest(loads):
        result, = check_panels(made[0], made[3], made[4], loads)[number]
        return result.inputs["pressure"]
    assert largest(loads) >= .05 * (1 - 1e-12)
    # A combination is no less careful.
    assert largest(combined(loads, [[-2.]])) >= .1 * (1 - 1e-12)


def test_own_weight_across_the_plate_is_refused():
    made = solved(strip())
    for gravity, refused in (([0., 0., -9.81], True), ([0., 0., 0.], False), (None, False)):
        _loads, results = with_loads(made, gravity=None if gravity is None else np.array(gravity))
        for number in made[5]:
            assert (results[number][0].use is None) == refused
    walls = [number for number, frame in enumerate(made[4]) if frame is not None and abs(frame.normal[2]) < .5]
    alone, down = with_loads(made)[1], with_loads(made, gravity=np.array([0., 0., -9.81]))[1]
    assert [alone[number][0].use for number in walls] == [down[number][0].use for number in walls]      # weight in their own plane


@pytest.mark.parametrize("place, load, refused", [
    ((1.5, 1., 0.), [0, 0, 1e3, 0, 0, 0], True),        # on the stiffener
    ((1.5, .5, 0.), [0, 0, 0, 1e3, 0, 0], True),        # a moment on the plate
    ((3., .5, 0.), [0, 0, 1e3, 0, 0, 0], False),        # on the upright plate that holds this one
    ((3., 1., 0.), [0, 0, 1e3, 0, 0, 0], False)])       # where that plate carries the stiffener
def test_a_force_counts_unless_a_support_takes_it(place, load, refused):
    made = solved(strip())
    node = next(node for node, point in made[1].nodes.items() if np.allclose(point, place, atol=1e-9))
    _loads, results = with_loads(made, nodal_loads={node: np.array(load, dtype=float)})
    near = [number for number in made[5] if any(node in made[1].quads[element] for element in made[3].elements[number])]
    assert near and all((results[number][0].use is None) == refused for number in near)


def test_a_force_on_the_tip_of_a_stiffener_at_a_free_end_is_refused():
    made = solved(strip(free=("right",)))
    node = next(node for node, point in made[1].nodes.items() if np.allclose(point, (3., 1., 0.), atol=1e-9))
    assert all(with_loads(made)[1][number][0].use is not None for number in made[5])
    assert all(with_loads(made, nodal_loads={node: np.array([0, 0, 1e3, 0, 0, 0.])})[1][number][0].use is None for number in made[5])


@pytest.mark.parametrize("stiff", [True, False])
@pytest.mark.parametrize("quantity, direction", [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_the_tension_at_one_end_counts(stiff, quantity, direction):
    """From -360 MPa (tension) at one end to nothing at the other: 360 MPa is above 355 / 1.15."""
    project = strip(stiff=stiff)
    found = project.generate_mesh(target_size=.25)._anyfem_panels
    frames = panel_frames(project, found)
    number = next(number for number, frame in enumerate(frames) if frame is not None and abs(frame.normal[2]) > .5)
    loads = loads_of(found, frames, **{("along", "across")[quantity]: -180.})
    loads.slopes[quantity, direction, number, 0] = 360.
    result = check_panels(project, found, frames, loads)[number][0]
    assert result.use is None or result.use > 1


def test_elements_counted_twice_do_not_replace_missing_ones():
    project = strip(stiff=False)
    mesh = project.generate_mesh(target_size=1.)
    found = mesh._anyfem_panels
    frames = panel_frames(project, found)
    number = next(number for number, frame in enumerate(frames) if frame is not None and abs(frame.normal[2]) > .5)
    at = {tuple(np.round(np.mean([mesh.nodes[node] for node in mesh.quads[element]], axis=0)[:2], 6)): element for element in found.elements[number]}
    assert len(at) == 6
    wrong = [at[.5, .5], at[.5, .5], at[2.5, 1.5], at[2.5, 1.5], at[1.5, .5], at[1.5, 1.5]]
    lists = replace_lists(mesh, {0: wrong})
    made = PreparedPanels((found.panels[number],), ((0,),), ("",), ()).on_mesh(lists)
    assert made.reasons[0]


def test_one_row_of_triangles_is_one_row():
    made = solved(strip(width=.6, stiff=False), size=1.)
    project, mesh, built, found, frames, (number,), operator = made
    own = [index for index, panel in enumerate(operator.panel) if panel == number]
    assert len(own) == 3
    # Each quad cut from corner to corner, in turn the one and the other way.
    split, tris, elements = copy(mesh), dict(mesh.tris), []
    name = max([*mesh.quads, *mesh.tris, *mesh.beams]) + 1
    for element in found.elements[number]:
        a, b, c, d = mesh.quads[element][:4]
        for corners in ((a, b, c), (a, c, d)):
            tris[name] = corners
            elements.append(name)
            name += 1
    split.tris = tris
    found = replace(found, elements=tuple(tuple(elements) if index == number else item for index, item in enumerate(found.elements)))
    area, place = [], []
    for element in elements:
        points = np.array([mesh.nodes[node] for node in tris[element]]) - frames[number].origin
        place.append((points.mean(axis=0) @ frames[number].along, points.mean(axis=0) @ frames[number].across))
        area.append(np.linalg.norm(np.cross(points[1] - points[0], points[2] - points[0])) / 2)
    made = copy(operator)
    made.panel, made.element = np.full(6, number), np.array(elements)
    made.area, made.place, made.thickness, made.normal = np.array(area), np.array(place), np.full(6, .012), np.ones(6)
    made._work, made._dofs = np.zeros((6, 3, 18)), np.zeros((6, 18), dtype=int)
    made._rows = operator._two_rows(split, found, frames)
    loads = panel_loads(made, found, frames, np.zeros((6 * len(mesh.nodes), 1)), [built.load_case], split)
    assert number in loads.one_row and number in loads.three_nodes and number not in loads.coarse


@pytest.mark.parametrize("eccentricity, mode, refused", [
    (0., "manual", False), (0., "centerline", False), (0., "automatic", False),
    (.14, "manual", False), (.5, "manual", True), (-.15, "manual", True)])
def test_a_stiffener_away_from_its_plate_is_refused(eccentricity, mode, refused):
    project = strip()
    project.beam_sections["stiffener"] = replace(project.beam_sections["stiffener"], eccentricity=eccentricity, offset_mode=mode)
    found = project.generate_mesh(target_size=.25)._anyfem_panels
    frames = panel_frames(project, found)
    results = check_panels(project, found, frames, loads_of(found, frames, along=50.))
    flat = [number for number, frame in enumerate(frames) if frame is not None and abs(frame.normal[2]) > .5]
    assert all((results[number][0].use is None) == refused for number in flat)


def test_a_case_without_numbers_refuses_only_itself():
    project = strip()
    found = project.generate_mesh(target_size=.25)._anyfem_panels
    frames = panel_frames(project, found)
    number = next(number for number, frame in enumerate(frames) if frame is not None and abs(frame.normal[2]) > .5)
    one = loads_of(found, frames, along=40.)
    lost = np.full_like(one.along, np.nan)
    for slopes in (one.slopes, one.slopes * np.nan):
        both = replace(one, along=np.hstack([one.along, lost]), across=np.hstack([one.across, one.across]), shear=np.hstack([one.shear, one.shear]),
                       pressure=np.hstack([one.pressure, one.pressure]), slopes=np.concatenate([one.slopes, slopes], axis=3))
        good, bad = check_panels(project, found, frames, both)[number]
        assert good.use == check_panels(project, found, frames, one)[number][0].use and bad.use is None and bad.reasons
        good, bad = check_panels(project, found, frames, combined(both, [[1., 0.], [1., 1.]]))[number]
        assert good.use == check_panels(project, found, frames, one)[number][0].use and bad.use is None


# --- second review ---------------------------------------------------------------------------------------------------

def standing(project):
    """With stiffeners that stand on the plate and so have nodes of their own."""
    project.beam_sections["stiffener"] = replace(project.beam_sections["stiffener"], offset_mode="automatic")
    return project


@pytest.mark.parametrize("load, refused", [
    ([0, 0, 1e3, 0, 0, 0], True), ([0, 0, 0, 0, 1e3, 0], True),
    ([1e3, 0, 0, 0, 0, 0], True)])                          # along the stiffener, above the plate: bends it
def test_a_load_on_a_stiffener_with_its_own_nodes_is_seen(load, refused):
    made = solved(standing(strip()))
    project, mesh, *_ = made
    node, = [link.beam_node if hasattr(link, "beam_node") else link[0] for link in mesh.couplings.values()
             if np.allclose(mesh.nodes[link.beam_node if hasattr(link, "beam_node") else link[0]][:2], (1.5, 1.), atol=1e-9)][:1]
    assert all(with_loads(made)[1][number][0].use is not None for number in made[5])
    results = with_loads(made, nodal_loads={node: np.array(load, dtype=float)})[1]
    assert all((results[number][0].use is None) == refused for number in made[5])


@pytest.mark.parametrize("place, load, refused", [
    ((3., .5, 0.), [0, 0, 0, 0, 1e3, 0], True),             # about the side: bends the plate that is held there
    ((3., .5, 0.), [0, 0, 0, 1e3, 0, 0], False),            # in the plane of the upright plate
    ((3., .5, 0.), [0, 0, 0, 0, 0, 1e3], False),            # about the normal
    ((3., 0., 0.), [0, 0, 0, 1e3, 1e3, 0], False)])         # in a corner each upright plate takes one of the two
def test_a_moment_at_a_support_counts_when_it_bends_the_panel(place, load, refused):
    made = solved(strip(stiff=False))
    node = next(node for node, point in made[1].nodes.items() if np.allclose(point, place, atol=1e-9))
    results = with_loads(made, nodal_loads={node: np.array(load, dtype=float)})[1]
    assert (results[made[5][0]][0].use is None) == refused


@pytest.mark.parametrize("kind, refused", [("pillar", True), ("pillar at a corner", False), ("support", True), ("support in the plane", False),
                                           ("support at the side", False), ("connection", True)])
def test_what_stands_on_a_plate_between_its_sides_is_seen(kind, refused):
    """None of these is a load, and still each pushes on the plate."""
    project = strip(stiff=False)
    if kind.startswith("pillar"):
        x, y = (3., 2.) if "corner" in kind else (1.5, 1.)
        beam(project, (x, y, 0), (x, y, 2), "girder")
    made = solved(project, size=.25)
    project, mesh, _built, found, frames, flat, operator = made
    if not kind.startswith("pillar"):
        from types import SimpleNamespace
        place = (1.5, 0., 0.) if "side" in kind else (1.5, 1., 0.)
        node = next(node for node, point in mesh.nodes.items() if np.allclose(point, place, atol=1e-9))
        model = made[2].fe_model
        held = SimpleNamespace(node_ids=[node], dof_constraints={"ux" if "plane" in kind else "uz": 0.})
        tie = SimpleNamespace(terms=((model.mesh.nodes[node].dofs[2], 1.),), rhs=0.)
        changed = SimpleNamespace(mesh=model.mesh, materials=model.materials, boundary_conditions=[held] if kind != "connection" else [],
                                  constraint_equations=[tie] if kind == "connection" else [])
        operator = MembraneOperator(SimpleNamespace(fe_model=changed, mesh=mesh), found, frames)
    number, = flat
    assert (number in operator.reasons or found.panels[number].status != "ready") == refused        # the pillar is seen when the panels are found


def test_a_material_changed_in_place_is_noticed():
    project = strip()
    found = project.generate_mesh(target_size=.25)._anyfem_panels
    frames = panel_frames(project, found)
    project.materials["S355"].yield_stress = 460e6
    assert all(result.use is None for result, in check_panels(project, found, frames, loads_of(found, frames, along=50.)))


def test_other_elements_on_the_same_place_do_not_replace_missing_ones():
    project = strip(stiff=False)
    mesh = project.generate_mesh(target_size=.5)
    found = mesh._anyfem_panels
    frames = panel_frames(project, found)
    number = next(number for number, frame in enumerate(frames) if frame is not None and abs(frame.normal[2]) > .5)
    at = {tuple(int(value) for value in np.floor(np.mean([mesh.nodes[node] for node in mesh.quads[element]], axis=0)[:2] / .5)): element
          for element in found.elements[number]}
    assert len(at) == 24
    twice = copy(mesh)
    twice.quads = dict(mesh.quads)
    kept = [element for (x, y), element in at.items() if (x + y) % 2 == 0]
    for index, element in enumerate(kept):
        twice.quads[10 ** 6 + index] = mesh.quads[element]
    lists = replace_lists(twice, {0: [*kept, *(10 ** 6 + index for index in range(len(kept)))]})
    assert PreparedPanels((found.panels[number],), ((0,),), ("",), ()).on_mesh(lists).reasons[0]


def test_elements_with_a_curved_side_are_refused():
    project = strip(stiff=False)
    project.set_element_order("quadratic")
    mesh = project.generate_mesh(target_size=1.)
    found = mesh._anyfem_panels
    assert not any(found.reasons)
    frames = panel_frames(project, found)
    number = next(number for number, frame in enumerate(frames) if frame is not None and abs(frame.normal[2]) > .5)
    moved = replace_lists(mesh, {0: list(found.elements[number])})
    moved.nodes = dict(mesh.nodes)
    for element in found.elements[number]:
        nodes = mesh.quads[element]
        for one, two, middle in zip(nodes[:4], (*nodes[1:4], nodes[0]), nodes[4:]):
            if abs(mesh.nodes[one][1] - mesh.nodes[two][1]) < 1e-9:
                moved.nodes[middle] = mesh.nodes[middle] + np.array([0., .1, 0.])
    assert PreparedPanels((found.panels[number],), ((0,),), ("",), ()).on_mesh(moved).reasons[0]


def test_a_stiffener_of_another_stiffness_is_refused():
    from anyfem import Material
    project = strip()
    project.materials["S355"] = Material("S355", 2.1e11, .3, yield_stress=300e6)
    project.materials["light"] = Material("light", 7e10, .3, yield_stress=300e6)
    project.beam_sections["stiffener"] = replace(project.beam_sections["stiffener"], material="light")
    found = project.generate_mesh(target_size=.25)._anyfem_panels
    frames = panel_frames(project, found)
    results = check_panels(project, found, frames, loads_of(found, frames, along=50.))
    assert all(results[number][0].use is None for number, frame in enumerate(frames) if frame is not None and abs(frame.normal[2]) > .5)


def test_an_orthotropic_plate_is_refused_and_does_not_stop_the_mesh():
    from anyfem import Material
    project = strip()
    project.materials["S355"] = Material("S355", symmetry="orthotropic", yield_stress=300e6, constants=dict(
        **{f"elastic_modulus_{axis}": 2e11 / axis for axis in (1, 2, 3)}, **{f"poisson_ratio_{plane}": .1 for plane in (12, 13, 23)},
        **{f"shear_modulus_{plane}": 6e10 for plane in (12, 13, 23)}))
    found = project.generate_mesh(target_size=.25, mesh_for_buckling=True)._anyfem_panels
    frames = panel_frames(project, found)
    assert all(result.use is None for result, in check_panels(project, found, frames, loads_of(found, frames, along=50.)))


def test_a_combination_does_not_repair_the_mesh():
    made = solved(strip(width=.6, stiff=False), size=1.)
    project, _mesh, _built, found, frames, (number,), _operator = made
    loads, _results = with_loads(made)
    loads = replace(loads, coarse=frozenset({number}))
    for factors in ([[0.]], [[1.]]):
        assert check_panels(project, found, frames, combined(loads, factors))[number][0].use is None


def test_an_invalid_rest_of_the_pressure_refuses_only_its_case():
    project = strip()
    found = project.generate_mesh(target_size=.25)._anyfem_panels
    frames = panel_frames(project, found)
    number = next(number for number, frame in enumerate(frames) if frame is not None and abs(frame.normal[2]) > .5)
    loads = combined(loads_of(found, frames, along=40.), [[1.], [1.]])
    beyond = np.zeros((len(frames), 2))
    beyond[:, 0] = np.nan
    bad, good = check_panels(project, found, frames, replace(loads, beyond=beyond))[number]
    assert bad.use is None and bad.reasons and good.use > 0


def test_the_report_keeps_a_value_beside_a_refusal(tmp_path):
    import sys
    from pathlib import Path
    from types import SimpleNamespace
    sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
    try:
        import panel_buckling as example
    finally:
        sys.path.pop(0)
    from anyfem.panel_buckling import PanelResult
    found = strip(stiff=False).generate_mesh(target_size=.5)._anyfem_panels
    names = list(example.COMBINATIONS)
    results = [[PanelResult(0, case, 1.2 if case == 1 else None, "x", reasons=() if case == 1 else ("no",)) for case in range(len(names))]]
    made = dict(project=None, found=replace(found, panels=found.panels[:1], elements=found.elements[:1]), results=results, clock=SimpleNamespace(times={}), method="rp-c201")
    row, = example.report(made, tmp_path, "t")
    assert row["usage factor"] == 1.2 and row["load"] == names[1] and row["refused"] and "2010" not in row["warnings"]
    results[0][2] = PanelResult(0, 2, .5, "x", warnings=("low: look",))
    row, = example.report(made, tmp_path, "t")
    assert row["warnings"] == f"in {names[2]}: low: look"       # of a load that does not govern


def test_a_link_names_only_the_nodes_that_carry():
    """Links across a plate element name all its corners, most of them with the weight nothing (large barge)."""
    from types import SimpleNamespace
    from anymesher import Coupling
    from anyfem.panel_buckling import _links
    nodes = {1: np.zeros(3), 2: np.array([1., 0, 0]), 3: np.array([1., 1, 0]), 4: np.array([0., 1, 0]), 9: np.array([.25, 0, .4])}
    link = Coupling(beam_node=9, plate_nodes=(1, 2, 3, 4), weights=(.75, .25, 1e-17, 0.), eccentricity=(0., 0., .4))
    (foot, carriers), = _links(SimpleNamespace(couplings={7: link}, nodes=nodes)).values()
    assert carriers == (1, 2) and foot == pytest.approx([.25, 0, 0])


def test_nothing_on_an_ordinary_barge_counts_as_standing_on_its_plates():
    from test_panel_buckling import barge
    assert not barge()[5].reasons


# --- third review ----------------------------------------------------------------------------------------------------

def shortened(value=-1e-3):
    """The strip pressed together along its length by a movement of one end, with a case that has a load of its own."""
    from anygeometry import EntityRef
    from anyfem.model.attributes import LoadCase, Pressure, Support
    project = strip()
    project.plate_sections.pop("lost", None)
    at = {}
    for face, item in project.geometry.faces.items():
        ends = np.concatenate([project.geometry.sample_edge(use.edge, np.array([0., 1.])) for use in item.loop])
        if np.ptp(ends[:, 0]) < 1e-9:
            at[round(float(ends[0, 0]))] = face
    project.add_support(Support("held", EntityRef("face", at[0]), {"ux": 0., "uy": 0., "uz": 0.}))
    project.add_support(Support("pressed", EntityRef("face", at[3]), {"ux": value}))
    deck = next(face for face, item in project.geometry.faces.items() if abs(item.surface.normal[2]) > .5)
    for name, push in (("default", 100.), ("more", 200.)):
        project.load_cases[name] = LoadCase(name, pressures=[Pressure(EntityRef("face", deck), push)])
    return project


def test_a_movement_of_a_support_is_not_cancelled_by_a_combination():
    from anyfem.panel_buckling import solution_loads
    from anyfem.solve.run import solve_linear_static_many
    results = {}
    for value in (-1e-3, 0.):
        project = shortened(value)
        mesh = project.generate_mesh(target_size=.25)
        solution = solve_linear_static_many(project, mesh=mesh, load_cases=("default", "more"), load_tolerance=None)
        found = mesh._anyfem_panels
        frames = panel_frames(project, found)
        loads = solution_loads(MembraneOperator(solution.built, found, frames), found, frames, solution.shapes, mesh)
        flat = [number for number, frame in enumerate(frames) if frame is not None and abs(frame.normal[2]) > .5]
        checked = check_panels(project, found, frames, combined(loads, [[1., -1.], [.5, .5], [1.3, 1.3]]))
        results[value] = [[checked[number][column].use is not None for column in range(3)] for number in flat]
        alone = check_panels(project, found, frames, loads)
        assert flat and all(result.use is not None for number in flat for result in alone[number])
    assert all(row == [False, True, False] for row in results[-1e-3])       # the movement is there once only when the factors add to 1
    assert all(row == [True, True, True] for row in results[0.])


@pytest.mark.parametrize("name, value, refused", [("ry", .05, True), ("ry", 0., False), ("uz", .01, True), ("ux", .01, False), ("rz", .01, False)])
@pytest.mark.parametrize("equation", [False, True])
def test_a_given_movement_at_a_side_counts_when_it_bends_the_panel(name, value, refused, equation):
    from types import SimpleNamespace
    project, mesh, built, found, frames, (number,), _operator = solved(strip(stiff=False))
    node = next(node for node, point in mesh.nodes.items() if np.allclose(point, (3., 1., 0.), atol=1e-9))
    model = built.fe_model
    bcs, ties = [SimpleNamespace(node_ids=[node], dof_constraints={name: value})], []
    if equation:
        dof = model.mesh.nodes[node].dofs[("ux", "uy", "uz", "rx", "ry", "rz").index(name)]
        bcs, ties = [], [SimpleNamespace(terms=((dof, 1.),), rhs=value)]
    changed = SimpleNamespace(mesh=model.mesh, materials=model.materials, boundary_conditions=bcs, constraint_equations=ties)
    assert (number in MembraneOperator(SimpleNamespace(fe_model=changed, mesh=mesh), found, frames).reasons) == refused


@pytest.mark.parametrize("kind", ["linear", "nonlinear", "inertia relief", "another model", "failed", "failed in a batch", "without a status",
                                  "nullspace", "modal", "panels of another mesh"])
def test_only_a_linear_static_result_of_this_model_is_taken(kind):
    from anyfem.panel_buckling import solution_loads
    from anyfem.post.results import NonlinearSolution
    from anyfem.solve.run import solve_linear_static
    project = shortened(0.)
    mesh = project.generate_mesh(target_size=.25)
    result = solve_linear_static(project, mesh=mesh)
    built = result.built
    if kind == "nonlinear":
        result = NonlinearSolution(displacements=result.displacements, built=built, value=2.)
    elif kind == "inertia relief":
        result = replace(result, info={**result.info, "inertia_relief": {}})
    elif kind == "another model":
        built = build_fe_model(project, mesh)
    elif kind.startswith("failed"):         # the solver then returns the given movements only
        result = replace(result, displacements=np.zeros_like(result.displacements),
                         info={"status": "failed"} if "batch" in kind else {"convergence_info": {"status": "failed"}})
    elif kind == "without a status":
        result = replace(result, info={})
    elif kind == "nullspace":
        result = replace(result, info={**result.info, "constraint_mode": "nullspace"})
    elif kind == "modal":
        from anyfem.post.results import ShapeView
        result = ShapeView(displacements=result.displacements, built=replace(built, load_case=None))
    found = mesh._anyfem_panels
    if kind == "panels of another mesh":
        found = project.generate_mesh(target_size=.5)._anyfem_panels
    frames = panel_frames(project, found)
    if kind == "panels of another mesh":
        operator = MembraneOperator(built, mesh._anyfem_panels, frames)
    else:
        operator = MembraneOperator(built, found, frames)
    loads = solution_loads(operator, found, frames, [result], mesh)
    results = check_panels(project, found, frames, loads)
    assert any(own.use is not None for own, in results) == (kind == "linear")


def test_a_plate_deleted_after_the_mesh_is_a_refusal_and_no_error():
    project = strip()
    found = project.generate_mesh(target_size=.25)._anyfem_panels
    loads = loads_of(found, panel_frames(project, found), along=50.)
    face = found.panels[0].cells[0][0]
    for number, sheet in list(project.geometry.sheets.items()):
        if any(project.geometry.face_uses[use].face_id == face for use in sheet.face_use_ids):
            project.geometry.remove_sheet(number)
    project.geometry.remove_face(face)
    frames = panel_frames(project, found)
    assert all(result.use is None and result.reasons[0].startswith("plates, beams or materials were changed") for result, in
               check_panels(project, found, frames, loads))


def test_a_value_that_the_formulas_do_not_take_is_a_refusal():
    from anyfem import Material
    project = strip()
    project.materials["S355"] = Material("S355", 2.1e11, -.2, yield_stress=355e6)
    found = project.generate_mesh(target_size=.25, mesh_for_buckling=True)._anyfem_panels
    frames = panel_frames(project, found)
    assert all(result.use is None and result.reasons for result, in check_panels(project, found, frames, loads_of(found, frames, along=50.)))


# --- fourth review ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("dofs, refused", [(("ry",), True), (None, True)])
def test_a_load_that_reaches_a_side_through_a_connection_is_seen(dofs, refused):
    from anygeometry import EntityRef
    from anyfem.model import Connection
    from anyfem.panel_buckling import solution_loads
    from anyfem.solve.run import solve_linear_static
    project = shortened(0.)
    edge = next(edge for edge in project.geometry.edges if np.allclose(project.geometry.sample_edge(edge, np.array([0., 1.]))[:, 0], 3.)
                and np.allclose(project.geometry.sample_edge(edge, np.array([0., 1.]))[:, 2], 0.))
    link = project.add_connection(Connection(EntityRef("edge", edge), "end", **({} if dofs is None else {"dofs": dofs})))
    project.load_cases["default"].add_connection_load(link.id, moment=(0., 2e3, 0.))
    project.supports[:] = [item for item in project.supports if item.name == "held"]
    mesh = project.generate_mesh(target_size=.25)
    solution = solve_linear_static(project, mesh=mesh)
    found = mesh._anyfem_panels
    frames = panel_frames(project, found)
    loads = solution_loads(MembraneOperator(solution.built, found, frames), found, frames, [solution], mesh)
    results = check_panels(project, found, frames, loads)
    touching = [number for number, frame in enumerate(frames) if frame is not None and abs(frame.normal[2]) > .5]
    assert touching and all((results[number][0].use is None) == refused for number in touching)


def test_loads_of_a_plate_before_an_edit_are_not_used_after_it():
    made = solved(strip())
    project, _mesh, _built, found, frames, flat, _operator = made
    loads, before = with_loads(made)
    assert all(before[number][0].use is not None for number in flat)
    project.plate_sections["P"] = replace(project.plate_sections["P"], thickness=.006)
    again = project.generate_mesh(target_size=.25)._anyfem_panels
    results = check_panels(project, again, panel_frames(project, again), loads)
    assert all(result.use is None for result, in results)
    assert all(result.use is None for result, in check_panels(project, again, panel_frames(project, again), combined(loads, [[1.]])))


def test_a_given_movement_is_seen_with_one_row_of_elements_too():
    from types import SimpleNamespace
    project, mesh, built, found, frames, (number,), _operator = solved(strip(width=.6, stiff=False), size=1.)
    node = next(node for node, point in mesh.nodes.items() if np.allclose(point, (1., 0., 0.), atol=1e-9))
    model = built.fe_model
    held = SimpleNamespace(node_ids=[node], dof_constraints={"uz": .01})
    changed = SimpleNamespace(mesh=model.mesh, materials=model.materials, boundary_conditions=[held], constraint_equations=[])
    assert number in MembraneOperator(SimpleNamespace(fe_model=changed, mesh=mesh), found, frames).reasons


def test_a_plate_that_lost_its_surface_is_a_refusal_and_no_error():
    project = strip()
    found = project.generate_mesh(target_size=.25)._anyfem_panels
    loads = loads_of(found, panel_frames(project, found), along=50.)
    project.geometry.set_face_surface(found.panels[0].cells[0][0], None)
    assert all(result.use is None for result, in check_panels(project, found, panel_frames(project, found), loads))


@pytest.mark.parametrize("direction, value, refused", [
    ((1., 0., 1.), .001, False), ((1., 0., -1.), .001, True), ((1., 0., -1.), 0., False)])
def test_a_movement_in_an_inclined_plate_is_judged_by_its_direction(direction, value, refused):
    """The plate lies along (1, 0, 1); one equation moves a node on its side along it, or across it."""
    from types import SimpleNamespace
    from test_plate_panels import model as empty, plate
    project = empty()
    c = np.sqrt(.5)
    place = lambda x, y, z: (c * (x - z), y, c * (x + z))
    plate(project, [place(*point) for point in ((0, 0, 0), (3, 0, 0), (3, 2, 0), (0, 2, 0))])
    for (a, b), (d, e) in (((0, 0), (3, 0)), ((3, 0), (3, 2)), ((3, 2), (0, 2)), ((0, 2), (0, 0))):
        plate(project, [place(*point) for point in ((a, b, -.5), (d, e, -.5), (d, e, .5), (a, b, .5))])
    mesh = project.generate_mesh(target_size=.5)
    found = mesh._anyfem_panels
    frames = panel_frames(project, found)
    number = next(number for number, frame in enumerate(frames) if abs(frame.normal @ (-c, 0., c)) > .9 and abs(frame.origin @ (-c, 0., c)) < 1e-9)
    node = next(node for node, point in mesh.nodes.items() if np.allclose(point, place(3., 1., 0.), atol=1e-6))
    project.plate_sections.pop("lost", None)
    built = build_fe_model(project, mesh, require_loads=False, require_supports=False)
    model = built.fe_model
    dofs = model.mesh.nodes[node].dofs
    tie = SimpleNamespace(terms=tuple((dofs[axis], part * c) for axis, part in enumerate(direction) if part), rhs=value)
    changed = SimpleNamespace(mesh=model.mesh, materials=model.materials, boundary_conditions=[], constraint_equations=[tie])
    assert (number in MembraneOperator(SimpleNamespace(fe_model=changed, mesh=mesh), found, frames).reasons) == refused


# --- fifth review ----------------------------------------------------------------------------------------------------

def of_the_deck(project, mesh, built, solutions):
    from anyfem.panel_buckling import solution_loads
    found = mesh._anyfem_panels
    frames = panel_frames(project, found)
    results = check_panels(project, found, frames, solution_loads(MembraneOperator(built, found, frames), found, frames, solutions, mesh))
    flat = [number for number, frame in enumerate(frames) if frame is not None and abs(frame.normal[2]) > .5]
    assert flat
    return [results[number] for number in flat]


def test_a_solution_with_free_rigid_movements_is_refused_whatever_its_route_is_called():
    from anyfem.solve.run import solve_linear_static
    project = shortened(0.)
    mesh = project.generate_mesh(target_size=.25)
    solution = solve_linear_static(project, mesh=mesh)
    assert all(own.use is not None for own, in of_the_deck(project, mesh, solution.built, [solution]))
    for rank in ({"rank": 5}, {}, None):
        other = replace(solution, info={**solution.info, "nullspace_info": rank})
        assert all(own.use is None for own, in of_the_deck(project, mesh, solution.built, [other]))


@pytest.mark.parametrize("tolerance", [None, 1e-6])
def test_cases_that_were_put_together_from_common_load_shapes_are_refused(tolerance):
    from anyfem.model.attributes import LoadCase
    from anyfem.solve.run import solve_linear_static_many
    project = shortened(0.)
    pushed = project.load_cases["default"].pressures[0]
    names = [f"case {number}" for number in range(8)]
    for number, name in enumerate(names):
        project.load_cases[name] = LoadCase(name, pressures=[replace(pushed, id=f"own {number}", value=100. + number)])
    mesh = project.generate_mesh(target_size=.25)
    solution = solve_linear_static_many(project, mesh=mesh, load_cases=names, load_tolerance=tolerance)
    assert ("load_compression" in solution.info) == (tolerance is not None)
    for own in of_the_deck(project, mesh, solution.built, solution.shapes):
        assert all((result.use is None) == (tolerance is not None) for result in own)
        assert tolerance is None or all("load_tolerance" in result.reasons[0] for result in own)


@pytest.mark.parametrize("which", ["free end", "held side"])
def test_a_moment_through_a_connection_is_seen_at_a_free_end_too(which):
    from types import SimpleNamespace
    project, mesh, built, found, frames, (number, *_), _operator = solved(strip(stiff=False))
    panel = found.panels[number]
    if which == "free end":
        panel = replace(panel, sides=tuple(replace(side, kinds=("free",), plates=(), beams=(), roles=()) if abs(side.start[0] - 3) + abs(side.end[0] - 3) < 1e-9
                                           else side for side in panel.sides))
        found = replace(found, panels=tuple(panel if name == number else other for name, other in enumerate(found.panels)))
    model = built.fe_model
    end = [node for node, point in mesh.nodes.items() if abs(point[0] - 3) < 1e-9 and abs(point[2]) < 1e-9]
    far = max(mesh.nodes) + 1000
    ties = [SimpleNamespace(terms=((model.mesh.nodes[node].dofs[4], 1.), (10 ** 6 + 4, -1.)), rhs=0.) for node in end]
    nodes = {**model.mesh.nodes, far: SimpleNamespace(dofs=[10 ** 6 + axis for axis in range(6)], x=3., y=1., z=0.)}
    fe_mesh = SimpleNamespace(nodes=nodes, elements=model.mesh.elements)
    for name in ("point_masses", "concentrated_masses"):
        setattr(fe_mesh, name, {})
    changed = SimpleNamespace(mesh=fe_mesh, materials=model.materials, boundary_conditions=[], constraint_equations=ties)
    from anyfem.panel_buckling import _held_between
    _reasons, connected = _held_between(changed, mesh, found, frames)
    assert number in connected


@pytest.mark.parametrize("rows, refused", [
    ([((1., 0., 0.), .01)], False),
    ([((1., 0., 0.), .01), ((.6, 0., .8), 0.)], True),              # together they move it across the plate
    ([((1., 0., 0.), .01), ((0., 0., 1.), 0.)], False),
    ([((1., 0., 0.), 0.), ((.6, 0., .8), 0.)], False)])
def test_movements_given_by_several_supports_are_seen_together(rows, refused):
    from types import SimpleNamespace
    project, mesh, built, found, frames, (number,), _operator = solved(strip(stiff=False))
    node = next(node for node, point in mesh.nodes.items() if np.allclose(point, (3., 1., 0.), atol=1e-9))
    model = built.fe_model
    dofs = model.mesh.nodes[node].dofs
    ties = [SimpleNamespace(terms=tuple((dofs[axis], part) for axis, part in enumerate(direction) if part), rhs=value) for direction, value in rows]
    changed = SimpleNamespace(mesh=model.mesh, materials=model.materials, boundary_conditions=[], constraint_equations=ties)
    assert (number in MembraneOperator(SimpleNamespace(fe_model=changed, mesh=mesh), found, frames).reasons) == refused


@pytest.mark.parametrize("what", ["nothing", "material", "plate", "stiffener"])
def test_a_model_that_was_solved_with_other_values_is_refused_after_they_are_put_back(what):
    from anyfem.solve.run import solve_linear_static
    project = shortened(0.)
    mesh = project.generate_mesh(target_size=.25)
    group = {"nothing": {}, "material": project.materials, "plate": project.plate_sections, "stiffener": project.beam_sections}[what]
    kept = dict(group)
    for name, item in kept.items():
        group[name] = (replace(item, constants={**item.constants, "elastic_modulus": 5e10}) if what == "material" else replace(item, thickness=item.thickness * 1.5) if what == "plate"
                       else replace(item, web_height=item.web_height * 1.5))
    solution = solve_linear_static(project, mesh=mesh)
    group.update(kept)
    assert all((own.use is None) == (what != "nothing") for own, in of_the_deck(project, mesh, solution.built, [solution]))


def test_a_mesh_with_another_number_of_panels_is_a_refusal_and_no_error():
    from anyfem.panel_buckling import solution_loads
    from anyfem.solve.run import solve_linear_static
    project = shortened(0.)
    mesh = project.generate_mesh(target_size=.25)
    solution = solve_linear_static(project, mesh=mesh)
    operator = MembraneOperator(solution.built, mesh._anyfem_panels, panel_frames(project, mesh._anyfem_panels))
    other = strip(stiff=False)
    other_mesh = other.generate_mesh(target_size=.25)
    found = other_mesh._anyfem_panels
    frames = panel_frames(other, found)
    results = check_panels(other, found, frames, solution_loads(operator, found, frames, [solution], other_mesh))
    assert len(results) == len(found.panels) and all(own.use is None for own, in results)
    assert any("another mesh" in reason for own, in results for reason in own.reasons)


# --- rules moved to ANYbuckling ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("factor", [0, float("nan"), -1., "1.15", .05])
def test_a_material_factor_that_is_no_factor_refuses_every_case(factor):
    project = strip()
    found = project.generate_mesh(target_size=.25)._anyfem_panels
    frames = panel_frames(project, found)
    results = check_panels(project, found, frames, loads_of(found, frames, along=50.), material_factor=factor)
    assert results and all(result.use is None and result.reasons for result, in results)


def test_the_longest_of_opposite_edges_counts():
    """A rectangle within the tolerance of the geometry: its frame may be the shorter of two edges."""
    project = strip()
    found = project.generate_mesh(target_size=.25)._anyfem_panels
    frames = panel_frames(project, found)
    loads = loads_of(found, frames, along=50., pressure=.05)
    shorter = tuple(frame and replace(frame, length=frame.length - 5e-8, width=frame.width - 5e-8) for frame in frames)
    whole, reduced = (check_panels(project, found, given, loads) for given in (frames, shorter))
    assert any(result.use for result, in whole) and [r.use for r, in reduced] == [r.use for r, in whole]


@pytest.mark.parametrize("corners, length, width", [
    ([(0, 0), (1, 0), (1, .99999998), (0, 1.00000004)], 1.00000004, 1.00000004), ([(0, 0), (3, 0), (3.00000005, 1), (0, 1)], 3.00000005, 1.)])
def test_length_and_width_are_each_the_longest_of_two_edges(corners, length, width):
    """A square within the tolerance is as long as it is wide: a length shorter than the width would be refused."""
    from types import SimpleNamespace
    from anyfem.panel_buckling import PanelFrame, _extent
    places = [np.array([*corner, 0.]) for corner in corners]
    sides = [SimpleNamespace(start=a, end=b, length=float(np.linalg.norm(b - a))) for a, b in zip(places, places[1:] + places[:1])]
    frame = PanelFrame(places[0], np.array([1., 0, 0]), np.array([0, 1., 0]), np.array([0, 0, 1.]), sides[0].length, sides[1].length)
    assert _extent(SimpleNamespace(sides=sides), frame) == pytest.approx((length, width), abs=1e-12)


def test_a_plate_that_is_square_within_the_tolerance_is_not_shorter_than_wide():
    '''Sides of 1.00000002 and 1.00000004 m by the frame's rules: the width may not come out as the longer side.'''
    from types import SimpleNamespace
    from anyfem.panel_buckling import PanelFrame, _extent
    corners = [(0, 0, 0), (1.00000002, 0, 0), (1.00000002, 1, 0), (0, 1.00000004, 0)]
    sides = [SimpleNamespace(start=np.array(a, float), end=np.array(b, float), length=float(np.linalg.norm(np.subtract(b, a)))) for a, b in zip(corners, corners[1:] + corners[:1])]
    frame = PanelFrame(np.zeros(3), np.array([1., 0, 0]), np.array([0, 1., 0]), np.array([0, 0, 1.]), 1.00000002, 1.)
    length, width = _extent(SimpleNamespace(sides=sides), frame)
    assert length >= width == pytest.approx(1.00000004, abs=1e-12)
