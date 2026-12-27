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
    from anyfem.panel_buckling import _turned
    *_, mean, spread = _turned(loads, number, 0, True, True)
    assert abs(mean) + spread >= .05 * (1 - 1e-12)
    # A combination is no less careful.
    *_, mean, spread = _turned(combined(loads, [[-2.]]), number, 0, True, True)
    assert abs(mean) + spread >= .1 * (1 - 1e-12)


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
    assert np.isnan(loads.slopes[:, :, number]).all()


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
