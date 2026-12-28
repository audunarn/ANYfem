"""Panels with their elements, their mean stresses, and the checks of ANYbuckling: small models with known answers."""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import numpy as np
import pytest
from anygeometry import EntityRef

from anyfem.application import examples
from anyfem.mesh_jobs import mesh_semantic_hash
from anyfem.model.attributes import LoadCase, Pressure
from anybuckling.panels import FREE_END
from anyfem.panel_buckling import TOO_FEW, MembraneOperator, PanelStiffener, check_panels, combined, panel_edges, panel_frames, panel_loads
from anyfem.panel_mesh import PreparedPanels, polygon_measures
from anyfem.post.shell_axes_record import recover_shell_axes_record
from anyfem.solve.run import solve_linear_static, solve_linear_static_many
from test_plate_panels import beam, model, plate

pytest.importorskip("anybuckling")

WATER = 18.e3


@lru_cache
def barge(order="linear"):
    """The 5 m section with its bending case and a second one: water under the bottom, the same load on the deck."""
    project = examples.floating_barge_section()
    project.set_element_order(order)
    case = LoadCase("water")
    for sheet in project.geometry.sheets.values():
        push = {"Bottom": 1., "Deck": -1.}.get(sheet.name)
        for use in sheet.face_use_ids if push else ():
            face = project.geometry.face_uses[use].face_id
            case.pressures.append(Pressure(EntityRef("face", face), push * float(project.geometry.faces[face].surface.normal[2]) * WATER))
    project.load_cases["water"] = case
    mesh = project.generate_mesh()
    solution = solve_linear_static_many(project, mesh=mesh, load_cases=("default", "water"), load_tolerance=None)
    found = mesh._anyfem_panels
    frames = panel_frames(project, found)
    operator = MembraneOperator(solution.built, found, frames)
    loads = panel_loads(operator, found, frames, np.column_stack([shape.displacements for shape in solution.shapes]),
                        [shape.built.load_case for shape in solution.shapes], mesh)
    return project, mesh, found, frames, solution, operator, loads


@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_every_element_is_in_the_panel_of_its_place(order):
    project, mesh, found, frames, *_ = barge(order)
    elements = [element for own in found.elements for element in own]
    assert not found.problem and len(found.panels) == 121 and not any(found.reasons)
    assert sorted(elements) == sorted([*mesh.quads, *mesh.tris])
    for panel, frame, own in zip(found.panels, frames, found.elements):
        for element in own:                                 # an independent look: the element's middle lies in the rectangle
            middle = np.mean([mesh.nodes[node] for node in mesh.quads[element][:4]], axis=0) - frame.origin
            assert 0 < middle @ frame.along < frame.length and 0 < middle @ frame.across < frame.width
            assert abs(middle @ frame.normal) < 1e-9
        assert abs(np.cross(frame.along, frame.across) @ frame.normal) == pytest.approx(1, abs=1e-12)
        assert {round(panel.length, 9), round(panel.width, 9)} == {round(frame.length, 9), round(frame.width, 9)}


def test_elements_of_another_panel_are_refused():
    _project, mesh, found, *_ = barge()
    same = {}
    for number, panel in enumerate(found.panels):
        same.setdefault((panel.length, panel.width, panel.cells[0][0]), []).append(number)
    one, two = next(numbers for numbers in same.values() if len(numbers) > 1)[:2]
    # Exchanged with a panel of the same size, only the place is wrong.
    faces = [(number,) for number in range(len(found.panels))]
    faces[one], faces[two] = faces[two], faces[one]
    lists = replace_lists(mesh, dict(enumerate(found.elements)))
    made = PreparedPanels(found.panels, tuple(faces), ("",) * len(faces), ()).on_mesh(lists)
    assert {number for number, reason in enumerate(made.reasons) if reason == "elements in another place than the panel"} == {one, two}
    lists.elements_of_face[0] = lists.elements_of_face[0][:-1]
    faces = [(number,) for number in range(len(found.panels))]
    made = PreparedPanels(found.panels, tuple(faces), ("",) * len(faces), ()).on_mesh(lists)
    assert "another area" in made.reasons[0] and not any(made.reasons[1:])


def replace_lists(mesh, lists):
    from copy import copy
    made = copy(mesh)
    made.elements_of_face = lists
    return made


def test_the_mesh_and_its_hash_do_not_know_the_panels():
    _project, mesh, *_ = barge()
    inputs = dict(model_hash="", mesh_input_hash="", structural_preparation={})
    before, panels = mesh_semantic_hash(mesh, **inputs), mesh._anyfem_panels
    try:
        mesh._anyfem_panels = None
        assert mesh_semantic_hash(mesh, **inputs) == before
    finally:
        mesh._anyfem_panels = panels


def test_a_mesh_from_the_kept_preparation_has_its_panels_too():
    project = examples.floating_barge_section()
    first, second = project.generate_mesh(), project.generate_mesh()
    assert project._last_mesh_execution["preparation_cache_hit"]
    assert second._anyfem_panels == first._anyfem_panels and second._anyfem_panels.panels


@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_mean_membrane_force_equals_the_certified_record(order):
    """The record has forces at stations: 4 of equal weight, or 9 Gauss points whose plain mean would be wrong."""
    _project, mesh, _found, frames, solution, operator, _loads = barge(order)
    record = recover_shell_axes_record(solution.built.fe_model, solution.shapes[0].displacements)
    record = record[0] if isinstance(record, tuple) else record
    row = {int(element): number for number, element in enumerate(record["element_ids"])}
    forces, offsets = operator.forces(solution.shapes[0].displacements)[:, :, 0], record["station_offsets"]
    one = np.array([5., 8., 5.]) / 18
    worst = plain = 0.
    for number, element in enumerate(operator.element.tolist()):
        frame = frames[operator.panel[number]]
        corners = np.array([mesh.nodes[node] for node in mesh.quads[element][:4]])
        if np.linalg.norm(corners[0] - corners[1] + corners[2] - corners[3]) > 1e-9:
            continue                                        # Gauss weights alone are right for a parallelogram
        tensors = record["membrane_tensors"][offsets[row[element]]:offsets[row[element] + 1]]
        weights = np.outer(one, one).ravel() if len(tensors) == 9 else np.full(len(tensors), 1 / len(tensors))
        means = [np.einsum("s,sij->ij", w, tensors) for w in (weights, np.full(len(tensors), 1 / len(tensors)))]
        for mean, name in zip(means, ("worst", "plain")):
            wanted = [frame.along @ mean @ frame.along, frame.across @ mean @ frame.across, frame.along @ mean @ frame.across]
            difference = np.abs(forces[:, number] - wanted).max()
            worst, plain = (max(worst, difference), plain) if name == "worst" else (worst, max(plain, difference))
    largest = np.abs(forces).max()
    assert worst < 1e-10 * largest
    if order == "quadratic":
        assert plain > 1e-3 * largest                       # why the stations need their weights


def test_panel_stresses_balance_the_loads():
    """Virtual work of a displacement that grows along the barge: the axial forces of plates and beams in a bay add to nothing."""
    _project, mesh, _found, frames, solution, operator, _loads = barge()
    model = solution.built.fe_model
    for case, shape in enumerate(solution.shapes):
        u = np.asarray(shape.displacements)
        forces = operator.forces(u)[:, :, 0]
        for start, end in ((0., 2.5), (2.5, 4.), (4., 5.)):
            plates = beams = moment = size = 0.
            for number, panel in enumerate(operator.panel.tolist()):
                frame = frames[panel]
                place = frame.origin + operator.place[number] @ np.array([frame.along, frame.across])
                if start < place[0] < end and abs(frame.normal[0]) < .5:
                    a, b = frame.along[0], frame.across[0]
                    force = (forces[0, number] * a * a + forces[1, number] * b * b + 2 * forces[2, number] * a * b) * operator.area[number]
                    plates, moment, size = plates + force, moment + force * place[2], size + abs(force)
            for element in mesh.beams:
                beam = model.mesh.elements[element]
                points = np.array([mesh.nodes[node] for node in beam.node_ids])
                if start < points.mean(axis=0)[0] < end and np.ptp(points[:, 0]) > 1e-9:
                    field = np.zeros((len(points), 6))
                    field[:, 0] = points[:, 0] - points[0, 0]
                    force = field.ravel() @ beam.compute_stiffness_matrix(model.mesh, model.materials[beam.material_name]) @ u[list(beam.get_dof_mapping(model.mesh))]
                    beams, moment = beams + force, moment + force * points.mean(axis=0)[2]
            assert abs(plates + beams) < 1e-9 * size
            if case == 0:                                   # less the bending inside each plate element and beam
                applied = 2126270.850631355 * 11 * 2.5
                assert .99 < moment / (end - start) / applied < 1.


def test_pressure_total_and_its_side():
    project, _mesh, found, frames, _solution, operator, loads = barge()
    area = np.bincount(operator.panel, operator.area, len(frames))
    edges, _why = panel_edges(project, found, frames)
    seen, stiffeners = set(), 0
    for number, frame in enumerate(frames):
        plate = "side" if abs(frame.normal[2]) < .5 else "deck" if frame.origin[2] > 1 else "bottom"
        push = {"side": 0., "deck": -1., "bottom": 1.}[plate]
        assert loads.pressure[number] @ [1, 0] == 0
        assert loads.pressure[number, 1] * frame.normal[2] == pytest.approx(push * WATER / 1e6, rel=1e-12)
        seen.add(plate)
        for item in [edge for pair in edges[number] or () for edge in pair if isinstance(edge, PanelStiffener)]:    # all stand inside the barge
            stiffeners += 1
            inward = np.array([5 / 2, 0., 1.25]) - frame.origin
            assert item.front == (inward @ frame.normal > 0)
    assert seen == {"side", "deck", "bottom"} and stiffeners > 50
    total = sum(loads.pressure[number, 1] * 1e6 * area[number] for number, frame in enumerate(frames) if frame.origin[2] == 0 and abs(frame.normal[2]) > .5)
    assert abs(total) == pytest.approx(WATER * 11 * 5, rel=1e-12)
    results = check_panels(project, found, frames, combined(loads, [[0, 1], [0, -1]]), variation=False)     # only the side
    checked = [pair for pair in results if pair[0].use is not None and pair[0].inputs["pressure"]]
    assert checked and all((pair[0].inputs["pressure_side"], pair[1].inputs["pressure_side"]) == ("plate side", "stiffener side") for pair in checked)


def test_combinations_equal_a_direct_solution():
    project, mesh, found, frames, solution, operator, loads = barge()
    both = replace(project.load_cases["water"], line_loads=list(project.load_cases["default"].line_loads))
    direct = solve_linear_static(project, mesh=mesh, load_case=both)
    alone = panel_loads(operator, found, frames, direct.displacements, [direct.built.load_case], mesh)
    added = combined(loads, [[1, 1]])
    for name in ("along", "across", "shear", "pressure"):
        assert np.abs(getattr(added, name) - getattr(alone, name)).max() < 1e-6


def strip(width=2., stiff=True, front=True, free=()):
    """A 3 x 2 m plate with upright plates on all sides but the free ones, and one stiffener in the middle."""
    project = model()
    plate(project, ((0, 0, 0), (3, 0, 0), (3, width, 0), (0, width, 0)))
    walls = dict(front=((0, 0), (3, 0)), right=((3, 0), (3, width)), back=((3, width), (0, width)), left=((0, width), (0, 0)))
    for a, b in (wall for name, wall in walls.items() if name not in free):
        plate(project, ((*a, -.5), (*b, -.5), (*b, .5), (*a, .5)))
    if stiff:
        if not front:
            project.beam_sections["stiffener"] = replace(project.beam_sections["stiffener"], web_direction=(0., 0., -1.))
        beam(project, (0, width / 2, 0), (3, width / 2, 0))
    return project


def loads_of(found, frames, along=0., across=0., shear=0., pressure=0.):
    """Given loads, without a solution."""
    from anyfem.panel_buckling import PanelLoads
    one = np.ones((len(found.panels), 1))
    return PanelLoads(along * one, across * one, shear * one, pressure * one, np.zeros((4, 2, len(found.panels), 1)), ((),) * len(found.panels))


@pytest.mark.parametrize("front", [True, False])
def test_pressure_side_follows_the_stiffener(front):
    project = strip(front=front)
    mesh = project.generate_mesh(target_size=.25)
    found, frames = mesh._anyfem_panels, None
    frames = panel_frames(project, found)
    flat = [number for number, frame in enumerate(frames) if frame is not None and abs(frame.normal[2]) > .5]
    edges, why = panel_edges(project, found, frames)
    assert len(flat) == 2 and not any(why[number] for number in flat)
    for number in flat:
        ends, sides = edges[number]
        (item,) = [side for side in sides if isinstance(side, PanelStiffener)]
        assert item.front == (front == (frames[number].normal[2] > 0)) and item.continues == (False, False) and item.other_width == 1.
        assert set(ends) <= {"plate", "girder"} and set(sides) - {item} <= {"plate", "girder"}
        upward = loads_of(found, frames, along=50., pressure=.01 * frames[number].normal[2])      # pushes up: acts from below
        result = check_panels(project, found, frames, upward)[number][0]
        assert result.inputs["pressure_side"] == ("plate side" if front else "stiffener side")


def test_no_stiffener_gives_the_plate_check():
    from anybuckling import FlatStru
    project = strip(stiff=False)
    mesh = project.generate_mesh(target_size=.25)
    found = mesh._anyfem_panels
    frames = panel_frames(project, found)
    number = next(number for number, frame in enumerate(frames) if frame is not None and abs(frame.normal[2]) > .5)
    result = check_panels(project, found, frames, loads_of(found, frames, 40., 10., -5., .002))[number][0]
    plate = FlatStru("Flat plate, unstiffened")
    plate.set_material(355, 210000, 1.15, .3)
    plate.set_plate_geometry(spacing=2000, thickness=12, span=3000)
    plate.set_stresses(.002, 40, 40, 10, 10, 5)
    assert result.use == pytest.approx(plate.get_buckling_results()["Plate"]["Plate buckling"], rel=1e-12) and result.use > 0
    assert result.governs == "Plate: buckling" and "6.2-6.6" in result.clause and not result.notes


def flat_results(project, **stresses):
    """Results of the flat panels, with a free edge no reason to refuse the panel itself: the check must decide on its own."""
    found = project.generate_mesh(target_size=.25)._anyfem_panels
    found = replace(found, panels=tuple(replace(panel, refused=tuple(reason for reason in panel.refused if reason != "a free edge"))
                                        for panel in found.panels))
    frames = panel_frames(project, found)
    results = check_panels(project, found, frames, loads_of(found, frames, **stresses))
    return [results[number][0] for number, frame in enumerate(frames) if frame is not None and abs(frame.normal[2]) > .5]


@pytest.mark.parametrize("stiff", [True, False])
def test_a_free_short_side_is_an_end_of_the_panel(stiff):
    loads = dict(along=50., across=5., shear=3., pressure=.01)
    held, free = (flat_results(strip(stiff=stiff, free=sides), **loads) for sides in ((), ("right",)))
    assert len(held) == len(free) == (2 if stiff else 1)
    for one, other in zip(held, free):
        assert other.use == one.use > 0 and other.checks == one.checks
        assert FREE_END in other.notes and FREE_END not in one.notes
        if stiff:                                           # not known to go on: also calculated as cut short
            assert any(note.startswith("a stiffener that ends at a support") for note in other.notes)


@pytest.mark.parametrize("stiff, free, reason", [
    (False, ("front",), "a free long side"),
    (False, ("front", "right"), "a free long side"),
    (True, ("left", "right"), "a stiffener that is free at both ends"),
])
def test_other_free_sides_are_refused(stiff, free, reason):
    for result in flat_results(strip(stiff=stiff, free=free), along=50.):
        assert result.use is None and result.reasons == (reason,)


def test_no_side_of_a_square_is_its_short_one():
    (result,) = flat_results(strip(width=3., stiff=False, free=("right",)), along=50.)
    assert result.use is None and result.reasons == ("a free long side",)


def test_refusals_say_why():
    project, _mesh, found, frames, _solution, operator, loads = barge()
    results = check_panels(project, found, frames, loads)
    for number, (panel, (result, _other)) in enumerate(zip(found.panels, results)):
        assert (result.use is None) == bool(result.reasons)
        assert result.edition == "DNV-RP-C201, October 2010"      # in every result, refused or not
        if panel.status != "ready":
            assert result.reasons[0] in panel.unclear + panel.refused
        else:                                               # refused exactly when the elements are in one row
            place = operator.place[operator.panel == number].round(6)
            assert (result.use is None) == (min(len(set(place[:, 0])), len(set(place[:, 1]))) < 2)
            assert result.reasons in ((), (TOO_FEW,))
    # 13 panels have two rows each way.  Whether the 40 with a free end are ready is for the search of the panels to say.
    ready = sum(panel.status == "ready" for panel in found.panels)
    assert ready in (81, 121) and sum(one.use is not None for one, _two in results) == 13
    assert sum(one.use is not None for one, _two in check_panels(project, found, frames, loads, variation=False)) == ready
    # What is not proved about the elements or the loads refuses the panel as well.
    number = next(number for number, (one, _two) in enumerate(results) if one.use is not None)
    known = list(loads.reasons)
    known[number] = ("elements in another place than the panel",)
    again = check_panels(project, found, frames, replace(loads, reasons=tuple(known)))
    assert again[number][0].reasons == ("elements in another place than the panel",) and again[number][0].use is None


def test_a_steel_without_yield_stress_is_refused():
    from anyfem import Material
    project = strip()
    project.materials["S355"] = Material("S355", 2.1e11, .3)
    found = project.generate_mesh(target_size=.5)._anyfem_panels
    frames = panel_frames(project, found)
    number = next(number for number, frame in enumerate(frames) if frame is not None and abs(frame.normal[2]) > .5)
    assert check_panels(project, found, frames, loads_of(found, frames, 40.))[number][0].reasons == ("a material without a known yield stress for this thickness",)


def test_a_force_across_the_plate_that_is_no_pressure_is_refused():
    _project, mesh, found, frames, solution, operator, _loads = barge("quadratic")
    case = solution.shapes[0].built.load_case
    number = next(n for n, frame in enumerate(frames) if abs(frame.normal[2]) > .5 and found.elements[n])
    node = mesh.quads[found.elements[number][0]][0]
    from copy import copy
    pushed = copy(case)
    pushed.nodal_loads = dict(case.nodal_loads)
    inside = [n for e in found.elements[number] for n in mesh.quads[e]
              if 1e-6 < (np.subtract(mesh.nodes[n], frames[number].origin) @ frames[number].along) < frames[number].length - 1e-6
              and 1e-6 < (np.subtract(mesh.nodes[n], frames[number].origin) @ frames[number].across) < frames[number].width - 1e-6]
    node = inside[0] if inside else node
    pushed.nodal_loads[node] = np.array([0., 0., 1., 0., 0., 0.])
    made = panel_loads(operator, found, frames, solution.shapes[0].displacements, [pushed], mesh)
    assert made.case_reasons[number, 0] == ("a force across the plate that is not a pressure",)


def test_an_element_that_breaks_the_principle_is_refused():
    _project, _mesh, found, frames, solution, *_ = barge()
    model = solution.built.fe_model

    # Only the element's own answer is changed; the solver's model is not touched.
    element = found.elements[0][0]
    own = model.mesh.elements[element]
    shell = type("Shell", (), {"node_ids": own.node_ids, "thickness": own.thickness, "material_name": own.material_name})()
    fake = type("M", (), {"mesh": type("E", (), {"elements": {element: shell}})(), "materials": model.materials})()
    shell.get_dof_mapping = lambda _mesh: own.get_dof_mapping(model.mesh)
    shell.compute_stiffness_matrix = lambda _mesh, material: 1.001 * np.asarray(own.compute_stiffness_matrix(model.mesh, material))
    assert MembraneOperator._element(fake, solution.built.mesh, frames[0], element) == "an element that does not carry a constant membrane stress exactly"
    shell.compute_stiffness_matrix = lambda _mesh, material: own.compute_stiffness_matrix(model.mesh, material)
    assert not isinstance(MembraneOperator._element(fake, solution.built.mesh, frames[0], element), str)


def test_the_loads_of_a_panel_for_anybuckling():
    """MPa here, Pa there; the change of each quantity over the length and over the width goes with its mean."""
    from anybuckling.panels import PanelLoad
    from anyfem.panel_buckling import _load
    _project, _mesh, found, frames, *_ = barge()
    loads = loads_of(found, frames, along=10., across=-4., shear=-3., pressure=.02)
    loads.slopes[:, :, 0, 0] = [[2., 6.], [1., 3.], [.5, .25], [.01, 0.]]
    loads = replace(loads, beyond=np.full((len(found.panels), 1), .004))
    assert _load(loads, 0, 0, True) == PanelLoad((10e6, 2e6, 6e6), (-4e6, 1e6, 3e6), (-3e6, .5e6, .25e6), (.02e6, .01e6, 0.), .004e6)
    assert _load(loads, 0, 0, False) == PanelLoad(10e6, -4e6, -3e6, .02e6)


def test_what_holds_each_edge_is_said_in_the_directions_of_the_frame():
    """Against the coordinates of the beams, for every panel of the barge: a stiffener that goes on has another part there."""
    project, _mesh, found, frames, *_ = barge()
    edges, _why = panel_edges(project, found, frames)
    beams = [(np.array(side.start), np.array(side.end)) for panel in found.panels for side in panel.sides if side.kinds == ("beam",)]
    seen = set()
    for number, (frame, own) in enumerate(zip(frames, edges)):
        if own is None:
            continue
        o, a, b, l, w = frame.origin, frame.along, frame.across, frame.length, frame.width
        for held, start, end in ((own[0][0], o, o + w * b), (own[0][1], o + l * a, o + l * a + w * b), (own[1][0], o, o + l * a), (own[1][1], o + w * b, o + w * b + l * a)):
            side, = [side for side in found.panels[number].sides if np.allclose((np.array(side.start) + side.end) / 2, (start + end) / 2)]
            assert held == ("free" if side.kinds == ("free",) else held)
            assert isinstance(held, PanelStiffener) == (side.kinds == ("beam",) and side.roles != ("girder",))
            if isinstance(held, PanelStiffener):
                step = (end - start) / np.linalg.norm(end - start)
                def leaves(point, direction):
                    return any(np.allclose(p, point) and (q - p) @ direction > .999 * np.linalg.norm(q - p) for one, two in beams for p, q in ((one, two), (two, one)))
                assert held.continues[0] <= leaves(start, -step) and held.continues[1] <= leaves(end, step)
                seen.add(held.continues)
    assert len(seen) > 1


def bent_plate(size, width=2., largest=110., smallest=40.):
    """A 3 m long plate, 12 mm, bent in its plane: compression along x from ``largest`` at one side to ``smallest`` at the other.

    The displacements of that stress are quadratic, so that elements with 8 nodes carry it exactly.
    """
    from anyfem.model.attributes import Support
    from anyfem.solve.build import build_fe_model
    project = strip(width, stiff=False)
    del project.plate_sections["lost"]
    upright = [face for face in project.geometry.faces if abs(project.geometry.faces[face].surface.normal[2]) < .5]
    project.add_support(Support("held", EntityRef("face", upright[0]), {"ux": 0., "uy": 0., "uz": 0.}))     # to be solvable; not solved
    project.load_cases["default"] = LoadCase("default", pressures=[Pressure(EntityRef("face", upright[1]), 1.)])
    project.set_element_order("quadratic")
    mesh = project.generate_mesh(target_size=size)
    found, built = mesh._anyfem_panels, build_fe_model(project, mesh)
    frames = panel_frames(project, found)
    number = next(number for number, frame in enumerate(frames) if frame is not None and abs(frame.normal[2]) > .5)
    material = project.materials["S355"]
    mean, slope = -(largest + smallest) / 2 * 1e6, (largest - smallest) / width * 1e6      # Pa, Pa/m
    moved = np.zeros(6 * len(mesh.nodes))
    for name, (x, y, _z) in mesh.nodes.items():
        along, across = built.node_dofs(name)[:2]
        y = y - width / 2
        moved[along] = (mean + slope * y) * x / material.elastic_modulus
        moved[across] = -(material.poisson_ratio * (mean * y + slope * y * y / 2) + slope * x * x / 2) / material.elastic_modulus
    loads = panel_loads(MembraneOperator(built, found, frames), found, frames, moved[:, None], [built.load_case], mesh)
    return project, found, frames, loads, number


def test_a_plate_that_only_the_variation_fails():
    """By hand (section 6.6): the mean of 75 MPa uses 0.931 by (6.4) and 0.933 by (6.25); 110 and 40 MPa use 1.137, and
    1.294 in the combined check that section 6.9 asks for as well: (6.18) has the squares of the ratios."""
    project, found, frames, loads, number = bent_plate(.5)
    mean = check_panels(project, found, frames, loads, variation=False)[number][0]
    result = check_panels(project, found, frames, loads)[number][0]             # the variation counts unless switched off
    assert sorted((result.inputs["sigma_x1"], result.inputs["sigma_x2"])) == pytest.approx([40, 110], abs=1e-6)
    assert mean.use < 1 < result.use
    assert mean.use == pytest.approx(.933139577, abs=1e-6)
    assert result.use == pytest.approx(1.137435709 ** 2, abs=1e-6)


def test_one_row_of_elements_is_refused():
    project, found, frames, loads, number = bent_plate(1., width=.6)
    assert len(found.elements[number]) == 3                                     # one row of three
    result = check_panels(project, found, frames, loads)[number][0]
    assert result.use is None and result.reasons == (
        "too few elements to know how the stress varies over the panel: the mesh needs at least two rows each way, "
        "which smaller elements give, and in most panels the mesh setting \"mesh for buckling\"",)
    assert check_panels(project, found, frames, loads, variation=False)[number][0].use < 1


def test_every_result_says_which_beta_was_used():
    project, _mesh, found, frames, _solution, _operator, loads = barge()
    edges, _why = panel_edges(project, found, frames)
    seen = set()
    for own, (result, _other) in zip(edges, check_panels(project, found, frames, loads)):
        stiff = own is not None and any(isinstance(edge, PanelStiffener) for pair in own for edge in pair)
        expected = "" if result.use is None else "1.0" if stiff else "no stiffener"
        assert result.beta == expected
        seen.add(expected)
    assert seen >= {"", "1.0"}
    project = strip(stiff=False)
    found = project.generate_mesh(target_size=.5)._anyfem_panels
    frames = panel_frames(project, found)
    results = check_panels(project, found, frames, loads_of(found, frames, 40.))
    assert {result.beta for result, in results if result.use is not None} == {"no stiffener"}


def test_measures_of_a_polygon():
    vector, moment = polygon_measures([(1, 0, 0), (3, 0, 0), (3, 1, 0), (1, 1, 0)], np.zeros(3))
    assert vector.tolist() == [0, 0, 2] and moment == pytest.approx([4, 1, 0])


def test_the_specified_yield_stress_is_used():
    from anyfem import Material, steel
    from anyfem.panel_buckling import specified_yield
    assert steel("S355", .012).yield_stress == 357e6            # true stress of DNV-RP-C208
    assert specified_yield(steel("S355", .012), .012, .008) == 355e6
    assert specified_yield(steel("S235", .006), .006) == 235e6
    assert specified_yield(steel("S420", .03), .03, .01) == 400e6
    assert specified_yield(steel("S355", .012), .02) == 345e6   # a steel for thin plates on a thicker one
    assert specified_yield(steel("S355", .02), .012) == 345e6
    assert specified_yield(steel("S420", .012), .08) is None    # outside the table
    assert specified_yield(Material("mine", 2.1e11, .3, yield_stress=315e6), .02) == 315e6
    assert specified_yield(Material("none", 2.1e11, .3), .02) is None
