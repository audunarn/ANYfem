"""The warning about too few elements between stiffeners and other plates for local plate stress."""

from __future__ import annotations

import dataclasses
import json
import sys
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from anymesher.mesh import Coupling, Mesh

from anyfem.post.mesh_check import NEEDED, MeshCheck, warning_text


def plate(nx, ny, *, nodes=4, beams_at=(), rows_at=(), offset=False, height=lambda x, y: 0.0,
          triangles=False, keep=lambda i, j: True):
    """A plate of ``nx`` x ``ny`` squares, with beams along x = ``beams_at`` and y = ``rows_at``."""

    mesh = Mesh()
    step = 2 if nodes in (6, 8) else 1
    key = lambda i, j: 1 + i + j * (step * nx + 1)
    for j in range(step * ny + 1):
        for i in range(step * nx + 1):
            mesh.nodes[key(i, j)] = np.array([i / step, j / step, height(i / step, j / step)])
    number = 0
    for j in range(0, step * ny, step):
        for i in range(0, step * nx, step):
            if not keep(i // step, j // step):
                continue
            a, b, c, d = key(i, j), key(i + step, j), key(i + step, j + step), key(i, j + step)
            if nodes == 8:
                shells = [(a, b, c, d, key(i + 1, j), key(i + 2, j + 1), key(i + 1, j + 2), key(i, j + 1))]
            elif nodes == 6:
                m = key(i + 1, j + 1)
                shells = [(a, b, c, key(i + 1, j), key(i + 2, j + 1), m), (a, c, d, m, key(i + 1, j + 2), key(i, j + 1))]
            else:
                shells = [(a, b, c), (a, c, d)] if triangles else [(a, b, c, d)]
            for shell in shells:
                number += 1
                (mesh.tris if len(shell) in (3, 6) else mesh.quads)[number] = shell
    lines = [[key(step * column, j) for j in range(step * ny + 1)] for column in beams_at]
    lines += [[key(i, step * row) for i in range(step * nx + 1)] for row in rows_at]
    moved = 0
    for line in lines:
        if offset:
            raised = []
            for node in line:
                moved += 1
                raised.append(100000 + moved)
                mesh.nodes[100000 + moved] = mesh.nodes[node] - (0, 0, 0.2)
                mesh.couplings[100000 + moved] = Coupling(100000 + moved, (node,), (1.0,), (0.0, 0.0, -0.2))
            line = raised
        for j in range(0, len(line) - step, step):
            number += 1
            mesh.beams[number] = tuple(line[j:j + step + 1])
    return mesh


def across_of(mesh, quiet=(), loaded=None):
    """Element -> (elements across, needed) for the loaded elements with too few."""

    few = MeshCheck(mesh, quiet).few
    return {key: few[key] for key in (mesh.shells if loaded is None else loaded) if key in few}


def beam_along(mesh, nodes):
    """Beams from node to node."""

    for a, b in zip(nodes, nodes[1:]):
        mesh.beams[100000 + len(mesh.beams)] = (a, b)


def counts(found):
    return sorted(set(found.values()))


def left_of(mesh, x):
    return [key for key, nodes in mesh.shells.items() if max(mesh.nodes[n][0] for n in nodes) <= x + 1e-9]


def edge_nodes(mesh, axis, *values):
    return [key for key, point in mesh.nodes.items() if any(abs(point[axis] - v) < 1e-9 for v in values)]


@pytest.mark.parametrize("offset", [False, True])
@pytest.mark.parametrize("nodes", [4, 8, 6])
def test_the_limit_is_where_it_was_measured(nodes, offset):
    enough = NEEDED[nodes]
    for across in (1, 2, 3, 5, enough - 1, enough):
        mesh = plate(2 * across, 3 * enough, nodes=nodes, beams_at=(0, across, 2 * across), offset=offset)
        found = across_of(mesh)
        if across >= enough:
            assert found == {}
            continue
        assert counts(found) == [(across, enough)]
        assert sorted(found) == sorted(mesh.shells)


@pytest.mark.parametrize("nodes", [4, 8, 3, 6])
def test_five_rows_are_counted_as_five(nodes):
    size = {3: 4, 4: 4, 6: 6, 8: 8}[nodes]
    mesh = plate(40, 5, nodes=size if nodes != 3 else 4, triangles=nodes == 3, rows_at=(0, 5))
    assert counts(across_of(mesh)) == [(5, NEEDED[nodes])]


def test_one_shared_eight_node_row_names_only_its_own_need():
    mesh = plate(40, 6, nodes=8, rows_at=(0, 6))
    key = next(k for k, v in mesh.quads.items() if abs(mesh.nodes[v[0]][0] - 20) < 1e-9 and mesh.nodes[v[0]][1] == 0)
    a, b, c, d, ab, bc, cd, da = mesh.quads.pop(key)
    middle = max(mesh.nodes) + 1
    mesh.nodes[middle] = (mesh.nodes[a] + mesh.nodes[c]) / 2
    mesh.tris[key] = (a, b, c, ab, bc, middle)
    mesh.tris[max(mesh.shells) + 1] = (a, c, d, middle, cd, da)
    found = across_of(mesh)
    assert found[key] == (6, 8)  # the column with the two 6-node elements
    assert set(found.values()) == {(6, 8)} and len(found) < 20


def test_the_sentence():
    text = warning_text(2, 16, 123)
    assert "down to 2 elements between supporting lines (near element 123), about 16 are needed" in text
    assert "panel buckling check does not depend on this" in text
    assert "20 %" not in text and "membrane" not in text
    assert "down to 1 element between" in warning_text(1, 6, 1)


def test_only_plates_under_pressure_are_reported():
    mesh = plate(8, 40, beams_at=(0, 4, 8))
    assert across_of(mesh, loaded=[]) == {}
    left = left_of(mesh, 4)
    assert sorted(across_of(mesh, loaded=left)) == sorted(left)


@pytest.mark.parametrize("normal", [(1, 1, 1), (1, -2, 0.5), (0, 1, 1)])
def test_a_stiffened_plate_is_found_however_it_is_turned(normal):
    mesh = plate(4, 40, beams_at=(0, 4))
    z = np.array(normal, float) / np.linalg.norm(normal)
    x = np.cross(z, (0.3, 0.1, 1.0))
    x /= np.linalg.norm(x)
    turn = np.column_stack((x, np.cross(z, x), z))
    for key in mesh.nodes:
        mesh.nodes[key] = turn @ mesh.nodes[key]
    assert counts(across_of(mesh)) == [(4, 16)]


def test_reversed_windings_do_not_change_the_answer():
    mesh = plate(8, 40, beams_at=(0, 8))
    for key in list(mesh.quads)[::2]:
        mesh.quads[key] = mesh.quads[key][::-1]
    assert counts(across_of(mesh)) == [(8, 16)]


def test_curved_plating_is_left_out():
    curved = plate(8, 40, beams_at=(0, 8), height=lambda x, y: 0.05 * (x - 4) ** 2)
    assert across_of(curved) == {}
    # A cylinder of four facets with 20 degree turns between two rings.
    mesh = plate(4, 4, rows_at=(0, 4))
    angle = np.radians(20.0)
    radius = 0.5 / np.sin(angle / 2)
    for key, point in list(mesh.nodes.items()):
        theta = (point[0] - 2) * angle
        mesh.nodes[key] = np.array([radius * np.sin(theta), point[1], radius * np.cos(theta)])
    assert across_of(mesh) == {}


def test_one_carrying_line_does_not_make_a_span():
    assert across_of(plate(4, 40, beams_at=(0,))) == {}  # a cantilever with three free edges
    # A loaded quad that touches a stiffened plate at one corner only.
    mesh = plate(16, 40, beams_at=(0, 16))
    corner = 1 + 16 + 40 * 17
    for key, point in ((9001, (17.0, 40.0, 0.0)), (9002, (17.0, 41.0, 0.0)), (9003, (16.0, 41.0, 0.0))):
        mesh.nodes[key] = np.array(point)
    mesh.quads[9999] = (corner, 9001, 9002, 9003)
    assert across_of(mesh) == {}


def test_a_narrow_neck_is_not_hidden_by_a_wide_region():
    # Two elements wide for 40 rows, opening into 18 wide: only the neck is loaded.
    mesh = plate(18, 80, keep=lambda i, j: j >= 40 or i < 2)
    for x in (0, 2):
        beam_along(mesh, [n for n in edge_nodes(mesh, 0, x) if mesh.nodes[n][1] <= 40])
    neck = [k for k, v in mesh.quads.items() if max(mesh.nodes[n][1] for n in v) <= 40]
    found = across_of(mesh, loaded=neck)
    assert {found[k] for k in neck if max(mesh.nodes[n][1] for n in mesh.quads[k]) < 40} == {(2, 16)}


def test_a_beam_tied_across_elements_makes_them_unknown():
    mesh = plate(24, 40, beams_at=(0, 24))
    line = []
    for j in range(41):
        under = (1 + 4 + j * 25, 1 + 5 + j * 25)
        mesh.nodes[5000 + j] = np.array([4.5, j, -0.2])
        mesh.couplings[5000 + j] = Coupling(5000 + j, under, (0.5, 0.5), (0.0, 0.0, -0.2))
        line.append(5000 + j)
    for j in range(40):
        mesh.beams[8000 + j] = (line[j], line[j + 1])
    assert across_of(mesh, loaded=left_of(mesh, 4)) == {}


def test_a_plate_too_long_to_walk_does_not_let_a_longer_span_decide():
    mesh = plate(60, 10, beams_at=(0,), rows_at=(0, 10))
    assert counts(across_of(mesh)) == [(10, 16)]


def test_time_grows_with_the_mesh_and_not_with_its_square():
    def separate(count):
        mesh = Mesh()
        for i in range(count):
            base = 4 * i
            for k, (x, y) in enumerate(((0, 0), (2, 0), (2, 1), (0, 1))):
                mesh.nodes[base + k + 1] = np.array([3.0 * i + x, y, 0.0])
            mesh.quads[i + 1] = (base + 1, base + 2, base + 3, base + 4)
            mesh.beams[1000000 + 2 * i], mesh.beams[1000001 + 2 * i] = (base + 1, base + 2), (base + 3, base + 4)
        return mesh

    best = []
    for count in (32000, 128000):
        mesh = separate(count)
        times = []
        for _ in range(3):
            start = time.perf_counter()
            found = across_of(mesh)
            times.append(time.perf_counter() - start)
        assert len(found) == count
        best.append(min(times))
    assert best[1] < 8 * best[0]  # four times the mesh; the square law would give sixteen


# ----------------------------------------------------------------------
def strip_project(pressure=1.0e4, *, bays=2, held=True):
    """A 6 mm deck strip between stiffeners 0.6 m apart, clamped at its two short ends, as a user builds it."""

    from anyfem import Project, fixed, steel
    from anyfem.model import BeamSection

    project = Project(name="deck")
    project.add_material(steel("S355", 0.006))
    project.add_beam_section(BeamSection(
        name="bar", profile="Flatbar", material="S355", flange_width=0.2, flange_thickness=0.01,
        web_direction=(0.0, 0.0, 1.0)))
    project.add_plate_section("plate", thickness=0.006, material="S355")
    geometry = project.geometry
    low = [geometry.add_point(0.6 * i, 0.0, 0.0) for i in range(bays + 1)]
    high = [geometry.add_point(0.6 * i, 2.4, 0.0) for i in range(bays + 1)]
    bars = [geometry.add_line(a, b) for a, b in zip(low, high)]
    for bar in bars:
        project.assign_beam(bar, "bar")
    for i in range(bays):
        ends = geometry.add_line(low[i], low[i + 1]), geometry.add_line(high[i + 1], high[i])
        face = geometry.add_face([ends[0], bars[i + 1], ends[1], bars[i]])
        project.assign_plate(face, "plate")
        project.load_case().add_pressure(project.face(face), pressure)
        for end in ends if held else ():
            project.add_support(fixed(project.edge(end)))
    project.load_case("point").add_point_load(project.point(low[1]), force=(0.0, 0.0, -100.0))
    return project


def test_a_solve_warns_and_keeps_its_numbers(monkeypatch):
    from anyfem import solve_linear_static
    from anyfem.post import mesh_check

    told: list[str] = []
    solution = solve_linear_static(strip_project(), target_size=0.3, progress=told.append)
    warning = solution.info["mesh_warning"]
    assert "down to 2 elements between supporting lines" in warning
    assert told.count("warning: " + warning) == 1
    monkeypatch.setattr(mesh_check.CaseWarnings, "__call__", lambda self, case: None)
    silent = solve_linear_static(strip_project(), target_size=0.3)
    assert "mesh_warning" not in silent.info
    assert np.array_equal(silent.displacements, solution.displacements)
    loud, quiet = solution.stresses().element_stresses, silent.stresses().element_stresses
    assert loud.keys() == quiet.keys()
    for key, values in loud.items():
        for name, value in values.items():
            if isinstance(value, np.ndarray):
                assert np.array_equal(value, quiet[key][name]), (key, name)


@pytest.mark.parametrize("zero", [0.0, (0.0, 0.0, 0.0)])
def test_a_zero_pressure_is_not_a_load(zero):
    from anyfesolver import LoadCase as SolverLoadCase

    from anyfem.post.mesh_check import CaseWarnings

    mesh = plate(20, 8, rows_at=(0, 8))
    assert len(MeshCheck(mesh).few) == 160
    for keys in ((7,), tuple(mesh.shells)):
        case = SolverLoadCase(name="z")
        case.pressure_loads.update(dict.fromkeys(keys, zero))
        assert CaseWarnings(mesh, ())(case) is None
        case.pressure_loads[7] = np.asarray(zero) + 1.0
        assert "(near element 7)" in CaseWarnings(mesh, ())(case)


def test_a_batch_has_one_warning_that_names_its_worst_case_and_is_saved():
    from anyfem import solve_linear_static, solve_linear_static_many
    from anyfem.application.workflow import _solution_report
    from anyfem.io.result_artifact import result_artifact_payload
    from anyfem.post.report import report_markdown

    project = strip_project()
    narrow, wide = sorted(project.geometry.faces)
    project.load_case("later").add_pressure(project.face(wide), 1.0)
    told: list[str] = []
    batch = solve_linear_static_many(project, target_size=0.3, progress=told.append,
                                     load_cases=("point", "default", "later"))
    warning = batch.info["mesh_warning"]
    assert warning.startswith("load case default: The mesh is too coarse")
    assert told.count("warning: " + warning) == 1
    # The same whichever case is looked at, and wherever the result is told or saved.
    assert [shape.info["mesh_warning"] for shape in batch.shapes] == [warning] * 3
    assert report_markdown(batch).count("- warning: " + warning) == 1
    assert "warning" not in _solution_report(batch)  # it follows the progress log, which has told it
    assert result_artifact_payload(batch).summary["mesh_warning"] == warning
    single = solve_linear_static(project, target_size=0.3)
    assert single.info["mesh_warning"].startswith("The mesh is too coarse")
    assert result_artifact_payload(single).summary["mesh_warning"] == single.info["mesh_warning"]
    quiet = solve_linear_static(project, target_size=0.3, load_case="point")
    assert "mesh_warning" not in result_artifact_payload(quiet).summary
    assert "warning" not in report_markdown(quiet)


def test_the_worst_case_of_a_batch_is_the_one_with_fewest_elements():
    from types import SimpleNamespace as Case

    from anyfem.solve.run import _coarse_mesh_info

    mesh = plate(18, 30, beams_at=(0, 12, 18))
    pressed = lambda keys: {key: 1.0 for key in keys}
    left = left_of(mesh, 12)
    cases = [Case(name="empty", pressure_loads={}), Case(name="wide", pressure_loads=pressed(left)),
             Case(name="narrow", pressure_loads=pressed(set(mesh.shells) - set(left))),
             Case(name="again", pressure_loads=pressed(mesh.shells))]
    built = Case(mesh=mesh, quiet_nodes=frozenset())
    info = lambda some: _coarse_mesh_info(None, built, some)
    assert info(cases)["mesh_warning"].startswith("load case narrow: The mesh is too coarse")
    assert "down to 6 elements" in info(cases)["mesh_warning"]
    assert "load case wide: " in info(cases[:2])["mesh_warning"]
    assert info(cases[:1]) == {}


def test_combinations_and_zero_factors():
    from anyfem import solve_linear_static
    from anyfem.model.attributes import Combination

    project = strip_project()
    project.combinations["with"] = Combination("with", {"default": 1.0, "point": 1.0})
    project.combinations["without"] = Combination("without", {"default": 0.0, "point": 1.0})
    assert "mesh_warning" in solve_linear_static(project, target_size=0.3, combination="with").info
    assert "mesh_warning" not in solve_linear_static(project, target_size=0.3, combination="without").info


def test_streamed_and_prepared_solves_warn_per_case():
    from anyfem.solve import iter_linear_static_batches, prepare_linear_static_evaluator

    told: list[str] = []
    blocks = list(iter_linear_static_batches(strip_project(), target_size=0.3, batch_size=1,
                                             load_cases=["point", "default", "default"], progress=told.append))
    warnings = [warning for block in blocks for warning in block.mesh_warnings]
    assert warnings[0] is None and "down to 2 elements" in warnings[1] and warnings[2] == warnings[1]
    assert told.count("warning: case default: " + warnings[1]) == 1

    told.clear()
    with prepare_linear_static_evaluator(strip_project(), target_size=0.3) as evaluator:
        blocks = list(evaluator.iter_batches(["point", "default"], progress=told.append))
    warnings = [warning for block in blocks for warning in block.mesh_warnings]
    assert warnings[0] is None and "down to 2 elements" in warnings[1]
    assert told.count("warning: case default: " + warnings[1]) == 1


def test_a_failed_check_is_told_and_does_not_cost_the_solution(monkeypatch):
    from anyfem import solve_linear_static
    from anyfem.post import mesh_check

    def broken(*args):
        raise KeyError("lost")

    monkeypatch.setattr(mesh_check, "MeshCheck", broken)
    solution = solve_linear_static(strip_project(), target_size=0.3)
    assert "could not be checked" in solution.info["mesh_warning"]
    assert np.abs(solution.displacements).max() > 0.0


# ----------------------------------------------------------------------
# Second review.


def _prescribed(bays=1, size=0.3):
    """The deck strip with a mapped OrcaWave pressure on each bay: the project, a coarse mesh, a history per bay."""

    pytest.importorskip("anyhydro.orcawave_pressure")
    from anyfem.model import WetSurface

    project = strip_project(0.0, bays=bays)
    for number, face in enumerate(sorted(project.geometry.faces)):
        project.add_wet_surface(WetSurface(ref=project.face(face), fluid_side="positive_normal", name=f"w{number}"))
    mesh = project.generate_mesh(target_size=size)
    made = [_history(project, mesh, number, (0.0, 0.5, 1.0)) for number in range(bays)]
    return project, mesh, made[0] if bays == 1 else made


def _history(project, mesh, bay, times):
    from anyhydro.orcawave_pressure import ImportedPressureBank
    from anyloads.orcawave_spectrum import regular_realization

    from anyfem.application.orcawave_pressure import prepare_prescribed_pressure

    corners = np.array([(0.6 * (bay + i), 2.4 * j, 0.0) for i, j in ((0, 0), (1, 0), (1, 1), (0, 1))])
    bank = ImportedPressureBank(
        vertices=corners, faces=np.array([[0, 1, 2, 3]]), centers=corners.mean(axis=0)[None],
        normals=np.array([[0.0, 0.0, 1.0]]), areas=np.array([1.44]), omegas=np.array([1.0]),
        responses=np.array([[100 + 20j]]), panel_ids=(0,), surface_ids=("body0",), heading=0.0,
        composition="fixed_diffraction", body_id=0, water_depth=20.0, rho=1025.0, gravity=9.81, provenance_json="{}")
    return prepare_prescribed_pressure(
        project, mesh, bank, regular_realization(bank, omega=1.0, height=2.0, phase=0.0), times=times,
        surfaces=(project.wet_surfaces[bay].id,), source_to_project=np.eye(4),
        limits=dict(gap_m=1e-8, max_angle=0.01, coverage_tolerance=1e-6, convergence_tolerance=1e-5),
        force_relative_limit=1e-6, moment_relative_limit=1e-6, force_absolute_limit=1e-8, moment_absolute_limit=1e-8)


def _prescribed_case(project, name, history, time=0.0):
    from anyfem.model import WetPressure

    case = project.load_case(name)
    case.time = time
    surfaces = tuple(json.loads(history.binding_json)["surfaces"])
    case.wet_pressures.append(WetPressure(history=history, mapping_key="element", surfaces=surfaces))
    return case


def test_prescribed_pressure_is_not_checked_and_does_not_silence_another_one():
    """An imported nodal pressure is not known by element; the middle row here has none at all."""

    from anyfem import solve_linear_static, solve_linear_static_many

    project, mesh, history = _prescribed()
    names = [_prescribed_case(project, f"t{i}", history, 0.25 * i).name for i in range(3)]
    batch = solve_linear_static_many(project, mesh=mesh, load_cases=names)
    assert "mesh_warning" not in batch.info and np.abs(batch.shapes[0].displacements).max() > 0.0
    both = _prescribed_case(project, "both", history)
    for face in project.geometry.faces:
        both.add_pressure(project.face(face), 1.0)
    assert "too coarse" in solve_linear_static(project, mesh=mesh, load_case="both").info["mesh_warning"]


def test_coincident_plates_are_not_a_fold():
    mesh = plate(1, 1)
    mesh.quads[2] = mesh.quads[1]
    assert across_of(mesh) == {}
    # Folded back to 170 degrees: an overlap, not a corner.
    sharp = np.radians(170.0)
    mesh = plate(2, 40, beams_at=(0, 2))
    for key, point in list(mesh.nodes.items()):
        if point[0] > 1.0:
            mesh.nodes[key] = np.array([1.0 + np.cos(sharp), point[1], np.sin(sharp)])
    assert across_of(mesh) == {}


def _faceted(turn, facets, closed=False, rows=40):
    """``facets`` unit-wide flat strips, each turned ``turn`` degrees from the one before."""

    angles = np.radians(turn) * np.arange(facets)
    section = np.concatenate((np.zeros((1, 2)), np.cumsum(np.column_stack((np.cos(angles), np.sin(angles))), axis=0)))
    count = facets if closed else facets + 1
    mesh = Mesh()
    for j in range(rows + 1):
        for i in range(count):
            mesh.nodes[1 + i + j * count] = np.array([section[i, 0], j, section[i, 1]])
    for j in range(rows):
        for i in range(facets):
            a, b = 1 + i + j * count, 1 + (i + 1) % count + j * count
            mesh.quads[1 + i + j * facets] = (a, b, b + count, a + count)
    return mesh


def test_a_fold_between_two_plates_is_no_line():
    fold = lambda x, y: abs(x - 4)
    assert across_of(plate(8, 40, height=fold)) == {}
    # The beams are 4 cells from the fold, 8 from each other: neither count is given.
    assert across_of(plate(8, 40, height=fold, beams_at=(0, 8))) == {}
    assert counts(across_of(plate(8, 40, height=fold, beams_at=(0, 4, 8)))) == [(4, 16)]  # a corner beam is
    for turn, facets in ((45.0, 4), (60.0, 6), (90.0, 4)):
        assert across_of(_faceted(turn, facets, closed=turn * facets == 360.0)) == {}


@pytest.mark.parametrize("nodes", [4, 8])
@pytest.mark.parametrize("end", [(0.0, 0.0, -1.0), (-1.0, 0.0, -0.2)])
def test_a_beam_tied_at_one_point_of_each_edge_is_not_under_them(nodes, end):
    mesh = plate(1, 1, nodes=nodes)
    for number, (x, outward) in enumerate(((0.0, 1.0), (1.0, -1.0))):
        ends = [key for key in edge_nodes(mesh, 0, x) if mesh.nodes[key][1] in (0.0, 1.0)]
        tied, free = 5000 + number, 6000 + number
        mesh.nodes[tied] = np.array([x, 0.5, -0.2])
        mesh.nodes[free] = np.array([x + outward * end[0], 0.5, end[2] - 0.2])
        mesh.couplings[tied] = Coupling(tied, tuple(ends), (0.5, 0.5), (0.0, 0.0, -0.2))
        mesh.beams[8000 + number] = (tied, free)
    assert across_of(mesh) == {}


def test_a_tilted_post_tied_inside_an_element_is_not_a_line():
    mesh = plate(4, 1, beams_at=(0,))
    corners = mesh.quads[4]
    mesh.nodes[5000] = np.array([3.5, 0.5, 0.0])
    mesh.nodes[5001] = np.array([3.5, 0.5 + 1e-6, 2.0])
    for key in (5000, 5001):
        mesh.couplings[key] = Coupling(key, corners, (0.25,) * 4, (0.0, 0.0, 0.0))
    mesh.beams[8000] = (5000, 5001)
    assert across_of(mesh) == {}


def test_a_crossing_beam_is_no_line_and_no_longer_span_decides():
    mesh = plate(24, 3, beams_at=(0,), rows_at=(0, 3))
    for point in mesh.nodes.values():
        point[1] *= 1.5
    line = []
    for j in range(4):
        under = (1 + 4 + j * 25, 1 + 5 + j * 25)
        mesh.nodes[5000 + j] = np.array([4.1, 1.5 * j, -0.2])
        mesh.couplings[5000 + j] = Coupling(5000 + j, under, (0.9, 0.1), (0.0, 0.0, -0.2))
        line.append(5000 + j)
    for j in range(3):
        mesh.beams[8000 + j] = (line[j], line[j + 1])
    # The beam is 4.1 away and the rows are 4.5 apart: the row count would be the wrong answer.
    assert across_of(mesh, loaded=left_of(mesh, 4)) == {}


@pytest.mark.parametrize("factor", [1.0, 0.0])
def test_prepared_patterns_without_a_canonical_case_tell_about_their_own_loads(factor):
    from anyfem.solve import PatternLoadRequest, prepare_linear_static_response_evaluator

    told: list[str] = []
    with prepare_linear_static_response_evaluator(
            strip_project(), target_size=0.3, patterns={"q": "default", "n": "point"}) as evaluator:
        blocks = list(evaluator.iter_batches(
            [PatternLoadRequest("a", {"q": factor, "n": 1.0})], progress=told.append))
    warning = blocks[0].mesh_warnings[0]
    if factor:
        assert "down to 2 elements" in warning and told.count("warning: case a: " + warning) == 1
    else:
        assert warning is None


# ----------------------------------------------------------------------
# Third review: only flat, regular plating between clear lines.


def _tie(mesh, position, nodes=(), weights=()):
    key = max(max(mesh.nodes) + 1, 5000)
    mesh.nodes[key] = np.array(position, float)
    if nodes:
        mesh.couplings[key] = Coupling(key, tuple(nodes), tuple(weights), (0.0, 0.0, 0.0))
    return key


@pytest.mark.parametrize("other", [(0.0, 1.5, 0.0), (0.0, 0.9, 0.0)])
def test_a_beam_attached_at_one_point_of_an_edge_does_not_carry_it(other):
    mesh = plate(1, 1)  # nodes 1 2 / 3 4
    mesh.beams[8000] = (_tie(mesh, (0, 0.5, 0), (1, 3), (0.5, 0.5)), _tie(mesh, other))
    beam_along(mesh, (2, 4))
    assert across_of(mesh) == {}


def test_a_short_beam_over_a_corner_does_not_stop_a_walk_beside_it():
    mesh = plate(2, 1, beams_at=(0,))  # nodes 1 2 3 / 4 5 6
    mesh.beams[8000] = (_tie(mesh, (1.0, 0.6, 0), (2, 5), (0.4, 0.6)), _tie(mesh, (1.1, 1.0, 0), (5, 6), (0.9, 0.1)))
    assert across_of(mesh) == {}


def test_sheets_folded_back_over_a_plate_are_no_junction():
    mesh = plate(1, 1)
    number = 10
    for x, inward, ends in ((0.0, 1.0, (1, 3)), (1.0, -1.0, (2, 4))):
        for degrees in (12.0, 25.0):
            up = np.radians(degrees)
            far = [_tie(mesh, (x + inward * np.cos(up), y, np.sin(up))) for y in (0.0, 1.0)]
            number += 1
            mesh.quads[number] = (ends[0], ends[1], far[1], far[0])
    assert across_of(mesh, loaded=[1]) == {}


@pytest.mark.parametrize("degrees, carries", [(20.0, False), (40.0, True)])
def test_a_junction_carries_only_between_clearly_different_planes(degrees, carries):
    mesh = plate(4, 40)
    number, up = 1000, np.radians(degrees)
    for x, outward in ((0.0, -1.0), (4.0, 1.0)):
        line = [key for key in edge_nodes(mesh, 0, x)]
        for angle in (0.0, up):
            far = [_tie(mesh, mesh.nodes[n] + (outward * np.cos(angle), 0, np.sin(angle))) for n in line]
            for j in range(40):
                number += 1
                mesh.quads[number] = (line[j], line[j + 1], far[j + 1], far[j])
    inside = left_of(plate(4, 40), 4)
    assert counts(across_of(mesh, loaded=inside)) == ([(4, 16)] if carries else [])


def test_saddle_shaped_cells_are_not_flat_plating():
    mesh = plate(4, 4, beams_at=(0, 4))
    for point in mesh.nodes.values():
        point[2] = 0.5 * (-1) ** int(point[0] + point[1])
    assert across_of(mesh) == {}


def test_quadratic_shells_that_bulge_are_not_flat_plating():
    mesh = plate(4, 40, nodes=8, beams_at=(0, 1, 2, 3, 4))
    assert counts(across_of(mesh)) == [(1, 6)]
    for point in mesh.nodes.values():
        point[2] = 0.1 * (point[0] % 1.0 > 0.25)
    assert across_of(mesh) == {}


def test_a_distorted_interior_does_not_make_the_longer_span_decide():
    mesh = plate(5, 3, beams_at=(0, 5), rows_at=(0, 3))
    for point in mesh.nodes.values():
        inside = 0 < point[0] < 5 and 0 < point[1] < 3
        point[1] = point[1] * 5.2 / 3 + (0.65 * (-1) ** int(point[0]) if inside else 0.0)
    assert set(across_of(mesh).values()) <= {(5, 16)}


@pytest.mark.parametrize("nodes, triangles", [(4, False), (4, True), (8, False)])
def test_skewed_and_graded_plating_still_works(nodes, triangles):
    mesh = plate(6, 40, nodes=nodes, triangles=triangles, beams_at=(0, 6))
    need = NEEDED[nodes]
    want = [(6, need)] if need > 6 else []
    for point in mesh.nodes.values():
        point[0] += np.tan(np.radians(15.0)) * point[1]
    assert counts(across_of(mesh)) == want
    mesh = plate(5, 40, nodes=nodes, triangles=triangles, beams_at=(0, 5))
    at = np.concatenate(([0.0], np.cumsum(1.3 ** np.arange(5))))
    for point in mesh.nodes.values():
        point[0] = np.interp(point[0], np.arange(6), at)
    assert counts(across_of(mesh)) == [(5, need)]


def test_a_direction_that_cannot_be_told_may_be_the_shorter_one():
    # Rows 4 apart, columns 12 apart; a post stands inside one cell of a middle row.
    mesh = plate(12, 4, beams_at=(0, 12), rows_at=(0, 4))
    assert counts(across_of(mesh)) == [(4, 16)]
    corners = mesh.quads[1 + 5 + 2 * 12]
    mesh.beams[8000] = (_tie(mesh, (5.5, 2.5, 0.0), corners, (0.25,) * 4), _tie(mesh, (5.5, 2.5, 2.0)))
    found = across_of(mesh)
    column = {1 + 5 + 12 * row for row in range(4)}
    assert counts(found) == [(4, 16)] and not column & set(found)  # not 12 in the column of the post


# ----------------------------------------------------------------------
# Fourth review.


def test_the_warning_takes_nothing_from_the_solver_memory_limit(monkeypatch):
    from anyfesolver import ResourceConfig
    from anyfesolver.recovery import ResourcePolicyError

    from anyfem.model.project import ProjectError
    from anyfem.solve import PatternLoadRequest, build, prepare_linear_static_response_evaluator
    from anyfem.solve import prepared_static_response as response

    def run(cap=None):
        resources = None if cap is None else ResourceConfig(memory_limit_bytes=cap)
        with prepare_linear_static_response_evaluator(
                strip_project(), target_size=0.3, patterns={f"p{i}": "default" for i in range(20)},
                resource_config=resources) as evaluator:
            block, = evaluator.iter_batches([PatternLoadRequest("a", {"p0": 1.0})])
            return evaluator.diagnostics(), block

    def estimate(diagnostics):
        return diagnostics["snapshot"]["application_retained_input_bytes"]

    with monkeypatch.context() as without:  # the check left out altogether
        without.setattr(build, "_note_pressure", lambda *args: None)
        without.setattr(response.CaseWarnings, "source", lambda self, case: None)
        for _ in range(3):  # warm up: the estimate settles after the first runs of a process
            run()
        plain = estimate(run()[0])

        def fits(cap):
            try:
                run(cap)
            except (ProjectError, ResourcePolicyError):
                return False
            return True

        refused, accepted = plain, 2 * plain  # then: the smallest cap the solve is accepted at
        while not fits(accepted):
            refused, accepted = accepted, 2 * accepted
        while accepted - refused > 256:
            middle = (refused + accepted) // 2
            refused, accepted = (refused, middle) if fits(middle) else (middle, accepted)
        plain = estimate(run(accepted)[0])
    diagnostics, block = run(accepted)
    # The estimate falls by some bytes with each run of a process, also without the check.
    assert estimate(diagnostics) <= plain
    assert "down to 2 elements" in block.mesh_warnings[0]


@pytest.mark.parametrize("long", [4.0001, 4.04, 4.079])
def test_the_shorter_span_decides_although_the_other_is_nearly_as_long(long):
    mesh = plate(4, 8, beams_at=(0, 4), rows_at=(0, 8))
    for point in mesh.nodes.values():
        point[1] *= long / 8.0
    assert counts(across_of(mesh)) == [(4, 16)]


def test_every_case_is_answered_in_less_time_than_its_loads_take_to_write():
    from types import SimpleNamespace

    from anyfem.post.mesh_check import CaseWarnings

    # Bays of eight on one side and finer ones on the other, pressed in turn: nothing needs to be remembered.
    mesh = plate(200, 160, rows_at=(0, 8, 16, 24))
    check = CaseWarnings(mesh, ())
    first = check(SimpleNamespace(pressure_loads=dict.fromkeys(mesh.shells, 1.0)))
    assert "down to 8 elements" in first
    sides = [{key: 1.0 for key in mesh.shells if (key <= 200 * 24) == coarse} for coarse in (True, False)]
    cases = [SimpleNamespace(pressure_loads=side) for side in sides]
    looked, written = [], []
    for i in range(20):
        start = time.perf_counter()
        copy = {}
        for key, value in sides[i % 2].items():
            copy[key] = copy.get(key, 0.0) + 2.0 * value
        middle = time.perf_counter()
        assert check(cases[i % 2]) == (None if i % 2 else first)
        looked.append(time.perf_counter() - middle), written.append(middle - start)
    assert min(looked[1::2]) < 2 * min(written[1::2]) and min(looked[::2]) < 2 * min(written[1::2])
    dry = SimpleNamespace(pressure_loads={key: 0.0 for key in mesh.shells})
    assert check(dry) is None and check(cases[0]) == first


# ----------------------------------------------------------------------
# Fourth review.


def test_a_prepared_case_given_twice_warns_twice():
    from anyfesolver import PatternCase, StaticCase

    from anyfem.solve import build, prepare_linear_static_response_evaluator

    project = strip_project()
    mesh, case = project.generate_mesh(target_size=0.3), project.load_case("default")
    plain = project.load_case("plain")
    for face in project.geometry.faces:
        plain.add_pressure(project.face(face), 1.0)
    native = build._build_load_case(project, mesh, case)
    given = StaticCase("own", native, case.time)
    with prepare_linear_static_response_evaluator(project, mesh=mesh, patterns={"plain": "plain"}) as evaluator:
        told = [block.mesh_warnings for _ in range(3) for block in evaluator.iter_batches([given])]
        same = PatternCase("own", {"plain": 1.0}, case.time, canonical_load_case=native)
        told += [block.mesh_warnings for _ in range(2) for block in evaluator.iter_batches([same])]
    assert "too coarse" in told[0][0]
    assert told == [told[0]] * 5


@pytest.mark.parametrize("order", [(0, 1, 2), (0, 2, 1), (2, 0, 1)])
@pytest.mark.parametrize("wet", [False, True])
def test_pressures_that_cancel_up_to_rounding_are_no_load(wet, order):
    from anyfesolver import LoadCase as SolverLoadCase

    from anyfem.model import WetPressure, WetSurface
    from anyfem.post.mesh_check import CaseWarnings
    from anyfem.solve import build

    factors = np.array([0.1, 0.2, -0.3])[list(order)]
    project = strip_project(0.0)
    mesh = project.generate_mesh(target_size=0.3)
    faces = sorted(project.geometry.faces)
    if wet:
        for face in faces:
            project.add_wet_surface(WetSurface(ref=project.face(face)))

    def assembled(factors, within=False):
        target = SolverLoadCase(name="c")
        cases = []
        for index, factor in enumerate(factors):
            if within and cases:
                case = cases[0]
            else:
                case = project.load_case(f"l{len(project.load_cases)}")
                cases.append(case)
            scale = factor if within else 1.0
            if wet:
                case.wet_pressures.append(WetPressure(value=1.0, scale=scale))
            else:
                for face in faces:
                    case.add_pressure(project.face(face), scale)
        for case, factor in zip(cases, [1.0] if within else factors):
            build._accumulate_case(project, mesh, case, factor, target)
        return target

    for within in (False, True):
        left = assembled(factors, within)
        assert any(left.pressure_loads.values())  # rounding is left, and the solver still gets it
        assert CaseWarnings(mesh, ())(left) is None
        more = assembled((*factors, 1e-3), within)
        assert "down to 2 elements" in CaseWarnings(mesh, ())(more)


# ----------------------------------------------------------------------
# Fifth review.


def test_a_small_pressure_after_a_large_one_that_cancelled_is_a_load():
    from anyfesolver import LoadCase as SolverLoadCase

    from anyfem.post.mesh_check import CaseWarnings
    from anyfem.solve import build

    project = strip_project(1.0)
    mesh = project.generate_mesh(target_size=0.3)
    target = SolverLoadCase(name="c")
    for factor in (1.0e9, -1.0e9, 0.5):
        build._accumulate_case(project, mesh, project.load_case("default"), factor, target)
    assert set(target.pressure_loads.values()) == {0.5}
    assert "down to 2 elements" in CaseWarnings(mesh, ())(target)


def test_a_closed_evaluator_keeps_no_pressed_elements():
    from anyfem.solve import PatternLoadRequest, prepare_linear_static_response_evaluator

    with prepare_linear_static_response_evaluator(
            strip_project(), target_size=0.3, patterns={"p": "default"}) as evaluator:
        block, = evaluator.iter_batches([PatternLoadRequest("a", {"p": 1.0})])
        assert block.mesh_warnings[0] and evaluator._coarse
    assert not evaluator._coarse and evaluator._mesh_check is None


# ----------------------------------------------------------------------
# Tenth review: only stiffeners and meeting plates are lines, and nothing is said beside supports.


@pytest.mark.parametrize("nodes", [3, 4, 6, 8])
def test_cells_with_a_quiet_node_are_silent_and_stop_a_walk(nodes):
    size, triangles = max(nodes, 4), nodes == 3
    mesh = plate(2, 9, nodes=size, triangles=triangles, beams_at=(0, 2))
    assert counts(across_of(mesh)) == [(2, NEEDED[nodes])]
    ends = edge_nodes(mesh, 1, 0, 9)
    rows = lambda found: {int(min(mesh.nodes[n][1] for n in mesh.shells[key])) for key in found}
    found = across_of(mesh, ends)
    assert rows(found) == set(range(1, 8)) and counts(found) == [(2, NEEDED[nodes])]
    # Two rows are left between the quiet ones, 2 long like the span: they may be the shorter span.
    assert across_of(mesh, edge_nodes(mesh, 1, 0, 1, 2, 5, 6, 7, 8, 9)) == {}
    # A quiet node inside a bay stops the walk across it.
    middle = edge_nodes(mesh, 0, 1)
    assert across_of(mesh, middle) == {}
    if nodes in (6, 8):  # a middle node alone
        assert across_of(mesh, [n for n in middle if mesh.nodes[n][1] % 1.0]) == {}


def test_the_edge_of_the_plating_is_no_line_and_may_be_a_nearer_support():
    assert across_of(plate(4, 40)) == {}
    assert across_of(plate(4, 40, beams_at=(0,))) == {}
    assert counts(across_of(plate(4, 6, beams_at=(0, 4)))) == [(4, 16)]
    assert across_of(plate(6, 4, beams_at=(0, 6))) == {}  # the edges are nearer than the beams


def _every_route(project, built, case):
    """The warning of one case by each of the five ways to solve it."""

    from anyfem import solve_linear_static, solve_linear_static_many
    from anyfem.solve import (PatternLoadRequest, iter_linear_static_batches, prepare_linear_static_evaluator,
                              prepare_linear_static_response_evaluator)

    found = [solve_linear_static(project, load_case=case, built=built).info.get("mesh_warning"),
             solve_linear_static_many(project, load_cases=(case,), built=built).shapes[0].info.get("mesh_warning")]
    found += [block.mesh_warnings[0] for block in iter_linear_static_batches(project, load_cases=(case,), built=built)]
    with prepare_linear_static_evaluator(project, built=built) as evaluator:
        found += [block.mesh_warnings[0] for block in evaluator.iter_batches([case])]
    with prepare_linear_static_response_evaluator(project, patterns={"p": case}, built=built) as evaluator:
        found += [block.mesh_warnings[0] for block in evaluator.iter_batches([PatternLoadRequest("a", {"p": 1.0})])]
    assert len(found) == 5
    return found


@pytest.mark.parametrize("change", ["support", "region", "system", "arrays"])
def test_every_route_checks_a_built_model_with_the_supports_it_was_built_with(change):
    """Whatever is edited in the project after the build, the solver keeps the supports it has."""
    from dataclasses import replace

    from anyfem import fixed
    from anyfem.model import CoordinateSystem
    from anyfem.model.regions import ManualRegion, Region, RegionRef
    from anyfem.solve.build import build_fe_model

    project = strip_project(0.0, bays=4)
    first, second, _, last = sorted(project.geometry.faces)
    system = project.add_coordinate_system(CoordinateSystem(name="turned", reference=(1.0, 1.0, 0.0)))
    region = project.regions.add(Region("held", "geometry", "face", ManualRegion((project.face(first),))))
    project.add_support(replace(fixed(project.face(first)), region=RegionRef(region.id), coordinate_system_id=system.id,
                                constraints={"uz": 0.0}))
    for name, face in (("held", first), ("free", last)):
        project.load_case(name).add_pressure(project.face(face), 1.0e3)
    mesh = project.generate_mesh(target_size=0.3)
    built = {name: build_fe_model(project, mesh, load_case=name) for name in ("held", "free")}

    def check():
        assert _every_route(project, built["held"], "held") == [None] * 5
        assert all("down to 2 elements" in text for text in _every_route(project, built["free"], "free"))

    check()
    if change == "support":
        project.supports.clear()
    elif change == "region":
        project.regions.replace(replace(region, definition=ManualRegion((project.face(second),))))
    elif change == "system":
        project.coordinate_systems[system.id] = replace(system, axis=(1.0, 0.0, 0.0), reference=(0.0, 1.0, 0.0))
    else:
        for array, value in ((system.axis, (1.0, 0.0, 0.0)), (system.reference, (0.0, 1.0, 0.0))):
            array.flags.writeable = True
            array[:] = value
    check()


def test_a_warning_changes_no_displacement_in_any_batch(monkeypatch):
    from anyfem.post import mesh_check
    from anyfem.solve import iter_linear_static_batches, prepare_linear_static_evaluator, solve_linear_static_many

    def solved():
        project = strip_project()
        mesh = project.generate_mesh(target_size=0.3)
        many = solve_linear_static_many(project, mesh=mesh)
        streamed = list(iter_linear_static_batches(project, mesh=mesh))
        with prepare_linear_static_evaluator(project, mesh=mesh) as evaluator:
            prepared = list(evaluator.iter_batches(["default", "point"]))
        return ([shape.displacements for shape in many.shapes]
                + [np.asarray(block.block.displacements) for block in streamed + prepared],
                [shape.info.get("mesh_warning") for shape in many.shapes])

    numbers, told = solved()
    assert any(told)
    monkeypatch.setattr(mesh_check.CaseWarnings, "__call__", lambda self, case: None)
    bare, silent = solved()
    assert not any(silent) and len(bare) == len(numbers)
    assert all(np.array_equal(a, b) for a, b in zip(numbers, bare))


def _solved_warning(project, size, **options):
    from anyfem import solve_linear_static

    return solve_linear_static(project, target_size=size, **options).info.get("mesh_warning")


def test_guides_at_an_angle_are_no_lines():
    from anyfem import Project, fixed, steel
    from anyfem.model import CoordinateSystem, Support

    project = Project(name="guides")
    project.add_material(steel("S355", 0.006))
    project.add_plate_section("plate", thickness=0.006, material="S355")
    tilt = np.radians(15.0)
    system = project.add_coordinate_system(CoordinateSystem(
        name="tilted", axis=(np.sin(tilt), 0.0, np.cos(tilt)), reference=(np.cos(tilt), 0.0, -np.sin(tilt))))
    geometry = project.geometry
    points = [geometry.add_point(x, y, 0.0) for x, y in ((0, 0), (0.6, 0), (0.6, 3.0), (0, 3.0))]
    lines = [geometry.add_line(points[i], points[(i + 1) % 4]) for i in range(4)]
    face = geometry.add_face(lines)
    project.assign_plate(face, "plate")
    project.add_support(fixed(project.edge(lines[0])))
    for line in (lines[1], lines[3]):
        project.add_support(Support(name=f"g{line}", ref=project.edge(line), constraints={"uz": 0.0},
                                    coordinate_system_id=system.id))
    project.load_case().add_pressure(project.face(face), 100.0)
    assert _solved_warning(project, 0.2) is None


@pytest.mark.parametrize("stringers", [False, True])
def test_a_coarse_cylinder_is_curved_however_few_elements_it_has(stringers):
    from anyfem import Project, commands, fixed, steel
    from anyfem.model import BeamSection

    project = Project()
    commands.CommandStack(project).run(commands.AddCylinder(1.0, 6.0, circumferential_segments=6))
    project.add_material(steel("S355", 0.01))
    project.add_plate_section("shell", thickness=0.01, material="S355")
    project.add_beam_section(BeamSection(name="bar", profile="Flatbar", material="S355", flange_width=0.1,
                                         flange_thickness=0.01, web_direction=(0.3, 0.7, 0.0)))
    geometry = project.geometry
    for face in geometry.faces:
        project.assign_plate(face, "shell")
        project.load_case().add_pressure(project.face(face), 1.0e3)
    for edge in list(geometry.edges):
        a, b = geometry.sample_edge(edge, np.array([0.0, 1.0]))
        if max(a[2], b[2]) < 1e-9:
            project.add_support(fixed(project.edge(edge)))
        elif stringers and abs(a[2] - b[2]) > 1.0:
            project.assign_beam(edge, "bar")
    assert _solved_warning(project, 2.0) is None


def test_a_bay_with_a_built_in_dent_is_silent():
    from anyfem.model.imperfections import plate_mode
    from anyfem.solve.build import build_fe_model

    project = strip_project(0.0)
    first = sorted(project.geometry.faces)[0]
    project.load_case("dented").add_pressure(project.face(first), 1.0e3)
    mesh = project.generate_mesh(target_size=0.3)
    held = build_fe_model(project, mesh, load_case="dented").quiet_nodes
    assert held == {key for key, point in mesh.nodes.items() if point[1] in (0.0, 2.4)}
    assert "down to 2 elements" in _solved_warning(project, 0.3, load_case="dented")
    project.add_imperfection(plate_mode(project.face(first), amplitude=0.024, waves=(1, 2)))
    assert _solved_warning(project, 0.3, load_case="dented") is None
    built = build_fe_model(project, mesh, load_case="dented")
    solved = built.fe_model.mesh.nodes
    moved = {key for key, point in mesh.nodes.items() if abs(solved[key].coords()[2] - point[2]) > 1e-9}
    assert moved and built.quiet_nodes == held | moved


@pytest.mark.parametrize("kind", ["fixed", "rigid"])
def test_a_face_that_is_held_or_tied_all_over_is_silent_and_the_other_is_not(kind):
    from anyfem import fixed
    from anyfem.model.connections import Connection

    project = strip_project(0.0, bays=3)
    first, _, second = sorted(project.geometry.faces)
    for name, face in (("still", first), ("free", second)):
        project.load_case(name).add_pressure(project.face(face), 1.0e3)
    if kind == "fixed":
        project.add_support(fixed(project.face(first)))
    else:
        project.supports[:] = project.supports[-2:]  # a tied node cannot also be fixed
        project.add_connection(Connection(ref=project.face(first), kind="rigid", name="block"))
    assert _solved_warning(project, 0.3, load_case="still") is None
    assert "down to 2 elements" in _solved_warning(project, 0.3, load_case="free")


def test_streamed_inertia_relief_is_not_checked():
    from anyfem import Project, steel
    from anyfem.model import BeamSection
    from anyfem.solve import iter_linear_static_batches

    project = Project(name="box")
    project.add_material(steel("S355", 0.01))
    project.add_plate_section("plate", thickness=0.01, material="S355")
    project.add_beam_section(BeamSection(name="bar", profile="Flatbar", material="S355", flange_width=0.05,
                                         flange_thickness=0.05, web_direction=(0.3, 0.5, 0.8)))
    geometry = project.geometry
    at = [(x, y, z) for z in (0, 1) for y in (0, 1) for x in (0, 1)]
    points = [geometry.add_point(*map(float, p)) for p in at]
    for corners in ((0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)):
        project.assign_plate(geometry.add_plate([points[i] for i in corners]), "plate")
    ends = {tuple(sorted((edge.start, edge.end))): key for key, edge in geometry.edges.items()}
    for edge in ends.values():
        project.assign_beam(edge, "bar")
    project.load_case().add_pressure(project.face(sorted(geometry.faces)[1]), 1.0e3)
    told: list[str] = []
    block, = iter_linear_static_batches(project, target_size=0.5, load_cases=["default"],
                                        inertia_relief=True, progress=told.append)
    assert block.mesh_warnings == (None,) and not any("too coarse" in text for text in told)


def test_a_model_that_was_not_built_here_is_silent():
    from dataclasses import replace

    from anyfem.solve.build import build_fe_model

    project = strip_project()
    built = build_fe_model(project, project.generate_mesh(target_size=0.3))
    assert "down to 2 elements" in _solved_warning(project, None, built=built)
    assert _solved_warning(project, None, built=replace(built, quiet_nodes=None)) is None


# ----------------------------------------------------------------------
# Eleventh review.


def _panel(*, rise=0.0, middle=None):
    """A 0.6 x 2.4 m panel, or two of them, between stringers along its long sides, with clamped short ends."""
    from anyfem import Project, fixed, steel
    from anyfem.model import BeamSection

    project = Project(name="panel")
    project.add_material(steel("S355", 0.006))
    project.add_plate_section("plate", thickness=0.006, material="S355")
    project.add_beam_section(BeamSection(name="bar", profile="Flatbar", material="S355", flange_width=0.2,
                                         flange_thickness=0.01, web_direction=(0.0, 0.0, 1.0)))
    geometry = project.geometry
    stations = [(0.0, 0.0), (0.6, 0.0)] if middle is None else [(0.0, 0.0), (0.6, middle), (1.2, 0.0)]
    points = [[geometry.add_point(x, y, z) for x, z in stations] for y in (0.0, 2.4)]
    sides = [geometry.add_line(a, b) for a, b in zip(*points)]
    for side in (sides[0], sides[-1]):
        project.assign_beam(side, "bar")
    for i in range(len(stations) - 1):
        ends = []
        for j, (a, b) in enumerate(((i, i + 1), (i + 1, i))):
            if rise:
                via = geometry.add_point(0.3, 2.4 * j, rise)
                ends.append(geometry.add_arc(points[j][a], via, points[j][b]))
            else:
                ends.append(geometry.add_line(points[j][a], points[j][b]))
        face = geometry.add_face([ends[0], sides[i + 1], ends[1], sides[i]])
        project.assign_plate(face, "plate")
        project.load_case().add_pressure(project.face(face), 1.0e3)
        for end in ends:
            project.add_support(fixed(project.edge(end)))
    return project


@pytest.mark.parametrize("radius", [1.0, 100.0, 1000.0])
def test_a_panel_is_curved_however_shallow(radius):
    assert "down to 2 elements" in _solved_warning(_panel(), 0.31)
    assert _solved_warning(_panel(rise=radius - np.sqrt(radius ** 2 - 0.09)), 0.31) is None


@pytest.mark.parametrize("degrees", [0.3, 1.15, 3.0])
def test_a_fold_is_a_fold_however_shallow(degrees):
    assert "down to 4 elements" in _solved_warning(_panel(middle=0.0), 0.31)
    assert _solved_warning(_panel(middle=0.6 * np.tan(np.radians(degrees / 2))), 0.31) is None


@pytest.mark.parametrize("nodes", [6, 8])
def test_a_beam_across_the_middle_nodes_of_a_cell_crosses_it(nodes):
    mesh = plate(2, 9, nodes=nodes, beams_at=(0, 2))
    line = [n for n in edge_nodes(mesh, 1, 4.5) if mesh.nodes[n][0] % 1.0 == 0.0 or nodes == 6]
    tied = [_tie(mesh, mesh.nodes[n] - (0, 0, 0.2), (n,), (1.0,)) for n in line]
    for number, (a, b) in enumerate(zip(tied, tied[1:])):
        mesh.beams[8000 + number] = (a, b)
    found = across_of(mesh)
    # Silent where the beam is, and beside it.
    assert {int(min(mesh.nodes[n][1] for n in mesh.shells[key])) for key in found} == {0, 1, 2, 6, 7, 8}


def test_a_plate_welded_inside_the_elements_is_no_plain_bay():
    from anyfem.solve.build import _quiet_nodes

    project = strip_project()
    mesh = project.generate_mesh(target_size=0.3)
    key = next(k for k, nodes in mesh.shells.items() if {round(float(mesh.nodes[n][0]), 6) for n in nodes} == {0.0, 0.3})
    corners = mesh.shells[key]
    foot, top, other = (max(mesh.nodes) + i for i in (1, 2, 3))
    centre = np.mean([mesh.nodes[n] for n in corners], axis=0)
    for node, step in ((foot, (0, 0, 0)), (top, (0, 0, 0.3)), (other, (0, 0.2, 0.3))):
        mesh.nodes[node] = centre + step
    mesh.tris[max(mesh.shells) + 1] = (foot, top, other)
    mesh.couplings[90000] = Coupling(foot, corners, (0.25,) * 4, (0.0, 0.0, 0.0))
    quiet = _quiet_nodes(project, mesh, None, (), {}, {})
    assert quiet == {foot, *corners}
    assert key in across_of(mesh) and key not in across_of(mesh, quiet)
    # An offset stiffener is tied too, and stays a line.
    stiffened = plate(2, 9, beams_at=(0, 2), offset=True)
    assert stiffened.couplings and _quiet_nodes(project, stiffened, None, (), {}, {}) == frozenset()


def test_a_moving_patch_is_answered_without_a_look_at_the_whole_mesh():
    check = MeshCheck(plate(200, 160, rows_at=(0, 8, 16, 24)))
    start = time.perf_counter()
    told = [(key, check.worst({key: 1.0})) for key in range(1, 4001)]
    assert time.perf_counter() - start < 1.0  # 0.1 s measured, 3 s with a mask over all elements
    assert all(found == key and check.few[key] == (8, 16) for key, found in told)


# ----------------------------------------------------------------------
# Twelfth review.


@pytest.mark.parametrize("kind", ["nurbs", "ruled", "coons"])
@pytest.mark.parametrize("rise", [0.0, 0.0005])
def test_a_local_bulge_is_seen_wherever_it_is(kind, rise):
    from anygeometry import CoonsSurface, RuledSurface
    from anygeometry.nurbs import NurbsSurface
    from anyfem.solve.build import _is_flat

    at = np.linspace(0.0, 1.0, 21)
    side = lambda y, up: np.column_stack((0.6 * at, np.full(21, y), np.where(np.arange(21) == 4, up, 0.0)))
    if kind == "ruled":
        surface = RuledSurface(side(0.0, rise), side(2.4, rise))
    elif kind == "coons":
        cross = lambda x: np.column_stack((np.full(21, x), 2.4 * at, np.zeros(21)))
        surface = CoonsSurface(side(0.0, rise), cross(0.6), side(2.4, rise), cross(0.0))
    else:
        knots = (0.0, 0.0, *np.linspace(0.05, 0.95, 19).tolist(), 1.0, 1.0)
        rows = tuple((tuple(a), tuple(b)) for a, b in zip(side(0.0, rise).tolist(), side(2.4, rise).tolist()))
        surface = NurbsSurface(1, 1, knots, (0.0, 0.0, 1.0, 1.0), rows)
    assert abs(surface.evaluate(0.2, 0.5)[2] - rise) < 1e-9
    geometry = SimpleNamespace(faces={1: SimpleNamespace(surface=surface, loop=())}, evaluate_face_many=lambda _, uv: np.array(
        [surface.evaluate(u, v) for u, v in uv]))
    assert _is_flat(geometry, 1) == (rise == 0.0)


@pytest.mark.parametrize("points, flat", [
    ([(0, 0, 0), (2, 0, 0), (0, 1, 0)], True), ([(0, 0, 0), (2, 0, 0), (2, 1, 0), (1, 2, 0), (0, 1, 0)], True),
    ([(0, 0, 0), (2, 0, 0), (2, 1, 0), (1, 2, 0.3), (0, 1, 0)], False)])
def test_a_plate_given_only_by_its_sides_is_flat_when_they_are(points, flat):
    from anyfem import Project
    from anyfem.solve.build import _is_flat

    geometry = Project(name="sides").geometry
    corners = [geometry.add_point(*point) for point in points]
    face = geometry.add_face([geometry.add_line(a, b) for a, b in zip(corners, corners[1:] + corners[:1])])
    assert _is_flat(geometry, face) == flat


def test_a_flat_plate_with_a_curved_side_is_flat():
    from anyfem.solve.build import _is_flat

    for lift in (0.0, 0.01):
        geometry = strip_project().geometry
        a, b, c, d, via = (geometry.add_point(*point) for point in (
            (5, 0, 0), (6, 0, 0), (6, 2, 0), (5, 2, 0), (6.2, 1, lift)))
        face = geometry.add_face([geometry.add_line(a, b), geometry.add_arc(b, via, c),
                                  geometry.add_line(c, d), geometry.add_line(d, a)])
        assert _is_flat(geometry, face) == (lift == 0.0)


def _starts(mesh, axis, some):
    """Where the elements begin along ``axis``."""

    return {round(min(mesh.nodes[n][axis] for n in mesh.shells[key])) for key in some}


@pytest.mark.parametrize("nodes", [4, 8])
def test_nothing_is_said_near_a_beam_that_lies_across_the_elements(nodes):
    # Six bays of two cells and one beam above the row 6 < y < 7, fastened between the corners at x = 2 and x = 6.
    mesh = plate(12, 30, nodes=nodes, beams_at=range(0, 13, 2))
    before = across_of(mesh)
    assert set(before) == set(mesh.shells)
    edges = [[key for key in edge_nodes(mesh, 0, x) if mesh.nodes[key][1] in (6, 7)] for x in (2, 6)]
    ends = [_tie(mesh, (x, 6.9, 0.3), edge, (0.1, 0.9)) for x, edge in zip((2, 6), edges)]
    mesh.beams[90000] = tuple(ends)
    found = across_of(mesh)
    silent = set(before) - set(found)
    # All it can pass over and its surroundings, but not the rest of the deck.
    assert {key for key in before if _starts(mesh, 1, [key]) == {6} and _starts(mesh, 0, [key]) <= {2, 3, 4, 5}} <= silent
    assert set(range(12, 30)) <= _starts(mesh, 1, found) and max(_starts(mesh, 1, silent)) <= 9
    # A pillar is left out only at the nodes it is fastened to, and a beam that is not fastened nowhere.
    mesh.beams[90000] = (ends[0], _tie(mesh, (2, 6.9, 5.0)))
    assert _starts(mesh, 1, set(before) - set(across_of(mesh))) == {5, 6, 7}
    mesh.beams[90000] = tuple(_tie(mesh, (x, 6.5, 0.3)) for x in (2, 6))
    assert across_of(mesh) == before


def test_a_pillar_between_two_decks_silences_the_cells_it_stands_on():
    mesh = plate(4, 12, beams_at=(0, 2, 4))
    size, deck = max(mesh.nodes), dict(mesh.quads)
    mesh.nodes.update({key + size: point + (0, 0, 6.0) for key, point in list(mesh.nodes.items())})
    mesh.quads.update({key + 1000: tuple(n + size for n in nodes) for key, nodes in deck.items()})
    mesh.beams.update({key + 1000: tuple(n + size for n in nodes) for key, nodes in list(mesh.beams.items())})
    before = across_of(mesh)
    inside = next(n for n in edge_nodes(mesh, 0, 1) if mesh.nodes[n][1] == 6)
    mesh.beams[90000] = (inside, inside + size)
    assert len(before) == 2 * len(deck)
    around = {key for key, nodes in mesh.quads.items() if {inside, inside + size} & set(nodes)}
    assert len(around) == 8 and set(before) - set(across_of(mesh)) == around


def test_the_cell_under_an_unevenly_tied_beam_is_silent():
    """A beam 0.1 m above the deck, tied nearer to one side of its end cells: all around it is silent."""

    mesh = plate(12, 8, beams_at=range(0, 13, 2))
    for point in mesh.nodes.values():
        point *= 0.3
    ends = []
    for x, y in ((0.15, 0.89), (3.45, 1.03)):
        key = next(k for k, nodes in mesh.quads.items()
                   if all(mesh.nodes[nodes[0]][:2] <= (x, y)) and all((x, y) <= mesh.nodes[nodes[2]][:2]))
        low = mesh.nodes[mesh.quads[key][0]]
        u, v = (x - low[0]) / 0.3, (y - low[1]) / 0.3
        ends.append(_tie(mesh, (x, y, 0.1), mesh.quads[key], ((1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v)))
    crossed = [k for k, nodes in mesh.quads.items() if np.allclose(mesh.nodes[nodes[0]][:2], (0.6, 0.9))]
    assert across_of(mesh, loaded=crossed) == {crossed[0]: (2, 16)}
    mesh.beams[90000] = tuple(ends)
    assert across_of(mesh, loaded=crossed) == {}


def test_a_beam_fastened_only_far_apart_holds_the_plating_at_its_ends_only():
    mesh = plate(4, 8, beams_at=(0, 4))
    assert set(across_of(mesh).values()) == {(4, 16)}
    mesh.beams[90000] = tuple(key for y in (0, 8) for key in edge_nodes(mesh, 0, 2) if mesh.nodes[key][1] == y)
    # It is eight elements long along the sides: the plating between bends over all four, the end rows are unknown.
    found = across_of(mesh)
    assert set(found.values()) == {(4, 16)} and {(key - 1) // 4 for key in found} == set(range(1, 7))


def test_a_case_of_a_batch_solved_again_still_tells_rounding_from_pressure():
    from anyfem import solve_linear_static, solve_linear_static_many

    project = strip_project(0.0)
    face = project.face(min(project.geometry.faces))
    case = project.load_case("cancelled")
    for value in (0.1, 0.2, -0.3):
        case.add_pressure(face, value)
    case.add_pressure(project.face(max(project.geometry.faces)), 0.0)
    shape = solve_linear_static_many(project=project, load_cases=["cancelled"], target_size=0.3).shapes[0]
    assert any(shape.built.load_case.pressure_loads.values())  # what rounding left
    assert shape.info.get("mesh_warning") is None
    assert solve_linear_static(built=shape.built).info.get("mesh_warning") is None


def test_a_small_fine_patch_does_not_slow_the_check_of_distant_beams():
    mesh = plate(120, 120)
    first = max(mesh.nodes) + 1
    for number in range(16 * 16):
        mesh.nodes[first + number] = np.array([500.0 + 1e-3 * (number % 16), 1e-3 * (number // 16), 0.0])
    for number in range(15 * 15):
        a = first + number % 15 + 16 * (number // 15)
        mesh.quads[90000 + number] = (a, a + 1, a + 17, a + 16)
    for row in range(120):  # thirty beam elements above each row, fastened at every end
        ends = []
        for i in range(31):
            cell = mesh.quads[min(1 + 4 * i, 120) + 120 * row]
            ends.append(_tie(mesh, (4 * i + 0.3 if i < 30 else 119.7, row + 0.5, 0.0), cell, (0.25,) * 4))
        beam_along(mesh, ends)
    start = time.perf_counter()
    MeshCheck(mesh)
    assert time.perf_counter() - start < 1.0  # 0.1 s measured


# ----------------------------------------------------------------------
# Fourteenth review.


def test_a_solve_cancelled_during_the_check_returns_no_result(monkeypatch):
    from anyfesolver import CancellationToken, SolveCancelled

    from anyfem import solve_linear_static, solve_linear_static_many
    from anyfem.post import mesh_check

    for solve in (solve_linear_static, solve_linear_static_many):
        token = CancellationToken()
        with monkeypatch.context() as patch:
            patch.setattr(mesh_check.CaseWarnings, "__call__", lambda self, case: token.cancel())
            with pytest.raises(SolveCancelled):
                solve(strip_project(), target_size=0.3, cancellation_token=token)


def test_the_worst_pressed_place_is_found_however_the_pressures_are_given():
    mesh = plate(24, 30, rows_at=(0, 3, 8, 14, 30))
    check, keys, rng = MeshCheck(mesh), sorted(mesh.shells), np.random.default_rng(20)
    assert {across for across, _ in check.few.values()} == {3, 5, 6}
    rank = {key: (check.few[key][0], key) for key in check.few}
    for part, zeros in ((0.02, 0.5), (0.3, 0.9), (1.0, 0.0), (1.0, 0.99), (1.0, 0.999), (1.0, 1.0)) * 20:
        some = rng.permutation(keys)[:max(1, int(part * len(keys)))].tolist()
        values = np.where(rng.random(len(some)) < zeros, 0.0, rng.normal(size=len(some)))
        left = {key: value for key, value in zip(some, values.tolist()) if value}
        expected = min((key for key in left if key in rank), key=rank.get, default=None)
        noisy = dict(zip(some, (values + 1e-17).tolist()))
        assert check.worst(noisy, 1e-12) == expected
        assert check.worst({key: np.full(3, value) for key, value in zip(some, values)}) == expected
        # As two wave pressures that cancel where ``left`` has nothing.
        base = rng.normal(size=len(some))
        waves = [(tuple(some), base), (tuple(some[::-1]), (values - base)[::-1])]
        assert check.worst_in_waves(waves) == expected and check.worst_in_waves(waves) == expected
    assert check.worst_in_waves(()) is None and len(check._places) <= 64


def test_cancelled_and_wave_cases_look_little_at_single_elements(monkeypatch):
    from anyfem.post import mesh_check

    check = MeshCheck(plate(160, 160, rows_at=tuple(range(0, 161, 8))))
    looked, presses = [], mesh_check._presses
    monkeypatch.setattr(mesh_check, "_presses", lambda *args: looked.append(1) or presses(*args))
    zero = dict.fromkeys(check.few, 0.0)
    assert len(zero) == 25600 and check.worst(zero) is None and check.worst({**zero, 25600: 1.0}) == 25600
    assert len(looked) <= 128
    ids = np.arange(1, 25601)
    assert [check.worst_in_waves([(ids, np.full(25600, i % 2.0))]) for i in range(6)] == [None, 1] * 3
    assert len(looked) <= 128 and len(check._places) == 1


def _hostile(asked):
    class Number:
        def __float__(self, *_, **__):
            asked.append(1)
            return 1.0

        __bool__ = __abs__ = __array__ = __float__

    return Number()


def test_the_check_runs_no_code_of_the_values_it_looks_at():
    from anyfem.post.mesh_check import CaseWarnings

    asked, mesh = [], plate(20, 8, rows_at=(0, 8))
    row = np.empty(1, dtype=object)
    row[0] = _hostile(asked)
    for keys in ((7,), tuple(mesh.shells)):
        for value in (_hostile(asked), (_hostile(asked), 0.0), row):
            loads = dict.fromkeys(keys, value)
            check = CaseWarnings(mesh, ())
            assert check(SimpleNamespace(pressure_loads=loads)) is None
            assert check.source(SimpleNamespace(pressure_loads=loads)) is None
    assert not asked


def test_a_bad_coefficient_is_refused_as_without_the_check():
    from anyfem.solve import PatternLoadRequest, prepare_linear_static_response_evaluator
    from anyfem.post.mesh_check import CaseWarnings

    asked = []
    with prepare_linear_static_response_evaluator(
            strip_project(), target_size=0.3, patterns={"q": "default", "n": "point"}) as evaluator:
        for bad in ({"q": _hostile(asked)}, (_hostile(asked), 1.0)):
            assert evaluator._pattern_warning(PatternLoadRequest("a", bad)) is None
    assert not asked


@pytest.mark.parametrize("factor, warns", [(-1.0, False), (-0.5, True), (0.0, True), (1.0, True)])
def test_a_pattern_that_takes_the_baseline_away_leaves_no_pressure(factor, warns):
    from anyfem.solve import PatternLoadRequest, prepare_linear_static_response_evaluator

    with prepare_linear_static_response_evaluator(
            strip_project(), target_size=0.3, patterns={"q": "default", "n": "point"},
            baseline_load_case="default") as evaluator:
        block, = evaluator.iter_batches([PatternLoadRequest("a", {"q": factor})])
    assert (block.mesh_warnings[0] is not None) == warns


def test_sources_are_added_before_the_worst_place_is_looked_for():
    mesh = plate(40, 60, rows_at=(0, 3, 8, 14, 30, 60))
    check, keys, rng = MeshCheck(mesh), sorted(mesh.shells), np.random.default_rng(21)
    assert len(check.few) > 512
    rank = {key: (check.few[key][0] / check.few[key][1], key) for key in check.few}
    for gone in (0.0, 0.5, 0.99, 0.9999, 1.0) * 10:
        base = rng.normal(size=len(keys))
        left = np.where(rng.random(len(keys)) < gone, 0.0, rng.normal(size=len(keys)))
        one = check.pressed(dict(zip(keys, base.tolist())), 0.0, ())
        two = check.pressed({}, 0.0, [(tuple(keys), (left - base) / 2.0)])
        expected = min((key for key, value in zip(keys, left) if value and key in rank), key=rank.get, default=None)
        assert check.worst_of_sources([(1.0, one), (2.0, two)]) == expected
    assert check.worst_of_sources([]) is None


def _restationed(mesh, stations, *, column=0, count=None):
    """The beams along x = ``column`` of a plate replaced by ones with their own stations, tied to its sides."""

    x = float(column)
    for key in [key for key, nodes in mesh.beams.items()
                if all(mesh.nodes[node][0] == x for node in nodes)]:
        del mesh.beams[key]
    edge = sorted((float(point[1]), key) for key, point in mesh.nodes.items() if key < 50000 and point[0] == x)
    made = []
    for y in stations:
        key = 50000 + len(mesh.nodes)
        mesh.nodes[key] = np.array([x, y, -0.2])
        low = max(range(len(edge)), key=lambda i: (edge[i][0] <= y, i))
        if edge[low][0] == y:
            mesh.couplings[key] = Coupling(key, (edge[low][1],), (1.0,), (0.0, 0.0, -0.2))
        else:
            part = (y - edge[low][0]) / (edge[low + 1][0] - edge[low][0])
            mesh.couplings[key] = Coupling(
                key, (edge[low][1], edge[low + 1][1]), (1.0 - part, part), (0.0, 0.0, -0.2))
        made.append(key)
    for a, b in zip(made, made[1:]):
        mesh.beams[70000 + len(mesh.nodes) + a] = (a, b)
    return mesh


@pytest.mark.parametrize("stations", [(0, 2, 4, 6, 8), (0, 4, 8), (0, 2.7, 5.4, 8), (0, 0.5, 1.25, 4.5, 8), (8, 5.1, 2.5, 0)])
def test_a_stiffener_with_its_own_element_size_is_a_line_all_the_same(stations):
    expected = across_of(plate(12, 8, beams_at=(0, 4, 12), offset=True))
    assert counts(expected)[0][0] == 4
    assert across_of(_restationed(plate(12, 8, beams_at=(0, 4, 12), offset=True), stations, column=4)) == expected


def test_a_stiffener_that_ends_within_a_side_leaves_the_cells_there_unknown():
    mesh = _restationed(plate(12, 8, beams_at=(0, 4, 12), offset=True), (0, 2.7, 5.5), column=4)
    found, whole = across_of(mesh), across_of(plate(12, 8, beams_at=(0, 4, 12), offset=True))
    rows = {(key - 1) // 12 for key in found if (key - 1) % 12 < 4}
    assert rows == {0, 1, 2, 3, 4} and all(found[key] == whole[key] for key in found if (key - 1) % 12 < 4)


def test_linear_beams_that_meet_at_the_middle_of_quadratic_sides_are_lines():
    mesh, whole = plate(4, 6, nodes=8, beams_at=(0, 2, 4)), across_of(plate(4, 6, nodes=8, beams_at=(0, 2, 4)))
    halves = [pair for a, m, b in mesh.beams.values() for pair in ((a, m), (m, b))]
    mesh.beams.clear()
    mesh.beams.update(enumerate(halves, 60000))
    assert whole and across_of(mesh) == whole


@pytest.mark.parametrize("strategy", ["mapped", "auto"])
def test_a_deck_whose_stiffeners_have_a_size_of_their_own_still_warns(strategy):
    from anymesher.refinement import size_override
    from anyfem.solve.build import build_fe_model

    project = strip_project(bays=3)
    plain_mesh = project.generate_mesh(target_size=0.3, strategy=strategy)
    own = [size_override(project.edge(edge), 0.8) for edge in project.beam_edges]
    mesh = project.generate_mesh(target_size=0.3, strategy=strategy, refinements=own)
    assert len(mesh.shells) == len(plain_mesh.shells) and len(mesh.beams) != len(plain_mesh.beams)
    few = [MeshCheck(one, build_fe_model(project, one, load_case="default").quiet_nodes).few
           for one in (plain_mesh, mesh)]
    assert len(few[0]) == 36 and sorted(few[1].values()) == sorted(few[0].values())


def test_the_numbering_of_equal_triangles_does_not_matter():
    def deck(order):
        mesh, name = Mesh(), {}
        for j in range(29):
            for i in range(9):
                name[i, j] = order[len(name)]
                mesh.nodes[name[i, j]] = np.array([i + j / 2, j * 3 ** 0.5 / 2, 0.0])
        number = 0
        for j in range(28):
            for i in range(8):
                a, b, c, d = name[i, j], name[i + 1, j], name[i + 1, j + 1], name[i, j + 1]
                for shell in ((a, b, d), (b, c, d)):
                    number += 1
                    mesh.tris[number] = shell
        for j in range(0, 29, 2):
            for i in range(8):
                number += 1
                mesh.beams[number] = (name[i, j], name[i + 1, j])
        return across_of(mesh)

    rng = np.random.default_rng(3)
    first = deck(list(range(1, 262)))
    assert all(deck((1 + rng.permutation(261)).tolist()) == first for _ in range(6))


def test_the_first_corner_of_a_cell_does_not_matter_between_equal_spans():
    mesh = plate(7, 7, nodes=8, beams_at=(0, 7), rows_at=(0, 7))
    # One paired six-node cell in the row of the middle cell.
    key = next(k for k, nodes in mesh.quads.items() if np.allclose(mesh.nodes[nodes[0]][:2], (1, 3)))
    a, b, c, d, ab, bc, cd, da = mesh.quads.pop(key)
    mesh.nodes[90000] = (mesh.nodes[a] + mesh.nodes[c]) / 2
    mesh.tris[key], mesh.tris[90001] = (a, b, c, ab, bc, 90000), (a, c, d, 90000, cd, da)
    middle = next(k for k, nodes in mesh.quads.items() if np.allclose(mesh.nodes[nodes[0]][:2], (3, 3)))
    answers = []
    for turn in range(4):
        nodes = mesh.quads[middle]
        mesh.quads[middle] = (*nodes[1:4], nodes[0], *nodes[5:8], nodes[4])
        answers.append(across_of(mesh, loaded=(middle,)))
    assert answers == [{}] * 4  # seven eight-node elements are enough one way


def test_a_shallow_brace_between_two_decks_silences_only_where_it_stands():
    def decks(*braces):
        mesh, upper = plate(16, 24, beams_at=(0, 4, 8, 12, 16)), plate(16, 24, beams_at=(0, 4, 8, 12, 16))
        for key, point in upper.nodes.items():
            mesh.nodes[1000 + key] = point + (0.0, 0.0, 3.0)
        for key, nodes in upper.quads.items():
            mesh.quads[1000 + key] = tuple(1000 + node for node in nodes)
        for key, nodes in upper.beams.items():
            mesh.beams[1000 + key] = tuple(1000 + node for node in nodes)
        mesh.beams.update(enumerate(braces, 5000))
        return across_of(mesh)

    foot, head = 1 + 6 + 6 * 17, 1000 + 1 + 6 + 18 * 17
    whole, braced = decks(), decks((foot, head))
    assert len(whole) == 768 and len(whole) - len(braced) <= 40


def test_a_flat_plate_with_an_exact_elliptic_side_is_flat():
    from anyfem import Project
    from anyfem.solve.build import _is_flat
    from anygeometry.exact_curves import EllipticArc

    for rise, flat in ((0.0, True), (0.1, False)):
        geometry = Project(name="oval").geometry
        a, b, c, d = (geometry.add_point(*point) for point in ((1, 0, 0), (0, 0.5, 0), (-1, 0.5, 0), (-1, 0, 0)))
        curve = EllipticArc((0, 0, 0), (1, 0, 0), (0, 0.5, 0), 0.0, np.pi / 2)
        sides = [geometry.add_line(p, q) for p, q in ((a, b), (b, c), (c, d), (d, a))]
        face = geometry.add_face(sides)
        assert _is_flat(geometry, face)
        if rise:
            curve = EllipticArc((0, 0, 0), (1, 0, 0), (0, 0.5, rise), 0.0, np.pi / 2)
        edges = {key: replace(edge, curve=curve) if key == sides[0] else edge for key, edge in geometry.edges.items()}
        assert _is_flat(SimpleNamespace(faces=geometry.faces, edges=edges, vertices=geometry.vertices,
                                        evaluate_edge_many=geometry.evaluate_edge_many), face) == flat


def test_a_pressure_that_changes_when_read_is_read_as_often_as_without_the_check(monkeypatch):
    from anyfem.model import WetPressure, WetSurface
    from anyfem.solve import build

    class Once:
        def __init__(self):
            self.left = 100.0

        def __float__(self):
            value, self.left = self.left, 0.0
            return value

        def __mul__(self, _):
            return self

        __rmul__ = __mul__
        __eq__ = lambda self, other: False

    def values(case, load, element_ids, by_face, pick, centroids):
        made = np.empty(len(pick), dtype=object)
        made[:] = [Once() for _ in pick]
        return made

    project = strip_project(0.0)
    mesh = project.generate_mesh(target_size=0.3)
    for face in project.geometry.faces:
        project.add_wet_surface(WetSurface(ref=project.face(face)))
    case = project.load_case("wet")
    case.wet_pressures += [WetPressure(value=1.0)]
    monkeypatch.setattr(build, "_wet_pressure_values", values)
    loads = build._build_load_case(project, mesh, case).pressure_loads
    assert loads and {abs(value) for value in loads.values()} == {100.0}


def test_the_solver_reads_a_request_before_the_check_does():
    from anyfem.solve import PatternLoadRequest, prepare_linear_static_response_evaluator

    seen = []

    class Meta(type):
        def __hash__(cls):
            seen.append("hash")
            return 1

    class Number(metaclass=Meta):
        pass

    def outcome(coefficients, look):
        with prepare_linear_static_response_evaluator(
                strip_project(), target_size=0.3, patterns={"q": "default", "n": "point"}) as evaluator:
            if not look:
                evaluator._pattern_warning = lambda record: None
            with pytest.raises(Exception) as error:
                list(evaluator.iter_batches([PatternLoadRequest("a", coefficients)]))
        return type(error.value), str(error.value)

    bad = {"q": Number()}
    assert outcome(bad, False) == outcome(bad, True)
    seen.clear()
    from anyfem.post.mesh_check import _presses, plain
    assert not plain(Number()) and not _presses(Number(), 0.0) and not _presses((Number(),), 0.0) and not seen


def test_a_case_is_looked_at_only_when_the_solver_has_taken_it(monkeypatch):
    from anyfem.solve import PatternLoadRequest, prepare_linear_static_response_evaluator

    looked = []
    with prepare_linear_static_response_evaluator(
            strip_project(), target_size=0.3, patterns={"q": "default", "n": "point"}) as evaluator:
        warn = evaluator._pattern_warning
        evaluator._pattern_warning = lambda record: looked.append(record.case_id) or warn(record)
        with pytest.raises(Exception):
            list(evaluator.iter_batches([PatternLoadRequest("good", {"q": 1.0}), PatternLoadRequest("bad", {"q": "x"})]))
        assert "bad" not in looked
        blocks = list(evaluator.iter_batches([PatternLoadRequest(str(i), {"q": 1.0}) for i in range(5)], batch_size=2))
    assert [len(block.mesh_warnings) for block in blocks] == [2, 2, 1]
    assert all(text for block in blocks for text in block.mesh_warnings)


def test_a_stiffener_with_too_long_elements_silences_only_the_rows_it_is_fastened_at():
    wide = _restationed(plate(12, 18, beams_at=(0, 4, 12), offset=True), (0, 4.5, 9, 13.5, 18), column=4)
    found = across_of(wide)
    assert {(key - 1) // 12 for key in found} == {1, 2, 6, 7, 10, 11, 15, 16}  # not at the nodes it is tied to
    assert set(found.values()) == {(12, 16)}  # what the solved model has: it is held at single points between


@pytest.mark.parametrize("stations", [(0, 2.25, 4.25, 8.25), (0, 0.25, 4.25, 8.25)])
def test_the_length_of_a_stiffener_element_is_counted_in_the_sides_it_passes(stations):
    def graded():
        mesh = plate(12, 9, beams_at=(0, 4, 12), offset=True)
        for point in mesh.nodes.values():
            point[1] = max(0.0, point[1] - 0.75)
        return mesh

    expected = across_of(graded())
    assert expected and across_of(_restationed(graded(), stations, column=4)) == expected


def test_two_beams_over_the_same_half_of_a_side_do_not_cover_it():
    whole = plate(12, 8, beams_at=(0, 4, 12), offset=True)
    halves = _restationed(plate(12, 8, beams_at=(0, 4, 12), offset=True), (0, 2, 4, 5.5), column=4)
    row = {(key - 1) // 12 for key in across_of(halves) if (key - 1) % 12 < 4}
    assert row == {0, 1, 2, 3, 4}
    last = max(halves.beams)
    halves.beams[last + 1] = halves.beams[last]
    assert {(key - 1) // 12 for key in across_of(halves) if (key - 1) % 12 < 4} == row
    # The other half by another beam covers it.
    a, _ = halves.beams[last]
    end = _tie(halves, (4, 6, -0.2), [key for key in edge_nodes(halves, 0, 4) if halves.nodes[key][1] == 6
                                      and key < 50000], (1.0,))
    halves.beams[last + 2] = (halves.beams[last][1], end)
    assert {(key - 1) // 12 for key in across_of(halves) if (key - 1) % 12 < 4} == row | {5}
    assert across_of(whole)


@pytest.mark.parametrize("bow, line", [(0.0, True), (0.15, False)])
def test_straight_beams_do_not_follow_sides_that_are_curved_in_the_plate(bow, line):
    mesh = plate(4, 8, nodes=8, beams_at=(0, 4))
    for key, nodes in list(mesh.beams.items()):
        a, middle, b = nodes
        mesh.beams[key] = (a, b)
        mesh.nodes[middle] = mesh.nodes[middle] + (bow, 0.0, 0.0)
    assert bool(across_of(mesh)) == line


@pytest.mark.parametrize("angle", [0.0, 30.0, 45.0])
def test_a_turned_model_gets_the_same_answer_about_a_brace(angle):
    turn = np.radians(angle)
    turn = np.array([[np.cos(turn), -np.sin(turn), 0.0], [np.sin(turn), np.cos(turn), 0.0], [0.0, 0.0, 1.0]])
    mesh = plate(16, 24, beams_at=(0, 4, 8, 12, 16))
    top = 90000
    mesh.nodes[top] = np.array([6.0, 14.0, 1.1])
    mesh.beams[90001] = (1 + 6 + 8 * 17, top)
    mesh.couplings[top] = Coupling(top, (1 + 6 + 14 * 17,), (1.0,), (0.0, 0.0, 1.1))
    straight = across_of(mesh)
    for key in mesh.nodes:
        mesh.nodes[key] = turn @ mesh.nodes[key]
    assert across_of(mesh) == straight


def test_the_order_of_the_plates_at_a_junction_does_not_matter():
    answers = []
    for slopes in ((0.0, 20.0, -20.0), (20.0, 0.0, -20.0), (20.0, -20.0, 0.0)):
        mesh, name, number = Mesh(), {}, 0
        for branch, degrees in enumerate((*slopes, None)):
            for i in range(5):
                for j in range(9):
                    way = (-1.0, 0.0) if degrees is None else (np.cos(np.radians(degrees)), np.sin(np.radians(degrees)))
                    spot = (0, j) if i == 0 else (branch, i, j)
                    if spot not in name:
                        name[spot] = len(name) + 1
                        mesh.nodes[name[spot]] = np.array([i * way[0], j, i * way[1]])
            at = lambda i, j: name[(0, j) if i == 0 else (branch, i, j)]
            for i in range(4):
                for j in range(8):
                    number += 1
                    mesh.quads[number] = (at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1))
            if degrees is None:
                for j in range(8):
                    mesh.beams[10000 + j] = (at(4, j), at(4, j + 1))
        answers.append(sorted(across_of(mesh, loaded=range(97, 129)).values()))
    assert answers == [[(4, 16)] * 32] * 3


@pytest.mark.parametrize("sweep, flat", [(1e-3, False), (np.pi / 2, False)])
def test_a_long_ellipse_does_not_hide_a_camber(sweep, flat):
    from anyfem import Project
    from anyfem.solve.build import _is_flat
    from anygeometry.exact_curves import EllipticArc

    geometry = Project(name="camber").geometry
    corners = [geometry.add_point(*point) for point in ((0, 0, 0), (10, 0, 0), (10, 10, 1e-3), (0, 10, 0))]
    sides = [geometry.add_line(p, q) for p, q in zip(corners, corners[1:] + corners[:1])]
    face = geometry.add_face(sides)
    assert not _is_flat(geometry, face)
    curve = EllipticArc((0, -2000, 0), (2000, 0, 0), (0, 2000, 0), np.pi / 2 - sweep / 2, sweep)
    edges = {key: replace(edge, curve=curve) if key == sides[0] else edge for key, edge in geometry.edges.items()}
    assert _is_flat(SimpleNamespace(faces=geometry.faces, edges=edges, vertices=geometry.vertices,
                                    evaluate_edge_many=geometry.evaluate_edge_many), face) == (flat or sweep > 1.0)


def test_a_built_model_of_an_older_caller_is_solved_in_silence():
    from anyfem.solve import (iter_linear_static_batches, prepare_linear_static_evaluator, solve_linear_static,
                              solve_linear_static_many)
    from anyfem.solve.build import build_fe_model

    project = strip_project()
    now = build_fe_model(project, project.generate_mesh(target_size=0.3), load_case="default")
    known = {key: value for key, value in vars(now).items() if key != "quiet_nodes"}
    then = dataclasses.make_dataclass("Then", list(known))(**known)
    expected = solve_linear_static(built=now)
    alone = solve_linear_static(built=then)
    assert np.array_equal(alone.displacements, expected.displacements)
    assert "mesh_warning" in expected.info and "mesh_warning" not in alone.info
    assert "mesh_warning" not in solve_linear_static_many(built=then, load_cases=["default"]).info
    block, = iter_linear_static_batches(built=then, load_cases=["default"])
    assert block.mesh_warnings == (None,)
    with prepare_linear_static_evaluator(built=then) as evaluator:
        block, = evaluator.iter_batches(["default"])
    assert block.mesh_warnings == (None,)


@pytest.mark.parametrize("names", ["qn", "nq"])
def test_patterns_are_looked_at_once_when_they_are_prepared(monkeypatch, names):
    from anyfem.post.mesh_check import CaseWarnings
    from anyfem.solve import PatternLoadRequest, prepare_linear_static_response_evaluator

    asked, source = [], CaseWarnings.source
    monkeypatch.setattr(CaseWarnings, "source", lambda self, case: asked.append(1) or source(self, case))
    with prepare_linear_static_response_evaluator(
            strip_project(), target_size=0.3, patterns={"q": "default", "n": "point"}) as evaluator:
        prepared = len(asked)
        blocks = evaluator.iter_batches([PatternLoadRequest(str(i), {names[i % 2]: 1.0 + i}) for i in range(8)])
        told = [text for block in blocks for text in block.mesh_warnings]
    assert len(asked) == prepared <= 3
    assert [text is not None for text in told] == [name == "q" for name in names] * 4


def test_a_batch_cancelled_during_the_check_stops_at_the_next_case():
    from anyfesolver import CancellationToken, SolveCancelled

    from anyfem.solve.run import _coarse_mesh_info

    token, asked = CancellationToken(), []

    class Case(SimpleNamespace):
        @property
        def pressure_loads(self):
            asked.append(self.name)
            token.cancel()
            return {1: 1.0}

    built = SimpleNamespace(mesh=plate(4, 4), quiet_nodes=frozenset())
    with pytest.raises(SolveCancelled):
        _coarse_mesh_info(None, built, [Case(name=str(i)) for i in range(5)], token)
    assert set(asked) == {"0"}


def test_running_out_of_memory_in_the_notes_costs_no_solution(monkeypatch):
    from anyfem import solve_linear_static
    from anyfem.model import WetPressure, WetSurface
    from anyfem.solve import build

    project = strip_project(0.0)
    for face in project.geometry.faces:
        project.add_wet_surface(WetSurface(ref=project.face(face)))
    project.load_case("wet").wet_pressures.append(WetPressure(value=5.0))
    expected = solve_linear_static(project, target_size=0.3, load_case="wet").displacements

    class Full:
        """A stand-in for numpy and the chain of nodes that has no memory left for the notes."""

        def __getattr__(self, name):
            if name in ("abs", "from_iterable") and sys._getframe(1).f_code.co_name in ("_largest", "_quiet_nodes"):
                raise MemoryError(name)
            return getattr(self.real, name)

    for name in ("np", "chain"):
        full = Full()
        full.real = getattr(build, name)
        monkeypatch.setattr(build, name, full)
    solution = solve_linear_static(project, target_size=0.3, load_case="wet")
    assert np.array_equal(solution.displacements, expected) and solution.built.quiet_nodes is None
    assert "mesh_warning" not in solution.info


def test_a_solve_cancelled_by_the_receiver_of_the_warning_returns_no_result():
    from anyfesolver import CancellationToken, SolveCancelled

    from anyfem import solve_linear_static, solve_linear_static_many
    from anyfem.solve import (PatternLoadRequest, iter_linear_static_batches, prepare_linear_static_evaluator,
                              prepare_linear_static_response_evaluator)

    def cancelled(solve):
        token = CancellationToken()
        with pytest.raises(SolveCancelled):
            solve(cancellation_token=token,
                  progress=lambda text: token.cancel() if text.startswith("warning:") else None)

    project = strip_project()
    mesh = project.generate_mesh(target_size=0.3)
    cancelled(lambda **options: solve_linear_static(project, mesh=mesh, **options))
    cancelled(lambda **options: solve_linear_static_many(project, mesh=mesh, **options))
    cancelled(lambda **options: list(iter_linear_static_batches(project, mesh=mesh, **options)))
    with prepare_linear_static_evaluator(project, mesh=mesh) as evaluator:
        cancelled(lambda **options: list(evaluator.iter_batches(["default"], **options)))
    with prepare_linear_static_response_evaluator(project, mesh=mesh, patterns={"q": "default"}) as evaluator:
        cancelled(lambda **options: list(evaluator.iter_batches([PatternLoadRequest("a", {"q": 1.0})], **options)))


def test_an_evaluator_closed_by_the_receiver_of_the_warning_hands_out_nothing():
    from anyfem.solve import (PatternLoadRequest, prepare_linear_static_evaluator,
                              prepare_linear_static_response_evaluator)

    project = strip_project()
    mesh = project.generate_mesh(target_size=0.3)
    for prepare, request in (
            (lambda: prepare_linear_static_evaluator(project, mesh=mesh), "default"),
            (lambda: prepare_linear_static_response_evaluator(project, mesh=mesh, patterns={"q": "default"}),
             PatternLoadRequest("a", {"q": 1.0}))):
        with prepare() as evaluator:
            blocks = []
            with pytest.raises(ValueError, match="closed"):
                for block in evaluator.iter_batches(
                        [request, request], batch_size=1,
                        progress=lambda text: evaluator.close() if text.startswith("warning:") else None):
                    blocks.append(block)
            assert not blocks


def test_a_request_changed_while_the_warning_is_told_was_already_solved():
    from anyfem.solve import PatternLoadRequest, prepare_linear_static_response_evaluator

    values = {"q": 1.0, "n": 0.0}
    with prepare_linear_static_response_evaluator(
            strip_project(), target_size=0.3, patterns={"q": "default", "n": "point"}) as evaluator:
        first, = evaluator.iter_batches([PatternLoadRequest("a", dict(values))])
        again, = evaluator.iter_batches(
            [PatternLoadRequest("a", values)],
            progress=lambda text: values.update(q=0.0) if text.startswith("warning:") else None)
    assert values["q"] == 0.0 and first.mesh_warnings == again.mesh_warnings != (None,)
    assert np.array_equal(first.block.displacements, again.block.displacements)


def test_the_check_keeps_one_number_of_the_wet_pressures():
    from anyfem.model import WetPressure, WetSurface
    from anyfem.solve import build

    project = strip_project(0.0)
    mesh = project.generate_mesh(target_size=0.3)
    for face in project.geometry.faces:
        project.add_wet_surface(WetSurface(ref=project.face(face)))
    case = project.load_case("wet")
    case.wet_pressures += [WetPressure(value=-7.0), WetPressure(value=3.0)]
    sizes = []
    build._wet_pressure_accumulation(project, mesh, case, limit=None, _load_context=None, sizes=sizes)
    assert sizes == [7.0, 3.0]
    assert build.pressure_notes(build._build_load_case(project, mesh, case)) == {build.LARGEST: [7.0]}
