"""The warning about too few elements between stiffeners and other plates for local plate stress."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from anymesher.mesh import Coupling, Mesh

from anyfem.post.mesh_check import NEEDED, MeshCheck, coarse_mesh_warning, quiet_nodes, silent_shells, warning_text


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


def bare(mesh, **more):
    """A built model of a hand-made mesh: flat plating without supports."""

    solved = {key: SimpleNamespace(**dict(zip("xyz", point))) for key, point in mesh.nodes.items()}
    known = dict(mesh=mesh, shell_faces={}, connections={},
                 fe_model=SimpleNamespace(boundary_conditions=[], constraint_equations=[],
                                          mesh=SimpleNamespace(nodes=solved)),
                 project=SimpleNamespace(geometry=None, imperfections=[]))
    return SimpleNamespace(**{**known, **more})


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
    monkeypatch.setattr(mesh_check, "coarse_mesh_warning", lambda *args: None)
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


    mesh = plate(20, 8, rows_at=(0, 8))
    assert len(MeshCheck(mesh).few) == 160
    for keys in ((7,), tuple(mesh.shells)):
        case = SolverLoadCase(name="z")
        case.pressure_loads.update(dict.fromkeys(keys, zero))
        assert coarse_mesh_warning(bare(mesh), (case,)) is None
        case.pressure_loads[7] = np.asarray(zero) + 1.0
        assert "(near element 7)" in coarse_mesh_warning(bare(mesh), (case,))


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
    built = bare(mesh)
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
    # The beam is 4.1 away and the rows are 4.5 apart: the rows are not known to be the shorter span,
    # but three are too few for any.
    assert set(across_of(mesh, loaded=left_of(mesh, 4)).values()) == {(3, 4)}
    mesh = plate(4, 5, beams_at=(0, 4))  # with five there is nothing to tell: the free edges may be nearer
    for point in mesh.nodes.values():
        point[1] *= 0.5
    assert across_of(mesh) == {}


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
    assert set(across_of(mesh).values()) <= {(5, 16), (3, 4)}  # three rows are too few for any span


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


@pytest.mark.parametrize("long", [4.0001, 4.04, 4.079])
def test_the_shorter_span_decides_although_the_other_is_nearly_as_long(long):
    mesh = plate(4, 8, beams_at=(0, 4), rows_at=(0, 8))
    for point in mesh.nodes.values():
        point[1] *= long / 8.0
    assert counts(across_of(mesh)) == [(4, 16)]


def test_every_case_is_answered_in_less_time_than_its_loads_take_to_write():
    from types import SimpleNamespace


    # Bays of eight on one side and finer ones on the other, pressed in turn: nothing needs to be remembered.
    mesh = plate(200, 160, rows_at=(0, 8, 16, 24))
    check = MeshCheck(mesh)
    first = check.worst(dict.fromkeys(mesh.shells, 1.0))
    assert check.few[first] == (8, 16)
    sides = [{key: 1.0 for key in mesh.shells if (key <= 200 * 24) == coarse} for coarse in (True, False)]
    looked, written = [], []
    for i in range(20):
        start = time.perf_counter()
        copy = {}
        for key, value in sides[i % 2].items():
            copy[key] = copy.get(key, 0.0) + 2.0 * value
        middle = time.perf_counter()
        assert check.worst(sides[i % 2]) == (None if i % 2 else first)
        looked.append(time.perf_counter() - middle), written.append(middle - start)
    assert min(looked[1::2]) < 2 * min(written[1::2]) and min(looked[::2]) < 2 * min(written[1::2])
    assert check.worst({key: 0.0 for key in mesh.shells}) is None and check.worst(sides[0]) == first


# ----------------------------------------------------------------------
# Fourth review.


@pytest.mark.parametrize("order", [(0, 1, 2), (0, 2, 1), (2, 0, 1)])
@pytest.mark.parametrize("wet", [False, True])
def test_pressures_that_cancel_up_to_rounding_are_no_load(wet, order):
    from anyfesolver import LoadCase as SolverLoadCase

    from anyfem.model import WetPressure, WetSurface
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
        assert coarse_mesh_warning(bare(mesh), (left,)) is None
        more = assembled((*factors, 1e-3), within)
        assert "down to 2 elements" in coarse_mesh_warning(bare(mesh), (more,))


# ----------------------------------------------------------------------
# Fifth review.


def test_a_small_pressure_after_a_large_one_that_cancelled_is_a_load():
    from anyfesolver import LoadCase as SolverLoadCase

    from anyfem.solve import build

    project = strip_project(1.0)
    mesh = project.generate_mesh(target_size=0.3)
    target = SolverLoadCase(name="c")
    for factor in (1.0e9, -1.0e9, 0.5):
        build._accumulate_case(project, mesh, project.load_case("default"), factor, target)
    assert set(target.pressure_loads.values()) == {0.5}
    assert "down to 2 elements" in coarse_mesh_warning(bare(mesh), (target,))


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
    # One row is left between the quiet ones, and the way along is given up: that may be the shorter span,
    # so only the least that any span needs is asked for (two of the elements with eight nodes).
    left = across_of(mesh, edge_nodes(mesh, 1, 0, 1, 2, 5, 6, 7, 8, 9))
    assert set(left.values()) == (set() if nodes == 8 else {(2, 4)}) and rows(left) == (set() if nodes == 8 else {3})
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


@pytest.mark.parametrize("change", ["support", "region", "system", "arrays"])
def test_both_routes_check_a_built_model_with_the_supports_it_was_built_with(change):
    """Whatever is edited in the project after the build, the solver keeps the supports it has."""
    from dataclasses import replace

    from anyfem import fixed, solve_linear_static, solve_linear_static_many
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
        for solve, named in ((solve_linear_static, "load_case"), (solve_linear_static_many, "load_cases")):
            told = {name: solve(project, built=built[name], **{named: name if named == "load_case" else (name,)}).info
                    for name in built}
            assert "mesh_warning" not in told["held"] and "down to 2 elements" in told["free"]["mesh_warning"]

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
    whole = build_fe_model(project, mesh, load_case="dented")
    held = {key for key, point in mesh.nodes.items() if point[1] in (0.0, 2.4)}
    assert quiet_nodes(whole) == set()
    assert set(silent_shells(whole)) == {key for key, nodes in mesh.shells.items() if held & set(nodes)}
    assert "down to 2 elements" in _solved_warning(project, 0.3, load_case="dented")
    project.add_imperfection(plate_mode(project.face(first), amplitude=0.024, waves=(1, 2)))
    assert _solved_warning(project, 0.3, load_case="dented") is None
    built = build_fe_model(project, mesh, load_case="dented")
    solved = built.fe_model.mesh.nodes
    moved = {key for key, point in mesh.nodes.items() if abs(solved[key].coords()[2] - point[2]) > 1e-9}
    assert moved and quiet_nodes(built) == moved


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


def test_a_model_that_was_not_built_here_is_silent():
    from dataclasses import replace

    from anyfem.solve.build import build_fe_model

    project = strip_project()
    built = build_fe_model(project, project.generate_mesh(target_size=0.3))
    assert "down to 2 elements" in _solved_warning(project, None, built=built)
    assert _solved_warning(project, None, built=replace(built, shell_faces=None)) is None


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
    # Silent where the beam is, and at most the rows beside it.
    rows = {int(min(mesh.nodes[n][1] for n in mesh.shells[key])) for key in found}
    assert {0, 1, 2, 6, 7, 8} <= rows and 4 not in rows


def test_a_plate_welded_inside_the_elements_is_no_plain_bay():
    from anyfem.solve.build import build_fe_model

    project = strip_project(held=False)
    mesh = project.generate_mesh(target_size=0.3)
    assert quiet_nodes(build_fe_model(project, mesh, require_supports=False)) == set()
    key = next(k for k, nodes in mesh.shells.items() if {round(float(mesh.nodes[n][0]), 6) for n in nodes} == {0.0, 0.3})
    corners = mesh.shells[key]
    foot, top, other = (max(mesh.nodes) + i for i in (1, 2, 3))
    centre = np.mean([mesh.nodes[n] for n in corners], axis=0)
    for node, step in ((foot, (0, 0, 0)), (top, (0, 0, 0.3)), (other, (0, 0.2, 0.3))):
        mesh.nodes[node] = centre + step
    mesh.tris[max(mesh.shells) + 1] = (foot, top, other)
    mesh.couplings[90000] = Coupling(foot, corners, (0.25,) * 4, (0.0, 0.0, 0.0))
    quiet = quiet_nodes(bare(mesh))
    assert quiet == {foot, *corners}
    assert key in across_of(mesh) and key not in across_of(mesh, quiet)
    # Only the nodes that carry it: at the middle of a side the two others have no weight.
    mesh.couplings[90000] = Coupling(foot, corners, (0.5, 0.0, 0.0, 0.5), (0.0, 0.0, 0.0))
    assert quiet_nodes(bare(mesh)) == {foot, corners[0], corners[3]}
    # An offset stiffener is tied too, and stays a line.
    stiffened = plate(2, 9, beams_at=(0, 2), offset=True)
    assert stiffened.couplings and quiet_nodes(bare(stiffened)) == set()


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
    from anyfem.post.mesh_check import _is_flat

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
    from anyfem.post.mesh_check import _is_flat

    geometry = Project(name="sides").geometry
    corners = [geometry.add_point(*point) for point in points]
    face = geometry.add_face([geometry.add_line(a, b) for a, b in zip(corners, corners[1:] + corners[:1])])
    assert _is_flat(geometry, face) == flat


def test_a_flat_plate_with_a_curved_side_is_flat():
    from anyfem.post.mesh_check import _is_flat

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
            patch.setattr(mesh_check, "coarse_mesh_warning", lambda *args: token.cancel())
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
        assert check.worst(noisy) == expected
        assert check.worst({key: np.full(3, value) for key, value in zip(some, values)}) == expected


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
    built = [build_fe_model(project, one, load_case="default") for one in (plain_mesh, mesh)]
    few = [MeshCheck(one.mesh, quiet_nodes(one), silent_shells(one)).few for one in built]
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
    assert answers == [{middle: (7, 8)}] * 4  # enough one way; the other one has a six-node cell, which needs eight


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
    from anyfem.post.mesh_check import _is_flat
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
    from anyfem.post.mesh_check import _is_flat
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

    built = bare(plate(4, 4))
    with pytest.raises(SolveCancelled):
        _coarse_mesh_info(None, built, [Case(name=str(i)) for i in range(5)], token)
    assert set(asked) == {"0"}


def test_a_solve_cancelled_by_the_receiver_of_the_warning_returns_no_result():
    from anyfesolver import CancellationToken, SolveCancelled

    from anyfem import solve_linear_static, solve_linear_static_many

    def cancelled(solve):
        token = CancellationToken()
        with pytest.raises(SolveCancelled):
            solve(cancellation_token=token,
                  progress=lambda text: token.cancel() if text.startswith("warning:") else None)

    project = strip_project()
    mesh = project.generate_mesh(target_size=0.3)
    cancelled(lambda **options: solve_linear_static(project, mesh=mesh, **options))
    cancelled(lambda **options: solve_linear_static_many(project, mesh=mesh, **options))


# ----------------------------------------------------------------------
# After the twenty-third review: only the ordinary solves are looked at, after they are done.


def test_the_solve_is_done_before_the_mesh_is_looked_at(monkeypatch):
    """The check sees the finished model: nothing it does can reach the solver."""

    import anyfesolver

    from anyfem import solve_linear_static, solve_linear_static_many
    from anyfem.post import mesh_check
    from anyfem.solve import run

    order, look = [], mesh_check.coarse_mesh_warning
    monkeypatch.setattr(mesh_check, "coarse_mesh_warning", lambda *args: order.append("look") or look(*args))
    for module, name in ((anyfesolver, "solve_linear"), (anyfesolver, "solve_linear_many"),
                         (run, "solve_linear"), (run, "solve_linear_many")):
        if hasattr(module, name):
            solve = getattr(module, name)
            monkeypatch.setattr(module, name, lambda *args, _solve=solve, **options: (
                _solve(*args, **options), order.append("solved"))[0])
    for solve in (solve_linear_static, solve_linear_static_many):
        order.clear()
        assert "mesh_warning" in solve(strip_project(), target_size=0.3).info
        assert order.count("look") == 1 and order[-1] == "look" and "solved" in order


def test_streamed_and_prepared_solves_are_not_checked(monkeypatch):
    from anyfem import solve_linear_static
    from anyfem.post import mesh_check
    from anyfem.solve import iter_linear_static_batches, prepare_linear_static_evaluator, run

    looked = []
    monkeypatch.setattr(mesh_check, "coarse_mesh_warning", lambda *args: looked.append(1))
    told: list[str] = []
    list(iter_linear_static_batches(strip_project(), target_size=0.3, progress=told.append))
    with prepare_linear_static_evaluator(strip_project(), target_size=0.3) as evaluator:
        list(evaluator.iter_batches(["default"], progress=told.append))
    assert not looked and not any(text.startswith("warning:") for text in told)
    solve_linear_static(strip_project(), target_size=0.3)
    assert looked == [1]


def test_a_value_that_cannot_be_read_is_told_and_costs_nothing():
    class Awkward(Exception):
        def __str__(self):
            raise ValueError("not even its text")

    class Number:
        def __float__(self):
            raise Awkward

    mesh = plate(20, 8, rows_at=(0, 8))
    bad = SimpleNamespace(name="bad", pressure_loads=dict.fromkeys(mesh.shells, Number()))
    good = SimpleNamespace(name="good", pressure_loads=dict.fromkeys(mesh.shells, 1.0))
    assert coarse_mesh_warning(bare(mesh), (bad,)) == (
        "the mesh could not be checked for local plate bending stress (Awkward)")
    told = coarse_mesh_warning(bare(mesh), (bad, good))
    assert told.startswith("load case good: The mesh is too coarse")
    assert "Not all load cases were looked at: load case bad: the mesh could not be checked" in told

    class Loads(dict):
        def __bool__(self):
            raise Awkward

    told = coarse_mesh_warning(bare(mesh), (SimpleNamespace(name="odd", pressure_loads=Loads()), good))
    assert told.startswith("load case good: The mesh is too coarse") and "load case odd: " in told


def _two_decks(height=3.0):
    lower, upper = (plate(16, 24, beams_at=(0, 4, 8, 12, 16)) for _ in range(2))
    for key, point in upper.nodes.items():
        lower.nodes[1000 + key] = point + (0.0, 0.0, height)
    for key, nodes in upper.quads.items():
        lower.quads[1000 + key] = tuple(1000 + node for node in nodes)
    for key, nodes in upper.beams.items():
        lower.beams[1000 + key] = tuple(1000 + node for node in nodes)
    return lower


@pytest.mark.parametrize("height", [3.0, 0.5, 0.2, 0.05])
@pytest.mark.parametrize("normal", [(0, 0, 1), (1, -2, 0.5)])
def test_a_beam_across_one_deck_does_not_silence_another(normal, height):
    mesh = _two_decks(height)
    axis = np.array(normal) / np.linalg.norm(normal)
    first = np.linalg.svd(axis[None])[2][1]
    turn = np.column_stack((first, np.cross(axis, first), axis))
    for key in mesh.nodes:
        mesh.nodes[key] = turn @ mesh.nodes[key] + (30.0, -20.0, 7.0)
    whole = across_of(mesh)
    assert len(whole) == 768
    corner = lambda i, j: 1000 + 1 + i + 17 * j
    mesh.beams[90000] = (corner(1, 4), corner(13, 16))
    silenced = set(whole) - set(across_of(mesh))
    assert silenced and min(silenced) > 1000  # on the upper deck only
    assert {1000 + 1 + i + 16 * (i + 3) for i in range(1, 13)} <= silenced  # all it passes over


@pytest.mark.parametrize("ends", [(2, 10), (4, 8)])  # clear of the walls, and on them
def test_a_beam_across_a_deck_with_bulkheads_silences_the_bay_between(ends):
    """The way of a crossing beam is not followed: a wall under it does not hide the bay in the middle."""

    mesh = plate(12, 24, beams_at=(0, 12))
    top = lambda j, k: 5000 + 100 * k + j
    for column, side in ((4, 0), (8, 1)):
        for j in range(25):
            mesh.nodes[top(j, side)] = np.array([column, j, 1.0])
        for j in range(24):
            low = 1 + column + 13 * j
            mesh.quads[7000 + 100 * side + j] = (low, low + 13, top(j + 1, side), top(j, side))
    whole = across_of(mesh)
    assert set(range(1, 289)) <= set(whole)
    mesh.beams[90000] = tuple(1 + i + 13 * (i + 4) for i in ends)
    middle = {1 + i + 12 * (i + 4) for i in range(4, 8)}
    assert not middle & set(across_of(mesh))


@pytest.mark.parametrize("rise, lies", [(0.0, True), (0.5, True), (1.5, False), (-1.5, False)])
def test_a_bowed_brace_stands_on_the_plating_only_with_its_feet(rise, lies):
    mesh = plate(12, 12, beams_at=(0, 4, 8, 12))
    whole = across_of(mesh)
    assert len(whole) == 144
    mesh.nodes[90000] = np.array([5.5, 5.5, rise])
    feet = 1 + 2 + 13 * 2, 1 + 9 + 13 * 9
    mesh.beams[90000] = (feet[0], 90000, feet[1])
    silenced = set(whole) - set(across_of(mesh))
    assert {key for key, nodes in mesh.quads.items() if set(feet) & set(nodes)} <= silenced
    assert {1 + i + 12 * i for i in (4, 5, 6)} <= silenced if lies else not {1 + i + 12 * i for i in (4, 5, 6)} & silenced


# ----------------------------------------------------------------------
# Twenty-fourth review.


def test_a_log_that_fails_costs_no_solution():
    from anyfem import solve_linear_static, solve_linear_static_many

    def log(text):
        if text.startswith("warning:"):
            raise OSError("the log is full")

    for solve in (solve_linear_static, solve_linear_static_many):
        solution = solve(strip_project(), target_size=0.3, progress=log)
        assert "down to 2 elements" in solution.info["mesh_warning"]


def test_inertia_relief_is_not_checked(monkeypatch):
    from anyfem.post import mesh_check
    from anyfem.solve import run

    looked = []
    monkeypatch.setattr(mesh_check, "coarse_mesh_warning", lambda *args: looked.append(1))
    monkeypatch.setattr(run, "_report_inertia_relief", lambda *args: None)
    project = _free_box()
    for solve, named in ((run.solve_linear_static, {}), (run.solve_linear_static_many, {"load_cases": ["default"]})):
        assert "mesh_warning" not in solve(project, target_size=0.5, inertia_relief=True, **named).info
    assert not looked


def _free_box():
    """A closed steel box without supports, pressed on one side."""

    from anyfem import Project, steel

    project = Project(name="box")
    project.add_material(steel("S355", 0.01))
    project.add_plate_section("plate", thickness=0.01, material="S355")
    geometry = project.geometry
    points = [geometry.add_point(float(x), float(y), float(z)) for z in (0, 1) for y in (0, 1) for x in (0, 1)]
    for corners in ((0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)):
        project.assign_plate(geometry.add_plate([points[i] for i in corners]), "plate")
    project.load_case().add_pressure(project.face(sorted(geometry.faces)[1]), 1.0e3)
    return project


@pytest.mark.parametrize("longer", [1.0, 1.00001, 1.5, 3.0])
@pytest.mark.parametrize("nodes, columns, rows, few", [
    (4, 16, 2, (2, 4)), (4, 16, 3, (3, 4)), (4, 16, 4, None), (4, 16, 16, None), (4, 4, 2, (4, 16)),
    (6, 8, 3, (3, 4)), (6, 8, 4, None), (8, 6, 1, (1, 2)), (8, 6, 2, None)])
def test_the_longer_way_needs_a_few_elements_too(longer, nodes, columns, rows, few):
    """Measured on clamped plates: with fewer, nearly all of the stress is lost."""

    mesh = plate(columns, rows, nodes=nodes, beams_at=(0, columns), rows_at=(0, rows))
    for point in mesh.nodes.values():
        point *= (1.0 / columns, longer / rows, 1.0)
    if longer < 1.1:  # about as long: both need enough
        fewest = min(columns, rows)
        few = (fewest, NEEDED[nodes]) if fewest < NEEDED[nodes] else None
    assert set(across_of(mesh).values()) == (set() if few is None else {few})


@pytest.mark.parametrize("bow, line", [(0.0, True), (0.1, False), (1.5, False)])
def test_a_brace_that_bows_over_one_side_is_no_line(bow, line):
    mesh = plate(4, 24, beams_at=(0, 4))
    before = across_of(mesh)
    for row in range(24):  # over the middle of the bay, each at the two corners of one side
        mesh.nodes[90000 + row] = np.array([2.0, row + 0.5, bow])
        mesh.beams[90000 + row] = (3 + 5 * row, 90000 + row, 3 + 5 * (row + 1))
    found = across_of(mesh)
    assert set(before.values()) == {(4, 16)} and set(found.values()) == ({(2, 16)} if line else set())


@pytest.mark.parametrize("turned", [False, True])
@pytest.mark.parametrize("held, told", [("ux", True), ("uy", True), ("uz", False), ("ry", False), ("rz", True)])
def test_a_support_in_the_plane_of_the_plating_silences_nothing(turned, held, told):
    from anyfem import solve_linear_static
    from anyfem.model import CoordinateSystem, Support

    project = strip_project()
    middle = sorted(project.beam_edges)[1]
    system = "global"
    if turned:  # about the normal of the deck
        system = project.add_coordinate_system(CoordinateSystem(
            name="turned", axis=(0.0, 0.0, 1.0), reference=(0.8, 0.6, 0.0))).id
    project.add_support(Support(name="guide", ref=project.edge(middle), constraints={held: 0.0},
                                coordinate_system_id=system))
    assert ("mesh_warning" in solve_linear_static(project, target_size=0.3).info) == told


def test_a_dent_that_was_built_in_is_known_after_the_project_was_edited():
    from anyfem import solve_linear_static
    from anyfem.model.imperfections import plate_mode
    from anyfem.solve.build import build_fe_model

    project = strip_project(0.0)
    first = sorted(project.geometry.faces)[0]
    project.load_case("dented").add_pressure(project.face(first), 1.0e3)
    project.add_imperfection(plate_mode(project.face(first), amplitude=0.024, waves=(1, 2)))
    built = build_fe_model(project, project.generate_mesh(target_size=0.3), load_case="dented")
    assert "mesh_warning" not in solve_linear_static(built=built).info
    project.imperfections.clear()
    assert "mesh_warning" not in solve_linear_static(built=built).info


def test_crossing_beams_on_many_panels_stay_cheap():
    """Panels in as many planes, each with a diagonal: twice as many take about twice as long."""

    def took(panels):
        mesh = Mesh()
        for panel in range(panels):
            turn = 0.01 * panel
            for j in range(13):
                for i in range(13):
                    mesh.nodes[1 + i + 13 * j + 200 * panel] = np.array(
                        [i * np.cos(turn), i * np.sin(turn) + 30.0 * panel, float(j)])
            for j in range(12):
                for i in range(12):
                    a = 1 + i + 13 * j + 200 * panel
                    mesh.quads[1 + i + 12 * j + 200 * panel] = (a, a + 1, a + 14, a + 13)
            mesh.beams[10 ** 6 + panel] = (1 + 200 * panel + 14, 1 + 200 * panel + 14 * 11)
        best = np.inf
        for _ in range(3):
            start = time.perf_counter()
            MeshCheck(mesh)
            best = min(best, time.perf_counter() - start)
        return best

    assert took(320) < 8.0 * took(80)  # 4 when it grows with the mesh, 16 with its square


# ----------------------------------------------------------------------
# Twenty-fifth review.


@pytest.mark.parametrize("kind, told", [("distributing", True), ("rigid", False)])
def test_a_connection_that_only_spreads_a_load_silences_nothing(kind, told):
    from anyfem import solve_linear_static
    from anyfem.model.connections import Connection

    project = strip_project(0.0, bays=3)
    middle = sorted(project.geometry.faces)[1]
    project.load_case("pressed").add_pressure(project.face(middle), 1.0e3)
    bar = sorted(project.beam_edges)[1]
    project.supports[:] = project.supports[-2:] if kind == "rigid" else project.supports
    project.add_connection(Connection(ref=project.edge(bar), kind=kind, name="load"))
    assert ("mesh_warning" in solve_linear_static(project, target_size=0.3, load_case="pressed").info) == told


def test_a_curved_neighbour_does_not_silence_a_flat_bay():
    mesh = plate(8, 24, beams_at=(0, 4, 8))
    flange = [key for key, nodes in mesh.shells.items() if min(mesh.nodes[n][0] for n in nodes) >= 4]
    for point in mesh.nodes.values():
        if point[0] > 4:
            angle = (point[0] - 4) / 8
            point[:] = 4 + 8 * np.sin(angle), point[1], 8 - 8 * np.cos(angle)
    few = MeshCheck(mesh, (), flange).few
    assert set(few) == set(mesh.shells) - set(flange) and set(few.values()) == {(4, 16)}


def test_silent_shells_are_told_by_their_faces():
    from anyfem.solve.build import build_fe_model

    project = strip_project()
    built = build_fe_model(project, project.generate_mesh(target_size=0.3))
    clamped = set(silent_shells(built))  # beside the supports
    first, second = sorted(project.geometry.faces)
    # A face that was taken out of the project after the build is not known any more: silent, as nothing is lost.
    geometry = project.geometry
    left = SimpleNamespace(faces={key: face for key, face in geometry.faces.items() if key != first}, edges=geometry.edges,
                           vertices=geometry.vertices, evaluate_edge_many=geometry.evaluate_edge_many)
    edited = SimpleNamespace(**{**vars(built), "project": SimpleNamespace(geometry=left)})
    assert set(silent_shells(edited)) == clamped | {key for key, face in built.shell_faces.items() if face == first}
    told = coarse_mesh_warning(edited, (built.load_case,))
    assert "down to 2 elements" in told


def test_a_failed_solve_is_not_warned_about():
    from anyfem import solve_linear_static, solve_linear_static_many
    from anyfem.model import Support

    project = strip_project(held=False)
    project.add_support(Support(name="guide", ref=project.edge(sorted(project.beam_edges)[1]), constraints={"ux": 0.0}))
    told: list[str] = []
    solution = solve_linear_static(project, target_size=0.3, constraint_mode="transformation", progress=told.append)
    assert solution.info["convergence_info"]["status"] == "failed" and "mesh_warning" not in solution.info
    batch = solve_linear_static_many(project, target_size=0.3, load_cases=["default"],
                                     constraint_mode="transformation", progress=told.append)
    assert batch.info["status"] == "failed" and "mesh_warning" not in batch.info
    assert not any(text.startswith("warning: The mesh") for text in told)


# ----------------------------------------------------------------------
# Twenty-sixth review.


def test_a_case_whose_name_cannot_be_read_costs_nothing(monkeypatch):
    from anyfem import solve_linear_static_many
    from anyfem.post import mesh_check

    class Awkward:
        def __format__(self, spec):
            raise RuntimeError("no name")

    mesh = plate(4, 24, beams_at=(0, 4))
    pressed = dict.fromkeys(mesh.shells, 1.0)
    cases = [SimpleNamespace(name="calm", pressure_loads={}), SimpleNamespace(name=Awkward(), pressure_loads=pressed)]
    assert coarse_mesh_warning(bare(mesh), cases).startswith("load case number 2: The mesh is too coarse")

    def broken(*args):
        raise RuntimeError("broken")

    monkeypatch.setattr(mesh_check, "coarse_mesh_warning", broken)
    batch = solve_linear_static_many(strip_project(), target_size=0.3, load_cases=["default"])
    assert batch.info["status"] == "converged" and "could not be checked" in batch.info["mesh_warning"]


def test_an_unreadable_pressure_does_not_hide_the_next_one():
    mesh = plate(4, 24, beams_at=(0, 4))
    check = MeshCheck(mesh)
    first, second = list(check.few)[:2]
    assert check.worst({first: "much", second: 1.0}) == second
    with pytest.raises(ValueError):
        check.worst({first: "much"})


@pytest.mark.parametrize("column, line", [(3, True), (4, False)])
def test_a_brace_whose_middle_is_fastened_elsewhere_is_no_line(column, line):
    """Quadratic braces with their ends at column 3 and their middle at the middle of a side of ``column``."""

    mesh = plate(6, 24, nodes=8, beams_at=(0, 6))
    assert across_of(mesh) == {}
    at = {tuple(point[:2].tolist()): key for key, point in mesh.nodes.items()}
    for row in range(24):
        mesh.beams[90000 + row] = (at[3.0, float(row)], at[float(column), row + 0.5], at[3.0, row + 1.0])
    assert counts(across_of(mesh)) == ([(3, 6)] if line else [])


@pytest.mark.parametrize("kind", ["rigid", "spring"])
@pytest.mark.parametrize("dofs, told", [(("ux",), True), (("uy",), True), (("uz",), False), (("ux", "ry"), False), (("rz",), True), (("rx",), False)])
def test_a_rigid_tie_in_the_plane_of_the_plating_silences_nothing(kind, dofs, told):
    from anyfem.model.connections import Connection
    from anyfem.solve.build import build_fe_model

    project = strip_project(0.0, bays=3)
    project.load_case("pressed").add_pressure(project.face(sorted(project.geometry.faces)[1]), 1.0e3)
    project.supports[:] = project.supports[-2:]
    more = {} if kind == "rigid" else {"stiffness": (1.0e6,) * 6}
    project.add_connection(Connection(ref=project.edge(sorted(project.beam_edges)[1]), kind=kind, dofs=dofs, name="tie", **more))
    built = build_fe_model(project, project.generate_mesh(target_size=0.3), load_case="pressed", require_supports=False)
    text = coarse_mesh_warning(built, (built.load_case,))
    assert (text is not None and text.startswith("The mesh is too coarse")) == told


@pytest.mark.parametrize("way, deck, web", [(0, True, False), (1, True, True), (2, False, True)])
def test_a_guide_at_a_joint_silences_only_the_plate_it_holds(way, deck, web):
    """A deck on webs along y, guided in one direction at the middle web."""

    mesh = plate(8, 24, beams_at=(0, 8))
    top = {tuple(point[:2].tolist()): key for key, point in mesh.nodes.items()}
    low = {}
    for level in range(1, 5):
        for j in range(25):
            low[level, j] = 5000 + 100 * level + j
            mesh.nodes[low[level, j]] = np.array([4.0, j, -float(level)])
    low.update({(0, j): top[4.0, float(j)] for j in range(25)})
    webs = []
    for level in range(4):
        for j in range(24):
            webs.append(9000 + 24 * level + j)
            mesh.quads[webs[-1]] = (low[level, j], low[level, j + 1], low[level + 1, j + 1], low[level + 1, j])
    beam_along(mesh, [low[4, j] for j in range(25)])
    built = bare(mesh)
    guide = SimpleNamespace(node_ids=[top[4.0, float(j)] for j in range(25)], dof_constraints={"u" + "xyz"[way]: 0.0})
    built.fe_model.boundary_conditions.append(guide)
    few = MeshCheck(mesh, quiet_nodes(built), silent_shells(built)).few
    assert bool(set(few) - set(webs)) == deck and bool(set(few) & set(webs)) == web


@pytest.mark.parametrize("columns", [16, 17, 33, 34, 60])
@pytest.mark.parametrize("rows, few", [(2, {(2, 4)}), (4, set())])
def test_more_elements_one_way_do_not_hide_too_few_the_other_way(columns, rows, few):
    mesh = plate(columns, rows, beams_at=(0, columns), rows_at=(0, rows))
    for point in mesh.nodes.values():
        point *= (1.0 / columns, 2.0 / rows, 1.0)
    found = across_of(mesh)
    assert set(found.values()) == few and len(found) == (len(mesh.shells) if few else 0)


def test_the_worse_of_the_two_ways_is_told():
    mesh = plate(15, 1, beams_at=(0, 15), rows_at=(0, 1))
    for point in mesh.nodes.values():
        point *= (1.0 / 15, 2.0, 1.0)
    assert set(across_of(mesh).values()) == {(1, 4)}


def test_many_overlapping_planes_stay_cheap():
    """Panels in planes close to each other, each with a diagonal."""

    def took(panels):
        mesh, size = Mesh(), 12
        for panel in range(panels):
            for j in range(size + 1):
                for i in range(size + 1):
                    mesh.nodes[1 + i + 13 * j + 200 * panel] = np.array([float(i), float(j), 0.01 * panel])
            for j in range(size):
                for i in range(size):
                    a = 1 + i + 13 * j + 200 * panel
                    mesh.quads[1 + i + 12 * j + 200 * panel] = (a, a + 1, a + 14, a + 13)
            mesh.beams[10 ** 6 + panel] = (1 + 200 * panel + 14, 1 + 200 * panel + 14 * 11)
        best = np.inf
        for _ in range(3):
            start = time.perf_counter()
            MeshCheck(mesh)
            best = min(best, time.perf_counter() - start)
        return best

    assert took(320) < 8.0 * took(80)  # 4 when it grows with the mesh, 16 with its square


# ----------------------------------------------------------------------
# Twenty-seventh review.


@pytest.mark.parametrize("degrees, told", [(0.25, True), (2.0, True), (5.0, False)])
def test_a_guide_almost_in_the_plane_of_the_plating_silences_nothing(degrees, told):
    from anyfem import solve_linear_static
    from anyfem.model import CoordinateSystem, Support

    project = strip_project()
    angle = np.radians(degrees)
    system = project.add_coordinate_system(CoordinateSystem(
        name="tilted", axis=(-np.sin(angle), 0.0, np.cos(angle)), reference=(np.cos(angle), 0.0, np.sin(angle)))).id
    project.add_support(Support(name="guide", ref=project.edge(sorted(project.beam_edges)[1]), constraints={"ux": 0.0},
                                coordinate_system_id=system))
    assert ("mesh_warning" in solve_linear_static(project, target_size=0.3).info) == told


@pytest.mark.parametrize("opening", [0.5, 5.0])
def test_a_beam_across_one_of_two_skins_that_meet_at_a_seam(opening):
    """Two decks that share an edge and lie over each other, with a small angle between them."""

    lower = plate(16, 24, beams_at=(0, 4, 8, 12, 16))
    mesh, slope = Mesh(), np.tan(np.radians(opening))
    mesh.nodes.update(lower.nodes)
    mesh.quads.update(lower.quads)
    mesh.beams.update(lower.beams)
    mesh.beams.update({key + 20000: tuple(node if lower.nodes[node][1] == 0.0 else node + 20000 for node in nodes)
                       for key, nodes in lower.beams.items()})
    over = {key: key if point[1] == 0.0 else key + 20000 for key, point in lower.nodes.items()}
    for key, point in lower.nodes.items():
        mesh.nodes[over[key]] = point + (0.0, 0.0, slope * point[1])
    for key, nodes in lower.quads.items():
        mesh.quads[key + 20000] = tuple(over[node] for node in nodes)
    before = across_of(mesh)
    at = {tuple(point[:2].tolist()): over[key] for key, point in lower.nodes.items()}
    mesh.beams[90000] = (at[2.0, 3.0], at[14.0, 21.0])
    after = across_of(mesh)
    assert set(before) - set(after) and not {key for key in set(before) - set(after) if key < 20000}


def test_a_cancellation_is_never_told_as_a_failed_check():
    from anyfesolver.control import SolveCancelled

    class Loads(dict):
        def __getitem__(self, key):
            raise SolveCancelled("stop")

    mesh = plate(4, 24, beams_at=(0, 4))
    with pytest.raises(SolveCancelled):
        coarse_mesh_warning(bare(mesh), (SimpleNamespace(name="a", pressure_loads=Loads({key: 1.0 for key in mesh.shells})),))
    beam_along(mesh, [7, 7 + 5 * 6 + 1])  # across the elements: a search that can be cancelled
    asked = []

    def safe_point():
        asked.append(1)
        if len(asked) == 2:
            raise SolveCancelled("stop")

    with pytest.raises(SolveCancelled):
        coarse_mesh_warning(bare(mesh), (SimpleNamespace(name="a", pressure_loads=dict.fromkeys(mesh.shells, 1.0)),), safe_point)


# ----------------------------------------------------------------------
# Twenty-eighth review.


@pytest.mark.parametrize("rows", [48, 49, 120, 200])
def test_more_elements_along_the_longer_span_do_not_hide_the_shorter_one(rows):
    mesh = plate(8, rows, beams_at=(0, 8), rows_at=(0, rows))
    for point in mesh.nodes.values():
        point *= (1.0, 12.0 / rows, 1.0)
    found = across_of(mesh)
    assert set(found.values()) == {(8, 16)}
    # Beyond the cells that are walked, those towards the ends of a very long row stay silent.
    assert len(found) == len(mesh.shells) if rows <= 120 else len(found) > 0.9 * len(mesh.shells)


def test_many_beams_over_each_other_on_one_plate_stay_cheap():
    """A shallow bowl of many facets, with beams across the elements that each have their own plane."""

    def took(size):
        mesh = plate(size, size, height=lambda x, y: 1e-4 * ((x - size / 2) ** 2 + (y - size / 2) ** 2))
        key = lambda i, j: 1 + i + j * (size + 1)
        for number, i in enumerate(range(0, size - 1, 2)):
            for j in range(0, size // 4):
                mesh.beams[10 ** 6 + 1000 * number + j] = (key(i, j), key(size - i, size - j))
        best = np.inf
        for _ in range(2):
            start = time.perf_counter()
            MeshCheck(mesh)
            best = min(best, time.perf_counter() - start)
        return best

    assert took(80) < 32.0 * took(20)  # 16 when it grows with the mesh, 256 with its square


# ----------------------------------------------------------------------
# Twenty-ninth review.


@pytest.mark.parametrize("raised", [False, True])
@pytest.mark.parametrize("fastened", [True, False])
def test_a_stiffener_fastened_at_its_middle_too_is_a_line(raised, fastened):
    """Quadratic beams over six shell sides each, fastened at every third one, or at the ends only."""

    mesh = plate(4, 24)
    for column in (0, 4):
        for row in range(0, 24, 6):
            nodes = [1 + column + 5 * (row + k) for k in (0, 3, 6)]
            if raised:
                for at, node in enumerate(nodes):
                    mesh.nodes[50000 + node] = mesh.nodes[node] - (0, 0, 0.2)
                    if at != 1 or fastened:
                        mesh.couplings[50000 + node] = Coupling(50000 + node, (node,), (1.0,), (0.0, 0.0, -0.2))
                nodes = [50000 + node for node in nodes]
            elif not fastened:
                mesh.nodes[60000 + nodes[1]] = mesh.nodes[nodes[1]].copy()
                nodes[1] += 60000
            mesh.beams[90000 + 100 * column + row] = tuple(nodes)
    assert across_of(mesh) == (dict.fromkeys(mesh.shells, (4, 16)) if fastened else {})


@pytest.mark.parametrize("quadratic", [False, True])
def test_a_straight_beam_beside_a_side_that_is_curved_is_no_line(quadratic):
    mesh = plate(4, 24, nodes=8)
    at = {tuple(point[:2].tolist()): key for key, point in mesh.nodes.items()}
    for column, way in ((0.0, -0.1), (4.0, 0.1)):
        for row in range(24):
            ends = at[column, float(row)], at[column, row + 1.0]
            middle = 90000 + int(column) * 100 + row
            mesh.nodes[middle] = (mesh.nodes[ends[0]] + mesh.nodes[ends[1]]) / 2
            mesh.beams[middle] = (ends[0], middle, ends[1]) if quadratic else ends
            mesh.nodes[at[column, row + 0.5]][0] += way
    assert across_of(mesh) == {}


@pytest.mark.parametrize("slope, told", [(0.02, True), (0.2, False)])
def test_a_guide_across_a_slightly_sloping_deck_silences_nothing(slope, told):
    mesh = plate(4, 24, beams_at=(0, 4), height=lambda x, y: slope * x)
    built = bare(mesh)
    built.fe_model.boundary_conditions.append(SimpleNamespace(node_ids=sorted(mesh.nodes), dof_constraints={"ux": 0.0}))
    assert bool(MeshCheck(mesh, quiet_nodes(built), silent_shells(built)).few) == told


@pytest.mark.parametrize("nodes, silent", [((7,), False), ((7, 8), True)])
def test_a_connection_of_one_node_holds_nothing(nodes, silent):
    from anyfem.model.connections import rigid_equations

    mesh = plate(4, 24, beams_at=(0, 4))
    equations = rigid_equations(nodes, np.array([mesh.nodes[key] for key in nodes]), mesh.nodes[7], ("uz",))
    resolved = SimpleNamespace(connection=SimpleNamespace(tied_by="rigid"), node_ids=nodes, equations=equations)
    assert bool(silent_shells(bare(mesh, connections={"a": resolved}))) == silent


@pytest.mark.parametrize("clamped", [False, True])
def test_a_short_bay_with_one_element_across_is_told_between_clamped_ends(clamped):
    mesh = plate(1, 3, beams_at=(0, 1))
    for point in mesh.nodes.values():
        point *= (0.6, 0.4, 1.0)
    quiet = edge_nodes(mesh, 1, 0.0, 1.2) if clamped else ()
    found = across_of(mesh, quiet)
    assert found == dict.fromkeys((2,) if clamped else (1, 2, 3), (1, 16))  # the clamped edges are at least 0.8 apart


def test_a_flat_plate_with_a_conic_edge_is_flat():
    """Known by its sides: one of them a half ellipse, in the plane of the plate or out of it."""

    from anygeometry.rational_conic_span import RationalConicSpan

    from anyfem.post.mesh_check import _is_flat

    def geometry(rise):
        curves = [RationalConicSpan((0, 1, 0), (1, 0, 0), way, (0, 1)) for way in ((0, 1, 0), (0, 1, rise))]
        sides = {key: SimpleNamespace(curve=curve) for key, curve in enumerate(curves)}
        loop = [SimpleNamespace(edge=key) for key in sides]
        return SimpleNamespace(faces={1: SimpleNamespace(surface=None, loop=loop)}, edges=sides)

    assert _is_flat(geometry(0), 1) and not _is_flat(geometry(1e-3), 1)


def test_the_check_can_be_cancelled_between_its_parts():
    from anyfesolver.control import SolveCancelled

    asked = []

    def safe_point():
        asked.append(1)

    MeshCheck(plate(4, 24, beams_at=(0, 4)), (), (), safe_point)
    assert len(asked) >= 2


# ----------------------------------------------------------------------
# Thirtieth review.


def test_a_diagonal_silences_only_its_own_bay():
    """Stiffeners every 12 cells; a diagonal in the middle bay, from line to line."""

    mesh = plate(36, 48, beams_at=(0, 12, 24, 36))
    before = across_of(mesh)
    at = {tuple(point[:2].tolist()): key for key, point in mesh.nodes.items()}
    mesh.beams[90000] = (at[12.0, 12.0], at[24.0, 36.0])
    after = across_of(mesh)
    assert set(before.values()) == set(after.values()) == {(12, 16)}
    # Silent: the rows it passes in its own bay, and in the bays beside it only the strips at its ends.
    lost = {tuple(np.min([mesh.nodes[n][:2] for n in mesh.shells[key]], axis=0).astype(int)) for key in set(before) - set(after)}
    assert {(x, y) for x in range(12, 24) for y in range(12, 36)} <= lost
    assert not [cell for cell in lost if cell[0] < 12 and cell[1] >= 16 or cell[0] >= 24 and cell[1] < 32]
    assert not [cell for cell in lost if cell[0] < 10 and cell[1] < 9 or cell[0] >= 26 and cell[1] >= 39]


@pytest.mark.parametrize("stations, line", [((0, 4, 8), True), ((0, 3, 6), True), ((0, 3, 8), False)])
def test_every_gap_between_the_fastenings_of_a_stiffener_counts(stations, line):
    mesh = plate(4, 24)
    for column in (0, 4):
        for row in range(0, 24, stations[-1]):
            mesh.beams[90000 + 100 * column + row] = tuple(1 + column + 5 * (row + k) for k in stations)
    assert bool(across_of(mesh)) == line


def test_the_least_is_not_told_as_enough():
    assert "at least 4 are needed, and more where this is the shorter way" in warning_text(1, 4, 1)
    assert "about 16 are needed" in warning_text(5, 16, 1) and "about 6 are needed" in warning_text(5, 6, 1)


def test_a_map_of_zeros_does_not_look_at_the_mesh(monkeypatch):
    from anyfem.post import mesh_check

    mesh = plate(4, 24, beams_at=(0, 4))
    monkeypatch.setattr(mesh_check, "MeshCheck", None)
    assert coarse_mesh_warning(bare(mesh), (SimpleNamespace(name="a", pressure_loads=dict.fromkeys(mesh.shells, 0.0)),)) is None


@pytest.mark.parametrize("ratio, told", [(1.0, True), (1.00001, True), (1.05, True), (1.3, False)])
def test_both_spans_of_a_nearly_square_bay_need_enough(ratio, told):
    """Sixteen elements over the shorter span, eight over the other one."""

    mesh = plate(16, 8, beams_at=(0, 16), rows_at=(0, 8))
    for point in mesh.nodes.values():
        point *= (1.0 / 16, ratio / 8, 1.0)
    assert across_of(mesh) == (dict.fromkeys(mesh.shells, (8, 16)) if told else {})


# ----------------------------------------------------------------------
# Thirty-first review.


@pytest.mark.parametrize("length, told", [(10.0, True), (6.3, True), (5.7, False)])
def test_rows_between_clamped_ends_are_told_where_the_ends_are_known_to_be_further(length, told):
    """Stiffeners 4 m apart; the middle one of three rows, and half a row to each side of it."""

    mesh = plate(4, 3, beams_at=(0, 4))
    for point in mesh.nodes.values():
        point[1] *= length / 3
    found = across_of(mesh, edge_nodes(mesh, 1, 0.0, length))
    assert found == (dict.fromkeys(range(5, 9), (4, 16)) if told else {})


def test_a_deck_bounded_by_straight_curves_on_a_flat_surface_is_flat():
    from anygeometry.nurbs import CurveOnSurface, NurbsCurve, NurbsSurface
    from anyfem.post.mesh_check import _is_flat

    def geometry(rise, move):
        ends = (0.0, 0.0, 1.0, 1.0)
        surface = NurbsSurface(1, 1, ends, ends, (((0, 0, 0), (0, 2, 0)), ((3, 0, 0), (3, 2, rise))))
        around = ((0, 0), (1, 0), (1, 1), (0, 1), (0, 0))
        curves = [CurveOnSurface(surface, NurbsCurve(1, ends, (a, b)), transform=move)
                  for a, b in zip(around, around[1:])]
        sides = {key: SimpleNamespace(curve=curve) for key, curve in enumerate(curves)}
        loop = [SimpleNamespace(edge=key) for key in sides]
        return SimpleNamespace(faces={1: SimpleNamespace(surface=None, loop=loop)}, edges=sides)

    for move in (np.eye(4), [[0, 0, 1, 5], [0, 1, 0, 0], [-1, 0, 0, 2], [0, 0, 0, 1]]):
        assert _is_flat(geometry(0, move), 1) and not _is_flat(geometry(0.01, move), 1)


@pytest.mark.parametrize("at", range(1, 6))
def test_a_cancel_inside_the_look_at_the_mesh_stops_the_solve(at):
    from anyfesolver.control import SolveCancelled

    asked = []

    def safe_point():
        asked.append(1)
        if len(asked) == at:
            raise SolveCancelled("stopped")

    mesh = plate(4, 24, beams_at=(0, 4))
    case = SimpleNamespace(name="a", pressure_loads=dict.fromkeys(mesh.shells, 1.0))
    with pytest.raises(SolveCancelled):
        coarse_mesh_warning(bare(mesh), (case,), safe_point)
    assert len(asked) == at
