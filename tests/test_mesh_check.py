"""The warning about too few elements between supporting lines for local plate stress."""

from __future__ import annotations

import time

import numpy as np
import pytest

from anymesher.mesh import Coupling, Mesh

from anyfem.post.mesh_check import NEEDED, MeshCheck, warning_text

ALL = ("ux", "uy", "uz")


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


def across_of(mesh, supports=(), loaded=None):
    """Element -> (elements across, needed) for the loaded elements with too few."""

    directions = [(nodes, np.eye(3)[["xyz".index(n[1]) for n in names if n[0] == "u"]]) for nodes, names in supports]
    return MeshCheck(mesh, directions).coarse(mesh.shells if loaded is None else loaded)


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


def test_supports_bound_a_plate_only_when_they_hold_it():
    mesh = plate(4, 40)
    ends = edge_nodes(mesh, 0, 0, 4)
    assert counts(across_of(mesh, [(ends, ALL)])) == [(4, 16)]
    assert counts(across_of(mesh, [(ends, ("uz",))])) == [(4, 16)]
    # A symmetry line holds the plate only in its own plane; free edges do not hold it.
    assert across_of(mesh, [(ends, ("ux",))]) == {}
    assert across_of(mesh) == {}


@pytest.mark.parametrize("normal", [(1, 1, 1), (1, -2, 0.5), (0, 1, 1)])
def test_a_clamped_plate_is_found_however_it_is_turned(normal):
    mesh = plate(4, 40)
    ends = edge_nodes(mesh, 0, 0, 4)
    z = np.array(normal, float) / np.linalg.norm(normal)
    x = np.cross(z, (0.3, 0.1, 1.0))
    x /= np.linalg.norm(x)
    turn = np.column_stack((x, np.cross(z, x), z))
    for key in mesh.nodes:
        mesh.nodes[key] = turn @ mesh.nodes[key]
    assert counts(across_of(mesh, [(ends, ALL)])) == [(4, 16)]


def test_reversed_windings_do_not_change_the_answer():
    mesh = plate(8, 40, beams_at=(0, 8))
    for key in list(mesh.quads)[::2]:
        mesh.quads[key] = mesh.quads[key][::-1]
    assert counts(across_of(mesh)) == [(8, 16)]


def test_a_fold_is_a_line_but_one_line_is_no_span():
    fold = lambda x, y: abs(x - 4)
    assert across_of(plate(8, 40, height=fold)) == {}
    folded = plate(8, 40, height=fold, beams_at=(0, 8))
    assert counts(across_of(folded)) == [(4, 16)]


def test_curved_plating_is_left_out():
    curved = plate(8, 40, beams_at=(0, 8), height=lambda x, y: 0.05 * (x - 4) ** 2)
    assert across_of(curved) == {}
    # A cylinder of four facets with 20 degree turns and no beams.
    mesh = plate(4, 40)
    angle = np.radians(20.0)
    radius = 0.5 / np.sin(angle / 2)
    for key, point in list(mesh.nodes.items()):
        theta = (point[0] - 2) * angle
        mesh.nodes[key] = np.array([radius * np.sin(theta), point[1], radius * np.cos(theta)])
    assert across_of(mesh) == {}
    assert across_of(mesh, [(edge_nodes(mesh, 1, 0, 40), ALL)]) == {}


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
    sides = [n for n in edge_nodes(mesh, 0, 0, 2) if mesh.nodes[n][1] <= 40]
    neck = [k for k, v in mesh.quads.items() if max(mesh.nodes[n][1] for n in v) <= 40]
    found = across_of(mesh, [(sides, ALL)], loaded=neck)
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
            for k, (x, y) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
                mesh.nodes[base + k + 1] = np.array([2.0 * i + x, y, 0.0])
            mesh.quads[i + 1] = (base + 1, base + 2, base + 3, base + 4)
        return mesh, [([key for key in mesh.nodes if (key - 1) % 4 in side], ALL) for side in ((0, 1), (2, 3))]

    best = []
    for count in (8000, 128000):
        mesh, supports = separate(count)
        times = []
        for _ in range(3):
            start = time.perf_counter()
            found = across_of(mesh, supports)
            times.append(time.perf_counter() - start)
        assert len(found) == count
        best.append(min(times))
    assert best[1] < 28 * best[0]  # sixteen times the mesh; the square law measured here before gave far more


# ----------------------------------------------------------------------
def strip_project(pressure=1.0e4, *, system=None):
    """A 6 mm deck strip over two stiffened bays, clamped at its ends, as a user builds it."""

    from anyfem import Project, fixed, steel
    from anyfem.model import BeamSection

    project = Project(name="deck")
    project.add_material(steel("S355", 0.006))
    project.add_beam_section(BeamSection(
        name="bar", profile="Flatbar", material="S355", flange_width=0.2, flange_thickness=0.01,
        web_direction=(0.0, 0.0, 1.0)))
    project.add_plate_section("plate", thickness=0.006, material="S355")
    geometry = project.geometry
    low = [geometry.add_point(x, 0.0, 0.0) for x in (0.0, 0.6, 1.2)]
    high = [geometry.add_point(x, 2.4, 0.0) for x in (0.0, 0.6, 1.2)]
    bars = [geometry.add_line(a, b) for a, b in zip(low, high)]
    for bar in bars:
        project.assign_beam(bar, "bar")
        project.add_support(fixed(project.edge(bar)))
    for i in range(2):
        face = geometry.add_face([
            geometry.add_line(low[i], low[i + 1]), bars[i + 1], geometry.add_line(high[i + 1], high[i]), bars[i]])
        project.assign_plate(face, "plate")
        project.load_case().add_pressure(project.face(face), pressure)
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

    from anyfem.post.mesh_check import loaded_shells

    case = SolverLoadCase(name="z")
    case.pressure_loads[7] = zero
    assert loaded_shells(case) == set()


def test_each_case_of_a_batch_tells_only_about_itself_and_it_is_saved():
    from anyfem import solve_linear_static
    from anyfem.io.result_artifact import result_artifact_payload
    from anyfem.solve.run import solve_linear_static_many

    told: list[str] = []
    batch = solve_linear_static_many(strip_project(), target_size=0.3, progress=told.append)
    pressed = batch.case("default").info["mesh_warning"]
    assert "mesh_warning" not in batch.case("point").info
    assert batch.info["mesh_warning"] == pressed and told.count("warning: " + pressed) == 1
    summary = result_artifact_payload(batch).summary
    names = list(batch.case_names)
    assert summary["case_mesh_warnings"][names.index("default")] == pressed
    assert summary["case_mesh_warnings"][names.index("point")] is None
    single = solve_linear_static(strip_project(), target_size=0.3)
    assert result_artifact_payload(single).summary["mesh_warning"] == single.info["mesh_warning"]
    quiet = solve_linear_static(strip_project(), target_size=0.3, load_case="point")
    assert "mesh_warning" not in result_artifact_payload(quiet).summary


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
    assert told.count("warning: " + warnings[1]) == 1

    told.clear()
    with prepare_linear_static_evaluator(strip_project(), target_size=0.3) as evaluator:
        blocks = list(evaluator.iter_batches(["point", "default"], progress=told.append))
    warnings = [warning for block in blocks for warning in block.mesh_warnings]
    assert warnings[0] is None and "down to 2 elements" in warnings[1]
    assert told.count("warning: " + warnings[1]) == 1


def test_supports_given_in_local_coordinates_hold_the_plate():
    from anyfem import Project, steel
    from anyfem.model import CoordinateSystem, Support
    from anyfem import solve_linear_static

    project = Project(name="local")
    project.add_material(steel("S355", 0.006))
    project.add_plate_section("plate", thickness=0.006, material="S355")
    system = project.add_coordinate_system(CoordinateSystem(name="turned", reference=(1.0, 1.0, 0.0)))
    geometry = project.geometry
    points = [geometry.add_point(x, y, 0.0) for x, y in ((0, 0), (1.2, 0), (1.2, 2.4), (0, 2.4))]
    lines = [geometry.add_line(points[i], points[(i + 1) % 4]) for i in range(4)]
    face = geometry.add_face(lines)
    project.assign_plate(face, "plate")
    for line in (lines[1], lines[3]):
        project.add_support(Support(name=f"s{line}", ref=project.edge(line),
                                    constraints=dict.fromkeys(("ux", "uy", "uz", "rx", "ry", "rz"), 0.0),
                                    coordinate_system_id=system.id))
    project.load_case().add_pressure(project.face(face), 1.0e3)
    solution = solve_linear_static(project, target_size=0.3)
    assert "down to 4 elements" in solution.info["mesh_warning"]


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


def _prescribed():
    """A mapped OrcaWave pressure on a coarse, pinned 2 x 1 m plate."""

    pytest.importorskip("anyhydro.orcawave_pressure")
    from test_orcawave_pressure import fixture

    return fixture()


def _prescribed_case(project, name, history, time=0.0):
    from anyfem.model import WetPressure

    case = project.load_case(name)
    case.time = time
    case.wet_pressures.append(WetPressure(history=history, mapping_key="element"))
    return case


def test_a_history_without_preview_ids_solves_and_is_not_noted():
    import json
    from dataclasses import replace

    from anyfem import solve_linear_static

    project, mesh, history = _prescribed()
    binding = json.loads(history.binding_json)
    del binding["preview_element_ids"]
    bare = replace(history, binding_json=json.dumps(binding), content_sha256="")
    _prescribed_case(project, "bare", bare)
    solution = solve_linear_static(project, mesh=mesh, load_case="bare")
    assert np.abs(solution.displacements).max() > 0.0
    assert "mesh_warning" not in solution.info


def test_cancelled_prescribed_pressure_does_not_warn():
    from anyfesolver import LoadCase as SolverLoadCase

    from anyfem.post.mesh_check import CaseWarnings
    from anyfem.solve import build

    project, mesh, history = _prescribed()
    case = _prescribed_case(project, "p", history)

    def assembled(*factors):
        target = SolverLoadCase(name="c")
        for factor in factors:
            build._accumulate_case(project, mesh, case, factor, target)
        return target

    assert "too coarse" in CaseWarnings(project, mesh)(assembled(1.0))
    cancelled = assembled(1.0, -1.0)
    assert not any(np.any(value) for value in cancelled.nodal_loads.values())
    assert CaseWarnings(project, mesh)(cancelled) is None


def test_a_prescribed_series_reads_its_binding_once_for_the_warning(monkeypatch):
    import json
    import sys

    from anyfem.solve.run import solve_linear_static_many

    project, mesh, history = _prescribed()
    names = [_prescribed_case(project, f"t{i}", history, time).name
             for i, time in enumerate((0.0, 0.25, 0.5, 0.75, 1.0))]
    original, reads = json.loads, []

    def counted(text, *args, **kwargs):
        # The load assembly reads the binding itself; only what the warning adds is counted.
        caller = sys._getframe(1).f_code.co_filename
        if text == history.binding_json and caller.endswith(("build.py", "mesh_check.py")):
            reads.append(caller)
        return original(text, *args, **kwargs)

    monkeypatch.setattr(json, "loads", counted)
    batch = solve_linear_static_many(project, mesh=mesh, load_cases=names)
    assert all("too coarse" in shape.info["mesh_warning"] for shape in batch.shapes)
    assert len(reads) == 1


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


@pytest.mark.parametrize("sides", [4, 6])
def test_tubes_with_one_element_per_side_are_folded(sides):
    mesh = _faceted(360.0 / sides, sides, closed=True)
    assert counts(across_of(mesh)) == [(1, 16)]


def test_a_single_45_degree_knuckle_carries_but_a_faceted_cylinder_does_not():
    mesh = _faceted(45.0, 4)
    assert across_of(mesh) == {}
    knuckle = plate(8, 40, beams_at=(0, 8), height=lambda x, y: max(0.0, x - 4))
    assert [across for across, _ in counts(across_of(knuckle))] == [4]


def _held_along(mesh, nodes, direction):
    direction = np.array(direction, float)
    return MeshCheck(mesh, [(nodes, direction[None] / np.linalg.norm(direction))]).coarse(mesh.shells)


def test_a_support_at_an_angle_does_not_carry():
    mesh = plate(4, 40)
    ends = edge_nodes(mesh, 0, 0, 4)
    assert _held_along(mesh, ends, (1.0, 0.0, 1.0)) == {}
    assert counts(_held_along(mesh, ends, (0.1, 0.0, 1.0))) == [(4, 16)]


@pytest.mark.parametrize("nodes", [8, 6])
def test_a_quadratic_edge_needs_its_middle_node_held(nodes):
    mesh = plate(4, 40, nodes=nodes)
    ends = edge_nodes(mesh, 0, 0, 4)
    corners = [key for key in ends if mesh.nodes[key][1] % 1.0 == 0.0]
    assert counts(across_of(mesh, [(ends, ALL)])) == [(4, NEEDED[nodes])]
    assert across_of(mesh, [(corners, ALL)]) == {}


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
        assert "down to 2 elements" in warning and told.count("warning: " + warning) == 1
    else:
        assert warning is None


# ----------------------------------------------------------------------
# Third review: only flat, regular plating between clear lines.


def _along_the_plate(mesh, target):
    """A force in the plane at every node, as a surface traction gives."""

    from anyfem.solve import build

    for node in mesh.nodes:
        build._add_nodal(target, node, (1.0, 0.0, 0.0), (0.0, 0.0, 0.0))


@pytest.mark.parametrize("factors, pressed", [
    ((1.0, -1.0), False), ((0.1, 0.2, -0.3), False), ((1.0, -0.5), True)])
def test_a_traction_does_not_revive_a_cancelled_prescribed_pressure(factors, pressed):
    from anyfesolver import LoadCase as SolverLoadCase

    from anyfem.post.mesh_check import CaseWarnings
    from anyfem.solve import build

    project, mesh, history = _prescribed()
    case = _prescribed_case(project, "p", history)
    target = SolverLoadCase(name="c")
    for factor in factors:
        build._accumulate_case(project, mesh, case, factor, target)
    _along_the_plate(mesh, target)
    assert (CaseWarnings(project, mesh)(target) is not None) == pressed


def test_the_same_history_at_two_times_does_not_cancel():
    from anyfesolver import LoadCase as SolverLoadCase

    from anyfem.post.mesh_check import CaseWarnings
    from anyfem.solve import build

    project, mesh, history = _prescribed()
    target = SolverLoadCase(name="c")
    for factor, time_ in ((1.0, 0.0), (-1.0, 0.25)):
        build._accumulate_case(project, mesh, _prescribed_case(project, f"t{time_}", history, time_), factor, target)
    assert "too coarse" in CaseWarnings(project, mesh)(target)


def test_noting_a_pressure_never_raises():
    from types import SimpleNamespace

    from anyfem.post.mesh_check import loaded_shells
    from anyfem.solve import build

    class Target(SimpleNamespace):  # notes are held beside a load case, which can be weakly referenced
        pass

    target = Target(pressure_loads={})
    build._note_pressure(target, lambda: (("not json", "id", 0.0), 1.0))
    build._note_pressure(target, lambda: (("[1, 2]", "id", 0.0), 1.0))
    build._note_pressure(target, lambda: 1 / 0)
    build._note_pressure(target, lambda: ([], 1.0))
    assert loaded_shells(target) == set()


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
    assert across_of(mesh, [((2, 4), ALL)]) == {}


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
    mesh = plate(4, 4)
    for point in mesh.nodes.values():
        point[2] = 0.5 * (-1) ** int(point[0] + point[1])
    assert across_of(mesh, [(edge_nodes(mesh, 0, 0, 4), ALL)]) == {}


def test_quadratic_shells_that_bulge_are_not_flat_plating():
    mesh = plate(4, 40, nodes=8, beams_at=(0, 1, 2, 3, 4))
    assert counts(across_of(mesh)) == [(1, 6)]
    for point in mesh.nodes.values():
        point[2] = 0.1 * (point[0] % 1.0 > 0.25)
    assert across_of(mesh) == {}


def test_a_quadratic_side_needs_every_middle_node_on_it_held():
    mesh = Mesh()
    where = {1: (0, 0), 2: (1, 0), 3: (1, 1), 4: (0, 1), 5: (.5, 0), 6: (1, .5), 7: (.5, 1), 8: (0, .5),
             11: (-1, 0), 12: (-1, 1), 13: (-.5, 0), 14: (0, .5), 15: (-.5, .5), 16: (-1, .5), 17: (-.5, 1)}
    for key, (x, y) in where.items():
        mesh.nodes[key] = np.array([x, y, 0.0])
    mesh.quads[1] = (1, 2, 3, 4, 5, 6, 7, 8)
    mesh.tris[2] = (11, 1, 4, 13, 14, 15)
    mesh.tris[3] = (11, 4, 12, 15, 17, 16)
    left, right = [1, 4, 14], [2, 3, 6]
    assert across_of(mesh, [(left, ALL), (right, ALL)], loaded=[1]) == {}
    assert across_of(mesh, [(left + [8], ALL), (right, ALL)], loaded=[1]) == {1: (1, 6)}


def test_a_distorted_interior_does_not_make_the_longer_span_decide():
    mesh = plate(5, 3)
    for point in mesh.nodes.values():
        inside = 0 < point[0] < 5 and 0 < point[1] < 3
        point[1] = point[1] * 5.2 / 3 + (0.65 * (-1) ** int(point[0]) if inside else 0.0)
    rim = edge_nodes(mesh, 0, 0, 5) + edge_nodes(mesh, 1, 0, 5.2)
    assert set(across_of(mesh, [(rim, ALL)]).values()) <= {(5, 16)}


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


def test_many_supports_in_local_coordinates_are_read_quickly():
    mesh = plate(200, 160)
    turn = np.linalg.qr(np.array([[1.0, 2, 3], [0, 1, 4], [5, 6, 1]]))[0]
    supports = [([node], turn) for node in list(mesh.nodes)[:32000]]
    MeshCheck(plate(2, 2), supports[:2])
    bare, full = [], []
    for given, times in (((), bare), (supports, full)) * 3:
        start = time.perf_counter()
        MeshCheck(mesh, given)
        times.append(time.perf_counter() - start)
    assert min(full) - min(bare) < 0.5  # 0.15 s measured, 2.9 s with a search per node


@pytest.mark.parametrize("kind", ["cartesian", "cylindrical"])
def test_support_frames_are_the_same_all_at_once(kind):
    from anyfem.model import CoordinateSystem

    system = CoordinateSystem(name="c", kind=kind, origin=(1.0, 2.0, 3.0), axis=(0.0, 1.0, 1.0),
                              reference=(1.0, 0.0, 0.0))
    points = np.random.default_rng(1).normal(size=(50, 3))
    points[0] = (1.0, 2.0, 3.0)  # on the axis: the reference decides
    assert np.allclose(system.bases_at(points), [system.basis_at(point) for point in points], atol=1e-14)
    points = np.random.default_rng(2).normal(size=(32000, 3))
    start = time.perf_counter()
    system.bases_at(points)
    assert time.perf_counter() - start < 0.2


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
        without.setattr(response, "loaded_shells", lambda *args, **kwargs: set())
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


@pytest.mark.parametrize("factors, pressed", [((1.0, -1.0), False), ((0.1, -0.1), False), ((1.0, -0.5), True)])
def test_equal_prescribed_pressures_of_different_histories_cancel(factors, pressed):
    from anyfesolver import LoadCase as SolverLoadCase

    from anyfem.application.orcawave_pressure import prepare_prescribed_pressure
    from anyfem.post.mesh_check import CaseWarnings
    from anyfem.solve import build

    project, mesh, history = _prescribed()
    other = _other_window(project, mesh, history)
    assert other.content_sha256 != history.content_sha256
    target = SolverLoadCase(name="c")
    for factor, made in zip(factors, (history, other)):
        build._accumulate_case(project, mesh, _prescribed_case(project, f"h{made.content_sha256[:6]}", made, 0.5),
                               factor, target)
    if not pressed:
        assert not any(np.any(value) for value in target.nodal_loads.values())
    assert (CaseWarnings(project, mesh)(target) is not None) == pressed


def _other_window(project, mesh, history):
    """The same pressure as ``history``, sampled over another set of times."""

    import json

    from anyhydro.orcawave_pressure import ImportedPressureBank
    from anyloads.orcawave_spectrum import regular_realization

    from anyfem.application.orcawave_pressure import prepare_prescribed_pressure

    bank = ImportedPressureBank.from_dict(json.loads(history.source_payload_json))
    return prepare_prescribed_pressure(
        project, mesh, bank, regular_realization(bank, omega=1.0, height=2.0, phase=0.0),
        times=(0.0, 0.25, 0.5, 1.0), surfaces=tuple(s.id for s in project.wet_surfaces), source_to_project=np.eye(4),
        limits=dict(gap_m=1e-8, max_angle=0.01, coverage_tolerance=1e-6, convergence_tolerance=1e-5),
        force_relative_limit=1e-6, moment_relative_limit=1e-6, force_absolute_limit=1e-8, moment_absolute_limit=1e-8)


@pytest.mark.parametrize("long", [4.0001, 4.04, 4.079])
def test_the_shorter_span_decides_although_the_other_is_nearly_as_long(long):
    mesh = plate(4, 8)
    for point in mesh.nodes.values():
        point[1] *= long / 8.0
    rim = edge_nodes(mesh, 0, 0, 4) + edge_nodes(mesh, 1, 0, long)
    assert counts(across_of(mesh, [(rim, ALL)])) == [(4, 16)]


def test_support_frames_all_at_once_are_the_same_bit_for_bit():
    from anyfem.model import CoordinateSystem

    rng = np.random.default_rng(3)
    frames = [((0.0, 0.0, 0.0), (1.0, 2.0, 3.0), (1.0, 0.0, 0.0))]
    frames += [tuple(rng.normal(size=(3, 3))) for _ in range(20)]
    for origin, axis, reference in frames:
        system = CoordinateSystem(name="c", kind="cylindrical", origin=origin, axis=axis, reference=reference)
        along = system.origin + np.outer((0.0, 1.0, 4096.0, -4096.0, 1.0e6), system.axis)
        near = system.origin + 10.0 ** rng.uniform(-13, -11, (100, 1)) * rng.normal(size=(100, 3))
        points = np.concatenate((system.axis[None] * 4096.0, along, near, rng.normal(size=(200, 3)) * 100.0))
        made = system.bases_at(points)
        for point, basis in zip(points, made):
            assert np.array_equal(basis, system.basis_at(point)), point


def test_the_live_report_warns_for_the_displayed_case(monkeypatch):
    from types import SimpleNamespace

    from anyfem import solve_linear_static_many
    from anyfem.ui import result_export

    project = strip_project()
    project.load_case("unloaded")
    solution = solve_linear_static_many(project, target_size=0.3, load_cases=("unloaded", "default"))
    rendered = []
    monkeypatch.setattr(result_export, "_request_text_export",
                        lambda app, path, dataset, source, render: rendered.append(render()))
    for index in (0, 1):
        app = SimpleNamespace(project=project, session=None, shape_index=index,
                              current_shape=lambda: solution.shapes[app.shape_index])
        result_export.request_report_export(app, "r.md", None, None, solution, make_context=None, html_error="")
    assert "too coarse" not in rendered[0]
    assert "- warning for static: default: " + solution.shapes[1].info["mesh_warning"] in rendered[1]


def test_repeated_cases_on_the_same_elements_are_answered_quickly():
    from types import SimpleNamespace

    from anyfem.post.mesh_check import CaseWarnings

    mesh = plate(200, 160, rows_at=(0, 8, 16, 24))
    check = CaseWarnings(None, mesh)
    check._check = MeshCheck(mesh)
    loaded = set(mesh.shells)
    first = check.elements(loaded)
    assert "down to 8 elements" in first
    copies = [set(loaded) for _ in range(5)]
    start = time.perf_counter()
    for i in range(500):
        assert check.elements(copies[i % 5]) == first
    assert time.perf_counter() - start < 0.5
    assert check.elements(loaded - set(range(1, 200 * 24 + 1))) is None
    # A series of load cases: the same elements under other values.
    cases = [SimpleNamespace(pressure_loads={key: 1.0 + i for key in mesh.shells}) for i in range(5)]
    assert check(cases[0]) == first
    start = time.perf_counter()
    for i in range(500):
        assert check(cases[i % 5]) == first
    assert time.perf_counter() - start < 1.0
    dry = SimpleNamespace(pressure_loads={key: 0.0 for key in mesh.shells})
    assert check(dry) is None and check(cases[0]) == first


# ----------------------------------------------------------------------
# Fourth review.


def test_supports_at_points_are_no_supporting_line():
    from anyfem import Project, fixed, solve_linear_static, steel

    def solve(corners, edges=()):
        project = Project(name="corners")
        project.add_material(steel("S355", 0.006))
        project.add_plate_section("plate", thickness=0.006, material="S355")
        geometry = project.geometry
        points = [geometry.add_point(x, y, 0.0) for x, y in ((0, 0), (1, 0), (1, 4), (0, 4))]
        lines = [geometry.add_line(points[i], points[(i + 1) % 4]) for i in range(4)]
        face = geometry.add_face(lines)
        project.assign_plate(face, "plate")
        if corners:
            for point in points:
                project.add_support(fixed(project.point(point)))
        for index in edges:
            project.add_support(fixed(project.edge(lines[index])))
        project.load_case().add_pressure(project.face(face), 1.0e3)
        return solve_linear_static(project, target_size=1.0).info.get("mesh_warning")

    assert solve(True) is None
    assert "down to 4 elements" in solve(False, (0, 2))
    assert solve(True, (0, 2)) == solve(False, (0, 2))


def test_a_prepared_case_given_twice_warns_twice():
    from anyfesolver import PatternCase, StaticCase

    from anyfem.solve import build, prepare_linear_static_response_evaluator

    project, mesh, history = _prescribed()
    case = _prescribed_case(project, "p", history)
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
        assert CaseWarnings(project, mesh)(left) is None
        more = assembled((*factors, 1e-3), within)
        assert "down to 2 elements" in CaseWarnings(project, mesh)(more)


def test_the_live_report_names_the_case_it_warns_about():
    from anyfem import solve_linear_static_many
    from anyfem.post.report import report_markdown

    project = strip_project()
    project.load_case("unloaded")
    solution = solve_linear_static_many(project, target_size=0.3, load_cases=("unloaded", "default"))
    text = report_markdown(solution, displayed=solution.shapes[1])
    assert "- warning for static: default: The mesh is too coarse" in text


# ----------------------------------------------------------------------
# Fifth review.


def test_separate_supports_do_not_join_into_a_line():
    """Four clamped posts under the corners of a plate, with and without two clamped edges."""
    from anyfem import Project, fixed, solve_linear_static, steel
    from anyfem.model import BeamSection

    def solve(edges=()):
        project = Project(name="posts")
        project.add_material(steel("S355", 0.006))
        project.add_plate_section("plate", thickness=0.006, material="S355")
        project.add_beam_section(BeamSection(
            name="post", profile="Flatbar", material="S355", flange_width=0.05, flange_thickness=0.05,
            web_direction=(1.0, 0.0, 0.0)))
        geometry = project.geometry
        at = ((0, 0), (1, 0), (1, 4), (0, 4))
        points = [geometry.add_point(x, y, 0.0) for x, y in at]
        lines = [geometry.add_line(points[i], points[(i + 1) % 4]) for i in range(4)]
        face = geometry.add_face(lines)
        project.assign_plate(face, "plate")
        for point, (x, y) in zip(points, at):
            post = geometry.add_line(geometry.add_point(x, y, -0.5), point)
            project.assign_beam(post, "post")
            project.add_support(fixed(project.edge(post)))
        for index in edges:
            project.add_support(fixed(project.edge(lines[index])))
        project.load_case().add_pressure(project.face(face), 1.0e3)
        return solve_linear_static(project, target_size=1.0).info.get("mesh_warning")

    assert solve() is None
    assert "down to 4 elements" in solve((0, 2))


def test_a_support_carries_only_between_its_own_nodes():
    mesh = plate(4, 40)
    low, high = edge_nodes(mesh, 0, 0), edge_nodes(mesh, 0, 4)
    assert counts(across_of(mesh, [(low, ALL), (high, ALL)])) == [(4, 16)]
    assert across_of(mesh, [([key], ALL) for key in low + high]) == {}
    # In a frame that differs per node.
    turned = [np.tile(np.eye(3), (len(nodes), 1, 1)) for nodes in (low, high)]
    assert counts(MeshCheck(mesh, list(zip((low, high), turned))).coarse(mesh.shells)) == [(4, 16)]


def test_the_live_report_warns_for_the_case_of_its_tables_and_the_displayed_one():
    from anyfem import solve_linear_static_many
    from anyfem.post.report import report_markdown

    project = strip_project()
    project.load_case("unloaded")
    solution = solve_linear_static_many(project, target_size=0.3, load_cases=("default", "unloaded"))
    for displayed in (None, *solution.shapes):
        assert report_markdown(solution, displayed=displayed).count("- warning for static: default: The mesh") == 1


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
    assert "down to 2 elements" in CaseWarnings(project, mesh)(target)


def test_a_closed_evaluator_keeps_no_pressed_elements():
    from anyfem.solve import PatternLoadRequest, prepare_linear_static_response_evaluator

    with prepare_linear_static_response_evaluator(
            strip_project(), target_size=0.3, patterns={"p": "default"}) as evaluator:
        block, = evaluator.iter_batches([PatternLoadRequest("a", {"p": 1.0})])
        assert block.mesh_warnings[0] and evaluator._pressed
    assert not evaluator._pressed and evaluator._last_pattern_warning is None


@pytest.mark.parametrize("nodes", [3, 4, 6, 8])
def test_plating_that_a_support_holds_all_over_does_not_bend(nodes):
    mesh = plate(4, 20, nodes=nodes, beams_at=(0, 4))
    assert set(across_of(mesh).values()) == {(4, NEEDED[nodes])}
    half = [key for key, point in mesh.nodes.items() if point[0] <= 2.0 + 1e-9]
    found = across_of(mesh, [(half, ("uz",))])
    assert set(found) == set(left_of(mesh, 5.0)) - set(left_of(mesh, 2.0))
    assert set(found.values()) == {(2, NEEDED[nodes])}
    # Two lines that are held do hold a plate of one element between them, which bends.
    narrow = plate(1, 20, nodes=nodes)
    assert set(across_of(narrow, [(edge_nodes(narrow, 0, x), ALL) for x in (0, 1)]).values()) == {(1, NEEDED[nodes])}


def test_a_fixed_plate_face_does_not_warn():
    from anyfem import fixed, solve_linear_static

    project = strip_project(0.0)
    first, second = sorted(project.geometry.faces)
    project.add_support(fixed(project.face(first)))
    project.load_case("held").add_pressure(project.face(first), 1.0e3)
    project.load_case("free").add_pressure(project.face(second), 1.0e3)
    told = {name: solve_linear_static(project, target_size=0.3, load_case=name).info.get("mesh_warning")
            for name in ("held", "free")}
    assert told["held"] is None
    assert "down to 2 elements" in told["free"]


@pytest.mark.parametrize("change", ["support", "region", "system"])
def test_every_route_checks_a_built_model_with_the_supports_it_was_built_with(change):
    """Whatever is edited in the project after the build, the solver keeps the supports it has."""
    from dataclasses import replace

    from anyfem import fixed, solve_linear_static, solve_linear_static_many
    from anyfem.model import CoordinateSystem
    from anyfem.model.regions import ManualRegion, Region, RegionRef
    from anyfem.solve import (PatternLoadRequest, iter_linear_static_batches, prepare_linear_static_evaluator,
                              prepare_linear_static_response_evaluator)
    from anyfem.solve.build import build_fe_model

    def told(whole, change=None):
        """Per route the warning of a deck whose first bay is held all over, or only along its edges."""
        project = strip_project(0.0)
        first, second = sorted(project.geometry.faces)
        system = project.add_coordinate_system(CoordinateSystem(name="turned", reference=(1.0, 1.0, 0.0)))
        region = None
        if whole:
            region = project.regions.add(Region("held", "geometry", "face", ManualRegion((project.face(first),))))
            project.add_support(replace(fixed(project.face(first)), region=RegionRef(region.id), coordinate_system_id=system.id,
                                        constraints={"uz": 0.0}))
        project.load_case("held").add_pressure(project.face(first), 1.0e3)
        built = build_fe_model(project, project.generate_mesh(target_size=0.3), load_case="held")
        if change == "support":
            project.supports.clear()
        elif change == "region":
            project.regions.replace(replace(region, definition=ManualRegion((project.face(second),))))
        elif change == "system":
            project.coordinate_systems[system.id] = replace(system, axis=(1.0, 0.0, 0.0), reference=(0.0, 1.0, 0.0))
        options = dict(built=built)
        found = [solve_linear_static(project, load_case="held", **options).info.get("mesh_warning"),
                 solve_linear_static_many(project, load_cases=("held",), **options).shapes[0].info.get("mesh_warning")]
        found += [block.mesh_warnings[0] for block in iter_linear_static_batches(project, load_cases=("held",), **options)]
        with prepare_linear_static_evaluator(project, **options) as evaluator:
            found += [block.mesh_warnings[0] for block in evaluator.iter_batches(["held"])]
        with prepare_linear_static_response_evaluator(project, patterns={"p": "held"}, **options) as evaluator:
            found += [block.mesh_warnings[0] for block in evaluator.iter_batches([PatternLoadRequest("a", {"p": 1.0})])]
        assert len(found) == 5
        return found

    assert told(True) == told(True, change) == [None] * 5
    if change == "support":
        assert all("down to 2 elements" in text for text in told(False, change))
