"""The warning about too few elements between stiffeners for local plate stress."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from anymesher.mesh import Coupling, Mesh

from anyfem.post.mesh_check import NEEDED, coarse_mesh_warning, coarse_pressure_fields

CLAMP = dict.fromkeys(("ux", "uy", "uz", "rx", "ry", "rz"), 0.0)


def plate(nx, ny, *, nodes=4, beams_at=(), offset=False, height=lambda x, y: 0.0, triangles=False):
    """A plate of ``nx`` x ``ny`` squares, with beams along x = the given rows."""

    mesh = Mesh()
    step = 2 if nodes in (6, 8) else 1
    key = lambda i, j: 1 + i + j * (step * nx + 1)
    for j in range(step * ny + 1):
        for i in range(step * nx + 1):
            mesh.nodes[key(i, j)] = np.array([i / step, j / step, height(i / step, j / step)])
    number = 0
    for j in range(0, step * ny, step):
        for i in range(0, step * nx, step):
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
    for row in beams_at:
        line = [key(step * row, j) for j in range(step * ny + 1)]
        if offset:
            moved = [node + 100000 for node in line]
            for node, below in zip(moved, line):
                mesh.nodes[node] = mesh.nodes[below] - (0, 0, 0.2)
                mesh.couplings[node] = Coupling(node, (below,), (1.0,), (0.0, 0.0, -0.2))
            line = moved
        for j in range(0, len(line) - step, step):
            number += 1
            mesh.beams[number] = tuple(line[j:j + step + 1])
    return mesh


def pressure(mesh, value=1.0):
    return [dict.fromkeys(mesh.shells, value)]


@pytest.mark.parametrize("offset", [False, True])
@pytest.mark.parametrize("nodes", [4, 8, 6])
def test_the_limit_is_where_it_was_measured(nodes, offset):
    enough = NEEDED[nodes]
    for across in (1, 2, enough - 2, enough):
        mesh = plate(2 * across, 3 * enough, nodes=nodes, beams_at=(0, across, 2 * across), offset=offset)
        found = coarse_pressure_fields(mesh, pressure(mesh))
        if across == enough:
            assert found == []
            continue
        assert [(field.across, field.needed, field.nodes_per_element) for field in found] == [(across, enough, nodes)] * 2
        assert sorted(key for field in found for key in field.elements) == sorted(mesh.shells)


def test_triangles_count_rows_and_not_elements():
    mesh = plate(8, 40, beams_at=(0, 8), triangles=True)
    assert [field.across for field in coarse_pressure_fields(mesh, pressure(mesh))] == [8]


def test_only_plates_under_pressure_are_reported():
    mesh = plate(8, 40, beams_at=(0, 4, 8))
    assert coarse_pressure_fields(mesh, []) == []
    assert coarse_pressure_fields(mesh, pressure(mesh, 0.0)) == []
    left = [key for key, nodes in mesh.quads.items() if max(mesh.nodes[n][0] for n in nodes) <= 4]
    found = coarse_pressure_fields(mesh, [{}, {left[0]: 5.0}])
    assert [set(field.elements) for field in found] == [set(left)]


def test_supports_bound_a_plate_only_when_they_hold_it():
    mesh = plate(4, 40)
    ends = [key for key, point in mesh.nodes.items() if point[0] in (0, 4)]
    held = lambda **names: [SimpleNamespace(node_ids=ends, dof_constraints=names)]
    assert len(coarse_pressure_fields(mesh, pressure(mesh), held(**CLAMP))) == 1
    assert len(coarse_pressure_fields(mesh, pressure(mesh), held(uz=0.0))) == 1
    # A symmetry line holds the plate only in its own plane; free edges do not hold it.
    assert coarse_pressure_fields(mesh, pressure(mesh), held(ux=0.0, ry=0.0)) == []
    assert coarse_pressure_fields(mesh, pressure(mesh)) == []


def test_a_fold_bounds_a_field_and_curved_plating_is_left_out():
    folded = plate(8, 40, height=lambda x, y: abs(x - 4))
    assert [field.across for field in coarse_pressure_fields(folded, pressure(folded))] == [8, 8]
    curved = plate(8, 40, beams_at=(0, 8), height=lambda x, y: 0.05 * (x - 4) ** 2)
    assert coarse_pressure_fields(curved, pressure(curved)) == []


def test_the_sentence_names_the_worst_field_and_what_is_needed():
    mesh = plate(6, 40, beams_at=(0, 4, 6))
    text = coarse_mesh_warning(mesh, pressure(mesh))
    assert "2 plate fields under pressure with as few as 2 elements between stiffeners" in text
    assert "about 16 4-node elements" in text
    fine = plate(16, 40, beams_at=(0, 16))
    assert coarse_mesh_warning(fine, pressure(fine)) is None


def strip_project():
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
        project.load_case().add_pressure(project.face(face), 1.0e4)
    return project


def test_a_solve_warns_and_keeps_its_numbers(monkeypatch):
    from anyfem import solve_linear_static
    from anyfem.post import mesh_check
    from anyfem.solve.run import solve_linear_static_many

    told: list[str] = []
    solution = solve_linear_static(strip_project(), target_size=0.3, progress=told.append)
    warning = solution.info["mesh_warning"]
    assert "2 plate fields under pressure with as few as 2 elements" in warning
    assert told.count("warning: " + warning) == 1
    batch = solve_linear_static_many(strip_project(), target_size=0.3)
    assert batch.info["mesh_warning"] == batch.shapes[0].info["mesh_warning"] == warning

    monkeypatch.setattr(mesh_check, "coarse_mesh_warning", lambda *args: None)
    silent = solve_linear_static(strip_project(), target_size=0.3)
    assert "mesh_warning" not in silent.info
    assert np.array_equal(silent.displacements, solution.displacements)


def test_a_failed_check_is_told_and_does_not_cost_the_solution(monkeypatch):
    from anyfem import solve_linear_static
    from anyfem.post import mesh_check

    def broken(*args):
        raise KeyError("lost")

    monkeypatch.setattr(mesh_check, "coarse_mesh_warning", broken)
    solution = solve_linear_static(strip_project(), target_size=0.3)
    assert "could not be checked" in solution.info["mesh_warning"]
    assert np.abs(solution.displacements).max() > 0.0
