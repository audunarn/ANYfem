"""Reactions through ANYfem, for the ways it makes supports and couplings.

``compute_reactions`` holds the residuals at fixed and dependent DOFs: the whole
force of a clamp in any coordinate system. ``total_support_reactions`` of the
solver's constraint-force diagnostics adds the coupling forces that end on a
support. The solver gives it only for models without constraint equations, that
is without rotated supports and connections, and says so otherwise.
"""
import numpy as np
import pytest

import anyfesolver
from anyfesolver import RecoveryConfig, compute_constraint_force_diagnostics
from anyfesolver.assembly import compute_reactions
from anyfem import Project, iter_linear_static_batches, solve_linear_static, steel
from anyfem.model import BeamSection, CoordinateSystem, Support

_FORCE = np.array([20., -100., 50.])


def _plate(angle=None, *, stiffened=False, held=("ux", "uy", "uz", "rx", "ry", "rz")):
    """A 1 m plate held at two corners (or clamped along x = 0 with a stiffener) and loaded at a third."""
    project = Project("supports")
    project.add_material(steel("S355", .01))
    project.add_plate_section("plate", thickness=.01, material="S355")
    geometry = project.geometry
    points = geometry.add_points(((0., 0., 0.), (1., 0., 0.), (1., 1., 0.), (0., 1., 0.)))
    face = geometry.add_face(geometry.add_polyline(points, close=True))
    project.assign_plate(face, "plate")
    if stiffened:
        project.add_beam_section(BeamSection(name="bar", profile="Flatbar", material="S355",
                                             flange_width=.01, flange_thickness=.1,
                                             web_direction=(0., 0., 1.), offset_mode="automatic"))
        edge = next(edge for edge in geometry.edges
                    if {geometry.edges[edge].start, geometry.edges[edge].end} == {points[0], points[1]})
        project.assign_beam(edge, "bar")
    options = {}
    if angle is not None:
        a = np.radians(angle)
        system = project.add_coordinate_system(
            CoordinateSystem("rotated", reference=np.array([np.cos(a), np.sin(a), 0.])))
        options = {"coordinate_system_id": system.id}
    for i in (0, 3):
        project.add_support(Support(f"s{i}", project.point(points[i]), {name: 0. for name in held},
                                    # The solver refuses a rotated support on a stiffener's coupled end point.
                                    **({} if stiffened and i == 0 else options)))
    project.load_case().add_point_load(project.point(points[1]), tuple(_FORCE))
    return project, project.generate_mesh(.5), points


def _assert_balances(model, forces, load_node):
    where = {node: np.array([item.x, item.y, item.z]) for node, item in model.mesh.nodes.items()}
    force = sum(value[:3] for value in forces.values())
    moment = sum(value[3:]+np.cross(where[node], value[:3]) for node, value in forces.items())
    np.testing.assert_allclose(force, -_FORCE, rtol=0, atol=1.e-6)
    np.testing.assert_allclose(moment, -np.cross(where[load_node], _FORCE), rtol=0, atol=1.e-6)


def _assert_unavailable(forces):
    assert forces["total_support_reactions"] == {}
    assert "constraint equation" in forces["total_support_reactions_unavailable"]


def _batch(project, mesh, **recovery):
    return next(iter(iter_linear_static_batches(
        project, mesh=mesh, recovery_config=RecoveryConfig(include_reactions=True, **recovery))))


def test_the_solver_recovers_reactions_of_rotated_supports():
    assert tuple(map(int, anyfesolver.__version__.split(".")[:3])) >= (0, 5, 1)


@pytest.mark.parametrize("angle", [None, 0., 30., 45., 90.])
def test_clamps_in_any_coordinate_system_have_the_same_reactions(angle):
    project, mesh, points = _plate(angle)
    reference_project, reference_mesh, _ = _plate()
    single = solve_linear_static(project, mesh=mesh)
    made = compute_reactions(single.built.fe_model, single.displacements, single.built.load_case)
    expected = _batch(reference_project, reference_mesh).case_results[0]["constraint_forces"]["total_support_reactions"]
    assert set(expected) == {mesh.node_of_vertex[points[i]] for i in (0, 3)}
    size = max(np.abs(value).max() for value in expected.values())
    assert {node for node, value in made.items() if np.abs(value).max() > 1.e-6*size} == set(expected)
    _assert_balances(single.built.fe_model, made, mesh.node_of_vertex[points[1]])
    for node in expected:
        np.testing.assert_allclose(made[node], expected[node], rtol=0, atol=1.e-6)


@pytest.mark.parametrize("angle", [30., 45., 90.])
def test_support_totals_of_rotated_supports_are_said_to_be_unavailable(angle):
    project, mesh, _points = _plate(angle)
    _assert_unavailable(_batch(project, mesh).case_results[0]["constraint_forces"])
    single = solve_linear_static(project, mesh=mesh)
    _assert_unavailable(compute_constraint_force_diagnostics(
        single.built.fe_model, single.displacements, single.built.load_case))


@pytest.mark.parametrize("angle", [None, 30.])
def test_a_stiffener_coupling_that_ends_on_a_support_is_included(angle):
    project, mesh, points = _plate(angle, stiffened=True)
    block = _batch(project, mesh)
    forces = block.case_results[0]["constraint_forces"]
    if angle is None:
        _assert_balances(block.built.fe_model, forces["total_support_reactions"], mesh.node_of_vertex[points[1]])
    else:
        _assert_unavailable(forces)


def test_selected_nodes_select_the_support_totals():
    project, mesh, points = _plate()
    chosen = mesh.node_of_vertex[points[3]]
    every = _batch(project, mesh).case_results[0]["constraint_forces"]["total_support_reactions"]
    some = _batch(project, mesh, node_ids=[chosen]).case_results[0]["constraint_forces"]["total_support_reactions"]
    assert set(some) == {chosen}
    np.testing.assert_allclose(some[chosen], every[chosen], rtol=1.e-12)


def test_rotated_clamps_give_the_stresses_of_global_clamps_after_reopening(tmp_path):
    from anyfem.io.artifacts import ArtifactStore
    from anyfem.io.result_artifact import result_artifact_payload
    stresses, reopened = [], []
    for angle in (None, 30.):
        project, mesh, _ = _plate(angle)
        result = solve_linear_static(project, mesh=mesh)
        stresses.append(result.stresses().element_stresses)
        store = ArtifactStore(tmp_path/f"{angle}.anyfem")
        artifact = store.write_result(job_id="job", document_id="document", mesh_id="mesh", model_hash="model",
                                      mesh_hash="mesh", analysis_hash="analysis",
                                      **result_artifact_payload(result).write_result_inputs())
        saved = store.open_result(artifact)
        reopened.append({key: np.asarray(saved.field(key).read()) for key in ("displacement", "stress_von_mises")})
    assert stresses[0].keys() == stresses[1].keys()
    for element, values in stresses[0].items():
        np.testing.assert_allclose(stresses[1][element]["von_mises"], values["von_mises"], rtol=1.e-8)
    for key, values in reopened[0].items():
        assert np.nanmax(np.abs(values)) > 0.
        np.testing.assert_allclose(reopened[1][key], values, rtol=0, atol=1.e-8*np.nanmax(np.abs(values)), err_msg=key)
