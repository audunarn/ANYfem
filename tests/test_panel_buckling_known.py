"""The buckling check answers only for what it knows.

The tables below name everything that ANYfem and its solver can put in a model, a load case or a result.  Something new in
either makes ``test_the_tables_are_complete`` fail until it is decided here whether the check accepts it.
"""
from __future__ import annotations

import dataclasses
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from anyfem.panel_buckling import MembraneOperator, check_panels, panel_frames, solution_loads
from anyfem.post import results
from anyfem.solve.build import build_fe_model
from anyfem.solve.run import solve_linear_static
from test_panel_buckling_refusals import shortened, strip

# Solver load case: what is in it -> whether a panel in the plane z = 0 keeps its answer.
LOADS = {
    "a pressure": (lambda case, at: case.pressure_loads.update({at.element: 50.}), True),
    "a pressure that varies over an element": (lambda case, at: case.pressure_loads.update({at.element: (1., 2., 3.)}), False),
    "a pressure without a number": (lambda case, at: case.pressure_loads.update({at.element: float("nan")}), False),
    "a force in the plate": (lambda case, at: case.nodal_loads.update({at.node: np.array([1e3, 0, 0, 0, 0, 0])}), True),
    "a force across the plate": (lambda case, at: case.nodal_loads.update({at.node: np.array([0, 0, 1e3, 0, 0, 0])}), False),
    "a force without a number": (lambda case, at: case.nodal_loads.update({at.node: np.array([np.nan, 0, 0, 0, 0, 0])}), False),
    "a load on an element": (lambda case, at: case.element_loads.update({at.element: np.ones(6)}), False),
    "weight in the plate": (lambda case, at: setattr(case, "gravity", np.array([0., -9.81, 0.])), True),
    "weight across the plate": (lambda case, at: setattr(case, "gravity", np.array([0., 0., -9.81])), False),
    "added mass without weight": (lambda case, at: case.added_node_masses.update({at.node: 10.}), True),
    "a following pressure": (lambda case, at: setattr(case, "follower_pressure", True), True),      # the linear solution takes it as an ordinary one
    "a floating body": (lambda case, at: setattr(case, "_floating_compound", object()), False),
    "something new": (lambda case, at: setattr(case, "temperature", {1: 20.}), False),
}
LOAD_FIELDS = {"name", "nodal_loads", "element_loads", "pressure_loads", "gravity", "added_node_masses", "follower_pressure"}

# Solver model and mesh, beyond the elements and nodes.
MODEL_FIELDS = {"name", "mesh", "materials", "boundary_conditions", "load_cases", "current_material", "constraint_equations"}
MESH_FIELDS = {"nodes", "elements", "dof_manager", "point_masses", "concentrated_masses", "element_activity", "revisions"}
PARTS = {
    "nothing more": (lambda model, at: None, True),
    "elements taken away": (lambda model, at: setattr(model.mesh, "element_activity", {at.element: 0.}), False),
    "another field of the model": (lambda model, at: setattr(model, "contact_pairs", [1]), False),
    "another field of the mesh": (lambda model, at: setattr(model.mesh, "springs_to_ground", {at.node: 1.}), False),
    "another kind of element": (lambda model, at: model.mesh.elements.update({999999: Strange((at.far,))}), False),
    "a node that was moved": (lambda model, at: setattr(model.mesh.nodes[at.node], "z", .002), False),
    "a constraint on no node": (lambda model, at: model.constraint_equations.append(SimpleNamespace(terms=((10 ** 7, 1.),), rhs=0.)), False),
    "a support with an unknown direction": (lambda model, at: model.boundary_conditions.append(
        SimpleNamespace(node_ids=[at.node], dof_constraints={"warping": 0.})), False),
}
RESULTS = {"LinearSolution": True, "ShapeView": False, "ImportedSolution": False, "NonlinearSolution": False, "NonlinearIncrementView": False,
           "CapacitySolution": False}       # of one shape; the others hold a list of shapes


class Strange:
    def __init__(self, node_ids):
        self.node_ids = list(node_ids)


@pytest.fixture
def plate():
    """The strip with a stiffener, solved; a node and element of its deck, and a node far from it."""
    project = shortened(0.)
    mesh = project.generate_mesh(target_size=.25)
    solution = solve_linear_static(project, mesh=mesh)
    found = mesh._anyfem_panels
    frames = panel_frames(project, found)
    number = next(number for number, frame in enumerate(frames) if frame is not None and abs(frame.normal[2]) > .5)
    node = next(node for element in found.elements[number] for node in mesh.quads[element]
                if .3 < (mesh.nodes[node] - frames[number].origin) @ frames[number].along < 2.7
                and .1 < (mesh.nodes[node] - frames[number].origin) @ frames[number].across < frames[number].width - .1)
    far = max(mesh.nodes, key=lambda name: abs(mesh.nodes[name][2]))
    return SimpleNamespace(project=project, mesh=mesh, solution=solution, built=solution.built, found=found, frames=frames, number=number,
                           node=node, far=far, element=found.elements[number][0])


def answer(plate, solution=None):
    solution = plate.solution if solution is None else solution
    operator = MembraneOperator(plate.built, plate.found, plate.frames)
    loads = solution_loads(operator, plate.found, plate.frames, [solution], plate.mesh)
    result = check_panels(plate.project, plate.found, plate.frames, loads)[plate.number][0]
    assert (result.use is None) == bool(result.reasons)
    return result


@pytest.mark.parametrize("name", LOADS)
def test_each_kind_of_load_is_known_or_refused(plate, name):
    change, accepted = LOADS[name]
    change(plate.built.load_case, plate)
    assert (answer(plate).use is not None) == accepted


@pytest.mark.parametrize("name", PARTS)
def test_each_part_of_a_model_is_known_or_refused(plate, name):
    change, accepted = PARTS[name]
    change(plate.built.fe_model, plate)
    assert (answer(plate).use is not None) == accepted


@pytest.mark.parametrize("where", ["node", "stiffener"])
@pytest.mark.parametrize("gravity, offset, accepted", [
    ((0., -9.81, 0.), (0., 0., 0.), True), ((0., -9.81, 0.), (0., 0., 1.), False), (None, (0., 0., 1.), True)])
def test_a_mass_with_weight_is_a_force(plate, where, gravity, offset, accepted):
    """In the plane of the plate its weight is as harmless as a force there; with its centre away from the plate it bends it."""
    from anyfesolver.concentrated_mass import ConcentratedMass
    node = plate.node
    if where == "stiffener":
        beams = {node for nodes in plate.mesh.beams.values() for node in nodes}
        node = next(node for node in sorted(beams) if .3 < plate.mesh.nodes[node][0] < 2.7)
    plate.built.fe_model.mesh.concentrated_masses[node] = [ConcentratedMass(500., offset)]
    plate.built.load_case.gravity = None if gravity is None else np.array(gravity)
    assert (answer(plate).use is not None) == accepted


@pytest.mark.parametrize("name", RESULTS)
def test_each_kind_of_result_is_known_or_refused(plate, name):
    kind, item = getattr(results, name), plate.solution
    if name != "LinearSolution":
        item = kind.__new__(kind)
        for key, value in vars(plate.solution).items():
            object.__setattr__(item, key, value)
    assert (answer(plate, item).use is not None) == RESULTS[name]


@pytest.mark.parametrize("info, accepted", [
    ({}, True), ({"status": "converged"}, True), ({"status": "stagnated"}, False), ({"convergence_info": {"status": "failed"}}, False),
    ({"convergence_info": None}, False), ({"constraint_mode": "nullspace"}, False), ({"case_results": ()}, False), ({"inertia_relief": {}}, False),
    ({"result_case": None}, False)])
def test_each_state_of_a_solution_is_known_or_refused(plate, info, accepted):
    assert (answer(plate, replace(plate.solution, info={**plate.solution.info, **info})).use is not None) == accepted


@pytest.mark.parametrize("kind", ["rigid", "distributing", "spring"])
@pytest.mark.parametrize("loaded", [False, True])
def test_each_kind_of_connection_is_known_or_refused(kind, loaded):
    from anygeometry import EntityRef
    from anyfem.model import Connection
    project = shortened(0.)
    ends = {edge: project.geometry.sample_edge(edge, np.array([0., 1.])) for edge in project.geometry.edges}
    edge = next(edge for edge, points in ends.items() if np.allclose(points[:, 0], 3.) and np.allclose(points[:, 2], 0.))
    link = project.add_connection(Connection(EntityRef("edge", edge), "end", kind=kind, **({"stiffness": (1e8,) * 6} if kind == "spring" else {})))
    project.supports[:] = [item for item in project.supports if item.name == "held"]
    if loaded:
        project.load_cases["default"].add_connection_load(link.id, force=(0., 0., 1e3))
    mesh = project.generate_mesh(target_size=.25)
    solution = solve_linear_static(project, mesh=mesh)
    found = mesh._anyfem_panels
    frames = panel_frames(project, found)
    checked = check_panels(project, found, frames, solution_loads(MembraneOperator(solution.built, found, frames), found, frames, [solution], mesh))
    flat = [number for number, frame in enumerate(frames) if frame is not None and abs(frame.normal[2]) > .5]
    assert flat and all((checked[number][0].use is not None) == (not loaded) for number in flat)


@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_both_orders_of_elements_are_known(order):
    project = shortened(0.)
    project.element_order = order
    mesh = project.generate_mesh(target_size=.25)
    solution = solve_linear_static(project, mesh=mesh)
    found = mesh._anyfem_panels
    frames = panel_frames(project, found)
    checked = check_panels(project, found, frames, solution_loads(MembraneOperator(solution.built, found, frames), found, frames, [solution], mesh))
    assert any(own.use is not None for own, in checked)


def test_an_imperfection_is_refused():
    from anygeometry import EntityRef
    from anyfem.model.imperfections import Imperfection
    project = shortened(0.)
    face = next(face for face, item in project.geometry.faces.items() if abs(item.surface.normal[2]) > .5)
    project.imperfections.append(Imperfection(EntityRef("face", face), amplitude=.005))
    mesh = project.generate_mesh(target_size=.25)
    solution = solve_linear_static(project, mesh=mesh)
    found = mesh._anyfem_panels
    frames = panel_frames(project, found)
    checked = check_panels(project, found, frames, solution_loads(MembraneOperator(solution.built, found, frames), found, frames, [solution], mesh))
    flat = [number for number, frame in enumerate(frames) if frame is not None and abs(frame.normal[2]) > .5]
    assert flat and all("solved in another shape" in checked[number][0].reasons[0] for number in flat)
    assert not any("does not know" in reason for own, in checked for reason in own.reasons)        # elsewhere it does no harm


def test_the_tables_are_complete():
    from anyfem.model.connections import CONNECTION_KINDS
    project = shortened(0.)
    built = build_fe_model(project, project.generate_mesh(target_size=.5))
    assert {item.name for item in dataclasses.fields(built.load_case)} == set(vars(built.load_case)) - {"_anyfem_pressures"} == LOAD_FIELDS      # where ANYfem notes its pressures
    public = lambda item: {name for name in vars(item) if not name.startswith("_")}
    assert public(built.fe_model) == MODEL_FIELDS
    assert public(built.fe_model.mesh) == MESH_FIELDS
    assert set(CONNECTION_KINDS) == {"rigid", "distributing", "spring"}
    shapes = {name for name, item in vars(results).items() if isinstance(item, type) and issubclass(item, results.ShapeView)}
    assert shapes == set(RESULTS)
