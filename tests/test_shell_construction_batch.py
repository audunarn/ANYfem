"""``_add_shells`` builds through ``anyfesolver.create_shell_elements`` when it exists.

The model must be the one the per-element loop builds, and a refusal must reach
the caller with the same type and message.  Builds of ANYfeSolver 0.5.0 without
the function use the loop.
"""
from __future__ import annotations

from types import SimpleNamespace

import anyfesolver
import numpy as np
import pytest
from anyfesolver.fe_core import FEModel, Material
from anymesher import Mesh

from anyfem.model import ProjectError
from anyfem.model.formulations import ShellFormulationPolicy
from anyfem.solve import build

has_batch = getattr(anyfesolver, "create_shell_elements", None) is not None
needs_batch = pytest.mark.skipif(not has_batch, reason="this ANYfeSolver has no create_shell_elements")


def _state(value, seen=None):
    """A comparable, order-preserving picture of an element's whole state."""
    seen = set() if seen is None else seen
    if isinstance(value, (bool, int, str, bytes, type(None))):
        return (type(value).__name__, value)
    if isinstance(value, float):
        return ("float", value.hex())
    if isinstance(value, np.generic):
        return (value.dtype.str, value.tobytes())
    if isinstance(value, np.ndarray):
        return ("array", value.dtype.str, value.shape, value.flags.writeable, value.tobytes())
    if isinstance(value, dict):
        return ("dict", [(_state(k, seen), _state(v, seen)) for k, v in value.items()])
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, [_state(v, seen) for v in value])
    if isinstance(value, (set, frozenset)):
        return (type(value).__name__, sorted(repr(v) for v in value))
    if hasattr(value, "__dict__") and id(value) not in seen:
        return (type(value).__qualname__, _state(vars(value), seen | {id(value)}))
    return ("opaque", type(value).__qualname__)


def _mixed_mesh() -> Mesh:
    """Two faces, listed out of id order, each with Q4 and S3 shells."""
    mesh = Mesh()
    mesh.nodes = {
        1 + i + 4 * j: np.asarray((float(i), float(j), 0.0))
        for j in range(3) for i in range(4)
    }
    mesh.quads = {20: (1, 2, 6, 5), 11: (5, 6, 10, 9), 13: (2, 3, 7, 6)}
    mesh.tris = {31: (3, 4, 8), 30: (3, 8, 7), 32: (6, 7, 11), 33: (6, 11, 10)}
    mesh.elements_of_face = {9: [20, 31, 11, 30], 4: [32, 13, 33]}
    return mesh


@pytest.fixture(autouse=True)
def _owner_normals(monkeypatch):
    """The stand-in mesh has no mesher record; its triangles all face +z."""
    monkeypatch.setattr(
        build, "_qualified_s3_owner_normals",
        lambda project, mesh: (sorted(mesh.tris), {i: np.asarray((0.0, 0.0, 1.0)) for i in mesh.tris}),
    )


def _project(policy=None, sections=None):
    sections = sections or {}
    return SimpleNamespace(
        shell_formulation_policy=policy or ShellFormulationPolicy.current_default(),
        plate_section_of=lambda face: sections.get(
            face, SimpleNamespace(material="steel", thickness=0.01)
        ),
    )


def _model(mesh) -> FEModel:
    model = FEModel(name="batch")
    model.register_material(Material(name="steel", elastic_modulus=210e9, poisson_ratio=0.3))
    for node_id, xyz in sorted(mesh.nodes.items()):
        model.add_node(node_id, *map(float, xyz))
    return model


def _build(project, mesh):
    model = _model(mesh)
    faces = build._add_shells(project, mesh, model)
    return list(faces.items()), [(k, _state(v)) for k, v in model.mesh.elements.items()]


def _loop_only(monkeypatch):
    monkeypatch.setattr(anyfesolver, "create_shell_elements", None, raising=False)


def _select_builder(monkeypatch, batch):
    """The batch, or the loop; a batch case never passes by running the loop."""
    if not batch:
        _loop_only(monkeypatch)
    elif not has_batch:
        pytest.skip("this ANYfeSolver has no create_shell_elements")


@pytest.mark.parametrize("policy", [
    ShellFormulationPolicy.current_default(),
    ShellFormulationPolicy.qualified_q4_only(),
])
def test_batch_model_equals_the_loop_model(monkeypatch, policy):
    mesh = _mixed_mesh()
    batched = _build(_project(policy), mesh)
    _loop_only(monkeypatch)
    looped = _build(_project(policy), mesh)
    assert batched == looped
    assert [element_id for element_id, _face in batched[0]] == [20, 31, 11, 30, 32, 13, 33]


@needs_batch
def test_shells_are_built_in_one_batch(monkeypatch):
    calls = []
    real = anyfesolver.create_shell_elements

    def spy(specs):
        built = real(specs)
        calls.append([element.element_id for element in built])
        return built

    monkeypatch.setattr(anyfesolver, "create_shell_elements", spy)
    _build(_project(), _mixed_mesh())
    assert calls == [[20, 31, 11, 30, 32, 13, 33]]


def test_solver_without_the_batch_function_still_builds(monkeypatch):
    monkeypatch.delattr(anyfesolver, "create_shell_elements", raising=False)
    faces, elements = _build(_project(), _mixed_mesh())
    assert len(faces) == len(elements) == 7


def _missing_element(mesh):
    mesh.elements_of_face[4] = [32, 99, 33]
    return _project()


def _bad_solver_argument(mesh):
    """Refused inside create_shell_element, after the first face was built."""
    return _project(sections={4: SimpleNamespace(material="steel", thickness="thick")})


def _solver_refusal_before_missing_element(mesh):
    """Two faults: the one the loop meets first is the one reported."""
    mesh.elements_of_face[4] = [32, 13, 99]
    return _bad_solver_argument(mesh)


def _unregistered_material(mesh):
    return _project(sections={4: SimpleNamespace(material="timber", thickness=0.01)})


def _identity_mismatch_before_missing_element(mesh):
    """The first shell has the wrong identity and a later face lacks a shell."""
    real = ShellFormulationPolicy.current_default()
    mesh.elements_of_face[4] = [32, 99, 33]
    return _project(SimpleNamespace(
        s3=real.s3, s3_reference_surface=real.s3_reference_surface,
        for_node_count=real.for_node_count,
        formulation_id_for_node_count=lambda count: "another identity",
    ))


FIRST_FACE = [20, 31, 11, 30]


# The message and the shells already inserted are those of the per-element loop
# at c671689, the code before the batch.
@pytest.mark.parametrize("fault, message, inserted", [
    (_missing_element, "face 4 references missing shell element 99", FIRST_FACE + [32]),
    (_bad_solver_argument, "thick", FIRST_FACE),
    (_solver_refusal_before_missing_element, "thick", FIRST_FACE),
    (_unregistered_material, "face 4 uses material 'timber'", FIRST_FACE),
    (_identity_mismatch_before_missing_element,
     "shell element 20 formulation identity mismatch", []),
])
@pytest.mark.parametrize("batch", [True, False])
def test_refusal_is_the_one_of_the_old_loop(monkeypatch, batch, fault, message, inserted):
    _select_builder(monkeypatch, batch)
    mesh = _mixed_mesh()
    project = fault(mesh)
    model = _model(mesh)
    with pytest.raises(Exception, match=message) as raised:
        build._add_shells(project, mesh, model)
    assert raised.value.__context__ is None
    assert list(model.mesh.elements) == inserted


class _FailsOnce(float):
    """A thickness that refuses its first conversion only."""

    failed = False

    def __float__(self):
        if not self.failed:
            self.failed = True
            raise ValueError("first conversion refused")
        return 0.01


@pytest.mark.parametrize("batch", [True, False])
def test_the_first_error_is_kept_even_if_it_does_not_repeat(monkeypatch, batch):
    _select_builder(monkeypatch, batch)
    mesh = _mixed_mesh()
    mesh.elements_of_face[4] = [32, 13, 99]
    project = _project(
        sections={4: SimpleNamespace(material="steel", thickness=_FailsOnce(0.01))}
    )
    model = _model(mesh)
    with pytest.raises(ValueError, match="first conversion refused"):
        build._add_shells(project, mesh, model)
    assert list(model.mesh.elements) == FIRST_FACE


def test_missing_element_is_still_a_project_error():
    mesh = _mixed_mesh()
    with pytest.raises(ProjectError, match="face 4 references missing shell element 99"):
        build._add_shells(_missing_element(mesh), mesh, _model(mesh))


@needs_batch
def test_a_refusal_only_the_batch_raises_still_reaches_the_caller(monkeypatch):
    """The replayed loop succeeds here; the build must still fail."""
    def refuse(specs):
        list(specs)
        raise ValueError("refused at the end of the batch")

    monkeypatch.setattr(anyfesolver, "create_shell_elements", refuse)
    mesh = _mixed_mesh()
    with pytest.raises(ValueError, match="refused at the end of the batch"):
        build._add_shells(_project(), mesh, _model(mesh))
