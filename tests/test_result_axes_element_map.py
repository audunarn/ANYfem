"""D2 item 5 (owner GO 2026-11-30): the D2-1 writer stores the build element map
(stored format ``anyfem.shell_axes_record/2``) and D2-2 binds to it.

Before it, a mesh whose shell ids are listed on two faces, or sit in two
element tables, was refused ``mesh_ambiguous`` (ANYfem #51, owner decision
2026-11-29): the build's face order, which decides the face (thickness),
position and survival of such an id, is lost when the mesh is stored (the
codec sorts face keys).  These tests solve real models on such meshes, write
the result through the real worker step and writer, and bind the artifact
exactly; a ``/1`` artifact (no map) keeps the reviewed behaviour (owner
decision pending: option A, reconstruction, is implemented).
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

from anyfem import Project, pinned, solve_linear_static, steel
from anyfem.model.formulations import ShellFormulationPolicy
from anyfem.post.result_axes_binding import (
    AXES_RECORD_MISMATCH,
    ShellAxesBindingRefusal,
    bind_artifact_shell_axes,
    bind_shell_axes_record,
    read_shell_axes_case,
)

THIN, THICK = 0.008, 0.012
FLAGS = dict(requested_stress=True, requested_global_stress=True)  # what an axes request sets


def _two_plates(policy=None, equal=False):
    """Two separate unit squares, face A (thin) and face B (thick, or thin
    too with ``equal``)."""

    project = Project(name="element map")
    project.add_material(steel("S355", THIN))
    project.add_plate_section("thin", thickness=THIN, material="S355")
    project.add_plate_section("thick", thickness=THICK, material="S355")
    faces = []
    for x0, section in ((0.0, "thin"), (2.0, "thin" if equal else "thick")):
        ids = project.geometry.add_points([(x0, 0.0, 0.0), (x0 + 1.0, 0.0, 0.0), (x0 + 1.0, 1.0, 0.0),
                                           (x0, 1.0, 0.0)])
        edges = project.geometry.add_polyline(ids, close=True)
        face = project.geometry.add_face(edges)
        project.assign_plate(face, section)
        for edge in edges:
            project.add_support(pinned(project.edge(edge)))
        project.load_case().add_pressure(project.face(face), 1.0e3)
        faces.append(face)
    project.shell_formulation_policy = policy or ShellFormulationPolicy.current_default()
    return project, faces


def _solve(project, mesh):
    from anyfem.application.workflow import _execute_analysis_job
    from anyfem.solve.build import build_fe_model

    built = build_fe_model(project, mesh)
    return _execute_analysis_job(project=project, solver_function=solve_linear_static, analysis_name="Linear static",
                                 options=dict(built=built), progress=lambda msg: None, requested_shell_axes=True,
                                 **FLAGS)


def _write(tmp_path, project, solution, name="axes"):
    from anyfem.io.artifacts import ArtifactStore
    from anyfem.io.result_artifact import write_solution_artifact

    store = ArtifactStore(tmp_path / f"{name}.anyfem")
    identity = dict(mesh_id="mesh", document_id=project.document_id, model_hash="model", mesh_hash="hash")
    mesh_ref = store.write_mesh(solution.built.mesh, **identity)
    dataset = store.open_result(write_solution_artifact(store, solution, job_id=name, analysis_hash="a", **identity))
    return store, dataset, mesh_ref


def _ambiguous_mesh(project, faces, ambiguity):
    """A real mesh made ambiguous the way #51's cases are, before the solve."""

    mesh = copy.copy(project.generate_mesh(0.5))
    mesh.elements_of_face = {face: list(elements) for face, elements in mesh.elements_of_face.items()}
    first = int(mesh.elements_of_face[faces[0]][0])
    if ambiguity == "two_faces":
        # listed on A, then on B: the build inserts it in A's block, then
        # rebuilds it with B's (thick) section
        mesh.elements_of_face[faces[1]].append(first)
    elif ambiguity == "quad_and_tri":
        # the build takes the quad
        mesh.tris = dict(mesh.tris)
        mesh.tris[first] = tuple(mesh.quads[first][:3])
    else:
        raise AssertionError(ambiguity)
    return mesh, first


def test_ordinary_artifacts_store_the_map_and_bind_unchanged(tmp_path):
    """Stored format /2 on an ordinary mesh: the map equals the
    reconstruction exactly, and the binding is the reconstruction's."""

    from anyfem.post.shell_axes_record import STORED_SCHEMA, read_shell_axes_meta

    project, faces = _two_plates()
    solution = _solve(project, project.generate_mesh(0.5))
    store, dataset, mesh_ref = _write(tmp_path, project, solution)
    assert read_shell_axes_meta(dataset)["schema"] == STORED_SCHEMA
    record = read_shell_axes_case(dataset, 0)
    mesh = solution.built.mesh
    for row, eid in enumerate(record["element_ids"].tolist()):
        face = int(record["build_face"][row])
        assert eid in mesh.elements_of_face[face]
        count = int(record["build_node_count"][row])
        assert tuple(record["build_nodes"][row, :count]) == tuple(mesh.quads.get(eid, mesh.tris.get(eid)))
        assert not record["build_nodes"][row, count:].any()
    bound = bind_artifact_shell_axes(dataset, 0, store, mesh_ref)
    without = {key: value for key, value in record.items() if not key.startswith("build_")}
    reconstructed = bind_shell_axes_record(without, store.read_mesh(mesh_ref, mesh_id="mesh", mesh_hash="hash"),
                                           solution.built.shell_formulation_policy,
                                           {int(face): t for face, t in dataset.table("shell_face_thickness_m").items()})
    assert bound.rules == reconstructed.rules and bound.row_refusals == reconstructed.row_refusals
    assert np.array_equal(bound.element_ids, reconstructed.element_ids)


@pytest.mark.parametrize("ambiguity", ["two_faces", "quad_and_tri"])
def test_a_solved_ambiguous_mesh_binds_exactly_with_the_stored_map(tmp_path, ambiguity):
    """The failing-first case: on main this artifact is refused
    ``mesh_ambiguous``; with the stored map it binds, every row, and the
    shell listed on two faces carries the thickness of the face the build
    gave it last (B, thick), not the first one."""

    # a tri table under the default policy needs the mesher's qualified-S3
    # record; the legacy policy builds the quad without it
    policy = ShellFormulationPolicy.legacy_compatible() if ambiguity == "quad_and_tri" else None
    project, faces = _two_plates(policy)
    mesh, first = _ambiguous_mesh(project, faces, ambiguity)
    solution = _solve(project, mesh)
    store, dataset, mesh_ref = _write(tmp_path, project, solution)
    bound = bind_artifact_shell_axes(dataset, 0, store, mesh_ref)
    record = bound.record
    assert set(bound.row_refusals) == {""}
    assert sorted(bound.element_ids.tolist()) == sorted(int(e) for e in solution.built.fe_model.mesh.elements)
    row = bound.element_ids.tolist().index(first)
    if ambiguity == "two_faces":
        assert int(record["build_face"][row]) == faces[1]
        assert float(record["thickness"][row]) == THICK
        # its position is the first insertion (in face A's rows)
        assert row == 0
    else:
        assert int(record["build_node_count"][row]) == 4
    # a /1 record of the same artifact (no map) keeps the #51 limit
    without = {key: value for key, value in record.items() if not key.startswith("build_")}
    with pytest.raises(ShellAxesBindingRefusal) as caught:
        bind_shell_axes_record(without, bound.mesh, solution.built.shell_formulation_policy,
                               {int(face): t for face, t in dataset.table("shell_face_thickness_m").items()})
    assert (caught.value.code, caught.value.reason, caught.value.element_id) == (
        AXES_RECORD_MISMATCH, "mesh_ambiguous", first)


# -------------------------------------------------------- the map's own rules
@pytest.fixture(scope="module")
def mapped(tmp_path_factory):
    """An ambiguous (two-faces) record with its map, the stored mesh, the
    policy and the solved thickness per face."""

    project, faces = _two_plates()
    mesh, first = _ambiguous_mesh(project, faces, "two_faces")
    solution = _solve(project, mesh)
    store, dataset, mesh_ref = _write(tmp_path_factory.mktemp("map"), project, solution)
    record = read_shell_axes_case(dataset, 0)
    stored = store.read_mesh(mesh_ref, mesh_id="mesh", mesh_hash="hash")
    thickness = {int(face): t for face, t in dataset.table("shell_face_thickness_m").items()}
    return record, stored, solution.built.shell_formulation_policy, thickness, faces, first


def _refused(record, mesh, policy, thickness):
    with pytest.raises(ShellAxesBindingRefusal) as caught:
        bind_shell_axes_record(record, mesh, policy, thickness)
    return caught.value


def test_the_map_face_must_list_the_element_and_set_its_thickness(mapped):
    record, mesh, policy, thickness, faces, first = mapped
    bind_shell_axes_record(record, mesh, policy, thickness)
    row = record["element_ids"].tolist().index(first)
    other = copy.deepcopy(record)
    other["build_face"][row] = faces[0]  # listed there too, but added before B
    assert _refused(other, mesh, policy, thickness).reason == "element_map"
    unlisted = copy.deepcopy(record)
    unlisted["build_face"][row] = max(mesh.elements_of_face) + 7
    assert _refused(unlisted, mesh, policy, thickness).reason == "element_map"


def test_the_map_nodes_must_be_the_mesh_tables(mapped):
    record, mesh, policy, thickness, _faces, first = mapped
    row = record["element_ids"].tolist().index(first)
    moved = copy.deepcopy(record)
    moved["build_nodes"][row, :4] = moved["build_nodes"][row, [1, 2, 3, 0]]
    assert _refused(moved, mesh, policy, thickness).reason == "element_map"
    padded = copy.deepcopy(record)
    padded["build_nodes"][row, 5] = 1
    assert _refused(padded, mesh, policy, thickness).reason == "element_map"
    partial = {key: value for key, value in record.items() if key != "build_face"}
    assert _refused(partial, mesh, policy, thickness).reason == "element_map"


def test_a_face_listed_shell_without_a_row_must_be_a_later_element(mapped):
    """Survival: an absent face-listed shell is admitted only where a beam or
    coupling of its id replaced it in the build; a row at a beam id is not."""

    record, mesh, policy, thickness, _faces, first = mapped
    row = record["element_ids"].tolist().index(first)
    keep = [k for k in range(len(record["element_ids"])) if k != row]
    dropped = _without_row(record, row)
    assert _refused(dropped, mesh, policy, thickness).reason == "missing_element"
    replaced = copy.copy(mesh)
    replaced.beams = dict(mesh.beams)
    replaced.beams[first] = tuple(mesh.quads[first][:2])
    bind_shell_axes_record(dropped, replaced, policy, thickness)
    assert len(keep) == len(dropped["element_ids"])
    assert _refused(record, replaced, policy, thickness).reason == "element_map"


def test_on_an_ordinary_mesh_the_map_must_equal_the_reconstruction(tmp_path):
    project, faces = _two_plates()
    solution = _solve(project, project.generate_mesh(0.5))
    store, dataset, mesh_ref = _write(tmp_path, project, solution)
    record = read_shell_axes_case(dataset, 0)
    mesh = store.read_mesh(mesh_ref, mesh_id="mesh", mesh_hash="hash")
    thickness = {int(face): t for face, t in dataset.table("shell_face_thickness_m").items()}
    wrong = copy.deepcopy(record)
    wrong["build_face"][0] = faces[1] if int(record["build_face"][0]) == faces[0] else faces[0]
    refusal = _refused(wrong, mesh, solution.built.shell_formulation_policy, thickness)
    assert (refusal.reason, refusal.element_id) == ("element_map", int(record["element_ids"][0]))


def _without_row(record, row):
    """The record with one shell row removed (its stations too)."""

    offsets = record["station_offsets"]
    lo, hi = int(offsets[row]), int(offsets[row + 1])
    n_e = len(record["element_ids"])
    n_s = int(offsets[-1])
    out = {}
    for key, value in record.items():
        if key == "station_offsets":
            out[key] = np.concatenate([offsets[:row], offsets[row + 1:] - (hi - lo)])
        elif isinstance(value, np.ndarray) and len(value) == n_s and key != "element_ids" and n_s != n_e:
            out[key] = np.delete(value, np.s_[lo:hi], axis=0)
        elif isinstance(value, np.ndarray) and len(value) == n_e:
            out[key] = np.delete(value, row, axis=0)
        elif isinstance(value, list) and len(value) == n_e:
            out[key] = value[:row] + value[row + 1:]
        else:
            out[key] = value
    return out


def test_the_writer_refuses_a_map_it_cannot_derive_exactly():
    """The map is the build's record, cross-checked against the final
    elements and the mesh: a shell whose recorded face does not list it is
    refused, not guessed."""

    from anyfem.post.shell_axes_record import build_element_map

    project, faces = _two_plates()
    solution = _solve(project, project.generate_mesh(0.5))
    record = solution._requested_shell_axes
    built = copy.copy(solution.built)
    built.mesh = copy.copy(solution.built.mesh)
    built.mesh.elements_of_face = {face: [e for e in elements if e != int(record["element_ids"][0])]
                                   for face, elements in solution.built.mesh.elements_of_face.items()}
    with pytest.raises(ValueError, match="no recorded face"):
        build_element_map(built, record["element_ids"], record["thickness"])


# ------------------------------------------------------------ Codex r1 fixes
def test_the_writer_stores_the_face_the_build_used_not_a_replay(tmp_path):
    """Codex item-5 r1 #1: equal thicknesses, a shell on A then B (B wins).
    Reordering the retained mesh's faces after the solve must not change the
    stored face: the build records it."""

    project, faces = _two_plates(equal=True)
    mesh, first = _ambiguous_mesh(project, faces, "two_faces")
    solution = _solve(project, mesh)
    assert solution.built.shell_faces[first] == faces[1]
    solution.built.mesh.elements_of_face = dict(reversed(list(solution.built.mesh.elements_of_face.items())))
    store, dataset, mesh_ref = _write(tmp_path, project, solution)
    bound = bind_artifact_shell_axes(dataset, 0, store, mesh_ref)
    row = bound.element_ids.tolist().index(first)
    assert row == 0 and int(bound.record["build_face"][row]) == faces[1]


def test_the_binder_refuses_a_map_face_the_row_order_contradicts(mapped):
    """Codex item-5 r1 #1, binder side: rows [first, A..., B...] add B after
    A, so A cannot be the last face listing ``first`` (equal thickness would
    hide it from the thickness check)."""

    record, mesh, policy, thickness, faces, first = mapped
    row = record["element_ids"].tolist().index(first)
    forged = copy.deepcopy(record)
    forged["build_face"][row] = faces[0]
    forged["thickness"][row] = THIN  # as if both faces were thin
    refusal = _refused(forged, mesh, policy, thickness)
    assert (refusal.reason, refusal.element_id) == ("element_map", first)
    assert "not the last face" in refusal.detail


def test_a_model_without_recorded_faces_is_stored_as_format_1(tmp_path):
    """Codex item-5 r1 #2: an imported deck (SESAM: no face assignments, the
    build records no faces) keeps the /1 record it had, not a refusal."""

    from anyfem.post.shell_axes_record import RECORD_SCHEMA, read_shell_axes_meta

    project, _faces = _two_plates()
    solution = _solve(project, project.generate_mesh(0.5))
    # as sesam.py builds it: no recorded faces, no face-to-section assignments
    solution.built.shell_faces = None
    project.face_sections.clear()
    store, dataset, mesh_ref = _write(tmp_path, project, solution)
    assert read_shell_axes_meta(dataset)["schema"] == RECORD_SCHEMA


# ------------------------------------------------- stored format /1 artifacts
def _write_format_1(monkeypatch, tmp_path, project, solution):
    """An artifact exactly as the /1 writer (ANYfem #48-#55) wrote it: the
    same writer without the map and with the /1 schema."""

    import anyfem.post.shell_axes_record as module

    with monkeypatch.context() as patch:
        patch.setattr(module, "build_element_map", lambda *args: None)
        return _write(tmp_path, project, solution, name="format1")


def test_a_format_1_artifact_reads_and_binds_by_reconstruction(monkeypatch, tmp_path):
    """Owner decision pending, option A implemented: a /1 artifact (no map)
    binds as before item 5 on an ordinary mesh, bit for bit the same record."""

    from anyfem.post.shell_axes_record import RECORD_SCHEMA, read_shell_axes_meta

    project, _faces = _two_plates()
    solution = _solve(project, project.generate_mesh(0.5))
    store, dataset, mesh_ref = _write_format_1(monkeypatch, tmp_path, project, solution)
    assert read_shell_axes_meta(dataset)["schema"] == RECORD_SCHEMA
    assert not any(key.startswith("shell_axes_build_") for key in dataset.table_keys)
    bound = bind_artifact_shell_axes(dataset, 0, store, mesh_ref)
    assert not any(key.startswith("build_") for key in bound.record)
    store2, dataset2, mesh_ref2 = _write(tmp_path, project, solution, name="format2")
    bound2 = bind_artifact_shell_axes(dataset2, 0, store2, mesh_ref2)
    assert bound.rules == bound2.rules and bound.row_refusals == bound2.row_refusals
    for key, value in bound.record.items():
        other = bound2.record[key]
        assert (np.array_equal(value, other, equal_nan=value.dtype.kind == "f") if isinstance(value, np.ndarray)
                else value == other), key


def test_a_format_1_artifact_of_an_ambiguous_mesh_keeps_the_limit(monkeypatch, tmp_path):
    project, faces = _two_plates()
    mesh, first = _ambiguous_mesh(project, faces, "two_faces")
    solution = _solve(project, mesh)
    store, dataset, mesh_ref = _write_format_1(monkeypatch, tmp_path, project, solution)
    with pytest.raises(ShellAxesBindingRefusal) as caught:
        bind_artifact_shell_axes(dataset, 0, store, mesh_ref)
    assert (caught.value.reason, caught.value.element_id) == ("mesh_ambiguous", first)


# ------------------------------------------------------ reader of the map
def _tables():
    """The written axes tables (metadata as an editable dict)."""

    from test_shell_axes_record import _axes_tables

    project, _faces = _two_plates()
    solution = _solve(project, project.generate_mesh(0.5))
    return _axes_tables(solution)


@pytest.mark.parametrize("damage", ["map_missing_in_2", "map_in_1", "map_per_case", "bad_count", "bad_padding"])
def test_the_reader_holds_each_format_to_its_own_columns(damage):
    import json

    from test_shell_axes_record import _FakeDataset

    from anyfem.post.shell_axes_record import RECORD_SCHEMA, read_shell_axes_table

    tables = dict(_tables())
    read_shell_axes_table(_FakeDataset(dict(tables)), "build_face")  # undamaged: reads
    meta = json.loads(json.dumps(tables["shell_axes_meta"]))
    if damage == "map_missing_in_2":
        for key in ("build_face", "build_node_count", "build_nodes"):
            del meta["entries"][key]
            del tables["shell_axes_" + key]
    elif damage == "map_in_1":
        meta["schema"] = RECORD_SCHEMA
    elif damage == "map_per_case":
        meta["entries"]["build_face"]["layout"] = "per_case"
        meta["entries"]["build_face"]["shape"] = [1, *meta["entries"]["build_face"]["shape"]]
    elif damage == "bad_count":
        values = tables["shell_axes_build_node_count"].copy()
        values[0] = 5
        tables["shell_axes_build_node_count"] = values
    else:
        values = tables["shell_axes_build_nodes"].copy()
        values[7] = 3  # row 0, past its 4 nodes
        tables["shell_axes_build_nodes"] = values
    tables["shell_axes_meta"] = meta
    with pytest.raises(ValueError):
        read_shell_axes_table(_FakeDataset(tables), "thickness")
