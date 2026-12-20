"""Equal-radius 45 degree mitres from the tripod, with either support first.

The pinned geometry refuses two of the twelve jobs before generation. Check
their refusal and absence of publication separately from the ten mesh passes.
"""
from dataclasses import replace
from time import monotonic, sleep

import numpy as np
import pytest

from anyfem.application.tripod_example import floating_tripod
from anyfem.mesh_jobs import MeshTaskManager
from anygeometry.exact_curves import EllipticArc
from anygeometry.surfaces import Cylinder
from anymesher import MeshAutomationOptions
from anymesher.hybrid import validate_mesh_quality
from parallel_mesh_contract import separated_plates
from test_mesh_publication_numbers import Workbench


@pytest.fixture(scope="module")
def tripod():
    return floating_tripod()


def _mitre(tripod, arm, neighbour, reverse):
    # Copy one half of each skin without recomputing its frame. Rounding the
    # inclined axis again can change the double-fold decision in the worker.
    source = tripod.geometry
    segments = ("inclined transition", neighbour)
    original = [min(ref.id for ref in source.groups[f"Arm {arm} - {name} skin"])
                for name in segments]
    skins = [source.faces[key] for key in original]
    loops = [{u.edge for u in face.loop} for face in skins]
    common, = loops[0] & loops[1]
    edge = source.edges[common]
    assert isinstance(edge.curve, EllipticArc)
    project = separated_plates(0)
    project.set_native_mesh_settings(tripod.native_mesh_settings)
    geometry = project.geometry
    ends = np.array([source.vertex_position(v) for v in (edge.start, edge.end)])
    a, b = geometry.add_points(ends)
    seam = geometry.add_curve(a, b, edge.curve)
    # Keep the actual half-ellipse and three metres of skin on each side.
    # The transition goes up from the lower joint and down from the upper.
    direction = 1 if neighbour == "column" else -1
    parts = [(skins[0], direction), (skins[1], -direction)]
    if reverse:
        parts.reverse()
    faces = []
    for face, sign in parts:
        assert isinstance(face.surface, Cylinder)
        shift = sign * 3. * np.asarray(face.surface.axis)
        c, d = geometry.add_points(ends + shift)
        far = replace(edge.curve, center=tuple(edge.curve.center + shift))
        loop = [seam, geometry.add_line(b, d), geometry.add_curve(c, d, far), geometry.add_line(c, a)]
        new = geometry.add_face(loop, corners=(0, 1, 2, 3), surface=face.surface)
        project.assign_plate(new, "plate")
        faces.append(new)
    assert faces == sorted(faces)
    first, second = (geometry.faces[f].surface for f in faces)
    assert first.radius == second.radius == 6.
    assert (0 < abs(first.axis[2]) < 1) == (not reverse)
    assert (abs(first.axis[1]) + abs(second.axis[1]) > 0) == (arm != 1)
    np.testing.assert_allclose(np.dot(first.axis, second.axis), np.sqrt(.5), atol=1e-14, rtol=0)
    return project, faces, seam


def _sides(mesh, face):
    sides = set()
    for element in mesh.elements_of_face[face]:
        corners = mesh.corners_of(element)
        sides.update(frozenset(pair) for pair in zip(corners, corners[1:] + corners[:1]))
    return sides


@pytest.fixture(params=["horizontal crossbeam", "column"], ids=["upper", "lower"])
def neighbour(request):
    return request.param


@pytest.fixture
def mitre_job(tripod, neighbour, request):
    arm, reverse = request.param
    project, faces, seam = _mitre(tripod, arm, neighbour, reverse)
    app = Workbench(project, mesh_task_manager_factory=lambda: MeshTaskManager(executor="process"))
    policy = dict(minimum_angle=15., maximum_angle=150.,
                  maximum_aspect_ratio=4., maximum_warpage=.1)
    try:
        job = app.generate_mesh_async(1., strategy="auto", quality_policy=policy,
                                      automation=MeshAutomationOptions())
        deadline = monotonic() + 180
        while app.mesh_task_manager.busy and monotonic() < deadline:
            app._poll_mesh_jobs()
            sleep(.05)
        assert not app.mesh_task_manager.busy
        app._poll_mesh_jobs()
        record = app.project.mesh_records[job.id]
        print(job.id, record.status, record.mesh_hash, flush=True)
        yield app, job.id, record, faces, seam, policy
    finally:
        app.workbench.close()


@pytest.mark.parametrize("mitre_job", [
    pytest.param((1, True), id="inclined-last"),
    pytest.param((2, False), id="rotated120-inclined-first"),
    pytest.param((2, True), id="rotated120-inclined-last"),
    pytest.param((3, False), id="rotated240-inclined-first"),
    pytest.param((3, True), id="rotated240-inclined-last"),
], indirect=True)
def test_mitre_publication(mitre_job):
    app, job_id, record, faces, seam, policy = mitre_job
    assert record.status == "completed", record.diagnostics
    assert record.mesh_hash and app.mesh_record_id == job_id
    assert app.project.mesh_numbering.active_mesh_id == job_id
    mesh = app.mesh
    assert set(mesh.elements_of_face) == set(faces)
    chain = mesh.nodes_of_edge[seam]
    assert len(chain) > 2 and len(set(chain)) == len(chain)
    shared = _sides(mesh, faces[0]) & _sides(mesh, faces[1])
    assert shared == {frozenset(pair) for pair in zip(chain, chain[1:])}
    # A shared chain must lie on both supports, including its endpoints.
    xyz = np.array([mesh.nodes[node] for node in chain])
    for face in faces:
        surface = app.project.geometry.faces[face].surface
        axis = np.asarray(surface.axis) / np.linalg.norm(surface.axis)
        radius = np.linalg.norm(np.cross(xyz - surface.origin, axis), axis=1)
        np.testing.assert_allclose(radius, surface.radius, atol=1.e-9, rtol=0)
    q5 = mesh.hybrid_diagnostics.get("q5")
    if q5 is None:
        assert "method used: native" in app.status
    else:
        assert q5.get("previous_worker_calls", 0) + q5["worker_calls"] <= 8
    report = validate_mesh_quality(app.project.geometry, mesh, quality_options={"quality_policy": policy})
    print(len(chain), report["maximum_adjacent_element_growth"], app.status, flush=True)
    assert report["growth_limit"] == 1.5
    assert report["accepted"] and report["maximum_adjacent_element_growth"] <= 1.5


# ANYgeometry #70 on b3c6b17. Move this parameter to the publication matrix
# when the owner fixes the order-dependent double-fold certificate.
@pytest.mark.parametrize("mitre_job", [(1, False)], ids=["inclined-first"], indirect=True)
def test_mitre_refusal_leaves_no_active_mesh(mitre_job):
    app, _, record, _, _, _ = mitre_job
    assert record.status == "failed"
    assert not record.mesh_hash and app.project.mesh_numbering.active_mesh_id is None
    assert app.mesh_record_id is None and app.mesh is None
    error, = record.diagnostics
    assert error["type"] == "_StructuralMeshPreparationError"
    assert error["details"]["element_generation_started"] is False
    assert error["message"].endswith("nonparallel cylinder certificate refused: node_identity (legacy 0, exact 2)")
