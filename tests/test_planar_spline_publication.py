"""Exercise physical growth repair through the process-backed Workbench."""
from collections import Counter
from time import monotonic, sleep

import numpy as np
import pytest

from anyfem.mesh_jobs import MeshTaskManager
from anygeometry import OrientedEdge
from anygeometry.surfaces import Plane
from anymesher import MeshAutomationOptions
from anymesher.hybrid import validate_mesh_quality
from parallel_mesh_contract import separated_plates
from test_mesh_publication_numbers import Workbench


def test_deep_planar_spline_publishes():
    proof = pytest.importorskip("anygeometry.plane_source_reference")
    if not callable(getattr(proof, "planar_spline_controls", None)):
        pytest.skip("requires ANYgeometry planar spline proof support")
    project = separated_plates(0)
    geometry = project.geometry
    a, b, c, d, control = geometry.add_points([
        (0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (2.45, 1, 0)])
    spline = geometry.add_spline(b, (control,), c)
    ring = (geometry.add_line(a, b), spline, geometry.add_line(c, d), geometry.add_line(d, a))
    face = geometry.add_face_from_loop(
        tuple(OrientedEdge(edge, True) for edge in ring),
        surface=Plane((0, 0, 0), (4, 0, 0), (0, 2, 0)))
    geometry.add_sheet([face])
    project.assign_plate(face, "plate")
    app = Workbench(project, mesh_task_manager_factory=lambda: MeshTaskManager(executor="process"))
    policy = dict(minimum_angle=15., maximum_angle=150., maximum_aspect_ratio=4., maximum_warpage=.1)
    try:
        job = app.generate_mesh_async(.32, strategy="auto", quality_policy=policy,
                                      automation=MeshAutomationOptions())
        deadline = monotonic() + 450
        while app.mesh_task_manager.busy and monotonic() < deadline:
            app._poll_mesh_jobs()
            sleep(.05)
        assert not app.mesh_task_manager.busy
        app._poll_mesh_jobs()
        record = app.project.mesh_records[job.id]
        assert record.status == "completed", record.diagnostics
        assert record.mesh_hash and app.mesh_record_id == app.project.mesh_numbering.active_mesh_id == job.id
        mesh = app.mesh
        report = validate_mesh_quality(app.project.geometry, mesh, quality_options={"quality_policy": policy})
        assert report["accepted"] and report["maximum_adjacent_element_growth"] <= report["growth_limit"] == 1.5
        xyz = np.array([mesh.nodes[n] for n in mesh.nodes_of_edge[spline]])
        t = xyz[:, 1] / 2
        assert len(t) >= 3 and np.all(np.diff(t) > 0)
        np.testing.assert_allclose(t[[0, -1]], [0., 1.], atol=2.e-12, rtol=0)
        np.testing.assert_allclose(xyz[:, 0], 2 + .9*t*(1-t), atol=2.e-12, rtol=0)
        sides = Counter()
        for element in mesh.elements_of_face[face]:
            nodes = mesh.corners_of(element)
            sides.update(frozenset(pair) for pair in zip(nodes, nodes[1:] + nodes[:1]))
        boundary = {frozenset(pair) for edge in ring
                    for pair in zip(mesh.nodes_of_edge[edge], mesh.nodes_of_edge[edge][1:])}
        assert set(sides.values()) <= {1, 2}
        assert boundary == {side for side, count in sides.items() if count == 1}
    finally:
        app.workbench.close()
