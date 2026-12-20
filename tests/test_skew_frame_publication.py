"""Three intersecting plates and two eccentric beams through process publication."""
from time import monotonic, sleep

import numpy as np
import pytest

from anyfem.mesh_jobs import MeshTaskManager
from anymesher import MeshAutomationOptions
from anymesher.hybrid import validate_mesh_quality
from parallel_mesh_contract import separated_plates
from test_mesh_publication_numbers import Workbench


# Each web is given by its x coordinates at y=0 and y=2 and its height.
# Distinct source vertices force automatic imprinting, including at beam ends
# of the intersection lines. No seams are pre-seeded.
FRAMES = {
    "converging": ((1., 1.4, .8), (2.9, 2.6, 1.)),
    "diverging": ((1., 1.-.32, .8), (2.9, 2.9+.24, 1.)),
    "cross": ((1., 3., 1.), (3., 1., 1.)),
    "offset_cross": ((1., 3., .8), (2.9, 2.9-1.5, 1.)),
}


def _frame(layout):
    project = separated_plates(0, beams=True)
    geometry = project.geometry

    def plate(points):
        face = geometry.add_plate(geometry.add_points(points))
        project.assign_plate(face, "plate")
        return face

    deck = plate([(0, 0, 0), (4, 0, 0), (4, 2, 0), (0, 2, 0)])
    beams = [geometry.faces[deck].loop[i].edge for i in (0, 2)]
    for edge in beams:
        project.assign_beam(edge, "stiffener")
    webs = {}
    for x0, x1, height in FRAMES[layout]:
        start, end = (x0, 0, 0), (x1, 2, 0)
        face = plate([start, end, (x1, 2, height), (x0, 0, height)])
        webs[face] = (start, end)
    return project, deck, webs, beams


def _sides(mesh, face):
    sides = set()
    for element in mesh.elements_of_face[face]:
        nodes = mesh.corners_of(element)
        sides.update(frozenset(pair) for pair in zip(nodes, nodes[1:]+nodes[:1]))
    return sides


def _chain(mesh, sides, start, end, axis):
    nodes = sorted(set().union(*sides), key=lambda n: mesh.nodes[n][axis])
    assert len(nodes) >= 2
    assert sides == {frozenset(pair) for pair in zip(nodes, nodes[1:])}
    xyz = np.array([mesh.nodes[n] for n in nodes])
    np.testing.assert_allclose(xyz[[0, -1]], [start, end], atol=1.e-9, rtol=0)
    delta = np.subtract(end, start)
    t = (xyz[:, axis] - start[axis])/delta[axis]
    assert np.all(np.diff(t) > 0)
    np.testing.assert_allclose(xyz, start + t[:, None]*delta, atol=1.e-9, rtol=0)
    return nodes


def _check_frame(mesh, deck, webs, beams, layout):
    assert mesh.automatic_beam_connections == 4
    assert set(mesh.elements_of_face) == {deck, *webs}
    assert set(mesh.elements_of_edge) == set(beams)
    deck_sides = _sides(mesh, deck)
    # Independent analytic normals, one vote per incident shell cell.
    normals = {deck: np.array([0., 0., 1.])}
    for face, (start, end) in webs.items():
        normal = np.cross(np.subtract(end, start), [0., 0., 1.])
        normals[face] = normal / np.linalg.norm(normal)
    sums = {}
    for face, elements in mesh.elements_of_face.items():
        for element in elements:
            for node in mesh.corners_of(element):
                sums[node] = sums.get(node, 0.) + normals[face]
    links = {link.beam_node: link for link in mesh.couplings.values()}
    assert len(links) == len(mesh.couplings) == sum(len(mesh.offset_nodes_of_edge[e]) for e in beams)
    for edge in beams:
        chain = mesh.nodes_of_edge[edge]
        offsets = mesh.offset_nodes_of_edge[edge]
        assert len(offsets) == len(chain) > 2
        assert {frozenset(pair) for pair in zip(chain, chain[1:])} <= deck_sides
        assert {frozenset(pair) for pair in zip(offsets, offsets[1:])} == {
            frozenset(mesh.beams[e]) for e in mesh.elements_of_edge[edge]}
        for node, offset in zip(chain, offsets):
            link = links[offset]
            foot = np.dot(link.weights, [mesh.nodes[n] for n in link.plate_nodes])
            np.testing.assert_allclose(foot, mesh.nodes[node], atol=1.e-9, rtol=0)
            expected = .05 * sums[node] / np.linalg.norm(sums[node])
            np.testing.assert_allclose(link.eccentricity, expected, atol=1.e-9, rtol=0)
            assert link.eccentricity[2] > 0
            np.testing.assert_allclose(np.linalg.norm(link.eccentricity), .05, atol=1.e-9, rtol=0)
            np.testing.assert_allclose(mesh.nodes[offset], foot + link.eccentricity, atol=1.e-9, rtol=0)

    seams = []
    for face, (start, end) in webs.items():
        nodes = _chain(mesh, deck_sides & _sides(mesh, face), start, end, axis=1)
        seams.append(set(nodes))
        for edge, node in zip(beams, (nodes[0], nodes[-1])):
            assert node in mesh.nodes_of_edge[edge]

    (a, b, h), (c, d, k) = FRAMES[layout]
    shared = set.intersection(*(_sides(mesh, f) for f in webs))
    if (a-c)*(b-d) > 0:
        assert mesh.automatic_intersections == 2
        assert not shared and seams[0].isdisjoint(seams[1])
    else:
        assert mesh.automatic_intersections == 3
        t = (c-a)/((b-a)-(d-c))
        point = (a+t*(b-a), 2*t)
        vertical = _chain(mesh, shared, (*point, 0.), (*point, min(h, k)), axis=2)
        assert seams[0] & seams[1] == {vertical[0]}


CASES = [
    (layout, size, strategy)
    for layout, sizes in (("converging", (.25,)), ("diverging", (.25, .32)),
                          ("cross", (.25, 1/3, .5)), ("offset_cross", (.25, 1/3, .5)))
    for size in sizes
    for strategy in ("auto", "quad_first")
]


@pytest.mark.parametrize("layout,size,strategy", CASES)
def test_skew_webs_and_stiffeners_publish(layout, size, strategy):
    project, deck, webs, beams = _frame(layout)
    app = Workbench(project, mesh_task_manager_factory=lambda: MeshTaskManager(executor="process"))
    policy = dict(minimum_angle=15., maximum_angle=150.,
                  maximum_aspect_ratio=4., maximum_warpage=.1)
    try:
        job = app.generate_mesh_async(size, strategy=strategy, quality_policy=policy,
                                      automation=MeshAutomationOptions())
        deadline = monotonic() + 90
        while app.mesh_task_manager.busy and monotonic() < deadline:
            app._poll_mesh_jobs()
            sleep(.05)
        assert not app.mesh_task_manager.busy
        app._poll_mesh_jobs()
        record = app.project.mesh_records[job.id]
        if record.status == "failed":
            assert not record.mesh_hash and app.project.mesh_numbering.active_mesh_id is None
        assert record.status == "completed", record.diagnostics
        assert record.mesh_hash and app.mesh_record_id == job.id
        assert app.project.mesh_numbering.active_mesh_id == job.id
        mesh = app.mesh
        _check_frame(mesh, deck, webs, beams, layout)
        q5 = mesh.hybrid_diagnostics["q5"]
        assert q5.get("previous_worker_calls", 0) + q5["worker_calls"] <= 8
        report = validate_mesh_quality(app.project.geometry, mesh, quality_options={"quality_policy": policy})
        assert report["growth_limit"] == 1.5
        print(job.id, record.mesh_hash, app.status, report["maximum_adjacent_element_growth"],
              q5.get("previous_worker_calls", 0) + q5["worker_calls"], flush=True)
        assert report["accepted"] and report["maximum_adjacent_element_growth"] <= 1.5
    finally:
        app.workbench.close()
