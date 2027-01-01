"""Shell owner reuse must not retain mutable meshes or polygons."""
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from anyfem.application.controller import default_project
from anyfem.ui.scene import build_mesh_scene
from anymesher.mesh import Mesh


def test_draw_and_pick_use_the_same_corner_read(monkeypatch):
    from types import SimpleNamespace
    from anyfem.ui.scene import build_result_scene
    from anyfem.post.fields import Field
    mesh = Mesh(nodes={i: np.array([x, y, 0.]) for i, (x, y) in enumerate(
        ((0., 0.), (1., 0.), (1., 1.), (0., 1.), (2., 0.)), 1)},
        quads={10: (1, 2, 3, 4)}, tris={11: (2, 5, 3)}, elements_of_face={9: [10, 11]})
    shape = SimpleNamespace(built=SimpleNamespace(mesh=mesh),
                            deformed_positions=lambda scale: mesh.node_positions())
    calls = []
    corners = mesh.corners_of

    def read(eid):
        calls.append(eid)
        return corners(eid)

    monkeypatch.setattr(mesh, "corners_of", read)
    scene = build_result_scene(shape, values=Field("sx", "Pa", element_values={10: 5., 11: 7.}))
    assert calls == [10, 11]
    patch = scene.faces[0]
    assert patch.polygon_node_ids == [(1, 2, 3, 4), (2, 5, 3)]
    for polygon, nodes in zip(patch.polygons, patch.polygon_node_ids):
        np.testing.assert_array_equal(polygon, [mesh.nodes[node] for node in nodes])


def test_shell_references_reuse_only_identical_mesh_and_element_ids():
    project = default_project()
    mesh = Mesh(nodes={i: np.array([x, y, 0.]) for i, (x, y) in enumerate(
        ((0., 0.), (1., 0.), (1., 1.), (0., 1.), (2., 0.)), 1)},
        quads={10: (1, 2, 3, 4)}, tris={11: (2, 5, 3)}, elements_of_face={9: [10]})
    mesh._anyfem_mesh_record_id = "original"
    first = build_mesh_scene(project, mesh)
    mesh.nodes[1][2] = 1.
    second = build_mesh_scene(project, mesh)
    for before, after in zip(first.faces, second.faces):
        assert before.polygon_owners is not after.polygon_owners
        assert before.polygons[0] is not after.polygons[0]
        for old, new in zip(before.owners_for_polygon(0), after.owners_for_polygon(0)):
            assert old is new
            with pytest.raises(FrozenInstanceError):
                new.id = 3
    assert first.faces[0].polygons[0][0, 2] == 0.
    assert second.faces[0].polygons[0][0, 2] == 1.
    mesh._anyfem_mesh_record_id = "replacement"
    mesh.elements_of_face[9] = [11]
    changed = build_mesh_scene(project, mesh)
    for patch, eid in zip(changed.faces, (11, 10), strict=True):
        element, face = patch.owners_for_polygon(0)
        assert element.id == eid and face.id == (eid, 0)
        assert element.mesh_id == face.mesh_id == "replacement"
