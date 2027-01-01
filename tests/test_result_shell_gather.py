"""Coordinate batching must preserve the complete shell drawing and saved node order."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from anymesher.mesh import Mesh

from anyfem.post.fields import Field
from anyfem.ui import scene


def shell():
    return Mesh(nodes={n: np.array([n, -n, 0.]) for n in (50, 7, 2, 9, 1)},
                quads={32: (7, 2, 1, 9, 50, 2, 7, 1), 23: (1, 7, 9, 50)},
                tris={11: (1, 7, 50)}, elements_of_face={4: [32, 23]})


def display(mesh, positions, *, nodes=False):
    field = Field("sx", "Pa", element_values={32: 4., 23: 9., 11: np.nan})
    shape = SimpleNamespace(built=SimpleNamespace(mesh=mesh), deformed_positions=lambda scale: positions)
    return scene.build_result_scene(shape, values=field, show_nodes=nodes)


@pytest.mark.parametrize("mixed", [False, True])
def test_first_result_gathers_shells_in_display_order_and_owns_the_positions(monkeypatch, mixed):
    mesh = shell()
    mesh.quads[32] = list(map(np.int64, mesh.quads[32]))
    if mixed:
        mesh.elements_of_face[4] = [11, 32, 23, 914, 11]
    points = np.arange(30, dtype=float).reshape(5, 6)[:, ::2]
    points[1, 0] = -0.
    original = points.copy()
    reference = display(mesh, points.tolist())
    gathered = Mock(wraps=scene._result_polygons)
    monkeypatch.setattr(scene, "_result_polygons", gathered)
    drawing = display(mesh, points)
    assert gathered.call_count == 1
    patch, expected = drawing.faces[0], reference.faces[0]
    assert drawing.legend == reference.legend
    assert patch.polygon_node_ids == expected.polygon_node_ids
    assert all(type(row) is tuple and all(type(n) is int for n in row) for row in patch.polygon_node_ids)
    assert patch.polygon_owners == expected.polygon_owners
    assert patch.colors == expected.colors
    for actual, wanted in zip(patch.polygons, expected.polygons, strict=True):
        assert (actual.dtype, actual.shape, actual.tobytes()) == (wanted.dtype, wanted.shape, wanted.tobytes())
    patch.polygons[0][:] = 1.
    assert original.tobytes() == points.tobytes()
    np.testing.assert_array_equal(patch.polygons[-1], expected.polygons[-1])
    points[0, 1] = 33.
    assert 33. in display(mesh, points).faces[0].polygons[0][:, 1]


def test_gather_is_bounded_and_never_reuses_a_repeated_polygon():
    mesh = shell()
    mesh.elements_of_face[4] = [32] * 4100
    patch = display(mesh, np.arange(15.).reshape(5, 3)).faces[0]
    assert len(patch.polygons) == len(patch.polygon_owners) == 4100
    assert patch.polygons[0].base is patch.polygons[1].base
    assert not np.shares_memory(*patch.polygons[:2])
    assert patch.polygons[0].base is not patch.polygons[-1].base


def test_custom_corner_method_markers_and_missing_nodes(monkeypatch):
    mesh = shell()
    positions = np.arange(15.).reshape(5, 3)
    mesh.quads[32] = (1, 7, 2, 99)
    with pytest.raises(KeyError, match="99"):
        display(mesh, positions)
    monkeypatch.setattr(scene, "_result_polygons", lambda *args: pytest.fail("custom corners batched"))
    mesh.corners_of = lambda eid: [1, 9, 2]
    assert display(mesh, positions).faces[0].polygon_node_ids == [(1, 9, 2)] * 2
    assert len(display(mesh, positions, nodes=True).points) == 5


@pytest.mark.parametrize("ids", [[1, 2, 7, 9, 50], [50, 1, 7, 7, 2], [50, 7], []])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_saved_displacements_use_aligned_rows_only_for_exact_node_order(ids, dtype, monkeypatch):
    mesh = shell()
    values = np.arange(len(ids) * 3, dtype=dtype).reshape(-1, 3)
    desc = SimpleNamespace(provenance={}, components=("uy", "ux", "uz"))
    stored = SimpleNamespace(descriptor=desc, read=lambda i: values, root_frame_index=int)
    dataset = SimpleNamespace(field_keys={"displacement"}, table_keys={"displacement_node_ids"},
                              field=lambda name: stored, table=lambda name: ids)
    ordered = sorted(mesh.nodes)
    rows = dict(zip(ids, values))
    # Scaling before promotion to double would round the lower-precision fields.
    scale = 1.1
    expected = np.stack([
        mesh.nodes[n] + scale * np.asarray(rows.get(n, np.zeros(3)), dtype=float)[[1, 0, 2]]
        for n in ordered
    ])
    if ids == ordered:
        monkeypatch.setattr(np, "fromiter", lambda *a, **k: pytest.fail("remapped aligned rows"))
    actual = scene.persisted_display_positions(dataset, mesh, "sx", desc, scale=scale)
    assert actual.tobytes() == expected.tobytes()
