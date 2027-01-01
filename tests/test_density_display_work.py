"""Density display uses exact mesh corners and bounds its temporary work."""
import colorsys

import numpy as np

from anyfem.application.controller import default_project
from anyfem.presentation.colour_modes import colour_scene
from anyfem.ui.scene import build_mesh_scene
from anymesher.mesh import Mesh


def test_mixed_density_matches_polygon_oracle_and_batches_cross_products(monkeypatch):
    project = default_project()
    rng = np.random.default_rng(47)
    nodes, quads, tris = {}, {}, {}
    expected = []
    for i in range(93):
        ids = tuple(range(1 + i * 8, 9 + i * 8))
        for node in ids:
            nodes[node] = rng.normal(size=3)
        # Include quadratic nodes which are not part of the area.
        if i % 3:
            quads[i+1] = ids
            corners = ids[:4]
        else:
            tris[i+1] = ids[:6]
            corners = ids[:3]
        p = np.asarray([nodes[node] for node in corners], dtype=float)
        area = .5 * np.linalg.norm(np.sum(np.cross(p, np.roll(p, -1, axis=0)), axis=0))
        expected.append(float(np.sqrt(area)))
    mesh = Mesh(nodes=nodes, quads=quads, tris=tris)
    scene = build_mesh_scene(project, mesh)
    calls = []
    cross = np.cross

    def count(*args, **kwargs):
        calls.append(args[0].shape)
        return cross(*args, **kwargs)

    monkeypatch.setattr(np, "cross", count)
    result = colour_scene(scene, project, "density", mesh=mesh)
    low, high = min(expected), max(expected)

    def rgb(size):
        fraction = (size - low) / (high - low)
        return "#%02x%02x%02x" % tuple(round(x * 255) for x in
                                       colorsys.hsv_to_rgb((1 - fraction) * .65, .7, .86))

    assert result.faces[0].colors == list(map(rgb, expected))
    assert result.legend["entries"] == [
        (project.units.format(size, "length", precision=4), rgb(size))
        for size in np.linspace(low, high, 7)]
    assert len(calls) <= 2
    # A later invocation must see changed input, including off-plane motion.
    nodes[1][2] += 100
    changed = colour_scene(scene, project, "density", mesh=mesh)
    assert changed.legend != result.legend and changed.faces[0].colors != result.faces[0].colors


def test_density_only_formats_legend_labels_and_limits_batch_size(monkeypatch):
    project = default_project()
    nodes = {i: np.array([x, y, 0.]) for i, (x, y) in enumerate(
        ((0., 0.), (2., 0.), (2., 2.), (0., 2.)), 1)}
    mesh = Mesh(nodes=nodes, quads={i: (1, 2, 3, 4) for i in range(1, 4201)})
    scene = build_mesh_scene(project, mesh)
    units = type(project.units)
    old = units.format
    calls = []

    def spy(self, *args, **kwargs):
        calls.append(args)
        return old(self, *args, **kwargs)

    monkeypatch.setattr(units, "format", spy)
    shapes = []
    cross = np.cross
    def check_size(first, second):
        shapes.append(first.shape)
        return cross(first, second)
    monkeypatch.setattr(np, "cross", check_size)
    result = colour_scene(scene, project, "density", mesh=mesh)
    assert result.legend["entries"] == [("2 m", result.faces[0].colors[0])]
    assert len(calls) <= 3
    assert shapes == [(4096, 4, 3), (104, 4, 3)]
    assert len(set(result.faces[0].colors)) == 1
