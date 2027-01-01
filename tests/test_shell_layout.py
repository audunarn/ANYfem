"""Mesh switching must reflect current coordinates, groups and pick owners."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from anymesher.mesh import Mesh
from anyfem.application.controller import default_project
from anyfem.application import workflow
from anyfem.presentation.colour_modes import colour_scene
from anyfem.ui.scene import build_mesh_scene


class Workbench:
    show_mesh = workflow.WorkbenchWorkflow.show_mesh
    _colour_model_scene = workflow.WorkbenchWorkflow._colour_model_scene
    _model_colour_mode = "default"

    def __init__(self):
        self.project = default_project()
        geometry = self.project.geometry
        xy = [(0, 0), (2, 0), (2, 1), (0, 1), (3, 0)]
        self.owner = geometry.add_plate([geometry.add_point(x, y, 0.) for x, y in xy[:4]])
        self.mesh = Mesh(
            nodes={i: np.array([x, y, 0.]) for i, (x, y) in enumerate(xy, 1)},
            quads={70: (1, 2, 3, 4), 12: (1, 2, 3, 4, 2, 3, 4, 1)},
            tris={19: (2, 5, 3)}, elements_of_face={self.owner: [70, 12]})
        self.mesh._anyfem_mesh_record_id = "first"
        self.viewport = SimpleNamespace(
            visualization=SimpleNamespace(show_beam_sections=False, show_mesh_nodes=False),
            show=lambda scene: setattr(self, "shown", scene))

    def _with_attributes(self, scene):
        return scene

    def _update_view_label(self):
        pass

    def check(self):
        self.show_mesh()
        reference = build_mesh_scene(
            self.project, self.mesh, show_beam_sections=False,
            show_nodes=self.viewport.visualization.show_mesh_nodes)
        expected = colour_scene(reference, self.project, self._model_colour_mode, mesh=self.mesh)
        assert self._view_mode == "mesh" and self.shown.show_element_edges
        assert self.shown.legend == expected.legend
        assert [p.ref for p in self.shown.points] == [p.ref for p in expected.points]
        for actual, prior in zip(self.shown.faces, expected.faces, strict=True):
            assert actual.colors == prior.colors
            assert actual.outline == prior.outline and actual.ref == prior.ref
            assert actual.polygon_owners == prior.polygon_owners
            for p, q in zip(actual.polygons, prior.polygons, strict=True):
                assert (p.dtype, p.shape, p.tobytes()) == (q.dtype, q.shape, q.tobytes())


def test_show_mesh_retains_only_layout_and_rereads_mutable_positions(monkeypatch):
    app = Workbench()
    app.check()
    previous = app.shown.faces[0]
    p = previous.polygons[0]
    p[:] = 99.
    previous.colors[0] = "#abcdef"
    previous.polygon_owners.clear()
    app.mesh.nodes[1][2] = 3.5
    slow = Mock(wraps=workflow.build_mesh_scene)
    monkeypatch.setattr(workflow, "build_mesh_scene", slow)
    app.check()
    assert not slow.called
    assert app.shown.faces[0].polygons[0][0, 2] == 3.5
    assert np.all(p == 99.)
    assert not np.shares_memory(app.shown.faces[0].polygons[0], app.mesh.nodes[1])


def test_same_mesh_invalidates_layout_on_each_topology_or_ownership_change():
    app = Workbench()
    app.check()
    for operation in (
        lambda: app.mesh.quads.update({12: (4, 3, 2, 1)}),
        lambda: app.mesh.elements_of_face[app.owner].reverse(),
        lambda: setattr(app.mesh, "_anyfem_mesh_record_id", "second"),
        lambda: setattr(app.mesh, "nodes", dict(reversed(app.mesh.nodes.items()))),
        lambda: app.mesh.elements_of_face.update({999: app.mesh.elements_of_face.pop(app.owner)}),
        lambda: setattr(app, "project", default_project()),
        lambda: app.mesh.elements_of_face.update({app.owner: [12]}),
        lambda: app.mesh.tris.clear(),
    ):
        operation()
        app.check()
    app.mesh.nodes.pop(4)
    with pytest.raises(KeyError):
        app.show_mesh()


def test_repeated_density_reuses_sizes_until_coordinates_or_corners_change(monkeypatch):
    app = Workbench()
    app._model_colour_mode = "density"
    app.check()
    initial = app.shown.legend
    cross = Mock(wraps=np.cross)
    monkeypatch.setattr(np, "cross", cross)
    app._model_colour_mode = "default"
    app.show_mesh()
    app._model_colour_mode = "density"
    app.show_mesh()
    assert not cross.called and app.shown.legend == initial
    app.mesh.nodes[2][2] = 7.
    app.show_mesh()
    assert cross.called and app.shown.legend != initial
    app.check()
    app.mesh.quads[70] = (2, 5, 3, 1)
    app.check()


def test_non_native_input_and_node_display_keep_the_full_builder(monkeypatch):
    app = Workbench()
    app.check()
    slow = Mock(wraps=workflow.build_mesh_scene)
    monkeypatch.setattr(workflow, "build_mesh_scene", slow)
    app.viewport.visualization.show_mesh_nodes = True
    app.check()
    assert app.shown.points
    app.viewport.visualization.show_mesh_nodes = False
    app.mesh.nodes[1] = app.mesh.nodes[1].astype(np.float32)
    app.check()
    app.mesh.nodes[1] = app.mesh.nodes[1].astype(float)
    app.mesh.elements_of_face[app.owner].append(19)  # mixed polygon widths
    app.check()
    app.mesh.elements_of_face[app.owner].pop()
    native = app.mesh.corners_of
    monkeypatch.setattr(app.mesh, "corners_of", lambda element: native(element)[::-1])
    app.check()
    assert slow.call_count == 4


def test_retained_shells_reuse_only_unchanged_frozen_owner_rows(monkeypatch):
    from anyfem.presentation import retained_scene
    from anyfem.presentation.viewport import SceneViewport

    app = Workbench()
    view = SceneViewport()
    view.initialize_state(None)
    view._commercial_selection = True
    view.canvas = SimpleNamespace(add_recolorable_faces=Mock(), set_mesh_opacity=Mock())
    digest = Mock(wraps=retained_scene._ownership_digest)
    monkeypatch.setattr(retained_scene, "_ownership_digest", digest)
    app.show_mesh()
    key = retained_scene._shell_key(view, app.shown)
    assert key is not None
    view._retained_scene = (view.canvas, key, None, None)
    app.show_mesh()
    patch = app.shown.faces[0]
    patch.colors[0] = "#803011"
    colored = retained_scene._shell_key(view, app.shown)
    assert colored != key and key.content == colored.content
    patch.polygons[0][0, 0] += 0.25
    moved = retained_scene._shell_key(view, app.shown)
    assert moved.content[0] != key.content[0] and moved.content[1] == key.content[1]
    assert digest.call_count == 1

    # Model and Results replace the active scene. Only the packed CPU owner
    # table survives. A return to Mesh should use it with fresh coordinates.
    retained_scene.submit_shells(view, app.shown, moved)
    packed = view.canvas.add_recolorable_faces.call_args.kwargs["bindings"]
    view._retained_scene = None
    app.show_mesh()
    patch = app.shown.faces[0]
    returned = retained_scene._shell_key(view, app.shown)
    assert returned == key and digest.call_count == 1
    retained_scene.submit_shells(view, app.shown, returned)
    assert view.canvas.add_recolorable_faces.call_args.kwargs["bindings"] is packed
    patch.polygon_owners.reverse()
    reordered = retained_scene._shell_key(view, app.shown)
    assert digest.call_count == 2 and reordered.content[1] != key.content[1]
    patch.polygon_owners[0] = ()
    assert retained_scene._shell_key(view, app.shown) is None
    app.mesh._anyfem_mesh_record_id = "changed"
    app.show_mesh()
    assert retained_scene._shell_key(view, app.shown).content[1] != key.content[1]


def test_display_layout_does_not_retain_mesh_or_arrays():
    import gc
    import weakref
    app = Workbench()
    app._model_colour_mode = "density"
    app.show_mesh()
    mesh = weakref.ref(app.mesh)
    point = weakref.ref(app.mesh.nodes[1])
    polygon = weakref.ref(app.shown.faces[0].polygons[0])
    app.shown = app.mesh = None
    gc.collect()
    assert mesh() is None and point() is None and polygon() is None
