"""Hidden entities, notes and moving frames keep the displayed contour."""
from types import SimpleNamespace

import numpy as np
import pytest

from anyfem.post.fields import Field
from anyfem.presentation.retained_results import prepare_warm_field, scalar_values
from anyfem.presentation.viewport import SceneViewport
from anyfem.ui.scene import FacePatch, MeshEntityRef, Polyline, Scene, _ramp_color
from anymesher.mesh import Mesh

PALETTES = [((0., "#000000"), (1., "#ffffff")),
            ((0., "#0000ff"), (.35, "#00ff7f"), (.6, "#ffff00"), (1., "#ff0000"))]


def model(count=40):
    mesh = Mesh()
    for node in range(1, 4 * count + 1):
        mesh.nodes[node] = (float(node % 7), float(node % 5), 0.)
    for eid in range(1, count + 1):
        nodes = tuple(range(4 * eid - 3, 4 * eid + 1))
        if eid % 5 == 0:
            mesh.beams[eid] = nodes[:2]
        elif eid % 3 == 0:
            mesh.tris[eid] = nodes[:3]
        else:
            mesh.quads[eid] = nodes
    return mesh


def drawing(mesh, field):
    shells = sorted(mesh.shells)
    square = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.]])
    patch = FacePatch(None, [square.copy() for _ in shells], ["#123456"] * len(shells),
                      polygon_owners=[(MeshEntityRef("element", eid),) for eid in shells])
    lines = [Polyline(MeshEntityRef("element", eid), square[:2].copy(), color="#234567") for eid in sorted(mesh.beams)]
    return Scene(faces=[patch], lines=lines, result_field=field, result_mesh=mesh,
                 result_scalar_range=(-2., 3.), result_colormap=PALETTES[0])


def fields(mesh):
    rng = np.random.default_rng(8)
    ids = [*mesh.shells, *mesh.beams]
    element = {eid: float(v) for eid, v in zip(ids, rng.normal(size=len(ids)) * 2.5)}
    for eid in ids[::7]:
        del element[eid]
    element[ids[1]] = np.nan
    node = {n: float(v) for n, v in zip(mesh.nodes, rng.normal(size=len(mesh.nodes)) * 2.5)}
    for n in list(node)[::23]:
        del node[n]
    return Field("s", "Pa", element_values=element), Field("u", "m", node_values=node)


@pytest.mark.parametrize("palette", PALETTES)
@pytest.mark.parametrize("which", [0, 1])
def test_array_colours_equal_the_colour_of_each_element(which, palette):
    from anyfem.presentation.retained_results import element_display_colors
    mesh = model()
    field = fields(mesh)[which]
    low, high = -2., 3.
    ids = np.array([*sorted(mesh.shells), *sorted(mesh.beams)])
    expected = {}
    for eid in ids.tolist():
        if which == 0:
            value = field.element_values.get(eid, np.nan)
        else:
            nodes = mesh.shells.get(eid) or mesh.beams[eid]
            value = float(np.mean([field.node_values.get(n, np.nan) for n in nodes]))
        if np.isfinite(value):
            expected[eid] = _ramp_color((value - low) / (high - low), palette)
    assert element_display_colors(field, mesh, palette, low, high - low, 1.) == expected
    scene = drawing(mesh, field)
    batches = (np.array(sorted(mesh.shells)), np.array(sorted(mesh.beams)))
    prepare_warm_field(field, scene, (b"g", [], batches, mesh, (None, None)), limits=(low, high), colormap=palette)
    _key, scalars, (faces, lines) = field._display_buffers
    for ids_, values in zip(batches, scalars):
        assert values.tobytes() == scalar_values(field, mesh, ids_).tobytes()
    shells, beams = sorted(mesh.shells), sorted(mesh.beams)
    assert {e: c for e, c in zip(shells, faces[0][1]) if e in expected} == {e: expected[e] for e in shells if e in expected}
    assert {e: c for e, (_i, c) in zip(beams, lines) if e in expected} == {e: expected[e] for e in beams if e in expected}


def test_shown_again_after_a_switch_draws_the_current_component():
    mesh = model()
    first, second = fields(mesh)[0], Field("t", "Pa", element_values={eid: 1. for eid in [*mesh.shells, *mesh.beams]})
    complete = drawing(mesh, first)
    visible = complete.copy()
    visible.faces = []

    class View(SceneViewport):
        active_backend = "gpu"
        visibility = SimpleNamespace(hidden={("element", eid) for eid in mesh.shells})
        _draw_legend = lambda self, *args: None

        def __init__(self):
            self._scene, self._visibility_scene = visible, complete
            self._retained_result = (b"g", (), (), mesh, ())
            self._interaction_scene = self._visibility_interaction_scene = object()  # sampled from the first contour
            self.canvas = self._retained_result_canvas = SimpleNamespace(redraw=lambda: None)

    view = View()
    prepare_warm_field(second, visible, view._retained_result, limits=(-2., 3.), colormap=PALETTES[0])
    assert view.update_result_field(second, scalar_range=(-2., 3.), colormap=PALETTES[0], legend={"title": "t"})
    assert view._interaction_scene is None and view._visibility_interaction_scene is None
    shown = view._visibility_scene
    assert shown.result_field.name == "t"
    from anyfem.presentation.retained_results import refresh_scene_colors
    refresh_scene_colors(shown)
    assert shown.legend == {"title": "t"}
    colour = _ramp_color(3. / 5., PALETTES[0])
    assert set(shown.faces[0].colors) == {colour} and {line.color for line in shown.lines} == {colour}
    assert set(complete.faces[0].colors) == {"#123456"}  # the earlier scene is not edited


def test_qt_view_passes_the_topology_identity_so_frames_move_buffers(monkeypatch):
    pytest.importorskip("PySide6")
    from anyfem.presentation.visibility import SelectionVisibility
    from anyfem.ui.qt.viewport import QtViewport
    mesh = model()
    scene = drawing(mesh, fields(mesh)[0])
    scene._prepared_result_batches, scene._retained_topology_key = object(), b"topology"
    seen = []
    monkeypatch.setattr(SceneViewport, "show", lambda self, visible, **options: seen.append(visible))
    instance = QtViewport.__new__(QtViewport)
    instance.__dict__.update(_window=SimpleNamespace(project=SimpleNamespace(document_id="d"), mesh=None, active_job_id=None), _visibility_mesh=None,
                             _visibility_job=None, _visibility_scene=None, _visibility_interaction_scene=None,
                             visibility=SelectionVisibility())
    QtViewport.show(instance, scene)
    assert seen[0]._retained_topology_key == b"topology"


def test_notes_of_other_results_do_not_visit_the_model():
    pytest.importorskip("PySide6")
    from anyfem.ui.qt import presentation_controls as controls
    owner = next(value for value in vars(controls).values() if isinstance(value, type) and "update_annotations" in vars(value))

    class Untouched(list):
        def __iter__(self):
            pytest.fail("the polygons were visited")

    field = Field("s", "Pa", element_values={1: 1.})
    scene = SimpleNamespace(result_field=field, faces=Untouched(), lines=Untouched())
    app = SimpleNamespace(viewport=SimpleNamespace(_scene=scene, canvas=object()),
                          panels={"Results": SimpleNamespace(component=SimpleNamespace(text=lambda: "c"))},
                          project=SimpleNamespace(presentation={}))
    panel = SimpleNamespace(app=app, annotations_visible=SimpleNamespace(isChecked=lambda: True))
    owner.update_annotations(panel)
    app.project.presentation = {"annotations": [dict(field="other", unit="Pa", component="c", pins=[1]),
                                                dict(field="s", unit="Pa", component="c", pins=[1], hidden=True)]}
    owner.update_annotations(panel)


def test_qt_visibility_does_not_keep_a_refused_frame(monkeypatch):
    pytest.importorskip("PySide6")
    from anyfem.presentation.visibility import SelectionVisibility
    from anyfem.ui.qt.viewport import QtViewport
    mesh = model()
    earlier, refused = object(), drawing(mesh, fields(mesh)[0])

    def show(self, visible, **options):
        error = ValueError("coordinates")
        error._frame_unmoved = True
        raise error

    monkeypatch.setattr(SceneViewport, "show", show)
    instance = QtViewport.__new__(QtViewport)
    instance.__dict__.update(_window=SimpleNamespace(project=SimpleNamespace(document_id="d"), mesh=None, active_job_id=None),
                             _visibility_mesh=None, _visibility_job=None, _visibility_scene=earlier,
                             _visibility_interaction_scene=earlier, visibility=SelectionVisibility())
    with pytest.raises(ValueError):
        QtViewport.show(instance, refused)
    assert instance._visibility_scene is earlier and instance._visibility_interaction_scene is earlier
