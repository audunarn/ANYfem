"""Hidden entities, notes and later frames keep the displayed contour."""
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


def test_switch_reserves_the_buffers_of_the_new_field():
    from anyfem.presentation.retained_results import _publish_buffers, scalar_values, switched_scalar_bytes
    mesh = model()
    ids = np.array(sorted(mesh.shells), dtype=np.int64)
    corners = tuple(node for eid in ids for node in mesh.shells[int(eid)])
    retained = (b"g", [], (ids, ids), mesh, (corners, None))
    nodal = Field("ux", "m", node_values={node: 1. for node in mesh.nodes})
    element = Field("s", "Pa", element_values={int(eid): 1. for eid in ids})
    for field in (nodal, element):
        _publish_buffers(field, retained, tuple(scalar_values(field, mesh, ids) for _ in range(2)), ([], []), True)
        published = [values if nodes is None else nodes for values, nodes in
                     zip(field._display_buffers[1], field._display_node_buffers)]
        assert switched_scalar_bytes(field, retained) == sum(np.asarray(v, np.float32).nbytes for v in published)
    assert switched_scalar_bytes(nodal, retained) > switched_scalar_bytes(element, retained)


def test_a_component_is_drawn_anew_while_entities_are_hidden():
    mesh = model()
    first, second = fields(mesh)[0], Field("t", "Pa", element_values={eid: 1. for eid in [*mesh.shells, *mesh.beams]})
    complete = drawing(mesh, first)
    visible = complete.copy()

    class View(SceneViewport):
        active_backend = "gpu"
        visibility = SimpleNamespace(hidden={("element", 1)})

        def __init__(self):
            self._scene, self._visibility_scene = visible, complete
            self._retained_result = (b"g", (), (), mesh, ())
            self.canvas = self._retained_result_canvas = SimpleNamespace(redraw=lambda: None)

    view = View()
    # Show all restores the complete scene, which would keep the first contour.
    assert view.update_result_field(second, scalar_range=(-2., 3.), colormap=PALETTES[0], legend={}) is False
    assert view._scene is visible and view._visibility_scene is complete


def qt_view(**state):
    pytest.importorskip("PySide6")
    from anyfem.presentation.visibility import SelectionVisibility
    from anyfem.ui.qt.viewport import QtViewport
    instance = QtViewport.__new__(QtViewport)
    instance.__dict__.update(_window=SimpleNamespace(project=SimpleNamespace(document_id="d"), mesh=None, active_job_id=None),
                             _visibility_mesh=None, _visibility_job=None, _visibility_scene=None,
                             _visibility_interaction_scene=None, visibility=SelectionVisibility(), **state)
    return instance


def test_qt_draws_every_frame_as_a_new_model(monkeypatch):
    mesh = model()
    scene = drawing(mesh, fields(mesh)[0])
    prepared = scene._prepared_result_batches = object()
    scene._retained_topology_key = b"topology"
    seen = []
    monkeypatch.setattr(SceneViewport, "show", lambda self, visible, **options: seen.append(visible))
    instance = qt_view()
    type(instance).show(instance, scene)
    assert seen[0]._prepared_result_batches is prepared
    assert "_retained_topology_key" not in seen[0].__dict__


def test_the_batches_left_after_hiding_are_charged_and_drawn(monkeypatch):
    from any3dview.selection import PickBinding, PickOwner
    from anyfem.presentation.retained_results import drawn_scalar_bytes, prepare, scalar_buffer_bytes
    from anyfem.presentation.visualization import VisualizationStyle
    mesh = Mesh()
    mesh.nodes.update({1: (0., 0., 0.), 2: (1., 0., 0.), 3: (1., 1., 0.), 4: (0., 1., 0.)})
    mesh.quads.update({eid: (1, 2, 3, 4) for eid in range(1, 51)})
    mesh.beams[51] = (1, 2)
    square = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
    owner = lambda eid: MeshEntityRef("element", eid)
    scene = Scene(faces=[FacePatch(None, [square.copy() for _ in mesh.quads], ["#123456"] * 50,
                                   polygon_owners=[(owner(eid),) for eid in mesh.quads],
                                   polygon_node_ids=[mesh.quads[eid] for eid in mesh.quads]),
                         FacePatch(owner(51), [square + 1.], ["#234567"])],
                  result_field=Field("u", "m", node_values=dict.fromkeys(mesh.nodes, 1.)), result_mesh=mesh,
                  result_scalar_range=(0., 2.), result_colormap=PALETTES[0])
    view = qt_view(_visualization=VisualizationStyle(), _commercial_selection=True,
                   _selection_api={"PickOwner": PickOwner, "PickBinding": PickBinding})
    complete = prepare(view, scene)
    size = lambda batches: sum(scalar_buffer_bytes(batch) for batch, _options in batches[1])
    assert drawn_scalar_bytes(view, scene, complete) == size(complete)
    view.visibility.hidden = {("element", 51)}
    charged = drawn_scalar_bytes(view, scene, complete)
    seen = []
    monkeypatch.setattr(SceneViewport, "show", lambda self, visible, **options: seen.append(visible))
    type(view).show(view, scene)
    assert charged == size(seen[0]._prepared_result_batches) > size(complete)
    # Show all draws the complete scene without another reservation.
    view.visibility.hidden = {("element", eid) for eid in range(2, 52)}
    assert drawn_scalar_bytes(view, scene, complete) == size(complete)
    # Element IDs hidden in another result do not concern this one.
    view._window.active_job_id = "next"
    assert drawn_scalar_bytes(view, scene, complete) == size(complete) and len(view.visibility.hidden) == 50
    view.visibility.hidden = {("element", 51)}
    assert drawn_scalar_bytes(view, scene, complete) == size(complete) < charged
    view._window.active_job_id = None
    drawn_scalar_bytes(view, scene, complete)
    # Shown again before it is drawn: those batches are of another view.
    view.visibility.hidden = set()
    type(view).show(view, scene)
    assert "_prepared_result_batches" not in seen[1].__dict__


@pytest.mark.parametrize("nodal", [True, False])
def test_conversion_of_many_small_patches_stays_within_its_estimate(nodal, monkeypatch):
    import tracemalloc
    from anyfem.presentation import retained_results as results
    count, mesh = 6000, Mesh()
    mesh.nodes.update({node: (0., 0., 0.) for node in range(1, count + 3)})
    mesh.tris.update({eid: (eid, eid + 1, eid + 2) for eid in range(1, count + 1)})
    field = (Field("u", "m", node_values={node: float(node) for node in mesh.nodes}) if nodal
             else Field("e", "Pa", element_values={eid: float(eid) for eid in mesh.tris}))
    triangle = np.zeros((3, 3))
    scene = Scene(faces=[FacePatch(MeshEntityRef("element", eid), [triangle], ["#123456"]) for eid in mesh.tris],
                  result_field=field, result_mesh=mesh)
    retained = (b"g", [None], (np.arange(1, count + 1),), mesh, (None,))
    used, native = [], results._prepare_native
    monkeypatch.setattr(results, "_prepare_native", lambda *a, **k: used.append(1) or native(*a, **k))
    tracemalloc.start()
    try:
        results.prepare_warm_field(field, scene, retained, limits=(0., float(count)), colormap=PALETTES[0])
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert used
    assert peak <= results._native_estimate(scene, retained, field)


@pytest.mark.parametrize("nodal", [True, False])
def test_values_and_colours_do_not_depend_on_the_block_size(monkeypatch, nodal):
    from anyfem.presentation import retained_results as results
    mesh = model()
    rng = np.random.default_rng(4)
    field = (Field("n", "m", node_values={node: float(v) for node, v in zip(mesh.nodes, rng.normal(size=len(mesh.nodes)))}) if nodal
             else Field("e", "Pa", element_values={eid: float(v) for eid, v in zip([*mesh.shells, *mesh.beams], rng.normal(size=10**4))}))
    connectivity = results._native_connectivity(mesh)
    ids = np.array([*mesh.shells, *mesh.beams], dtype=np.int64)
    whole = results._element_values(field, connectivity, ids)
    colours = results.element_display_colors(field, mesh, PALETTES[0], -1., 2., 1.)
    seen, original = [], results._element_values
    monkeypatch.setattr(results, "_VALUE_BLOCK", 3)
    assert original(field, connectivity, ids).tobytes() == whole.tobytes()
    monkeypatch.setattr(results, "_element_values", lambda f, c, i: seen.append(len(i)) or original(f, c, i))
    assert results.element_display_colors(field, mesh, PALETTES[0], -1., 2., 1.) == colours and colours
    assert max(seen) <= 3


def test_element_ids_beyond_64_bits_are_coloured_element_by_element():
    from anyfem.presentation import retained_results as results
    mesh, field = Mesh(), Field("e", "Pa", element_values={2**63: 1., 2: 0.})
    mesh.nodes.update({1: (0., 0., 0.), 2: (1., 0., 0.), 3: (0., 1., 0.)})
    mesh.tris.update({2**63: (1, 2, 3), 2: (1, 2, 3)})
    assert results.element_display_colors(field, mesh, PALETTES[0], 0., 1., 1.) is None
    scene = drawing(mesh, field)
    retained = (None, (), (), mesh)
    segments = results._decoded_ramp(PALETTES[0])
    assert results._prepare_native(field, scene, retained, 0., 1., segments, results._native_connectivity(mesh), False) is None
    prepare_warm_field(field, scene, retained, include_scalars=False)


def test_a_conversion_over_the_cap_is_refused_before_the_values_are_read(monkeypatch):
    from anypostfe.errors import WorkingSetError
    from anyfem.ui import scene as scenes
    mesh = model()
    field = Field("n", "m", node_values=dict.fromkeys(mesh.nodes, 1.))
    monkeypatch.setattr(scenes, "display_scaling", lambda *args: pytest.fail("values were read"))
    with pytest.raises(WorkingSetError):
        prepare_warm_field(field, drawing(mesh, field), (None, (), (), mesh), working_bytes=1)


@pytest.mark.filterwarnings("ignore:overflow")
def test_an_overflowing_mean_has_the_colour_of_the_per_element_route():
    from anyfem.presentation import retained_results as results
    mesh = Mesh()
    mesh.nodes.update({1: (0., 0., 0.), 2: (1., 0., 0.)})
    mesh.beams[1] = (1, 2)
    mesh.elements_of_edge[1] = [1]
    field = Field("n", "m", node_values={1: 1e308, 2: 1e308})
    assert results.element_display_colors(field, mesh, PALETTES[0], 0., 1., 1.) is None
    shown = scenes_of_beam(mesh, field)
    assert shown.lines[0].color == PALETTES[0][-1][1]


def scenes_of_beam(mesh, field):
    from anyfem.ui import scene as scenes
    shape = SimpleNamespace(built=SimpleNamespace(mesh=mesh, project=None), deformed_positions=lambda _scale=1.: np.array([mesh.nodes[n] for n in sorted(mesh.nodes)]))
    return scenes.build_result_scene(shape, field="n", values=field, limits=(0., 1.), colormap=PALETTES[0],
                                     show_beam_sections=False)


def test_owners_edited_in_place_are_read_again():
    from anyfem.presentation import retained_results as results
    mesh = model()
    scene = drawing(mesh, Field("e", "Pa", element_values={}))
    before = results._scene_elements(scene)[0][0].tolist()
    assert results._scene_elements(scene)[0][0].tolist() == before
    scene.faces[0].polygon_owners.reverse()
    assert results._scene_elements(scene)[0][0].tolist() == before[::-1]


def test_single_precision_samples_keep_their_own_mean():
    from anyfem.presentation import retained_results as results
    mesh = Mesh()
    mesh.nodes.update({n: (0., 0., 0.) for n in range(1, 5)})
    mesh.quads[1] = (1, 2, 3, 4)
    field = Field("n", "m", node_values=dict(zip(range(1, 5), np.array([1e8, 1., -1e8, 0.], dtype=np.float32))))
    assert results.element_display_colors(field, mesh, PALETTES[0], 0., 1., 1.) is None
    shown = {}
    for cap in (128 * 1024 * 1024, 17000):
        prepare_warm_field(field, drawing(mesh, field), (None, (None,), (np.array([1]),), mesh), limits=(0., 1.),
                           colormap=PALETTES[0], working_bytes=cap)
        shown[cap] = field._display_buffers[1][0].tolist(), field._display_buffers[2][0][0][1]
    assert len({str(value) for value in shown.values()}) == 1 and shown[17000][0] == [0.]


def test_an_overflow_in_display_units_is_left_to_the_per_element_route():
    from anyfem.presentation import retained_results as results
    mesh = model()
    field = Field("e", "m", element_values={eid: 1e308 for eid in mesh.shells})
    with np.errstate(all="raise"):
        assert results.element_display_colors(field, mesh, PALETTES[0], 0., 1., 1000.) is None


def test_an_underflow_is_no_refusal_and_limits_keep_their_precision():
    from anyfem.presentation import retained_results as results
    mesh = model()
    field = Field("e", "Pa", element_values={eid: 1e-305 for eid in mesh.shells})
    assert results.element_display_colors(field, mesh, PALETTES[0], 0., 1., 1e-6)
    prepare_warm_field(field, drawing(mesh, field), (None, (), (), mesh), limits=(0., 1.), colormap=PALETTES[0])
    expected = field._display_buffers[2]
    with np.errstate(all="raise"):
        prepare_warm_field(field, drawing(mesh, field), (None, (), (), mesh), limits=(0., 1.), colormap=PALETTES[0])
    assert field._display_buffers[2] == expected
    low, span = np.float32(1e8), np.float32(8.)
    assert results.element_display_colors(field, mesh, PALETTES[0], low, span, 1.) is None
    scene, retained = drawing(mesh, field), (None, (), (), mesh)
    segments, connectivity = results._decoded_ramp(PALETTES[0]), results._native_connectivity(mesh)
    assert results._prepare_native(field, scene, retained, float(low), 2e8, segments, connectivity, False) is not None
    assert results._prepare_native(field, scene, retained, low, low + span, segments, connectivity, False) is None


@pytest.mark.parametrize("nodal", [True, False])
def test_values_below_single_precision_are_no_error(nodal):
    mesh = model()
    field = (Field("n", "m", node_values=dict.fromkeys(mesh.nodes, 1e-40)) if nodal
             else Field("e", "m", element_values=dict.fromkeys([*mesh.shells, *mesh.beams], 1e-40)))
    ids = np.array(sorted(mesh.shells))
    retained = (None, (None,), (ids,), mesh, (tuple(mesh.nodes),))
    with np.errstate(all="raise"):
        prepare_warm_field(field, drawing(mesh, field), retained, limits=(0., 1.), colormap=PALETTES[0])
    shown = field._display_node_buffers[0] if nodal else field._display_buffers[1][0]
    assert shown.dtype == np.float32 and (shown == np.float32(1e-40)).all()


@pytest.mark.parametrize("name", ["Turbo", "HSV", "Cool-warm"])
def test_a_tiny_value_is_coloured_whatever_numpy_reports(name):
    from anyfem.presentation import retained_results as results
    from anyfem.ui.scene import RESULT_COLORMAPS
    mesh, palette = Mesh(), next(value for key, value in RESULT_COLORMAPS.items() if key.lower().startswith(name[:3].lower()))
    mesh.nodes.update({1: (0., 0., 0.), 2: (1., 0., 0.), 3: (0., 1., 0.)})
    mesh.tris.update({1: (1, 2, 3), 2: (1, 2, 3)})
    field = Field("e", "Pa", element_values={1: 1e-310, 2: 1.})
    expected = {1: _ramp_color(1e-310, palette), 2: _ramp_color(1., palette)}
    assert results.element_display_colors(field, mesh, palette, 0., 1., 1.) == expected
    with np.errstate(all="raise"):
        assert results.element_display_colors(field, mesh, palette, 0., 1., 1.) is None  # element by element instead
        prepare_warm_field(field, drawing(mesh, field), (None, (), (), mesh), limits=(0., 1.), colormap=palette)
    assert field._display_buffers[2][0][0][1] == list(expected.values())


@pytest.mark.parametrize("strict", [False, True])
def test_an_overflowing_mean_is_not_taken_for_a_missing_value(strict):
    from anyfem.presentation import retained_results as results
    from anyfem.ui.scene import RESULT_COLORMAPS
    mesh = Mesh()
    mesh.nodes.update({node: (float(node), 0., 0.) for node in range(1, 9)})
    mesh.quads[1] = tuple(range(1, 9))
    values = [1., 2., 3., 4., 1e308, 1e308, -1e308, -1e308]
    field = Field("n", "Pa", node_values=dict(enumerate(values, 1)))
    palette = RESULT_COLORMAPS["Cool-warm"]
    with np.errstate(over="raise" if strict else "ignore", invalid="raise" if strict else "ignore"):
        assert results.element_display_colors(field, mesh, palette, 0., 10., 1.) is None
        if strict:
            with pytest.raises(FloatingPointError):
                np.mean(values)
    # Finite samples with a finite mean and a missing sample are as before.
    field = Field("n", "Pa", node_values=dict(enumerate([1.] * 8, 1)))
    assert results.element_display_colors(field, mesh, palette, 0., 10., 1.) == {1: _ramp_color(.1, palette)}
    field = Field("n", "Pa", node_values=dict(enumerate([1.] * 7, 1)))
    assert results.element_display_colors(field, mesh, palette, 0., 10., 1.) == {}


def test_an_underflowing_mean_is_judged_by_the_caller():
    from anyfem.presentation import retained_results as results
    from anyfem.ui.scene import RESULT_COLORMAPS
    mesh = Mesh()
    mesh.nodes.update({1: (0., 0., 0.), 2: (1., 0., 0.), 3: (0., 1., 0.)})
    mesh.tris[1] = (1, 2, 3)
    field, palette = Field("n", "Pa", node_values={1: 1e-323, 2: 0., 3: 0.}), RESULT_COLORMAPS["Cool-warm"]
    colours = lambda: results.element_display_colors(field, mesh, palette, 0., 2e-323, 1.)
    assert set(colours()) == {1}
    with np.errstate(under="raise"):
        assert colours() is None  # left to the element route, which reports it


@pytest.mark.parametrize("nodal", [True, False])
def test_strict_numpy_settings_judge_the_arithmetic_of_each_element(nodal):
    """What numpy is asked to report depends on the types, which arrays do not keep."""
    from anyfem.presentation import retained_results as results
    mesh = model()
    keys = mesh.nodes if nodal else [*mesh.shells, *mesh.beams]
    make = lambda value: Field("f", "m", **{"node_values" if nodal else "element_values": dict.fromkeys(keys, value)})
    retained = (None, (None,), (np.array(sorted(mesh.shells)),), mesh, (tuple(mesh.nodes),))
    def switch(value, limits=(0., 1.)):
        field = make(value)
        prepare_warm_field(field, drawing(mesh, field), retained, limits=limits, colormap=PALETTES[0])
        return field._display_buffers, field._display_node_buffers
    assert switch(np.float64(1e-50))  # numpy as it is by default
    for settings in (dict(under="raise"), dict(all="raise")):
        with np.errstate(**settings):
            switch(1e-50)
            with pytest.raises(FloatingPointError):
                switch(np.float64(1e-50))
            assert results.element_display_colors(make(1e-310), mesh, PALETTES[0], np.float64(0.), np.float64(3.), 1.) is None
