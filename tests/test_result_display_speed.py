"""Fast result display draws exactly what the complete rebuild draws."""
import sys
import threading
from dataclasses import replace
from types import MethodType, SimpleNamespace

import numpy as np
import pytest
from any3dview.selection import PickBinding, PickOwner
from anygeometry.entities import EntityRef

from anyfem import commands
from anyfem.io.artifacts import ArtifactStore
from anyfem.io.result_artifact import result_artifact_payload
from anyfem.model.project import Support
from anyfem.presentation import frame_template
from anyfem.presentation.frame_template import FrameScene
from anyfem.presentation.frame_updates import prepare_frame
from anyfem.presentation.viewport import SceneViewport
from anyfem.presentation.visualization import VisualizationStyle
from anyfem.solve.run import solve_linear_static_many
from anyfem.ui import scene as scenes
from parallel_mesh_contract import separated_plates

SI = "SI (m / Pa)"


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    """Three pressure cases of a stiffened plate, solved, saved and reopened."""
    project = separated_plates(1, beams=True)
    face = next(iter(project.geometry.faces))
    for index, use in enumerate(project.geometry.faces[face].loop[1:]):
        project.add_support(Support(f"s{index}", EntityRef("edge", use.edge), {"ux": 0., "uy": 0., "uz": 0.}))
    times = (0., 1., 2.)
    project.add_load_series("wave", times)
    commands.AddPressure(EntityRef("face", face), 5000., case="wave", envelope={
        "by": "time", "points": [[t, float(np.cos(1.3 * t))] for t in times]}).do(project)
    mesh = project.generate_mesh(.25)
    assert mesh.beams and mesh.shells
    names = sorted((c.name for c in project.load_cases.values() if c.parent and c.time is not None),
                   key=lambda name: project.load_cases[name].time)
    solution = solve_linear_static_many(project, mesh=mesh, load_cases=names, load_tolerance=0)
    for shape in solution.shapes:
        shape.stresses()  # saved with the result
    store = ArtifactStore(tmp_path_factory.mktemp("stored") / "plate.anyfem")
    artifact = store.write_result(job_id="job", document_id="doc", mesh_id="mesh", model_hash="model",
                                  mesh_hash="mesh", analysis_hash="analysis",
                                  **result_artifact_payload(solution).write_result_inputs())
    dataset = store.open_result(artifact)
    dataset.prepare_metadata()
    yield SimpleNamespace(project=project, mesh=mesh, dataset=dataset, solution=solution)
    dataset.close()


def view():
    style = VisualizationStyle()
    made = SimpleNamespace(_visualization=style, visualization=style, _commercial_selection=True,
                           _selection_api={"PickOwner": PickOwner, "PickBinding": PickBinding})
    made._face_style = MethodType(SceneViewport._face_style, made)
    made._pick_binding = MethodType(SceneViewport._pick_binding, made)
    return made


def bits(value):
    return None if value is None else (np.asarray(value).dtype.str, np.asarray(value).shape, np.asarray(value).tobytes())


def drawn(scene):
    """Everything both renderers draw or pick."""
    faces = [(p.ref, p.colors, [bits(q) for q in p.polygons], p.polygon_node_ids, p.polygon_owners) for p in scene.faces]
    lines = [(l.ref, l.color, l.width, l.annotation, bits(l.points), l.point_node_ids) for l in scene.lines]
    field = scene.result_field
    batches = []
    for mesh, options in scene._prepared_result_batches[1]:
        owners = options["owners"]
        batches.append(([bits(getattr(mesh, n)) for n in ("positions", "triangles", "lines", "element_ids",
                                                          "element_scalars", "node_scalars")],
                        options["scalar_range"], options["colormap"],
                        [owners.owners_for("triangle", i) for i in range(0 if mesh.triangles is None else len(mesh.triangles))]))
    edges = [(bits(m.positions), bits(m.lines)) for m in scene._prepared_result_batches[3]]
    return (faces, lines, len(scene.points), dict(field.node_values), dict(field.element_values), field.unit,
            scene.result_scalar_range, scene.result_colormap, scene.legend, batches, edges)


def first_and_mover(stored, key, component, *, sections=True, overlay=None, **options):
    camera = view()

    def canonical(frame, key=key, component=component, **changed):
        scene = scenes.build_persisted_result_scene(
            stored.project, stored.mesh, stored.dataset, key, frame=frame, component=component,
            show_beam_sections=sections, **{**options, **changed})
        count = len(scene.faces), len(scene.lines), len(scene.points)
        if overlay is not None:
            scene.merge(overlay())
        prepare_frame(camera, scene, None)
        return scene, count

    scene, count = canonical(0)
    frame = FrameScene("key", (camera.visualization, True), stored.project, scene, count, sections=sections)

    def move(at, key=key, component=component, cancel=None, **changed):
        chosen = dict(limits=None, colormap=None, display_units=SI, scale=1.)
        chosen.update({k: v for k, v in {**options, **changed}.items() if k in chosen})
        return frame.move(stored.dataset, key, stored.mesh, frame=at, component=component, **chosen,
                          **({} if cancel is None else {"cancel": cancel}))

    return canonical, move


@pytest.mark.parametrize("sections", [True, False])
@pytest.mark.parametrize("options", [
    {}, {"scale": 250.}, {"limits": (-3., 40.)}, {"display_units": "mm / MPa"},
    {"colormap": ((0., "#102030"), (.4, "#ff8000"), (1., "#ffffff"))},
], ids=["plain", "scaled", "limits", "units", "palette"])
def test_moved_frame_equals_the_rebuilt_frame(stored, sections, options):
    if "display_units" in options:
        from anyfem.ui.result_display import ENGINEERING_DISPLAY
        options = {"display_units": ENGINEERING_DISPLAY}
    canonical, move = first_and_mover(stored, "stress_von_mises", None, sections=sections, **options)
    for frame in (1, 2, 0):
        moved = move(frame)
        assert moved is not None
        assert drawn(moved) == drawn(canonical(frame)[0])


def test_moved_frame_may_show_another_component_or_a_nodal_field(stored):
    canonical, move = first_and_mover(stored, "stress_von_mises", None, scale=100.)
    equivalent = "stress_equivalent_stress"
    vector = stored.dataset.field("displacement").descriptor.components
    for frame, key, component in ((1, equivalent, None), (2, "displacement", vector[2]), (1, "displacement", None)):
        assert drawn(move(frame, key, component)) == drawn(canonical(frame, key, component)[0])


def test_moved_frame_keeps_an_attribute_overlay(stored):
    overlay = lambda: scenes.build_attribute_overlay(stored.project, case_name=next(iter(stored.project.load_cases)),
                                                     mesh=stored.mesh)
    assert overlay().lines or overlay().faces or overlay().points
    canonical, move = first_and_mover(stored, "stress_von_mises", None, overlay=overlay, scale=50.)
    moved = move(2)
    assert moved is not None
    assert drawn(moved) == drawn(canonical(2)[0])


def test_moved_frame_does_not_rebuild_the_scene(stored, monkeypatch):
    _canonical, move = first_and_mover(stored, "stress_von_mises", None, scale=50.)
    move(1)
    monkeypatch.setattr(scenes, "build_result_scene", lambda *a, **k: pytest.fail("scene rebuilt"))
    monkeypatch.setattr(frame_template, "capture", lambda *a, **k: pytest.fail("template captured again"))
    for frame in (2, 0, 1):
        assert move(frame) is not None


def test_a_scene_the_template_cannot_prove_is_left_to_the_rebuild(stored):
    camera = view()
    base = scenes.build_persisted_result_scene(stored.project, stored.mesh, stored.dataset, "stress_von_mises", frame=0)
    count = len(base.faces), len(base.lines), len(base.points)
    prepare_frame(camera, base, None)
    layout = base._retained_frame_layout
    capture = lambda scene=base, layout=layout, count=count: frame_template.capture(
        stored.project, scene, layout, count, sections=True)
    assert capture() is not None
    assert capture(count=(count[0], count[1], 1)) is None                    # points that move
    assert capture(count=(count[0] - 1, count[1], 0)) is None                # a face too few
    assert capture(count=(count[0], count[1] - 1, 0)) is None                # a line too few
    batch, options = layout.batches[0]
    shifted = replace(layout, batches=[(replace(batch, positions=batch.positions + 1.), options), *layout.batches[1:]])
    assert capture(layout=shifted) is None                                   # vertices not where they were drawn
    assert capture(layout=replace(layout, members=None)) is None


def test_beams_without_their_sections_are_not_used_as_template(stored, monkeypatch):
    # As for beams of no length in the first frame: they may open in the next.
    with monkeypatch.context() as patch:
        patch.setattr(scenes, "_add_beam_section_patch", lambda *a, **k: False)
        canonical, move = first_and_mover(stored, "stress_von_mises", None, scale=50.)
    assert move(1) is None
    assert len(canonical(1)[0].faces) > 1


def test_the_frame_template_releases_the_first_coordinates(stored):
    _canonical, move = first_and_mover(stored, "stress_von_mises", None, scale=50.)
    moved = move(1)
    template = move.__closure__[[c.cell_contents.__class__ for c in move.__closure__].index(FrameScene)].cell_contents._template
    owned = {id(p.base): p.base.nbytes for patch in template.scene.faces for p in patch.polygons}
    owned.update((id(line.points.base), line.points.base.nbytes) for line in template.scene.lines)
    assert sum(owned.values()) <= 24 * 8
    assert template.layout.batches is None and template.layout.edges is None
    # What the canonical route may move next is the displayed frame.
    batches = moved._prepared_result_batches[1]
    for (kept, _), (drawn, _) in zip(moved._retained_frame_layout.batches, batches):
        assert np.shares_memory(kept.positions, drawn.positions) and kept.element_scalars is None


def test_a_layout_kept_for_later_frames_holds_no_values(stored):
    scene = scenes.build_persisted_result_scene(stored.project, stored.mesh, stored.dataset, "stress_von_mises", frame=0)
    camera = view()
    for previous in (None, 1):
        prepare_frame(camera, scene, previous and scene._retained_frame_layout)
        assert all(m.element_scalars is None and m.node_scalars is None for m, _ in scene._retained_frame_layout.batches)
        assert any(m.element_scalars is not None for m, _ in scene._prepared_result_batches[1])


def test_component_switch_in_engineering_units_has_the_colours_of_a_full_drawing(stored):
    from anyfem.presentation.retained_results import prepare_warm_field
    from anyfem.ui.result_display import ENGINEERING_DISPLAY
    for limits in (None, (-.013, .027)):
        full = scenes.build_persisted_result_scene(stored.project, stored.mesh, stored.dataset, "stress_von_mises",
                                                   frame=0, display_units=ENGINEERING_DISPLAY, limits=limits)
        prepare_frame(view(), full, None)
        field, _ = scenes.read_persisted_display_field(stored.dataset, "stress_von_mises", frame=0)
        prepared = full._prepared_result_batches
        retained = (prepared[0], [], tuple(m.element_ids for m, _ in prepared[1]), stored.mesh, (None,) * len(prepared[1]))
        for cap in (128 * 1024 * 1024, 300_000):  # array route, then element by element
            prepare_warm_field(field, full, retained, limits=limits, display_units=ENGINEERING_DISPLAY, working_bytes=cap)
            faces, lines = field._display_buffers[2]
            assert [list(colors) for _, colors in faces] == [list(p.colors) for p in full.faces]
            assert [c for _, c in lines] == [full.lines[i].color for i, _ in lines]


@pytest.fixture
def cases(stored):
    """The solved cases without a recovery of their own, as after a solve."""
    held = [(shape, shape._stress) for shape in stored.solution.shapes]
    for shape, _ in held:
        shape._stress = None
    yield [shape for shape, _ in held]
    for shape, recovery in held:
        shape._stress = recovery


def test_samples_edited_in_place_are_refused(cases):
    from anyfesolver import QuantityUnavailableError
    from anyfem.post.access import LiveResultAccess
    live = LiveResultAccess()
    live.field(cases[0], "von_mises")
    saved = [(v, v.copy()) for v in next(iter(cases[0]._stress.element_stresses.values())).values()
             if isinstance(v, np.ndarray) and v.flags.writeable]
    for array, _ in saved:
        array[...] = np.nan
    try:
        with pytest.raises((QuantityUnavailableError, ValueError)):
            live.field(cases[0], "membrane_xx")
    finally:
        for array, values in saved:
            array[...] = values
    live.close()


def test_the_frame_template_keeps_no_contour(stored):
    _canonical, move = first_and_mover(stored, "stress_von_mises", None, scale=50.)
    move(1)
    kept = move.__closure__[[c.cell_contents.__class__ for c in move.__closure__].index(FrameScene)].cell_contents._template.scene
    assert kept.result_field is None
    assert {c for patch in kept.faces for c in patch.colors} == {scenes.COLOR_MESH_FILL}
    assert {line.color for line in kept.lines} == {scenes.COLOR_BEAM}


def test_component_read_does_not_copy_the_metadata(stored, monkeypatch):
    field = stored.dataset.field("stress_von_mises")
    component = field.descriptor.components[0]
    field.read_component(component, 0)
    import anypostfe.legacy as legacy
    monkeypatch.setattr(legacy.LegacyResultsReader, "components",
                        lambda *a, **k: pytest.fail("provenance copied for one component"))
    for frame in (0, 1, 2):
        assert len(field.read_component(component, frame))


def test_sheet_groups_join_adjacent_coplanar_faces_only():
    from anyfem import Project
    from anyfem.application.fatigue import _receiving_sheet_groups
    project = separated_plates(0)
    geometry = project.geometry
    a, b, c, d, e, f = geometry.add_points([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0, 0), (2, 1, 0)])
    g, h = geometry.add_points([(3, 0, 1), (3, 1, 1)])
    faces = [geometry.add_plate(points) for points in ((a, b, c, d), (b, e, f, c), (e, g, h, f))]
    for face in faces:
        project.assign_plate(face, "plate")
    mesh = project.generate_mesh(.5)
    thick = dict.fromkeys(faces, .01)
    for sheet in geometry.sheets.values():
        own = {geometry.face_uses[use].face_id for use in sheet.face_use_ids}
        groups = {k: v for k, v in _receiving_sheet_groups(mesh, geometry, thick).items() if k in own}
        assert all(faces[2] not in group or group == (faces[2],) for group in groups.values())
    if len(geometry.sheets) == 1:
        assert groups[faces[0]] == tuple(sorted(faces[:2]))


def test_mesh_read_from_json_has_the_hash_of_the_complete_conversion(stored, monkeypatch):
    import anyfem.mesh_jobs as jobs
    mesh = stored.mesh
    inputs = dict(model_hash="model", mesh_input_hash="settings", structural_preparation=mesh.structural_preparation)
    expected = jobs.mesh_semantic_hash(mesh, **inputs)
    block = mesh.structural_preparation
    assert jobs.matches_mesh_hash(mesh, expected, **inputs, from_json=True)
    assert jobs.matches_mesh_hash(mesh, expected, **inputs)
    assert mesh.structural_preparation is block
    other = dict(inputs, model_hash="another")
    assert not jobs.matches_mesh_hash(mesh, expected, **other, from_json=True)
    node = next(iter(mesh.nodes))
    kept = mesh.nodes[node]
    mesh.nodes[node] = tuple(np.asarray(kept, dtype=float) + 1.e-3)
    try:
        assert not jobs.matches_mesh_hash(mesh, expected, **inputs, from_json=True)
    finally:
        mesh.nodes[node] = kept


@pytest.mark.parametrize("nodes", [False, True])
def test_every_frame_is_read_once(stored, monkeypatch, nodes):
    """Also where moving node markers, or a refused template, need the complete drawing."""
    from anyfem.application import workflow
    from anyfem.application.workflow import WorkbenchWorkflow
    reads, captures = [], []
    read, capture = scenes.read_persisted_display_field, frame_template.capture
    monkeypatch.setattr(scenes, "read_persisted_display_field", lambda *a, **k: reads.append(k["frame"]) or read(*a, **k))
    monkeypatch.setattr(frame_template, "capture", lambda *a, **k: captures.append(1) and None)

    class App(WorkbenchWorkflow):
        solution = project = mesh = active_job_id = None
        result_datasets = {}
        _view_mode = "results"
        def _request_result(self, load, publish, **kwargs): publish(load(SimpleNamespace(is_set=lambda: False)))
        def retained_result_mesh(self, job): return stored.mesh
        def _job_is_stale(self, job): return False
        def active_case(self): return None
        def _update_view_label(self): pass
        def set_status(self, *args, **kwargs): pass

    app = App()
    app.project, app.mesh, app.active_job_id = stored.project, stored.mesh, "job"
    app.result_datasets = {"job": stored.dataset}
    app._show_attributes = SimpleNamespace(get=lambda: False)
    shown = []
    camera = view()
    camera.show, camera.active_backend = shown.append, "gpu"
    app.viewport = camera
    app.panels = {"Results": SimpleNamespace(
        colormap=lambda: None, display_units=lambda: SI, show_result_nodes=lambda: nodes,
        show_result_supports=lambda: False, show_result_loads=lambda: False,
        show_result_masses=lambda: False, show_imperfect_reference=lambda: False)}
    for frame in (0, 1, 2):
        app.show_persisted_result("stress_von_mises", frame=frame, scale=50.)
    assert len(shown) == 3 and reads == [0, 1, 2]
    assert len(captures) == (0 if nodes else 1)


def test_a_frame_refused_after_its_positions_were_read_uses_them(stored, monkeypatch):
    canonical, move = first_and_mover(stored, "stress_von_mises", None, scale=50.)
    move(1)
    frame = move.__closure__[[c.cell_contents.__class__ for c in move.__closure__].index(FrameScene)].cell_contents
    monkeypatch.setattr(frame_template, "redraw", lambda *a, **k: None)
    assert move(2) is None
    loaded, expected = frame.loaded, drawn(canonical(2)[0])
    monkeypatch.setattr(scenes, "persisted_display_positions", lambda *a, **k: pytest.fail("displacement read again"))
    monkeypatch.setattr(scenes, "read_persisted_display_field", lambda *a, **k: pytest.fail("field read again"))
    assert drawn(canonical(2, loaded=loaded)[0]) == expected


def frame_scene(move):
    return move.__closure__[[c.cell_contents.__class__ for c in move.__closure__].index(FrameScene)].cell_contents


def test_editing_a_drawn_frame_does_not_reach_the_next(stored):
    canonical, move = first_and_mover(stored, "stress_von_mises", None, scale=50.)
    for patch in move(1).faces:
        for records in (patch.polygon_owners, patch.polygon_node_ids):
            if records:
                records.reverse()
    assert drawn(move(2)) == drawn(canonical(2)[0])


def test_edited_connectivity_is_not_drawn_from_the_template(stored):
    _canonical, move = first_and_mover(stored, "stress_von_mises", None, scale=50.)
    assert move(1) is not None
    name = "quads" if stored.mesh.quads else "tris"
    elements = getattr(stored.mesh, name)
    element, nodes = next(iter(elements.items()))
    elements[element] = (*nodes[1:], nodes[0])
    try:
        assert move(2) is None and frame_scene(move).loaded is not None
    finally:
        elements[element] = nodes
    assert move(2) is not None


def test_the_saved_reference_is_read_for_every_frame(stored, monkeypatch):
    _canonical, move = first_and_mover(stored, "stress_von_mises", None, scale=50.)
    move(1)
    monkeypatch.setattr(scenes, "persisted_reference_positions", lambda *a, **k: (_ for _ in ()).throw(ValueError("malformed")))
    with pytest.raises(ValueError, match="malformed"):
        move(2)


def test_editing_a_drawn_overlay_does_not_reach_the_next_frame(stored):
    overlay = lambda: scenes.Scene(lines=[scenes.Polyline(None, np.array([[0., 0., 0.], [1., 0., 0.]]), annotation=True)],
                                   points=[scenes.PointMarker(None, np.array([1., 0., 0.]))])
    canonical, move = first_and_mover(stored, "stress_von_mises", None, scale=50., overlay=overlay)
    for shown in (move(1), move(2)):
        for scene in (shown, shown._prepared_result_batches[2]):
            assert scene.lines[-1].points[1].tolist() == scene.points[-1].position.tolist() == [1., 0., 0.]
            scene.lines[-1].points[1] = scene.points[-1].position[:] = 9.


def test_moved_frame_keeps_single_precision_limits(stored):
    _canonical, move = first_and_mover(stored, "stress_von_mises", None, scale=50.)
    assert move(1) is not None
    assert move(2, limits=(np.float32(1e8), np.float32(1e8 + 8))) is None  # drawn by the complete route


def test_playback_stores_a_recurring_schema_once(stored, tmp_path, monkeypatch):
    from anyfem.presentation import frame_cache, frame_updates
    camera, dumped = view(), []
    monkeypatch.setattr(frame_cache, "_dump", lambda path, value: dumped.append(path.name))
    schemas = iter((("a",), ("b",)) * 3)
    prepare = frame_updates.prepare_frame

    def recurring(view_, scene, previous=None):
        made = prepare(view_, scene, None)
        scene._retained_frame_layout = replace(scene._retained_frame_layout, schema=next(schemas))
        return made

    monkeypatch.setattr(frame_updates, "prepare_frame", recurring)
    directory = tmp_path / "playback"
    directory.mkdir()
    options = dict(field="stress_von_mises", component=None, scale=1., limits=None, colormap=None, units=SI,
                   show_nodes=False, show_beam_sections=True, attributes=False, case=None, attribute_options={})
    policy = dict(visualization=camera.visualization, commercial=True)
    request = tmp_path / "playback" / "request.pkl.gz"
    data = dict(project={}, mesh=stored.mesh, path=str(stored.dataset.path), identity=stored.dataset.identity,
                policy=policy, options=options, frames=(0, 1, 2) * 2)
    monkeypatch.setattr(frame_cache, "_load", lambda path: data)
    monkeypatch.setattr("anyfem.io.project_file.project_from_dict", lambda value: stored.project)
    assert frame_cache.prepare(request) == 0
    assert sum(name.startswith("layout-") for name in dumped) == 2
    assert sum(name.startswith("frame-") for name in dumped) == 6


@pytest.mark.parametrize("when", ["read", "positions"])
def test_a_cancelled_frame_is_not_prepared(stored, monkeypatch, when):
    from anypostfe.errors import RequestCancelled
    canonical, move = first_and_mover(stored, "stress_von_mises", None, scale=50.)
    cancel, redrawn = threading.Event(), []
    name = "read_persisted_display_field" if when == "read" else "persisted_display_positions"
    original, redraw = getattr(scenes, name), frame_template.redraw
    with monkeypatch.context() as patch:
        patch.setattr(scenes, name, lambda *a, **k: (original(*a, **k), cancel.set())[0])
        patch.setattr(frame_template, "redraw", lambda *a, **k: redrawn.append(1))
        with pytest.raises(RequestCancelled):
            move(1, cancel=cancel)
    assert not redrawn
    # The next request steps as if nothing had been asked.
    assert drawn(move(2)) == drawn(canonical(2)[0])


@pytest.mark.parametrize("sections", [True, False])
@pytest.mark.parametrize("engineering", [True, False])
def test_a_step_or_switch_is_charged_no_more_than_a_complete_drawing(stored, sections, engineering):
    from anyfem.presentation import retained_results as results
    from anyfem.ui.result_display import ENGINEERING_DISPLAY
    units = ENGINEERING_DISPLAY if engineering else SI
    canonical, move = first_and_mover(stored, "stress_von_mises", None, sections=sections, scale=50., display_units=units)
    def charge(scene):
        batches = scene._prepared_result_batches
        return results.prepared_publication_bytes(scene.result_field, scene, sum(results.scalar_buffer_bytes(m) for m, _ in batches[1]))
    for frame in (1, 2):
        moved, complete = move(frame), canonical(frame)[0]
        assert charge(moved) <= charge(complete)
    field = complete.result_field
    batches = complete._prepared_result_batches
    retained = (batches[0], batches[1], tuple(mesh.element_ids for mesh, _ in batches[1]), complete.result_mesh, batches[4])
    results.prepare_warm_field(field, complete, retained, display_units=units)
    colours = field._display_buffers[2]
    assert all(sys.getsizeof(made) <= sys.getsizeof(list(patch.colors)) for (_, made), patch in zip(colours[0], complete.faces))


def test_strict_numpy_settings_leave_a_step_to_the_complete_drawing(stored):
    canonical, move = first_and_mover(stored, "stress_von_mises", None, scale=50.)
    with np.errstate(under="raise"):
        assert move(1) is None
    assert frame_scene(move).loaded[2] is None
    assert drawn(move(2)) == drawn(canonical(2)[0])
