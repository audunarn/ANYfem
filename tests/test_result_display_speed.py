"""Fast result display draws exactly what the complete rebuild draws."""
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
    frame = FrameScene("key", (camera.visualization, True), stored.project, scene, count)

    def move(at, key=key, component=component, **changed):
        chosen = dict(limits=None, colormap=None, display_units=SI, scale=1.)
        chosen.update({k: v for k, v in {**options, **changed}.items() if k in chosen})
        return frame.move(stored.dataset, key, stored.mesh, frame=at, component=component, **chosen)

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
    layout, positions = base._retained_frame_layout, scenes.persisted_reference_positions(
        stored.dataset, stored.mesh, sorted(stored.mesh.nodes))
    capture = lambda scene=base, layout=layout, count=count: frame_template.capture(
        stored.project, scene, layout, positions, count)
    assert capture() is not None
    assert capture(count=(count[0], count[1], 1)) is None                    # points that move
    assert capture(count=(count[0] - 1, count[1], 0)) is None                # a face too few
    assert capture(count=(count[0], count[1] - 1, 0)) is None                # a line too few
    batch, options = layout.batches[0]
    shifted = replace(layout, batches=[(replace(batch, positions=batch.positions + 1.), options), *layout.batches[1:]])
    assert capture(layout=shifted) is None                                   # vertices not where they were drawn
    assert capture(layout=replace(layout, members=None)) is None


def test_component_read_does_not_copy_the_metadata(stored, monkeypatch):
    field = stored.dataset.field("stress_von_mises")
    component = field.descriptor.components[0]
    field.read_component(component, 0)
    import anypostfe.legacy as legacy
    monkeypatch.setattr(legacy.LegacyResultsReader, "components",
                        lambda *a, **k: pytest.fail("provenance copied for one component"))
    for frame in (0, 1, 2):
        assert len(field.read_component(component, frame))


def test_live_component_switch_checks_one_recovery_once(stored, monkeypatch):
    import anyfem.post.access as access
    import anyfem.post.solver_data as solver_data
    shape = stored.solution.shapes[0]
    calls = {"resolve": 0, "bytes": 0}

    def counted(name, original):
        def call(*args, **options):
            calls[name] += 1
            return original(*args, **options)
        return call

    monkeypatch.setattr(solver_data, "resolve_solution_quantity", counted("resolve", solver_data.resolve_solution_quantity))
    monkeypatch.setattr(access, "retained_recovery_bytes", counted("bytes", access.retained_recovery_bytes))
    live, fresh = access.LiveResultAccess(), []
    try:
        names = ("von_mises", "membrane_xx", "membrane_yy", "membrane_xy")
        values = [dict(live.field(shape, name).element_values) for name in names]
        assert calls == {"resolve": 1, "bytes": 1}
        for name, expected in zip(names, values):
            other = access.LiveResultAccess()
            fresh.append(other)
            again = dict(other.field(shape, name).element_values)
            assert list(again) == list(expected)
            assert np.array(list(again.values())).tobytes() == np.array(list(expected.values())).tobytes()
        # A replaced record or a grown recovery is checked and charged again.
        before = dict(calls)
        record = next(iter(shape._stress.element_stresses.values()))
        name = next(iter(record))
        kept = record[name]
        record[name] = np.array(kept)
        try:
            live.field(shape, "bending_xx")
            assert calls == {name: count + 1 for name, count in before.items()}
        finally:
            record[name] = kept
    finally:
        for one in (live, *fresh):
            one.close()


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
