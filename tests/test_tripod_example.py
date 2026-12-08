"""The menu's floating tripod is a connected, persistable and exactly mirrored model."""
import math
import os
from collections import Counter

import numpy as np
import pytest

from anyfem.application.tripod_example import (
    TRIPOD_DIMENSIONS, TRIPOD_NAME, TripodDimensions, floating_tripod, tripod_description)
from anyfem.io.project_file import project_from_dict, project_to_dict


@pytest.fixture(scope="module")
def tripod():
    return floating_tripod()


def test_tripod_dimensions_sections_and_groups(tripod):
    geometry = tripod.geometry
    assert not geometry.validate_topology()
    assert len(geometry.faces) == len(tripod.face_sections) == 453
    assert Counter(tripod.face_sections.values()) == {
        "Longitudinal web 14 mm": 432, "Column 22 mm": 6, "Transition 20 mm": 6,
        "Crossbeam 18 mm": 6, "Heave plate 25 mm": 3}
    assert {name: section.thickness for name, section in tripod.plate_sections.items()} == {
        "Longitudinal web 14 mm": .014, "Column 22 mm": .022, "Transition 20 mm": .020,
        "Crossbeam 18 mm": .018, "Heave plate 25 mm": .025}
    assert len(tripod.wet_surfaces) == 6
    groups = geometry.groups
    assert len(groups) == 24
    for arm in (1, 2, 3):
        assert {name: len(faces) for name, faces in groups.items() if name.startswith(f"Arm {arm} ")} == {
            f"Arm {arm} - column skin": 2, f"Arm {arm} - column longitudinals": 48,
            f"Arm {arm} - inclined transition skin": 2, f"Arm {arm} - inclined transition longitudinals": 48,
            f"Arm {arm} - horizontal crossbeam skin": 2, f"Arm {arm} - horizontal crossbeam longitudinals": 48,
            f"Arm {arm} - heave plate": 1}
    positions = np.array([geometry.vertex_position(v) for v in geometry.vertices])
    assert positions[:, 2].min() == -TRIPOD_DIMENSIONS.draft
    plan = np.hypot(positions[:, 0], positions[:, 1])
    assert plan.max() <= TRIPOD_DIMENSIONS.column_centre_radius + TRIPOD_DIMENSIONS.heave_plate_circumradius + 1e-9


def test_tripod_is_mirror_symmetric_about_the_arm_1_plane(tripod):
    # Arm 1 lies on y = 0 and arm 3 mirrors arm 2. The heave plates
    # are mirrored only to rounding, so match every mirrored vertex within 1e-9 m. The 12 split
    # points of the z = 0 waterline reference curves are not structural and not mirrored.
    geometry = tripod.geometry
    points = np.array([geometry.vertex_position(v) for v in geometry.vertices])
    waterline = points[:, 2] == 0.
    assert waterline.sum() == 12
    points = points[~waterline]
    mirrored = points * (1., -1., 1.)
    nearest = np.min(np.linalg.norm(mirrored[:, None, :] - points[None, :, :], axis=2), axis=1)
    assert nearest.max() < 1e-9


def test_tripod_description_states_the_main_dimensions():
    text = tripod_description()
    for part in ("12 m diameter", "46 m radius", "draft 16 m", "z = 14 m", "48 longitudinal plate webs",
                 "300 × 14 mm", "S355", "columns 22 mm", "transitions 20 mm", "crossbeams 18 mm",
                 "heave plates 25 mm", "1 kPa", "about 0.37 MN for these dimensions", "heave plate of arm 1", "no supports",
                 "mass-based inertia relief", "not included", "not a floating equilibrium or a design load case",
                 "pypardiso", "many hours"):
        assert part in text, part
    assert TRIPOD_NAME == "Floating tripod — 12 m columns, 16 m draft"


def test_tripod_roundtrip(tripod):
    restored = project_from_dict(project_to_dict(tripod))
    assert len(restored.geometry.faces) == 453
    assert restored.face_sections == tripod.face_sections
    assert restored.plate_sections == tripod.plate_sections
    assert len(restored.wet_surfaces) == len(tripod.wet_surfaces)
    assert {name: set(faces) for name, faces in restored.geometry.groups.items()} == {
        name: set(faces) for name, faces in tripod.geometry.groups.items()}


def test_tripod_mesh_preset_and_seam_policy_are_stored_on_the_model(tripod):
    from anyfem.structural_preparation import seam_policy_of
    settings = tripod.native_mesh_settings
    assert (settings.target_size, settings.element_order, settings.backend.value) == (.5, "linear", "quad_first")
    assert seam_policy_of(settings) == "ring_split"
    assert (tripod.target_size, tripod.element_order) == (.5, "linear")
    restored = project_from_dict(project_to_dict(tripod))
    assert restored.native_mesh_settings == settings and seam_policy_of(restored.native_mesh_settings) == "ring_split"
    assert "seam_policy" in tripod_description() or "ring-split" in tripod_description()


@pytest.mark.parametrize("webs", [36, 48, 60])
def test_support_domains_start_half_a_web_pitch_before_each_half(webs):
    # Workaround for the open ANYgeometry seam defect: only the parameter seam moves, never the shape.
    project = floating_tripod(TripodDimensions(webs_per_turn=webs))
    starts = {round(face.surface.start_angle, 12) for name, ids in project.geometry.groups.items()
              if name.endswith(" skin") for face in (project.geometry.faces[i.id] for i in ids)}
    assert starts == {round(-math.pi / webs, 12), round(math.pi - math.pi / webs, 12)}


def test_support_start_does_not_change_the_shape():
    project = floating_tripod()
    points = np.array([project.geometry.vertex_position(v) for v in project.geometry.vertices])
    assert points.shape[0] and np.isfinite(points).all()
    for name, ids in project.geometry.groups.items():
        if name.endswith(" skin"):
            for ref in ids:
                face = project.geometry.faces[ref.id]
                # every face boundary vertex lies on its (full-turn) support cylinder
                surface = face.surface
                axis = np.array(surface.axis, float); axis /= np.linalg.norm(axis)
                origin = np.array(surface.origin, float)
                for use in face.loop:
                    edge = project.geometry.edges[use.edge]
                    for vertex in (edge.start, edge.end):
                        p = np.asarray(project.geometry.vertex_position(vertex), float) - origin
                        assert abs(np.linalg.norm(p - axis * (p @ axis)) - surface.radius) < 1e-6


@pytest.mark.parametrize("change", [dict(webs_per_turn=10), dict(webs_per_turn=0),
                                    dict(web_depth=0.), dict(web_depth=6.)])
def test_tripod_rejects_invalid_web_layout(change):
    with pytest.raises(ValueError):
        floating_tripod(TripodDimensions(**change))


@pytest.mark.skipif(os.environ.get("ANYFEM_RUN_TRIPOD_MESH") != "1",
                    reason="set ANYFEM_RUN_TRIPOD_MESH=1 (about 10-15 minutes, one core busy; run under the machine slot)")
def test_tripod_example_meshes_with_qualified_s3_after_save_and_reopen(tmp_path):
    """The example as the menu creates it, saved and reopened, meshes with qualified S3 ADMITTED and no legacy fallback.

    Time limit: the mesh job must finish within 1000 s (owner's slowdown guard; override with ANYFEM_TRIPOD_MESH_CAP).
    No environment variable is set: the seam policy comes from the model.  Uses whatever ANYgeometry / ANYmesh are on the
    path; the pinned ones are ANYgeometry 82b8e1b and the ANYmesh merge named in pyproject.toml."""
    import time
    from anyfem.jobs import _cancellation_token
    from anyfem.mesh_execution import MeshExecutionPolicy
    from anyfem.mesh_jobs import MeshSettings, run_mesh_job
    from anyfem.io.project_file import project_from_dict, project_to_dict
    from anyfem.structural_preparation import seam_policy_of
    assert "ANYGEOMETRY_SEAM_POLICY" not in os.environ
    from anyfem.io.project_file import SEAM_POLICY_FORMAT, load_project, save_project
    path = save_project(floating_tripod(), tmp_path / "tripod.anyfem")
    import json
    assert json.loads(path.read_text(encoding="utf-8"))["anyfem"]["format"] == SEAM_POLICY_FORMAT
    project = load_project(path)
    assert seam_policy_of(project.native_mesh_settings) == "ring_split"
    settings = project.native_mesh_settings
    import anymesher.hybrid as hybrid
    heave = {}
    real_execute = hybrid._quad_first_execute

    def observed(geometry, *args, **kwargs):
        short = []
        for edge in geometry.edges.values():
            if edge.start == edge.end:
                continue
            p, q = (np.asarray(geometry.vertex_position(v), float) for v in (edge.start, edge.end))
            if abs(p[2] + 16.) < 1e-6 and abs(q[2] + 16.) < 1e-6 and np.linalg.norm(p - q) < .125:
                short.append(float(np.linalg.norm(p - q)))
        heave["short"] = short
        return real_execute(geometry, *args, **kwargs)

    hybrid._quad_first_execute = observed
    began = time.perf_counter()
    try:
        result = run_mesh_job(project, "m", MeshSettings.create(
            settings.target_size, element_order=settings.element_order, strategy=settings.backend.value,
            execution_policy=MeshExecutionPolicy.off()), lambda *a: None, _cancellation_token())
    finally:
        hybrid._quad_first_execute = real_execute
    wall = time.perf_counter() - began
    # The seam policy is an attempt per face: prove the RESULT, not the request.
    assert heave["short"] == [], "heave-plate edges shorter than 0.125 m: %s" % heave["short"]
    mesh = result.mesh
    counts = {name: sum(1 for nodes in mesh.shells.values() if len(nodes) == size) for name, size in (("Q4", 4), ("T3", 3))}
    qualified = mesh.structural_preparation["qualified_s3"]
    print("tripod mesh wall %.1f s" % wall, counts, {key: qualified[key] for key in ("status", "legacy_fallback")})
    assert qualified["status"] == "ADMITTED" and qualified["legacy_fallback"] == "FORBIDDEN"
    assert qualified["element_ids"]
    # Owner's limit (2026-11-24): 1000 s, a slowdown guard (about 850 s measured under load), not a speed target.
    assert wall < float(os.environ.get("ANYFEM_TRIPOD_MESH_CAP", "1000"))
    assert "ANYGEOMETRY_SEAM_POLICY" not in os.environ


@pytest.mark.skipif(os.environ.get("ANYFEM_RUN_TRIPOD_MESH") != "1",
                    reason="set ANYFEM_RUN_TRIPOD_MESH=1 (about 10-20 minutes, one core busy; run under the machine slot)")
def test_tripod_example_meshes_through_the_gui_route_with_method_recovery_on():
    """Generate mesh as the GUI does it: settings from the real Qt Mesh panel (offscreen), automatic method
    recovery ON, submitted snapshot meshed by the worker's run_mesh_job.

    Regression (2026-11-28): the GUI route failed with MeshValidityError after about 975 s while the
    headless route passed, because recovery put a native frontal recipe in front of the explicit
    quad_first request and its budget-limited result was invalid. Same 1000 s guard as the headless test."""
    import time
    from dataclasses import replace
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from anyfem.jobs import _cancellation_token
    from anyfem.mesh_execution import resolve_policy
    from anyfem.mesh_jobs import run_mesh_job
    from anyfem.ui.qt.tasks import MeshTask
    from anymesher import MeshAutomationOptions
    from test_mesh_publication_numbers import Workbench
    app = Workbench(floating_tripod())
    captured = []
    app.mesh_task_manager.submit = lambda job_id, snapshot, settings: captured.append((job_id, snapshot, settings))
    task = MeshTask(app)
    task.reset_mesh_drafts()
    # Owner rule (2026-11-28): only method and size are chosen; every other setting is the panel default.
    task.set_strategy("quad_first")
    task.size.setText("0.5")
    options = task.settings()
    assert isinstance(options["automation"], MeshAutomationOptions)  # method recovery on by default
    assert options["automation"] == MeshAutomationOptions()
    assert task.strategy_token() == "quad_first" and float(options["target_size"]) == 0.5
    app.generate_mesh_async(**options)
    (_, snapshot, settings), = captured
    settings = replace(settings, execution_policy=resolve_policy(settings.execution_policy))
    began = time.perf_counter()
    result = run_mesh_job(snapshot.thaw(), snapshot.revision.model_hash, settings, lambda *a: None,
                          _cancellation_token())
    wall = time.perf_counter() - began
    mesh = result.mesh
    automation = mesh.hybrid_diagnostics.get("automation", {})
    qualified = mesh.structural_preparation["qualified_s3"]
    print("tripod GUI-route mesh wall %.1f s" % wall, automation.get("selected_method"),
          {key: qualified[key] for key in ("status", "legacy_fallback")})
    # The explicit request is attempted first and is the one that meshes the tripod.
    assert automation.get("selected_method") == "quad_first"
    attempts = automation.get("attempts") or []
    assert attempts and (attempts[0].get("method"), attempts[0].get("status")) == ("quad_first", "selected"), attempts
    assert qualified["status"] == "ADMITTED" and qualified["legacy_fallback"] == "FORBIDDEN"
    assert qualified["element_ids"]
    assert wall < float(os.environ.get("ANYFEM_TRIPOD_MESH_CAP", "1000"))


@pytest.mark.skipif(os.environ.get("ANYFEM_RUN_TRIPOD_PREPARATION") != "1",
                    reason="set ANYFEM_RUN_TRIPOD_PREPARATION=1 (about 2 minutes)")
def test_tripod_structural_preparation_completes(tripod):
    # Regression for the two ANYgeometry refusals fixed in ANYgeometry PR #46 (hub tangency, face 101)
    # and PR #47 (rotated-arm mitre contacts, face 153): preparation must reach mesh generation.
    from anyfem.jobs import _cancellation_token
    from anyfem.mesh_execution import MeshExecutionPolicy
    from anyfem.mesh_jobs import MeshSettings, run_mesh_job

    class Prepared(Exception):
        pass

    def progress(stage, message, fraction):
        if stage == "generation":
            raise Prepared

    with pytest.raises(Prepared):
        run_mesh_job(tripod, "m", MeshSettings.create(.5, element_order="linear",
                                                      execution_policy=MeshExecutionPolicy.off()),
                     progress, _cancellation_token())


def test_tripod_carries_one_uplift_traction_and_one_inertia_relief_analysis(tripod):
    plate = next(iter(ref for ref in tripod.geometry.groups["Arm 1 - heave plate"]))
    tractions = tripod.load_case("default").surface_tractions
    assert len(tractions) == 1
    assert tractions[0].ref == plate and tuple(tractions[0].traction) == (0., 0., 1.0e3)
    assert [a.name for a in tripod.analyses.values()] == ["Linear static - arm 1 heave plate uplift, inertia relief"]
    analysis = next(iter(tripod.analyses.values()))
    assert (analysis.settings["constraint_mode"], analysis.settings["inertia_relief"]) == ("nullspace", True)
    restored = project_from_dict(project_to_dict(tripod))
    for item in (tripod, restored):
        assert [a.type for a in item.analyses.values()] == ["linear_static"]
        assert [(a.target_kind, a.target_id) for a in item.analyses.values()] == [("load_case", "default")]
        assert len(item.supports) == 0
    assert [(a.name, a.settings) for a in restored.analyses.values()] == [(a.name, a.settings) for a in tripod.analyses.values()]
    back = restored.load_case("default").surface_tractions
    assert [(t.ref, tuple(t.traction)) for t in back] == [(t.ref, tuple(t.traction)) for t in tractions]


def test_uplift_force_in_the_description_follows_the_plate_area(tripod):
    from anyfem.application.tripod_example import _heave_plate_area
    assert 372.0 < _heave_plate_area(TRIPOD_DIMENSIONS) < 373.5
    assert "about 0.37 MN for these dimensions" in tripod_description()
