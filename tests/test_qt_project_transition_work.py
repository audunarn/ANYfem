"""Real-window work counts of a complete project switch (open, new, recovery, direct)."""
import os
from dataclasses import replace
from types import SimpleNamespace

import pytest

if os.environ.get("ANYFEM_RUN_QT_TESTS") != "1":
    pytest.skip("set ANYFEM_RUN_QT_TESTS=1", allow_module_level=True)
pytest.importorskip("PySide6")
from anyfem import commands as cmd
from anyfem.application.controller import default_project
from test_qt_geometry_actions import qapp, window  # noqa: F401 - shared Qt fixtures


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings
    from anyfem.ui.qt import app
    monkeypatch.setattr(app, "QSettings", lambda *_: QSettings(str(tmp_path/"layout.ini"), QSettings.IniFormat))


def plate(window, origin):
    x = float(origin)
    vertices = [window.run(cmd.AddPoint(px + x, py)) for px, py in ((0, 0), (1, 0), (1, 1), (0, 1))]
    return window.run(cmd.AddPlate(vertices))


def face_ids(scene):
    """Geometry faces of a drawing: a geometry FacePatch names its face by ``ref``."""
    return {patch.ref.id for patch in scene.faces if getattr(patch.ref, "kind", None) == "face"}


class Work:
    """Counts tree/panel refreshes and drawings, and what every drawing showed."""

    def __init__(self, window, monkeypatch):
        self.tree = self.panels = self.shows = self.renders = 0
        self.drawn = []

        def wrap(owner, name, key, record=None):
            original = getattr(owner, name)

            def counted(*args, **kwargs):
                setattr(self, key, getattr(self, key) + 1)
                if record is not None:
                    record(*args, **kwargs)
                return original(*args, **kwargs)
            monkeypatch.setattr(owner, name, counted)
        wrap(window.tree, "refresh", "tree")
        wrap(window, "refresh_panels", "panels")
        wrap(window.viewport, "show", "shows")
        wrap(window.viewport, "_render_scene", "renders", lambda scene, **_: self.drawn.append(face_ids(scene)))


def two_plate_project(window, tmp_path, name="saved.anyfem"):
    """A saved two-plate project with a saved workspace; returns its path and face ids."""
    base = window.viewport.visualization
    marker = replace(base, edge_width=base.edge_width + 2)
    window.viewport.set_visualization(marker)
    plate(window, 0)
    plate(window, 3)
    window.panels["Visualization"].presentation_controls.save_workspace()
    path = tmp_path/name
    window.save_project(path=str(path))
    ids = set(window.project.geometry.faces)
    assert len(ids) == 2
    return path, ids, base, marker


def show_other_project(window, base):
    """Replace it by a one-plate document, with the default appearance on screen."""
    window.new_project()
    window.viewport.set_visualization(base)
    plate(window, 0)
    window.session.mark_saved()


def test_open_saved_workspace_is_one_refresh_and_one_drawing(window, qapp, tmp_path, monkeypatch):
    path, ids, base, marker = two_plate_project(window, tmp_path)
    show_other_project(window, base)
    assert window.viewport.visualization.edge_width == base.edge_width
    work = Work(window, monkeypatch)
    window.open_project(str(path))
    assert window.viewport.visualization.edge_width == marker.edge_width   # saved view restored
    assert work.tree == 1 and work.panels == 1
    assert work.renders == 1 and work.shows == 1
    assert work.drawn == [ids]                                          # never the old model
    assert len(window.tree._rows["Points"]) == len(window.project.geometry.vertices)


def test_new_project_is_one_refresh_and_one_drawing(window, tmp_path, monkeypatch):
    path, ids, base, marker = two_plate_project(window, tmp_path)
    work = Work(window, monkeypatch)
    window.new_project()
    assert work.tree == 1 and work.panels == 1
    assert work.renders == 1 and work.shows == 1
    assert work.drawn == [set()]
    assert not window.project.geometry.faces


def test_recovery_is_one_refresh_and_one_drawing(window, tmp_path, monkeypatch):
    from anyfem.application import workflow
    path, ids, base, marker = two_plate_project(window, tmp_path)
    document = dict(window.session.snapshot().document)
    show_other_project(window, base)
    monkeypatch.setattr(workflow, "discover_recoveries",
                        lambda latest_only=True: [SimpleNamespace(created_utc="now", recommendation="keep")])
    monkeypatch.setattr(workflow, "load_recovery", lambda candidate: document)
    monkeypatch.setattr(window.dialogs, "confirm", lambda *args, **kwargs: True)
    work = Work(window, monkeypatch)
    window.recover_autosave()
    assert window.session.dirty
    assert window.viewport.visualization.edge_width == marker.edge_width
    assert work.tree == 1 and work.panels == 1
    assert work.renders == 1 and work.drawn == [ids]


def test_cancelled_or_failed_open_does_no_work(window, tmp_path, monkeypatch):
    path, ids, base, marker = two_plate_project(window, tmp_path)
    show_other_project(window, base)
    current = window.project
    shown, visible = window.viewport._scene, window.viewport._visibility_scene
    old_faces = set(current.geometry.faces)
    assert shown is not None and face_ids(shown) == old_faces
    work = Work(window, monkeypatch)
    monkeypatch.setattr(window, "_confirm_discard", lambda: False)
    window.open_project(str(path), confirm=True)                        # declined
    assert window.project is current
    broken = tmp_path/"broken.anyfem"
    broken.write_text("not a project", encoding="utf-8")
    with pytest.raises(Exception):
        window.open_project(str(broken))                                # refused before any replacement
    assert window.project is current
    assert window.viewport.visualization.edge_width == base.edge_width
    assert (work.tree, work.panels, work.renders) == (0, 0, 0)
    assert window.viewport._scene is shown and window.viewport._visibility_scene is visible   # the same old scene
    assert face_ids(shown) == old_faces


def test_failure_after_replacement_exposes_no_stale_geometry(window, tmp_path, monkeypatch):
    path, ids, base, marker = two_plate_project(window, tmp_path)
    show_other_project(window, base)
    current = window.project
    old_faces = set(current.geometry.faces)
    assert window.viewport._scene is not None and face_ids(window.viewport._scene) == old_faces
    work = Work(window, monkeypatch)

    def refuse(_path):
        raise RuntimeError("recent list failed")
    monkeypatch.setattr(window, "_remember_recent", refuse)
    with pytest.raises(RuntimeError):
        window.open_project(str(path))
    assert window.project is not current
    assert work.renders == 0 and work.drawn == []                       # nothing was drawn for the new model
    assert window.viewport._scene is None                               # and nothing of the old one remains
    assert window.viewport._visibility_scene is None and window.viewport._visibility_interaction_scene is None
    assert window._project_switch_depth == 0 and not window._project_refresh_owed


def test_failure_after_replacement_still_refreshes_once(window, tmp_path, monkeypatch):
    path, ids, base, marker = two_plate_project(window, tmp_path)
    show_other_project(window, base)
    current = window.project
    work = Work(window, monkeypatch)

    def refuse(_path):
        raise RuntimeError("recent list failed")
    monkeypatch.setattr(window, "_remember_recent", refuse)
    with pytest.raises(RuntimeError):
        window.open_project(str(path))
    assert window.project is not current
    assert window.viewport.visualization.edge_width == marker.edge_width
    assert work.tree == 1 and work.panels == 1                          # the scope settles the switch
    assert len(window.tree._rows["Points"]) == len(window.project.geometry.vertices)
    assert window._project_switch_depth == 0 and not window._project_refresh_owed


def test_double_failure_note_and_single_attempt(window, tmp_path, monkeypatch):
    path, ids, base, marker = two_plate_project(window, tmp_path)
    show_other_project(window, base)
    current = window.project
    calls = []

    def refuse(_path):
        raise RuntimeError("recent list failed")

    def refuse_refresh():
        calls.append(1)
        raise ValueError("refresh failed")
    monkeypatch.setattr(window, "_remember_recent", refuse)
    original = window.refresh_all
    monkeypatch.setattr(window, "refresh_all", lambda: refuse_refresh() if window._project_switch_depth == 0 else original())
    with pytest.raises(RuntimeError, match="recent list failed") as caught:
        window.open_project(str(path))
    assert window.project is not current
    assert calls == [1]                                                 # one scope refresh, no retry
    assert any("ValueError" in note and "refresh failed" in note for note in getattr(caught.value, "__notes__", ()))
    assert window._project_switch_depth == 0 and not window._project_refresh_owed


def test_failed_final_refresh_propagates_on_success(window, monkeypatch):
    calls = []

    def refuse_refresh():
        calls.append(1)
        raise ValueError("refresh failed")
    monkeypatch.setattr(window, "refresh_all", refuse_refresh)
    with pytest.raises(ValueError, match="refresh failed"):
        with window._project_transition():
            window._set_project(default_project())
    assert calls == [1]
    assert window._project_switch_depth == 0 and not window._project_refresh_owed


def test_queued_user_event_waits_for_coherent_window(window, qapp, tmp_path, monkeypatch):
    from PySide6.QtCore import QTimer
    window.project.name = "Two saved plates"
    path, ids, base, marker = two_plate_project(window, tmp_path)
    show_other_project(window, base)
    work = Work(window, monkeypatch)
    delivered = []
    original = window._remember_recent
    previous = window.project.name

    def arm(recent_path):
        QTimer.singleShot(0, lambda: delivered.append((
            len(window.tree._rows["Points"]) == len(window.project.geometry.vertices),
            window.project.name != previous
            and window.windowTitle().lstrip("*").startswith(f"{window.project.name} —"),
            work.drawn[-1] if work.drawn else None)))
        return original(recent_path)
    monkeypatch.setattr(window, "_remember_recent", arm)
    window.open_project(str(path))
    assert delivered == []                                              # nothing ran during the restore
    qapp.processEvents()
    assert delivered == [(True, True, ids)]                             # then it saw tree, title and drawing agree
    assert work.tree == 1 and work.renders == 1


def test_deferred_set_project_syncs_view_label_even_if_caller_fails(window, qapp, tmp_path, monkeypatch):
    path, _, base, _ = two_plate_project(window, tmp_path)
    show_other_project(window, base)
    window._view_mode = "mesh"
    window._sync_view_mode_buttons()
    assert window._view_mode_actions["mesh"].isChecked()
    assert not window._view_mode_timer.isActive()

    def refuse(_path):
        raise RuntimeError("recent list failed")
    monkeypatch.setattr(window, "_remember_recent", refuse)
    with pytest.raises(RuntimeError, match="recent list failed"):
        window.open_project(str(path))
    assert window._view_mode_timer.isActive()
    qapp.processEvents()
    assert window._view_mode_actions["geometry"].isChecked()
    assert not window._view_mode_actions["mesh"].isChecked()


def test_direct_set_project_still_syncs(window, tmp_path, monkeypatch):
    path, ids, base, marker = two_plate_project(window, tmp_path)
    show_other_project(window, base)
    work = Work(window, monkeypatch)
    window._set_project(default_project())                              # ordinary direct caller
    assert work.tree == 1 and work.panels == 1
    assert not window.project.geometry.faces
    assert len(window.tree._rows["Points"]) == 0


def test_transition_scope_defers_direct_sync_to_its_end(window, tmp_path, monkeypatch):
    path, ids, base, marker = two_plate_project(window, tmp_path)
    show_other_project(window, base)
    work = Work(window, monkeypatch)
    with window._project_transition():
        window._set_project(default_project())
        assert work.tree == 0 and work.renders == 0
    assert work.tree == 1 and work.panels == 1
    assert not window.tree._rows["Points"]
