"""Production Qt save_workspace path commits with one canonical serialization."""
import os
from types import SimpleNamespace

import pytest

if os.environ.get("ANYFEM_RUN_QT_TESTS") != "1":
    pytest.skip("enable Qt tests explicitly", allow_module_level=True)

import anyfem.io.project_file as project_file
from anyfem.document import DocumentSession
from anyfem.model.project import Project
from anyfem.ui.qt.presentation_controls import PresentationControls

from test_qt_geometry_actions import qapp, window  # noqa: F401


def stub_controls(session, record):
    titles = []
    state = SimpleNamespace(section_box=None, section_plane=None)
    canvas = SimpleNamespace(export_view_state=lambda: state)
    app = SimpleNamespace(session=session, viewport=SimpleNamespace(canvas=canvas),
                          _update_window_title=lambda: titles.append(1))
    controls = SimpleNamespace(app=app, _reloading=False, record=lambda: dict(record),
                               _seen_clip=None, _clip_candidate=None, titles=titles)
    controls.state = state
    controls.persist = lambda *a, **k: PresentationControls.persist(controls, *a, **k)
    return controls


def test_save_workspace_serializes_once_and_matches_general_route(monkeypatch):
    record = {"appearance": {"opacity": .4}, "box": None, "plane": None}
    session = DocumentSession(Project())
    controls = stub_controls(session, record)
    calls = []
    real = project_file.project_to_dict
    monkeypatch.setattr(project_file, "project_to_dict",
                        lambda project: calls.append(1) or real(project))
    PresentationControls.save_workspace(controls)
    assert len(calls) == 1 and controls.titles == [1]
    twin = Project()
    twin.document_id = session.project.document_id
    reference = DocumentSession(twin)
    from anyfem.presentation.workspace import store_presentation
    store_presentation(reference, lambda s: s.update(workspace=dict(record)))
    assert session.project.presentation == reference.project.presentation
    assert session.revision.document_hash == reference.revision.document_hash
    assert session.dirty and controls._saved_clip == (None, None)


def committing_store(controls, refreshed):
    """store_workspace wrapper; optionally marks the new revision as refreshed,
    as QtFemWindow.refresh_all does inside the revision listener."""
    import anyfem.ui.qt.presentation_controls as module
    real = module.store_workspace

    def store(session, *args, **kwargs):
        result = real(session, *args, **kwargs)
        if refreshed:
            controls.app._last_refreshed_revision = (session, session.revision.id)
        return result
    return module, store


def test_transaction_adapter_without_revision_still_updates_title():
    session = DocumentSession(Project())
    adapter = SimpleNamespace(transaction=session.transaction, project=session.project)
    controls = stub_controls(adapter, {"a": 1})
    PresentationControls.save_workspace(controls)
    assert controls.titles == [1] and session.project.presentation["workspace"] == {"a": 1}


def test_save_workspace_skips_title_when_revision_already_refreshed(monkeypatch):
    session = DocumentSession(Project())
    controls = stub_controls(session, {"a": 1})
    module, store = committing_store(controls, True)
    monkeypatch.setattr(module, "store_workspace", store)
    PresentationControls.save_workspace(controls)
    assert controls.titles == [] and session.project.presentation["workspace"] == {"a": 1}


@pytest.mark.parametrize("flag", ["_closing", "_refresh_suspended", "_refreshing"])
def test_save_workspace_updates_title_when_refresh_was_not_effective(monkeypatch, flag):
    session = DocumentSession(Project())
    controls = stub_controls(session, {"a": 1})
    setattr(controls.app, flag, True)
    module, store = committing_store(controls, True)
    monkeypatch.setattr(module, "store_workspace", store)
    PresentationControls.save_workspace(controls)
    assert controls.titles == [1]


def test_save_workspace_updates_title_for_stale_or_foreign_marker(monkeypatch):
    session = DocumentSession(Project())
    controls = stub_controls(session, {"a": 1})
    controls.app._last_refreshed_revision = (session, session.revision.id)   # previous revision
    PresentationControls.save_workspace(controls)
    assert controls.titles == [1]
    controls.record = lambda: {"a": 2}
    module, store = committing_store(controls, False)
    monkeypatch.setattr(module, "store_workspace", store)
    controls.app._last_refreshed_revision = (DocumentSession(Project()), session.revision.id)
    PresentationControls.save_workspace(controls)     # marker of another session
    assert controls.titles == [1, 1]


def test_real_window_save_workspace_with_tuple_contour_levels_serializes_once(
        qapp, window, monkeypatch):
    import json
    from anyfem.presentation import workspace as workspace_module
    controls = window.panels["Visualization"].presentation_controls
    canvas = window.viewport.canvas
    if not callable(getattr(canvas, "set_contours", None)):
        # Software renderers lack contour support; the record still reads the
        # widgets once the capability exists, as on WebGPU.  Patched on the class.
        monkeypatch.setattr(type(canvas), "set_contours", lambda self, **kwargs: None, raising=False)
    controls.contour.setCurrentText("Banded")
    controls.levels.setText("1, 2.5, 3")
    record = controls.record()
    assert type(record["contours"]["levels"]) is tuple          # the production input shape
    assert workspace_module._eligible(window.session, record)   # so the fast route is taken

    used = []
    real_replace = DocumentSession._replace_presentation
    monkeypatch.setattr(DocumentSession, "_replace_presentation",
                        lambda self, *a, **k: used.append(1) or real_replace(self, *a, **k))
    calls = []
    real_dict = project_file.project_to_dict
    monkeypatch.setattr(project_file, "project_to_dict",
                        lambda project: calls.append(1) or real_dict(project))
    titles = []
    real_title = window._update_window_title
    monkeypatch.setattr(window, "_update_window_title", lambda: titles.append(1) or real_title())

    controls.save_workspace()                  # no event processing in between: no extra saves
    assert len(calls) == 1 and used == [1] and titles == [1]
    assert window.session.dirty
    workspace = window.project.presentation["workspace"]
    assert workspace["contours"]["levels"] == [1.0, 2.5, 3.0]
    assert type(workspace["contours"]["levels"]) is list
    assert json.dumps(workspace["contours"], sort_keys=True, allow_nan=False) == \
        json.dumps({"mode": "Banded", "levels": [1.0, 2.5, 3.0], "zero_contour": False,
                    "threshold": None}, sort_keys=True)
    assert window.windowTitle()                 # refreshed through the real title updater

    controls.levels.setText("4, 5")            # re-save with changed levels
    controls.save_workspace()
    assert len(calls) == 2 and used == [1, 1] and titles == [1, 1]
    assert window.project.presentation["workspace"]["contours"]["levels"] == [4.0, 5.0]
    assert window.session.dirty


def test_save_workspace_refusal_keeps_document(monkeypatch):
    session = DocumentSession(Project())
    controls = stub_controls(session, {"x": float("nan")})
    with pytest.raises(ValueError):
        PresentationControls.save_workspace(controls)
    assert session.project.presentation == {} and not session.dirty and controls.titles == []


@pytest.mark.parametrize("old", [{"version": 1, "workspace": []},
                                 {"version": 1, "workspace": {"x": float("nan")}}])
def test_save_workspace_does_not_overwrite_invalid_existing_workspace(old):
    session = DocumentSession(Project())
    session.project.presentation = old
    controls = stub_controls(session, {"a": 1})
    with pytest.raises(ValueError):
        PresentationControls.save_workspace(controls)
    assert session.project.presentation is old or repr(session.project.presentation) == repr(old)
    assert controls.titles == [] and not session.dirty


def test_save_workspace_calls_dedicated_store_once_and_updates_title(monkeypatch):
    import anyfem.ui.qt.presentation_controls as module
    session = DocumentSession(Project())
    controls = stub_controls(session, {"a": 1})
    seen = []
    real = module.store_workspace
    monkeypatch.setattr(module, "store_workspace",
                        lambda *a, **k: seen.append(a[1]) or real(*a, **k))
    PresentationControls.save_workspace(controls)
    assert seen == [{"a": 1}] and controls.titles == [1]
    assert session.project.presentation == {"version": 1, "workspace": {"a": 1}}


def test_save_workspace_reloading_and_read_only():
    session = DocumentSession(Project())
    controls = stub_controls(session, {"a": 1})
    controls._reloading = True
    PresentationControls.save_workspace(controls)
    assert session.project.presentation == {}
    controls._reloading = False
    session.read_only = True
    with pytest.raises(PermissionError):
        PresentationControls.save_workspace(controls)
    assert session.project.presentation == {}
