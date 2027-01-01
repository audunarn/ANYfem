"""A later explicit Model/Mesh choice must not be undone by earlier Results work.

Determinism: a request and the user action that follows it happen in the same GUI turn.
The worker can finish meanwhile, but its result is only delivered by the owner's event
loop, so the display record is still pending (``_records``) when the action runs.
"""
import os
from types import MethodType, SimpleNamespace

import numpy as np
import pytest

if os.environ.get("ANYFEM_RUN_QT_TESTS") != "1":
    pytest.skip("set ANYFEM_RUN_QT_TESTS=1 for real Qt widgets", allow_module_level=True)
pytest.importorskip("PySide6")

from PySide6.QtTest import QTest

from anymesher.mesh import Mesh
from test_qt_geometry_actions import geometry
from test_qt_result_browser import click_entry, qapp, retained, window
from test_qt_workbench import settle_result_requests

MENU_NAME = {"geometry": "Geometry", "mesh": "Mesh"}


def model(window, qapp, mode):
    """A drawn plate and mesh, left showing ``mode``."""
    _, refs = geometry(window)
    window.mesh = Mesh(nodes={i: np.array([x, y, 0.]) for i, (x, y) in
                              enumerate(((0., 0.), (1., 0.), (1., 1.), (0., 1.)), 1)},
                       quads={1: (1, 2, 3, 4)}, elements_of_face={refs[-1].id: [1]})
    getattr(window, f"show_{mode}")()
    qapp.processEvents()
    assert window._view_mode == mode


def display_records(window):
    loader = window._result_loader
    with loader._lock:
        return [record for record in loader._records.values() if record["channel"] == "display"]


def to_results(window, qapp):
    panel = click_entry(window, qapp, ("field", "displacement", "ux"))
    assert window._view_mode == "results"
    return panel


def request_results(window):
    """Ask for Results and prove the display request is still pending on return."""
    window._view_mode_actions["results"].trigger()
    assert display_records(window), "the Results display request was not pending"


def choose(window, how, mode):
    {"toolbar": lambda: window._view_mode_actions[mode].trigger(),
     "menu": lambda: window._actions[MENU_NAME[mode]].trigger()}[how]()


def flush_view_label(window, qapp):
    """Run the next event-loop turn: _update_view_label() single-shots _sync_view_mode_buttons at 0."""
    qapp.processEvents()
    assert not window._view_mode_timer.isActive()


def settle(window, qapp, mode):
    settle_result_requests(window, qapp)
    assert not display_records(window)
    flush_view_label(window, qapp)
    assert window._view_mode == mode
    assert window._view_mode_actions[mode].isChecked()


def back_to_results(window, qapp):
    window._view_mode_actions["results"].trigger()
    settle_result_requests(window, qapp)
    flush_view_label(window, qapp)
    assert window._view_mode == "results" and window._view_mode_actions["results"].isChecked()


@pytest.mark.parametrize("how", ["toolbar", "menu"])
@pytest.mark.parametrize("mode", ["geometry", "mesh"])
@pytest.mark.parametrize("reselect", [False, True])
def test_explicit_choice_outranks_pending_results_and_results_return(window, qapp, retained, how, mode, reselect):
    to_results(window, qapp)
    model(window, qapp, mode if reselect else ("mesh" if mode == "geometry" else "geometry"))
    request_results(window)
    choose(window, how, mode)
    settle(window, qapp, mode)
    back_to_results(window, qapp)  # an ordinary later Results choice still works


@pytest.mark.parametrize("mode", ["geometry", "mesh"])
@pytest.mark.parametrize("key", ["panels", "intersections", "density", "default"])
def test_explicit_colour_button_outranks_pending_results(window, qapp, retained, mode, key):
    to_results(window, qapp)
    model(window, qapp, mode)
    request_results(window)
    assert window._model_colour_actions[key].isEnabled()
    window._model_colour_actions[key].trigger()
    settle(window, qapp, mode)
    assert window._model_colour_mode == key and window._model_colour_actions[key].isChecked()
    back_to_results(window, qapp)


@pytest.mark.parametrize("how", ["toolbar", "menu"])
def test_rapid_sequences_end_at_the_last_choice(window, qapp, retained, how):
    to_results(window, qapp)
    model(window, qapp, "geometry")
    request_results(window)
    choose(window, how, "mesh")
    request_results(window)
    choose(window, how, "geometry")
    request_results(window)
    choose(window, how, "mesh")
    settle(window, qapp, "mesh")
    # Reversed order: the Results choice is last, so it is the one that lands.
    choose(window, how, "geometry")
    choose(window, how, "mesh")
    back_to_results(window, qapp)


def test_pending_frame_display_does_not_replace_a_later_model_choice(window, qapp, retained):
    panel = to_results(window, qapp)
    panel.frame.setValue(1)
    panel.show_results()  # what the frame control's own deferred display does, in this turn
    assert display_records(window)
    window._actions["Geometry"].trigger()
    settle(window, qapp, "geometry")
    back_to_results(window, qapp)
    assert panel.frame.value() == 1


def test_leaving_active_playback_by_an_explicit_choice(window, qapp, retained):
    panel = to_results(window, qapp)
    panel.play()
    assert panel.playback_active
    window._actions["Mesh" if window.mesh is not None else "Geometry"].trigger()
    assert not panel.playback_active
    settle_result_requests(window, qapp)
    assert window._view_mode in {"mesh", "geometry"} and not panel.playback_active
    back_to_results(window, qapp)


def test_late_header_does_not_restart_a_superseded_display(window, qapp, retained, monkeypatch):
    panel = to_results(window, qapp)
    model(window, qapp, "mesh")
    waiting, shown = [], []
    original = window.show_persisted_result
    with monkeypatch.context() as patch:
        patch.setattr(window, "prepare_result_dataset",
                      lambda dataset, on_ready=None, on_cancel=None: waiting.append((on_ready, on_cancel)) or True)
        patch.setattr(window, "show_persisted_result", lambda *a, **k: (shown.append(a), original(*a, **k)))
        window._view_mode_actions["results"].trigger()
        assert len(waiting) == 1
        source = getattr(window, "_result_source_epoch", 0)
        window._actions["Mesh"].trigger()
        assert getattr(window, "_result_source_epoch", 0) == source  # sources are not disposed
        waiting[0][0]()  # the header arrives late
        settle_result_requests(window, qapp)
        assert not shown and window._view_mode == "mesh"
    back_to_results(window, qapp)


def synthetic_host():
    """The production _request_result on an in-memory owner; retries land in app.callbacks."""
    from anyfem.application.workflow import WorkbenchWorkflow
    from test_anypostfe_channels import host
    app = host()
    app.active_job_id = "job"
    app.cancel_result_display = MethodType(WorkbenchWorkflow.cancel_result_display, app)
    return app


def test_navigation_cancels_retry_scheduled_during_retirement_and_keeps_unrelated_work():
    from test_anypostfe_channels import drain
    app = synthetic_host()
    app._result_retirement = SimpleNamespace(done=lambda: False)
    out = []
    app._request_result(lambda cancel: "display", out.append, on_cancel=lambda: out.append("display cancelled"))
    app._request_result(lambda cancel: "inspection", out.append, channel="inspection")
    app._request_result(lambda cancel: "exported", out.append, channel="export", ordered=True)
    assert len(app.callbacks) == 3 and set(app._result_retry_tokens) == {"display", "inspection"}
    app.cancel_result_display()
    assert "display" not in app._result_retry_tokens and "inspection" in app._result_retry_tokens
    app._result_retirement = SimpleNamespace(done=lambda: True, result=lambda: None)
    for retry in list(app.callbacks):  # the three scheduled retries, in order
        app.callbacks.remove(retry)
        retry()
    assert out == ["display cancelled"]
    drain(app, lambda: len(out) == 3)
    assert "display" not in out and set(out) == {"display cancelled", "inspection", "exported"}
    app.close_result_access()


def test_navigation_cancels_running_display_but_not_read_export_or_cold_metadata():
    from threading import Event
    from test_anypostfe_channels import drain
    app = synthetic_host()
    entered, release, out = Event(), Event(), []
    dataset = SimpleNamespace(close=lambda: None, release_reader=lambda: None)
    app.result_datasets = {"job": dataset}

    def display(cancel):
        entered.set()
        release.wait(2)
        return "display"

    app._request_result(display, out.append, on_cancel=lambda: out.append("display cancelled"))
    try:
        assert entered.wait(2)
        app._request_result(lambda cancel: "inspection", out.append, channel="inspection")
        app._request_result(lambda cancel: "cold metadata", out.append, channel="metadata", dataset=dataset)
        app._request_result(lambda cancel: "exported", out.append, channel="export", ordered=True)
        app.cancel_result_display()
    finally:
        release.set()
    drain(app, lambda: len(out) == 4)
    assert set(out) == {"display cancelled", "inspection", "cold metadata", "exported"}
    app.close_result_access()


def test_leaving_results_drops_a_waiting_activation_and_keeps_its_cold_header(window, qapp, retained, monkeypatch):
    panel = to_results(window, qapp)
    job_id = window.active_job_id
    assert window.result_datasets.get(job_id) is not None, "this fixture must have a retained dataset"
    model(window, qapp, "mesh")
    waiting, shown = [], []
    monkeypatch.setattr(window, "prepare_result_dataset",
                        lambda dataset, on_ready=None, on_cancel=None: waiting.append((on_ready, on_cancel)) or True)
    monkeypatch.setattr(panel, "show_results", lambda *a, **k: shown.append(a))
    panel.activate_job(job_id)
    assert len(waiting) == 1 and panel._activation_request is not None
    window._actions["Mesh"].trigger()
    assert panel._activation_request is None
    waiting[0][0]()  # the queued cold header callback arrives late and must be a no-op
    settle(window, qapp, "mesh")
    assert not shown and panel._activation_request is None


def test_typing_mesh_size_keeps_results_view_and_model_choice(window, qapp, retained):
    panel = to_results(window, qapp)
    size = window.panels["Mesh"].size
    size.clear()
    QTest.keyClicks(size, "0.1276")
    qapp.processEvents()
    assert size.text() == "0.1276" and window._view_mode == "results" and not display_records(window)
    model(window, qapp, "mesh")
    size.clear()
    QTest.keyClicks(size, "0.2")
    qapp.processEvents()
    assert size.text() == "0.2" and window._view_mode == "mesh" and not display_records(window)
