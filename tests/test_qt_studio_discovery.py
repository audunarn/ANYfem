"""Check Drawings discovery with a held queue and a real Qt thread using a gated lookup."""
import os
import threading
import time
from types import SimpleNamespace

import pytest

if os.environ.get("ANYFEM_RUN_QT_TESTS")!="1":
    pytest.skip("opt-in Qt workbench", allow_module_level=True)
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication, QFileDialog

from anyfem.ui.qt import drawing_workspace


class _HeldPool:
    """Stands in for the lookup QThreadPool: requests are kept, not run."""

    def __init__(self):
        self.jobs = []
        self.cleared = 0

    def start(self, job):
        self.jobs.append(job)

    def clear(self):
        self.cleared += 1


class _Lookup:
    """Recorder for ``find_studio``: result (or an exception) is chosen by the test."""

    def __init__(self):
        self.calls = []
        self.result = None

    def __call__(self, configured=""):
        self.calls.append(configured)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


@pytest.fixture
def qt_app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def lookup(monkeypatch):
    recorder = _Lookup()
    monkeypatch.setattr(drawing_workspace, "find_studio", recorder)
    return recorder


@pytest.fixture
def pane(qt_app, lookup):
    held = _HeldPool()
    workspace = drawing_workspace.DrawingWorkspace(SimpleNamespace())
    workspace.studio_pool = held
    workspace.refresh = lambda: None            # the model is not needed for the lookup
    workspace.settings.setValue("drawings/studio", "")
    try:
        yield workspace
    finally:
        try:
            workspace.dispose()
        finally:
            held.jobs.clear()                   # a held request is dropped even when the test failed
            workspace.deleteLater()
            qt_app.processEvents()


def _run(qt_app, job):
    job.run()
    qt_app.processEvents()


def test_constructor_and_activation_do_no_lookup_on_the_calling_thread(pane, lookup):
    assert lookup.calls == [] and pane.studio is None
    assert "Looking for" in pane.studio_message.text() and not pane.studio_notice.isHidden()
    held = pane.studio_pool
    assert held.jobs == []                       # not even a background request before the first activation
    pane.activate()
    assert len(held.jobs) == 1 and lookup.calls == []
    assert "Looking for" in pane.studio_message.text() and not pane.open_btn.isEnabled()


def test_repeated_activation_is_coalesced_while_a_lookup_is_outstanding(pane, lookup, qt_app, tmp_path):
    exe = tmp_path / "OpenCADStudio.exe"
    lookup.result = exe
    for _ in range(4):
        pane.activate()
    assert len(pane.studio_pool.jobs) == 1
    _run(qt_app, pane.studio_pool.jobs[0])
    assert lookup.calls == [""] and pane.studio == exe
    assert pane.studio_notice.isHidden() and pane.studio_message.text() == ""


def test_next_activation_reflects_installation_and_removal(pane, lookup, qt_app, tmp_path):
    pane.activate()
    _run(qt_app, pane.studio_pool.jobs[-1])
    assert pane.studio is None and "was not found" in pane.studio_message.text()
    assert not pane.studio_notice.isHidden() and not pane.locate_btn.isHidden()
    lookup.result = tmp_path / "OpenCADStudio.exe"
    pane.activate()                              # a reselection looks again
    assert len(pane.studio_pool.jobs) == 2
    _run(qt_app, pane.studio_pool.jobs[-1])
    assert pane.studio == lookup.result and pane.studio_notice.isHidden()
    lookup.result = None                         # and it may disappear again
    pane.activate()
    _run(qt_app, pane.studio_pool.jobs[-1])
    assert pane.studio is None and "was not found" in pane.studio_message.text()


def test_failed_lookup_is_reported_and_retried_by_the_next_activation(pane, lookup, qt_app, tmp_path):
    lookup.result = OSError("denied")
    pane.activate()
    _run(qt_app, pane.studio_pool.jobs[-1])
    assert pane.studio is None and "search for OpenCAD Studio failed" in pane.studio_message.text()
    assert not pane.studio_notice.isHidden()
    lookup.result = tmp_path / "OpenCADStudio.exe"
    pane.activate()
    assert len(pane.studio_pool.jobs) == 2      # a failure does not hold the request
    _run(qt_app, pane.studio_pool.jobs[-1])
    assert pane.studio == lookup.result


def test_locate_persists_the_path_and_ignores_the_earlier_lookup(pane, lookup, qt_app, monkeypatch, tmp_path):
    chosen = tmp_path / "OpenCADStudio.exe"
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(chosen), ""))
    pane.activate()
    first = pane.studio_pool.jobs[0]
    pane._locate()
    assert pane.settings.value("drawings/studio") == str(chosen)
    assert len(pane.studio_pool.jobs) == 2 and pane.studio_pool.jobs[1].configured == str(chosen)
    lookup.result = tmp_path / "Old" / "OpenCADStudio.exe"
    _run(qt_app, first)                          # the lookup of the old setting arrives late
    assert pane.studio is None and "Looking for" in pane.studio_message.text()
    lookup.result = chosen
    _run(qt_app, pane.studio_pool.jobs[1])
    assert lookup.calls == ["", str(chosen)] and pane.studio == chosen


def test_cancelled_locate_changes_nothing(pane, lookup, monkeypatch):
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: ("", ""))
    pane._locate()
    assert pane.studio_pool.jobs == [] and pane.settings.value("drawings/studio") == ""


def test_result_after_dispose_is_ignored_and_later_events_start_nothing(pane, lookup, qt_app, tmp_path):
    pane.activate()
    job = pane.studio_pool.jobs[0]
    pane.dispose()
    assert pane.studio_pool.cleared >= 1
    lookup.result = tmp_path / "OpenCADStudio.exe"
    _run(qt_app, job)
    assert pane.studio is None
    pane.activate()
    pane._request_studio()
    assert len(pane.studio_pool.jobs) == 1


def test_setting_changed_elsewhere_rejects_the_result_and_the_pane_converges(pane, lookup, qt_app, tmp_path):
    pane.activate()
    first = pane.studio_pool.jobs[0]
    pane.settings.setValue("drawings/studio", "X")      # another workspace located it; no _locate here
    lookup.result = tmp_path / "Old.exe"
    _run(qt_app, first)
    assert pane.studio is None and "Looking for" in pane.studio_message.text()
    assert len(pane.studio_pool.jobs) == 2 and pane.studio_pool.jobs[1].configured == "X"
    lookup.result = tmp_path / "New.exe"
    _run(qt_app, pane.studio_pool.jobs[1])
    assert pane.studio == lookup.result and lookup.calls == ["", "X"] and pane.studio_notice.isHidden()


def test_repeated_locate_is_coalesced_and_a_new_choice_drops_the_queued_scan(pane, lookup, monkeypatch, tmp_path):
    choice = [str(tmp_path / "A.exe")]
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (choice[0], ""))
    pane.activate()
    pane._locate()
    assert len(pane.studio_pool.jobs) == 2
    cleared = pane.studio_pool.cleared
    for _ in range(3):
        pane._locate()                           # the same choice again: no new scan, no growth
    assert len(pane.studio_pool.jobs) == 2 and pane.studio_pool.cleared == cleared
    choice[0] = str(tmp_path / "B.exe")
    pane._locate()
    assert len(pane.studio_pool.jobs) == 3 and pane.studio_pool.cleared > cleared
    assert pane.studio_pool.jobs[-1].configured == choice[0]


def _recording_process(monkeypatch):
    launched = []

    class _Process:
        @staticmethod
        def startDetached(program, arguments):
            launched.append((program, arguments))
            return True, 0

    monkeypatch.setattr(drawing_workspace, "QProcess", _Process)
    return launched


def test_queued_result_is_rejected_after_a_fresh_check(pane, lookup, qt_app, monkeypatch, tmp_path):
    launched = _recording_process(monkeypatch)
    pane.activate()
    lookup.result = tmp_path / "Old.exe"
    pane.studio_pool.jobs[0].run()               # its result is queued for the pane but not yet delivered
    lookup.result = None                         # the executable is gone when the user opens the file
    pane.last_file = tmp_path / "View-01.dwg"
    pane._open()
    qt_app.processEvents()                       # now the stale result arrives
    assert pane.studio is None and launched == []
    assert "was not found" in pane.studio_message.text()


def test_dwg_export_checks_again_and_stops_at_the_dialog(pane, lookup, monkeypatch, tmp_path):
    launched = _recording_process(monkeypatch)
    exe = tmp_path / "OpenCADStudio.exe"
    exe.touch()                                  # a file only; nothing is ever run
    revision = SimpleNamespace(document_hash="h")
    pane.app = SimpleNamespace(session=SimpleNamespace(revision=revision))
    pane.source = (SimpleNamespace(revision=revision), ("Assembly", (1,), {}))
    pane.preview_ready = True
    pane.format.setCurrentIndex(1)               # DWG + DXF + PDF
    pane.studio = tmp_path / "Gone.exe"          # what an earlier lookup found
    asked = []
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: asked.append("converter") or ("", ""))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: asked.append("save") or ("", ""))
    lookup.result = None
    pane._export()
    assert lookup.calls == [""] and pane.studio is None and asked == ["converter"]
    lookup.result = exe
    pane._export()
    assert lookup.calls == ["", ""] and pane.studio == exe and asked == ["converter", "save"]
    assert not pane.exporting and launched == []


def test_finished_export_refreshes_the_open_button_without_a_lookup(pane, tmp_path):
    pane.app = SimpleNamespace(session=SimpleNamespace(revision=SimpleNamespace(document_hash="h")),
                               set_status=lambda *a, **k: None)
    pane.studio = tmp_path / "OpenCADStudio.exe"
    pane.export_rel = "Drawings.pdf"
    pane.exporting = True
    assert not pane.open_btn.isEnabled()
    pane._exported(SimpleNamespace(document_hash="h"), tmp_path / "out", "")
    assert pane.open_btn.isEnabled() and pane.last_file == tmp_path / "out" / "Drawings.pdf"
    assert not pane.exporting and pane.studio_pool.jobs == []


class _Gate:
    """``find_studio`` on the real lookup thread: the first call waits for the test; every call is recorded."""

    def __init__(self, results):
        self.results = results
        self.calls, self.threads = [], []
        self.entered, self.release = threading.Event(), threading.Event()

    def __call__(self, configured=""):
        self.calls.append(configured)
        self.threads.append(threading.get_ident())
        if len(self.calls) == 1:
            self.entered.set()
            self.release.wait(5)                 # bounded, so a failing test cannot hang the run
        return self.results.get(configured)


@pytest.fixture
def threaded(qt_app, monkeypatch, tmp_path):
    gate = _Gate({"": tmp_path / "Old.exe", "X": tmp_path / "New.exe"})
    monkeypatch.setattr(drawing_workspace, "find_studio", gate)
    workspace = drawing_workspace.DrawingWorkspace(SimpleNamespace())     # its real lookup pool
    workspace.refresh = lambda: None
    workspace.settings.setValue("drawings/studio", "")
    try:
        yield workspace, gate
    finally:
        gate.release.set()                       # unconditional: the worker must be able to finish
        try:
            workspace.dispose()
        finally:
            assert workspace.studio_pool.waitForDone(5000)
            workspace.deleteLater()
            qt_app.processEvents()


def _wait(qt_app, ready, seconds=5):
    end = time.monotonic() + seconds
    while not ready() and time.monotonic() < end:
        qt_app.processEvents()
        time.sleep(.005)
    return ready()


def test_lookup_runs_on_another_thread_and_is_delivered_to_the_pane(threaded, qt_app):
    pane, gate = threaded
    pane.activate()
    assert gate.entered.wait(5)
    assert gate.threads[0] != threading.get_ident()
    assert pane.studio is None and "Looking for" in pane.studio_message.text()     # the pane is not blocked
    gate.release.set()
    assert _wait(qt_app, lambda: pane.studio is not None)
    assert pane.studio == gate.results[""] and pane.studio_notice.isHidden()


def test_setting_changed_while_the_real_lookup_runs_is_not_published(threaded, qt_app):
    pane, gate = threaded
    pane.activate()
    assert gate.entered.wait(5)
    pane.settings.setValue("drawings/studio", "X")      # changed elsewhere while the scan is running
    gate.release.set()
    assert _wait(qt_app, lambda: pane.studio is not None)
    assert pane.studio == gate.results["X"] and gate.calls == ["", "X"]
    assert _wait(qt_app, lambda: pane.studio_pool.activeThreadCount() == 0)


def test_open_checks_again_just_before_launching(pane, lookup, monkeypatch, tmp_path):
    launched = _recording_process(monkeypatch)
    stale = tmp_path / "OpenCADStudio.exe"
    pane.studio = stale                          # what an earlier lookup found
    pane.last_file = tmp_path / "View-01.dwg"
    lookup.result = None                         # ...but it is gone now
    pane._open()
    assert launched == [] and lookup.calls == [""] and pane.studio is None
    lookup.result = stale
    pane._open()
    assert launched == [(str(stale), [str(pane.last_file)])] and lookup.calls == ["", ""]
    pane.dispose()
    pane._open()                                 # closed: nothing more
    assert len(launched) == 1 and len(lookup.calls) == 2
