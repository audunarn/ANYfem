"""The Qt teardown helpers must not need Qt when idle, nor hide a bad teardown."""

import os
import sys

import pytest

import _qt_isolation


def test_nothing_to_destroy_does_not_import_qt(monkeypatch):
    # The thread-route lane runs tests without the Qt extra installed.
    for name in ("PySide6", "PySide6.QtCore"):
        monkeypatch.setitem(sys.modules, name, None)
    _qt_isolation.destroy_windows([])


def test_no_held_key_does_not_import_qt_either(monkeypatch):
    """Also after an earlier test has made the application."""
    if os.environ.get("ANYFEM_RUN_QT_TESTS") != "1":
        pytest.skip("Qt opt-in")
    from PySide6.QtWidgets import QApplication
    assert QApplication.instance() or QApplication([])
    for name in ("PySide6", "PySide6.QtCore", "PySide6.QtTest"):
        monkeypatch.setitem(sys.modules, name, None)
    _qt_isolation.release_modifiers()


class _Session:
    def mark_saved(self):
        pass


class _RefusingWindow:
    button_help = object()
    _closing = False
    session = _Session()
    deleted = False

    def close(self):
        return False

    def deleteLater(self):
        self.deleted = True


def test_refused_close_is_reported_and_the_window_is_kept():
    pytest.importorskip("PySide6")
    window = _RefusingWindow()
    with pytest.raises(RuntimeError, match="refused to close"):
        _qt_isolation.destroy_windows([window])
    assert not window.deleted
    assert window in _qt_isolation._retained


def test_window_with_a_running_thread_is_reported_and_kept(monkeypatch):
    QtCore = pytest.importorskip("PySide6.QtCore")
    release = QtCore.QSemaphore()

    class Busy(QtCore.QThread):
        def run(self):
            release.acquire()

    class Window(QtCore.QObject):
        _closing = True
        button_help = object()

    window = Window()
    thread = Busy(window)
    thread.start()
    monkeypatch.setattr(_qt_isolation, "_WORK_TIMEOUT_MS", 50, raising=False)
    deletions = []
    monkeypatch.setattr(window, "deleteLater", lambda: deletions.append(True))
    try:
        with pytest.raises(RuntimeError, match="still running"):
            _qt_isolation.destroy_windows([window])
        assert not deletions
        assert window in _qt_isolation._retained
    finally:
        release.release()
        thread.wait()


def test_the_two_product_settings_identities_use_separate_stores():
    QtCore = pytest.importorskip("PySide6.QtCore")
    # Installed whenever Qt can be imported: some window tests need no opt-in flag.
    assert _qt_isolation._directory is not None
    default = QtCore.QSettings()
    named = QtCore.QSettings("ANY", "ANYfem-Qt")
    assert default.fileName() != named.fileName()
    assert str(_qt_isolation._directory.name) in named.fileName()


def test_a_test_double_application_is_not_scanned(monkeypatch):
    import types

    class QApplication:
        @staticmethod
        def instance():
            return object()

    monkeypatch.setitem(sys.modules, "anyfem.ui.qt.app", types.SimpleNamespace(QtFemWindow=object))
    monkeypatch.setitem(sys.modules, "PySide6.QtWidgets", types.SimpleNamespace(QApplication=QApplication))
    assert _qt_isolation.main_windows() == []


class _UnbuiltWindow:
    """Construction failed before the widgets that closing needs existed."""

    _closing = False
    deleted = False

    def close(self):
        raise AssertionError("an unbuilt window cannot run its close handler")

    def deleteLater(self):
        self.deleted = True


def test_a_window_that_never_finished_construction_is_kept_untouched():
    pytest.importorskip("PySide6")
    window = _UnbuiltWindow()
    _qt_isolation.destroy_windows([window])
    assert not window.deleted
    assert window in _qt_isolation._retained


def test_teardown_discards_even_when_the_test_declined_to():
    pytest.importorskip("PySide6")

    class Window:
        _closing = False
        session = _Session()
        button_help = object()
        deleted = False

        def _confirm_discard(self):
            return False

        def close(self):
            return self._confirm_discard()

        def deleteLater(self):
            self.deleted = True

    window = Window()
    _qt_isolation.destroy_windows([window])
    assert window.deleted


def test_a_busy_global_pool_keeps_the_window(monkeypatch):
    QtCore = pytest.importorskip("PySide6.QtCore")
    release = QtCore.QSemaphore()

    class Job(QtCore.QRunnable):
        def run(self):
            release.acquire()

    class Window(QtCore.QObject):
        _closing = True
        button_help = object()

    window = Window()
    monkeypatch.setattr(_qt_isolation, "_WORK_TIMEOUT_MS", 50)
    pool = QtCore.QThreadPool.globalInstance()
    pool.start(Job())
    try:
        with pytest.raises(RuntimeError, match="still running"):
            _qt_isolation.destroy_windows([window])
        assert window in _qt_isolation._retained
    finally:
        release.release()
        pool.waitForDone()


def test_settings_built_with_only_a_parent_are_redirected():
    QtCore = pytest.importorskip("PySide6.QtCore")
    # Installed whenever Qt can be imported: some window tests need no opt-in flag.
    assert _qt_isolation._directory is not None
    parent = QtCore.QObject()
    for settings in (QtCore.QSettings(parent), QtCore.QSettings(parent=parent),
                     QtCore.QSettings("ANY", "ANYfem-Qt", parent=parent)):
        assert str(_qt_isolation._directory.name) in settings.fileName()
        assert settings.parent() is parent


# Each case starts with what the one before left: without the cleanup after each test the second one fails.
@pytest.mark.parametrize("keys", [("Shift",), ("Control",), ("Shift", "Control"), ("Alt",)], ids="+".join)
def test_simulated_modifier_keys_do_not_reach_the_next_test(keys):
    if os.environ.get("ANYFEM_RUN_QT_TESTS") != "1":
        pytest.skip("Qt opt-in")
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QWidget
    application = QApplication.instance() or QApplication([])
    assert application.keyboardModifiers() == Qt.NoModifier
    held = Qt.NoModifier
    for key in keys:
        held |= getattr(Qt, key + "Modifier")
    for cleaned in (True, False):                   # by the helper, then by the fixture after this test
        widget = QWidget()
        widget.show()
        QTest.mouseClick(widget, Qt.LeftButton, held)
        widget.close()
        assert application.keyboardModifiers() == held
        if cleaned:
            _qt_isolation.release_modifiers()
            assert application.keyboardModifiers() == Qt.NoModifier
