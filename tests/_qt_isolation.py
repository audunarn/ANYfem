"""Keep real-Qt tests independent of each other and of the developer's desktop.

Three kinds of state otherwise survive a test:

* ``QtFemWindow`` instances.  ``close()`` does not delete a Qt window, so each
  one stayed alive with its widgets until the interpreter exited.
* Application settings (window geometry, dock layout, theme).  Production code
  keeps them in the per-user native store, so one test's layout shaped the next
  test, parallel workers raced each other, and test runs overwrote the
  developer's own ANYfem layout.
* Modifier keys.  A click sent with Shift leaves Qt believing Shift is down, so
  the next test's list rows were selected as with Shift held.

Only test processes are affected; product code is unchanged.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path
from tempfile import mkdtemp

_NAMED_STORE = ("ANY", "ANYfem-Qt")
_WORK_TIMEOUT_MS = 10_000
_counter = itertools.count()
_directory: Path | None = None
_current: dict[str, str] = {}
# Windows that could not be shown to be idle and closed.  Holding them keeps the
# garbage collector from destroying a QObject tree with work still running.
_retained: list = []


def install_settings_isolation() -> None:
    """Replace ``QSettings`` before any product module binds the name."""

    global _directory
    from PySide6 import QtCore

    if _directory is not None:
        return
    native = QtCore.QSettings
    _directory = Path(mkdtemp(prefix="anyfem-test-settings-"))
    _set_stores("session")

    class IsolatedSettings(native):
        def __init__(self, *args, **kwargs):
            # The application-identity store and the named store stay separate
            # files, as they are separate registry keys in the product.
            parent = kwargs.get("parent")
            if not args or (len(args) == 1 and isinstance(args[0], QtCore.QObject)):
                store, parent = "application", args[0] if args else parent
            elif args[:2] == _NAMED_STORE:
                store, parent = "named", args[2] if len(args) > 2 else parent
            else:
                super().__init__(*args, **kwargs)
                return
            super().__init__(_current[store], native.IniFormat)
            if parent is not None:
                self.setParent(parent)

    QtCore.QSettings = IsolatedSettings
    # A plugin may have imported product modules before this conftest.
    for name, module in list(sys.modules.items()):
        if name.startswith("anyfem.") and getattr(module, "QSettings", None) is native:
            module.QSettings = IsolatedSettings


def _set_stores(stem: str) -> None:
    for identity in ("application", "named"):
        _current[identity] = str(_directory / f"{stem}-{identity}.ini")


def new_settings_store() -> None:
    """Give the next test empty settings stores."""

    if _directory is not None:
        _set_stores(str(next(_counter)))


def remove_settings_directory() -> None:
    if _directory is not None:
        import shutil

        shutil.rmtree(_directory, ignore_errors=True)


def main_windows() -> list:
    """Parentless application windows that currently exist."""

    application = sys.modules.get("anyfem.ui.qt.app")
    widgets = sys.modules.get("PySide6.QtWidgets")
    if (application is None or widgets is None
            # A test's stand-in QApplication owns no real windows.
            or not hasattr(widgets.QApplication, "topLevelWidgets")
            or widgets.QApplication.instance() is None):
        return []
    return [
        widget for widget in widgets.QApplication.topLevelWidgets()
        if isinstance(widget, application.QtFemWindow) and widget.parentWidget() is None
        and widget not in _retained
    ]


def _running_work(window) -> list[str]:
    """Wait, bounded, for the window's threads and pools; name those still busy.

    The global pool is included: product jobs such as SAT import run there.
    """

    from PySide6.QtCore import QThread, QThreadPool

    busy = []
    for thread in window.findChildren(QThread):
        if thread.isRunning():
            thread.requestInterruption()
            if not thread.wait(_WORK_TIMEOUT_MS):
                busy.append(type(thread).__name__)
    for pool in [*window.findChildren(QThreadPool), QThreadPool.globalInstance()]:
        if not pool.waitForDone(_WORK_TIMEOUT_MS):
            busy.append(type(pool).__name__)
    return busy


def destroy_windows(windows: list) -> None:
    """Close and delete ``windows``; keep and report any that cannot be."""

    if not windows:
        return  # Must not import Qt: some lanes run without it.
    from PySide6.QtCore import QCoreApplication, QEvent, QObject

    problems = []
    for window in windows:
        # ``button_help`` is assigned at the end of construction.  A window
        # without it cannot run its close handler; leave it alone.
        if not hasattr(window, "button_help"):
            _retained.append(window)
            continue
        if not window._closing:
            # Closing releases workers and file locks before the C++ object goes.
            # The test is over, so discard what it declined to discard; marking
            # saved keeps recovery files out of the developer's profile.
            window._confirm_discard = lambda *_: True
            window.session.mark_saved()
            if not window.close():
                _retained.append(window)
                problems.append("a test window refused to close")
                continue
        busy = _running_work(window) if isinstance(window, QObject) else []
        if busy:
            # Deleting a running QThread aborts the interpreter.
            _retained.append(window)
            problems.append("window work still running: " + ", ".join(busy))
            continue
        window.deleteLater()
        if isinstance(window, QObject):
            QCoreApplication.sendPostedEvents(window, QEvent.DeferredDelete)
    if problems:
        raise RuntimeError("; ".join(problems))


def release_modifiers() -> None:
    """Undo a modifier key that a test's simulated click or key left down."""
    widgets = sys.modules.get("PySide6.QtWidgets")
    application = None if widgets is None else widgets.QApplication.instance()
    # A test's stand-in QApplication has no keyboard, and a test may block Qt imports: import only for a held key.
    if not hasattr(application, "keyboardModifiers") or not application.keyboardModifiers().value:
        return
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    QTest.keyRelease(widgets.QWidget(), Qt.Key_Shift)       # an event without modifiers clears them all
