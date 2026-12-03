"""Keep real-Qt tests independent of each other and of the developer's desktop.

Two kinds of state otherwise survive a test:

* ``QtFemWindow`` instances.  ``close()`` does not delete a Qt window, so each
  one stayed alive with its widgets until the interpreter exited.
* Application settings (window geometry, dock layout, theme).  Production code
  keeps them in the per-user native store, so one test's layout shaped the next
  test, parallel workers raced each other, and test runs overwrote the
  developer's own ANYfem layout.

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
        def __init__(self, *args):
            # The application-identity store and the named store stay separate
            # files, as they are separate registry keys in the product.
            if not args:
                super().__init__(_current["application"], native.IniFormat)
            elif args[:2] == _NAMED_STORE:
                super().__init__(_current["named"], native.IniFormat, *args[2:])
            else:
                super().__init__(*args)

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
    ]


def _running_work(window) -> list[str]:
    """Wait, bounded, for window-owned threads and pools; name those still busy."""

    from PySide6.QtCore import QThread, QThreadPool

    busy = []
    for thread in window.findChildren(QThread):
        if thread.isRunning():
            thread.requestInterruption()
            if not thread.wait(_WORK_TIMEOUT_MS):
                busy.append(type(thread).__name__)
    for pool in window.findChildren(QThreadPool):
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
        # ``tree`` is missing when construction failed part way; such a window
        # cannot run its close handler.
        if hasattr(window, "tree") and not window._closing:
            # Closing releases workers and file locks before the C++ object goes.
            # The test is over, so discard whatever it declined to discard.
            window._confirm_discard = lambda *_: True
            window.session.mark_saved()
            if not window.close():
                problems.append("a test window refused to close")
                continue
        busy = _running_work(window) if isinstance(window, QObject) else []
        if busy:
            # Deleting a running QThread aborts the interpreter.
            problems.append("window work still running: " + ", ".join(busy))
            continue
        window.deleteLater()
        if isinstance(window, QObject):
            QCoreApplication.sendPostedEvents(window, QEvent.DeferredDelete)
    if problems:
        raise RuntimeError("; ".join(problems))
