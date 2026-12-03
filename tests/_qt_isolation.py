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

_PRODUCT_STORES = ((), ("ANY", "ANYfem-Qt"))
_counter = itertools.count()
_directory: Path | None = None
_current: str | None = None


def install_settings_isolation() -> None:
    """Replace ``QSettings`` before any product module binds the name."""

    global _directory, _current
    from PySide6 import QtCore

    if _directory is not None:
        return
    native = QtCore.QSettings
    _directory = Path(mkdtemp(prefix="anyfem-test-settings-"))
    _current = str(_directory / "session.ini")

    class IsolatedSettings(native):
        def __init__(self, *args):
            if args in _PRODUCT_STORES:
                super().__init__(_current, native.IniFormat)
            else:
                super().__init__(*args)

    QtCore.QSettings = IsolatedSettings


def new_settings_store() -> None:
    """Give the next test an empty settings store."""

    global _current
    if _directory is not None:
        _current = str(_directory / f"{next(_counter)}.ini")


def remove_settings_directory() -> None:
    if _directory is not None:
        import shutil

        shutil.rmtree(_directory, ignore_errors=True)


def main_windows() -> list:
    """Parentless application windows that currently exist."""

    application = sys.modules.get("anyfem.ui.qt.app")
    widgets = sys.modules.get("PySide6.QtWidgets")
    if application is None or widgets is None or widgets.QApplication.instance() is None:
        return []
    return [
        widget for widget in widgets.QApplication.topLevelWidgets()
        if isinstance(widget, application.QtFemWindow) and widget.parentWidget() is None
    ]


def destroy_windows(windows: list) -> None:
    from PySide6.QtCore import QCoreApplication, QEvent

    for window in windows:
        if not window._closing:
            # Closing releases workers and file locks before the C++ object goes.
            window.session.mark_saved()
            window.close()
        window.deleteLater()
    if windows:
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
