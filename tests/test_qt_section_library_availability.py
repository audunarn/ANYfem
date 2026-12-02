"""The section library button is only enabled when the library browser can actually open.

Regression (2026-12-01): an ANYsection without the ``anysection.gui`` browser (the
released 0.1.0 property catalogue) left "Browse section library..." enabled, and a
click only put an import error in the status bar, so the button appeared to do
nothing.  This module does not need the beam catalogue, so it runs against any
ANYsection install, or none.
"""
import importlib.util
import os

import pytest

if os.environ.get("ANYFEM_RUN_QT_TESTS") != "1":
    pytest.skip("set ANYFEM_RUN_QT_TESTS=1", allow_module_level=True)
pytest.importorskip("PySide6")
from anyfem.ui.qt import engineering
from anyfem.ui.qt.engineering import SectionTask
from test_qt_geometry_actions import qapp, window  # noqa: F401  (shared Qt fixtures)


def _install(monkeypatch, *, package, browser):
    """Pretend ANYsection is (or is not) installed, with or without its GUI browser."""
    real = importlib.util.find_spec
    marker = importlib.machinery.ModuleSpec("anysection", None)

    def find_spec(name, *args, **kwargs):
        if name == "anysection":
            return marker if package else None
        if name == "anysection.gui":
            if not package:
                raise ModuleNotFoundError("No module named 'anysection'")
            return importlib.machinery.ModuleSpec("anysection.gui", None) if browser else None
        return real(name, *args, **kwargs)

    monkeypatch.setattr(engineering.importlib.util, "find_spec", find_spec)


def test_anysection_without_the_browser_disables_the_button_and_says_why(window, monkeypatch):
    _install(monkeypatch, package=True, browser=False)
    task = SectionTask(window)
    try:
        assert not task.library_button.isEnabled()
        tip = task.library_button.toolTip()
        assert "ANYsection" in tip and "section library" in tip.lower()
    finally:
        task.deleteLater()


def test_anysection_with_the_browser_enables_the_button(window, monkeypatch):
    _install(monkeypatch, package=True, browser=True)
    task = SectionTask(window)
    try:
        assert task.library_button.isEnabled()
    finally:
        task.deleteLater()


def test_missing_anysection_still_disables_the_button(window, monkeypatch):
    _install(monkeypatch, package=False, browser=False)
    task = SectionTask(window)
    try:
        assert not task.library_button.isEnabled()
        assert "ANYsection" in task.library_button.toolTip()
    finally:
        task.deleteLater()
