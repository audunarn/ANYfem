"""Navigation should leave unrelated document controls alone."""
import os
from unittest.mock import Mock

import numpy as np
import pytest

if os.environ.get("ANYFEM_RUN_QT_TESTS") != "1":
    pytest.skip("enable Qt tests explicitly", allow_module_level=True)

from test_qt_geometry_actions import geometry, qapp, window
from test_qt_result_browser import retained
from test_qt_workbench import settle_result_requests
from anymesher.mesh import Mesh


def plate(window, qapp):
    _, refs = geometry(window)
    window.mesh = Mesh(nodes={i: np.array([x, y, 0.]) for i, (x, y) in
                              enumerate(((0., 0.), (1., 0.), (1., 1.), (0., 1.)), 1)},
                       quads={1: (1, 2, 3, 4)}, elements_of_face={refs[-1].id: [1]})
    window.show_geometry()
    qapp.processEvents()


def test_navigation_keeps_edits_and_document_refresh_is_never_lost(window, qapp, monkeypatch):
    plate(window, qapp)
    tree = Mock(wraps=window.tree.refresh)
    panels = Mock(wraps=window.refresh_panels)
    monkeypatch.setattr(window.tree, "refresh", tree)
    monkeypatch.setattr(window, "refresh_panels", panels)
    size = window.panels["Mesh"].size
    size.setText("0.1276")
    for mode in ("mesh", "geometry"):
        window._view_mode_actions[mode].trigger()
        qapp.processEvents()
        assert window._view_mode_actions[mode].isChecked()
        assert window._view_mode == mode
    for mode in ("thickness", "panels", "intersections", "default"):
        window.set_model_colour_mode(mode)
        qapp.processEvents()
        assert window._model_colour_actions[mode].isChecked()
    assert size.text() == "0.1276"
    assert not tree.called and not panels.called
    assert not window._view_mode_timer.isActive()
    # A coalesced workbench data change on either side of a view event wins.
    window.show_mesh()
    window.mesh = None
    window.show_mesh()
    qapp.processEvents()
    assert window._view_mode_actions["geometry"].isChecked()
    assert tree.called and panels.called


def test_refused_colour_request_restores_the_current_action(window, qapp, monkeypatch):
    plate(window, qapp)
    # A guarded command can return without publishing a new scene.
    monkeypatch.setattr(window, "set_model_colour_mode", lambda mode: None)
    window._model_colour_actions["thickness"].trigger()
    qapp.processEvents()
    assert window._model_colour_actions["default"].isChecked()
    assert not window._view_mode_timer.isActive()


def test_mesh_reselection_keeps_camera_and_submission(window, qapp, monkeypatch):
    plate(window, qapp)
    window.show_mesh()
    qapp.processEvents()
    canvas = window.viewport.canvas
    redraw = Mock(wraps=canvas.redraw)
    monkeypatch.setattr(canvas, "redraw", redraw)
    window.show_mesh()
    qapp.processEvents()
    assert not redraw.called
    window.mesh.nodes[1][0] -= 0.1
    window.show_mesh()
    assert redraw.called


def test_slider_reports_motion_before_single_release_update(window, qapp, monkeypatch):
    panel = window.panels["Visualization"]
    apply = Mock(wraps=panel.apply)
    monkeypatch.setattr(panel, "apply", apply)
    start = panel.transparency.value()
    panel.transparency.setSliderDown(True)
    for delta in (10, 15, 20):
        value = (start + delta) % 100
        panel.transparency.setSliderPosition(value)
        assert panel.transparency_value.text() == f"{value}%"
    assert not apply.called
    panel.transparency.setSliderDown(False)
    assert apply.call_count == 1
    assert window.viewport.visualization.surface_opacity == pytest.approx(1 - value / 100)


def test_frame_control_does_not_refresh_document_or_other_inputs(window, qapp, retained, monkeypatch):
    panel = window.panels["Results"]
    assert window._view_mode == "geometry"
    panel.frame.setValue(1)
    qapp.processEvents()
    assert "Frame 2 of 2" in window.result_browser.status.text()
    panel.frame.setValue(0)
    window._view_mode_actions["results"].trigger()
    settle_result_requests(window, qapp)
    tree = Mock(wraps=window.tree.refresh)
    monkeypatch.setattr(window.tree, "refresh", tree)
    panel.frame.setValue(1)
    settle_result_requests(window, qapp)
    assert window.shape_index == 1 and window._view_mode == "results"
    assert "Frame 2 of 2" in window.result_browser.status.text()
    assert not tree.called
    window.shape_index = 0
    qapp.processEvents()
    assert panel.frame.value() == 0
    assert "Frame 1 of 2" in window.result_browser.status.text()


def test_result_filter_handles_ancestors_and_skips_unchanged_rows(window, qapp, retained, monkeypatch):
    browser = window.result_browser
    viewer = browser.tree
    changes = Mock(wraps=viewer.setRowHidden)
    monkeypatch.setattr(viewer, "setRowHidden", changes)
    stress = browser._items[("field", "stress", "xx")]
    strain = browser._items[("field", "strain", "xx")]

    def visible(item):
        while item is not None:
            if viewer.isRowHidden(item.row(), item.index().parent()):
                return False
            item = item.parent()
        return True

    browser.search.setText("stress")
    assert visible(stress) and not visible(strain)
    changes.reset_mock()
    browser.search.setText("  STRESS ")
    assert not changes.called
    browser.search.setText("xx")
    assert visible(stress) and visible(strain) and viewer.isExpanded(stress.parent().index())
    browser.search.setText("no such component")
    assert not visible(stress) and not visible(strain)
    browser.search.clear()
    assert visible(stress) and visible(strain)
    window.new_project()
    browser.search.setText("stress")
    assert not browser._items


def test_mesh_drag_updates_selection_and_highlights_without_document_refresh(window, qapp, monkeypatch):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from anyfem.selection import MeshEntityRef, entity_tag

    _, refs = geometry(window)
    # Three columns, so the middle column straddles a half-width drag.
    nodes = {1 + x + 4 * y: np.array([x / 3, y / 2, 0.]) for y in range(3) for x in range(4)}
    quads = {10 + i: (n, n + 1, n + 5, n + 4) for i, n in enumerate((1, 2, 3, 5, 6, 7))}
    window.mesh = Mesh(nodes=nodes, quads=quads, elements_of_face={refs[-1].id: list(quads)})
    window.show_geometry()
    qapp.processEvents()
    window._view_mode_actions["mesh"].trigger()
    qapp.processEvents()
    view = window.viewport
    view.set_view("top")
    view.fit()
    window._quick_select("element")
    qapp.processEvents()
    history, revision = window.commands.history(), window.session.revision
    panels = Mock(wraps=window.refresh_panels)
    tree = Mock(wraps=window.tree.refresh)
    monkeypatch.setattr(window, "refresh_panels", panels)
    monkeypatch.setattr(window.tree, "refresh", tree)
    canvas = view.canvas
    surface = canvas.event_widget
    left, mid, right = 3, surface.width() // 2, surface.width() - 4
    top, bottom = 3, surface.height() - 4

    def drag(x0, x1, modifiers=Qt.NoModifier, *, lasso=False, cancel=False):
        view.configure_selection(tool="lasso" if lasso else "box",
                                 depth="visible" if lasso else "through")
        start = QPoint(x0, top)
        points = [QPoint(x1, bottom)]
        if lasso:
            points = [QPoint(x1, top), *points, QPoint(x0, bottom), start]
        QTest.mousePress(surface, Qt.LeftButton, modifiers, start, 0)
        qapp.processEvents()
        after_press = window.selection.ordered_items
        for point in points:
            QTest.mouseMove(surface, point, 0)
            qapp.processEvents()
            assert window.selection.ordered_items == after_press
        if cancel:
            # ANYfem clears the selection and the viewer cancels the gesture.
            QTest.keyClick(surface, Qt.Key_Escape)
            assert not window.selection.ordered_items
        QTest.mouseRelease(surface, Qt.LeftButton, modifiers, points[-1], 0)
        qapp.processEvents()
        if cancel:
            assert not window.selection.ordered_items  # no late selection on release

    def check(*ids):
        items = window.selection.ordered_items
        assert len(items) == len(ids)
        assert set(items) == {MeshEntityRef("element", i) for i in ids}
        assert view.highlighted_tags() == {entity_tag(r) for r in items}
        assert view.canvas is canvas
        assert window.commands.history() == history and window.session.revision == revision
        assert not tree.called and not panels.called
        return items

    drag(left, mid)  # left to right requires full containment
    first = check(10, 13)
    drag(mid, left, Qt.ShiftModifier)  # crossing adds partly enclosed items
    assert check(10, 11, 13, 14)[:len(first)] == first
    drag(left, right, Qt.ControlModifier, lasso=True)
    check(12, 15)
    drag(left, right, Qt.AltModifier)
    check()
    drag(left, mid)
    assert check(10, 13) == first
    drag(left, right, Qt.ControlModifier, lasso=True, cancel=True)
    check()
