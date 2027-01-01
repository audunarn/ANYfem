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


@pytest.mark.skipif(os.environ.get("ANYFEM_TEST_WEBGPU") != "1", reason="opt-in hardware")
def test_webgpu_deformed_frames_and_visibility_replace_drawn_geometry(qapp, monkeypatch, request):
    monkeypatch.setenv("ANYFEM_QT_TEST_BACKEND", "webgpu")
    window = request.getfixturevalue("window")
    request.getfixturevalue("retained")
    window._view_mode_actions["results"].trigger()
    settle_result_requests(window, qapp)
    vp = window.viewport
    assert vp.canvas.backend_name == "webgpu"
    original = vp._retained_result[1][0]
    old = original.mesh.positions.copy()
    window.panels["Results"].frame.setValue(1)
    settle_result_requests(window, qapp)
    current = vp._retained_result[1][0]
    assert original.removed and current is not original
    assert not np.array_equal(old, current.mesh.positions)
    assert "_retained_topology_key" not in vars(vp._scene)
    assert not vp.canvas.diagnostic_snapshot()["last_render_error"]
    # A visibility-filtered copy may not inherit the full layout token.
    owner = vp._visibility_scene.faces[0].owners_for_polygon(0)[0]
    vp.visibility.set_hidden([owner])
    vp.refresh_visibility()
    assert current.removed


@pytest.mark.skipif(os.environ.get("ANYFEM_TEST_WEBGPU") != "1", reason="opt-in hardware")
def test_recover_from_partial_shell_appearance_write(qapp, monkeypatch, request):
    from dataclasses import replace
    monkeypatch.setenv("ANYFEM_QT_TEST_BACKEND", "webgpu")
    window = request.getfixturevalue("window")
    plate(window, qapp)
    window.show_mesh()
    vp = window.viewport
    original = np.asarray(vp.canvas.capture_image())
    guard, handle = vp._retained_scene[2:]
    scene = vp._scene.copy()
    scene.faces = [replace(scene.faces[0], colors=["#ba304a"])]
    update = type(handle).update_face_colors

    def fail_after_update(self, values):
        update(self, values)
        raise RuntimeError("injected appearance failure")

    with monkeypatch.context() as patch:
        patch.setattr(type(handle), "update_face_colors", fail_after_update)
        with pytest.raises(RuntimeError, match="injected appearance failure"):
            vp._render_scene(scene)
    assert vp._retained_scene is None
    window.show_mesh()
    assert guard.removed and handle.removed
    np.testing.assert_array_equal(original, np.asarray(vp.canvas.capture_image()))


@pytest.mark.skipif(os.environ.get("ANYFEM_TEST_WEBGPU") != "1", reason="opt-in hardware")
def test_webgpu_mesh_colour_opacity_and_owner_lifetime(qapp, monkeypatch, request):
    monkeypatch.setenv("ANYFEM_QT_TEST_BACKEND", "webgpu")
    window = request.getfixturevalue("window")
    _, refs = geometry(window)
    face = refs[-1].id
    mesh = Mesh(nodes={i: np.array([x, y, 0.]) for i, (x, y) in enumerate(
        ((0., 0.), (1., 0.), (1., 1.), (0., 1.), (2., 0.)), 1)},
        quads={10: (1, 2, 3, 4)}, tris={11: (2, 5, 3)}, elements_of_face={face: [10, 11]})
    window.mesh = mesh
    window.show_mesh()
    vp = window.viewport
    vp.canvas.set_top_view()
    vp.canvas.fit_to_scene()
    qapp.processEvents()
    original = np.asarray(vp.canvas.capture_image())
    guard = vp._retained_scene[2]
    geometry_uploads = vp.canvas.diagnostic_snapshot()["geometry_uploads"]
    # A capture renders on demand. Check the widget painted on its own first.
    frames = vp.canvas.diagnostic_snapshot()["frame_count"]
    window.set_model_colour_mode("density")
    qapp.processEvents()
    assert vp.canvas.diagnostic_snapshot()["frame_count"] > frames
    density = np.asarray(vp.canvas.capture_image())
    assert not guard.removed
    assert not np.array_equal(original, density)
    assert len(vp._scene.legend["entries"]) == 2
    tip = window._model_colour_actions["density"].toolTip()
    assert all(label in tip for label, _ in vp._scene.legend["entries"])
    assert vp.canvas.diagnostic_snapshot()["geometry_uploads"] == geometry_uploads
    frames = vp.canvas.diagnostic_snapshot()["frame_count"]
    window.panels["Visualization"].transparency.setValue(55)
    qapp.processEvents()
    assert vp.canvas.diagnostic_snapshot()["frame_count"] > frames
    transparent = np.asarray(vp.canvas.capture_image())
    assert not guard.removed and not np.array_equal(density, transparent)
    assert vp.canvas.diagnostic_snapshot()["geometry_uploads"] == geometry_uploads
    # Full resubmission must agree exactly with in-place style updates.
    vp.canvas.clear()
    window.show_mesh()
    np.testing.assert_array_equal(transparent, np.asarray(vp.canvas.capture_image()))
    window.show_geometry()
    from any3dview import PackedOwnerTable
    pack = Mock(wraps=PackedOwnerTable.from_owners)
    monkeypatch.setattr(PackedOwnerTable, "from_owners", pack)
    window.show_mesh()
    assert not any(call.kwargs.get("triangles") for call in pack.call_args_list)
    np.testing.assert_array_equal(transparent, np.asarray(vp.canvas.capture_image()))
    guard = vp._retained_scene[2]
    # Geometry ownership determines the presentation tag. Losing the face
    # association must rebind both the handle and the pick owners.
    previous_tag = vp._scene.faces[0].tag
    assert previous_tag
    mesh.elements_of_face.clear()
    window.show_mesh()
    assert guard.removed and not vp._scene.faces[0].tag
    assert any(call.kwargs.get("triangles") for call in pack.call_args_list)
    mesh.elements_of_face[face] = [10, 11]
    window.show_mesh()
    assert vp._scene.faces[0].tag == previous_tag
    pack.reset_mock()
    guard = vp._retained_scene[2]
    mesh._anyfem_mesh_record_id = "other"
    window.show_mesh()
    assert guard.removed
    assert any(call.kwargs.get("triangles") for call in pack.call_args_list)
    guard = vp._retained_scene[2]
    mesh.nodes[5][0] = 3.
    window.show_mesh()
    assert guard.removed
    assert not np.array_equal(transparent, np.asarray(vp.canvas.capture_image()))
