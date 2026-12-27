"""The Intersections button: background calculation, stale results and legend."""
import os
import time

import pytest

if os.environ.get("ANYFEM_RUN_QT_TESTS") != "1":
    pytest.skip("set ANYFEM_RUN_QT_TESTS=1", allow_module_level=True)

from test_qt_geometry_actions import qapp, window
from anyfem import commands as cmd
from anyfem.ui.qt.intersection_view import InternalIntersections

JOINT = "#c62828"


def crossing(window):
    for ring in (((0, 0, 0), (4, 0, 0), (4, 4, 0), (0, 4, 0)), ((2, -1, -1), (2, 5, -1), (2, 5, 1), (2, -1, 1))):
        window.run(cmd.AddPlate([window.run(cmd.AddPoint(*point)) for point in ring]))
    window.show_geometry()


def joints(window):
    return [line for line in window.viewport._scene.lines if line.color == JOINT]


def note(window):
    return window.viewport._scene.legend["note"]


def wait(qapp, condition, seconds=60):
    end = time.monotonic() + seconds
    while not condition() and time.monotonic() < end:
        qapp.processEvents(); time.sleep(.01)
    assert condition()


def test_button_shows_crossings_from_the_worker_and_default_restores(window, qapp):
    crossing(window)
    before = [tuple(patch.colors) for patch in window.viewport._scene.faces]
    revision = window.project.geometry.revision
    window._model_colour_actions["intersections"].trigger()
    assert not joints(window) and "Calculating" in note(window)
    wait(qapp, lambda: window._intersection_view._done)
    assert len(joints(window)) == 1 and not note(window)
    assert "Internal intersections" in window.viewport._colour_legend.text()
    assert window.project.geometry.revision == revision and not window.project.geometry.members
    window._model_colour_actions["default"].trigger()
    assert not joints(window) and [tuple(patch.colors) for patch in window.viewport._scene.faces] == before
    window._model_colour_actions["intersections"].trigger()
    assert len(joints(window)) == 1 and window._intersection_view.worker is None      # kept, not repeated


def row(window, name):
    return window.panels["Visualization"].line_rows[name]


def widths(window):
    return {line.color: line.width for line in window.viewport._scene.lines}


def test_sliders_and_colours_change_only_their_own_line_type(window, qapp, held, monkeypatch):
    from PySide6.QtGui import QColor
    from anyfem.ui.qt import tasks
    from anyfem.presentation.intersections import geometry_intersections
    crossing(window); deck = window.run(cmd.AddLine(*[window.run(cmd.AddPoint(*q)) for q in ((1, 1, 0), (1, 3, 0))]))
    window._model_colour_actions["intersections"].trigger()
    wait(qapp, lambda: held, 5)
    window._intersection_view._received(held[0], geometry_intersections(window.project))
    style = window.viewport.visualization
    for name, value in (("plate_edge", 4), ("plate_intersection", 9)):
        row(window, name).slider.setValue(value)
        assert row(window, name).value.text() == f"{value} px"
        wait(qapp, lambda: widths(window).get(getattr(style, name + "_color")) == value, 5)
    assert row(window, "beam_intersection").slider.value() == style.beam_intersection_width
    monkeypatch.setattr(tasks.QColorDialog, "getColor", lambda *args: QColor("#00aa55"))
    row(window, "plate_intersection").colour.click()
    assert widths(window) == {style.plate_edge_color: 4, "#00aa55": 9}
    assert len(held) == 1                                              # restyling never recalculates
    record = window.project.presentation["workspace"]["appearance"]
    assert record["plate_intersection_color"] == "#00aa55" and record["plate_edge_width"] == 4
    window.panels["Visualization"].reset()
    assert widths(window) == {style.plate_edge_color: style.plate_edge_width,
                              style.plate_intersection_color: style.plate_intersection_width}
    assert row(window, "plate_intersection").slider.value() == style.plate_intersection_width


def test_dragging_previews_and_only_the_release_saves(window, qapp, held, monkeypatch):
    crossing(window); window.set_model_colour_mode("intersections")
    controls = window.panels["Visualization"].presentation_controls
    saved = []; monkeypatch.setattr(controls, "save_workspace", lambda: saved.append(1))
    edges = row(window, "plate_edge"); colour = window.viewport.visualization.plate_edge_color
    drawn = lambda: {entry["appearance"]["line_width"] for entry in window.viewport.canvas._entries.values()
                     if entry["appearance"].get("line_color") == colour}
    redrawn = []; show = window.viewport.show
    monkeypatch.setattr(window.viewport, "show", lambda *args, **kw: (redrawn.append(1), show(*args, **kw)))
    edges.slider.setSliderDown(True); edges.slider.setValue(7)
    wait(qapp, lambda: drawn() == {7}, 5)
    assert not saved and not redrawn                                   # only the width of the drawn lines changed
    edges.slider.setValue(1); edges.slider.setSliderDown(False)
    assert drawn() == {1} and window.viewport.visualization.plate_edge_width == 1
    saved.clear(); edges.slider.setSliderDown(True); edges.slider.setValue(7)
    edges.slider.setSliderDown(False)
    assert saved == [1] and window.viewport.visualization.plate_edge_width == 7


def test_dragging_outside_the_view_or_after_a_renderer_switch_is_harmless(window, qapp, held, monkeypatch):
    crossing(window); window.set_model_colour_mode("intersections")
    old = dict(window.viewport._line_type_handles); assert "plate_edge" in old
    window.switch_viewer_backend("software"); window.viewport.preview_line_widths({"plate_edge": 6})
    assert not {id(handle) for handle in old.values()} & {id(h) for h in window.viewport._line_type_handles.values()}
    window.set_model_colour_mode("default"); assert not window.viewport._line_type_handles
    redrawn = []; monkeypatch.setattr(window.viewport.canvas, "redraw", lambda *args: redrawn.append(1))
    window.viewport.preview_line_widths({"plate_edge": 6}); assert not redrawn


def test_restored_view_is_not_overwritten_by_the_old_slider_values(window, qapp, held):
    crossing(window); window.set_model_colour_mode("intersections")
    panel = window.panels["Visualization"]; controls = panel.presentation_controls
    edges = row(window, "plate_edge")
    edges.slider.setValue(8); panel._apply_lines(); saved = controls.record()
    edges.slider.setValue(4); panel._apply_lines()
    controls.restore_record(saved)
    assert edges.slider.value() == 8 and edges.value.text() == "8 px"
    panel.render.setCurrentText("Shaded")
    assert window.viewport.visualization.plate_edge_width == 8


def test_legend_shrinks_after_a_long_note(window, qapp, held):
    from dataclasses import replace
    crossing(window); window.set_model_colour_mode("intersections")
    label, scene = window.viewport._colour_legend, window.viewport._scene
    window.viewport._draw_legend(replace(scene, legend={**scene.legend, "note": ""})); short = label.height()
    window.viewport._draw_legend(replace(scene, legend={**scene.legend, "note": "long " * 60})); assert label.height() > short
    window.viewport._draw_legend(replace(scene, legend={**scene.legend, "note": ""})); assert label.height() == short


def test_view_is_a_wireframe_whatever_the_render_mode(window, qapp, held):
    crossing(window)
    patch = window.viewport._scene.faces[0]
    assert window.viewport._face_style(patch)[1] == 1.
    window.set_model_colour_mode("intersections")
    patch = window.viewport._scene.faces[0]
    assert patch.wireframe and window.viewport._face_style(patch) == ("", 0., False)


def test_supports_and_loads_are_hidden_only_in_this_view(window, qapp, held):
    from anyfem.application import examples
    window._set_project(examples.floating_barge_section()); window.show_geometry()
    symbols = len(window.viewport._scene.arrows)
    assert symbols
    window.set_model_colour_mode("intersections"); assert not window.viewport._scene.arrows
    window.set_model_colour_mode("default"); assert len(window.viewport._scene.arrows) == symbols


def test_edit_during_a_real_calculation_retires_it_and_the_new_model_wins(window, qapp):
    crossing(window)
    window.set_model_colour_mode("intersections")
    wait(qapp, lambda: window._intersection_view.worker is not None and window._intersection_view.worker.process is not None)
    old = window._intersection_view.worker
    window.run(cmd.AddPlate([window.run(cmd.AddPoint(*point)) for point in ((1, 1, 0), (1, 3, 0), (1, 3, 1), (1, 1, 1))]))
    window.show_geometry()
    assert old.cancelled and old.wait(20000) and old.retired
    wait(qapp, lambda: window._intersection_view._done)
    # The planner may draw one joint in pieces: 4 m of the old crossing and 2 m of the new plate.
    length = sum(float(((line.points[-1] - line.points[0]) ** 2).sum() ** .5) for line in joints(window))
    assert abs(length - 6.) < 1e-9 and not note(window)


def add_wall(window, x):
    window.run(cmd.AddPlate([window.run(cmd.AddPoint(*point)) for point in ((x, 1, 0), (x, 3, 0), (x, 3, 1), (x, 1, 1))]))


@pytest.fixture
def ready(window, qapp, monkeypatch):
    """The view after its first calculation, with a worker process that waits for the next edit."""
    monkeypatch.setattr(InternalIntersections, "PREPARE_MS", 0)
    crossing(window); window.set_model_colour_mode("intersections"); view = window._intersection_view
    wait(qapp, lambda: view._done and view._next is not None and view._next.tree is not None)
    return view


def test_the_next_edit_goes_to_the_worker_that_waits_and_that_one_is_replaced(window, qapp, ready):
    waiting, process = ready._next, ready._next.process
    add_wall(window, 1); wait(qapp, lambda: ready.worker is waiting)
    wait(qapp, lambda: ready._done)
    assert waiting.process is process and waiting.wait(20000) and waiting.retired        # one job, then it is gone
    assert len(joints(window)) >= 2 and not note(window)
    wait(qapp, lambda: ready._next is not None); assert ready._next is not waiting


def test_a_worker_that_died_while_it_waited_costs_no_result(window, qapp, ready):
    ready._next.process.terminate(); ready._next.process.join(20)
    add_wall(window, 1); wait(qapp, lambda: ready._done)
    assert len(joints(window)) >= 2 and not note(window)


def test_no_worker_waits_when_it_is_not_wanted(window, qapp, ready):
    box = window.panels["Visualization"].live_intersections
    process = ready._next.process; box.click()                                          # manual calculation
    assert ready._next is None; wait(qapp, lambda: not process.is_alive(), 20)
    box.click(); settle(qapp); add_wall(window, 1); wait(qapp, lambda: ready._next is not None and ready._next.process)
    process = ready._next.process; ready._idle_timer.start(0)                           # long unused
    wait(qapp, lambda: ready._next is None); wait(qapp, lambda: not process.is_alive(), 20)


def test_closing_the_window_ends_the_worker_that_waits(window, qapp, ready):
    waiting = ready._next; window.session.mark_saved(); window.close()
    assert ready._next is None and waiting.cancelled and waiting.wait(20000) and waiting.retired
    ready._prepare(); assert ready._next is None


class HeldWorker:
    """A worker that never finishes by itself."""


@pytest.fixture
def held(monkeypatch):
    started = []
    def start(view):
        worker = HeldWorker(); worker.cancelled = False
        worker.cancel = lambda: setattr(worker, "cancelled", True)
        view.worker = worker; started.append(worker); view._started_sections = view._section_state()
    monkeypatch.setattr(InternalIntersections, "_start", start)
    monkeypatch.setattr(InternalIntersections, "DELAY_MS", 0)
    return started


def test_edit_cancels_and_a_stale_result_is_never_drawn(window, qapp, held):
    from anyfem.presentation.intersections import geometry_intersections
    crossing(window); window.set_model_colour_mode("intersections")
    wait(qapp, lambda: held, 5)
    old = geometry_intersections(window.project)
    window.run(cmd.AddPoint(9, 9, 9)); window.show_geometry()
    assert held[0].cancelled
    window._intersection_view._received(held[0], old)
    assert not joints(window) and "Calculating" in note(window)
    wait(qapp, lambda: len(held) == 2, 5)
    window._intersection_view._received(held[1], geometry_intersections(window.project))
    assert len(joints(window)) == 1


def test_nothing_heavy_starts_or_lands_while_a_mouse_button_is_held(window, qapp, monkeypatch):
    from PySide6.QtCore import Qt
    from anyfem.presentation.intersections import geometry_intersections
    from anyfem.ui.qt import intersection_view as module
    started = []; buttons = [Qt.LeftButton]
    monkeypatch.setattr(module, "_mouse_buttons", lambda: buttons[0])
    monkeypatch.setattr(InternalIntersections, "DELAY_MS", 0)
    monkeypatch.setattr(InternalIntersections, "RETRY_MS", 5)
    monkeypatch.setattr(module, "IntersectionWorker", lambda *_: started.append(1) or 1 / 0)
    crossing(window); window.set_model_colour_mode("intersections")
    def pause():
        end = time.monotonic() + .1
        while time.monotonic() < end: qapp.processEvents()
    pause(); assert not started
    buttons[0] = Qt.NoButton; wait(qapp, lambda: started, 5)
    view = window._intersection_view; found = geometry_intersections(window.project)
    buttons[0] = Qt.LeftButton; view._finish(found); pause()
    assert not joints(window)
    buttons[0] = Qt.NoButton; wait(qapp, lambda: len(joints(window)) == 1, 5)


def test_failure_is_stated_and_not_retried_for_the_same_model(window, qapp, held):
    crossing(window); window.set_model_colour_mode("intersections")
    wait(qapp, lambda: held, 5)
    window._intersection_view._received(held[0], "worker stopped")
    assert "could not be calculated: worker stopped" in note(window)
    window.show_geometry(); qapp.processEvents(); time.sleep(.05); qapp.processEvents()
    assert len(held) == 1


def test_a_line_setting_changed_before_any_colour_mode_is_chosen_is_saved(window, qapp):
    row(window, "plate_edge").slider.setValue(7); settle(qapp)
    assert window.project.presentation["workspace"]["appearance"]["plate_edge_width"] == 7


def settle(qapp):
    end = time.monotonic() + .08
    while time.monotonic() < end: qapp.processEvents()


def test_manual_calculation_starts_only_when_asked_and_once_per_request(window, qapp, held):
    from anyfem.presentation.intersections import geometry_intersections
    crossing(window); panel = window.panels["Visualization"]; button = panel.calculate_intersections
    assert panel.live_intersections.isChecked() and button.isEnabled()
    panel.live_intersections.click()
    window._model_colour_actions["intersections"].trigger(); settle(qapp)
    assert not held and "Press Calculate now" in note(window)
    button.click(); wait(qapp, lambda: held, 5)
    assert "Calculating" in note(window) and button.text() == "Stop"
    window._intersection_view._received(held[0], geometry_intersections(window.project))
    assert len(joints(window)) == 1 and not note(window) and button.text() == "Calculate now"
    window.run(cmd.AddPoint(9, 9, 9)); window.show_geometry(); settle(qapp)
    assert len(held) == 1 and not joints(window) and "Press Calculate now" in note(window)    # no old lines, no new start
    button.click(); wait(qapp, lambda: len(held) == 2, 5)
    button.click(); settle(qapp)
    assert held[1].cancelled and len(held) == 2 and "Press Calculate now" in note(window)
    button.click(); wait(qapp, lambda: len(held) == 3, 5)
    window._intersection_view._received(held[2], "worker stopped"); settle(qapp)
    assert len(held) == 3 and "worker stopped" in note(window)
    button.click(); wait(qapp, lambda: len(held) == 4, 5)


def test_switching_live_calculation_off_stops_it_and_on_starts_it(window, qapp, held):
    crossing(window); window.set_model_colour_mode("intersections"); wait(qapp, lambda: held, 5)
    panel = window.panels["Visualization"]
    assert not panel.calculate_intersections.isEnabled()
    panel.live_intersections.click(); settle(qapp)
    assert held[0].cancelled and len(held) == 1 and "Press Calculate now" in note(window)
    assert panel.calculate_intersections.isEnabled()
    panel.live_intersections.click(); wait(qapp, lambda: len(held) == 2, 5)
    window.set_model_colour_mode("default"); panel.live_intersections.click(); settle(qapp)
    assert held[1].cancelled                                           # also while another view is shown


def test_the_button_keeps_a_finished_result_that_is_marked_incomplete(window, qapp, held):
    from dataclasses import replace
    from anyfem.presentation.intersections import geometry_intersections
    crossing(window); window.panels["Visualization"].live_intersections.click()
    button = window.panels["Visualization"].calculate_intersections
    button.click(); wait(qapp, lambda: held, 5)
    found = replace(geometry_intersections(window.project), complete=False, note="1 curved contact may not be drawn")
    window._intersection_view._received(held[0], found)
    button.click(); settle(qapp)
    assert len(held) == 1 and len(joints(window)) == 1 and "curved contact" in note(window)


def test_live_calculation_takes_over_a_requested_one(window, qapp, held):
    crossing(window); panel = window.panels["Visualization"]; panel.live_intersections.click()
    panel.calculate_intersections.click(); wait(qapp, lambda: held, 5)
    panel.live_intersections.click(); settle(qapp)
    assert len(held) == 1 and not held[0].cancelled and not panel.calculate_intersections.isEnabled()
    panel.live_intersections.click(); settle(qapp)
    assert held[0].cancelled and len(held) == 1 and panel.calculate_intersections.text() == "Calculate now"


def test_leaving_the_view_before_the_start_leaves_a_usable_button(window, qapp, monkeypatch):
    from anyfem.ui.qt import intersection_view as module
    started = []; monkeypatch.setattr(InternalIntersections, "DELAY_MS", 30)
    monkeypatch.setattr(module, "IntersectionWorker", lambda *given: started.append(given))
    crossing(window); button = window.panels["Visualization"].calculate_intersections
    window.set_model_colour_mode("intersections"); assert not button.isEnabled()
    window.set_model_colour_mode("default"); settle(qapp)
    assert button.isEnabled() and window._intersection_view.worker is None and not started


def test_an_edit_in_another_view_retires_the_request_and_frees_the_button(window, qapp, held):
    from anyfem.presentation.intersections import geometry_intersections
    crossing(window); panel = window.panels["Visualization"]; panel.live_intersections.click()
    panel.calculate_intersections.click(); wait(qapp, lambda: held, 5)
    old = geometry_intersections(window.project)
    window.set_model_colour_mode("default"); window.run(cmd.AddPoint(9, 9, 9)); window.show_geometry()
    window._intersection_view._received(held[0], old)
    assert panel.calculate_intersections.text() == "Calculate now"
    window.set_model_colour_mode("intersections"); settle(qapp)
    assert len(held) == 1 and not joints(window) and "Press Calculate now" in note(window)


def test_the_button_works_from_the_mesh_view_and_a_new_project_resets_it(window, qapp, held):
    crossing(window); panel = window.panels["Visualization"]; panel.live_intersections.click()
    record = window.generate_mesh_async(1.)
    wait(qapp, lambda: window.project.mesh_records[record.id].status not in ("running", "queued"))
    window.show_mesh(); assert window._view_mode == "mesh"
    panel.calculate_intersections.click(); wait(qapp, lambda: held, 5)
    assert window._view_mode == "geometry" and panel.calculate_intersections.text() == "Stop"
    window.session.mark_saved(); window.new_project()
    assert held[0].cancelled and panel.calculate_intersections.text() == "Calculate now"


def test_manual_calculation_is_saved_with_the_project_and_reset_restores_live(window, qapp, held):
    crossing(window); panel = window.panels["Visualization"]; controls = panel.presentation_controls
    panel.live_intersections.click(); saved = controls.record()
    assert window.project.presentation["workspace"]["appearance"]["live_intersections"] is False
    panel.reset(); assert panel.live_intersections.isChecked() and window.viewport.visualization.live_intersections
    controls.restore_record(saved)
    assert not panel.live_intersections.isChecked() and not window.viewport.visualization.live_intersections
    old = dict(saved, appearance={k: v for k, v in saved["appearance"].items() if k != "live_intersections"})
    controls.restore_record(old); assert panel.live_intersections.isChecked()


def test_the_button_shows_the_view_and_a_real_manual_result(window, qapp):
    crossing(window); panel = window.panels["Visualization"]; panel.live_intersections.click()
    panel.calculate_intersections.click()
    assert window._model_colour_mode == "intersections"
    wait(qapp, lambda: window._intersection_view._done)
    assert len(joints(window)) == 1 and not note(window)


def test_new_project_and_close_cancel_the_worker(window, qapp, held):
    crossing(window); window.set_model_colour_mode("intersections")
    wait(qapp, lambda: held, 5)
    window.session.mark_saved(); window.new_project()
    assert held[0].cancelled


def test_a_mesh_made_after_the_view_reuses_its_plan_and_after_an_edit_its_steps(window, qapp):
    crossing(window)
    window._model_colour_actions["intersections"].trigger()
    wait(qapp, lambda: window._intersection_view._done)
    used = []
    for size in (1., .5):
        record = window.generate_mesh_async(size)
        wait(qapp, lambda: window.project.mesh_records[record.id].status not in ("running", "queued"))
        used.append(window.project.mesh_records[record.id].summary["execution"]["intersections"])
    window.run(cmd.AddPlate([window.run(cmd.AddPoint(*point)) for point in ((3, -1, -1), (3, 5, -1), (3, 5, 1), (3, -1, 1))]))
    record = window.generate_mesh_async(1.)
    wait(qapp, lambda: window.project.mesh_records[record.id].status not in ("running", "queued"))
    used.append(window.project.mesh_records[record.id].summary["execution"]["intersections"])
    assert used[:2] == ["reused", "reused"] and used[2].startswith("calculated (")


def test_opening_a_project_forgets_the_steps_and_the_abandoned_jobs(window, qapp):
    """Also the same project again: its document id is the same."""
    from anyfem.plan_handover import PlanPacket, plan_shelf
    crossing(window)
    shelf = plan_shelf(window); request = shelf.request(window.project)
    late = PlanPacket(request.working_id, None, None, steps=b"steps")
    shelf.offer(late); assert shelf.request(window.project).steps == b"steps"
    window._mesh_submissions["abandoned"] = request
    window._set_project(window.project)
    assert not window._mesh_submissions
    shelf.offer(late)                                    # a worker that was still running
    after = plan_shelf(window).request(window.project)
    assert after.steps is None and after.working_id != request.working_id


def test_a_mesh_record_deleted_while_it_runs_keeps_no_submission(window, qapp):
    crossing(window)
    record = window.generate_mesh_async(1.)
    assert record.id in window._mesh_submissions
    with window.session.transaction("delete mesh", solver_affecting=False):
        window.project.mesh_records.pop(record.id)
    wait(qapp, lambda: record.id not in window._mesh_submissions)
    assert record.id not in window.project.mesh_records


def saved_crossing(window, held, qapp, path, **changed):
    """A project saved with its lines, and opened again."""
    from dataclasses import replace
    from anyfem.presentation.intersections import geometry_intersections
    crossing(window); window._intersection_controller().calculate(); window.set_model_colour_mode("intersections")
    wait(qapp, lambda: held, 5)
    window._intersection_view._received(held[0], replace(geometry_intersections(window.project), **changed)); assert len(joints(window)) == 1
    window.save_project(path=str(path)); window.set_model_colour_mode("default"); window.new_project(); assert not joints(window)
    held.clear(); window.open_project(str(path))


@pytest.mark.parametrize("live", [True, False])
def test_an_opened_project_shows_its_saved_lines_at_once(window, qapp, held, tmp_path, live):
    from anyfem.presentation.intersections import geometry_intersections
    if not live:
        window.panels["Visualization"].live_intersections.click()
    saved_crossing(window, held, qapp, tmp_path / "a.anyfem")
    window.set_model_colour_mode("intersections"); qapp.processEvents()
    assert window.viewport.visualization.live_intersections == live
    assert len(joints(window)) == 1 and "saved with the project" in note(window)
    assert ("Calculate now" in note(window)) == (not live) and not window.session.dirty
    window.save_project(path=str(tmp_path / "b.anyfem"))                # not calculated yet: the lines go along
    assert list(tmp_path.glob("b*/intersections.lines"))
    if live:
        wait(qapp, lambda: held, 5)
    else:
        for _ in range(20):
            qapp.processEvents(); time.sleep(.01)
        assert not held
        window.panels["Visualization"].calculate_intersections.click(); wait(qapp, lambda: held, 5)
    assert len(joints(window)) == 1
    window._intersection_view._received(held[0], geometry_intersections(window.project))
    assert len(joints(window)) == 1 and not note(window)


def test_saved_lines_do_not_survive_an_edit_and_a_failure_keeps_them(window, qapp, held, tmp_path):
    saved_crossing(window, held, qapp, tmp_path / "a.anyfem")
    window.set_model_colour_mode("intersections"); wait(qapp, lambda: held, 5)
    window._intersection_view._received(held[0], "out of memory")
    assert len(joints(window)) == 1 and "saved with the project" in note(window) and "out of memory" in note(window)
    window.save_project(path=str(tmp_path / "c.anyfem")); window.new_project(); held.clear()
    window.open_project(str(tmp_path / "c.anyfem")); window.set_model_colour_mode("intersections")
    assert len(joints(window)) == 1 and "out of memory" not in note(window)
    window.run(cmd.AddPoint(9, 9, 9)); window.show_geometry()
    assert not joints(window) and "saved" not in note(window)


def test_lines_of_an_older_state_are_not_shown_and_saving_never_fails_over_them(window, qapp, held, tmp_path, monkeypatch):
    path = tmp_path / "a.anyfem"; saved_crossing(window, held, qapp, path)
    window.run(cmd.AddPoint(9, 9, 9))                                   # edited in another view, saved without a calculation
    window.save_project(); window.new_project(); window.open_project(str(path)); window.set_model_colour_mode("intersections")
    assert not joints(window) and "saved" not in note(window)
    monkeypatch.setattr(type(window._intersection_view), "save", lambda *args: 1 / 0)
    window.save_project(); assert not window.session.dirty


@pytest.fixture
def ahead(window, monkeypatch):
    """The calculation in the other views, without the long waits."""
    monkeypatch.setattr(InternalIntersections, "QUIET_S", .1)
    view = window._intersection_view; view._watch.start(10)
    return view


def idle(qapp, seconds=.4):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        qapp.processEvents(); time.sleep(.005)


def test_the_lines_are_calculated_ahead_in_another_view(window, qapp, held, ahead):
    from anyfem.presentation.intersections import geometry_intersections
    idle(qapp); assert not held                                         # nothing to calculate
    crossing(window); wait(qapp, lambda: held, 5); assert getattr(window, "_model_colour_mode", "default") == "default"
    ahead._received(held[0], geometry_intersections(window.project)); idle(qapp)
    assert len(held) == 1 and not joints(window)                        # once, and this view does not change
    window.set_model_colour_mode("intersections"); assert len(joints(window)) == 1 and not note(window)
    idle(qapp); assert len(held) == 1


def test_an_edit_in_another_view_stops_the_calculation_and_a_burst_starts_one(window, qapp, held, ahead):
    crossing(window); wait(qapp, lambda: held, 5)
    for x in range(8):
        window.run(cmd.AddPoint(9, x, 9)); idle(qapp, .04)
    assert held[0].cancelled and len(held) == 1
    wait(qapp, lambda: len(held) == 2, 5); idle(qapp); assert len(held) == 2 and not held[1].cancelled


def test_nothing_is_calculated_ahead_with_live_calculation_off_or_a_mouse_button(window, qapp, held, ahead, monkeypatch):
    from PySide6.QtCore import Qt
    from anyfem.ui.qt import intersection_view
    crossing(window); live = window.panels["Visualization"].live_intersections
    live.click(); idle(qapp); assert not held
    monkeypatch.setattr(intersection_view, "_mouse_buttons", lambda: Qt.LeftButton)
    live.click(); idle(qapp); assert not held
    monkeypatch.setattr(intersection_view, "_mouse_buttons", lambda: Qt.NoButton)
    wait(qapp, lambda: held, 5); live.click(); assert held[0].cancelled
    idle(qapp); assert len(held) == 1


@pytest.mark.parametrize("job", ["mesh", "solve", "submodel"])
def test_a_job_goes_before_the_calculation_ahead(window, qapp, held, ahead, monkeypatch, job):
    crossing(window); wait(qapp, lambda: held, 5)
    from anyfem.ui.qt.submodel_task import submodel_task
    manager, name = {"mesh": (window.mesh_task_manager, "busy"), "solve": (window.job_manager, "active_job_id"),
                     "submodel": (submodel_task(window), "busy")}[job]
    ahead._next = waiting = HeldWorker(); waiting.cancelled = False; waiting.cancel = lambda: setattr(waiting, "cancelled", True)
    with monkeypatch.context() as patch:
        patch.setattr(type(manager), name, property(lambda self: "job"))
        wait(qapp, lambda: held[0].cancelled, 5); idle(qapp); assert len(held) == 1
        assert waiting.cancelled and ahead._next is None                # its memory is for the job
    wait(qapp, lambda: len(held) == 2, 5)


@pytest.mark.parametrize("mode", ["intersections", "panels"])
@pytest.mark.parametrize("waits", [True, False])
def test_no_worker_waits_beside_a_job_in_the_views_either(window, qapp, held, ahead, monkeypatch, mode, waits):
    """The calculation of a view that is shown goes on beside a job; the worker for the edit after it waits for the end of the job."""
    launched = []
    def launch(worker):
        launched.append(worker); worker.cancelled = False; worker.cancel = lambda: setattr(worker, "cancelled", True)
        return worker
    monkeypatch.setattr(ahead, "_launch", launch); monkeypatch.setattr(InternalIntersections, "PREPARE_MS", 10)
    crossing(window); window.set_model_colour_mode(mode); wait(qapp, lambda: held, 5)
    if waits:
        ahead._prepare(); assert ahead._next is launched[0]
    with monkeypatch.context() as patch:
        patch.setattr(type(window.mesh_task_manager), "busy", property(lambda self: True))
        ahead._prepare_timer.start(1); idle(qapp)
        assert ahead._next is None and len(launched) == waits and all(worker.cancelled for worker in launched)
        assert ahead.worker is held[0] and not held[0].cancelled
    wait(qapp, lambda: ahead._next is not None, 5); idle(qapp, .1)
    assert len(launched) == waits + 1 and not launched[-1].cancelled and not ahead._prepare_timer.isActive()


def test_a_calculation_that_was_asked_for_goes_on_beside_a_job(window, qapp, held, ahead, monkeypatch):
    crossing(window); window.panels["Visualization"].live_intersections.click(); window.set_model_colour_mode("intersections")
    window.panels["Visualization"].calculate_intersections.click(); wait(qapp, lambda: held, 5); window.set_model_colour_mode("default")
    monkeypatch.setattr(type(window.mesh_task_manager), "busy", property(lambda self: True)); idle(qapp)
    assert ahead.worker is held[0] and not held[0].cancelled and len(held) == 1


@pytest.mark.parametrize("live", [True, False])
def test_a_closed_project_does_not_stay_in_memory(window, qapp, ahead, held, tmp_path, live):
    import gc, weakref
    empty = tmp_path / "b.anyfem"; switch = window.panels["Visualization"].live_intersections
    if not live:
        switch.click()
    window.save_project(path=str(empty)); window.new_project()
    if switch.isChecked() != True:
        switch.click()
    crossing(window); wait(qapp, lambda: ahead._seen[0] is not None, 5); old = weakref.ref(window.project.geometry)
    if not live:
        switch.click()
    window.new_project(); window.open_project(str(empty)); assert window.viewport.visualization.live_intersections == live
    window.show_geometry(); idle(qapp, .2); del held[:]; gc.collect(); assert ahead._seen[0] is None or ahead._seen[0][0] is window.project.geometry
    assert old() is None


def test_a_cancelled_view_holds_no_model(window, qapp, ahead, held):
    crossing(window); wait(qapp, lambda: ahead._seen[0] is not None, 5); ahead._watch.stop()
    ahead.cancel(); assert ahead._seen == (None, None, 0.)


def test_a_real_calculation_ahead_leaves_no_waiting_worker(window, qapp, ahead):
    crossing(window); wait(qapp, lambda: ahead._done)
    assert not ahead._failed and ahead._next is None and not ahead._prepare_timer.isActive()
    window.set_model_colour_mode("intersections"); assert len(joints(window)) == 1 and ahead.worker is None


def test_saved_lines_go_along_to_a_new_name_before_they_were_looked_at(window, qapp, held, tmp_path):
    saved_crossing(window, held, qapp, tmp_path / "a.anyfem")
    assert window._intersection_view._key is None
    window.save_project(path=str(tmp_path / "b.anyfem"))
    for file in tmp_path.glob("a*/intersections.lines"):
        file.unlink()                                                   # this window looks beside the new name now
    window.save_project(path=str(tmp_path / "c.anyfem")); assert window._intersection_view._key is None
    window.set_model_colour_mode("intersections"); assert len(joints(window)) == 1
    for name in "bc":
        window.set_model_colour_mode("default"); window.new_project(); window.open_project(str(tmp_path / f"{name}.anyfem"))
        window.set_model_colour_mode("intersections"); assert len(joints(window)) == 1


@pytest.mark.parametrize("look", [False, True])
@pytest.mark.parametrize("section", [False, True])
def test_saved_lines_are_there_again_after_an_undo(window, qapp, held, tmp_path, look, section):
    from anyfem.model.sections import PlateSection
    window.panels["Visualization"].live_intersections.click(); saved_crossing(window, held, qapp, tmp_path / "a.anyfem")
    if section:                                                         # it moves no line, and stays
        with window.session.transaction("section"):
            window.project.plate_sections["P"] = PlateSection("P", .01, next(iter(window.project.materials)))
    window.run(cmd.AddPoint(9, 9, 9))
    if look:
        window.set_model_colour_mode("intersections"); assert not joints(window); window.set_model_colour_mode("default")
    window.undo(); window.set_model_colour_mode("intersections")
    assert len(joints(window)) == 1 and "saved with the project" in note(window)


@pytest.mark.parametrize("seen", ["before", "after", "after saving"])
def test_saved_lines_stay_when_a_section_gets_another_thickness(window, qapp, held, tmp_path, seen):
    from anyfem.model.materials import steel
    from anyfem.model.sections import PlateSection
    from anyfem.presentation.intersections import geometry_intersections
    def section(thickness):
        with window.session.transaction("thickness"):
            window.project.plate_sections["P"] = PlateSection("P", thickness, "S355")
            for face in window.project.geometry.faces:
                if window.project.face_sections.get(face) != "P":
                    window.project.face_sections[face] = "P"
    window.panels["Visualization"].live_intersections.click(); crossing(window); window.run(cmd.AddMaterial(steel("S355", .01)))
    section(.01)
    window._intersection_view.calculate(); window.set_model_colour_mode("intersections"); wait(qapp, lambda: held, 5)
    window._intersection_view._received(held[0], geometry_intersections(window.project)); window.save_project(path=str(tmp_path / "a.anyfem"))
    window.set_model_colour_mode("default"); window.new_project(); window.open_project(str(tmp_path / "a.anyfem"))
    if seen == "before":
        window.set_model_colour_mode("intersections")
    before = window.session.revision.model_hash; section(.02); assert window.session.revision.model_hash != before
    if seen == "after saving":
        window.save_project(); section(.03)
    window.set_model_colour_mode("intersections"); assert len(joints(window)) == 1 and "saved with the project" in note(window)
    window.save_project(); window.set_model_colour_mode("default"); window.new_project(); window.open_project(str(tmp_path / "a.anyfem"))
    window.set_model_colour_mode("intersections"); assert len(joints(window)) == 1


def test_a_job_that_starts_just_before_the_calculation_ahead_goes_first(window, qapp, ahead, monkeypatch):
    launched = []; monkeypatch.setattr(ahead, "_launch", lambda worker: launched.append(worker) or worker)
    monkeypatch.setattr(InternalIntersections, "DELAY_MS", 10 ** 6)
    crossing(window); wait(qapp, lambda: ahead._timer.isActive(), 5); assert ahead._hidden and not launched
    ahead._watch.stop()
    with monkeypatch.context() as patch:
        patch.setattr(type(window.mesh_task_manager), "busy", property(lambda self: True))
        ahead._timer.stop(); ahead._start(); assert not launched and not ahead.running
    ahead._start(); assert len(launched) == 1; ahead.worker = None


@pytest.mark.parametrize("live", [True, False])
@pytest.mark.parametrize("left", ["mesh", "default"])
def test_a_start_that_was_armed_in_the_view_is_given_up_when_it_is_left(window, qapp, ahead, monkeypatch, left, live):
    """Then the rules of the other views count: a job goes first, the quiet time, a model with plates."""
    now, launched = [100.], []; monkeypatch.setattr("anyfem.ui.qt.intersection_view.monotonic", lambda: now[0])
    monkeypatch.setattr(ahead, "_launch", lambda worker: launched.append(worker) or worker); ahead._watch.stop()
    monkeypatch.setattr(InternalIntersections, "DELAY_MS", 10 ** 6); monkeypatch.setattr(InternalIntersections, "QUIET_S", 2.)
    button = window.panels["Visualization"].calculate_intersections
    crossing(window)
    if not live:
        window.panels["Visualization"].live_intersections.click()
    window.set_model_colour_mode("intersections")
    if not live:
        ahead._asked = True; ahead._timer.start(10 ** 6)                # asked for, and a mouse button is held
    assert ahead._timer.isActive() and not ahead._hidden
    if left == "mesh":
        monkeypatch.setattr(window, "_view_mode", "mesh")               # the colour mode of the model stays
    else:
        window.set_model_colour_mode("default")
    ahead._timer.stop(); ahead._start(); assert not launched and not ahead.running and not ahead._asked
    assert live or button.isEnabled() and button.text() == "Calculate now"
    with monkeypatch.context() as patch:
        patch.setattr(type(window.job_manager), "active_job_id", property(lambda self: "job"))
        for _ in range(4):
            now[0] += 1; ahead._look()
        assert not ahead.running
    ahead._look(); now[0] += 1.9; ahead._look(); assert not ahead.running
    now[0] += .2; ahead._look(); assert ahead.running == live
    ahead._timer.stop(); ahead._start(); assert len(launched) == live; ahead.worker = None


def test_no_waiting_worker_starts_while_the_view_is_not_shown(window, ahead, monkeypatch):
    from anyfem.presentation.intersections import IntersectionSet
    launched = []; monkeypatch.setattr(ahead, "_launch", lambda worker: launched.append(worker) or worker); ahead._watch.stop()
    ahead._prepare(); assert not launched and ahead._next is None
    ahead._key = ahead._model_key(); ahead._done = True; ahead._current = IntersectionSet()
    window.set_model_colour_mode("intersections"); ahead._prepare(); assert len(launched) == 1; ahead._next = None


def test_another_thickness_starts_the_quiet_time_again(window, qapp, ahead, monkeypatch):
    from anyfem.model.sections import PlateSection
    held = []; monkeypatch.setattr(ahead, "_launch", lambda worker: held.append(worker) or worker)
    monkeypatch.setattr(InternalIntersections, "DELAY_MS", 10 ** 6)
    now = [100.]; monkeypatch.setattr("anyfem.ui.qt.intersection_view.monotonic", lambda: now[0])
    monkeypatch.setattr(InternalIntersections, "QUIET_S", 2.); ahead._watch.stop(); crossing(window)
    ahead._look(); now[0] += 1.9; ahead._look()
    window.run(cmd.AddPlateSection(PlateSection("P", .01, next(iter(window.project.materials)))))
    now[0] += .2; ahead._look(); assert ahead._key is None
    now[0] += 1.9; ahead._look(); assert ahead._key is None
    now[0] += .2; ahead._look(); assert ahead._hidden and ahead.running
    ahead._timer.stop(); window.run(cmd.AddPlateSection(PlateSection("Q", .01, next(iter(window.project.materials)))))
    ahead._start(); assert not held and not ahead.running               # an edit just before it starts
    ahead._look(); now[0] += 1.9; ahead._look(); assert not ahead.running
    now[0] += .2; ahead._look(); assert ahead.running; ahead._timer.stop(); ahead._start(); assert len(held) == 1; ahead.worker = None


@pytest.mark.parametrize("ends", ["result", "nothing", "error", "looked at", "saved"])
def test_the_start_in_another_view_builds_nothing_for_display(window, qapp, ahead, monkeypatch, tmp_path, ends):
    from dataclasses import replace
    from anyfem.presentation.intersections import geometry_intersections
    from anyfem.ui.qt import intersection_view as module
    built, build = [], module.topology_intersections
    monkeypatch.setattr(module, "topology_intersections", lambda project: built.append(1) or build(project))
    held = []; monkeypatch.setattr(ahead, "_launch", lambda worker: held.append(worker) or worker)
    crossing(window); wait(qapp, lambda: held, 5); assert not built and ahead._hidden
    if ends == "result":
        ahead._received(held[0], geometry_intersections(window.project)); assert not built
        window.set_model_colour_mode("intersections"); assert len(joints(window)) == 1 and not built and not note(window)
    elif ends in ("nothing", "error"):
        ahead._received(held[0], replace(build(window.project), complete=False) if ends == "nothing" else "it broke")
        assert not built and ahead._done and ahead.panels is None                           # also not while the model is being turned
        window.set_model_colour_mode("intersections")
        assert ends == "nothing" or "it broke" in note(window)
        assert not joints(window) and len(built) == (ends == "error") and {line.role for line in window.viewport._scene.lines} == {"plate_edge"}
    elif ends == "looked at":
        window.set_model_colour_mode("intersections"); assert len(built) == 1 and not joints(window) and "Calculating" in note(window)
        window.show_geometry(); assert len(built) == 1 and len(held) == 1; ahead.worker = None
    else:
        window.save_project(path=str(tmp_path / "a.anyfem")); assert not built and not list(tmp_path.glob("*/intersections.lines")); ahead.worker = None


@pytest.mark.parametrize("ends", ["nothing", "error"])
def test_a_calculation_ahead_that_fails_leaves_the_saved_lines(window, qapp, ahead, held, monkeypatch, tmp_path, ends):
    from dataclasses import replace
    from anyfem.presentation.intersections import topology_intersections
    from anyfem.ui.qt import intersection_view as module
    ahead._watch.stop(); saved_crossing(window, held, qapp, tmp_path / "a.anyfem"); del held[:]
    read, load = [], module.SavedLines.load; monkeypatch.setattr(module.SavedLines, "load", lambda *given: read.append(1) or load(*given))
    ahead._watch.start(10); wait(qapp, lambda: held, 5)
    ahead._received(held[0], replace(topology_intersections(window.project), complete=False, refusal="it broke") if ends == "nothing" else "it broke")
    assert ahead._done and not read
    window.save_project(path=str(tmp_path / "b.anyfem")); assert list(tmp_path.glob("b*/intersections.lines"))
    window.set_model_colour_mode("intersections"); assert len(joints(window)) == 1 and "could not be calculated again: it broke" in note(window)
    idle(qapp); assert len(held) == 1


@pytest.mark.parametrize("shown", [True, False])
def test_saved_lines_stay_marked_as_approximate_after_a_failure(window, qapp, ahead, held, tmp_path, shown):
    words = "Crossings that are approximate, and may be incomplete: face 1 with face 2"
    saved_crossing(window, held, qapp, tmp_path / "a.anyfem", complete=False, note=words); del held[:]
    if shown:
        window.set_model_colour_mode("intersections"); assert words in note(window)
    wait(qapp, lambda: held, 5); ahead._received(held[0], "it broke"); window.set_model_colour_mode("intersections")
    assert len(joints(window)) == 1 and "could not be calculated again: it broke" in note(window) and note(window).count(words) == 1


@pytest.mark.parametrize("fails", [False, True])
def test_saved_approximate_lines_are_dashed_also_without_the_legend(window, qapp, ahead, held, tmp_path, fails):
    import numpy as np
    from dataclasses import replace
    from anyfem.presentation.intersections import geometry_intersections
    crossing(window); window._intersection_controller().calculate(); window.set_model_colour_mode("intersections"); wait(qapp, lambda: held, 5)
    found = geometry_intersections(window.project)
    ahead._received(held[0], replace(found, plate_lines=(), approximate_plate_lines=found.plate_lines, approximate_points=np.array([(1., 1., 0.)]), complete=False))
    drawn = [np.asarray(line.points).tolist() for line in joints(window)]; assert len(drawn) > 2
    window.save_project(path=str(tmp_path / "a.anyfem")); window.set_model_colour_mode("default"); window.new_project()
    held.clear(); window.open_project(str(tmp_path / "a.anyfem")); window.set_model_colour_mode("intersections")
    if fails:
        wait(qapp, lambda: held, 5); ahead._received(held[0], "it broke"); assert "it broke" in note(window)
    assert [np.asarray(line.points).tolist() for line in joints(window)] == drawn
    assert sum(line.role == "beam_intersection" for line in window.viewport._scene.lines) == 3 and not window.viewport._scene.points


@pytest.mark.parametrize("file_is", ["damaged", "locked"])
@pytest.mark.parametrize("ends", ["looked at", "not looked at"])
def test_an_unreadable_file_of_lines_does_not_hide_why_nothing_was_calculated(window, qapp, ahead, held, monkeypatch, tmp_path, ends, file_is):
    import os
    from dataclasses import replace
    from anyfem.presentation.intersections import topology_intersections
    ahead._watch.stop(); path = tmp_path / "a.anyfem"; saved_crossing(window, held, qapp, path); del held[:]
    [file] = tmp_path.glob("a*/intersections.lines"); refused, opened = [], os.open
    if file_is == "damaged":
        file.write_bytes(b"something else")
    else:
        def locked(name, *given, **named):
            if str(name) == str(file):
                refused.append(name); raise PermissionError(13, "in use by another program", str(name))
            return opened(name, *given, **named)
        monkeypatch.setattr(os, "open", locked)
    ahead._watch.start(10); wait(qapp, lambda: held, 5)
    if ends == "looked at":
        window.set_model_colour_mode("intersections"); window.show_geometry()
    ahead._received(held[0], replace(topology_intersections(window.project), complete=False, note="Only shared edges are shown: the reason"))
    window.set_model_colour_mode("intersections"); assert not joints(window) and "the reason" in note(window)
    assert bool(refused) == (file_is == "locked")


def test_a_result_for_a_closed_window_waits_for_no_mouse_button(window, qapp, ahead, held, monkeypatch):
    from PySide6.QtCore import Qt
    from anyfem.presentation.intersections import geometry_intersections
    from anyfem.ui.qt import intersection_view as module
    crossing(window); wait(qapp, lambda: held, 5); ahead._watch.stop()
    asked = []; monkeypatch.setattr(module, "_mouse_buttons", lambda: asked.append(1) or Qt.LeftButton)
    monkeypatch.setattr(InternalIntersections, "RETRY_MS", 5)
    ahead._received(held[0], geometry_intersections(window.project)); idle(qapp, .1); assert not asked      # nothing to draw in this view
    window.set_model_colour_mode("intersections"); ahead._show(); idle(qapp, .1); assert len(asked) > 2
    monkeypatch.setattr(window, "_closing", True); idle(qapp, .05); del asked[:]
    idle(qapp, .1); assert not asked


def sections_in_use(window):
    from anyfem.model.sections import PlateSection
    material = next(iter(window.project.materials))
    for name in "PQ":
        window.run(cmd.AddPlateSection(PlateSection(name, .01, material)))
    faces = list(window.project.geometry.faces)
    for face in faces:
        window.run(cmd.AssignPlate(face, "P"))
    return faces, lambda section, value: window.run(cmd.AddPlateSection(PlateSection(section, value, material)))


def test_the_panels_are_calculated_ahead_again_after_another_thickness(window, qapp, ahead, held):
    from dataclasses import replace
    from anyfem.presentation.intersections import geometry_intersections
    from anyfem.presentation.panels import PanelView
    crossing(window); faces, thickness = sections_in_use(window); wait(qapp, lambda: held, 5); del held[:-1]
    lines, first, second = geometry_intersections(window.project), PanelView(), PanelView()
    ahead._received(held[0], replace(lines, panels=first)); idle(qapp); assert len(held) == 1 and ahead.panels is first
    thickness("Q", .02); idle(qapp); assert len(held) == 1                       # a section that is not in use
    thickness("P", .02); wait(qapp, lambda: len(held) == 2, 5)
    ahead._received(held[1], replace(lines, panels=second)); idle(qapp); assert len(held) == 2
    window.set_model_colour_mode("intersections"); assert len(joints(window)) == 1 and ahead.panels is second
    window.set_model_colour_mode("default"); thickness("P", .03); wait(qapp, lambda: len(held) == 3, 5)
    ahead._received(held[2], "it broke"); idle(qapp); assert len(held) == 3       # once; the lines stay
    window.set_model_colour_mode("intersections"); assert len(joints(window)) == 1 and not note(window)


@pytest.mark.parametrize("looked", [False, True])
@pytest.mark.parametrize("then", ["survey", "nothing", "error"])
def test_a_later_result_replaces_a_failed_calculation_and_its_message(window, qapp, ahead, held, tmp_path, then, looked):
    from dataclasses import replace
    from anyfem.presentation.intersections import geometry_intersections, topology_intersections
    from anyfem.presentation.panels import PanelView
    crossing(window); faces, thickness = sections_in_use(window); wait(qapp, lambda: held, 5)
    look = lambda: (window.set_model_colour_mode("intersections"), window.set_model_colour_mode("default"))
    ahead._received(held[-1], "it broke")
    if looked: look()
    count = len(held); thickness("P", .02); wait(qapp, lambda: len(held) > count, 5)
    ahead._received(held[-1], {"survey": replace(geometry_intersections(window.project), complete=False, note="two plates overlap", panels=PanelView()),
                               "nothing": replace(topology_intersections(window.project), complete=False, note="another reason"), "error": "another reason"}[then])
    window.set_model_colour_mode("intersections")
    assert len(joints(window)) == (then == "survey") and "it broke" not in note(window)
    assert ("two plates overlap" if then == "survey" else "another reason") in note(window) and ahead._failed == (then != "survey")


def test_a_survey_replaces_saved_lines_after_a_failed_calculation(window, qapp, ahead, held, tmp_path):
    from dataclasses import replace
    from anyfem.presentation.intersections import geometry_intersections
    from anyfem.presentation.panels import PanelView
    crossing(window); faces, thickness = sections_in_use(window)
    wait(qapp, lambda: held, 5); ahead._received(held[-1], geometry_intersections(window.project))
    path = tmp_path / "a.anyfem"; window.save_project(path=str(path)); window.new_project(); del held[:]; window.open_project(str(path))
    wait(qapp, lambda: held, 5); ahead = window._intersection_view; ahead._received(held[-1], "it broke")
    window.set_model_colour_mode("intersections"); assert "could not be calculated again" in note(window); window.set_model_colour_mode("default")
    count = len(held); thickness("P", .02); wait(qapp, lambda: len(held) > count, 5)
    ahead._received(held[-1], replace(geometry_intersections(window.project), complete=False, note="two plates overlap", panels=PanelView()))
    window.set_model_colour_mode("intersections"); assert note(window) == "two plates overlap" and not ahead._failed
    window.save_project(); [file] = tmp_path.glob("a*/intersections.lines"); assert b"it broke" not in file.read_bytes() and b"two plates overlap" in file.read_bytes()
