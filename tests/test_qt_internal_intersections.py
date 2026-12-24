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


class HeldWorker:
    """A worker that never finishes by itself."""


@pytest.fixture
def held(monkeypatch):
    started = []
    def start(view):
        worker = HeldWorker(); worker.cancelled = False
        worker.cancel = lambda: setattr(worker, "cancelled", True)
        view.worker = worker; started.append(worker)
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


def test_failure_is_stated_and_not_retried_for_the_same_model(window, qapp, held):
    crossing(window); window.set_model_colour_mode("intersections")
    wait(qapp, lambda: held, 5)
    window._intersection_view._received(held[0], "worker stopped")
    assert "could not be calculated: worker stopped" in note(window)
    window.show_geometry(); qapp.processEvents(); time.sleep(.05); qapp.processEvents()
    assert len(held) == 1


def test_new_project_and_close_cancel_the_worker(window, qapp, held):
    crossing(window); window.set_model_colour_mode("intersections")
    wait(qapp, lambda: held, 5)
    window.session.mark_saved(); window.new_project()
    assert held[0].cancelled
