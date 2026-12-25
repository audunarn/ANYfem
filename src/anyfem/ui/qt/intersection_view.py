"""Background calculation behind the Intersections view of the geometry model."""
from __future__ import annotations

from dataclasses import replace

from PySide6.QtCore import QObject, Qt, QTimer
from PySide6.QtGui import QGuiApplication

from ...presentation.intersections import IntersectionSet, SharedIntersections, topology_intersections
from ...plan_handover import plan_shelf
from ...structural_preparation import StructuralPreparationError
from .geometry_cleaner import DiagnosisWorker, _retain_worker, connect_worker_shutdown


def _mouse_buttons():
    return QGuiApplication.mouseButtons()


class IntersectionWorker(DiagnosisWorker):
    """The owned worker process of the geometry cleaner, with the intersection query."""

    plan_request = None

    def __init__(self, snapshot):
        super().__init__(snapshot, None)

    def _call(self):
        from ...presentation.intersections import intersect_snapshot_project
        return intersect_snapshot_project, {"plan_request": self.plan_request}, "background"


class InternalIntersections(QObject):
    """Shared edges at once, every crossing when the worker is done.

    One result is kept, for one geometry revision and one set of beam edges.
    A newer model cancels the running calculation; leaving the view does not.
    With live calculation off it starts only when asked, and once per request.
    """

    CALCULATING = "Calculating the other crossings; only shared edges are shown"
    WAITING = "Only shared edges are shown. Press Calculate now in Visualization > Intersections view for the other crossings"

    RETRY_MS = 100          # copying the model or redrawing must not interrupt a rotation or a slider
    DELAY_MS = 300          # a burst of edits starts one calculation, not one per edit

    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.worker = None
        self._key = None
        self._current = None
        self._done = False
        self._asked = False         # the button started it; with live calculation on every start is automatic
        self._failed = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._start)

    def _model_key(self):
        project = self.app.project
        # The geometry object itself is kept, so its identity cannot be reused.
        return project.geometry, int(project.geometry.revision), frozenset(project.edge_sections)

    def _is_current(self):
        key = self._model_key()
        return self._key is not None and self._key[0] is key[0] and self._key[1:] == key[1:]

    def lines(self) -> IntersectionSet:
        if not self._is_current():
            self.cancel()
            self._key = self._model_key()
            self._current = topology_intersections(self.app.project)
        self.follow_setting()
        if self._done:
            return self._current
        if self._wanted() and not self.running:
            self._timer.start(0 if self._asked else self.DELAY_MS)
            self._report()
        return replace(self._current, note=self.CALCULATING if self.running else self.WAITING)

    @property
    def live(self):
        return self.app.viewport.visualization.live_intersections

    @property
    def running(self):
        return self.worker is not None or self._timer.isActive()

    def _wanted(self):
        return self.live or self._asked

    def _report(self):
        self.app.panels["Visualization"].show_intersection_state(self.running, self.live)

    def follow_setting(self):
        """Switching live calculation off stops a calculation that nobody asked for."""
        if self.live:
            self._asked = False
        if self.running and not self._wanted():
            self._stop()
        self._report()

    def calculate(self):
        """The button: start for the present model, or stop what the button started."""
        if self.running and not self.live:
            self._asked = False
            self._stop()
        else:
            self.lines()                        # first the present model, which drops an earlier request
            if self._done and self._failed:
                self._done = self._failed = False           # try again
                self._current = topology_intersections(self.app.project)
            self._asked = True
        self.app.set_model_colour_mode("intersections")

    def _stop(self):
        self._timer.stop()
        worker, self.worker = self.worker, None
        if worker is not None:
            worker.cancel()

    def cancel(self):
        self._stop()
        self._key = self._current = None
        self._done = self._asked = self._failed = False
        if not getattr(self.app, "_closing", False):
            self._report()

    def _start(self):
        if self.worker is not None or self._done or not self._is_current() or not self._wanted():
            self._report()
            return
        if getattr(self.app, "_model_colour_mode", None) != "intersections":
            self._asked = False
            self._report()                      # shown again, the view starts anew or waits for the button
            return
        if _mouse_buttons() != Qt.NoButton:
            self._timer.start(self.RETRY_MS)
            return
        try:
            from ...geometry_diagnosis_worker import snapshot_project_for_diagnosis
            worker = IntersectionWorker(snapshot_project_for_diagnosis(self.app.project))
            try:
                worker.plan_request = plan_shelf(self.app).request(self.app.project)
            except StructuralPreparationError:
                pass                    # a mesh setting no mesh accepts; the view does not depend on it
        except Exception as error:
            self._fail(str(error))
            return
        connect_worker_shutdown()
        self.worker = worker
        worker.completed.connect(lambda result, job=worker: self._received(job, result))
        worker.failed.connect(lambda message, job=worker: self._received(job, message))
        _retain_worker(worker)
        worker.start()

    def _received(self, worker, result):
        if worker is not self.worker:
            return
        self.worker = None
        if isinstance(result, SharedIntersections):
            plan_shelf(self.app).offer(result.plan)
            result = result.lines
        if not self._is_current():
            self._report()
            return                      # the redraw after the edit starts the next calculation
        if isinstance(result, IntersectionSet):
            self._finish(result)
        else:
            self._fail(result)

    def _fail(self, message):
        self._failed = True
        self._finish(replace(self._current, complete=False,
                             note=f"Only shared edges are shown. The other crossings could not be calculated: {message}"))

    def _finish(self, result):
        self._current, self._done, self._asked = result, True, False
        self._report()
        self._show()

    def _show(self):
        app = self.app
        if _mouse_buttons() != Qt.NoButton:
            QTimer.singleShot(self.RETRY_MS, self, self._show)
            return
        if app._model_colour_mode == "intersections" and app._view_mode == "geometry" and not app._closing:
            app.guarded(lambda: app.show_geometry())()
