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
    """

    RETRY_MS = 100          # copying the model or redrawing must not interrupt a rotation or a slider
    DELAY_MS = 300          # a burst of edits starts one calculation, not one per edit

    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.worker = None
        self._key = None
        self._current = None
        self._done = False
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
            self._current = replace(topology_intersections(self.app.project),
                                    note="Calculating the other crossings; only shared edges are shown")
        if not self._done and self.worker is None and not self._timer.isActive():
            self._timer.start(self.DELAY_MS)
        return self._current

    def cancel(self):
        self._timer.stop()
        worker, self.worker = self.worker, None
        if worker is not None:
            worker.cancel()
        self._key = self._current = None
        self._done = False

    def _start(self):
        if self.worker is not None or self._done or not self._is_current():
            return
        if getattr(self.app, "_model_colour_mode", None) != "intersections":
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
            return                      # the redraw after the edit starts the next calculation
        if isinstance(result, IntersectionSet):
            self._finish(result)
        else:
            self._fail(result)

    def _fail(self, message):
        self._finish(replace(self._current, complete=False,
                             note=f"Only shared edges are shown. The other crossings could not be calculated: {message}"))

    def _finish(self, result):
        self._current, self._done = result, True
        self._show()

    def _show(self):
        app = self.app
        if _mouse_buttons() != Qt.NoButton:
            QTimer.singleShot(self.RETRY_MS, self, self._show)
            return
        if app._model_colour_mode == "intersections" and app._view_mode == "geometry" and not app._closing:
            app.guarded(lambda: app.show_geometry())()
