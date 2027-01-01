"""Background calculation behind the Intersections and Panels views of the geometry model."""
from __future__ import annotations

from dataclasses import replace
from threading import Event
from time import monotonic

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QGuiApplication

from ...presentation.colour_modes import PLAN_MODES
from ...presentation.intersections import IntersectionSet, SharedIntersections, topology_intersections
from ...presentation.panels import PanelView
from ...io.intersection_lines import SavedLines, lines_key, same_lines, save_lines
from ...plan_handover import PlanPacket, plan_shelf
from ...structural_preparation import StructuralPreparationError
from .geometry_cleaner import DiagnosisWorker, _retain_worker, connect_worker_shutdown


def _mouse_buttons():
    return QGuiApplication.mouseButtons()


class IntersectionWorker(DiagnosisWorker):
    """The owned worker process of the geometry cleaner, with the intersection query.

    Started without a model it only loads its modules, which takes longer than most updates, and waits for ``give``.
    """

    steps_found = Signal(object)

    def __init__(self, snapshot=None, plan_request=None):
        super().__init__(snapshot, None)
        self.plan_request = plan_request
        self._given = Event()
        if snapshot is not None:
            self._given.set()

    def give(self, snapshot, plan_request):
        self.snapshot, self.plan_request = snapshot, plan_request
        self._given.set()

    def wait_for_work(self, seconds=None):
        return self._given.wait(seconds) and not self.cancelled

    def cancel(self):
        super().cancel()
        self._given.set()                       # a thread that still waits for work ends now

    def _call(self):
        from ...presentation.intersections import intersect_snapshot_project
        return intersect_snapshot_project, {"plan_request": self.plan_request}, "background"

    def _progress(self, value):
        if isinstance(value, PlanPacket):
            self.steps_found.emit(value)
        else:
            super()._progress(value)

    def _calculate(self, work=None):
        if self._given.is_set():
            return super()._calculate()
        from ...job_process import WorkerProcessError
        try:
            return super()._calculate(_Work(self))
        except WorkerProcessError as error:
            if (self.cancelled or getattr(error, "cleanup_failures", None)
                    or error.remote_type not in ("PreparedWorkerEnded", "ContainmentUnavailable")):
                raise
            self.process = self.tree = None     # it ended while it waited; the work gets a new process
            if not self.wait_for_work():
                raise
            return super()._calculate()


class _Work:
    """What the job thread waits for; packing the model happens there, not in the window's thread."""

    def __init__(self, worker):
        self.worker = worker

    def wait(self, seconds):
        if not self.worker.wait_for_work(seconds):
            return None
        return {"plan_request": self.worker.plan_request}, self.worker.snapshot.for_worker()


class InternalIntersections(QObject):
    """Shared edges at once, every crossing when the worker is done.

    One result is kept, for one geometry revision and one set of beam edges.
    A newer model cancels the running calculation; leaving the view does not.
    With live calculation off it starts only when asked, and once per request.

    With live calculation on, it also starts while another view is shown, some time after the last edit, so that the lines
    are there when they are wanted.  A mesh, solve or submodel job goes first: it stops such a calculation, whose steps are kept.
    That is looked at every ``WATCH_MS``: a job that is shorter is not seen, and a calculation that is done before keeps its
    result.  The worker has a low priority in any case.
    Once the view is shown the calculation is its own, and goes on beside a job.  So does one that the button started with live
    calculation off, also after leaving the view: nothing would start it again.

    Only ``_look`` starts one while neither view is shown: a start that the view has armed is given up if neither is shown at
    that moment.  A waiting worker stays after leaving the view, for a quick return.  None waits beside a job, in any view: its
    memory is for the job.

    With live calculation on, one more worker process is started ahead for the next edit in the view.  It holds no model, does one
    calculation like any other, and is given up when the view has not calculated for a while.

    The lines of a finished calculation are saved beside the project.  An opened project shows them at once, until its own
    calculation is done; with live calculation off they stay.  Lines depend on the geometry and the beam edges alone, so when
    a section gets another thickness they are still those of the model, whether they were calculated or came with the project.

    The Panels view shows the same result.  Its panels also depend on the plate and beam sections, the lines do not:
    after a change of these the lines stay, and the worker finds the panels again with the plan that is kept.
    """

    CALCULATING = {"intersections": "Calculating the other crossings; only shared edges are shown",
                   "panels": "Calculating the panels"}
    WAITING = {"intersections": "Only shared edges are shown. "
                                "Press Calculate now in Visualization > Intersections view for the other crossings",
               "panels": "Press Calculate now in Visualization > Intersections view for the panels"}
    SAVED = {True: "Lines saved with the project; they are being calculated again",
             False: "Lines saved with the project. Press Calculate now in Visualization > Intersections view to calculate them again"}

    RETRY_MS = 100          # copying the model or redrawing must not interrupt a rotation or a slider
    DELAY_MS = 300          # a burst of edits starts one calculation, not one per edit
    PREPARE_MS = 1000       # the next worker starts after the present one, not beside it
    IDLE_MS = 10 * 60 * 1000        # a waiting worker costs memory
    WATCH_MS = 1000         # how often a view that is not shown looks for an edit; 0 is never
    QUIET_S = 2.            # and how long the last edit must be ago

    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.worker = None
        self._key = None
        self._current = None
        self._saved = None          # the lines on display that came with the project, until the calculation is done
        self._done = False
        self._asked = False         # the button started it; with live calculation on every start is automatic
        self._with_panels = False   # the button asked: also the panels, whichever view is shown
        self._failed = False
        self._failure = None        # why there is no result
        self._shared = None         # the shared edges that came instead of one before the view was opened
        self._sections = self._started_sections = None      # what the panels were, or are being, found with
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._start)
        self._next = None           # the worker that waits for the next edit
        self._prepare_timer, self._idle_timer = QTimer(self), QTimer(self)
        for timer, action in (self._prepare_timer, self._prepare), (self._idle_timer, self._retire_next):
            timer.setSingleShot(True)
            timer.timeout.connect(action)
        self._hidden = False        # the calculation was started while another view was shown
        self._seen = None, None, 0.             # an edited model, its revision, and when it was seen
        self._watch = QTimer(self)
        self._watch.timeout.connect(self._look)
        if self.WATCH_MS:
            self._watch.start(self.WATCH_MS)

    def _model_key(self):
        return lines_key(self.app.project)

    def _section_state(self):
        """The sections in use, and which of their materials exist."""
        project = self.app.project
        plates = {face: project.plate_sections.get(name) for face, name in project.face_sections.items()}
        return (plates, {edge: project.beam_sections.get(name) for edge, name in project.edge_sections.items()},
                {section.material for section in plates.values() if section is not None} & set(project.materials))

    @property
    def mode(self):
        """The view that is shown; the Intersections view while neither is."""
        mode = getattr(self.app, "_model_colour_mode", None)
        return mode if mode in PLAN_MODES else "intersections"

    def _shown(self):
        return getattr(self.app, "_model_colour_mode", None) in PLAN_MODES and self.app._view_mode == "geometry"

    def _job_running(self):
        """Whether this window has a job, or the one that opened it: the jobs of a submodel run there."""
        app = self.app
        while app is not None:
            if (app.mesh_job_running or app.job_manager.active_job_id is not None or app.job_manager.queued
                    or getattr(getattr(app, "_submodel_task", None), "busy", False)):
                return True
            app = getattr(app, "parent_app", None)
        return False

    def _look(self):
        """Start ahead for a model that has been left alone for a while; a view that is shown starts on its own."""
        app = self.app
        if getattr(app, "_closing", False):
            self._watch.stop()
            return
        if not self.live or self._shown():
            self._seen = None, None, 0.             # it holds the geometry, perhaps of a project that is closed
        if not self.live:
            return
        if self._shown():
            if self._next is not None and self._job_running():
                self._retire_next()
                self._prepare_timer.start(self.PREPARE_MS)          # another one after the job
            return
        if self._job_running():
            if self.running:
                self._stop()
                self._report()
            self._retire_next()                 # its memory is for the job
            self._seen = None, None, 0.
            return
        if self._is_current():
            if self._panels_done() or self.running:         # another thickness needs new panels, although no line moves
                return
        elif self._key is not None:
            self.cancel()                       # for a model that is no more
        key, revision, since = self._seen
        if not self._matches(key) or revision is not app.session.revision:             # also an edit that moves no line
            self._seen = self._model_key(), app.session.revision, monotonic()
        elif monotonic() - since >= self.QUIET_S and app.project.geometry.faces and _mouse_buttons() == Qt.NoButton:
            if not self._is_current():
                self._key = self._model_key()   # what the view shows until the lines are there is built when it is opened
            self._hidden = True
            self._with_panels = self._done
            self._timer.start(self.DELAY_MS)
            self._report()

    def _panels_done(self):
        return self._done and self._sections == self._section_state()

    def _settled(self):
        """Whether the view has all there is for the present model."""
        return self._done and (self.mode != "panels" or self._panels_done())

    @property
    def panels(self):
        """The panels on display (:class:`anyfem.presentation.panels.PanelView`), or None."""
        found = self._current.panels if self._current is not None and self._is_current() and self._settled() else None
        return None if found is None or found.error else found

    def _is_current(self):
        return self._matches(self._key)

    def _matches(self, key):
        return same_lines(key, self._model_key())

    def lines(self) -> IntersectionSet:
        if not self._is_current():
            self.cancel()
            self._key = self._model_key()
        self._first_lines()
        self._hidden = False
        self.follow_setting()
        if self._settled():
            return self._current
        if self._wanted() and not self.running:
            self._timer.start(0 if self._asked else self.DELAY_MS)
            self._report()
        if self._saved is not None and not self._done and self.mode == "intersections":
            note = ". ".join(filter(None, (self.SAVED[self.running], self._saved.note)))
        else:
            note = (self.CALCULATING if self.running else self.WAITING)[self.mode]
        return replace(self._current, panels=None, note=note)

    def _first_lines(self):
        """What there is without a calculation: the shared edges and the lines that came with the project.  It is built when the
        view is opened, also after a calculation that failed before."""
        if self._current is None:
            shared = self._shared or topology_intersections(self.app.project)
            self._saved = self._beside_project(shared)
            self._current = self._saved or shared
            if self._failure is not None and self._current is not self._shared:
                self._current = self._without_result()

    def _has_saved(self):
        """Whether lines came with the project; before the view is opened only whether there may be some."""
        saved = getattr(self.app, "_saved_lines", None)
        return self._saved is not None if self._current is not None else (
            saved is not None and saved.follow(self.app.project, self.app.session.revision.model_hash) and saved.exists())

    def _without_result(self):
        note = ("Only shared edges are shown. The other crossings could not be calculated" if self._saved is None else
                "Lines saved with the project. They could not be calculated again")
        known = None if self._saved is None else self._saved.note               # such as which of the lines are approximate
        return replace(self._current, complete=False, panels=PanelView(error=self._failure),
                       note=". ".join(filter(None, (f"{note}: {self._failure}", known))))

    def _beside_project(self, shared):
        """The lines saved with the project, if they are those of the present model."""
        saved = getattr(self.app, "_saved_lines", None)
        return None if saved is None else saved.load(self.app.project, self.app.session.revision.model_hash, shared)

    def save(self, path):
        """Put the lines beside the saved project, if they are those of the present model."""
        model = self.app.session.revision.model_hash
        if self._is_current() and self._current is not None:
            found = self._current if self._done and not self._failed else self._saved
        else:                                   # not looked at since the project was opened
            found = self._beside_project(IntersectionSet())
        if found is not None and save_lines(path, model, found):
            self.app._saved_lines = SavedLines(path, model, self.app.project)                   # another place or state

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
        else:
            self._retire_next()
        if self.running and not self._wanted():
            self._stop()
        self._report()

    @property
    def will_stop(self):
        """Whether the next button press stops an existing calculation."""
        return self.running and not self.live

    def calculate(self):
        """The button: start for the present model, or stop what the button started."""
        if self.will_stop:
            self._asked = False
            self._stop()
            self._report()
            if not self._shown():
                return  # Only the current Intersections or Panels view needs its status redrawn.
        else:
            self.lines()                        # first the present model, which drops an earlier request
            if self._done and self._failed:
                self._done, self._failed, self._failure, self._shared = False, False, None, None                # try again
                self._current = self._saved or topology_intersections(self.app.project)
            elif self._done and getattr(self._current.panels, "error", ""):
                self._sections = None                       # the panels again; the lines stay
            self._asked = self._with_panels = not self._panels_done()
            if self._asked and not self.running:
                self._timer.start(0)
        self.app.set_model_colour_mode(self.mode)

    def _stop(self):
        self._timer.stop()
        self._with_panels = False
        worker, self.worker = self.worker, None
        if worker is not None:
            worker.cancel()

    def _prepare(self):
        if self._next is not None or not self.live or getattr(self.app, "_closing", False):
            return
        if not self._shown():
            return                              # no edit waits for it; the next calculation starts its own process
        if self._job_running():
            self._prepare_timer.start(self.PREPARE_MS)
            return
        self._next = self._launch(IntersectionWorker())
        self._idle_timer.start(self.IDLE_MS)

    def _retire_next(self):
        self._prepare_timer.stop()
        self._idle_timer.stop()
        worker, self._next = self._next, None
        if worker is not None:
            worker.cancel()

    def _launch(self, worker):
        connect_worker_shutdown()
        worker.completed.connect(lambda result, job=worker: self._received(job, result))
        worker.failed.connect(lambda message, job=worker: self._received(job, message))
        worker.steps_found.connect(lambda packet: plan_shelf(self.app).interim(packet))
        _retain_worker(worker)
        worker.start()
        return worker

    def cancel(self):
        self._stop()
        if getattr(self.app, "_closing", False):
            self._retire_next()
        self._key = self._current = self._saved = None
        self._done = self._asked = self._failed = False
        self._failure = self._shared = None
        self._seen = None, None, 0.                 # it holds the geometry too
        if not getattr(self.app, "_closing", False):
            self._report()

    def _start(self):
        done = self._panels_done() if self._with_panels else self._settled()
        if self.worker is not None or done or not self._is_current() or not self._wanted():
            self._report()
            return
        if not self._shown() and not self._hidden:
            self._asked = self._with_panels = False
            self._report()                      # shown again, the view starts anew or waits for the button; else ``_look`` starts
            return
        if not self._shown() and (self._job_running() or self._seen[1] is not self.app.session.revision):
            self._report()                      # a job or an edit came first; ``_look`` starts again after it
            return
        if _mouse_buttons() != Qt.NoButton:
            self._timer.start(self.RETRY_MS)
            return
        try:
            from ...geometry_diagnosis_worker import snapshot_project_for_diagnosis
            self._started_sections = self._section_state()
            snapshot, request = snapshot_project_for_diagnosis(self.app.project), None
            try:
                request = plan_shelf(self.app).request(self.app.project)
            except StructuralPreparationError:
                pass                    # a mesh setting no mesh accepts; the view does not depend on it
            if self._next is None or self._next.finished_run:
                self.worker = self._launch(IntersectionWorker(snapshot, request))
            else:
                self.worker, self._next = self._next, None
                self.worker.give(snapshot, request)
        except Exception as error:
            self._fail(str(error))
            return
        self._idle_timer.stop()
        if not self._hidden:
            self._prepare_timer.start(self.PREPARE_MS)

    def _received(self, worker, result):
        if worker is self._next:
            self._next = None           # it could not wait; the next calculation starts its own
        if worker is not self.worker:
            return
        self.worker = None
        if isinstance(result, SharedIntersections):
            plan_shelf(self.app).offer(result.plan)
            result = result.lines
        if not self._is_current():
            self._report()
            return                      # the redraw after the edit starts the next calculation
        if self._done and self._sections == self._section_state() != self._started_sections:
            self._asked = self._with_panels = False         # sections that were changed back meanwhile: the panels on display are right
            self._report()
            return
        if isinstance(result, IntersectionSet):
            nothing = not result.complete and result.panels is None             # neither a plan nor a survey
            if nothing and self._current is None:
                self._shared = result                       # it says why, should the lines beside the project be of no use
            known = self._done and not self._failed
            if nothing and (known or self._has_saved()):
                self._fail(result.refusal or "the crossings could not be calculated")           # the lines that are known stay
                return
            if known and (self._current.complete or not result.complete):
                result = replace(self._current, panels=result.panels)           # asked for the panels only
            self._failed, self._failure = nothing, None
            self._finish(result)
        else:
            self._shared = None
            self._fail(result)

    def _fail(self, message):
        if self._done and not self._failed:                      # the lines are known; only the panels were asked for
            self._finish(replace(self._current, panels=PanelView(error=str(message))))
            return
        self._failed, self._failure = True, str(message)
        self._finish(None if self._current is None else self._without_result())

    def _finish(self, result):
        self._current, self._done, self._asked, self._with_panels = result, True, False, False
        self._sections = self._started_sections
        self._report()
        self._show()

    def _show(self):
        app = self.app
        if app._closing or not self._shown():
            return                              # a view that is opened later draws what there is by itself
        if _mouse_buttons() != Qt.NoButton:
            QTimer.singleShot(self.RETRY_MS, self, self._show)
            return
        app.guarded(lambda: app.show_geometry())()
