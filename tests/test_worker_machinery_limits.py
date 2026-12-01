"""The two worker-machinery limits recorded at ANYfem #50, reproduced and fixed.

1. ``_cleanup_worker`` could raise out of its own teardown: the exception
   replaced the job's original error (or a completed result's verdict) and
   the remaining teardown steps (join, tree close, control pipe close) were
   skipped.  Teardown must never raise; every failed step is a recorded
   cleanup failure, so the caller fails closed and the original error keeps
   its identity.
2. Cancel-then-shutdown: the parent forwarded a cancellation through a shared
   ``multiprocessing.Event``.  When the worker was hard-stopped (a shutdown)
   while its watcher thread slept in ``Event.wait()``, the parent's later
   ``Event.set()`` waited forever in ``Condition.notify`` for the dead
   sleeper to wake, so the job thread hung (and a hard stop while the
   watcher held the Event's lock hung every later ``is_set()``).  This
   applied to every process job.  Forwarding a cancellation must never
   block on the worker's state.
"""

from __future__ import annotations

import os
import sys
import threading
import time

import pytest

import job_process_helpers as helpers
import anyfem.job_process as job_process
from anyfem.document import DocumentSession
from anyfem.job_process import WorkerProcessError, run_in_worker_process
from anyfem.jobs import _cancellation_token
from anyfem.model.project import Project

CONTAINED = sys.platform in ("win32", "linux", "darwin")
requires_containment = pytest.mark.skipif(
    not CONTAINED, reason="contained worker trees need Windows, Linux or macOS"
)


def _snapshot():
    return DocumentSession(Project("worker machinery")).snapshot()


def _run(function, *, token=None, containment=False, on_process=None, on_tree=None,
         kwargs=None, progress=None):
    return run_in_worker_process(
        function=function,
        kwargs=kwargs or {},
        snapshot=_snapshot(),
        project_override=None,
        progress=progress if progress is not None else (lambda value: None),
        token=token if token is not None else _cancellation_token(),
        containment=containment,
        on_process=on_process,
        on_tree=on_tree,
    )


# ----------------------------------------------------------------------
# 1. teardown never raises
# ----------------------------------------------------------------------
class _Handle:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


class _Tree:
    """A WorkerTree stand-in with one raising step."""

    def __init__(self, raise_in):
        self.raise_in = raise_in
        self.terminated = True
        self.owns_worker = True
        self.closed = False
        self.cleanup_failures = []

    def terminate(self):
        if self.raise_in == "terminate":
            raise RuntimeError("terminate exploded")

    def confirm_retirement(self, deadline):
        if self.raise_in == "confirm_retirement":
            raise ValueError("job query exploded")
        return None

    def close(self):
        self.closed = True
        if self.raise_in == "close":
            raise RuntimeError("close exploded")


class _Process:
    pid = 4242

    def __init__(self, raise_in=None, alive=False):
        self.raise_in = raise_in
        self.alive = alive
        self.joined = False

    def is_alive(self):
        if self.raise_in == "is_alive":
            raise ValueError("process object is closed")
        return self.alive

    def join(self, timeout=None):
        self.joined = True
        if self.raise_in == "join":
            raise OSError("join exploded")

    def terminate(self):
        if self.raise_in == "terminate":
            raise PermissionError("access denied")


@pytest.mark.parametrize("tree_raise", ["terminate", "confirm_retirement", "close"])
def test_cleanup_worker_never_raises_when_a_tree_step_raises(tree_raise):
    process, tree, control = _Process(), _Tree(tree_raise), _Handle()
    failures = job_process._cleanup_worker(process, _Handle(), _Handle(), tree, control, _Handle(), True)
    assert any("exploded" in failure for failure in failures), failures
    # The remaining steps still ran: the worker was reaped, the tree handle
    # and the control pipe were released.
    assert process.joined and tree.closed and control.closed


@pytest.mark.parametrize("process_raise", ["is_alive", "join", "terminate"])
def test_cleanup_worker_never_raises_when_a_process_step_raises(process_raise):
    process, control = _Process(process_raise, alive=process_raise == "terminate"), _Handle()
    failures = job_process._cleanup_worker(process, _Handle(), _Handle(), None, control, _Handle(), True)
    assert failures, "a raising teardown step must be a recorded cleanup failure"
    assert control.closed


@requires_containment
@pytest.mark.parametrize("function, expected", [(helpers.fail, "ValueError"), (helpers.add, "WorkerCleanupFailed")])
def test_a_raising_retirement_check_keeps_the_original_outcome(monkeypatch, function, expected):
    """A raising native inspection must not replace the job's own verdict."""

    def raising_inspection(*args, **kwargs):
        raise ValueError("native inspection exploded")

    if os.name == "nt":
        monkeypatch.setattr(job_process, "_windows_job_active_processes", raising_inspection)
    else:
        monkeypatch.setattr(job_process, "_retirement_survivor", raising_inspection)
    processes = []
    with pytest.raises(WorkerProcessError) as error:
        _run(function, containment=True, on_process=processes.append)
    assert error.value.remote_type == expected
    assert any("native inspection exploded" in failure for failure in error.value.cleanup_failures)
    assert processes and not processes[0].is_alive(), "the worker must not outlive a failed cleanup"


class _Unprintable(Exception):
    def __str__(self):
        raise RuntimeError("cannot format")


def test_cleanup_worker_records_an_unprintable_exception():
    class Tree(_Tree):
        def confirm_retirement(self, deadline):
            raise _Unprintable()

    process, tree, control = _Process(), Tree(None), _Handle()
    failures = job_process._cleanup_worker(process, _Handle(), _Handle(), tree, control, _Handle(), True)
    assert any("_Unprintable" in failure for failure in failures), failures
    assert process.joined and tree.closed and control.closed


def _pipe_recording_context(monkeypatch, fail_on_call=None, process_error=None):
    import multiprocessing

    real_context = multiprocessing.get_context("spawn")
    pipes, calls = [], []

    class ContextProxy:
        def Pipe(self, *args, **kwargs):
            calls.append(args)
            if len(calls) == fail_on_call:
                raise OSError("pipe allocation failed")
            ends = real_context.Pipe(*args, **kwargs)
            pipes.extend(ends)
            return ends

        def Process(self, *args, **kwargs):
            raise process_error or AssertionError("no worker may be created")

    monkeypatch.setattr(multiprocessing, "get_context", lambda method: ContextProxy())
    return pipes


def test_a_failing_cancel_pipe_allocation_releases_the_result_pipe(monkeypatch):
    pipes = _pipe_recording_context(monkeypatch, fail_on_call=2)
    with pytest.raises(OSError, match="pipe allocation failed"):
        _run(helpers.add)
    assert pipes and all(connection.closed for connection in pipes), "a pipe end leaked"


@pytest.mark.skipif(os.name != "nt", reason="the job object is the Windows containment mechanism")
def test_a_containment_refusal_closes_every_pipe(monkeypatch):
    def refuse():
        raise OSError("no job objects here")

    monkeypatch.setattr(job_process, "_create_kill_on_close_job", refuse)
    pipes = _pipe_recording_context(monkeypatch)
    with pytest.raises(WorkerProcessError) as error:
        _run(helpers.add, containment=True)
    assert error.value.remote_type == "ContainmentUnavailable"
    assert len(pipes) >= 4 and all(connection.closed for connection in pipes), "a pipe end leaked"


def test_a_failing_control_pipe_allocation_releases_every_pipe(monkeypatch):
    pipes = _pipe_recording_context(monkeypatch, fail_on_call=3)
    with pytest.raises(OSError, match="pipe allocation failed"):
        _run(helpers.add, containment=True)
    assert len(pipes) == 4 and all(connection.closed for connection in pipes), "a pipe end leaked"


@pytest.mark.skipif(os.name != "nt", reason="the job object is the Windows containment mechanism")
def test_a_failing_process_construction_releases_the_job_object(monkeypatch):
    closed_jobs = []
    real_close = job_process._close_job_handle_quietly
    monkeypatch.setattr(job_process, "_close_job_handle_quietly",
                        lambda job: (closed_jobs.append(job), real_close(job)))
    pipes = _pipe_recording_context(monkeypatch, process_error=RuntimeError("no process object"))
    with pytest.raises(RuntimeError, match="no process object"):
        _run(helpers.add, containment=True)
    assert [job for job in closed_jobs if job is not None], "the allocated job object was not released"
    assert len(pipes) == 6 and all(connection.closed for connection in pipes), "a pipe end leaked"


def test_a_failing_note_never_replaces_the_in_flight_error():
    class NoNotes(Exception):
        def add_note(self, note):
            raise TypeError("notes refused")

    error = NoNotes("the original failure")
    job_process._cleanup_note(error, ["the tree was not retired"])
    assert error.cleanup_failures == ["the tree was not retired"]


# ----------------------------------------------------------------------
# 2. cancel-then-shutdown never hangs
# ----------------------------------------------------------------------
@pytest.mark.parametrize("containment", [False, pytest.param(True, marks=requires_containment)])
def test_cancel_after_a_hard_stop_does_not_hang_the_job_thread(containment):
    """Deterministic order: the worker's watcher is waiting, the worker is
    hard-stopped (what a shutdown does), and only then is the cancellation
    processed by the job thread."""

    token = _cancellation_token()
    owned = {}

    def progress(value):
        if str(value) != "parked":
            return
        # A shutdown stops the owned tree (contained) or the worker itself ...
        if containment:
            owned["tree"].terminate()
        else:
            owned["process"].terminate()
        owned["process"].join(10)
        assert not owned["process"].is_alive(), "the hard stop must land before the cancellation"
        # ... and the user's cancellation reaches the job thread afterwards.
        token.cancel("cancelled by caller")
        owned["cancelled_after_stop"] = True

    outcome = {}

    def job():
        try:
            outcome["value"] = _run(
                helpers.park_then_sleep,
                token=token,
                containment=containment,
                on_process=lambda process: owned.__setitem__("process", process),
                on_tree=(lambda process, tree: owned.__setitem__("tree", tree)) if containment else None,
                progress=progress,
            )
        except BaseException as error:  # noqa: BLE001 - inspected below
            outcome["error"] = error

    thread = threading.Thread(target=job, name="cancel-then-shutdown", daemon=True)
    thread.start()
    thread.join(30)
    assert not thread.is_alive(), "the job thread hung forwarding a cancellation to a stopped worker"
    assert owned.get("cancelled_after_stop"), "the stop-then-cancel order was never exercised"
    assert "value" not in outcome, "a stopped, cancelled job must not publish a result"
    assert isinstance(outcome.get("error"), WorkerProcessError), outcome.get("error")
    assert not owned["process"].is_alive()


@pytest.mark.parametrize("containment", [
    False,
    # JobManager contains the analysis worker on Windows only (jobs.py).
    pytest.param(True, marks=pytest.mark.skipif(os.name != "nt", reason="JobManager containment is Windows-only")),
])
def test_job_manager_cancel_then_shutdown_ends_the_job(containment):
    """The application path (a smoke check, not a deterministic reproduction):
    a user cancel immediately followed by closing the application.  The job reaches a terminal state in bounded time and
    its worker does not survive (the shared-Event hazard covered every
    process job, so the plain and the contained worker are both checked)."""

    from anyfem.jobs import JobManager
    from anyfem.model.records import AnalysisDefinition, JobStatus

    project = Project("cancel then shutdown")
    manager = JobManager(project, executor="process")
    record = manager.submit(
        AnalysisDefinition("Job"), DocumentSession(project).snapshot(), helpers.park_then_sleep,
        containment=containment,
    )
    deadline = time.monotonic() + 60
    while not any(str(event.message) == "parked" for event in manager.poll()):
        assert time.monotonic() < deadline, "the worker never reported"
        time.sleep(0.02)
    process = manager._requests[record.id].process
    assert manager.cancel(record.id)
    manager.shutdown()
    finished = manager.wait(record.id, timeout=30)
    assert finished.status in (JobStatus.CANCELLED, JobStatus.FAILED)
    assert process is not None and not process.is_alive()
