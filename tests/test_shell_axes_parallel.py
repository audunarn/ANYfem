"""D2-1 PR 2: shell result-axes records on contained child jobs (owner route A, 2026-11-28).

The child route must give the serial record bit for bit (provenance included)
for in-contract inputs, recover everything it cannot vouch for serially on the
originals, retire every child on abort / cancellation, and run only where
nested containment is qualified (Windows); elsewhere the PR 1 serial step runs
with a typed reason.
"""

from __future__ import annotations

import multiprocessing
import os
import threading
import time

import numpy as np
import pytest

import shell_axes_parallel_helpers as helpers
from anyfem import solve_linear_static, solve_linear_static_many
from anyfem.document import DocumentSession
from anyfem.job_process import WorkerProcessError
from anyfem.jobs import JobManager
from anyfem.model.project import Project
from anyfem.model.records import AnalysisDefinition, JobStatus
from anyfem.post import shell_axes_parallel as parallel
from anyfem.post.shell_axes_record import recover_shell_axes_record
from test_shell_axes_record import _plate, _records_equal, _run_job

WINDOWS = os.name == "nt"
needs_children = pytest.mark.skipif(not WINDOWS, reason="nested contained child jobs are qualified on Windows only")


@pytest.fixture
def small_children(monkeypatch):
    """Let a small test model use the child route (parent-side thresholds only)."""

    monkeypatch.setattr(parallel, "MIN_PARALLEL_SHELLS", 0)
    monkeypatch.setattr(parallel, "SHELLS_PER_CHILD", 1)
    monkeypatch.setattr(parallel, "MAX_CHILDREN", 2)
    monkeypatch.setattr(parallel, "child_count", lambda n_admitted: min(2, n_admitted))  # host-independent K
    # This test process stands in for the owned contained analysis worker
    # (test_an_axes_analysis_job_runs_its_children_in_the_contained_worker
    # runs the real one).
    monkeypatch.setattr(parallel, "_in_contained_worker", lambda: True, raising=False)


def _plate_solution(order="linear"):
    project = _plate(pressure=1.0e3, in_plane=2.0e5)
    mesh = project.generate_mesh(0.25, **({"order": "quadratic"} if order == "quadratic" else {}))
    return solve_linear_static(project, mesh=mesh)


def _v2d_solution():
    from result_transport_helpers import s3_linear_result

    return s3_linear_result(project=None, progress=lambda message=None: None)


def _serial(solution, provenance):
    from anyfem.post.solved_geometry import solved_model_of

    return recover_shell_axes_record(solved_model_of(solution), solution.displacements, provenance=provenance)


def _start(solution, messages, token=None):
    cases = tuple(solution.shapes) if hasattr(solution, "shapes") else (solution,)
    provenances = [{"analysis": "test", "case_index": index} for index in range(len(cases))]
    return cases, provenances, parallel.ShellAxesFanOut.start(cases, provenances, messages.append, token,
                                                               owner=solution)


def _no_children_left():
    deadline = time.monotonic() + 10
    while multiprocessing.active_children():
        assert time.monotonic() < deadline, multiprocessing.active_children()
        time.sleep(0.05)


# ------------------------------------------------------------------ parity
@needs_children
@pytest.mark.parametrize("model", ["q4", "q8", "v2d"])
def test_child_route_record_is_the_serial_record_bit_for_bit(small_children, model):
    solution = {"q4": _plate_solution, "q8": lambda: _plate_solution("quadratic"), "v2d": _v2d_solution}[model]()
    messages = []
    cases, provenances, fan_out = _start(solution, messages)
    assert fan_out is not None and fan_out.children >= 1
    fan_out.finish()
    n = len(solution._requested_shell_axes["element_ids"])
    assert f"shell result axes: {n} shells from {fan_out.children} child jobs, 0 recovered serially on the originals" \
        in messages
    _records_equal(solution._requested_shell_axes, _serial(solution, provenances[0]), ignore=())
    _no_children_left()


@needs_children
def test_child_route_records_every_batch_case_like_the_serial_step(small_children):
    solution = solve_linear_static_many(_plate(), load_cases=("default", "second"), target_size=0.25)
    messages = []
    cases, provenances, fan_out = _start(solution, messages)
    fan_out.finish()
    assert len(cases) == 2
    for case, provenance in zip(cases, provenances):
        _records_equal(case._requested_shell_axes, _serial(case, provenance), ignore=())
    assert not np.array_equal(cases[0]._requested_shell_axes["bending_tensors"],
                              cases[1]._requested_shell_axes["bending_tensors"], equal_nan=True)


# ------------------------------------------------------------- fallbacks
@needs_children
def test_an_entry_whose_digest_differs_is_recovered_serially_on_the_original(small_children):
    solution = _plate_solution()
    messages = []
    _, provenances, fan_out = _start(solution, messages)
    case = fan_out._cases[0]
    first, second = sorted(case.originals)[:2]
    case.originals[first] = "0" * 64  # never a copy's digest
    case.originals[second] = None  # identity not established
    fan_out.finish()
    n = len(case.ids)
    assert f"shell result axes: {n - 2} shells from {fan_out.children} child jobs, 2 recovered serially " \
           "on the originals" in messages
    _records_equal(solution._requested_shell_axes, _serial(solution, provenances[0]), ignore=())


@needs_children
def test_a_failed_child_job_is_recovered_serially(small_children, monkeypatch):
    from anyfem import job_process

    real = job_process.run_in_worker_process
    calls = []

    def first_fails(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise WorkerProcessError("worker lost", remote_type="WorkerProcessExited")
        return real(**kwargs)

    monkeypatch.setattr(job_process, "run_in_worker_process", first_fails)
    solution = _plate_solution()
    messages = []
    _, provenances, fan_out = _start(solution, messages)
    fan_out.finish()
    assert fan_out.children == 2 and len(calls) == 2
    assert all(call["containment"] and call["terminate_on_cancel"] for call in calls)
    assert any("did not complete (WorkerProcessExited: worker lost)" in message for message in messages)
    _records_equal(solution._requested_shell_axes, _serial(solution, provenances[0]), ignore=())


@needs_children
def test_a_malformed_child_result_is_recovered_serially(small_children, monkeypatch):
    from anyfem import job_process

    monkeypatch.setattr(job_process, "run_in_worker_process", lambda **kwargs: [[("x", ("ok",))]])
    solution = _plate_solution()
    messages = []
    _, provenances, fan_out = _start(solution, messages)
    fan_out.finish()
    assert f"shell result axes: 0 shells from 2 child jobs, {len(fan_out._cases[0].ids)} recovered serially " \
           "on the originals" in messages
    _records_equal(solution._requested_shell_axes, _serial(solution, provenances[0]), ignore=())


def test_an_untransportable_result_is_recovered_serially(small_children, monkeypatch):
    from anyfem import result_transport

    def refuse(*args, **kwargs):
        raise TypeError("not transportable")

    monkeypatch.setattr(result_transport, "encode_result", refuse)
    monkeypatch.setattr(parallel, "parallel_refusal", lambda n_shells: None)
    solution = _plate_solution()
    messages = []
    _, provenances, fan_out = _start(solution, messages)
    assert fan_out.children == 0
    fan_out.finish()
    assert any("[AXES_PARALLEL_UNAVAILABLE]: the result cannot be transported: TypeError" in m for m in messages)
    _records_equal(solution._requested_shell_axes, _serial(solution, provenances[0]), ignore=())


def test_without_qualified_children_the_serial_step_runs_with_a_typed_reason(monkeypatch):
    monkeypatch.setattr(parallel, "parallel_refusal", lambda n_shells: "stand-in reason")
    solution = _plate_solution()
    messages = []
    _, provenances, fan_out = _start(solution, messages)
    assert fan_out is None  # attached now, before the ordinary recoveries
    assert "recovering shell result axes serially [AXES_PARALLEL_UNAVAILABLE]: stand-in reason" in messages
    _records_equal(solution._requested_shell_axes, _serial(solution, provenances[0]), ignore=())


def test_children_are_qualified_on_windows_only_and_never_from_a_daemonic_worker(monkeypatch):
    large = parallel.MIN_PARALLEL_SHELLS
    monkeypatch.setattr(parallel.os, "name", "posix")
    assert parallel.parallel_refusal(large) == "nested contained child jobs are qualified on Windows only"
    monkeypatch.setattr(parallel.os, "name", "nt")

    class Daemonic:
        daemon = True

    monkeypatch.setattr(parallel.multiprocessing, "current_process", lambda: Daemonic())
    assert parallel.parallel_refusal(large) == "this worker is daemonic and cannot own child jobs"
    monkeypatch.undo()
    if WINDOWS:
        # Codex PR 2 r1 P1: an in-process (thread executor) analysis is not an
        # owned contained worker; nothing would retire its children on shutdown.
        assert parallel.parallel_refusal(large) == "the analysis does not run in an owned, contained worker process"
        monkeypatch.setattr(parallel, "_in_contained_worker", lambda: True, raising=False)
        assert parallel.parallel_refusal(large) is None
        assert parallel.parallel_refusal(large - 1).startswith(f"{large - 1} shells")
    assert 1 <= parallel.child_count(10 ** 6) <= parallel.MAX_CHILDREN
    assert parallel.child_count(parallel.SHELLS_PER_CHILD * 2) <= 2


def test_the_childrens_copy_leaves_out_only_the_stiffness_caches():
    from anyfem.job_process import dumps, loads
    from anyfem.result_transport import decode_result, encode_result

    solution = _plate_solution()
    mesh = solution.built.fe_model.mesh
    before = {eid: dict(vars(element)) for eid, element in mesh.elements.items()}
    assert any("_stiffness_matrix" in state for state in before.values())
    copy = decode_result(loads(dumps(parallel._trim(encode_result(solution, verify=False)))))
    for eid, element in mesh.elements.items():  # the originals are untouched
        assert vars(element).keys() == before[eid].keys()
        assert all(vars(element)[key] is value for key, value in before[eid].items())
    copied = copy.built.fe_model.mesh.elements
    assert copied.keys() == mesh.elements.keys()
    for eid, element in copied.items():  # absent, or reset by the element's own pickle state
        assert all(vars(element).get(key) is None for key in parallel._PAYLOAD_EXEMPT)
        assert vars(element).keys() - parallel._PAYLOAD_EXEMPT == before[eid].keys() - parallel._PAYLOAD_EXEMPT


# --------------------------------------------------- abort and cancellation
@needs_children
def test_abort_retires_every_child_and_attaches_nothing(small_children):
    solution = _plate_solution()
    _, _, fan_out = _start(solution, [])
    fan_out.abort()
    assert not any(thread.is_alive() for thread in fan_out._threads)
    assert not hasattr(solution, "_requested_shell_axes")
    _no_children_left()


@needs_children
def test_cancellation_retires_the_children_and_cancels_the_step(small_children):
    from anyfesolver import CancellationToken

    token = CancellationToken()
    solution = _plate_solution()
    _, _, fan_out = _start(solution, [], token)
    token.cancel("test")
    with pytest.raises(Exception) as raised:
        fan_out.finish()
    assert "cancel" in type(raised.value).__name__.lower() or "cancel" in str(raised.value).lower()
    assert not hasattr(solution, "_requested_shell_axes")
    _no_children_left()


# ------------------------------------------------------- the analysis job
@needs_children
def test_analysis_job_records_equal_the_serial_step_and_keep_the_ordinary_recoveries(small_children, monkeypatch):
    flags = dict(requested_stress=True, requested_global_stress=True)
    parallel_run = _run_job(_plate(pressure=1.0e3, in_plane=2.0e5), "Linear static", solve_linear_static, True,
                            target_size=0.08, job_flags=flags)
    monkeypatch.setattr(parallel, "parallel_refusal", lambda n_shells: "serial reference")
    serial_run = _run_job(_plate(pressure=1.0e3, in_plane=2.0e5), "Linear static", solve_linear_static, True,
                          target_size=0.08, job_flags=flags)
    _records_equal(parallel_run._requested_shell_axes, serial_run._requested_shell_axes, ignore=())
    assert parallel_run._requested_global_stress is not None
    assert "_recovery_batch_plan" in vars(parallel_run.built.fe_model.mesh)


@needs_children
def test_a_failing_ordinary_recovery_retires_the_children(small_children, monkeypatch):
    from anyfem.application import workflow

    def fail(*args, **kwargs):
        raise RuntimeError("ordinary recovery failed")

    monkeypatch.setattr(workflow, "_ordinary_recoveries", fail)
    with pytest.raises(RuntimeError, match="ordinary recovery failed"):
        _run_job(_plate(pressure=1.0e3, in_plane=2.0e5), "Linear static", solve_linear_static, True,
                 target_size=0.25, job_flags=dict(requested_stress=True))
    _no_children_left()


# ------------------------------------------------- contained analysis job
def _submit(manager, function, **kwargs):
    project = manager.project
    return manager.submit(AnalysisDefinition("Job"), DocumentSession(project).snapshot(), function, **kwargs)


def test_ordinary_process_jobs_stay_uncontained_daemonic_workers():
    manager = JobManager(Project("ordinary"), executor="process")
    record = _submit(manager, helpers.contained_probe)
    manager.wait(record.id, timeout=120)
    assert manager.result(record.id)["daemon"] is True
    assert manager._requests[record.id].containment is False


@needs_children
def test_a_contained_analysis_job_can_run_contained_child_jobs():
    manager = JobManager(Project("contained"), executor="process")
    record = _submit(manager, helpers.contained_probe, containment=True)
    assert manager.wait(record.id, timeout=120).status == JobStatus.COMPLETED
    result = manager.result(record.id)
    assert result["daemon"] is False and result["child"]["ppid"] == result["pid"]
    assert manager._requests[record.id].tree is None  # registration retracted after the run


def test_containment_is_requested_only_on_windows(monkeypatch):
    import anyfem.jobs as jobs

    calls = []

    def fake(**kwargs):
        calls.append(kwargs)
        return "done"

    monkeypatch.setattr(jobs, "run_in_worker_process", fake)
    manager = JobManager(Project("platform"), executor="process")
    monkeypatch.setattr(jobs.os, "name", "posix")
    record = _submit(manager, helpers.contained_probe, containment=True)
    manager.wait(record.id, timeout=30)
    monkeypatch.setattr(jobs.os, "name", "nt")
    record = _submit(manager, helpers.contained_probe, containment=True)
    manager.wait(record.id, timeout=30)
    assert [call["containment"] for call in calls] == [False, True]
    assert calls[0]["on_tree"] is None and callable(calls[1]["on_tree"])


@pytest.mark.parametrize("failure", ["unavailable", "cleanup_failed", "other"])
def test_containment_refusal_falls_back_once_to_an_ordinary_worker(monkeypatch, failure):
    import anyfem.jobs as jobs

    calls = []

    def fake(**kwargs):
        calls.append(kwargs["containment"])
        if kwargs["containment"]:
            error = WorkerProcessError("no job object", remote_type="ContainmentUnavailable"
                                       if failure != "other" else "WorkerProcessExited")
            if failure == "cleanup_failed":
                error.cleanup_failures = ["tree not retired"]
            raise error
        return "uncontained result"

    monkeypatch.setattr(jobs, "run_in_worker_process", fake)
    monkeypatch.setattr(jobs.os, "name", "nt")
    manager = JobManager(Project("fallback"), executor="process")
    record = _submit(manager, helpers.contained_probe, containment=True)
    final = manager.wait(record.id, timeout=30)
    if failure == "unavailable":
        assert calls == [True, False] and final.status == JobStatus.COMPLETED
        assert manager.result(record.id) == "uncontained result"
        assert any("contained analysis worker unavailable" in entry.get("message", "")
                   for entry in manager._logs[record.id])
    else:
        assert calls == [True] and final.status == JobStatus.FAILED


def test_rerun_keeps_the_containment(monkeypatch):
    import anyfem.jobs as jobs

    monkeypatch.setattr(jobs, "run_in_worker_process", lambda **kwargs: "done")
    manager = JobManager(Project("rerun"), executor="process")
    record = _submit(manager, helpers.contained_probe, containment=True)
    manager.wait(record.id, timeout=30)
    again = manager.rerun(record.id)
    manager.wait(again.id, timeout=30)
    assert manager._requests[again.id].containment is True


def _alive(pid: int) -> bool:
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = ctypes.c_void_p
    handle = kernel32.OpenProcess(0x00100000 | 0x1000, False, pid)  # SYNCHRONIZE | QUERY_LIMITED
    if not handle:
        return False
    try:
        return kernel32.WaitForSingleObject(ctypes.c_void_p(handle), 0) == 0x102  # WAIT_TIMEOUT
    finally:
        kernel32.CloseHandle(ctypes.c_void_p(handle))


@needs_children
def test_shutdown_retires_the_contained_worker_and_its_child_jobs():
    manager = JobManager(Project("shutdown"), executor="process")
    record = _submit(manager, helpers.contained_sleeper, containment=True)
    deadline = time.monotonic() + 120
    child = None
    while child is None:
        assert time.monotonic() < deadline
        for event in manager.poll():
            if str(event.message).startswith("child "):
                child = int(str(event.message).split()[1])
        time.sleep(0.05)
    request = manager._requests[record.id]
    assert request.tree is not None and _alive(child)
    worker = request.process
    manager.shutdown()
    assert manager.wait(record.id, timeout=30).status == JobStatus.FAILED
    deadline = time.monotonic() + 10
    while _alive(child) or worker.is_alive():
        assert time.monotonic() < deadline, "a contained child outlived shutdown"
        time.sleep(0.05)


def test_the_workflow_requests_containment_only_for_axes_requests():
    from anyfem.application.workflow import _job_submit_options, _requested_recovery

    def scope(key):
        return {"request": {"quantity_keys": [key], "basis": "global", "recovery": "native"}}

    assert _job_submit_options(_requested_recovery((scope("stress_von_mises"), scope("displacement.uz")))) == {}
    assert _job_submit_options(_requested_recovery((scope("axes_membrane_xx"),))) == {"containment": True}


@pytest.mark.parametrize("containment", [False, True] if WINDOWS else [False])
def test_a_function_with_its_own_token_factory_does_not_import_the_job_manager(containment):
    """A contained child confirms its startup handshake (bounded) before the job
    function runs; the worker must not spend that window importing anyfem.jobs
    (the document and model chain, ~3.6 s) for a token the function does not
    use.  Measured 2026-11-28: under load all 8 axes children of a quadratic
    barge run missed the 10 s handshake."""

    from anyfem.job_process import run_in_worker_process

    result = run_in_worker_process(function=helpers.imports_before_function, kwargs={}, snapshot=None,
                                   project_override={}, progress=lambda value: None, token=None,
                                   containment=containment, **({"terminate_on_cancel": True} if containment else {}))
    assert result == {"jobs_imported": False, "token": "_LightToken"}


# ------------------------------------------------------------ Codex PR 2 round 1
def test_an_in_process_analysis_records_serially(monkeypatch):
    """r1 P1: the thread executor (in-process analysis) never starts children."""

    monkeypatch.setattr(parallel, "MIN_PARALLEL_SHELLS", 0)
    messages = []
    solution = _plate_solution()
    _, provenances, fan_out = _start(solution, messages)
    assert fan_out is None
    assert any("[AXES_PARALLEL_UNAVAILABLE]" in m for m in messages)
    assert not multiprocessing.active_children()
    _records_equal(solution._requested_shell_axes, _serial(solution, provenances[0]), ignore=())


@needs_children
def test_an_axes_analysis_job_runs_its_children_in_the_contained_worker():
    """End to end, no patches: JobManager process executor, contained analysis
    worker, >= MIN_PARALLEL_SHELLS shells, records equal to a serial record."""

    from anyfem.application.workflow import _execute_analysis_job
    from anyfem.mesh_jobs import clone_mesh_for_job

    project = _plate(pressure=1.0e3, in_plane=2.0e5)
    mesh = project.generate_mesh(0.04)
    manager = JobManager(project, executor="process")
    record = manager.submit(AnalysisDefinition("Axes"), DocumentSession(project).snapshot(), _execute_analysis_job,
                            kwargs={"solver_function": solve_linear_static, "analysis_name": "Linear static",
                                    "options": {"mesh": clone_mesh_for_job(mesh)}, "requested_stress": True,
                                    "requested_global_stress": True, "requested_shell_axes": True},
                            containment=True)
    assert manager.wait(record.id, timeout=300).status == JobStatus.COMPLETED, manager._logs[record.id][-3:]
    messages = [entry["message"] for entry in manager._logs[record.id]]
    result = manager.result(record.id)
    n = len(result._requested_shell_axes["element_ids"])
    assert n >= parallel.MIN_PARALLEL_SHELLS
    assert any(m.startswith(f"shell result axes: {n} shells from ")
               and m.endswith(" 0 recovered serially on the originals") for m in messages), messages
    _records_equal(result._requested_shell_axes, _serial(result, result._requested_shell_axes["provenance"]),
                   ignore=())


def test_a_containment_refusal_reported_by_the_job_itself_is_never_retried(monkeypatch):
    """r1 P2: only a local pre-dispatch refusal (no remote traceback) falls back."""

    import anyfem.jobs as jobs

    calls = []

    def fake(**kwargs):
        calls.append(kwargs["containment"])
        raise WorkerProcessError("inner refusal", remote_type="ContainmentUnavailable",
                                 remote_traceback="Traceback (most recent call last): ...")

    monkeypatch.setattr(jobs, "run_in_worker_process", fake)
    monkeypatch.setattr(jobs.os, "name", "nt")
    manager = JobManager(Project("remote"), executor="process")
    record = _submit(manager, helpers.contained_probe, containment=True)
    assert manager.wait(record.id, timeout=30).status == JobStatus.FAILED
    assert calls == [True]


def test_no_fallback_worker_starts_after_a_shutdown_during_the_fallback(monkeypatch):
    """r1 P2: a shutdown that lands while the fallback is announced stops it."""

    import anyfem.jobs as jobs

    calls = []
    manager = JobManager(Project("closing"), executor="process")
    original = manager._append_log

    def fake(**kwargs):
        calls.append(kwargs["containment"])
        if kwargs["containment"]:
            raise WorkerProcessError("no job object", remote_type="ContainmentUnavailable")
        return "uncontained result"

    def log_then_shutdown(job_id, kind, message, **details):
        if "contained analysis worker unavailable" in str(message):
            manager._shutdown = True  # what shutdown() sets, at the worst moment
        return original(job_id, kind, message, **details)

    monkeypatch.setattr(manager, "_append_log", log_then_shutdown)
    monkeypatch.setattr(jobs, "run_in_worker_process", fake)
    monkeypatch.setattr(jobs.os, "name", "nt")
    record = _submit(manager, helpers.contained_probe, containment=True)
    assert manager.wait(record.id, timeout=30).status == JobStatus.FAILED
    assert calls == [True]


# ------------------------------------------------------------ Codex PR 2 round 2
class _Stalling:
    """Stand-in receive state: a result frame never completes (a partial stream)."""

    real_class = None  # the unpatched receive state, captured before patching

    def __init__(self):
        self._real = self.real_class()
        self.buffer = None
        self.size = self.received = 0
        self.kind = None

    def accept(self, data):
        message = self._real.accept(data)
        if message is not None and message[0] in ("result", "encoded_result"):
            self.buffer, self.kind = object(), message[0]  # the stream "ended partway"
            return None
        return message

    def close(self):
        self.buffer = None
        self._real.close()


@pytest.mark.parametrize("path", ["partial_stream", "cancelled_after_result"])
def test_every_runner_failure_after_cleanup_carries_the_cleanup_verdict(monkeypatch, path):
    """r2 P2: run_in_worker_process attaches unconfirmed retirement to whichever
    error it raises after cleanup (here a partial stream, or a cancellation that
    lands after a complete result), so callers can refuse a fallback on it."""

    from anyfem import job_process

    class Token:
        cancelled = False

        def is_cancelled(self):
            return self.cancelled

    token = Token()
    real_cleanup = job_process._cleanup_worker

    def unconfirmed(*args, **kwargs):
        real_cleanup(*args, **kwargs)
        token.cancelled = path == "cancelled_after_result"
        return ["stand-in survivor"]

    monkeypatch.setattr(job_process, "_cleanup_worker", unconfirmed)
    if path == "partial_stream":
        monkeypatch.setattr(_Stalling, "real_class", job_process._IncomingMessage)
        monkeypatch.setattr(job_process, "_IncomingMessage", _Stalling)
    with pytest.raises(WorkerProcessError) as raised:
        job_process.run_in_worker_process(function=helpers.child_ping, kwargs={}, snapshot=None,
                                          project_override={}, progress=lambda value: None, token=token)
    assert raised.value.remote_type == ("ResultTransferError" if path == "partial_stream"
                                        else "CancelledDuringTransfer")
    assert raised.value.cleanup_failures == ["stand-in survivor"]


@pytest.fixture
def fake_children(monkeypatch):
    """A deterministic two-child fan-out on any platform: the runner is a
    stand-in keyed by the child's thread (anyfem-axes-child-<j>)."""

    from anyfem import job_process

    monkeypatch.setattr(parallel, "parallel_refusal", lambda n_shells: None)
    monkeypatch.setattr(parallel, "child_count", lambda n_admitted: 2)
    behaviour = {}

    def runner(**kwargs):
        j = int(threading.current_thread().name.rsplit("-", 1)[1])
        raise behaviour[j]()

    monkeypatch.setattr(job_process, "run_in_worker_process", runner)
    return behaviour


def _lost():
    return WorkerProcessError("worker lost", remote_type="WorkerProcessExited")


@pytest.mark.parametrize("form", ["cleanup_failures", "WorkerCleanupFailed"])
def test_an_unretired_child_tree_fails_the_step_and_attaches_nothing(fake_children, form):
    """r1 P2: a child whose retirement was not confirmed is never treated as a
    lost child (serial fallback); the step fails before anything is attached."""

    def unretired():
        error = WorkerProcessError("tree", remote_type="WorkerCleanupFailed" if form == "WorkerCleanupFailed"
                                   else "WorkerProcessExited")
        if form == "cleanup_failures":
            error.cleanup_failures = ["pid 1234 survived"]
        return error

    fake_children.update({0: _lost, 1: unretired})
    solution = _plate_solution()
    _, _, fan_out = _start(solution, [])
    assert fan_out is not None and fan_out.children == 2
    with pytest.raises(WorkerProcessError) as raised:
        fan_out.finish()
    assert raised.value.remote_type == "WorkerCleanupFailed"
    assert len(raised.value.cleanup_failures) == 1 and raised.value.cleanup_failures[0].startswith("child job 1")
    assert not hasattr(solution, "_requested_shell_axes")


def test_lost_children_without_a_cleanup_verdict_are_recovered_serially(fake_children):
    fake_children.update({0: _lost, 1: _lost})
    solution = _plate_solution()
    messages = []
    _, provenances, fan_out = _start(solution, messages)
    fan_out.finish()
    assert sum("did not complete (WorkerProcessExited: worker lost)" in m for m in messages) == 2
    _records_equal(solution._requested_shell_axes, _serial(solution, provenances[0]), ignore=())


def test_abort_attaches_unretired_children_to_the_error_in_flight(fake_children):
    def unretired():
        error = WorkerProcessError("cancelled", remote_type="CancelledByCaller")
        error.cleanup_failures = ["pid 99 survived"]
        return error

    fake_children.update({0: _lost, 1: unretired})
    solution = _plate_solution()
    _, _, fan_out = _start(solution, [])
    with pytest.raises(RuntimeError, match="ordinary recovery failed") as raised:
        try:
            raise RuntimeError("ordinary recovery failed")
        except RuntimeError:
            fan_out.abort()
            raise
    assert raised.value.cleanup_failures == ["child job 1: pid 99 survived"]
    with pytest.raises(WorkerProcessError) as direct:  # nothing in flight: the verdict raises
        fan_out.abort()
    assert direct.value.remote_type == "WorkerCleanupFailed"


# ------------------------------------------------------------ Codex PR 2 round 3
def test_a_child_runner_exception_outside_the_runner_contract_fails_closed(fake_children):
    """r3 P2: only the runner's own WorkerProcessError without cleanup_failures
    counts as a retired child; an exception escaping its teardown (here a
    PermissionError from a failed terminate) leaves retirement unconfirmed."""

    fake_children.update({0: _lost, 1: lambda: PermissionError("terminate refused")})
    solution = _plate_solution()
    _, _, fan_out = _start(solution, [])
    with pytest.raises(WorkerProcessError) as raised:
        fan_out.finish()
    assert raised.value.remote_type == "WorkerCleanupFailed"
    assert raised.value.cleanup_failures == ["child job 1: retirement not confirmed (PermissionError: terminate refused)"]
    assert not hasattr(solution, "_requested_shell_axes")


def test_the_job_record_keeps_an_unconfirmed_worker_retirement(monkeypatch):
    """r3 P2: a remote failure whose worker tree was not confirmed retired keeps
    the cleanup verdict in the job's diagnostic and log, not only in the event."""

    import anyfem.jobs as jobs

    def remote_failure_unretired(**kwargs):
        error = WorkerProcessError("ordinary recovery failed", remote_type="RuntimeError",
                                   remote_traceback="Traceback (most recent call last): ...")
        error.cleanup_failures = ["pid 4242 survived"]
        raise error

    monkeypatch.setattr(jobs, "run_in_worker_process", remote_failure_unretired)
    manager = JobManager(Project("verdict"), executor="process")
    record = _submit(manager, helpers.contained_probe)
    assert manager.wait(record.id, timeout=30).status == JobStatus.FAILED
    assert record.diagnostics[-1]["cleanup_failures"] == ["pid 4242 survived"]
    assert record.diagnostics[-1]["traceback"].startswith("Traceback")
    failed = [entry for entry in manager._logs[record.id] if entry["kind"] == "failed"]
    assert failed[-1]["cleanup_failures"] == ["pid 4242 survived"]


# ------------------------------------------------------------ Codex PR 2 round 4
@pytest.mark.parametrize("outer", [False, True])
def test_the_workers_own_cleanup_verdict_crosses_the_error_transport(monkeypatch, outer):
    """r4 P2: a worker whose children were not confirmed retired reports that
    verdict structured; the parent merges it with its own verdict on the worker
    tree (both present when both failed)."""

    from anyfem import job_process

    if outer:
        real_cleanup = job_process._cleanup_worker

        def unconfirmed(*args, **kwargs):
            real_cleanup(*args, **kwargs)
            return ["outer survivor"]

        monkeypatch.setattr(job_process, "_cleanup_worker", unconfirmed)
    with pytest.raises(WorkerProcessError) as raised:
        job_process.run_in_worker_process(function=helpers.fail_with_child_verdict, kwargs={}, snapshot=None,
                                          project_override={}, progress=lambda value: None, token=None)
    expected = ["in the worker: child job 1: pid 777 survived"] + (["outer survivor"] if outer else [])
    assert raised.value.remote_type == "RuntimeError"
    assert raised.value.cleanup_failures == expected


def test_an_ordinary_worker_error_keeps_the_historical_envelope():
    from anyfem import job_process

    with pytest.raises(WorkerProcessError) as raised:
        job_process.run_in_worker_process(function=helpers.fail_plainly, kwargs={}, snapshot=None,
                                          project_override={}, progress=lambda value: None, token=None)
    assert raised.value.remote_type == "ValueError"
    assert raised.value.remote_diagnostic == {"kind": "diagnostic kept"}
    assert not getattr(raised.value, "cleanup_failures", None)


@pytest.mark.parametrize("shape", ["four", "five", "six", "six_malformed", "six_none", "six_empty"])
def test_every_error_envelope_shape_rebuilds(shape):
    from anyfem.job_process import _remote_error

    base = ("error", "RuntimeError", "boom", "Traceback ...")
    outcome = {"four": base, "five": base + ({"d": 1},), "six": base + ({"d": 1}, ["child survived"]),
               "six_malformed": base + (None, "not a list"), "six_none": base + (None, None),
               "six_empty": base + (None, [])}[shape]
    error = _remote_error(outcome, ["outer survivor"])
    assert (error.remote_type, str(error), error.remote_traceback) == ("RuntimeError", "boom", "Traceback ...")
    assert error.remote_diagnostic == ({"d": 1} if shape in ("five", "six") else None)
    worker = {"four": [], "five": [], "six": ["in the worker: child survived"],
              "six_malformed": ["in the worker: unreadable worker cleanup verdict: 'not a list'"],
              "six_none": ["in the worker: unreadable worker cleanup verdict: None"],  # r5 P2
              "six_empty": ["in the worker: unreadable worker cleanup verdict: []"]}[shape]
    assert error.cleanup_failures == worker + ["outer survivor"]
    assert not getattr(_remote_error(base, []), "cleanup_failures", None)


def test_the_job_record_keeps_the_workers_child_verdict():
    """r4 P2, end to end: JobManager's diagnostic and log keep it."""

    manager = JobManager(Project("child verdict"), executor="process")
    record = _submit(manager, helpers.fail_with_child_verdict)
    assert manager.wait(record.id, timeout=120).status == JobStatus.FAILED
    assert record.diagnostics[-1]["cleanup_failures"] == ["in the worker: child job 1: pid 777 survived"]
    failed = [entry for entry in manager._logs[record.id] if entry["kind"] == "failed"]
    assert failed[-1]["cleanup_failures"] == ["in the worker: child job 1: pid 777 survived"]


def test_an_unrepresentable_worker_verdict_keeps_both_verdicts():
    """r6 P2: repr() of a malformed sixth element may raise (an int beyond the
    str conversion limit); both verdicts must survive the rebuild."""

    from anyfem.job_process import _remote_error

    error = _remote_error(("error", "RuntimeError", "boom", "Traceback ...", None, 10 ** 4300), ["outer survivor"])
    assert error.cleanup_failures == ["in the worker: unreadable worker cleanup verdict: <int, not representable>",
                                      "outer survivor"]
