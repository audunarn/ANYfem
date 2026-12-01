"""Module-level job functions for tests/test_shell_axes_parallel.py (importable by spawned workers)."""

from __future__ import annotations

import multiprocessing
import os
import time


def child_ping(*, project=None, progress=None, cancellation_token=None):
    return {"pid": os.getpid(), "ppid": os.getppid()}


def child_sleep(*, project=None, progress=None, cancellation_token=None):
    time.sleep(600)


def contained_probe(*, project, progress, cancellation_token=None):
    """Whether this worker is daemonic, and whether it can run a contained child job."""

    from anyfem.job_process import run_in_worker_process

    daemon = multiprocessing.current_process().daemon
    child = None
    if not daemon:
        child = run_in_worker_process(function=child_ping, kwargs={}, snapshot=None, project_override={},
                                      progress=lambda value: None, token=None, containment=True,
                                      terminate_on_cancel=True)
    return {"daemon": daemon, "pid": os.getpid(), "child": child}


def contained_sleeper(*, project, progress, cancellation_token=None):
    """A contained worker that starts a long contained child job and reports it."""

    import threading

    from anyfem.job_process import run_in_worker_process

    def child():
        run_in_worker_process(function=child_sleep, kwargs={}, snapshot=None, project_override={},
                              progress=lambda value: None, token=None, containment=True,
                              on_process=lambda process: progress(f"child {process.pid}"))

    threading.Thread(target=child, daemon=True).start()
    time.sleep(600)


class _LightToken:
    def __init__(self):
        import threading

        self._event = threading.Event()

    def cancel(self, reason=None):
        self._event.set()

    def is_cancelled(self):
        return self._event.is_set()


def imports_before_function(*, project=None, progress=None, cancellation_token=None):
    """Whether the worker imported anyfem.jobs although this function brings its own token."""

    import sys

    return {"jobs_imported": "anyfem.jobs" in sys.modules, "token": type(cancellation_token).__name__}


imports_before_function.cancellation_token_factory = _LightToken


def fail_with_child_verdict(*, project=None, progress=None, cancellation_token=None):
    """A job whose own child tree was not confirmed retired (as the axes step reports it)."""

    error = RuntimeError("shell result-axes child job trees could not be confirmed retired")
    error.cleanup_failures = ["child job 1: pid 777 survived"]
    raise error


def fail_plainly(*, project=None, progress=None, cancellation_token=None):
    raise ValueError("ordinary failure")


fail_plainly.error_diagnostic = lambda error: {"kind": "diagnostic kept"}
