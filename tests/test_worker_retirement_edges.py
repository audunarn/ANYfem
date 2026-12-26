"""Deadline and OS metadata edges found during independent integration review."""
import ctypes
import time
from types import SimpleNamespace

import pytest
import anyfem.job_process as worker


def test_late_empty_job_query_cannot_confirm_retirement(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(worker.time, "monotonic", lambda: clock[0])

    def late_query(job):
        clock[0] = 6.0
        return 0

    monkeypatch.setattr(worker, "_windows_job_active_processes", late_query)
    tree = worker.WorkerTree(SimpleNamespace(pid=42), job=object())
    tree._terminated = True
    assert "deadline" in tree.confirm_retirement(5.0)


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_late_empty_group_scan_cannot_confirm_retirement(monkeypatch, platform):
    monkeypatch.setattr(worker.sys, "platform", platform)
    clock = [0.0]
    monkeypatch.setattr(worker.time, "monotonic", lambda: clock[0])

    scans = []

    def late_scan(group, deadline):
        scans.append(group)
        clock[0] = 6.0
        return None

    monkeypatch.setattr(worker, "_linux_group_survivor", late_scan)
    # Darwin retirement scans the whole SESSION (_retirement_survivor), not the group.
    monkeypatch.setattr(worker, "_darwin_session_survivor", late_scan)
    tree = worker.WorkerTree(SimpleNamespace(pid=42), group=42)
    tree._proven_group = 42
    tree._terminated = True
    assert "deadline" in tree.confirm_retirement(5.0)
    assert scans == [42], "the patched scan must be the one the platform actually calls"


@pytest.mark.parametrize("collected", [False, True])
def test_the_group_of_a_collected_linux_worker_is_never_signalled(monkeypatch, collected):
    signalled = []
    monkeypatch.setattr(worker.sys, "platform", "linux")
    monkeypatch.setattr(worker.signal, "SIGKILL", 9, raising=False)
    monkeypatch.setattr(worker, "os", SimpleNamespace(name="posix", killpg=lambda *what: signalled.append(what)))
    monkeypatch.setattr(worker, "_linux_group_survivor", lambda group, deadline: None)
    process = SimpleNamespace(pid=42, _popen=SimpleNamespace(returncode=-9 if collected else None))
    tree = worker.WorkerTree(process, group=42)
    tree.terminate()
    assert signalled == ([] if collected else [(42, 9)])             # its number may belong to another process by now
    assert tree.terminated and tree.confirm_retirement(time.monotonic() + 5) is None


@pytest.mark.skipif(worker.sys.platform != "linux", reason="Linux proc metadata")
def test_group_scan_tolerates_a_non_utf8_process_name():
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
    libc.prctl.restype = ctypes.c_int
    old_name = ctypes.create_string_buffer(16)
    assert libc.prctl(16, old_name, 0, 0, 0) == 0  # PR_GET_NAME
    try:
        assert libc.prctl(15, ctypes.create_string_buffer(b"metadata-\xff"), 0, 0, 0) == 0
        assert worker._linux_group_survivor(-1, time.monotonic() + 2) is None
    finally:
        assert libc.prctl(15, old_name, 0, 0, 0) == 0
