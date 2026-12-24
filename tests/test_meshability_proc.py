"""The meshability runner kills a case's whole process tree (tools/meshability/_proc.py)."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import time

import pytest

from tools.meshability._proc import CaseProcess

WINDOWS_ONLY = pytest.mark.skipif(os.name != "nt", reason="the meshability runner is Windows only")

GRANDCHILD = textwrap.dedent("""
    import subprocess, sys, time
    g = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    open(sys.argv[1], "w").write(str(g.pid))
    time.sleep(float(sys.argv[2]))
""")


def _alive(pid):
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def _start(tmp_path, child_sleep):
    script = tmp_path / "child.py"
    script.write_text(GRANDCHILD, encoding="utf-8")
    pid_file = tmp_path / "grandchild.pid"
    with open(tmp_path / "log.txt", "w", encoding="utf-8") as log:
        proc = CaseProcess([sys.executable, str(script), str(pid_file), str(child_sleep)], stdout=log,
                           env=dict(os.environ), cwd=str(tmp_path))
    deadline = time.monotonic() + 30
    while not (pid_file.exists() and pid_file.read_text()) and time.monotonic() < deadline:
        time.sleep(0.1)
    return proc, int(pid_file.read_text())


def _gone(pid, seconds=10):
    deadline = time.monotonic() + seconds
    while _alive(pid) and time.monotonic() < deadline:
        time.sleep(0.2)
    return not _alive(pid)


@WINDOWS_ONLY
def test_timeout_kills_the_whole_tree(tmp_path):
    proc, grandchild = _start(tmp_path, child_sleep=120)
    assert proc.wait(2.0) == "timeout"
    proc.close()
    assert _gone(grandchild)


@WINDOWS_ONLY
def test_orphaned_descendant_is_killed_after_a_normal_exit(tmp_path):
    proc, grandchild = _start(tmp_path, child_sleep=0)
    assert proc.wait(60) == "exited"
    assert proc.close() >= 1  # the sleeping grandchild was still in the case's tree
    assert _gone(grandchild)


def test_a_failed_start_closes_its_job(tmp_path):
    """r2 P3: the Job Object is closed when the child cannot be started."""
    import pytest

    with open(tmp_path / "log.txt", "w", encoding="utf-8") as log, pytest.raises(OSError):
        CaseProcess([str(tmp_path / "no-such.exe")], stdout=log, env=dict(os.environ), cwd=str(tmp_path))


@WINDOWS_ONLY
def test_job_cleanup_runs_even_when_killing_the_child_fails(tmp_path, monkeypatch):
    """r3 P2: a secondary error while killing the suspended child still terminates and closes the job."""
    import pytest

    from tools.meshability import _proc

    calls = []
    monkeypatch.setattr(_proc._k32, "AssignProcessToJobObject", lambda job, handle: 0)
    real_terminate, real_close = _proc._k32.TerminateJobObject, _proc._k32.CloseHandle
    monkeypatch.setattr(_proc._k32, "TerminateJobObject", lambda job, code: calls.append("terminate")
                        or real_terminate(job, code))
    monkeypatch.setattr(_proc._k32, "CloseHandle", lambda handle: calls.append("close") or real_close(handle))
    real_kill = subprocess.Popen.kill

    def kill_then_fail(self):
        real_kill(self)
        raise OSError("kill failed")

    monkeypatch.setattr(subprocess.Popen, "kill", kill_then_fail)
    with open(tmp_path / "log.txt", "w", encoding="utf-8") as log, pytest.raises(OSError):
        _proc.CaseProcess([sys.executable, "-c", "pass"], stdout=log, env=dict(os.environ), cwd=str(tmp_path))
    assert calls == ["terminate", "close"]


@WINDOWS_ONLY
def test_unconfirmed_child_exit_after_a_failed_start_is_reported(tmp_path, monkeypatch):
    """r4: when assignment and the child kill both fail, the caller learns the PID may still run."""
    import pytest

    from tools.meshability import _proc

    children = []
    real_init, real_kill = subprocess.Popen.__init__, subprocess.Popen.kill

    def capture(self, *a, **k):
        real_init(self, *a, **k)
        children.append(self)

    monkeypatch.setattr(subprocess.Popen, "__init__", capture)
    monkeypatch.setattr(_proc._k32, "AssignProcessToJobObject", lambda job, handle: 0)
    monkeypatch.setattr(subprocess.Popen, "kill", lambda self: (_ for _ in ()).throw(OSError("kill failed")))
    try:
        with open(tmp_path / "log.txt", "w", encoding="utf-8") as log, pytest.raises(RuntimeError) as raised:
            _proc.CaseProcess([sys.executable, "-c", "pass"], stdout=log, env=dict(os.environ), cwd=str(tmp_path))
        assert "may still be running" in str(raised.value)
        assert str(children[0].pid) in str(raised.value)
    finally:  # never leave our own suspended test child, whatever the assertions did
        for child in children:
            if child.poll() is None:
                real_kill(child)
                child.wait(timeout=30)


@WINDOWS_ONLY
def test_failed_start_terminates_the_job_before_any_wait(tmp_path, monkeypatch):
    """m0b: cleanup never waits (30 s) before the job is terminated."""
    import pytest

    from tools.meshability import _proc

    events = []
    real_terminate, real_wait = _proc._k32.TerminateJobObject, subprocess.Popen.wait
    monkeypatch.setattr(_proc._k32, "AssignProcessToJobObject", lambda job, handle: 0)
    monkeypatch.setattr(_proc._k32, "TerminateJobObject", lambda job, code: events.append("terminate")
                        or real_terminate(job, code))
    monkeypatch.setattr(subprocess.Popen, "wait", lambda self, timeout=None: events.append(("wait", timeout))
                        or real_wait(self, timeout))
    with open(tmp_path / "log.txt", "w", encoding="utf-8") as log, pytest.raises(OSError):
        _proc.CaseProcess([sys.executable, "-c", "pass"], stdout=log, env=dict(os.environ), cwd=str(tmp_path))
    assert events[0] == "terminate"
    assert all(e[1] is not None and e[1] <= 5 for e in events if isinstance(e, tuple))


@WINDOWS_ONLY
def test_oserror_while_reaping_the_killed_child_carries_the_pid(tmp_path, monkeypatch):
    import pytest

    from tools.meshability import _proc

    children = []
    real_init, real_kill, real_wait = subprocess.Popen.__init__, subprocess.Popen.kill, subprocess.Popen.wait

    def capture(self, *a, **k):
        real_init(self, *a, **k)
        children.append(self)

    monkeypatch.setattr(subprocess.Popen, "__init__", capture)
    monkeypatch.setattr(_proc._k32, "AssignProcessToJobObject", lambda job, handle: 0)
    monkeypatch.setattr(subprocess.Popen, "wait", lambda self, timeout=None: (_ for _ in ()).throw(OSError("reap")))
    try:
        with open(tmp_path / "log.txt", "w", encoding="utf-8") as log, pytest.raises(RuntimeError) as raised:
            _proc.CaseProcess([sys.executable, "-c", "pass"], stdout=log, env=dict(os.environ), cwd=str(tmp_path))
        assert str(children[0].pid) in str(raised.value) and "reaping failed" in str(raised.value)
    finally:
        monkeypatch.undo()
        for child in children:
            if child.poll() is None:
                real_kill(child)
            real_wait(child, timeout=30)
