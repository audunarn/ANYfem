"""The owned-group scan after a worker is stopped, on a simulated ``/proc``."""
import io
import os

import pytest

from anyfem import job_process


def _simulated(monkeypatch, processes, *, private=()):
    """``processes``: pid -> (group, state), or None for one that disappears during the scan."""
    read = []

    def getpgid(pid):
        if processes[pid] is None:
            raise ProcessLookupError(pid)
        if pid in private:
            raise PermissionError(pid)
        return processes[pid][0]

    def stat(path, **_):
        pid = int(path.split("/")[2])
        read.append(pid)
        group, state = processes[pid]
        return io.StringIO(f"{pid} (a ) name) {state} 1 {group} 1 0")

    monkeypatch.setattr(job_process.os, "listdir", lambda path: ["self", "meminfo", *map(str, processes)])
    monkeypatch.setattr(job_process.os, "getpgid", getpgid, raising=False)
    monkeypatch.setattr(job_process, "open", stat, raising=False)
    return read


def test_only_members_of_the_group_are_read(monkeypatch):
    """Reading every process lost the interpreter lock to a busy interface and used up the cleanup deadline."""
    processes = {pid: (1, "S") for pid in range(100, 500)}
    processes.update({600: (77, "Z"), 601: (77, "S")})
    read = _simulated(monkeypatch, processes)
    assert job_process._linux_group_survivor(77) == 601
    assert read == [600, 601]


def test_dead_and_disappearing_members_do_not_survive(monkeypatch):
    _simulated(monkeypatch, {10: (1, "S"), 11: (77, "Z"), 12: None})
    assert job_process._linux_group_survivor(77) is None


def test_a_process_whose_group_may_not_be_asked_for_is_read(monkeypatch):
    read = _simulated(monkeypatch, {10: (1, "S"), 11: (77, "R")}, private=(10, 11))
    assert job_process._linux_group_survivor(77) == 11
    assert read == [10, 11]


@pytest.mark.skipif(not os.path.isdir("/proc/self"), reason="the group scan reads /proc on Linux only")
def test_the_real_scan_finds_this_process():
    assert job_process._linux_group_survivor(os.getpgrp()) is not None
