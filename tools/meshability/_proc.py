"""One case process with a guaranteed whole-tree kill (r1 review: no descendant may outlive its case).

Windows only: the child is created suspended, assigned to a Job Object with KILL_ON_JOB_CLOSE, then resumed, so every
descendant belongs to the job from its first instruction. A timeout terminates the job; after a normal exit any
process still in the job is counted, terminated and reported; a failed start terminates and closes the job. POSIX is
refused: a process group cannot contain a descendant that starts its own session. Only this case's own processes
are ever touched (never by image name).
"""

from __future__ import annotations

import os
import subprocess
import time

if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _ntdll = ctypes.WinDLL("ntdll")

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in ("ReadOperationCount", "WriteOperationCount",
                                                       "OtherOperationCount", "ReadTransferCount",
                                                       "WriteTransferCount", "OtherTransferCount")]

    class _BASIC_LIMIT(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class _EXTENDED_LIMIT(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", _BASIC_LIMIT), ("IoInfo", _IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

    class _BASIC_ACCOUNTING(ctypes.Structure):
        _fields_ = [("TotalUserTime", ctypes.c_longlong), ("TotalKernelTime", ctypes.c_longlong),
                    ("ThisPeriodTotalUserTime", ctypes.c_longlong), ("ThisPeriodTotalKernelTime", ctypes.c_longlong),
                    ("TotalPageFaultCount", wintypes.DWORD), ("TotalProcesses", wintypes.DWORD),
                    ("ActiveProcesses", wintypes.DWORD), ("TotalTerminatedProcesses", wintypes.DWORD)]

    _k32.CreateJobObjectW.restype = wintypes.HANDLE
    _k32.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
    _k32.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
    _k32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    _k32.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)
    _k32.QueryInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
                                              ctypes.c_void_p)
    _k32.CloseHandle.argtypes = (wintypes.HANDLE,)
    _ntdll.NtResumeProcess.argtypes = (wintypes.HANDLE,)

    _KILL_ON_JOB_CLOSE = 0x2000
    _CREATE_SUSPENDED = 0x00000004

    def _check(ok, what):
        if not ok:
            raise OSError(ctypes.get_last_error(), f"{what} failed")


class CaseProcess:
    """Popen wrapper: ``wait(limit)`` returns ``"exited"`` or ``"timeout"``; ``close()`` kills leftovers."""

    def __init__(self, command, *, stdout, env, cwd):
        if os.name != "nt":
            # A POSIX process group cannot contain a descendant that starts its own session, so containment
            # would not be verifiable there: refuse rather than run uncontained (the harness runs on Windows).
            raise OSError("the meshability runner requires Windows Job Objects for verifiable process containment")
        self.leftover = 0
        self.proc = None
        self.job = _k32.CreateJobObjectW(None, None)
        _check(self.job, "CreateJobObjectW")
        try:
            info = _EXTENDED_LIMIT()
            info.BasicLimitInformation.LimitFlags = _KILL_ON_JOB_CLOSE
            _check(_k32.SetInformationJobObject(self.job, 9, ctypes.byref(info), ctypes.sizeof(info)),
                   "SetInformationJobObject")
            flags = _CREATE_SUSPENDED | subprocess.CREATE_NEW_PROCESS_GROUP
            self.proc = subprocess.Popen(command, stdout=stdout, stderr=subprocess.STDOUT, env=env, cwd=cwd,
                                         creationflags=flags)
            _check(_k32.AssignProcessToJobObject(self.job, int(self.proc._handle)), "AssignProcessToJobObject")
            status = _ntdll.NtResumeProcess(int(self.proc._handle))
            if status != 0:
                raise OSError(f"NtResumeProcess failed with status {status:#x}")
        except BaseException as start_error:
            cleanup_error = None
            try:
                _k32.TerminateJobObject(self.job, 1)  # first: no wait precedes the job's termination
                if self.proc is not None and self.proc.poll() is None:
                    self.proc.kill()  # still suspended or unassigned: our own child, by handle
            except Exception as cleanup:  # reported below; the job is closed regardless
                cleanup_error = cleanup
            finally:
                _k32.CloseHandle(self.job)
                self.job = None
            if self.proc is not None:
                try:
                    self.proc.wait(timeout=5)  # a killed child needs a moment to be reaped
                except subprocess.TimeoutExpired:
                    pass
                except OSError as reap_error:
                    raise RuntimeError(f"case process {self.proc.pid} may still be running after a failed start "
                                       f"(reaping failed: {reap_error!r}; start: {type(start_error).__name__}: "
                                       f"{start_error}; cleanup: {cleanup_error!r})") from start_error
            if self.proc is not None and self.proc.poll() is None:
                # The child's exit cannot be confirmed: say so, with its PID and the cleanup error (r4).
                raise RuntimeError(f"case process {self.proc.pid} may still be running after a failed start "
                                   f"({type(start_error).__name__}: {start_error}; cleanup: {cleanup_error!r})"
                                   ) from start_error
            raise

    def _active(self):
        acct = _BASIC_ACCOUNTING()
        _check(_k32.QueryInformationJobObject(self.job, 1, ctypes.byref(acct), ctypes.sizeof(acct), None),
               "QueryInformationJobObject")
        return int(acct.ActiveProcesses)

    def _terminate(self):
        _k32.TerminateJobObject(self.job, 1)

    def wait(self, limit):
        try:
            self.proc.wait(timeout=limit)
            return "exited"
        except subprocess.TimeoutExpired:
            self._terminate()
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired as error:
                raise RuntimeError(f"case process {self.proc.pid} survived termination") from error
            except OSError as error:
                raise RuntimeError(f"case process {self.proc.pid}: reaping the killed child failed: {error!r}"
                                   ) from error
            return "timeout"

    def close(self):
        """Kill anything of this case still alive; fail loudly if it cannot be confirmed gone."""

        try:
            self.leftover = self._active()
            if self.leftover:
                self._terminate()
                deadline = time.monotonic() + 30
                while self._active() and time.monotonic() < deadline:
                    time.sleep(0.2)
                if self._active():
                    raise RuntimeError(f"processes of case {self.proc.pid} survived termination")
        finally:
            if self.job:
                _k32.CloseHandle(self.job)  # KILL_ON_JOB_CLOSE: the last safety net
                self.job = None
        return self.leftover
