"""Run one numerical job in a separate worker process.

Why a process and not a thread
------------------------------
The solvers are largely Python code.  A worker *thread* shares the GUI's
interpreter lock, so while it computes the GUI thread has to win the lock back
from it on every call that releases it -- painting the viewport, handling a
click, a timer.  Each hand-off can cost milliseconds, a paint needs hundreds of
them. A separate process has its own
lock and its own memory, so the GUI and the solver stop competing.

What crosses the boundary
-------------------------
* in: the job function (by reference), its keyword arguments, and the immutable
  project snapshot (or the detached project clone), pickled once;
* out, one pipe, pickled messages: ``progress`` (message and structured
  payload), then exactly one of ``result`` or ``error``;
* cancellation: the parent forwards its cancellation token to the worker, which
  trips its own token, so the solver's cooperative safe points work unchanged.

The pickler used for transport knows how to carry read-only mapping views
(``mappingproxy``), which the solution objects hold.  That is registered on a
private pickler only; ANYfem's rule that such views are not silently copyable
elsewhere (``deepcopy``, global ``copyreg``) is untouched.

The worker runs at below-normal priority so the GUI wins any contention, and it
exits when the GUI process disappears.  A crash in native solver code ends the
worker, not the application, and is reported as a failed job.
"""

from __future__ import annotations

import copyreg
import dataclasses
import inspect
import io
import hashlib
import multiprocessing
import os
import pickle
import select
import signal
import sys
import tempfile
import threading
import time
import traceback
import types
from copy import deepcopy
from typing import Any, Callable, Mapping

from ._transport_spool import SPOOL_MEMORY_BYTES, BoundedSpool, TransportSpoolError
from ._preparation_context import require_preparation, requires_preparation

__all__ = [
    "WorkerProcessError",
    "WorkerTree",
    "dumps",
    "loads",
    "prepare_call",
    "run_in_worker_process",
    "in_contained_worker",
]

_POLL_SECONDS = 0.05
# Set in a worker process once its owned containment is confirmed ("go").
_CONTAINED_WORKER = False
_CONTAINED_POLL_SECONDS = 0.1
_HANDSHAKE_SECONDS = 10.0
_PREPARED_POLL_SECONDS = 0.5  # how often a waiting job thread looks whether its worker is still there
_HANDSHAKE_POLL_SECONDS = 0.1
_CLEANUP_JOIN_SECONDS = 5.0
_RETIRED_POLL_SECONDS = 0.05
_GUARDIAN_POLL_SECONDS = 0.1
_GUARDIAN_ACK_SECONDS = 5.0
# The cancellation is one tiny message on a one-way pipe (never a shared
# multiprocessing Event: a worker hard-stopped while it slept in Event.wait()
# made the parent's later Event.set() wait forever for the dead sleeper).
_CANCEL_MESSAGE = b"cancel"
_CANCEL_MESSAGE_MAX_BYTES = 64


class WorkerProcessError(RuntimeError):
    """A job failed inside the worker process (or the worker itself died).

    ``remote_type`` and ``remote_traceback`` carry the original exception's name
    and formatted traceback so diagnostics read the same as for a thread job.
    """

    def __init__(
        self,
        message: str,
        *,
        remote_type: str = "WorkerProcessError",
        remote_traceback: str = "",
        remote_diagnostic: Any = None,
    ) -> None:
        super().__init__(message)
        self.remote_type = remote_type
        self.remote_traceback = remote_traceback
        # Structured evidence computed in the worker by the job's own ``error_diagnostic``
        # hook (see _worker_main); None when the job has none or the worker died.
        self.remote_diagnostic = remote_diagnostic


# ----------------------------------------------------------------------
# transport serialisation
# ----------------------------------------------------------------------
def _rebuild_mappingproxy(contents: dict) -> types.MappingProxyType:
    return types.MappingProxyType(contents)


def _new_thread_local() -> threading.local:
    return threading.local()


def _restore_geometry_definition(document, preparation_invalidated):
    from anygeometry import from_dict
    model = from_dict(document)
    if preparation_invalidated:
        require_preparation(model)
    return model


def _set_built_model(model, state):
    """The fields of a ``BuiltModel``, and the notes on its pressures, which are kept beside its load case and not on it."""
    from .panel_pressure import notes_arrived
    fields, notes = state
    model.__dict__.update(fields)
    notes_arrived(model.load_case, notes)


class _TransportPickler(pickle.Pickler):
    # Private dispatch table; nothing else about pickling changes.
    #  * Read-only mapping views travel as their contents and are rebuilt as read-only views.
    #  * Thread-local storage (solver work buffers inside cached contact geometry) travels
    #    as a fresh, empty one.  That is exact, not a loss: by definition no other thread
    #    ever sees what a thread stored in it, so the receiving process starts where any
    #    other thread of the worker would have.
    #  * A built model takes the notes on its pressures along.
    def reducer_override(self, value):
        # Geometry's public persisted definition is the process boundary.
        # Invocation callbacks, weak owner receipts and transient caches are
        # deliberately not authority that can travel to another process.
        from anygeometry import GeometryModel, to_dict
        if type(value) is GeometryModel:
            invalidated = requires_preparation(value) or any(hasattr(value, name) for name in (
                "_intersection_preparation_receipt", "_edge_subcurve_preimages_receipt"))
            return (_restore_geometry_definition, (to_dict(value), invalidated))
        if type(value).__name__ == "BuiltModel":
            from .panel_pressure import notes_to_send
            from .solve.build import BuiltModel
            notes = notes_to_send(value.load_case) if type(value) is BuiltModel else ()
            if notes:
                return copyreg.__newobj__, (BuiltModel,), (dict(value.__dict__), notes), None, None, _set_built_model
        return NotImplemented

    dispatch_table = copyreg.dispatch_table.copy()
    dispatch_table[types.MappingProxyType] = lambda view: (_rebuild_mappingproxy, (dict(view),))
    dispatch_table[type(threading.local())] = lambda local: (_new_thread_local, ())


def dumps(value: Any) -> bytes:
    buffer = io.BytesIO()
    _TransportPickler(buffer, protocol=pickle.HIGHEST_PROTOCOL).dump(value)
    return buffer.getvalue()


def loads(data: bytes) -> Any:
    return pickle.loads(data)


# Bound every Windows overlapped WriteFile, rather than handing a potentially
# multi-gigabyte serialized result to one message-mode pipe operation.
_PIPE_FRAME_BYTES = 1024 * 1024
_MAX_TRANSFER_BYTES = 8 * 1024**3  # serialized-message limit, not peak memory
_TRANSFER_TAG = "anyfem_chunked_pickle_v2"
_FRAME_PREFIX = 9  # kind byte + 8-byte stream identity


_SPOOL_MEMORY_BYTES = SPOOL_MEMORY_BYTES


def dumps_spooled(value: Any, *, cancelled: Any = None) -> BoundedSpool:
    """Serialize into a bounded spool; the 8 GiB cap is enforced while writing.

    Raises :class:`TransportSpoolError` for the size cap, cancellation or a disk
    failure, and whatever the pickler raises for an object that refuses pickle.
    """

    spool = BoundedSpool(_MAX_TRANSFER_BYTES, _SPOOL_MEMORY_BYTES, cancelled)
    try:
        _TransportPickler(spool, protocol=pickle.HIGHEST_PROTOCOL).dump(value)
        spool.rewind()                          # a full disk shows here, before anything of the message is sent
    except BaseException:
        spool.close()
        raise
    return spool


def _send_serialized(connection: Any, data: bytes | BoundedSpool, kind="result") -> None:
    """Send ``data`` (bytes, or a spool read back in bounded chunks) as one message."""

    spooled = isinstance(data, BoundedSpool)
    size = data.size if spooled else len(data)
    stream = os.urandom(8)
    stream_started = False
    try:
        if size > _MAX_TRANSFER_BYTES:
            raise OSError(f'serialized message exceeds {_MAX_TRANSFER_BYTES}-byte transfer limit')
        if size <= _PIPE_FRAME_BYTES - 1:
            whole = data.read_all() if spooled else data
            connection.send_bytes(b'C' + whole)
            return
        digest = data.hexdigest() if spooled else hashlib.sha256(data).hexdigest()
        header = dumps((_TRANSFER_TAG, size, digest, kind))
        stream_started = True  # even a failed header write may have reached the pipe
        connection.send_bytes(b'H' + stream + header)
        chunk_size = _PIPE_FRAME_BYTES - _FRAME_PREFIX
        if spooled:
            for block in data.chunks(chunk_size):
                connection.send_bytes(b'D' + stream + block)
        else:
            view = memoryview(data)
            for offset in range(0, size, chunk_size):
                connection.send_bytes(b'D' + stream + view[offset:offset + chunk_size].tobytes())
    except BaseException as error:
        if not stream_started and not isinstance(error,OSError):
            raise  # preserve pre-header codec/progress fallback behavior
        message = (f"worker output transport failed (serialized_bytes={size}, "
                   f"maximum_pipe_frame_bytes={_PIPE_FRAME_BYTES}): {error}")
        try:
            connection.send_bytes(b'A' + stream + dumps(('ResultTransferError', message)))
        except BaseException:
            pass  # best effort only; receiver reports incomplete stream/exit
        raise WorkerProcessError(message, remote_type="ResultTransferError") from error


class _IncomingMessage:
    """Tagged trusted-child messages; partial streams admit only matching abort."""
    def __init__(self):
        self.buffer = None
        self.size = self.received = 0
        self.digest = self.expected = self.stream = self.kind = None

    def close(self):
        """Release the receive spool (idempotent); partial streams publish nothing."""
        buffer,self.buffer=self.buffer,None
        if buffer is not None:
            try:buffer.close()
            except Exception:pass

    @staticmethod
    def decode(data):
        try:return loads(data)
        except Exception as error:
            raise WorkerProcessError(f'invalid serialized worker transfer: {type(error).__name__}: {error}',
                remote_type='ResultTransferError') from error

    def accept(self, data: bytes):
        if len(data)>_PIPE_FRAME_BYTES:
            raise WorkerProcessError('oversized worker transfer frame',remote_type='ResultTransferError')
        if not data:raise WorkerProcessError('empty worker transfer frame',remote_type='ResultTransferError')
        tag=data[:1]
        if tag==b'C' and self.buffer is None:return self.decode(data[1:])
        if tag in (b'H',b'D',b'A') and len(data)>_FRAME_PREFIX:
            stream=data[1:_FRAME_PREFIX];payload=data[_FRAME_PREFIX:]
            if self.buffer is not None and stream!=self.stream:
                raise WorkerProcessError('worker transfer stream identity mismatch',remote_type='ResultTransferError')
            if tag==b'A':
                abort=self.decode(payload)
                if not isinstance(abort,tuple) or len(abort)!=2 or abort[0]!='ResultTransferError':
                    raise WorkerProcessError('invalid worker abort frame',remote_type='ResultTransferError')
                raise WorkerProcessError(str(abort[1]),remote_type=abort[0])
            if tag==b'H' and self.buffer is None:
                value=self.decode(payload)
                if (not isinstance(value,tuple) or len(value)!=4 or value[0]!=_TRANSFER_TAG
                        or type(value[1]) is not int or not _PIPE_FRAME_BYTES-1<value[1]<=_MAX_TRANSFER_BYTES
                        or not isinstance(value[2],str) or len(value[2])!=64
                        or any(c not in '0123456789abcdef' for c in value[2])
                        or value[3] not in ('result','encoded_result','progress','object','error')):
                    raise WorkerProcessError('invalid worker transfer header',remote_type='ResultTransferError')
                self.size,self.expected,self.kind=value[1:];self.stream=stream;self.received=0
                # Bounded: RAM up to the spool threshold, then an anonymous temp file.
                self.buffer=tempfile.SpooledTemporaryFile(max_size=_SPOOL_MEMORY_BYTES);self.digest=hashlib.sha256()
                return None
            if tag==b'D' and self.buffer is not None:
                expected=min(_PIPE_FRAME_BYTES-_FRAME_PREFIX,self.size-self.received)
                if len(payload)!=expected:
                    raise WorkerProcessError(f'incomplete worker transfer frame (expected={expected}, received={len(payload)}, serialized_bytes={self.size})',remote_type='ResultTransferError')
                try:self.buffer.write(payload)
                except OSError as error:
                    raise WorkerProcessError(f'worker transfer spool write failed: {error}',remote_type='ResultTransferError') from error
                self.digest.update(payload);self.received+=len(payload)
                if self.received<self.size:return None
                if self.digest.hexdigest()!=self.expected:
                    raise WorkerProcessError('worker transfer digest mismatch',remote_type='ResultTransferError')
                self.buffer.seek(0)
                try:value=pickle.load(self.buffer)
                except Exception as error:
                    raise WorkerProcessError(f'invalid serialized worker transfer: {type(error).__name__}: {error}',
                        remote_type='ResultTransferError') from error
                if not isinstance(value,tuple) or not value or value[0]!=self.kind:
                    raise WorkerProcessError('worker transfer envelope kind mismatch',remote_type='ResultTransferError')
                self.close();return value
        raise WorkerProcessError('unexpected worker transfer frame',remote_type='ResultTransferError')


# ----------------------------------------------------------------------
# mesh-only opt-in containment for an outer worker and its child pool
# ----------------------------------------------------------------------
# A parallel mesh job's worker process creates its own children (the ANYmesh
# pool).  Those grandchildren are invisible to ``Process.terminate`` on the
# worker alone, so a contained mesh worker is placed in an owned process tree
# before it is allowed to create any child:
#
# * Windows: the parent creates a Job Object with kill-on-close, assigns the
#   worker to it immediately after start, and holds the only other handle.
#   A startup handshake gates the worker: it waits for the parent's "go"
#   after containment is established, so no pool child can predate the job.
#   If the parent dies its job handle closes and the whole tree dies.
# * Linux: the worker ``setsid``s into its own process group (it is the
#   leader, so the group is owned), arms a strictly checked parent-death
#   signal and forks a small cleanup guardian INSIDE that group, all
#   acknowledged before the parent's "go".  The guardian does not die with
#   the worker: when the worker (or the GUI) disappears it kills the owned
#   group -- the pool children, itself and any remaining descendant -- and
#   while it lives it anchors the group against numeric reuse.  Cleanup
#   signals that group only; a shared resource tracker is never touched.
#   Unsupported POSIX systems decline containment before any dispatch.
# * macOS (Darwin): same owned session/group.  There is no fork and no
#   parent-death signal: a fresh-interpreter guardian (stdlib only, ``-I``,
#   explicit ``pass_fds``) joins the group, watches the outer worker's
#   liveness pipe and the ORIGINAL multiprocessing parent sentinel, and
#   acknowledges before "ready".  An independent worker-side thread watches
#   the same parent and the guardian and kills the worker's own group if
#   either dies.  Retirement is verified with psutil (``_darwin_process``).
#
# Solve workers keep the historical daemon behaviour; nothing below runs
# unless a mesh job explicitly opts in.


def _windows_kernel32():
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.CreateJobObjectW.argtypes = (wintypes.LPVOID, wintypes.LPCWSTR)
    kernel32.SetInformationJobObject.restype = wintypes.BOOL
    kernel32.SetInformationJobObject.argtypes = (
        wintypes.HANDLE, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD
    )
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    kernel32.TerminateJobObject.restype = wintypes.BOOL
    kernel32.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel32.QueryInformationJobObject.restype = wintypes.BOOL
    kernel32.QueryInformationJobObject.argtypes = (
        wintypes.HANDLE, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD)
    )
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    return kernel32


def _create_kill_on_close_job() -> Any:
    """A new Job Object that dies with its last handle (fail closed)."""

    import ctypes
    from ctypes import wintypes

    kernel32 = _windows_kernel32()
    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        raise OSError(ctypes.get_last_error(), "CreateJobObjectW failed")

    class _IOCounters(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_ulonglong),
            ("WriteOperationCount", ctypes.c_ulonglong),
            ("OtherOperationCount", ctypes.c_ulonglong),
            ("ReadTransferCount", ctypes.c_ulonglong),
            ("WriteTransferCount", ctypes.c_ulonglong),
            ("OtherTransferCount", ctypes.c_ulonglong),
        ]

    class _BasicLimits(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", wintypes.LARGE_INTEGER),
            ("PerJobUserTimeLimit", wintypes.LARGE_INTEGER),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.POINTER(wintypes.ULONG)),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _ExtendedLimits(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _BasicLimits),
            ("IoInfo", _IOCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    JobObjectExtendedLimitInformation = 9
    info = _ExtendedLimits()
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not kernel32.SetInformationJobObject(
        job,
        JobObjectExtendedLimitInformation,
        ctypes.byref(info),
        ctypes.sizeof(info),
    ):
        kernel32.CloseHandle(job)
        raise OSError(ctypes.get_last_error(), "SetInformationJobObject failed")
    return job


def _assign_process_to_job(job: Any, pid: int) -> None:
    import ctypes

    kernel32 = _windows_kernel32()
    PROCESS_SET_QUOTA = 0x0100
    PROCESS_TERMINATE = 0x0001
    handle = kernel32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, False, int(pid))
    if not handle:
        raise OSError(ctypes.get_last_error(), "OpenProcess failed")
    try:
        if not kernel32.AssignProcessToJobObject(job, handle):
            raise OSError(ctypes.get_last_error(), "AssignProcessToJobObject failed")
    finally:
        kernel32.CloseHandle(handle)


def _windows_job_active_processes(job: Any) -> int:
    """The job object's active process count (checked query, exact SDK struct).

    ``JOBOBJECT_BASIC_ACCOUNTING_INFORMATION`` (winnt.h) carries four
    ``LARGE_INTEGER`` time fields before the accounting ``DWORD``s;
    ``ActiveProcesses`` is the number of processes currently assigned to the
    job.  It reaches 0 when every owned process has terminated -- even while
    the parent still holds open handles to them -- so retirement can be
    verified before the outer worker is joined.  A failed query raises: an
    inability to inspect never reads as retirement.
    """

    import ctypes
    from ctypes import wintypes

    class _BasicAccounting(ctypes.Structure):
        _fields_ = [
            ("TotalUserTime", wintypes.LARGE_INTEGER),
            ("TotalKernelTime", wintypes.LARGE_INTEGER),
            ("ThisPeriodTotalUserTime", wintypes.LARGE_INTEGER),
            ("ThisPeriodTotalKernelTime", wintypes.LARGE_INTEGER),
            ("TotalPageFaultCount", wintypes.DWORD),
            ("TotalProcesses", wintypes.DWORD),
            ("ActiveProcesses", wintypes.DWORD),
            ("TotalTerminatedProcesses", wintypes.DWORD),
        ]

    kernel32 = _windows_kernel32()
    info = _BasicAccounting()
    JobObjectBasicAccountingInformation = 1
    if not kernel32.QueryInformationJobObject(
        job,
        JobObjectBasicAccountingInformation,
        ctypes.byref(info),
        ctypes.sizeof(info),
        None,
    ):
        error = ctypes.get_last_error()
        raise OSError(error, f"QueryInformationJobObject failed ({error})")
    return int(info.ActiveProcesses)


def _linux_group_survivor(group: int, deadline: float | None = None) -> int | None:
    """The first live (non-zombie) member of the owned process group, or ``None``.

    Zombies are excluded: they are already dead, merely unreaped (the outer
    worker and the guardian are exactly that until the caller joins).  A
    process that disappears mid-scan is benign (already dead); every other
    inspection failure raises so the caller fails closed.

    Only members of the group have their state read.  Opening a file for every
    process on the machine gives up the interpreter lock each time; with a busy
    interface thread about 300 processes took the whole cleanup deadline.
    """

    try:
        entries = os.listdir("/proc")
    except OSError as error:
        raise OSError(f"listing /proc failed: {error}") from error
    for entry in entries:
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("owned group inspection exceeded the cleanup deadline")
        if not entry.isdigit():
            continue
        pid = int(entry)
        try:
            if os.getpgid(pid) != int(group):
                continue
        except ProcessLookupError:
            continue  # gone mid-scan: already dead
        except PermissionError:
            pass  # its group may not be asked for: read it below
        try:
            with open(f"/proc/{pid}/stat", encoding="utf-8", errors="surrogateescape") as stat:
                content = stat.read()
        except (FileNotFoundError, ProcessLookupError):
            continue  # gone mid-scan: already dead
        except OSError as error:
            raise OSError(f"reading /proc/{pid}/stat failed: {error}") from error
        try:
            fields = content.rsplit(") ", 1)[1].split()
            state = fields[0]
            pgrp = int(fields[2])
        except (IndexError, ValueError) as error:
            raise OSError(f"/proc/{pid}/stat could not be parsed: {error}") from error
        if pgrp == int(group) and state != "Z":
            return pid
    return None


def _darwin_group_survivor(group: int, deadline: float | None = None) -> int | None:
    """Darwin counterpart of :func:`_linux_group_survivor` (psutil + getpgid)."""

    from . import _darwin_process

    return _darwin_process.group_survivor(group, deadline)


def _group_survivor(group: int, deadline: float | None = None) -> int | None:
    """The platform's owned-group inspection; looked up at call time."""

    if sys.platform == "darwin":
        return _darwin_group_survivor(group, deadline)
    return _linux_group_survivor(group, deadline)


def _darwin_session_survivor(session: int, deadline: float | None = None) -> int | None:
    """First live member of the owned SESSION (the ANYmesh pool uses its own groups)."""

    from . import _darwin_process

    return _darwin_process.session_survivor(session, deadline)


def _retirement_survivor(group: int, deadline: float | None = None) -> int | None:
    """Survivor check used by :meth:`WorkerTree.confirm_retirement`.

    Darwin inspects the whole isolated session (the outer worker's own
    ``setsid`` makes its pid the session id), because pool members and their
    guardians sit in other process groups of that session.  Other platforms
    keep the owned-group scan.
    """

    if sys.platform == "darwin":
        return _darwin_session_survivor(group, deadline)
    return _group_survivor(group, deadline)


def _darwin_containment_refusal() -> str | None:
    """Why Darwin containment cannot start (checked before any spawn), or ``None``."""

    from . import _darwin_process

    return _darwin_process.preflight()


def _set_parent_death_signal() -> None:
    """Linux only: die with the GUI process.  Strictly checked, never best effort.

    For a contained mesh worker this is mandatory: when it cannot be armed the
    worker reports a containment failure and the caller stays serial.  The
    kernel clears the parent-death signal in fork children, so the guardian
    below never inherits it.
    """

    import ctypes

    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    PR_SET_PDEATHSIG = 1
    if libc.prctl(PR_SET_PDEATHSIG, int(signal.SIGKILL), 0, 0, 0) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


class WorkerTree:
    """The parent's handle to one owned worker process tree.

    ``terminate`` hard-kills exactly the tree this run created (the Windows
    job object, or the worker's own process group on POSIX) and never an
    unknown or shared PID/group.  ``close`` releases the parent's handles;
    on Windows the kill-on-close job then also covers a crashed parent.
    Both are idempotent, never raise, and never close a handle while a
    native operation on it is in flight (the lock covers the native calls).

    Native outcomes are checked and recorded in :attr:`cleanup_failures`;
    success is marked only once the stop is confirmed, so a caller can
    refuse to publish a result whose tree was not retired.
    """

    def __init__(self, process: Any, *, job: Any = None, group: int | None = None) -> None:
        self._process = process
        self._job = job
        self._group = group
        self._proven_group: int | None = None
        self._assigned = False
        self._lock = threading.Lock()
        self._terminated = False
        self._closed = False
        self._failures: list[str] = []

    @property
    def group(self) -> int | None:
        return self._group

    @property
    def owns_worker(self) -> bool:
        """Whether the created worker is proven inside this owned tree.

        Windows: the worker was assigned to the job object.  POSIX: the
        worker reported (or was proven to lead) the owned process group.
        ``False`` means the tree's stop does not cover the worker itself --
        which can only happen before dispatch, when no descendant can exist
        yet -- so the caller must stop the created worker directly instead
        of trusting a vacuous tree stop as its retirement.
        """

        with self._lock:
            return self._assigned or self._group is not None or self._proven_group is not None

    def mark_assigned(self) -> None:
        """Record that the worker was assigned to the job object (Windows)."""

        with self._lock:
            self._assigned = True

    @property
    def group(self) -> int | None:
        return self._group

    @property
    def terminated(self) -> bool:
        """Whether the owned tree's stop was confirmed by the native API."""
        return self._terminated

    @property
    def cleanup_failures(self) -> list[str]:
        """Every recorded native cleanup failure, in occurrence order."""
        with self._lock:
            return list(self._failures)

    def set_group(self, group: int) -> None:
        """Record the owned process group the worker reported (Linux)."""
        with self._lock:
            if self._group is None:
                self._group = int(group)

    def _owned_group(self, group: int | None) -> int | None:
        """The owned process group to signal, or ``None`` when unproven.

        Known group: only the one the worker itself created by setsid and
        reported back.  Unknown group (the worker has not reported yet):
        while the created process is alive, live group leadership
        (``getpgid(pid) == pid``) proves it leads its own new session --
        something only its own setsid produces; the group it was spawned
        into is led by another pid and is never signalled.
        """

        pid = getattr(self._process, "pid", None)
        if group is not None:
            return group if group > 0 and group == pid else None
        if pid is None:
            return None
        try:
            alive = bool(self._process.is_alive())
        except Exception:  # pragma: no cover - a torn-down fake in tests
            alive = False
        if not alive:
            return None
        try:
            pgid = os.getpgid(pid)
        except OSError:
            return None
        return pgid if pgid == pid else None

    def terminate(self) -> None:
        with self._lock:
            if self._terminated or self._closed:
                return
            job = self._job
            try:
                if job is not None:
                    import ctypes

                    if not _windows_kernel32().TerminateJobObject(job, 1):
                        error = ctypes.get_last_error()
                        raise OSError(error, f"TerminateJobObject failed ({error})")
                elif os.name == "posix":
                    target = self._owned_group(self._group)
                    if target is None:
                        # No proven owned group (yet): nothing was stopped,
                        # so success is NOT marked -- the caller's fallback
                        # stop of the created worker itself must engage.
                        return
                    if sys.platform == "darwin" and not self._process.is_alive():
                        # is_alive may reap a crashed worker. Its numeric PGID
                        # could then be reused after the guardian has exited.
                        # Never signal that number again. The guardian/pool
                        # watches handle death; session-wide inspection below
                        # must still prove retirement or fail the job.
                        self._proven_group = target
                        self._terminated = True
                        return
                    if sys.platform != "darwin" and _is_reaped(self._process):
                        # The same rule on Linux, without reaping it here: once it is reaped (by a poll of ours, or by the
                        # start of another process), only its number is left. The guardian kills the group; the inspection
                        # proves it.
                        self._proven_group = target
                        self._terminated = True
                        return
                    try:
                        os.killpg(target, signal.SIGKILL)
                    except ProcessLookupError:
                        pass  # the owned group is already gone: retired
                    # A PermissionError is deliberately NOT caught: a refusal
                    # stopped nothing, so it propagates to the recorder
                    # below as a cleanup failure and success stays unmarked.
                    self._proven_group = target
                self._terminated = True
            except Exception as error:  # noqa: BLE001 - recorded, never raised
                self._failures.append(f"terminating the owned worker tree failed: {error}")

    def confirm_retirement(self, deadline: float) -> str | None:
        """Verify every member of the owned tree retired; ``None`` when proven.

        Called only after :meth:`terminate` confirmed the native stop and
        BEFORE the caller joins (reaps) the outer worker: while it is
        unreaped the outer worker (with the guardian) anchors the owned
        group against numeric reuse, so the inspection is exact.  Never
        signals anything -- a stop request is not retirement.  Returns a
        structured failure string when the tree cannot be proven retired by
        ``deadline``: a survivor, a timeout, or an inability to inspect
        (which fails closed, never reads as retirement).
        """

        with self._lock:
            job = self._job
            group = self._proven_group
            terminated = self._terminated
        if not terminated:
            return "the owned worker tree stop was not confirmed; retirement is unverified"
        try:
            if job is not None:
                # Windows: the job object's own accounting must reach zero
                # active processes (the outer worker AND every pool child).
                while True:
                    if time.monotonic() >= deadline:
                        return "owned job retirement was not verified within the cleanup deadline"
                    active = _windows_job_active_processes(job)
                    if time.monotonic() >= deadline:
                        return "owned job retirement was not verified within the cleanup deadline"
                    if active == 0:
                        return None
                    if time.monotonic() >= deadline:
                        return (
                            f"{active} owned worker tree process(es) were still "
                            "active within the cleanup deadline"
                        )
                    time.sleep(min(_RETIRED_POLL_SECONDS, max(0.0, deadline - time.monotonic())))
            if group is not None:
                # Linux: no live (non-zombie) member of the owned process
                # group may remain; zombies are already dead, not survivors.
                while True:
                    if time.monotonic() >= deadline:
                        return "owned group retirement was not verified within the cleanup deadline"
                    survivor = _retirement_survivor(group, deadline)
                    if time.monotonic() >= deadline:
                        return "owned group retirement was not verified within the cleanup deadline"
                    if survivor is None:
                        return None
                    if time.monotonic() >= deadline:
                        return (
                            f"owned worker tree process (pid {survivor}) was still "
                            "alive within the cleanup deadline"
                        )
                    time.sleep(min(_RETIRED_POLL_SECONDS, max(0.0, deadline - time.monotonic())))
        except OSError as error:
            return f"verifying the owned worker tree retirement failed: {error}"
        return "the owned worker tree's containment mechanism is unknown; retirement is unverified"

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            job = self._job
            self._job = None
            if job is None:
                return
            try:
                import ctypes

                if not _windows_kernel32().CloseHandle(job):
                    error = ctypes.get_last_error()
                    raise OSError(error, f"CloseHandle failed ({error})")
            except Exception as error:  # noqa: BLE001 - recorded, never raised
                self._failures.append(f"closing the owned worker tree failed: {error}")


# ----------------------------------------------------------------------
# Linux containment guardian
# ----------------------------------------------------------------------
# The outer worker's own parent-death signal kills only the outer worker; a
# hard kill bypasses its cleanup, so the ANYmesh pool children would leak.
# The guardian closes that gap.  It is a small independent process forked
# INSIDE the outer worker's owned process group before the parent's "go":
#
# * it never sets a parent-death signal, so it does not die automatically
#   with the outer worker; when the outer worker dies (any cause) it kills
#   the owned group -- the pool children, itself and any remaining
#   descendant;
# * it watches the outer worker's liveness pipe and, independently of the
#   outer worker's computation, the multiprocessing parent sentinel of the
#   GUI process, so a lost parent-death signal cannot leak the tree either;
# * while it lives it anchors the process group: the numeric group id
#   (the outer worker's pid) cannot be reused as a new session while
#   cleanup is still pending;
# * it only ever signals its OWN process group (``os.getpgrp()``), never a
#   shared resource tracker or an unrelated group.
#
# The guardian is never dismissed.  Retirement of the owned group is the
# PARENT's terminal cleanup: the outer worker stays alive and anchored
# after delivering its terminal result or error, the parent kills the
# owned group while that anchor is alive and confirms the retirement
# before the outcome is published, and the guardian (together with the
# whole group) dies in that same kill.  If the parent's cleanup never
# arrives, the guardian still kills the group when the outer worker or
# the GUI dies, so no path leaks the pool children.


def _guardian_kill_group() -> None:
    """Kill the guardian's own process group (the contained tree), including the guardian."""

    try:
        os.killpg(os.getpgrp(), signal.SIGKILL)
    except OSError:  # pragma: no cover - the group is already gone
        pass


def _wait_readable(fd: int, timeout: float) -> bool:
    """Wait until ``fd`` has data or EOF, or the timeout passes.

    POSIX ``select`` only: the guardian is a Linux-only production mechanism
    (containment is refused elsewhere before any dispatch), so no
    non-production platform branch exists here.
    """

    ready, _, _ = select.select([fd], [], [], timeout)
    return bool(ready)


def _guardian_loop(dismiss_fd: int, parent: Any) -> str:
    """Watch the outer worker's liveness pipe and the GUI sentinel; return why.

    Returns ``"outer"`` when the outer worker died (its liveness pipe reached
    EOF or broke) and ``"parent"`` when the GUI process disappeared.  There is
    no clean-dismiss outcome: the guardian is retired together with the whole
    owned group by the parent's terminal cleanup, or by its own group kill
    when the outer worker or the GUI dies first.
    """

    while True:
        try:
            ready = _wait_readable(dismiss_fd, _GUARDIAN_POLL_SECONDS)
        except OSError:
            return "outer"  # the liveness pipe is gone: the outer worker died
        if ready:
            try:
                data = os.read(dismiss_fd, 64)
            except OSError:
                data = b""
            if data == b"":
                return "outer"  # EOF: the outer worker is gone
        if parent is not None and not parent.is_alive():
            return "parent"  # the GUI process is gone (sentinel EOF)


def _guardian_main(dismiss_fd: int, ack_fd: int, close_handles: Any) -> None:
    """The guardian process entry point; never returns."""

    try:
        os.write(ack_fd, b"ready")
        os.close(ack_fd)
    except OSError:
        os._exit(0)
    for handle in close_handles:
        # Do not keep the outer worker's transport pipes open: the parent must
        # see EOF when the outer worker dies, not when the guardian exits.
        try:
            handle.close()
        except Exception:  # noqa: BLE001 - a courtesy close, never fatal
            pass
    try:
        _guardian_loop(dismiss_fd, multiprocessing.parent_process())
    except BaseException:  # noqa: BLE001 - a broken watch must fail to "kill the tree"
        pass
    _guardian_kill_group()
    os._exit(0)


def _start_guardian(connection: Any, control: Any) -> tuple[int, int]:
    """Fork and acknowledge the containment guardian (Linux only).

    Returns ``(liveness_write_fd, guardian_pid)``.  The outer worker keeps the
    write end open for its whole life: its death closes the pipe, which is
    the guardian's independent signal that the owned group must die.  Raises
    ``OSError`` when the guardian cannot be forked or does not acknowledge
    startup, so containment is refused before anything is dispatched.
    """

    dismiss_read, dismiss_write = os.pipe()
    ack_read, ack_write = os.pipe()
    pid = os.fork()
    if pid == 0:  # the guardian: same owned process group, no parent-death signal
        os.close(dismiss_write)
        os.close(ack_read)
        _guardian_main(dismiss_read, ack_write, (connection, control))
    # outer worker
    os.close(dismiss_read)
    os.close(ack_write)
    deadline = time.monotonic() + _GUARDIAN_ACK_SECONDS
    try:
        while True:
            ready, _, _ = select.select([ack_read], [], [], 0.05)
            if ready:
                acknowledged = os.read(ack_read, 16)
                break
            if time.monotonic() >= deadline:
                raise OSError("the containment guardian did not acknowledge startup")
    finally:
        os.close(ack_read)
    if acknowledged != b"ready":
        raise OSError("the containment guardian refused to start")
    return dismiss_write, pid


# ----------------------------------------------------------------------
# preparing the call (shared by the thread and the process path)
def _abort_contained(code: int, owned_group: bool) -> None:
    """Leave a contained worker; kill its own proven group first when it owns one.

    ``os._exit`` alone would leave a pool the worker already created.  The
    group is signalled only when this process leads its own group (its own
    ``setsid``), never a numeric group from anywhere else.
    """

    try:
        if owned_group and os.getpgrp() == os.getpid():
            os.killpg(os.getpid(), signal.SIGKILL)
    except OSError:  # pragma: no cover - the group is already gone
        pass
    os._exit(code)


def _start_darwin_containment() -> tuple[int, int]:
    """Launch and acknowledge the Darwin guardian, then arm the worker-side watch.

    Called in the contained worker AFTER ``setsid``.  Returns
    ``(liveness_write_fd, guardian_pid)`` like the Linux guardian.  Raises
    ``OSError`` (nothing left running) when the application is already gone,
    the guardian cannot be launched or it does not acknowledge in time.
    """

    import subprocess

    parent = multiprocessing.parent_process()
    if parent is None:
        raise OSError("no multiprocessing parent sentinel to watch")
    if not parent.is_alive():
        raise OSError("the application process is already gone")
    sentinel = int(parent.sentinel)
    from ._darwin_process import guardian_script_path

    live_read, live_write = os.pipe()
    ack_read, ack_write = os.pipe()
    process = None
    try:
        try:
            process = subprocess.Popen(
                [
                    sys.executable, "-I", guardian_script_path(),
                    str(os.getpid()), str(live_read), str(sentinel), str(ack_write),
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
                pass_fds=(live_read, sentinel, ack_write),
            )
        finally:
            os.close(live_read)
            os.close(ack_write)
        deadline = time.monotonic() + _GUARDIAN_ACK_SECONDS
        acknowledged = b""
        while True:
            ready, _, _ = select.select([ack_read], [], [], 0.05)
            if ready:
                acknowledged = os.read(ack_read, 16)
                break
            if process.poll() is not None:
                raise OSError("the containment guardian exited before acknowledging startup")
            if time.monotonic() >= deadline:
                raise OSError("the containment guardian did not acknowledge startup")
        if acknowledged != b"ready":
            raise OSError("the containment guardian refused to start")
    except BaseException:
        os.close(live_write)
        if process is not None and process.poll() is None:
            try:
                process.kill()
                process.wait(timeout=_GUARDIAN_ACK_SECONDS)
            except Exception:  # noqa: BLE001 - best effort; the worker exits next
                pass
        raise
    finally:
        os.close(ack_read)

    threading.Thread(
        target=_darwin_watch, args=(parent, process), name="anyfem-darwin-watch", daemon=True
    ).start()
    return live_write, process.pid


def _darwin_watch(
    parent: Any,
    guardian: Any,
    abort: Callable[[int, bool], None] = _abort_contained,
    sleep: Callable[[float], None] = time.sleep,
    *,
    iterations: int | None = None,
) -> None:
    """Worker-side watch: kill the owned group when the tree is unsupervised.

    Independent of the guardian: the application or the guardian dying means
    this tree is unsupervised, so the owned group is killed (not merely this
    process, which would leave the pool running).  An unexpected failure of the
    watch itself is the same unknown state and fails closed the same way; the
    abort signals only the group this worker leads (``_abort_contained``).
    ``iterations`` bounds the loop for tests only.
    """

    count = 0
    while iterations is None or count < iterations:
        count += 1
        try:
            unsupervised = (not parent.is_alive()) or guardian.poll() is not None
        except BaseException:  # noqa: BLE001 - a dead watch must not leave an unsupervised tree
            unsupervised = True
        if unsupervised:
            abort(3, True)
            return
        sleep(_GUARDIAN_POLL_SECONDS)


# ----------------------------------------------------------------------
def in_contained_worker() -> bool:
    """Whether this process is a worker whose owned, kill-on-close containment
    was confirmed by its parent (``run_in_worker_process(containment=True)``):
    only such a process may start child jobs that a shutdown of its owner
    retires with it."""

    return _CONTAINED_WORKER


def prepare_call(
    function: Callable[..., Any],
    kwargs: Mapping[str, Any],
    snapshot: Any,
    project_override: Any,
    progress: Callable[[Any], None],
    token: Any,
) -> dict[str, Any]:
    """Keyword arguments for the job function: a fresh project, progress and token."""

    call = dict(kwargs)
    project = deepcopy(project_override) if project_override is not None else snapshot.thaw()
    call.setdefault("project", project)
    call.setdefault("progress", progress)
    parameters = inspect.signature(function).parameters
    accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values())
    if accepts_kwargs or "cancellation_token" in parameters:
        call.setdefault("cancellation_token", token)
    return call


# ----------------------------------------------------------------------
# worker side
# ----------------------------------------------------------------------
def _lower_priority() -> None:
    """Best effort: the GUI should win any CPU contention with the solver."""

    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            # Declared types matter: GetCurrentProcess() returns the pseudo-handle -1, which
            # ctypes would otherwise pass as a 32-bit int, an invalid 64-bit handle.
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            kernel32.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
            kernel32.SetPriorityClass.restype = wintypes.BOOL
            kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS)
        else:
            os.nice(5)
    except Exception:  # pragma: no cover - priority is a courtesy, never a requirement
        pass


def _exit_with_parent() -> None:
    """Do not outlive the GUI: a solver left running after a crash would burn CPU unseen."""

    parent = multiprocessing.parent_process()
    if parent is None:
        return

    def watch() -> None:
        while parent.is_alive():
            threading.Event().wait(2.0)
        os._exit(3)

    threading.Thread(target=watch, name="anyfem-parent-watch", daemon=True).start()


#: ANYfeSolver's opt-in light package import (``anyfesolver._light_import``):
#: the exact environment value, set in a worker before its first solver import.
SOLVER_LIGHT_IMPORT_ENV = "ANYFESOLVER_LIGHT_IMPORT"
SOLVER_LIGHT_IMPORT_VALUE = "axes-child-v1"


def _worker_main(
    connection: Any,
    cancel_connection: Any,
    payload: bytes,
    control: Any = None,
    worker_priority: str = "background",
    solver_import: str | None = None,
) -> None:
    if solver_import == "light-axes":
        # Before the job spec is unpickled: its function's module chain imports
        # anyfesolver, and the solver reads the opt-in at its first import
        # (when spawn's replay of the parent's main module already imported
        # it, the full import stays: complete, only slower).  The light solver
        # refuses every module outside its audited shell-axes set with the
        # typed LightImportRefusal, so a job that needs more fails (and the
        # shell-axes fan-out recovers that child's shells serially).
        os.environ[SOLVER_LIGHT_IMPORT_ENV] = SOLVER_LIGHT_IMPORT_VALUE
    if worker_priority == "background":
        _lower_priority()

    transport_lock = threading.Lock()
    transport_failed = False

    def send(message: tuple) -> None:
        nonlocal transport_failed
        with transport_lock:
            if transport_failed:raise WorkerProcessError('worker output stream already failed',remote_type='ResultTransferError')
            try:_send_serialized(connection, dumps(message), message[0])
            except WorkerProcessError:
                transport_failed=True
                raise

    spec = None
    guardian: tuple[int, int] | None = None
    try:
        try:
            spec = loads(payload)
        except BaseException as error:  # noqa: BLE001 - re-raised below
            if control is not None:
                # A contained parent is waiting on the startup handshake, not
                # on the result pipe: name the real cause there (for example
                # the light solver import refusing a module the job needs).
                try:
                    kind = getattr(error, "remote_type", None)
                    if type(kind) is not str or not kind:
                        # the class name from type's own slot, exact str only
                        kind = type.__dict__["__name__"].__get__(type(error), type)
                        if type(kind) is not str:
                            kind = "Exception"
                    message = str(error)
                    if type(message) is not str:
                        message = ""
                    control.send(("refused", (str.__getitem__(kind, slice(0, 200)),
                                              " ".join(message.split())[:2000])))
                except BaseException:  # noqa: BLE001 - the generic error path still runs
                    pass
            raise
        if not spec.get("containment"):
            # Solve workers keep the historical daemon behaviour: a watch
            # thread exits when the GUI disappears.  A contained worker must
            # not use it -- os._exit would bypass the owned-group cleanup the
            # guardian is responsible for; its death is guaranteed instead by
            # the strictly checked parent-death signal plus the guardian.
            _exit_with_parent()
        if spec.get("containment"):
            # Containment must exist before this process may create any
            # child (the ANYmesh pool).  Linux: become our own process group
            # leader, arm the mandatory parent-death signal and fork the
            # cleanup guardian inside that group, all acknowledged before the
            # parent's "go" confirms the tree is owned.  Windows: the parent
            # assigns this process to its kill-on-close job object before
            # sending "go".  Any other POSIX system safely declines.
            if os.name == "nt":
                control.send(("ready", None))
            elif sys.platform == "linux":
                try:
                    os.setsid()
                    _set_parent_death_signal()
                    guardian = _start_guardian(connection, control)
                except OSError as error:
                    control.send(("failed", f"linux containment bootstrap failed: {error}"))
                    os._exit(4)
                control.send(("ready", os.getpid()))
            elif sys.platform == "darwin":
                try:
                    os.setsid()
                    guardian = _start_darwin_containment()
                except OSError as error:
                    control.send(("failed", f"darwin containment bootstrap failed: {error}"))
                    os._exit(4)
                control.send(("ready", os.getpid()))
            else:
                control.send(
                    (
                        "failed",
                        "contained parallel meshing requires Linux or macOS process-group containment",
                    )
                )
                os._exit(4)
            owned_group = guardian is not None and sys.platform == "darwin"
            try:
                if control.recv() != "go":
                    _abort_contained(4, owned_group)
            except (EOFError, OSError):
                _abort_contained(4, owned_group)
            global _CONTAINED_WORKER
            _CONTAINED_WORKER = True
        token_factory = getattr(spec["function"], "cancellation_token_factory", None)
        if token_factory is None:
            # Imported here, after the containment handshake, and only when the
            # job brings no token of its own: anyfem.jobs pulls in the document
            # and model chain (seconds), which must not count against a
            # contained worker's bounded startup handshake.
            from .jobs import _cancellation_token as token_factory
        token = token_factory()

        def forward_cancellation() -> None:
            # One message on a one-way pipe means "cancel"; end of stream
            # (the parent closed its end during teardown) means nothing.
            try:
                cancel_connection.recv_bytes(_CANCEL_MESSAGE_MAX_BYTES)
            except (EOFError, OSError):
                return
            token.cancel("cancelled by caller")

        threading.Thread(target=forward_cancellation, name="anyfem-cancel", daemon=True).start()

        if spec.get("work_follows"):
            # A worker started ahead of its work: load what the job needs, then wait for the work itself.  The parent
            # writes to this pipe only now and, at the end, closes it, which ends the wait too.
            prepare = getattr(spec["function"], "prepare_worker", None)
            if callable(prepare):
                try:
                    prepare()
                except Exception:  # noqa: BLE001 - it only saves time; the job meets the cause itself
                    pass
            control.send("ready for work")
            work = control.recv_bytes()
            control.send("has its work")
            spec.update(loads(work))

        def progress(value: Any) -> None:
            if dataclasses.is_dataclass(value) and not isinstance(value, type):
                # A structured progress record (e.g. a mesh stage) travels as itself.
                try:
                    send(("object", value))
                    return
                except Exception:
                    pass  # fall through to the readable text
            message = getattr(value, "message", None) or str(value)
            raw = getattr(value, "payload", None)
            structured = dict(raw) if isinstance(raw, Mapping) else None
            try:
                send(("progress", str(message), structured))
            except Exception:
                # Telemetry must never end a solve: fall back to the text alone.
                send(("progress", str(message), None))

        call = prepare_call(
            spec["function"], spec["kwargs"], spec["snapshot"], spec["project_override"], progress, token
        )
        result = spec["function"](**call)
        def cancelled() -> bool:
            return _is_cancelled(token)

        def transfer_failure(error: BaseException) -> WorkerProcessError:
            # Size cap, cancellation or disk failure: never a codec fallback.
            # An actual cancellation stays a cancellation (nothing attached).
            if getattr(error, "cancelled", False):
                return WorkerProcessError(
                    "cancelled during worker result transfer; nothing attached",
                    remote_type="CancelledDuringTransfer",
                )
            return WorkerProcessError(
                f"worker output transport failed (maximum_serialized_bytes="
                f"{_MAX_TRANSFER_BYTES}): {error}",
                remote_type="ResultTransferError",
            )

        def packed(result):
            try:
                data = dumps_spooled(("result", result), cancelled=cancelled)
                return data, "result"
            except TransportSpoolError as error:
                raise transfer_failure(error) from error
            except Exception:
                # A completed result can hold live solver objects that refuse
                # pickle by contract (the qualified S3 V2D shells block
                # python_pickle_restart pending a successor gate).  The solve is
                # done; only the transfer needs a supported route.  The result is
                # encoded through its supported plain-data APIs instead of
                # pickling the live objects; anything without such a route
                # fails below with the same structured transfer error as before.
                from .result_transport import encode_result_stream

                progress("preparing the completed result for transfer")
                try:
                    data = encode_result_stream(
                        result, lambda envelope: dumps_spooled(
                            ("encoded_result", envelope), cancelled=cancelled)
                    )
                    return data, "encoded_result"
                except TransportSpoolError as error:
                    raise transfer_failure(error) from error
                except Exception as error:
                    raise WorkerProcessError(
                        f"the result could not be transferred to the application: "
                        f"{type(error).__name__}: {error}",
                        remote_type="ResultTransferError",
                    ) from error

        try:
            data, result_kind = packed(result)
        except WorkerProcessError as error:
            # What a result only carries to make a later job faster must not cost the result.
            lighter = getattr(result, "without_cache", None)
            if error.remote_type != "ResultTransferError" or not callable(lighter):
                raise
            data, result_kind = packed(lighter())
        with transport_lock:
            if transport_failed:
                data.close()
                raise WorkerProcessError('worker output stream already failed',remote_type='ResultTransferError')
            try:_send_serialized(connection, data, result_kind)
            except WorkerProcessError:
                transport_failed=True
                raise
            finally:
                data.close()
    except BaseException as error:  # noqa: BLE001 - reported to the parent, which decides
        kind = getattr(error, "remote_type", None) or type(error).__name__
        diagnostic = None
        try:
            hook = getattr(spec["function"], "error_diagnostic", None) if spec is not None else None
            if callable(hook):
                diagnostic = hook(error)
        except BaseException:  # noqa: BLE001 - a broken hook must not hide the job's own error
            diagnostic = None
        envelope = ("error", kind, str(error), traceback.format_exc(), diagnostic)
        try:
            # A verdict of this worker's own children (unconfirmed retirement)
            # travels structured, as an optional sixth element; without one the
            # envelope keeps its historical shape.
            failures = getattr(error, "cleanup_failures", None)
            if isinstance(failures, (list, tuple)) and failures:
                envelope += ([str(item) for item in failures],)
        except BaseException:  # noqa: BLE001 - the error itself is still reported
            pass
        try:
            send(envelope)
        except Exception:  # pragma: no cover - the pipe itself is gone
            pass
    finally:
        try:
            connection.close()
        except Exception:  # pragma: no cover
            pass
        if guardian is not None:
            # Terminal state of a Linux contained worker whose guardian is
            # acknowledged.  The guardian stays armed: it anchors the owned
            # group against numeric reuse and kills it when this worker or
            # the GUI dies.  This worker does NOT dismiss the guardian, does
            # not signal the group itself and does not exit normally --
            # retirement is the PARENT's terminal cleanup, which kills the
            # owned group while the anchor is alive and confirms it before
            # the outcome is published.  If that cleanup never arrives, the
            # control pipe closing (or the GUI's death, watched by the
            # guardian independently) still ends this anchor, and the
            # guardian then kills the group: no path leaks the pool children,
            # and no numeric group operation happens after the anchor is
            # gone.
            try:
                control.recv()  # blocks until the parent's terminal cleanup
            except Exception:  # noqa: BLE001 - the control pipe is gone
                pass
            os._exit(0)  # the guardian sees the liveness pipe close and kills the group


# ----------------------------------------------------------------------
# application side
# ----------------------------------------------------------------------
def _progress_value(message: str, payload: Mapping[str, Any] | None) -> Any:
    """The same value a thread job reports: structured text when there is a payload."""

    if payload is None:
        return message
    try:
        from .solve.run import _StructuredProgressText

        return _StructuredProgressText(message, payload)
    except Exception:  # pragma: no cover - older layouts without the structured type
        return message


def _close_quietly(handle: Any) -> None:
    if handle is None:
        return
    try:
        handle.close()
    except Exception:  # pragma: no cover - teardown must never mask a result
        pass


def _remaining(deadline: float) -> float:
    return max(0.0, deadline - time.monotonic())


def _await_startup(control: Any, token: Any) -> tuple:
    """Poll the startup handshake in 100 ms slices, watching cancellation.

    A worker that dies before "ready" and a worker that never confirms within
    the bounded handshake are containment failures, never an uncontained
    parallel job.  A cancellation (or a shutdown, which cancels the same
    token) aborts startup before anything is dispatched.
    """

    deadline = time.monotonic() + _HANDSHAKE_SECONDS
    while True:
        if _is_cancelled(token):
            raise WorkerProcessError(
                "the job was cancelled before the contained worker was dispatched",
                remote_type="CancelledBeforeDispatch",
            )
        try:
            if control.poll(_HANDSHAKE_POLL_SECONDS):
                return control.recv()
        except (EOFError, OSError) as error:
            # A broken control pipe is the worker dying during startup (on
            # Windows the poll itself reports the break).
            raise WorkerProcessError(
                "the contained mesh worker died during startup",
                remote_type="ContainmentUnavailable",
            ) from error
        if time.monotonic() >= deadline:
            raise WorkerProcessError(
                "the contained mesh worker did not confirm startup",
                remote_type="ContainmentUnavailable",
            )


def _is_reaped(process: Any) -> bool:
    """Whether the exit status of ``process`` was collected, so that its pid may belong to another process."""
    return getattr(getattr(process, "_popen", None), "returncode", None) is not None


def _send_work(work: Any, control: Any, receiver: Any, tree: Any, token: Any) -> None:
    """Wait, in the job thread, for the work of a worker that was started ahead, and send it.

    The worker says when it is ready to read, so that a big model is not written to a worker that still loads its
    modules, where nobody would look at a cancellation; and it says when it has the work.  Whatever it reports on the
    result pipe before that is a failure of its start.  Its end is seen as the end of
    the control pipe, never by ``is_alive``: on POSIX that would reap it, and its process group is still to be stopped.
    """

    def not_cancelled() -> None:
        if _is_cancelled(token):
            raise WorkerProcessError("the job was cancelled before it had any work", remote_type="CancelledBeforeDispatch")

    def heard(seconds: float) -> bool:
        not_cancelled()
        try:
            if control.poll(seconds):
                return bool(control.recv())
            if not receiver.poll(0):
                return False
            if control.poll(0):                 # it spoke here first and is at work already
                return bool(control.recv())
        except (EOFError, OSError) as error:
            raise WorkerProcessError("the prepared worker process ended before it had its work",
                                     remote_type="PreparedWorkerEnded") from error
        raise WorkerProcessError("the prepared worker process failed before it had its work",
                                 remote_type="PreparedWorkerEnded")

    given, ready = None, False
    while given is None or not ready:
        ready = heard(0. if given is None else _HANDSHAKE_POLL_SECONDS) or ready
        if given is None:
            given = work.wait(_PREPARED_POLL_SECONDS)
    kwargs, snapshot = given
    try:
        payload = dumps({"kwargs": dict(kwargs), "snapshot": snapshot})
    except Exception as error:
        raise WorkerProcessError(
            f"this job cannot run in a worker process: {type(error).__name__}: {error}",
            remote_type="JobNotTransferable",
        ) from error
    not_cancelled()                             # packing a big model takes a while
    sent = threading.Event()

    def watch() -> None:
        # Writing a big model waits for the worker to read it; only its end gets this thread out of there.
        while not sent.wait(_HANDSHAKE_POLL_SECONDS):
            if _is_cancelled(token):
                tree.terminate()
                return

    threading.Thread(target=watch, name="anyfem-dispatch-cancel", daemon=True).start()
    try:
        control.send_bytes(payload)
    except OSError as error:
        not_cancelled()
        raise WorkerProcessError("the prepared worker process ended before it had its work",
                                 remote_type="PreparedWorkerEnded") from error
    finally:
        sent.set()
    while not heard(_HANDSHAKE_POLL_SECONDS):
        pass


def _cleanup_worker(
    process: Any,
    receiver: Any,
    sender: Any,
    tree: WorkerTree | None,
    control_parent: Any,
    control_child: Any,
    started: bool,
    cancel_sender: Any = None,
    cancel_receiver: Any = None,
) -> list[str]:
    """Bounded teardown on every path: allocation, start, handshake, run.

    Never raises (for an ``Exception``): every teardown step runs even when
    an earlier one failed, and a raising step is itself a recorded cleanup
    failure, so the caller fails closed and an in-flight error keeps its
    identity.

    One shared 5 s deadline covers termination, the retirement verification,
    the join and every handle close (there is no second 5 s join).  The owned
    tree is stopped BEFORE any waiting, so stuck work and any pool children
    die immediately; when that stop is confirmed, the whole tree's retirement
    is verified (Windows job accounting / a Linux ``/proc`` group scan) BEFORE
    the join reaps the outer ownership anchor, and an unverified retirement
    is itself a recorded failure.  When the stop is not confirmed the created
    worker itself is stopped at once instead of joining a process that has
    nothing to exit for.  Every native outcome is checked; the recorded
    failures are returned so the caller can refuse to publish an unretired
    tree (the process still being alive after the deadline is itself a
    failure).
    """

    deadline = time.monotonic() + _CLEANUP_JOIN_SECONDS
    failures: list[str] = []
    try:
        _teardown_steps(
            failures, deadline, process, tree, started,
            (sender, receiver, control_child, cancel_sender, cancel_receiver),
        )
    except Exception as error:  # noqa: BLE001 - defensive: recorded, never raised
        failures.append(f"worker teardown failed: {_describe(error)}")
    _close_quietly(control_parent)
    return failures


def _attempt(failures: list[str], what: str, action: Callable[..., Any], *args: Any) -> tuple[Any, bool]:
    """Run one teardown step; a raising step is recorded, never propagated."""

    try:
        return action(*args), True
    except Exception as error:  # noqa: BLE001 - recorded, never raised
        failures.append(f"{what} failed: {_describe(error)}")
        return None, False


def _describe(error: BaseException) -> str:
    """Format an exception for a cleanup record; never raises."""

    try:
        name = type(error).__name__
    except Exception:  # noqa: BLE001 - pragma: no cover
        name = "exception"
    try:
        return f"{name}: {error}"
    except Exception:  # noqa: BLE001 - an unprintable exception is still recorded
        return f"{name} (unprintable)"


def _teardown_steps(
    failures: list[str],
    deadline: float,
    process: Any,
    tree: WorkerTree | None,
    started: bool,
    handles: tuple,
) -> None:
    for handle in handles:
        _close_quietly(handle)
    if tree is not None:
        # The owned tree dies first: a stuck worker and any pool children it
        # created are killed now, not after a full join timeout.  Bounded and
        # idempotent; never an unowned PID or group.
        _attempt(failures, "terminating the owned worker tree", tree.terminate)
    if started:
        if tree is None:
            _attempt(failures, "joining the worker process", process.join, _remaining(deadline))
        else:
            stop_confirmed, known = _attempt(
                failures, "reading the owned worker tree's stop",
                lambda: bool(tree.terminated and tree.owns_worker),
            )
            _stop_or_verify(failures, deadline, process, tree, bool(known and stop_confirmed))
        _attempt(failures, "joining the worker process", process.join, _remaining(deadline))
        alive, known = _attempt(failures, "checking the worker process", process.is_alive)
        if alive or not known:
            _attempt(failures, "stopping the worker process", process.terminate)
            _attempt(failures, "joining the worker process", process.join, _remaining(deadline))
            alive, known = _attempt(failures, "checking the worker process", process.is_alive)
        if alive:
            failures.append(
                f"the worker process (pid {getattr(process, 'pid', None)}) did not exit within "
                f"{_CLEANUP_JOIN_SECONDS:.0f} s"
            )
        elif not known:
            failures.append("the worker process's exit could not be confirmed")
    if tree is not None:
        _attempt(failures, "closing the owned worker tree", tree.close)
        recorded, _ = _attempt(failures, "reading the tree's cleanup failures", lambda: list(tree.cleanup_failures))
        failures.extend(recorded or ())


def _stop_or_verify(
    failures: list[str], deadline: float, process: Any, tree: WorkerTree, stop_confirmed: bool
) -> None:
    if not stop_confirmed:
        # The owned group could not be proven (the worker never became its
        # leader), the native stop failed, or the worker was never placed
        # inside the owned tree (a predispatch refusal, e.g. a failed
        # job-object assignment): no descendant can have been dispatched, so
        # stop the created worker itself immediately, before any waiting.  A
        # failed stop is already recorded as a cleanup failure, and a vacuous
        # tree stop must never read as the worker's retirement.
        alive, known = _attempt(failures, "checking the worker process", process.is_alive)
        if alive or not known:
            _attempt(failures, "stopping the worker process", process.terminate)
        return
    # The native stop succeeding is not yet retirement: verify the WHOLE owned
    # tree (the pool children included) retired BEFORE the caller's join reaps
    # the outer worker, which anchors the ownership while it is unreaped.
    # Bounded by the same shared deadline; an unverified tree (or a raising
    # verification) is a structured cleanup failure and the caller discards
    # the result.
    unretired, _ = _attempt(
        failures, "verifying the owned worker tree retirement", tree.confirm_retirement, deadline
    )
    if unretired is not None:
        failures.append(unretired)


def _close_job_handle_quietly(job: Any) -> None:
    """Close a Windows job handle that no WorkerTree owns; never raises.

    Known limit (decided 2026-12-01): when this release step itself cannot
    allocate (a MemoryError while binding CloseHandle), the handle is not
    released.  No process is assigned to the job at that point, so the cost
    is one handle at worst, never an orphan process or a hang.
    """

    try:
        _windows_kernel32().CloseHandle(job)
    except Exception:  # noqa: BLE001 - a startup failure is already propagating
        pass


def _send_cancellation(connection: Any) -> None:
    """Forward a cancellation to the worker; never blocks on its state.

    One tiny message on a one-way pipe (well under any pipe buffer): it is
    delivered, or -- when the worker is already gone (a shutdown that
    hard-stopped it) -- the write fails at once.  Either way the job thread
    goes on to observe the worker's end through its result pipe.
    """

    try:
        connection.send_bytes(_CANCEL_MESSAGE)
    except (OSError, ValueError):
        pass  # the worker is gone: there is nothing left to cancel


def _cleanup_note(error: BaseException, failures: list[str]) -> None:
    """Attach cleanup details to an in-flight failure without replacing it.

    The failures are also exposed structurally as the exception's
    ``cleanup_failures`` attribute, so a caller can refuse a fallback
    without inferring anything from the note text.
    """

    details = "worker tree cleanup did not confirm retirement: " + "; ".join(failures)
    try:
        error.cleanup_failures = list(failures)
    except Exception:  # pragma: no cover - an exception type that forbids attributes
        pass
    try:
        error.add_note(details)
    except Exception:  # noqa: BLE001 - the in-flight error must never be replaced
        try:
            error.args = (*error.args, f"[{details}]")
        except Exception:  # noqa: BLE001 - pragma: no cover
            pass


def _queued_startup_refusal(control_parent):
    """The typed refusal the worker already queued on the control pipe, else None."""

    try:
        if not control_parent.poll(0):
            return None
        ready = control_parent.recv()
    except (OSError, EOFError, ValueError):
        return None
    if type(ready) is tuple and len(ready) == 2 and ready[0] == "refused" and type(ready[1]) is tuple and len(ready[1]) == 2:
        return WorkerProcessError(
            f"the contained worker could not load the job: {ready[1][1]}",
            remote_type=str(ready[1][0]),
        )
    return None


def run_in_worker_process(
    *,
    function: Callable[..., Any],
    kwargs: Mapping[str, Any],
    snapshot: Any,
    project_override: Any,
    progress: Callable[[Any], None],
    token: Any,
    on_process: Callable[[Any], None] | None = None,
    containment: bool = False,
    on_tree: Callable[[Any, Any], None] | None = None,
    terminate_on_cancel: bool = False,
    worker_priority: str = "background",
    solver_import: str | None = None,
    work: Any = None,
) -> Any:
    """Run ``function`` in a fresh worker process and return its result.

    Blocks the calling (job) thread, which waits on a pipe and so does not hold
    the interpreter lock.  Raises :class:`WorkerProcessError` for a failure in
    the worker or the death of the worker.

    ``containment`` is the mesh-only opt-in for jobs whose worker creates
    child processes (the ANYmesh pool).  The worker is then non-daemonic and
    runs inside an owned, kill-on-close process tree that this call always
    tears down; containment is established and confirmed through a startup
    handshake before the worker may create any child.  When containment
    cannot be established the job never starts and
    ``WorkerProcessError(remote_type="ContainmentUnavailable")`` explains why,
    so the caller can fall back to serial execution.

    ``terminate_on_cancel`` opts contained read-only work into immediate owned
    tree retirement instead of a cooperative cancellation.
    The default remains cooperative cancellation. ``worker_priority="normal"``
    preserves application priority during bootstrap; the default remains the
    existing background policy. No high or real-time priority is supported.
    ``solver_import="light-axes"`` starts the worker with ANYfeSolver's light
    package import (only the audited shell-axes child modules; any other
    solver module is refused with the typed ``LightImportRefusal``, reported
    here as ``WorkerProcessError(remote_type="LightImportRefusal")``); the
    default is the full import.  The opt-in takes effect only if nothing in
    the worker imported the solver before ``_worker_main`` (spawn replays the
    parent's main module first): otherwise the worker keeps the full import,
    which is complete and only slower.

    ``work`` starts the worker ahead of its work (contained workers only): an object whose ``wait(seconds)`` gives None,
    or ``(kwargs, snapshot)`` once there is something to do.  The worker loads its modules, calls
    ``function.prepare_worker()`` if there is one, and waits; this call sends it the work.  It still does one job and is
    retired like any other.  A worker that ends before it has its work raises
    ``WorkerProcessError(remote_type="PreparedWorkerEnded")``: nothing was started, and the caller may use a new one.
    """

    if terminate_on_cancel and not containment:
        raise ValueError("terminate_on_cancel requires an owned contained process tree")
    if work is not None and not containment:
        raise ValueError("a worker that is started ahead of its work requires an owned contained process tree")
    if worker_priority not in ("background", "normal"):
        raise ValueError("worker_priority must be 'background' or 'normal'")
    if solver_import is not None and not (type(solver_import) is str and solver_import == "light-axes"):
        raise ValueError("solver_import must be None or 'light-axes'")
    if containment and os.name != "nt" and sys.platform == "darwin":
        # Refuse BEFORE any multiprocessing object exists AND before the job is
        # pickled (a caller __reduce__ may create an Event): Pipe/Event register
        # with the resource tracker, which can start a process.  Missing
        # psutil or guardian script must not spawn anything.
        # Contract: "no spawn before refusal" covers ANYfem's own code. Callers
        # are trusted in-process code; a caller hook (e.g. a str subclass's
        # __eq__ in the option checks above) could spawn directly anyway, so
        # such hooks are outside this guarantee by design.
        try:
            refusal = _darwin_containment_refusal()
        except Exception as error:  # noqa: BLE001 - an unknown state is a refusal
            refusal = f"{type(error).__name__}: {error}"
        if refusal is not None:
            raise WorkerProcessError(
                "parallel meshing needs a contained worker process tree, but "
                f"macOS containment is unavailable: {refusal}",
                remote_type="ContainmentUnavailable",
            )
    try:
        payload = dumps(
            {
                "function": function,
                "kwargs": dict(kwargs),
                "snapshot": snapshot,
                "project_override": project_override,
                "containment": bool(containment),
                **({} if work is None else {"work_follows": True}),
            }
        )
    except Exception as error:
        raise WorkerProcessError(
            "this job cannot run in a worker process (its function and arguments must be picklable, "
            f"module-level objects): {type(error).__name__}: {error}",
            remote_type="JobNotTransferable",
        ) from error

    context = multiprocessing.get_context("spawn")
    # Allocated before any OS resource: nothing may be allocated between the
    # owning tree's construction and the teardown scope below.
    incoming = _IncomingMessage()
    receiver, sender = context.Pipe(duplex=False)
    try:
        # Allocated before any containment resource, so every refusal below
        # releases it with the result pipe; _cleanup_worker owns it later.
        cancel_receiver, cancel_sender = context.Pipe(duplex=False)
    except BaseException:
        _close_quietly(receiver)
        _close_quietly(sender)
        raise
    cancel_sent = False
    control_parent = control_child = None
    job = None
    tree: WorkerTree | None = None
    try:
        # Every resource allocated from here until the owning tree exists is
        # released on ANY failure (a refusal, a failed allocation, a failed
        # Process construction); from then on _cleanup_worker owns them.
        if containment:
            # A contained worker must be able to create its own children, so it
            # cannot be daemonic; the owned tree replaces the daemon guarantee.
            control_parent, control_child = context.Pipe(duplex=True)
            if os.name == "nt":
                # Fail before anything is spawned when the platform cannot
                # contain the tree at all: the caller then stays serial.
                try:
                    job = _create_kill_on_close_job()
                except OSError as error:
                    raise WorkerProcessError(
                        "parallel meshing needs a contained worker process tree, but "
                        f"the process-tree containment is unavailable: {error}",
                        remote_type="ContainmentUnavailable",
                    ) from error
            elif sys.platform not in ("linux", "darwin"):
                # Unsupported POSIX containment safely declines: only Linux and
                # macOS process groups (with their cleanup guardians) and the
                # Windows job object are claimed.
                raise WorkerProcessError(
                    "parallel meshing needs a contained worker process tree, but "
                    "process-tree containment is only supported on Linux, macOS and Windows",
                    remote_type="ContainmentUnavailable",
                )
        worker_arguments = (sender, cancel_receiver, payload, control_child)
        if worker_priority == "normal" or solver_import is not None:
            worker_arguments += (worker_priority,)
        if solver_import is not None:
            worker_arguments += ("light-axes",)
        process = context.Process(
            target=_worker_main,
            args=worker_arguments,
            name="anyfem-mesh" if containment else "anyfem-solve",
            daemon=not containment,
        )
        # Ownership exists before the start attempt: a start failure must not
        # leak the allocated job object or either control pipe end, so the tree
        # that owns them is constructed first and torn down on every path.
        tree = WorkerTree(process, job=job) if containment else None
    except BaseException:
        for handle in (control_parent, control_child, receiver, sender, cancel_receiver, cancel_sender):
            _close_quietly(handle)
        if job is not None and tree is None:
            # The raw job handle has no owner yet: release it here, directly
            # (no allocation that could fail the same way again).
            _close_job_handle_quietly(job)
        raise
    started = False
    partial_stream = False
    try:
        try:
            process.start()
        except OSError as error:
            if not containment:
                raise
            raise WorkerProcessError(
                "parallel meshing needs a contained worker process tree, but "
                f"the worker process could not be started: {error}",
                remote_type="ContainmentUnavailable",
            ) from error
        started = True
        sender.close()  # the worker owns its end; EOF here then means the worker is gone
        # Only the worker reads cancellations: with no reader left in this
        # process, a cancellation sent to a stopped worker fails at once
        # instead of waiting on anything.  (Known limit shared with the
        # result pipe's sender: on Windows a worker that dies before it
        # unpickles its pipe ends leaves the spawn-duplicated handles open
        # in this process; a handle, never a process or a hang.)
        cancel_receiver.close()
        if control_child is not None:
            control_child.close()
        if containment:
            if job is not None:
                # Strictly checked: a worker that is not inside the job object
                # before "go" would be uncontained.
                try:
                    _assign_process_to_job(job, process.pid)
                except OSError as error:
                    # A worker that already refused its job (e.g. a light-import
                    # refusal) and exited cannot be assigned: report what it sent.
                    refused = _queued_startup_refusal(control_parent)
                    if refused is not None:
                        raise refused from error
                    raise WorkerProcessError(
                        "parallel meshing needs a contained worker process tree, but "
                        f"the worker could not be assigned to it: {error}",
                        remote_type="ContainmentUnavailable",
                    ) from error
                # The tree now covers the worker itself; before this point a
                # predispatch refusal must stop the worker directly, never
                # trust the (still empty) job object as its retirement.
                tree.mark_assigned()
            if on_process is not None:
                # Ownership is registered before the handshake: a shutdown or
                # cancellation that lands during startup can already reach the
                # worker, which has no children before "go".
                on_process(process)
            ready = _await_startup(control_parent, token)
            if ready[0] == "refused" and type(ready[1]) is tuple and len(ready[1]) == 2:
                raise WorkerProcessError(
                    f"the contained worker could not load the job: {ready[1][1]}",
                    remote_type=str(ready[1][0]),
                )
            if ready[0] != "ready":
                raise WorkerProcessError(
                    f"the contained mesh worker refused to start: {ready[1]}",
                    remote_type="ContainmentUnavailable",
                )
            if os.name != "nt" and ready[1] is not None:
                # The worker reports the group it created by setsid; the tree
                # identity registered below is the one constructed above.
                tree.set_group(int(ready[1]))
            if on_tree is not None:
                # The full owned tree is registered before "go": nothing may
                # be dispatched unless the caller can already terminate it.
                on_tree(process, tree)
            if _is_cancelled(token):
                raise WorkerProcessError(
                    "the job was cancelled before the contained worker was dispatched",
                    remote_type="CancelledBeforeDispatch",
                )
            try:
                control_parent.send("go")
            except OSError as error:
                raise WorkerProcessError(
                    "the contained mesh worker could not be dispatched",
                    remote_type="ContainmentUnavailable",
                ) from error
        elif on_process is not None:
            on_process(process)

        if work is not None:
            _send_work(work, control_parent, receiver, tree, token)

        outcome: tuple | None = None
        connection_error = None
        while outcome is None:
            if _is_cancelled(token):
                # Contained read-only jobs retire their owned tree at once.
                if terminate_on_cancel:
                    raise WorkerProcessError(
                        "the contained computation was cancelled; retiring its owned process tree",
                        remote_type="CancelledByCaller",
                    )
                if not cancel_sent:
                    cancel_sent = True
                    _send_cancellation(cancel_sender)
            if incoming.buffer is not None and incoming.kind in ("result","encoded_result") and _is_cancelled(token):
                raise WorkerProcessError("cancelled during worker result transfer; nothing attached", remote_type="CancelledDuringTransfer")
            try:
                available = receiver.poll(_CONTAINED_POLL_SECONDS if containment else _POLL_SECONDS)
            except (EOFError, OSError) as error:
                connection_error=error
                break  # Windows may report pipe closure from poll, before recv.
            if available:
                try:
                    message = incoming.accept(receiver.recv_bytes(_PIPE_FRAME_BYTES))
                except EOFError:
                    break
                except OSError as error:
                    if str(error)=='bad message length':
                        raise WorkerProcessError('oversized worker transfer frame rejected by receive limit',remote_type='ResultTransferError') from error
                    connection_error=error
                    break
                if message is None:
                    continue
                if message[0] == "progress":
                    progress(_progress_value(message[1], message[2]))
                elif message[0] == "object":
                    progress(message[1])
                else:
                    outcome = message
            elif not process.is_alive():
                try:
                    if not receiver.poll(0):break
                except (EOFError, OSError):
                    break
    finally:
        # A partial stream publishes nothing; remember it for the error text,
        # then release the receive spool on every path.
        partial_stream = incoming.buffer is not None
        received_bytes = incoming.received
        incoming.close()
        cleanup_failures = _cleanup_worker(
            process, receiver, sender, tree, control_parent, control_child, started,
            cancel_sender=cancel_sender, cancel_receiver=cancel_receiver,
        )
        if cleanup_failures:
            # An exception is already propagating: keep its identity and add
            # the cleanup details to it (never mask the original failure).
            in_flight = sys.exc_info()[1]
            if in_flight is not None:
                _cleanup_note(in_flight, cleanup_failures)

    # Every failure raised from here on carries the cleanup verdict as
    # ``cleanup_failures`` (a caller may refuse a fallback on it), whichever
    # error is primary: a partial stream, a cancellation, a remote error.
    try:
        if outcome is None:
            if partial_stream:
                raise WorkerProcessError(
                    f"worker transfer ended before completion (serialized_bytes={incoming.size}, received={received_bytes}, exit_code={process.exitcode}, connection_error={connection_error}); nothing attached",
                    remote_type="ResultTransferError")
            error = WorkerProcessError(
                f"the worker process ended unexpectedly (exit code {process.exitcode}, connection_error={connection_error}); "
                "the application and the model are unaffected",
                remote_type="WorkerProcessExited",
            )
            if cleanup_failures:
                _cleanup_note(error, cleanup_failures)
            raise error
        if outcome[0] == "result":
            if _is_cancelled(token):
                raise WorkerProcessError("cancelled during worker result transfer; nothing attached", remote_type="CancelledDuringTransfer")
            if cleanup_failures:
                # Mandatory cleanup failed: the result exists but is not
                # published while its worker tree was not confirmed retired.
                raise WorkerProcessError(
                    "the worker process tree could not be retired, so the result is "
                    f"discarded: {'; '.join(cleanup_failures)}",
                    remote_type="WorkerCleanupFailed",
                )
            return outcome[1]
        if outcome[0] == "encoded_result":
            # A result that refuses pickle travelled as plain data.  The worker
            # tree is already confirmed retired (the cleanup above), so the
            # decode happens here in the waiting job thread, before the result
            # is returned and attached.  A decode failure is a structured
            # transfer failure; the completed solve is never retried.
            if cleanup_failures:
                raise WorkerProcessError(
                    "the worker process tree could not be retired, so the result is "
                    f"discarded: {'; '.join(cleanup_failures)}",
                    remote_type="WorkerCleanupFailed",
                )
            from .result_transport import decode_result

            if _is_cancelled(token):
                # Cancellation stays honoured while the completed result is being
                # prepared for attachment: a job cancelled at this boundary ends
                # cancelled, and its result is never attached.
                raise WorkerProcessError(
                    "the job was cancelled while its completed result was being "
                    "transferred, so the result is not attached",
                    remote_type="CancelledDuringTransfer",
                )
            progress("transferring the completed result")
            try:
                decoded = decode_result(outcome[1])
            except Exception as error:
                raise WorkerProcessError(
                    f"the result could not be transferred to the application: "
                    f"{type(error).__name__}: {error}",
                    remote_type="ResultTransferError",
                ) from error
            if _is_cancelled(token):
                raise WorkerProcessError(
                    "the job was cancelled while its completed result was being "
                    "transferred, so the result is not attached",
                    remote_type="CancelledDuringTransfer",
                )
            return decoded
        raise _remote_error(outcome, cleanup_failures)
    except WorkerProcessError as error:
        if cleanup_failures and not getattr(error, "cleanup_failures", None):
            _cleanup_note(error, cleanup_failures)
        raise


def _remote_error(outcome: tuple, cleanup_failures: list[str]) -> WorkerProcessError:
    """The ``WorkerProcessError`` of a worker's error envelope.

    ``("error", type, message, traceback[, diagnostic[, worker cleanup failures]])``:
    the optional sixth element is the worker's own unconfirmed retirement of ITS
    children; it is merged (prefixed "in the worker") with this side's verdict
    on the worker tree, so neither is lost.  Older shapes stay valid.
    """

    _, remote_type, message, remote_traceback, *rest = outcome
    error = WorkerProcessError(
        message,
        remote_type=remote_type,
        remote_traceback=remote_traceback,
        remote_diagnostic=rest[0] if rest else None,
    )
    remote = None
    if len(rest) > 1:
        # Present means a verdict: only a non-empty list of str reads as one;
        # any other value (None and [] included) still counts (fail closed).
        remote = rest[1]
        if not (isinstance(remote, list) and remote and all(type(item) is str for item in remote)):
            try:
                shown = repr(remote)[:400]
            except BaseException:  # noqa: BLE001 - e.g. an int beyond the str conversion limit
                shown = f"<{type(remote).__name__}, not representable>"
            remote = [f"unreadable worker cleanup verdict: {shown}"]
    merged = [f"in the worker: {item}" for item in (remote or ())] + list(cleanup_failures or ())
    if merged:
        _cleanup_note(error, merged)
    return error


def _is_cancelled(token: Any) -> bool:
    value = getattr(token, "is_cancelled", None)
    if value is None:
        value = getattr(token, "cancelled", False)
    return bool(value() if callable(value) else value)
