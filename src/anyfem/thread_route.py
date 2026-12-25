"""Thread route for structural preparation: plan in a free-threaded child process.

Three modes (``ANYFEM_THREAD_ROUTE`` or ``configure``):

* ``late`` (default): the ordinary planner starts at once in this process.  If it is still planning after
  ``ANYFEM_THREAD_LATE_START`` seconds (default 10), the child plans beside it; a plan of the child that is ready at one of
  the ordinary planner's cancellation checks is used, otherwise the ordinary plan, and the other planner is stopped.  Face counts cannot tell in advance which models gain from threads, the elapsed time can.  Only a plan of the
  child counts: its refusals and failures leave the decision to the ordinary planner.  See ``late_prepare``.
* ``on`` (``ANYFEM_THREAD_ROUTE=1`` or ``configure(enabled=True)``): the child plans from the start (next paragraph).
* ``off`` (``ANYFEM_THREAD_ROUTE=0`` or ``configure(enabled=False)``): the ordinary planner alone.

``on``: when eligible, the batch plan/apply of
``structural_preparation.prepare_structural_connectivity`` runs in a child interpreter on a free-threaded CPython
(``ANYGEOMETRY_PLANNING_THREADS=<n>`` is the only ANYgeometry interface used).  Every failure of the route ends in the
ordinary serial in-process path on the untouched geometry; a typed geometry refusal is reported as is and never retried.

Contract with the child (``_thread_child.py``): the document goes in as ``to_dict`` JSON (checksum verified by the child's
``from_dict``); the child runs the PLAN stage only and returns an atomic envelope (job id + body sha256) holding the encoded
plan packet of ``anygeometry.plan_adoption``.  The parent adopts the plan with ``adopt_intersection_plan`` (every check against
the parent's own model, operands, policy and job) and runs the ordinary ``apply_intersections`` with one policy built in the
parent, so the owner's preparation receipts are minted by the owner's own code in this process.  After the apply the
route checks the genuine proof (``has_current_intersection_preparation`` AND the edge-subcurve / face-preimage bindings);
a failure there cannot be rolled back soundly, so it raises ``AdoptedPreparationFailed`` and disables the route for the session.
Every refusal BEFORE the apply (adoption, packet, runtime, child) falls back to the serial path on the untouched geometry.  Guarantee: fresh owner application of a TRUSTED
child plan (same source digest, runtime lock, NumPy pin, GIL off, smoke digest); a self-consistent wrong plan is not detected.
Outcomes: ``ok`` / ``refusal`` / ``route_unavailable`` / ``cancelled``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from anygeometry.errors import GeometryError

from . import _batch_prepare, runtime_lock

__all__ = [
    "ChildOutcome",
    "configure",
    "locate_runtime",
    "check_health",
    "late_prepare",
    "route_enabled",
    "route_mode",
    "try_prepare",
]

LOG = logging.getLogger("anyfem.thread_route")
EXPECT_NUMPY = "2.4.6"
EXPECT_CACHE_TAG = "cpython-314"  # CPython 3.14 (the free-threaded build reports the same tag; Py_GIL_DISABLED is checked separately)
EXPECT_VERSION_PREFIX = "3.14."
ENV_ENABLE = "ANYFEM_THREAD_ROUTE"
ENV_RUNTIME = "ANYGEOMETRY_THREAD_RUNTIME"
ENV_THREADS = "ANYFEM_THREAD_COUNT"
ENV_MIN_FACES = "ANYFEM_THREAD_MIN_FACES"
ENV_APP_DIR = "ANYFEM_APP_DIR"
ENV_LATE_START = "ANYFEM_THREAD_LATE_START"
DEFAULT_MIN_FACES = 40
DEFAULT_LATE_START = 10.0
LATE_THREADS = 4  # measured on a 16-core PC: 8 threads use half as much CPU again and are no faster over the whole step
LATE_THREAD_NAME = "anyfem-late-start"
LATE_SWITCH_SECONDS = 2e-4  # interpreter switch interval while two planners run; see _short_switches
LATE_CLOSE_SECONDS = 30.0  # normally a fraction of a second: the child is polled every 0.02 s
BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
CREATE_NO_WINDOW = 0x08000000
OK, REFUSAL, UNAVAILABLE, CANCELLED = "ok", "refusal", "route_unavailable", "cancelled"
HERE = Path(__file__).resolve().parent
CHILD_MAIN = HERE / "_thread_child.py"
CHILD_SOURCES = (HERE / "_batch_prepare.py", HERE / "_thread_child.py")

_override: dict = {}
_session: dict = {"disabled": ""}  # reason, once the route has been switched off for the rest of the session
last_adoption: dict = {}
_health_cache: dict = {}
_ci_smoke_allowed = False  # module state, deliberately NOT in _override (configure(reset=True) must not clear it) and NOT read from the environment


def allow_ci_smoke_bundle(allowed: bool = True) -> None:
    """In-process opt-in used only by the CI bundle smoke tests: accept a runtime built with an unpinned interpreter payload.
    Never set by the application, a setting, an environment variable or a lock file."""
    global _ci_smoke_allowed
    _ci_smoke_allowed = bool(allowed)
_digest_cache: dict = {}
last_outcome: Optional["ChildOutcome"] = None
_INJECT: dict = {}  # tests only: extra keyword arguments merged into every try_prepare call


class AdoptedPreparationFailed(GeometryError):
    """The parent's own apply of an adopted plan did not leave the genuine owner proof (should never happen)."""


class RoutedRefusal(GeometryError):
    """A child refusal; carries the owner's structured diagnostic so ``to_diagnostic()`` chains keep their evidence."""

    diagnostic: Optional[dict] = None

    def to_diagnostic(self):
        return dict(self.diagnostic or {})


def _refusal_error(base, body: dict) -> GeometryError:
    name = str(body.get("diagnostic_type") or body.get("type") or "GeometryError")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):  # untrusted text: a class name must be a plain identifier (type() raises on NUL)
        name = "GeometryError"
    kind = type(name, (RoutedRefusal, base), {})  # same class name as the owner's exception in cause records
    error = kind(str(body["message"]))
    if isinstance(body.get("diagnostic"), dict):
        error.diagnostic = body["diagnostic"]
    else:
        error.to_diagnostic = None  # type: ignore[assignment]  # no evidence was sent: do not pretend to have any
    return error


@dataclass
class ChildOutcome:
    status: str
    reason: str = ""
    body: Optional[dict] = None
    timings: dict = field(default_factory=dict)
    pid: Optional[int] = None
    exit_code: Optional[int] = None
    job_id: str = ""
    temp_dir: str = ""
    temp_removed: bool = False
    stderr_tail: str = ""
    sizes: dict = field(default_factory=dict)


def configure(*, enabled: Optional[bool] = None, threads: Optional[int] = None, min_faces: Optional[int] = None,
              runtime: Optional[str] = None, verify_apply: Optional[bool] = None, late_start: Optional[float] = None,
              reset: bool = False) -> None:
    """Programmatic setting (an application checkbox would call this); ``reset=True`` drops all overrides."""
    if reset:
        _override.clear()
        _session["disabled"] = ""
    for key, value in (("enabled", enabled), ("threads", threads), ("min_faces", min_faces), ("runtime", runtime),
                       ("verify_apply", verify_apply), ("late_start", late_start)):
        if value is not None:
            _override[key] = value


def route_mode() -> str:
    """``on`` (child from the start), ``late`` (child beside a long ordinary planner; the default) or ``off``."""
    if "enabled" in _override:
        return "on" if _override["enabled"] else "off"
    value = os.environ.get(ENV_ENABLE, "").strip().lower()
    return "on" if value in ("1", "on", "true", "yes") else "late" if value in ("", "late") else "off"


def route_enabled() -> bool:
    return route_mode() == "on"


def late_start_seconds() -> float:
    try:
        value = float(_override.get("late_start", os.environ.get(ENV_LATE_START, DEFAULT_LATE_START)))
    except (TypeError, ValueError):
        return DEFAULT_LATE_START
    return value if math.isfinite(value) and value >= 0. else DEFAULT_LATE_START


def _late_threads() -> int:
    """An explicit thread count, else a quarter of the processors, at most four; 0 when that is a single thread, which is
    slower than the ordinary planner."""
    if "threads" in _override or os.environ.get(ENV_THREADS):
        return thread_count()
    count = min(LATE_THREADS, (os.cpu_count() or 0) // 4)
    return count if count >= 2 else 0


def _min_faces() -> int:
    if "min_faces" in _override:
        return int(_override["min_faces"])
    try:
        return int(os.environ.get(ENV_MIN_FACES, DEFAULT_MIN_FACES))
    except ValueError:
        return DEFAULT_MIN_FACES


def thread_count() -> int:
    value = _override.get("threads", os.environ.get(ENV_THREADS))
    try:
        if value is not None:
            return max(1, min(8, int(value)))
    except ValueError:
        pass
    return max(1, min(8, (os.cpu_count() or 4) // 4))


def _app_dir() -> Path:
    if os.environ.get(ENV_APP_DIR):
        return Path(os.environ[ENV_APP_DIR])
    return HERE.parent.parent  # <app>\src\anyfem -> <app>


def _runtime_root(python: Path) -> Path:
    """Folder holding ``runtime.lock.json``: the runtime root for both ``<root>/python.exe`` and ``<root>/Scripts/python.exe``."""
    return python.parent.parent if python.parent.name.lower() in ("scripts", "bin") else python.parent  # Windows names are case-insensitive


def _runtime_python(root: Path) -> Optional[Path]:
    for candidate in (root / "python.exe", root / "Scripts" / "python.exe", root / "bin" / "python"):
        if candidate.is_file():
            return candidate
    return None


def locate_runtime() -> Optional[Path]:
    """Override, then ``<app>\\runtime-314t``.  Never PATH.  Returns the interpreter, or None."""
    override = _override.get("runtime") or os.environ.get(ENV_RUNTIME)
    if override:
        return _runtime_python(Path(override))
    return _runtime_python(_app_dir() / "runtime-314t")


def _parent_source_digest() -> str:
    key = "digest"
    if key not in _digest_cache:
        import anygeometry
        _digest_cache[key] = _batch_prepare.source_digest(Path(anygeometry.__file__).resolve().parent, CHILD_SOURCES)
    return _digest_cache[key]


def _src_paths() -> list:
    import anygeometry
    return [str(Path(anygeometry.__file__).resolve().parent.parent)]


# --------------------------------------------------------------------------------------------- process plumbing

class _KillOnCloseJob:
    """Windows job object with KILL_ON_JOB_CLOSE: the child (and descendants) die when the parent dies."""

    def __init__(self) -> None:
        self.handle = None
        if os.name != "nt":
            return
        import ctypes
        from ctypes import wintypes as W

        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.CreateJobObjectW.restype = W.HANDLE
        k.CreateJobObjectW.argtypes = [ctypes.c_void_p, W.LPCWSTR]
        k.SetInformationJobObject.argtypes = [W.HANDLE, ctypes.c_int, ctypes.c_void_p, W.DWORD]
        k.AssignProcessToJobObject.argtypes = [W.HANDLE, W.HANDLE]
        k.OpenProcess.restype = W.HANDLE
        k.OpenProcess.argtypes = [W.DWORD, W.BOOL, W.DWORD]
        k.CloseHandle.argtypes = [W.HANDLE]
        k.TerminateJobObject.argtypes = [W.HANDLE, W.UINT]
        self.k, self.W = k, W

        class BASIC(ctypes.Structure):
            _fields_ = [("a", ctypes.c_int64), ("b", ctypes.c_int64), ("flags", W.DWORD), ("minws", ctypes.c_size_t),
                        ("maxws", ctypes.c_size_t), ("aff", ctypes.c_size_t), ("pc", W.DWORD), ("sc", ctypes.c_int),
                        ("sid", W.DWORD)]

        class IO(ctypes.Structure):
            _fields_ = [("v", ctypes.c_uint64 * 6)]

        class EXT(ctypes.Structure):
            _fields_ = [("basic", BASIC), ("io", IO), ("pm", ctypes.c_size_t), ("jm", ctypes.c_size_t),
                        ("ppm", ctypes.c_size_t), ("jpm", ctypes.c_size_t)]

        handle = k.CreateJobObjectW(None, None)
        if not handle:
            return
        info = EXT()
        info.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not k.SetInformationJobObject(handle, 9, ctypes.byref(info), ctypes.sizeof(info)):
            k.CloseHandle(handle)
            return
        self.handle = handle

    def assign(self, pid: int) -> bool:
        if not self.handle:
            return False
        process = self.k.OpenProcess(0x0101, False, pid)  # SET_QUOTA | TERMINATE
        if not process:
            return False
        try:
            return bool(self.k.AssignProcessToJobObject(self.handle, process))
        finally:
            self.k.CloseHandle(process)

    def close(self) -> None:
        if self.handle:
            self.k.TerminateJobObject(self.handle, 1)
            self.k.CloseHandle(self.handle)
            self.handle = None


FOLDER_PREFIX = "anyfem-thread-"
STALE_SECONDS = 24 * 3600


def _sweep_stale(temp_root: Optional[str]) -> None:
    """Remove job folders an abruptly killed parent could not clean (older than a day, our prefix only)."""
    try:
        base = Path(temp_root or tempfile.gettempdir())
        now = time.time()
        for entry in base.iterdir():
            if entry.name.startswith(FOLDER_PREFIX) and entry.is_dir() and now - entry.stat().st_mtime > STALE_SECONDS:
                shutil.rmtree(entry, ignore_errors=True)
    except OSError:
        pass


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _remove_tree(folder: Path) -> bool:
    for _ in range(20):
        shutil.rmtree(folder, ignore_errors=True)
        if not folder.exists():
            return True
        time.sleep(0.1)
    return not folder.exists()


def _child_env(folder: Path, threads: int) -> dict:
    keys = ("SYSTEMROOT", "WINDIR", "COMSPEC", "USERPROFILE", "HOMEDRIVE", "HOMEPATH", "HOME", "LANG")
    keep = {k: v for k, v in os.environ.items() if k.upper() in keys}
    keep.update(TMP=str(folder / "tmp"), TEMP=str(folder / "tmp"), TMPDIR=str(folder / "tmp"),
                PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", ANYGEOMETRY_PLANNING_THREADS=str(threads),
                OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return keep  # no PATH, no PYTHONPATH, no other ANYGEOMETRY_* from the parent


def _planning_env(seam_policy=None) -> dict:
    """The parent's planning-configuration variables (exactly the two ``resolved_route`` reads), for the PLAN child only.

    The child environment drops every other ANYGEOMETRY_* variable, so without this a parent running ring_split would
    always be refused ("planning configuration differs").  Never given to the health child: its smoke digest is frozen
    for the default configuration.  The comparison in ``_check_runtime`` stays as the fail-closed guard."""
    from anygeometry.batch_intersections import PLANNING_MODE_ENVIRONMENT, SEAM_POLICY_ENVIRONMENT
    names = (PLANNING_MODE_ENVIRONMENT,) if seam_policy is not None else (PLANNING_MODE_ENVIRONMENT, SEAM_POLICY_ENVIRONMENT)
    # A per-model seam policy travels in the job and wins over the process variable, which then is not forwarded.
    return {k: os.environ[k] for k in names if k in os.environ}


def _stop(process: subprocess.Popen, job: _KillOnCloseJob) -> None:
    """Kill only our own child: the Popen handle pins the PID against reuse; the job object takes descendants."""
    try:
        process.kill()
    except OSError:
        pass
    job.close()
    try:
        process.wait(30)
    except subprocess.TimeoutExpired:
        pass


def run_child(python: Path, job: dict, document: Optional[bytes], *, threads: int, timeout: float,
              cancellation_check: Optional[Callable[[str], None]] = None,
              progress_cb: Optional[Callable[[dict], None]] = None, temp_root: Optional[str] = None,
              child_main: Optional[Path] = None, python_args: tuple = (), extra_env: Optional[dict] = None,
              poll_seconds: float = 0.02) -> ChildOutcome:
    """Run one child job and classify it.  The child is dead and the temp folder removed when this returns."""
    t_start = time.perf_counter()
    outcome = ChildOutcome(status=UNAVAILABLE)
    folder: Optional[Path] = None
    process: Optional[subprocess.Popen] = None
    job_object = _KillOnCloseJob()
    try:
        _sweep_stale(temp_root)
        try:
            folder = Path(tempfile.mkdtemp(prefix=FOLDER_PREFIX, dir=temp_root))
            outcome.temp_dir = str(folder)
            (folder / "tmp").mkdir()
            job_id = uuid.uuid4().hex
            outcome.job_id = job_id
            spec = dict(job, job_id=job_id, threads=threads, expect_numpy=EXPECT_NUMPY, src_paths=_src_paths(),
                        document=None, parent_pid=os.getpid())
            if document is not None:
                _atomic_write(folder / "document.json", document)
                spec["document"] = "document.json"
                outcome.sizes["document_bytes"] = len(document)
            _atomic_write(folder / "job.json", json.dumps(spec).encode("utf-8"))
            with open(folder / "stdout.txt", "wb") as out, open(folder / "stderr.txt", "wb") as err:
                flags = (BELOW_NORMAL_PRIORITY_CLASS | CREATE_NO_WINDOW) if os.name == "nt" else 0
                process = subprocess.Popen(
                    [str(python), "-I", "-B", *python_args, str(child_main or CHILD_MAIN), str(folder)],
                    stdin=subprocess.DEVNULL, stdout=out, stderr=err, cwd=str(folder), close_fds=True,
                    env={**_child_env(folder, threads), **(extra_env or {})}, creationflags=flags,
                    preexec_fn=(lambda: os.nice(10)) if os.name != "nt" else None)
        except OSError as exc:  # missing/unstartable interpreter, disk full on the temp folder, ...
            outcome.reason = "cannot start child: %r" % (exc,)
            return outcome
        outcome.pid = process.pid
        if os.name == "nt" and not job_object.assign(process.pid):
            # Without kill-on-close containment the child could outlive a dying parent: fail closed.
            _stop(process, job_object)
            outcome.exit_code = process.poll()
            outcome.reason = "child could not be placed in a kill-on-close job object"
            return outcome
        t_spawned = time.perf_counter()
        deadline = t_spawned + timeout
        state = dict(offset=0, pending="")
        progress_path = folder / "progress.jsonl"

        def drain() -> None:
            if not progress_path.exists():
                return
            with open(progress_path, "rb") as handle:
                handle.seek(state["offset"])
                chunk = handle.read()
            state["offset"] += len(chunk)
            *lines, state["pending"] = (state["pending"] + chunk.decode("utf-8", "replace")).split("\n")
            for line in lines:
                try:
                    event = json.loads(line)
                except (ValueError, RecursionError):
                    continue
                if not isinstance(event, dict):  # progress events are objects; anything else is noise, never handed to the callback
                    continue
                if progress_cb is not None:
                    progress_cb(event)

        forced = None
        try:
            while True:
                try:
                    drain()
                except OSError as exc:  # progress file unreadable: the route is unavailable, not cancelled
                    forced = "progress file unreadable: %r" % (exc,)
                    break
                if cancellation_check is not None:
                    cancellation_check("structural intersection batch")  # raises the caller's cancellation
                code = process.poll()
                if code is not None:
                    break
                if time.perf_counter() > deadline:
                    forced = "timeout after %.1f s" % timeout
                    break
                time.sleep(poll_seconds)
        except BaseException:
            _stop(process, job_object)
            outcome.status = CANCELLED
            raise
        if forced:
            _stop(process, job_object)
            outcome.exit_code = process.poll()
            outcome.reason = forced
            return outcome
        try:
            drain()
        except OSError:
            pass  # the result envelope is authoritative; progress is advisory
        outcome.exit_code = process.returncode
        outcome.timings["child_wall_s"] = time.perf_counter() - t_spawned
        result_path = folder / "result.json"
        if not result_path.is_file():
            outcome.reason = "child exited with code %s and no result" % process.returncode
            try:
                outcome.stderr_tail = (folder / "stderr.txt").read_text("utf-8", "replace")[-1500:]
            except OSError:
                pass
            return outcome
        try:
            raw = result_path.read_bytes()
            outcome.sizes["result_bytes"] = len(raw)
            envelope = json.loads(raw)
            body = envelope["body"]
            body_bytes = json.dumps(body, sort_keys=True, separators=(",", ":"), default=repr).encode("utf-8")
            if envelope.get("format") != 1 or envelope.get("job_id") != job_id:
                raise ValueError("result envelope does not belong to this job")
            if envelope.get("body_sha256") != hashlib.sha256(body_bytes).hexdigest():
                raise ValueError("result checksum mismatch")
            status = envelope["status"]
            if not isinstance(body, dict):
                raise ValueError("result body is not an object")
        except (ValueError, KeyError, TypeError, AttributeError, OSError, RecursionError) as exc:
            outcome.reason = "malformed result: %s" % exc
            return outcome
        if process.returncode != 0:
            outcome.reason = "child exit code %s despite a result" % process.returncode
            return outcome
        outcome.body = body
        if status == "ok":
            outcome.status = OK
        elif status == "refusal":
            if (body.get("phase") not in (1, 2) or not isinstance(body.get("type"), str)
                    or not isinstance(body.get("message"), str) or not body["message"]):
                outcome.reason = "malformed refusal body"
                return outcome
            outcome.status, outcome.reason = REFUSAL, "%s: %s" % (body["type"], body["message"])
        else:
            outcome.status, outcome.reason = UNAVAILABLE, str(body.get("reason", status))
        return outcome
    finally:
        if process is not None and process.poll() is None:
            _stop(process, job_object)
        job_object.close()
        if folder is not None:
            outcome.temp_removed = _remove_tree(folder)
        outcome.timings["total_s"] = time.perf_counter() - t_start


# ------------------------------------------------------------------------------------------------ health check

def _read_lock(path: Path) -> Optional[bytes]:
    """ONE read of a lock file per health check: its bytes decide the policy, the pins and the cache identity.  None = absent."""
    return path.read_bytes() if path.is_file() else None


def _declares_schema(raw: Optional[bytes]) -> bool:
    if raw is None:
        return False
    try:
        data = runtime_lock.decode_lock_json(raw)
    except runtime_lock.LockError:
        return False  # the lenient check then refuses it (same decoder)
    return isinstance(data, dict) and "schema_version" in data


def _check_lock(raw: Optional[bytes]):
    """Lenient check of the bytes of a ``runtime.lock.json`` (developer runtimes, explicit lock paths); strict JSON (no duplicate
    keys).  Returns (reason, pinned interpreter build or None).  Operates on a snapshot: it never reads the file."""
    if raw is None:
        return "", None
    try:
        data = runtime_lock.decode_lock_json(raw)
        if not isinstance(data, dict):
            raise runtime_lock.LockError("not an object")
    except runtime_lock.LockError as exc:
        return "runtime.lock.json is malformed: %s" % exc, None
    if "numpy" in data and data["numpy"] != EXPECT_NUMPY:
        return "runtime.lock.json pins NumPy %s, expected %s" % (data["numpy"], EXPECT_NUMPY), None
    if "source_digest" in data and data["source_digest"] != _parent_source_digest():
        return "runtime.lock.json source digest differs from this application's", None
    return "", data.get("python_version_full")


def check_health(python: Path, *, timeout: float = 120.0, lock_path: Optional[Path] = None,
                 cancellation_check: Optional[Callable[[str], None]] = None, **injection) -> ChildOutcome:
    """Selftest child: GIL off after imports, NumPy pin, source digest, frozen smoke.  Cached by interpreter + lock + sources."""
    try:
        root = _runtime_root(Path(python))
        if not _ci_smoke_allowed and any(os.path.lexists(folder / runtime_lock.CI_SMOKE_MARKER) for folder in (root, Path(python).parent, Path(python).resolve().parent)):  # whatever the lock policy or folder name: never a shipped runtime
            return ChildOutcome(status=UNAVAILABLE, reason="runtime is a CI smoke bundle (interpreter payload not pinned); it is not a shipped runtime")
        root_bytes = _read_lock(root / runtime_lock.LOCK_NAME)  # one snapshot per lock file, used for everything below
        explicit_bytes = _read_lock(Path(lock_path)) if lock_path else None
        # The shipped runtime (<app>/runtime-314t) and any runtime whose lock declares a schema get the FULL check: strict lock,
        # NumPy pin, application source digest and a digest over every file of the runtime folder (no changed, missing or extra file,
        # e.g. no planted bytecode).  Only a hand-made developer runtime (override, no schema) keeps the lenient legacy check.
        full = _same_file(root, _app_dir() / "runtime-314t") or _declares_schema(root_bytes)
        pins = []  # interpreter builds pinned by every lock consulted; ALL must equal what the child reports
        # Lenient checks: the lock of a developer runtime, and an explicit lock path (which adds to the full check, never replaces it).
        lenient = ([root_bytes] if not full else []) + ([explicit_bytes] if lock_path else [])
        for snapshot in lenient:  # a developer runtime's own lock, and an explicit lock (which adds to the full check, never replaces it)
            problem, pinned = _check_lock(snapshot)
            if problem:
                return ChildOutcome(status=UNAVAILABLE, reason=problem)
            pins.append(pinned)
        lock_hash = "|".join(hashlib.sha256(b).hexdigest() if b is not None else "-" for b in (root_bytes, explicit_bytes))
        stat = Path(python).stat()
    except OSError as exc:  # unreadable lock, interpreter removed after discovery
        return ChildOutcome(status=UNAVAILABLE, reason="runtime cannot be inspected: %r" % (exc,))
    key = (str(python), full, timeout, stat.st_mtime_ns, stat.st_size, lock_hash, _parent_source_digest(), _batch_prepare.SMOKE_DIGEST,
           EXPECT_NUMPY, _ci_smoke_allowed, tuple(sorted((k, repr(v)) for k, v in injection.items())))
    cached = _health_cache.get(key)
    if cached is not None:
        return cached
    if full:  # checked once per process and key (a bundle changed on disk during a session is noticed at the next start)
        problem, built = runtime_lock.check_installed_lock(root, expect_numpy=EXPECT_NUMPY,
                                                           expect_source_digest=_parent_source_digest(), lock_bytes=root_bytes,
                                                           allow_ci_smoke=_ci_smoke_allowed)
        if problem:
            outcome = ChildOutcome(status=UNAVAILABLE, reason=problem)
            _health_cache[key] = outcome
            return outcome
        pins.append(built.python_version_full)
    job = dict(kind="selftest", source_digest=_parent_source_digest(), smoke_digest=_batch_prepare.SMOKE_DIGEST)
    outcome = run_child(python, job, None, threads=1, timeout=timeout, cancellation_check=cancellation_check, **injection)
    if outcome.status == OK and _identity_of(outcome.body) is None:  # the per-job interpreter comparison needs a well-formed identity
        outcome.status, outcome.reason = UNAVAILABLE, "child health report is malformed"
    if outcome.status == OK:  # no lock is read again here: the pins were collected from the data that was validated
        health = (outcome.body or {}).get("health")
        reported = health.get("version_full") if isinstance(health, dict) else None
        if any(pinned is not None and pinned != reported for pinned in pins):
            outcome.status, outcome.reason = UNAVAILABLE, "runtime.lock.json pins a different interpreter build"
    if outcome.status == OK and (outcome.body or {}).get("smoke") != _batch_prepare.SMOKE_DIGEST:
        outcome.status, outcome.reason = UNAVAILABLE, "smoke digest mismatch"
    if outcome.status in (OK, UNAVAILABLE):
        _health_cache[key] = outcome
    return outcome


# ------------------------------------------------------------------------------------------------ the hook

def _adoption_api():
    """The owner's plan adoption module, or None when this ANYgeometry does not offer it."""
    try:
        from anygeometry import plan_adoption
    except ImportError:
        return None
    if not all(hasattr(plan_adoption, name) for name in ("adopt_intersection_plan", "PlanAdoptionRefused")):
        return None
    return plan_adoption


def _unavailable(reason: str, outcome: Optional[ChildOutcome] = None) -> None:
    global last_outcome
    last_outcome = outcome or ChildOutcome(status=UNAVAILABLE, reason=reason)
    last_outcome.status, last_outcome.reason = UNAVAILABLE, reason
    LOG.warning("thread route unavailable, running serially in-process: %s", reason)
    return None


def disable_for_session(reason: str) -> None:
    _session["disabled"] = reason
    LOG.error("thread route disabled for this session: %s", reason)


def binding_fingerprint(geometry) -> str:
    """sha256 over the owner's authenticated bindings of the CURRENT preparation (edge-subcurve ancestry and face
    preimages), without ids that differ per run.  Raises GeometryError when the geometry carries no usable proof."""
    import anygeometry
    edges = anygeometry.query_prepared_edge_subcurve_preimages(geometry)
    faces = anygeometry.query_prepared_face_preimages(geometry)

    def rows(records):
        return tuple((row.edge_id, row.ancestor.definition.edge_id, tuple(row.interval)) for row in records)

    material = repr((rows(edges.records), rows(edges.alias_records), tuple(edges.unavailable_edge_ids),
                     tuple(edges.coverage), tuple(faces.face_descendants), tuple(faces.coverage)))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _genuine_proof(geometry) -> str:
    """Empty string when the geometry carries the owner's proof AND usable bindings; otherwise the reason."""
    import anygeometry
    if not anygeometry.has_current_intersection_preparation(geometry):
        return "no current owner preparation proof after the apply"
    try:
        binding_fingerprint(geometry)
    except GeometryError as exc:
        return "owner bindings unusable after the apply: %s" % exc
    return ""


def _declined_before_spawn(adoption, geometry, operands, seam_policy=None) -> str:
    """Owner-side refusals that depend only on the parent's model and operands (journaled, epoch, existing-material or
    bounded routes): the owner adopt call decides them before it looks at the packet, so an empty probe packet is enough
    and no child is wasted on a plan that could never be adopted."""
    try:
        adoption.adopt_intersection_plan(geometry, b"", policy=_batch_prepare.make_policy(None, seam_policy), operands=operands,
                                         job_id="probe", expected_source_checksum="0" * 64)
    except adoption.PlanAdoptionRefused as exc:
        reason = getattr(exc, "reason", "")
        if reason in ("journaled_model", "epoch_model", "registry_route"):
            return reason
    except GeometryError:
        pass
    return ""


def _same_file(first, second) -> bool:
    try:
        return os.path.normcase(str(Path(first).resolve())) == os.path.normcase(str(Path(second).resolve()))
    except (OSError, TypeError, ValueError):
        return False


def _identity_of(health_body: Optional[dict]) -> Optional[dict]:
    """Interpreter identity the health check measured for this runtime (full ``sys.version`` incl. build/compiler)."""
    health = (health_body or {}).get("health")
    if not isinstance(health, dict):
        return None
    keys = ("version_full", "cache_tag", "executable")
    return {key: health.get(key) for key in keys} if all(isinstance(health.get(key), str) for key in keys) else None


def _check_runtime(body: dict, python: Optional[Path] = None, route: Optional[list] = None,
                   identity: Optional[dict] = None) -> str:
    """Per-job wrong-runtime exclusion for EVERY planning answer (plan or refusal): GIL off, NumPy pin, free-threaded
    build, interpreter identity, and a digest over the anygeometry files the child actually loaded.  Returns a reason or ""."""
    import anygeometry
    health = body.get("health")
    if not isinstance(health, dict) or health.get("gil_enabled") is not False:
        return "child did not report a GIL-disabled runtime"
    if health.get("numpy") != EXPECT_NUMPY:
        return "child NumPy %s != %s" % (health.get("numpy"), EXPECT_NUMPY)
    if health.get("gil_disabled_build") is not True:
        return "child is not a free-threaded build"
    version, tag, executable = health.get("version"), health.get("cache_tag"), health.get("executable")
    if (not isinstance(version, str) or not version.startswith(EXPECT_VERSION_PREFIX) or tag != EXPECT_CACHE_TAG
            or not isinstance(executable, str) or (python is not None and not _same_file(executable, python))):
        return "unexpected interpreter identity (version %r, cache tag %r, executable %r)" % (version, tag, executable)
    if identity is not None and {key: health.get(key) for key in identity} != identity:
        return "unexpected interpreter identity: not the build that passed the health check"
    if body.get("gil_final") is not False:
        return "the GIL was enabled (or not reported) after planning"
    if route is not None and body.get("route") != route:
        return "planning configuration differs from this application's (child %r, parent %r)" % (body.get("route"), route)
    modules = body.get("modules")
    if (not isinstance(modules, list) or not modules or not all(isinstance(name, str) for name in modules)):
        return "child reported no loaded-module list"
    try:
        digest = _batch_prepare.files_digest(Path(anygeometry.__file__).resolve().parent, modules)
    except (OSError, ValueError) as exc:
        return "loaded-module digest could not be recomputed: %s" % exc
    if digest != body.get("loaded_digest"):
        return "child loaded different anygeometry code than this application"
    return ""


def _check_plan_body(body: dict, python: Optional[Path] = None, route: Optional[list] = None,
                     identity: Optional[dict] = None) -> tuple:
    """Validate the child's ok body.  Returns (packet bytes, "") or (None, reason)."""
    import base64
    import binascii
    problem = _check_runtime(body, python, route, identity)
    if problem:
        return None, problem
    try:
        packet = base64.b64decode(str(body["packet"]), validate=True)
    except (KeyError, binascii.Error, ValueError):
        return None, "child packet is not valid base64"
    if hashlib.sha256(packet).hexdigest() != body.get("packet_sha256"):
        return None, "child packet checksum mismatch"
    return packet, ""


def _planning_timeout(geometry) -> float:
    """Allow for exact curved-trim proofs without delaying planar fallback."""
    from anygeometry.surfaces import Plane

    faces = len(geometry.faces)
    baseline = max(120.0, 3.0 * faces)
    # A curved support can require proofs against every neighbouring face.
    # The serial reference took about 7.2 s/face on the 91-face T3 closure.
    # Allow roughly twice that rate for a single free-threaded worker.
    if any(face.surface is not None and not isinstance(face.surface, Plane)
           for face in geometry.faces.values()):
        return max(baseline, min(1800.0, 16.0 * faces))
    return baseline


def try_prepare(geometry, operands, *, cancellation_check: Optional[Callable[[str], None]] = None, seam_policy=None,
                **injection):
    """Run plan in the child, adopt + apply in this process.  Returns the applied ``BatchState`` or None (serial path).

    ``injection`` is for tests only (``temp_root``, ``child_main``, ``python_args``, ``extra_env``, ``timeout``, ``python``).
    Contract: nobody else edits the geometry while the call runs (as for the serial path); a change that is noticed
    (stale checksum or revision) never lets a child answer win - the ordinary serial path runs with the caller's operands,
    exactly as it would without the route.
    """
    global last_outcome, last_adoption
    if not route_enabled():
        return None
    if _session["disabled"]:
        return None
    injection = {**_INJECT, **injection}
    from ._preparation_context import _preparation_evidence
    if _preparation_evidence.get():
        return None  # an evidence collector needs the live plan object of this process
    faces = len(geometry.faces)
    if faces < _min_faces():
        return None
    if os.name != "nt":  # job-object containment and the parent watchdog exist for Windows only (x64 first)
        return _unavailable("the thread route supports Windows only for now; running serially")
    adoption = _adoption_api()
    if adoption is None:
        return _unavailable("this ANYgeometry offers no verified plan adoption API; running serially")
    try:
        parent_route = (_batch_prepare.resolved_route() if seam_policy is None
                        else _batch_prepare.resolved_route(seam_policy))
    except GeometryError as exc:  # the serial path reports the invalid planning configuration itself
        return _unavailable("planning configuration is invalid in this process: %s" % exc)
    declined = _declined_before_spawn(adoption, geometry, operands, seam_policy)
    if declined:
        return _unavailable("plan adoption declines this model before any child is spawned (%s)" % declined)
    python = injection.pop("python", None) or locate_runtime()
    if python is None:
        return _unavailable("runtime missing (set %s or install runtime-314t beside the application)" % ENV_RUNTIME)
    timeout = injection.pop("timeout") if "timeout" in injection else _planning_timeout(geometry)
    health_kwargs = {k: v for k, v in injection.items() if k in ("temp_root", "python_args_health", "extra_env", "lock_path")}
    if "python_args_health" in health_kwargs:
        health_kwargs["python_args"] = health_kwargs.pop("python_args_health")
    if "child_main_health" in injection:
        health_kwargs["child_main"] = injection["child_main_health"]
    try:
        health = check_health(python, cancellation_check=cancellation_check, **health_kwargs)
    except OSError as exc:  # e.g. an unreadable source file while computing the source digest
        return _unavailable("health check could not read the runtime or sources: %r" % (exc,))
    if health.status != OK:
        return _unavailable("health check failed: %s" % (health.reason or health.status), health)
    from anygeometry.errors import GeometryError as _GeometryError
    from anygeometry.serialization import to_dict
    verify = bool(_override.get("verify_apply"))
    try:
        source = to_dict(geometry)
        expected_checksum = str(source["checksum"]["value"])
        document = json.dumps(source, sort_keys=True, separators=(",", ":")).encode("utf-8")
        job = dict(kind="plan", operands=[[h.kind, h.id] for h in operands], source_digest=_parent_source_digest(),
                   verify_apply=verify, **({} if seam_policy is None else {"seam_policy": seam_policy}))
    except (_GeometryError, TypeError, ValueError, OSError) as exc:
        return _unavailable("document cannot be serialised: %s" % exc)
    run_kwargs = {k: v for k, v in injection.items() if k not in ("python_args_health", "lock_path", "child_main_health")}
    run_kwargs["extra_env"] = {**_planning_env(seam_policy), **(run_kwargs.get("extra_env") or {})}
    outcome = run_child(python, job, document, threads=thread_count(), timeout=timeout,
                        cancellation_check=cancellation_check, **run_kwargs)
    last_outcome = outcome
    last_adoption = {}
    if outcome.status == REFUSAL:
        problem = _check_runtime(outcome.body or {}, python, parent_route, _identity_of(health.body))
        if problem:  # a planning answer from a runtime we do not trust is not final either
            return _unavailable("invalid child refusal: %s" % problem, outcome)
        # A refusal is final only for the geometry it was computed on: if the parent changed meanwhile, the serial
        # path decides on the current geometry instead of the child's stale answer.
        try:
            unchanged = to_dict(geometry)["checksum"]["value"] == expected_checksum
        except (_GeometryError, TypeError, ValueError, OSError):
            unchanged = False
        if not unchanged:
            return _unavailable("stale child refusal: the geometry changed while the child ran", outcome)
        raise _refusal_error(_GeometryError, outcome.body or {})
    if outcome.status != OK:
        return _unavailable(outcome.reason or outcome.status, outcome)
    body = outcome.body or {}
    packet, problem = _check_plan_body(body, python, parent_route, _identity_of(health.body))
    if packet is None:
        return _unavailable("invalid child result: %s" % problem, outcome)
    adopted = {"plan": None}

    def plan_source(policy):
        try:
            adopted["plan"] = adoption.adopt_intersection_plan(
                geometry, packet, policy=policy, operands=operands, job_id=outcome.job_id,
                expected_source_checksum=expected_checksum)
        except adoption.PlanAdoptionRefused as exc:
            _unavailable("plan adoption refused (%s): %s" % (getattr(exc, "reason", "?"), exc), outcome)
        return adopted["plan"]  # None -> plan_apply_phase plans serially on the untouched geometry

    state = _batch_prepare.plan_apply_phase(geometry, operands, cancellation_check=cancellation_check,
                                            plan_source=plan_source, seam_policy=seam_policy)
    if adopted["plan"] is None:
        return state  # adoption refused: the ordinary serial plan + apply has just run
    return _settle(geometry, state, outcome, verify)


def _settle(geometry, state, outcome: ChildOutcome, verify: bool):
    """Checks after this process has applied a plan of the child; returns ``state`` or raises ``AdoptedPreparationFailed``."""
    global last_adoption
    from anygeometry.serialization import to_dict
    body = outcome.body or {}
    failure = _genuine_proof(geometry)
    if not failure and verify and body.get("apply_checksum") != to_dict(geometry)["checksum"]["value"]:
        failure = "application checksum differs between child and parent"
    if failure:
        # The owner's own apply has already run here.  Rolling back with restore_topology is NOT sound (measured: it
        # leaves the previous receipts behind and a later serial apply then publishes a preparation receipt whose edge
        # bindings are stale), so this should-never-happen case is a hard, typed failure and the route is switched off
        # for the rest of the session; the caller reports it as a failed preparation and discards the working geometry.
        disable_for_session(failure)
        _unavailable("adopted result failed the owner proof check: %s" % failure, outcome)
        raise AdoptedPreparationFailed("adopted child plan failed the owner proof check after the apply: %s" % failure)
    last_adoption = dict(adopted=True, fingerprint=binding_fingerprint(geometry))
    return state


# -------------------------------------------------------------------------------------------------- late start

class _LateStop(BaseException):
    """Raised inside the background thread: its child is no longer needed."""


class _LatePlanReady(BaseException):
    """Raised out of the ordinary planner's cancellation callback: the child's plan is ready.  Not an ``Exception``, so that no
    handler for ordinary planning errors takes it."""


def _late_host() -> bool:
    return os.name == "nt"  # as for ``try_prepare``: job-object containment exists for Windows only


def _late_clock() -> float:
    return time.monotonic()


_switch_lock = threading.Lock()
_switches = dict(races=set(), before=None)


def _short_switches(race, wanted: bool) -> None:
    """Short interpreter switch interval while any race has a background thread; the last one to leave restores it.

    The ordinary planner computes without pause.  After every file operation the background thread then waits a whole switch
    interval (5 ms) for the interpreter lock: its health check took 103 s instead of 2 s on the tripod.  The interval decides
    only how the threads of this process share the time, not any result.  A set, not a count: entering or leaving twice, or
    leaving without having entered (an interrupt in between), changes nothing."""
    with _switch_lock:
        races = _switches["races"]
        if wanted:
            races.add(race)
            before = sys.getswitchinterval()
            if _switches["before"] is None and before > LATE_SWITCH_SECONDS:
                _switches["before"] = before
                sys.setswitchinterval(LATE_SWITCH_SECONDS)
        else:
            races.discard(race)
            if not races and _switches["before"] is not None:
                sys.setswitchinterval(_switches["before"])
                _switches["before"] = None


class _LateStart:
    """One race.  ``check`` runs in the planning thread; ``_run`` in the background thread.

    The background thread never touches the geometry: the document was written before planning began.  It hands over by
    setting ``packet`` last.  The planning thread looks at it only between ``__init__`` and ``close``, so a plan that comes
    after the ordinary one is ignored and nothing is raised out of the apply."""

    def __init__(self, python: Path, job: dict, document: bytes, user_check, *, threads: int, timeout: float, delay: float,
                 route: list, health_kwargs: dict, run_kwargs: dict) -> None:
        self.python, self.job, self.document, self.user_check = python, job, document, user_check
        self.threads, self.timeout, self.delay, self.route = threads, timeout, delay, route
        self.health_kwargs, self.run_kwargs = health_kwargs, run_kwargs
        self.outcome: Optional[ChildOutcome] = None
        self.checksum = ""
        self.packet: Optional[bytes] = None
        self.thread: Optional[threading.Thread] = None
        self.stop = threading.Event()
        self.open, self.started = True, False
        self.begun = _late_clock()

    def check(self, phase: str) -> None:
        if self.user_check is not None:
            self.user_check(phase)
        if not self.open:
            return
        if self.packet is not None:
            raise _LatePlanReady
        if not self.started and _late_clock() - self.begun >= self.delay:
            self.started = True
            # ``close`` undoes both, also when an interrupt (Ctrl+C) arrives in between
            self.thread = threading.Thread(target=self._run, name=LATE_THREAD_NAME, daemon=True)
            _short_switches(self, True)
            try:
                self.thread.start()
            except RuntimeError as exc:  # no more threads: the ordinary planner goes on alone
                self.outcome = ChildOutcome(status=UNAVAILABLE, reason="cannot start the background thread: %s" % exc)

    def _stopped(self, phase: str = "") -> None:
        if self.stop.is_set():
            raise _LateStop

    def _run(self) -> None:
        outcome = ChildOutcome(status=UNAVAILABLE)
        try:
            self._stopped()
            health = check_health(self.python, cancellation_check=self._stopped, **self.health_kwargs)
            if health.status != OK:
                outcome.reason = "health check failed: %s" % (health.reason or health.status)
                return
            job = dict(self.job, source_digest=_parent_source_digest())
            outcome = run_child(self.python, job, self.document, threads=self.threads, timeout=self.timeout,
                                cancellation_check=self._stopped, **self.run_kwargs)
            if outcome.status != OK:
                return
            packet, problem = _check_plan_body(outcome.body or {}, self.python, self.route, _identity_of(health.body))
            if packet is None:
                outcome.status, outcome.reason = UNAVAILABLE, "invalid child result: %s" % problem
                return
            self.outcome = outcome
            self.packet = packet
        except _LateStop:
            outcome.status, outcome.reason = CANCELLED, "the ordinary planner ended first"
        except BaseException as exc:  # a background failure is never the caller's
            outcome.status, outcome.reason = UNAVAILABLE, "background planning failed: %r" % (exc,)
        finally:
            self.outcome = outcome

    def close(self) -> None:
        """End the race: stop a child that still runs and wait until it and its folder are gone.

        The wait is bounded, so that a background step that hangs (reading the runtime from a dead network drive) cannot hold
        up the caller.  The thread then ends by itself: ``stop`` is set, and a child it still starts is killed at its first
        poll.  That case is reported."""
        global last_outcome
        self.open = False
        self.stop.set()
        try:
            if self.thread is not None and self.thread.ident is not None:  # it did start
                self.thread.join(LATE_CLOSE_SECONDS)
        finally:
            _short_switches(self, False)
        if self.started:
            if self.thread is not None and self.thread.is_alive():
                last_outcome = ChildOutcome(status=UNAVAILABLE, reason="the background thread did not end within %.0f s; "
                                            "it stops at its next check" % LATE_CLOSE_SECONDS)
            else:
                last_outcome = self.outcome or ChildOutcome(status=UNAVAILABLE, reason="the background thread left no outcome")
            if last_outcome.status == UNAVAILABLE:
                LOG.warning("late thread start gave no plan: %s", last_outcome.reason)


def _late_race(geometry, operands, cancellation_check, seam_policy) -> Optional[_LateStart]:
    """The race for one eligible call, or None.  Reads the geometry here, before planning; starts nothing yet."""
    from ._preparation_context import _preparation_evidence
    if (route_mode() != "late" or _session["disabled"] or not _late_host() or _preparation_evidence.get()
            or os.environ.get("ANYGEOMETRY_PLANNING_THREADS", "").strip() not in ("", "0")):
        return None  # the last one: this process already plans with threads
    threads, python, adoption = _late_threads(), locate_runtime(), _adoption_api()
    if not threads or python is None or adoption is None:
        return None
    from anygeometry.serialization import to_dict
    try:
        route = (_batch_prepare.resolved_route() if seam_policy is None else _batch_prepare.resolved_route(seam_policy))
        if _declined_before_spawn(adoption, geometry, operands, seam_policy):
            return None
        source = to_dict(geometry)
        document = json.dumps(source, sort_keys=True, separators=(",", ":")).encode("utf-8")
        job = dict(kind="plan", operands=[[h.kind, h.id] for h in operands], verify_apply=bool(_override.get("verify_apply")),
                   **({} if seam_policy is None else {"seam_policy": seam_policy}))
        checksum = str(source["checksum"]["value"])
        timeout = _planning_timeout(geometry)
    except (GeometryError, TypeError, ValueError, AttributeError, KeyError, OSError):
        return None  # the ordinary planner reports whatever is wrong
    shared = {k: v for k, v in _INJECT.items() if k in ("temp_root", "extra_env")}
    race = _LateStart(python, job, document, cancellation_check, threads=threads, timeout=timeout, delay=late_start_seconds(),
                      route=route, health_kwargs=shared,
                      run_kwargs={**shared, "extra_env": {**_planning_env(seam_policy), **(shared.get("extra_env") or {})}})
    race.checksum = checksum
    return race


def late_prepare(geometry, operands, *, cancellation_check: Optional[Callable[[str], None]] = None, record_plan=None,
                 seam_policy=None, planner=None):
    """Plan here as always and, when that takes long, also in the child; apply the first plan in this process.

    Returns the applied ``BatchState``, or None when the call is not eligible (then nothing has happened).  Same contract as
    ``try_prepare``: nobody else edits the geometry meanwhile; an adopted plan passes every check of the owner's adoption, and
    if it is refused the ordinary planner starts again on the untouched geometry."""
    global last_adoption
    race = _late_race(geometry, operands, cancellation_check, seam_policy)
    if race is None:
        return None
    import anygeometry
    last_adoption = {}
    adopted = {"plan": None}

    def plan_source(policy):
        try:
            if planner is not None:             # the ordinary planner of this process, with the steps of an earlier plan
                return planner(geometry, operands, policy)
            return anygeometry.plan_intersections(geometry, operands, policy=policy)
        except _LatePlanReady:
            pass
        finally:
            race.close()
        adoption = _adoption_api()
        try:
            adopted["plan"] = adoption.adopt_intersection_plan(
                geometry, race.packet, policy=policy, operands=operands, job_id=race.outcome.job_id,
                expected_source_checksum=race.checksum)
        except adoption.PlanAdoptionRefused as exc:
            _unavailable("plan adoption refused (%s): %s" % (getattr(exc, "reason", "?"), exc), race.outcome)
        return adopted["plan"]  # None -> plan_apply_phase plans again, without a race

    state = _batch_prepare.plan_apply_phase(geometry, operands, cancellation_check=race.check, record_plan=record_plan,
                                            plan_source=plan_source, seam_policy=seam_policy)
    return state if adopted["plan"] is None else _settle(geometry, state, race.outcome, race.job["verify_apply"])
