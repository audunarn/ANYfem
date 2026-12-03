"""Shell result-axes records on contained child jobs (D2-1 PR 2, owner route A, 2026-11-28).

Only on an ``axes_*`` request, in the analysis worker.  The axes step is
started BEFORE the ordinary stress recoveries and finished after them, so the
children run while the worker does the ordinary recoveries:

1. ``ShellAxesFanOut.start`` (before the ordinary recoveries): the solver
   module's public gate ``admit_shell_axes`` runs on every ORIGINAL shell; a
   refusal is final.  The solution is then encoded once through ANYfem's
   result transport (the pre-recovery state: the ordinary recoveries have not
   yet left any cache on the model) and the admitted shells are split into K
   static partitions, each recovered by one contained child job
   (``job_process.run_in_worker_process(containment=True,
   terminate_on_cancel=True)``, the machinery the mesh jobs use; no pool of
   its own).  While the children start, each admitted original's
   recovery-input digest is taken (nothing has touched the originals since the
   encoding, and the ordinary recoveries have not started).
2. ``finish`` (after the ordinary recoveries): joins the children.  A child's
   entry is kept only when the copy's recovery-input digest equals the
   original's and the copy recovered (``ok``); every other admitted shell (a
   failed or lost child included) is recovered serially on the original, which
   the solver admits after the ordinary recoveries too (ANYfeSolver#98: their
   caches are admitted and never read).  The records are therefore the serial
   records, bit for bit, provenance included, for in-contract inputs (A''
   boundary, owner decision 2026-11-27; customised objects inside solver-owned
   values, ANYfem's own result objects or the artifact store are out of
   contract).
3. ``abort`` (an ordinary recovery failed or the job was cancelled): retires
   every child tree, then the caller's exception propagates.

The route needs a process that may own child jobs: on Windows, nested job
objects contain each child inside the analysis worker's own owned tree
(measured 2026-11-28).  Elsewhere -- Linux and macOS (each contained level
leaves its parent's process group; not qualified), a daemonic worker, or a
model below ``MIN_PARALLEL_SHELLS`` shells -- ``start`` records serially before
the ordinary recoveries, exactly the PR 1 path, and says why in the progress
log (``AXES_PARALLEL_UNAVAILABLE``).
"""

from __future__ import annotations

import multiprocessing
import os
import threading
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

from .shell_axes_record import (
    _element_entry,
    admission_refusal,
    record_from_entries,
    recover_shell_axes_record,
    recovery_input_digest,
    shell_element_ids,
)

__all__ = ["ShellAxesFanOut", "parallel_refusal", "child_count", "MAX_CHILDREN", "MIN_PARALLEL_SHELLS"]

#: At most this many concurrent child jobs (measured on the 60 m barge: 8-12
#: children give the shortest fan-out; each child holds its own decoded copy).
MAX_CHILDREN = 8
#: Below this many shells serial recovery is faster than a child's start-up
#: (~4-5 s per child, mostly imports; measured 2026-11-28).
MIN_PARALLEL_SHELLS = 512
#: Shells per child at least (smaller partitions do not pay for a child).
SHELLS_PER_CHILD = 256
#: Admission / digest loop checks cancellation this often.
_CHECK_EVERY = 256
#: Element caches left out of the children's copy: stiffness matrices the
#: elements recompute from their own inputs, exempt from the recovery-input
#: digest, never read by the axes recovery.  Measured 2026-11-28: 148 of the
#: quadratic 60 m barge's 191 MB transport payload are the stiffness matrices
#: of its (non-shell) beam-shell coupling elements.
_PAYLOAD_EXEMPT = frozenset({"_stiffness_matrix", "_hourglass_stiffness_matrix"})


def _trim(envelope: Dict[str, Any]) -> Dict[str, Any]:
    """The transport envelope with ``_PAYLOAD_EXEMPT`` caches left out of the
    solver mesh's pickled elements (shallow copies; the originals and their
    records' sharing are untouched).  Anything unexpected is left as it is."""

    import copy

    from anyfesolver.fe_core import FEMesh

    from ..result_transport import _ELEMENT_PICKLE, _class_location

    mesh_class = _class_location(FEMesh)
    seen = set()
    for obj in envelope.get("objects", ()):
        if not isinstance(obj, dict) or obj.get("class") != mesh_class:
            continue
        values = obj.get("values")
        elements = values.get("elements") if isinstance(values, dict) else None
        if not isinstance(elements, dict):
            continue
        for record in elements.values():
            if type(record) is not dict or id(record) in seen or record.get("codec") != _ELEMENT_PICKLE:
                continue
            seen.add(id(record))
            element = record.get("value")
            state = getattr(element, "__dict__", None)
            if type(state) is not dict or not _PAYLOAD_EXEMPT & state.keys():
                continue
            try:
                trimmed = copy.copy(element)
            except Exception:  # noqa: BLE001 - keep the element as it is
                continue
            trimmed_state = getattr(trimmed, "__dict__", None)
            if trimmed is element or type(trimmed) is not type(element) or type(trimmed_state) is not dict                     or trimmed_state is state:
                continue
            for key in _PAYLOAD_EXEMPT:
                trimmed_state.pop(key, None)
            record["value"] = trimmed
    return envelope


def parallel_refusal(n_shells: int) -> Optional[str]:
    """Why this process cannot use the child route for ``n_shells`` shells, or None."""

    if os.name != "nt":
        return "nested contained child jobs are qualified on Windows only"
    if multiprocessing.current_process().daemon:
        return "this worker is daemonic and cannot own child jobs"
    if not _in_contained_worker():
        # In-process (thread executor) or uncontained runs: nothing owns a
        # tree that a shutdown of the job manager would retire.
        return "the analysis does not run in an owned, contained worker process"
    if n_shells < MIN_PARALLEL_SHELLS:
        return f"{n_shells} shells (< {MIN_PARALLEL_SHELLS}): serial recovery is faster"
    return None


def _in_contained_worker() -> bool:
    from ..job_process import in_contained_worker

    return in_contained_worker()


def child_count(n_admitted: int) -> int:
    """K: physical cores (approximated as half the logical ones), at most
    ``MAX_CHILDREN`` and at most one child per ``SHELLS_PER_CHILD`` shells."""

    return max(1, min(MAX_CHILDREN, (os.cpu_count() or 2) // 2, n_admitted // SHELLS_PER_CHILD))


def _cases(solution: Any) -> tuple:
    from .results import LinearBatchSolution

    return tuple(solution.shapes) if type(solution) is LinearBatchSolution else (solution,)


def _ignore(_value: Any) -> None:
    """Child progress is not forwarded (the parent reports the stage)."""


def _child(*, payload: bytes, parts: Sequence[tuple], project: Any = None, progress: Any = None,
           cancellation_token: Any = None) -> list:
    """Child job: decode the transported solution and recover its partition.

    Each element exactly as the serial loop does it (``_element_entry``, the
    module's gate first), on the copy; its recovery-input digest is taken
    before the recovery.  Returns, per part, ``[(digest, entry), ...]`` in the
    part's element order.
    """

    from ..job_process import _is_cancelled, loads
    from ..result_transport import decode_result
    from .solved_geometry import solved_model_of

    cases = _cases(decode_result(loads(payload)))
    out = []
    for case_index, eids in parts:
        case = cases[case_index]
        fe_model = solved_model_of(case)
        u = np.asarray(case.displacements, dtype=float)
        rows = []
        for eid in eids:
            if _is_cancelled(cancellation_token):
                raise RuntimeError("shell result-axes child cancelled")
            rows.append((recovery_input_digest(fe_model, u, eid), _element_entry(fe_model, u, eid)))
        out.append(rows)
    return out


class _ChildToken:
    """The child job's own cancellation token (``cancellation_token_factory``):
    the child then never imports the job manager's document and model chain.
    Its trees are retired on cancellation anyway (``terminate_on_cancel``)."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self, reason: Any = None) -> None:
        self._event.set()

    def is_cancelled(self) -> bool:
        return self._event.is_set()


_child.cancellation_token_factory = _ChildToken


class _NotStarted(Exception):
    """A child job that was never started (no process existed)."""


class _StopToken:
    """The children's token: cancelled by ``abort`` or by the job's own token."""

    def __init__(self, outer: Any) -> None:
        self._event = threading.Event()
        self._outer = outer

    def cancel(self) -> None:
        self._event.set()

    def is_cancelled(self) -> bool:
        if self._event.is_set():
            return True
        from ..job_process import _is_cancelled

        return self._outer is not None and _is_cancelled(self._outer)


class _Case:
    def __init__(self, solution: Any, provenance: Mapping[str, Any]) -> None:
        from .solved_geometry import solved_model_of

        self.solution = solution
        self.provenance = dict(provenance)
        self.fe_model = solved_model_of(solution)
        self.u = np.asarray(solution.displacements, dtype=float)
        self.ids = shell_element_ids(self.fe_model)
        self.entries: List[Optional[tuple]] = [None] * len(self.ids)
        self.originals: Dict[int, Optional[str]] = {}


class ShellAxesFanOut:
    """One axes request's child jobs, from ``start`` to ``finish`` or ``abort``."""

    def __init__(self, cases: Sequence[_Case], progress: Callable[[Any], None], token: Any) -> None:
        self._cases = list(cases)
        self._progress = progress
        self._outer = token
        self._stop = _StopToken(token)
        self._threads: List[threading.Thread] = []
        self._results: List[Any] = []
        self._errors: List[Optional[BaseException]] = []
        self._items: List[List[tuple]] = []  # per child: [(case_index, element index), ...]
        self.children = 0

    # ----------------------------------------------------------- lifecycle
    @classmethod
    def start(cls, solutions: Sequence[Any], provenances: Sequence[Mapping[str, Any]],
              progress: Callable[[Any], None], token: Any = None, *,
              owner: Any) -> Optional["ShellAxesFanOut"]:
        """Admit, digest, encode and dispatch; or record serially now.

        ``owner`` is the job's result, transported to the children; its cases
        are ``solutions``, in order.  Returns None when the records were
        attached serially (nothing left to finish).
        """

        from .solved_geometry import solved_model_of

        def check(index: int = 0) -> None:
            if token is not None and index % _CHECK_EVERY == 0:
                token.raise_if_cancelled("shell result-axes recovery")

        def serial(reason: str) -> None:
            # Exactly the PR 1 serial step (same calls, same progress per case).
            progress(f"recovering shell result axes serially [AXES_PARALLEL_UNAVAILABLE]: {reason}")
            for solution, provenance in zip(solutions, provenances):
                label = str(provenance.get("case_label", "") or "")
                progress(f"recovering shell result axes: {label}" if label else "recovering shell result axes")
                solution._requested_shell_axes = recover_shell_axes_record(
                    solved_model_of(solution), solution.displacements, provenance=provenance,
                    cancelled=None if token is None else check,
                )

        n_shells = sum(len(shell_element_ids(solved_model_of(solution))) for solution in solutions)
        reason = parallel_refusal(n_shells)
        if reason is not None:
            serial(reason)
            return None
        progress("recovering shell result axes: admitting shells")
        cases = [_Case(solution, provenance) for solution, provenance in zip(solutions, provenances)]
        dispatch: List[tuple] = []
        for case_index, case in enumerate(cases):
            mesh = case.fe_model.mesh
            for index, eid in enumerate(case.ids):
                check(index)
                refused = admission_refusal(mesh.elements[eid], mesh)
                if refused is not None:
                    case.entries[index] = refused
                    continue
                dispatch.append((case_index, index))
        fan_out = cls(cases, progress, token)
        if not dispatch:
            return fan_out
        try:
            from ..job_process import dumps
            from ..result_transport import encode_result

            payload = dumps(_trim(encode_result(owner, verify=False)))
        except Exception as error:  # noqa: BLE001 - the transport refuses this result: serial on originals
            progress(f"recovering shell result axes serially [AXES_PARALLEL_UNAVAILABLE]: "
                     f"the result cannot be transported: {type(error).__name__}: {error}")
            return fan_out  # finish() recovers every admitted shell serially (no digest needed)
        check()
        k = child_count(len(dispatch))
        fan_out.children = k
        progress(f"recovering shell result axes on {k} child jobs ({len(payload) / 1e6:.1f} MB model copy)")
        for j in range(k):
            items = dispatch[j::k]
            parts: List[tuple] = []
            for case_index, index in items:
                if not parts or parts[-1][0] != case_index:
                    parts.append((case_index, []))
                parts[-1][1].append(int(cases[case_index].ids[index]))
            fan_out._items.append(items)
            fan_out._results.append(None)
            fan_out._errors.append(None)
            thread = threading.Thread(target=fan_out._run_child, args=(j, payload, [(c, tuple(e)) for c, e in parts]),
                                      name=f"anyfem-axes-child-{j}", daemon=True)
            fan_out._threads.append(thread)
        try:
            for thread in fan_out._threads:
                thread.start()
            # The originals' digests are taken while the children start (the
            # transported state was encoded above and nothing has touched the
            # originals since), and before the ordinary recoveries.
            fan_out._digest_originals(dispatch, check)
        except BaseException:
            fan_out.abort()
            raise
        return fan_out

    def _digest_originals(self, dispatch: Sequence[tuple], check: Callable[[int], None]) -> None:
        for count, (case_index, index) in enumerate(dispatch):
            check(count)
            case = self._cases[case_index]
            case.originals[index] = recovery_input_digest(case.fe_model, case.u, case.ids[index])

    def _run_child(self, j: int, payload: bytes, parts: list) -> None:
        from ..job_process import run_in_worker_process

        try:
            if self._stop.is_cancelled():
                raise _NotStarted("shell result-axes child not started: cancelled")
            self._results[j] = run_in_worker_process(
                function=_child, kwargs={"payload": payload, "parts": parts},
                snapshot=None, project_override={}, progress=_ignore, token=self._stop,
                containment=True, terminate_on_cancel=True, solver_import="light-axes",
            )
        except BaseException as error:  # noqa: BLE001 - reported by finish(), never lost
            self._errors[j] = error

    def _join(self) -> None:
        for thread in self._threads:
            if thread.is_alive() or thread.ident is not None:
                thread.join()

    def _cleanup_failures(self) -> List[str]:
        """Children whose tree retirement was not confirmed.

        Only run_in_worker_process's own ``WorkerProcessError`` without
        ``cleanup_failures`` (or a child never started) counts as retired; any
        other exception from the runner (e.g. one escaping its teardown) leaves
        retirement unconfirmed, and nothing then falls back."""

        from ..job_process import WorkerProcessError

        failures = []
        for j, error in enumerate(self._errors):
            if error is None or isinstance(error, _NotStarted):
                continue
            if not isinstance(error, WorkerProcessError):
                failures.append(f"child job {j}: retirement not confirmed ({type(error).__name__}: {error})")
                continue
            details = getattr(error, "cleanup_failures", None)
            if details or getattr(error, "remote_type", None) == "WorkerCleanupFailed":
                failures.append(f"child job {j}: {'; '.join(map(str, details or ())) or error}")
        return failures

    def abort(self) -> None:
        """Retire every child tree (idempotent).  Called while the caller's
        error propagates: unconfirmed child retirements are attached to it as
        cleanup notes (never masking it); without one in flight they raise."""

        import sys

        from ..job_process import WorkerProcessError, _cleanup_note

        self._stop.cancel()
        self._join()
        failures = self._cleanup_failures()
        if failures:
            in_flight = sys.exc_info()[1]
            if in_flight is not None:
                _cleanup_note(in_flight, failures)
            else:
                error = WorkerProcessError("shell result-axes child job trees could not be confirmed retired",
                                           remote_type="WorkerCleanupFailed")
                _cleanup_note(error, failures)
                raise error

    def finish(self) -> None:
        """Join, merge, recover the rest serially on the originals, attach the records.

        A child whose tree retirement was not confirmed fails the step (and the
        job) before anything is recovered or attached; nothing falls back."""

        from ..job_process import WorkerProcessError, _cleanup_note

        try:
            self._join()
        except BaseException:
            self.abort()
            raise
        failures = self._cleanup_failures()
        token = self._outer
        if failures:
            error = WorkerProcessError("shell result-axes child job trees could not be confirmed retired; "
                                       "nothing is attached", remote_type="WorkerCleanupFailed")
            _cleanup_note(error, failures)
            raise error
        if token is not None:
            token.raise_if_cancelled("shell result-axes recovery")
        kept = 0
        for j, items in enumerate(self._items):
            rows = self._child_rows(j, items)
            if rows is None:
                continue
            for (case_index, index), (digest, entry) in zip(items, rows):
                case = self._cases[case_index]
                original = case.originals.get(index)
                if original is not None and digest == original and type(entry) is tuple and entry[:1] == ("ok",):
                    case.entries[index] = entry
                    kept += 1
        redo = sum(entry is None for case in self._cases for entry in case.entries)
        if self.children:
            self._progress(f"shell result axes: {kept} shells from {self.children} child jobs, "
                           f"{redo} recovered serially on the originals")
        for case in self._cases:
            for index, eid in enumerate(case.ids):
                if case.entries[index] is None:
                    if token is not None and index % _CHECK_EVERY == 0:
                        token.raise_if_cancelled("shell result-axes recovery")
                    case.entries[index] = _element_entry(case.fe_model, case.u, eid)
            case.solution._requested_shell_axes = record_from_entries(case.ids, case.entries, case.provenance)

    def _child_rows(self, j: int, items: Sequence[tuple]) -> Optional[list]:
        """The child's rows flattened in ``items`` order, or None (all redone)."""

        error = self._errors[j]
        if error is not None:
            reason = " ".join(str(error).split())
            if len(reason) > 300:
                reason = reason[:297] + "..."
            self._progress(f"shell result axes: child job {j} did not complete "
                           f"({getattr(error, 'remote_type', None) or type(error).__name__}: {reason}); "
                           "its shells are recovered serially")
            return None
        result = self._results[j]
        rows: list = []
        if type(result) is not list:
            return None
        for part in result:
            if type(part) is not list:
                return None
            rows.extend(part)
        if len(rows) != len(items) or not all(type(row) is tuple and len(row) == 2 for row in rows):
            return None
        return rows
