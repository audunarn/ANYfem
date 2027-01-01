"""One intersection plan for one model state, shared by mesh jobs and the Intersections view.

Finding every crossing is the same work for both, and each runs in its own process.  The application keeps the
last plan as ANYgeometry's transport packet (``PlanShelf``), a job carries it along (``PlanRequest``) and the
worker uses it through ``PlanHandover``.  ANYgeometry decides whether it fits: ``adopt_intersection_plan`` checks
the packet against the worker's own model, operands and policy, so a stale packet is refused and the crossings are
found again.  Applying the plan is never skipped; receipts and proofs are made in the process that uses them.

Both processes must extract the same working document, so each model state gets one random ``working_id``.

After an edit the plan no longer fits, but most of its steps do.  The worker therefore also sends back the steps of
its calculation (``anygeometry.IntersectionReuse``), and the next calculation gets them along.
ANYgeometry uses a step again only when its complete input is the same, so the plan is that of a full calculation.
A long calculation also sends its steps on the way (``INTERIM_SECONDS``): the next edit stops it, and what it had found
is not lost.

The worker also keeps the steps in a file on this computer (``PlanRequest.kept``), so a project that is opened again does
not start from nothing.  Only workers read and write these files, never the application's own process.
"""
from __future__ import annotations

import hashlib
import inspect
import os
import re
import shutil
import tempfile
import time
import weakref
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from uuid import uuid4

from anygeometry.errors import GeometryError


@dataclass(frozen=True, repr=False)
class PlanPacket:
    working_id: str
    source_checksum: str | None
    data: bytes | None                          # the plan of this very state
    steps: bytes | None = None                  # the steps behind it, for later states


@dataclass(frozen=True)
class PlanRequest:
    """What a job gets: the working document's name, and the plan when one is already known."""

    working_id: str
    packet: PlanPacket | None = None
    steps: bytes | None = None
    kept: tuple[str, ...] = ()                  # files with earlier steps: the project's own, then that of its example
    trust_kept: bool = True                     # False: only write them
    finished: bool = True                       # whether ``steps`` are those of a finished calculation


NAMES_KEPT = 64                                 # model states of which a late calculation may still give its steps
STEPS_LIMIT = 32 * 1024 * 1024                  # they travel with every calculation after an edit
INTERIM_SECONDS = 3.                            # about so much of a calculation is lost when an edit stops it
KEEP_SECONDS = 30.                              # and about so much when the application is closed
FOLDER_LIMIT = 300 * 1024 * 1024                # all files together; those not used for longest go first
FILE_LIMIT = 2 * STEPS_LIMIT                    # one file, with room for what the packet adds to its steps
# Nothing is kept on a disk with less left.  The result of the same job needs up to twice its size there on its way to the
# application: this leaves room for one of more than 2 GB, far beyond our largest mesh.
FREE_SPACE = 5 * 1024 * 1024 * 1024
_OURS = re.compile(r"[0-9a-f]{32}(\.steps|\.part|-\w+\.tmp)")         # the only names that are ever deleted
# What may go wrong with a plan or steps without failing the job: they only save time.  Once a plan is applied there is
# no sound way back: the job fails, and the next one calculates (PROOF_FAILED).  Memory can run out in any line of a job,
# so that part is best effort.  Sending plan and steps back can still fail in an application whose temporary storage is
# nearly full, as any larger result does there.
SETBACKS = (GeometryError, OSError, MemoryError)
PROOF_FAILED = "reused intersection plan failed the owner proof check"


def steps_folder() -> Path:
    """Where this computer keeps the steps; ``ANYFEM_CACHE_DIR`` names another place.  Deleting it is always safe."""
    chosen = os.environ.get("ANYFEM_CACHE_DIR")
    if not chosen:
        from platformdirs import user_cache_path
        chosen = user_cache_path("ANYfem", appauthor=False)
    return Path(chosen) / "intersections"


def _steps_file(name) -> str:
    # The name comes from a project file: only its digest becomes part of a path.
    return str(steps_folder() / (hashlib.sha256(str(name).encode("utf-8", "replace")).hexdigest()[:32] + ".steps"))


def _part(name) -> str:
    """The file beside it for the steps of a calculation that nobody has finished; it goes when one has."""
    return name.removesuffix(".steps") + ".part"


def _read(path) -> bytes:
    with open(path, "rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        if size > FILE_LIMIT:
            raise OSError("too large for a file with steps")
        return stream.read(size)


def _make_room(folder, needed, spare) -> bool:
    """Whether ``needed`` more bytes fit into the folder.  What is left over goes; what was used longest ago, only if they do
    fit then, and never a file in ``spare``."""
    total, others = needed, []
    for item in folder.iterdir():
        if _OURS.fullmatch(item.name) is None:
            continue
        try:
            state = item.stat()
        except OSError:                         # another worker was faster
            continue
        # A file that is written has this name for a moment only: after an hour its worker was ended.
        if item.suffix == ".tmp" and state.st_mtime < time.time() - 3600:
            try:
                item.unlink()
                continue
            except OSError:                     # in use: it still counts
                pass
        total += state.st_size
        if item.suffix != ".tmp" and item not in spare:
            others.append((state.st_mtime, state.st_size, item))
    if needed and (total - sum(size for _, size, _ in others) > FOLDER_LIMIT
                   or shutil.disk_usage(folder).free - needed < FREE_SPACE):
        return False
    for _when, size, item in sorted(others, key=lambda entry: entry[0]):
        if total <= FOLDER_LIMIT:
            break
        try:
            item.unlink()
        except OSError:
            continue
        total -= size
    return total <= FOLDER_LIMIT


def _keep(data, path, spare=()) -> bool:
    """Replace the file as a whole, if there is room for it without those in ``spare``; whether there was."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if len(data) > FILE_LIMIT or not _make_room(path.parent, len(data), {path, *map(Path, spare)}):
        return False
    handle, temporary = tempfile.mkstemp(prefix=path.stem + "-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
        os.replace(temporary, path)
        return True
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


class PlanShelf:
    """The application's side: at most one plan, for one state of one model, and the steps of the last calculation.

    The steps outlive an edit, an undo and a job that fails or is stopped: each is used for its own complete input only,
    and a user who corrects a mesh setting should not wait for all of them again.  They do not outlive the project:
    the application calls ``clear`` when it opens one, also the same one again."""

    def __init__(self):
        self._distrusted = set()                # files behind a failed proof, until the application ends
        self.clear()

    def clear(self, example=None) -> None:
        """Forget everything; what a running job sends later is dropped.

        ``example`` names the built-in example that is opened: each opening makes a new document, the steps are the same."""
        self._example = example
        self._geometry = lambda: None
        self._document = self._state = self._working_id = self._packet = self._steps = None
        self._finished = True                   # whether the steps are those of a finished calculation
        self._given = deque(maxlen=NAMES_KEPT)  # the last names given out for this project

    def request(self, project) -> PlanRequest:
        from .structural_preparation import seam_policy_of
        geometry = project.geometry
        state = (int(geometry.revision), frozenset(project.edge_sections), seam_policy_of(project.native_mesh_settings))
        if self._document != project.document_id:
            self.clear(self._example if self._document is None else None)      # the first request after opening an example
            self._document = project.document_id
        if self._geometry() is not geometry or self._state != state:
            self._geometry, self._state = weakref.ref(geometry), state
            self._working_id, self._packet = str(uuid4()), None
            self._given.append(self._working_id)
        # The steps go along in case the plan does not fit.
        kept = self._files()
        return PlanRequest(self._working_id, self._packet, self._steps, kept, self._distrusted.isdisjoint(kept),
                           self._finished)

    def _files(self) -> tuple[str, ...]:
        if self._document is None:
            return ()
        names = [f"project {self._document}"] + ([] if self._example is None else [f"example {self._example}"])
        return tuple(map(_steps_file, names))

    def offer(self, packet: PlanPacket | None) -> None:
        """Keep a worker's plan; one for an earlier model state has another name and is dropped, but not its steps."""
        if packet is None or packet.working_id not in self._given:
            return
        if packet.steps is not None:
            self._steps, self._finished = packet.steps, True
        if packet.data is not None and packet.working_id == self._working_id:
            self._packet = replace(packet, steps=None)

    def interim(self, packet) -> None:
        """Steps of a calculation that still runs, or was stopped since.  It started from the steps kept here and only
        adds to them, so fewer bytes mean that another job has brought more in the meantime.  One of the two is kept; at
        worst the next calculation repeats the steps of the other.  (The same goes for a full store of ANYgeometry, which
        drops old steps, far beyond the 5 MB of our largest model.)"""
        more = len(packet.steps) - len(self._steps or b"")
        if packet.working_id in self._given and (more > 0 or more == 0 and not self._finished):
            self._finished = self._finished and self._steps is not None        # one calculation has finished since
            self._steps = packet.steps

    def job_failed(self, message) -> None:
        """Do not hand out again a plan that failed after it was applied; the next job calculates."""
        if PROOF_FAILED in str(message):
            self._state = self._packet = self._steps = None
            self._distrusted.update(self._files())      # they have the same steps; the next calculation replaces them
            self._given.clear()                 # a view that was started before cannot bring the same plan back


def plan_shelf(app) -> PlanShelf:
    """The one shelf of an application, for its mesh jobs and its Intersections view."""
    return vars(app).setdefault("_intersection_plans", PlanShelf())


def _owner():
    """ANYgeometry's plan transport, or None when this version cannot name a working document."""
    try:
        from anygeometry import extract_model_closure, plan_adoption
    except ImportError:
        return None
    return plan_adoption if "model_id" in inspect.signature(extract_model_closure).parameters else None


class PlanHandover:
    """The worker's side of one job."""

    def __init__(self, request: PlanRequest, send=None):
        """``send(packet)`` gets the steps of a long calculation while it runs."""
        self._owner = _owner()
        self.request = request
        self._send = send
        self._plan = None
        self._store = self._used = self._earlier = None
        self._refused = self._counted = None    # notes on the last search; a job can prepare its model more than once
        self._searched = self._adopted = False
        self._other = False                     # whether the job now prepares with a policy of its own
        self._files = ()                        # where steps of this job are to be kept
        self._new = False                       # whether there are steps that the project's own file may lack
        self._began_finished = False            # whether this job adds to the steps of a finished calculation
        self._kept_at = time.monotonic()

    @property
    def outcome(self) -> str:
        """For the record: "reused" (a whole plan), or "calculated" and what is to be said about that."""
        if self._adopted:
            return "reused"
        notes = "; ".join(filter(None, (self._counted, self._refused)))
        return f"calculated ({notes})" if notes else "calculated" if self._searched else "not needed"

    @property
    def closure_options(self) -> dict:
        return {} if self._owner is None else {"model_id": self.request.working_id}

    @property
    def produced(self) -> PlanPacket | None:
        """What this job has for the application's shelf."""
        steps = None
        if self._used:
            try:
                steps = self._store.to_bytes()
            except SETBACKS:                    # it reads the package files; the finished job must not fail
                pass
            else:
                if self._new:
                    self._write(steps)
        if self._plan is None and steps is None:
            return None
        checksum, data = self._plan or (None, None)
        return PlanPacket(self.request.working_id, checksum, data, steps)

    def survey(self, geometry, operands, policy):
        """The crossings of a model that has no plan, from the steps of the refused one; None without that service."""
        import anygeometry
        survey = getattr(anygeometry, "survey_intersections", None)
        if survey is None:
            return None
        self._open()
        try:
            found = survey(geometry, operands, policy=policy, reuse=self._store)
        except GeometryError:
            return None
        counted = self._counted if self._used else None
        self._count(0)
        if self._used:                          # after a refused plan, whose steps are no earlier ones
            self._counted = counted
        self._used = self._store is not None
        self.searched()
        return found

    def plan(self, geometry, operands, policy):
        """``anygeometry.plan_intersections``, with the steps of earlier calculations where the owner has that."""
        import anygeometry
        unfinished = self._open()
        if self._store is None:
            return anygeometry.plan_intersections(geometry, operands, policy=policy)
        self._used, self._adopted, self._counted = True, False, None       # a late child's plan can end this search
        shared = 0
        if unfinished:                          # after a finished calculation only the steps of an edit are missing
            from .shared_steps import calculate_steps
            shared = calculate_steps(geometry, operands, policy, self._store)
        try:
            plan = anygeometry.plan_intersections(geometry, operands, policy=policy, reuse=self._store)
        except GeometryError:
            self._count(shared)                 # the steps of a refused plan are kept as well
            raise
        self._count(shared)
        return plan

    def _open(self) -> bool:
        """Get the store for this job, where the owner has one; whether it is new here and nobody finished its steps."""
        import anygeometry
        reuse = None if self._owner is None else getattr(anygeometry, "IntersectionReuse", None)
        finished = True
        if reuse is not None and self._store is None:
            kept = self.request.kept
            files = [(name, path) for name in kept for path in (name, _part(name))] if self.request.trust_kept else []
            for source, path in ((None, None), *files):
                try:
                    steps = self.request.steps if path is None else _read(path)
                    finished = self.request.finished if path is None else path == source
                    self._store = None if steps is None else reuse.from_bytes(steps)
                except SETBACKS:                # no such file, another installation, damaged, or no room for it
                    continue
                if self._store is not None:
                    self._found(source, path)
                    break
            else:                               # nothing found; steps that are not trusted may be of a changed example
                self._files, finished = (kept if self.request.trust_kept else kept[:1]), False
            self._began_finished = finished
            self._new = self._new or not finished                   # there may be no file with them as finished ones
            self._earlier = bool(self._store)   # not None and not empty
            if self._store is None:
                try:
                    self._store = reuse(max_bytes=STEPS_LIMIT)
                except SETBACKS:
                    return False
            if self._send is not None and hasattr(self._store, "send_interim"):
                self._store.send_interim(self._interim, INTERIM_SECONDS)
        return not finished

    def _count(self, shared):
        """Note how much of the last search was known; ``shared`` steps of it came from helpers of this job."""
        report = None if self._store is None else self._store.report
        if report is None:
            return
        counts = [getattr(report, kind) for kind in ("face_pair", "axis_face", "axis_axis", "arrangement")]
        same, new = sum(count.reused for count in counts), sum(count.calculated for count in counts)
        same, new = max(0, same - shared), new + min(same, shared)
        self._new = self._new or bool(new)
        # including steps of this calculation used twice; they are not told apart
        self._counted = f"{same} of {same + new} steps reused" if same and self._earlier else None

    def _interim(self, steps):
        self._send(PlanPacket(self.request.working_id, None, None, steps))
        if time.monotonic() - self._kept_at >= KEEP_SECONDS:
            self._write(steps, finished=self._began_finished)

    def _found(self, source, path):
        """The steps came from ``path``, a file of this name, or from the application (None).  The file of an example is
        written only by jobs that started from it or from nothing, so it does not follow the changes a user makes to the
        example."""
        own = self.request.kept[:1]
        self._files = own if source in (None, *own) else (*own, source)
        self._new = source not in (None, *own)
        if source is not None:
            try:
                try:
                    os.utime(path)              # used now: others are dropped first
                except SETBACKS:
                    pass
                # Workers that write together can pass the limit.
                _make_room(Path(path).parent, 0, {Path(path), *map(Path, self._files)})
            except SETBACKS:
                pass

    def _write(self, steps, finished=True):
        """Keep the steps for the next time the project is opened; the job does not depend on it.  Unfinished ones have
        a file of their own, so they never replace those that another job has finished in the meantime."""
        self._kept_at, self._new = time.monotonic(), False
        for name in self._files:
            try:
                if _keep(steps, name if finished else _part(name), self._files) and finished:
                    Path(_part(name)).unlink(missing_ok=True)
            except SETBACKS:
                pass

    def forget(self):
        """Delete the files of a model whose plan failed its proof, so that another application does not start from them.

        Best effort: a calculation that has read them already keeps its steps.  This application trusts none of them any more."""
        for name in (path for name in self.request.kept for path in (name, _part(name))):
            try:
                try:
                    os.unlink(name)
                except PermissionError:         # Windows: somebody reads it.  Emptying it is allowed then.
                    # What a link names is not ours; and elsewhere a file in use can be deleted.
                    if os.name == "nt" and not os.path.islink(name):
                        os.truncate(name, 0)
            except SETBACKS:
                pass

    def adopt(self, geometry, operands, policy):
        """The given plan, checked by its owner against this process's model, or None."""
        packet = self.request.packet
        if self._owner is None or packet is None:
            return None
        try:
            plan = self._owner.adopt_intersection_plan(
                geometry, packet.data, policy=policy, operands=operands, job_id=packet.working_id,
                expected_source_checksum=packet.source_checksum)
        except SETBACKS as refusal:              # PlanAdoptionRefused is a GeometryError
            self._refused, self._adopted = f"saved result refused: {getattr(refusal, 'reason', 'error')}", False
            return None
        self._adopted = True
        return plan

    def searched(self) -> None:
        """The crossings are known now; unless a plan was reused or refused, they were searched for."""
        self._searched = True

    def other_policy(self) -> None:
        """From here on the job prepares with a seam policy that is not the model's (``anyfem.seam_retry``).  The plan on the
        shelf does not fit, and the new one must not take its place; the steps are used and kept as before."""
        self.request, self._other = replace(self.request, packet=None), True

    def record(self, plan) -> None:
        """Pack a plan made here.  Owner-issued and very large plans cannot travel and are not kept."""
        self.searched()
        if self._owner is None or self._other:
            return
        try:
            data = self._owner.encode_intersection_plan(plan, job_id=self.request.working_id)
        except SETBACKS:
            return
        self._plan = plan.source_checksum, data

    def transferable(self, geometry, operands, policy) -> bool:
        """Whether the owner would accept any plan for this model; decided before it looks at the packet."""
        if self._owner is None:
            return False
        try:
            self._owner.adopt_intersection_plan(geometry, b"", policy=policy, operands=operands, job_id="probe",
                                                expected_source_checksum="0" * 64)
        except self._owner.PlanAdoptionRefused as refusal:
            return refusal.reason not in ("journaled_model", "epoch_model", "registry_route")
        except SETBACKS:
            pass
        return False
