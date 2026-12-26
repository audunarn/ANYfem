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
"""
from __future__ import annotations

import inspect
import weakref
from collections import deque
from dataclasses import dataclass, replace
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


NAMES_KEPT = 64                                 # model states of which a late calculation may still give its steps
STEPS_LIMIT = 32 * 1024 * 1024                  # they travel with every calculation after an edit
INTERIM_SECONDS = 3.                            # about so much of a calculation is lost when an edit stops it
# What may go wrong with a plan or steps without failing the job: they only save time.  Once a plan is applied there is
# no sound way back: the job fails, and the next one calculates (PROOF_FAILED).  Memory can run out in any line of a job,
# so that part is best effort.  Sending plan and steps back can still fail in an application whose temporary storage is
# nearly full, as any larger result does there.
SETBACKS = (GeometryError, OSError, MemoryError)
PROOF_FAILED = "reused intersection plan failed the owner proof check"


class PlanShelf:
    """The application's side: at most one plan, for one state of one model, and the steps of the last calculation.

    The steps outlive an edit, an undo and a job that fails or is stopped: each is used for its own complete input only,
    and a user who corrects a mesh setting should not wait for all of them again.  They do not outlive the project:
    the application calls ``clear`` when it opens one, also the same one again."""

    def __init__(self):
        self.clear()

    def clear(self) -> None:
        """Forget everything; what a running job sends later is dropped."""
        self._geometry = lambda: None
        self._document = self._state = self._working_id = self._packet = self._steps = None
        self._given = deque(maxlen=NAMES_KEPT)  # the last names given out for this project

    def request(self, project) -> PlanRequest:
        from .structural_preparation import seam_policy_of
        geometry = project.geometry
        state = (int(geometry.revision), frozenset(project.edge_sections), seam_policy_of(project.native_mesh_settings))
        if self._document != project.document_id:
            self.clear()
            self._document = project.document_id
        if self._geometry() is not geometry or self._state != state:
            self._geometry, self._state = weakref.ref(geometry), state
            self._working_id, self._packet = str(uuid4()), None
            self._given.append(self._working_id)
        return PlanRequest(self._working_id, self._packet, self._steps)      # the steps in case the plan does not fit

    def offer(self, packet: PlanPacket | None) -> None:
        """Keep a worker's plan; one for an earlier model state has another name and is dropped, but not its steps."""
        if packet is None or packet.working_id not in self._given:
            return
        if packet.steps is not None:
            self._steps = packet.steps
        if packet.data is not None and packet.working_id == self._working_id:
            self._packet = replace(packet, steps=None)

    def interim(self, packet) -> None:
        """Steps of a calculation that still runs, or was stopped since.  It started from the steps kept here and only
        adds to them, so fewer bytes mean that another job has brought more in the meantime.  One of the two is kept; at
        worst the next calculation repeats the steps of the other.  (The same goes for a full store of ANYgeometry, which
        drops old steps, far beyond the 5 MB of our largest model.)"""
        if packet.working_id in self._given and len(packet.steps) >= len(self._steps or b""):
            self._steps = packet.steps

    def job_failed(self, message) -> None:
        """Do not hand out again a plan that failed after it was applied; the next job calculates."""
        if PROOF_FAILED in str(message):
            self._state = self._packet = self._steps = None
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
        try:
            return survey(geometry, operands, policy=policy, reuse=self._store)
        except GeometryError:
            return None

    def plan(self, geometry, operands, policy):
        """``anygeometry.plan_intersections``, with the steps of earlier calculations where the owner has that."""
        import anygeometry
        reuse = None if self._owner is None else getattr(anygeometry, "IntersectionReuse", None)
        if reuse is None:
            return anygeometry.plan_intersections(geometry, operands, policy=policy)
        if self._store is None:
            try:
                self._store = None if self.request.steps is None else reuse.from_bytes(self.request.steps)
            except SETBACKS:                    # another installation, damaged, or no room for it
                pass
            self._earlier = bool(self._store)   # not None and not empty
            if self._store is None:
                try:
                    self._store = reuse(max_bytes=STEPS_LIMIT)
                except SETBACKS:
                    return anygeometry.plan_intersections(geometry, operands, policy=policy)
            if self._send is not None and hasattr(self._store, "send_interim"):
                self._store.send_interim(lambda steps: self._send(
                    PlanPacket(self.request.working_id, None, None, steps)), INTERIM_SECONDS)
        self._used, self._adopted, self._counted = True, False, None       # a late child's plan can end this search
        plan = anygeometry.plan_intersections(geometry, operands, policy=policy, reuse=self._store)
        report = self._store.report
        counts = [getattr(report, kind) for kind in ("face_pair", "axis_face", "axis_axis", "arrangement")]
        same, new = sum(count.reused for count in counts), sum(count.calculated for count in counts)
        # including steps of this calculation used twice; they are not told apart
        self._counted = f"{same} of {same + new} steps reused" if same and self._earlier else None
        return plan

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

    def record(self, plan) -> None:
        """Pack a plan made here.  Owner-issued and very large plans cannot travel and are not kept."""
        self.searched()
        if self._owner is None:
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
