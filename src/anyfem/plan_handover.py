"""One intersection plan for one model state, shared by mesh jobs and the Intersections view.

Finding every crossing is the same work for both, and each runs in its own process.  The application keeps the
last plan as ANYgeometry's transport packet (``PlanShelf``), a job carries it along (``PlanRequest``) and the
worker uses it through ``PlanHandover``.  ANYgeometry decides whether it fits: ``adopt_intersection_plan`` checks
the packet against the worker's own model, operands and policy, so a stale packet is refused and the crossings are
found again.  Applying the plan is never skipped; receipts and proofs are made in the process that uses them.

Both processes must extract the same working document, so each model state gets one random ``working_id``.
"""
from __future__ import annotations

import inspect
import weakref
from dataclasses import dataclass
from uuid import uuid4

from anygeometry.errors import GeometryError


@dataclass(frozen=True, repr=False)
class PlanPacket:
    working_id: str
    source_checksum: str
    data: bytes


@dataclass(frozen=True)
class PlanRequest:
    """What a job gets: the working document's name, and the plan when one is already known."""

    working_id: str
    packet: PlanPacket | None = None


PROOF_FAILED = "reused intersection plan failed the owner proof check"


class PlanShelf:
    """The application's side: at most one plan, for one state of one model."""

    def __init__(self):
        self._geometry = lambda: None
        self._state = self._working_id = self._packet = None

    def request(self, project) -> PlanRequest:
        from .structural_preparation import seam_policy_of
        geometry = project.geometry
        state = (int(geometry.revision), frozenset(project.edge_sections), seam_policy_of(project.native_mesh_settings))
        if self._geometry() is not geometry or self._state != state:
            self._geometry, self._state = weakref.ref(geometry), state
            self._working_id, self._packet = str(uuid4()), None
        return PlanRequest(self._working_id, self._packet)

    def offer(self, packet: PlanPacket | None) -> None:
        """Keep a worker's plan; one for an earlier model state has another name and is dropped."""
        if packet is not None and packet.working_id == self._working_id:
            self._packet = packet

    def job_failed(self, message) -> None:
        """Do not hand out again a plan that failed after it was applied; the next job calculates."""
        if PROOF_FAILED in str(message):
            self._packet = None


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

    def __init__(self, request: PlanRequest):
        self._owner = _owner()
        self.request = request
        self.produced: PlanPacket | None = None
        self.outcome = "not needed"             # then "calculated" (and why a given plan was refused) or "reused"

    @property
    def closure_options(self) -> dict:
        return {} if self._owner is None else {"model_id": self.request.working_id}

    def adopt(self, geometry, operands, policy):
        """The given plan, checked by its owner against this process's model, or None."""
        packet = self.request.packet
        if self._owner is None or packet is None:
            return None
        try:
            plan = self._owner.adopt_intersection_plan(
                geometry, packet.data, policy=policy, operands=operands, job_id=packet.working_id,
                expected_source_checksum=packet.source_checksum)
        except GeometryError as refusal:         # PlanAdoptionRefused is one
            self.outcome = f"calculated (saved result refused: {getattr(refusal, 'reason', 'error')})"
            return None
        self.outcome = "reused"
        return plan

    def searched(self) -> None:
        """The crossings are known now; unless a plan was reused or refused, they were searched for."""
        if self.outcome == "not needed":
            self.outcome = "calculated"

    def record(self, plan) -> None:
        """Pack a plan made here.  Owner-issued and very large plans cannot travel and are not kept."""
        self.searched()
        if self._owner is None:
            return
        try:
            data = self._owner.encode_intersection_plan(plan, job_id=self.request.working_id)
        except self._owner.PlanAdoptionRefused:
            return
        self.produced = PlanPacket(self.request.working_id, plan.source_checksum, data)

    def transferable(self, geometry, operands, policy) -> bool:
        """Whether the owner would accept any plan for this model; decided before it looks at the packet."""
        if self._owner is None:
            return False
        try:
            self._owner.adopt_intersection_plan(geometry, b"", policy=policy, operands=operands, job_id="probe",
                                                expected_source_checksum="0" * 64)
        except self._owner.PlanAdoptionRefused as refusal:
            return refusal.reason not in ("journaled_model", "epoch_model", "registry_route")
        except GeometryError:
            pass
        return False
