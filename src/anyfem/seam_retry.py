"""One more try for a mesh that is refused: the same request on a model without some of its helper edges.

The preparation divides a plate along helper edges ("seams") where a beam meets it.  Where the plate already ends or is
joined at that point, such an edge can leave a sliver, and the mesher refuses it.  ANYgeometry's seam policy
``shared_vertex`` makes no seam for a beam end that is already the end of an intersection by their common point; it moves
nothing.  ANYfem asks for it only after the mesher has refused the ordinary model, so every model that meshes today keeps
its mesh.  ``structural_preparation['seam_retry']`` of the mesh record says so.  (Not the diagnostics of the mesh itself:
ANYmesher numbers a mesh for publication only when it knows every field there.)
"""
from __future__ import annotations

from dataclasses import replace
from time import perf_counter

from anygeometry import EntityRef

RETRY_POLICY = "shared_vertex"
SEAM_TAG = "intersection_decomposition_seam"


class NothingGained(Exception):
    """The other policy prepares the same seams, so the mesher would refuse once more."""


def seams(geometry) -> tuple:
    """The helper edges of a prepared model, by place: the two preparations number their edges differently."""
    return tuple(sorted(
        tuple(sorted(tuple(map(float, geometry.vertices[vertex].position)) for vertex in (edge.start, edge.end)))
        for identifier, edge in geometry.edges.items() if SEAM_TAG in geometry.tags_for(EntityRef("edge", identifier))))


class Attempt:
    """What one meshing pass tells: the prepared model for as long as the mesher works on it.

    ``refused``: for the second pass, the seams of the first."""

    def __init__(self, refused=None):
        self.refused = refused
        self.record = None
        self._working = None

    def generating(self, working) -> None:
        if self.refused is not None and seams(working) == self.refused:
            raise NothingGained
        self._working = working

    def generated(self) -> None:
        self._working = None

    def seams(self) -> tuple:
        """Of the model that the mesher has refused; empty when the pass ended elsewhere."""
        return () if self._working is None else seams(self._working)


def with_seam_retry(project, once, target_size, options):
    """``once`` (one meshing pass), and once more without the seams at shared points if the mesher refuses it."""
    import anymesher.errors

    from .structural_preparation import seam_policy_of

    limit = getattr(anymesher.errors, "StructuredElementLimitExceeded", ())     # an older ANYmesher has none
    stored = seam_policy_of(project.native_mesh_settings)
    if stored == RETRY_POLICY or not project.beam_edges:
        return once(target_size, **options)
    started, first = perf_counter(), Attempt()
    try:
        return once(target_size, **options, _seam_attempt=first)
    except limit:                               # about the number of elements; Automatic has its own answer
        raise
    except anymesher.errors.MeshError as refusal:
        refused = first.seams()
        first.generated()                       # do not hold that model during the second pass
        if not refused:
            raise
        check = options.get("cancellation_check")
        if check is not None:
            check("structural preparation again, without seams at shared points (the mesh was refused)")
        retry = dict(options)
        automation = options.get("automation")
        if getattr(automation, "max_seconds", None) is not None:
            remaining = automation.max_seconds - (perf_counter() - started)     # one request, one budget
            if remaining <= 0.:
                refusal.add_note("ANYfem did not try again without seams at shared points: the time budget is spent")
                raise
            retry["automation"] = replace(automation, max_seconds=remaining)
        handover = options.get("_plan_handover")
        if handover is not None:
            handover.other_policy()
        second = Attempt(refused)
        second.record = {"policy": RETRY_POLICY, "stored_policy": stored, "reason": str(refusal),
                         "refusal": type(refusal).__name__}
        try:
            mesh = once(target_size, **retry, _seam_attempt=second)
        except NothingGained:
            pass
        except (ValueError, ArithmeticError, LookupError) as error:
            # The user gets the refusal of the ordinary model; a cancellation or a fault of the program goes its own way.
            refusal.add_note(f"ANYfem also tried without seams at shared points: {type(error).__name__}: {error}")
        else:
            project._last_mesh_execution["seam_retry"] = dict(second.record, refusal_seconds=perf_counter() - started)
            return mesh
        raise
