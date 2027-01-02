"""One more try for a mesh that is refused: the same request on a model without some of its helper edges.

The preparation divides a plate along helper edges ("seams") where a beam meets it.  Where the plate already ends or is
joined at that point, such an edge can leave a sliver, and the mesher refuses it.  ANYgeometry's seam policy
``shared_vertex`` makes no seam for a beam end that is already the end of an intersection by their common point; it moves
nothing.  ANYfem asks for it only after the mesher has refused the ordinary model, so every model that meshes today keeps
its mesh.  A time limit of the mesher's recovery holds from the start of the request for both passes together.  ``structural_preparation['seam_retry']`` of the mesh record says so.  (Not the diagnostics of the mesh itself:
ANYmesher numbers a mesh for publication only when it knows every field there.)
"""
from __future__ import annotations

from dataclasses import replace
from time import perf_counter

from anygeometry import EntityRef

RETRY_POLICY = "shared_vertex"
SEAM_TAG = "intersection_decomposition_seam"
NO_TIME = "ANYfem did not try again without seams at shared points: the time budget is spent"


class NothingGained(Exception):
    """The other policy prepares the same seams, so the mesher would refuse once more."""


def seams(geometry) -> tuple:
    """The helper edges of a prepared model, by place: the two preparations number their edges differently."""
    return tuple(sorted(
        tuple(sorted(tuple(map(float, geometry.vertices[vertex].position)) for vertex in (edge.start, edge.end)))
        for identifier, edge in geometry.edges.items() if SEAM_TAG in geometry.tags_for(EntityRef("edge", identifier))))


class OutOfTime(Exception):
    """The request's time budget was spent before the mesher could start again."""


class Attempt:
    """What one meshing pass tells: the prepared model for as long as the mesher works on it.

    ``refused``: for the second pass, the seams of the first.  ``deadline``: when the time budget of the request ends."""

    def __init__(self, refused=None, record=None, deadline=None):
        self.refused, self.record, self._deadline = refused, record, deadline
        self._working = self.state = None

    def prepared(self, working, state) -> None:
        """``state``: the project's geometry, its revision and the stored settings that this pass works on."""
        self.state = state
        if self.refused is not None and seams(working) == self.refused:
            raise NothingGained

    def generating(self, working) -> None:
        self._working = working

    def left_of(self, automation):
        """The mesher starts now: its ``automation`` with the time that is left."""
        if self._deadline is not None:
            remaining = self._deadline - perf_counter()
            if remaining <= 0.:
                raise OutOfTime
            automation = replace(automation, max_seconds=remaining)
        return automation

    def generated(self) -> None:
        self._working = None

    def seams(self) -> tuple:
        """Of the model that the mesher has refused; empty when the pass ended elsewhere."""
        return () if self._working is None else seams(self._working)


class _Once:
    """Refinements that may be an iterator: read when the first pass asks for them, and the same again for the second."""

    def __init__(self, source):
        self._source, self._read = source, None

    def __iter__(self):
        if self._read is None:
            self._read = tuple(self._source)
        return iter(self._read)


class _Callback:
    """The caller's cancellation check, and whether it has ended the request: by an error or by its answer."""

    def __init__(self, check):
        self._check, self._ended, self.answered = check, False, False

    @property
    def ended(self) -> bool:
        return self._ended

    def __call__(self, stage):
        try:
            answer = self._check(stage)
            if answer:
                self._ended = self.answered = True
        except BaseException:
            self._ended = True
            raise
        return answer


def _possible(project, stored) -> bool:
    """Whether a second try can come at all: read before the first pass, which makes the members of stored beams."""
    return stored != RETRY_POLICY and bool(project.geometry.faces) and (
        bool(project.edge_sections) or any(item.kind == "beam" for item in project.section_assignments.values()))


def with_seam_retry(project, once, target_size, options):
    """``once`` (one meshing pass), and once more without the seams at shared points if the mesher refuses it."""
    import anymesher.errors

    from anygeometry import is_cancellation_signal

    from .structural_preparation import seam_policy_of

    limit = getattr(anymesher.errors, "StructuredElementLimitExceeded", ())     # an older ANYmesher has none
    stored = seam_policy_of(project.native_mesh_settings)
    if not _possible(project, stored):          # the caller's own objects, and nothing is kept
        return once(target_size, **options)
    options = dict(options)
    if options.get("refinements") is not None:
        options["refinements"] = _Once(options["refinements"])
    check = options.get("cancellation_check")
    if is_cancellation_signal(check):           # the owner's own type, which must stay what it is
        def ended():
            return check.cancelled
    elif check is not None:
        options["cancellation_check"] = check = _Callback(check)

        def ended():
            return check.ended
    else:
        def ended():
            return False
    started, first = perf_counter(), Attempt()
    try:
        return once(target_size, **options, _seam_attempt=first)
    except limit:                               # about the number of elements; Automatic has its own answer
        raise
    except anymesher.errors.MeshError as refusal:
        if "maximum_estimated_elements=" in str(refusal):       # the same limit, from the plan: no type of its own
            raise
        refused = () if ended() or not project.beam_edges else first.seams()
        first.generated()                       # do not hold that model during the second pass
        if not refused or first.state != (project.geometry, project.geometry.revision, project.native_mesh_settings):
            # Nothing to leave out (the beams are known by now), or a callback has changed the model that was refused.
            raise
        budget = getattr(options.get("automation"), "max_seconds", None)
        deadline = None if budget is None else started + budget
        if deadline is not None and perf_counter() >= deadline:
            refusal.add_note(NO_TIME)
            raise
        handover = options.get("_plan_handover")
        if handover is not None:
            handover.other_policy()
        record = {"policy": RETRY_POLICY, "stored_policy": stored, "reason": str(refusal), "refusal": type(refusal).__name__}
        second = Attempt(refused, record, deadline)
        kept = {name: getattr(project, name) for name in (
            "_mesh_preparation_cache", "_mesh_preparation_qualification", "_last_mesh_preparation")}
        try:
            mesh = once(target_size, **options, _seam_attempt=second)
        except NothingGained:
            pass
        except OutOfTime:
            refusal.add_note(NO_TIME)
        except ValueError as error:
            if getattr(check, "answered", False):       # the mesher's recovery can drop the answer and go on to a refusal
                raise anymesher.errors.MeshError("mesh generation cancelled") from error
            if ended():
                raise
            # The user gets the refusal of the ordinary model.
            refusal.add_note(f"ANYfem also tried without seams at shared points: {type(error).__name__}: {error}")
        else:
            if not ended():                     # the mesher's recovery drops an answer of the callback
                project._last_mesh_execution["seam_retry"] = dict(record, refusal_seconds=perf_counter() - started)
                return mesh
            for name, value in kept.items():
                setattr(project, name, value)
        if check is not None and not ended():
            check("mesh generation")
        if ended():
            raise anymesher.errors.MeshError("mesh generation cancelled") from None
        raise
