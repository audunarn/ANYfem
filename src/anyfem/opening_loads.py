"""What a line load loses where an opening takes the plate away from its edge.

ANYgeometry tags the parts of a cut plate edge that lie in the opening (``cut_opening_edge``).  Without a beam there is nothing
there for a load to act on: the solver build leaves these parts out, and the total load is less than before the cut.  That is
told to the user wherever the load or the cut is shown.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Iterable

import numpy as np

from anygeometry import EntityRef

OPENING_TAG = "cut_opening_edge"


def in_opening(project: Any, target: Any) -> bool:
    """An edge part in an opening that bounds no plate and carries no beam."""
    geometry = project.geometry
    return (isinstance(target, EntityRef) and target.kind == "edge" and OPENING_TAG in geometry.tags_for(target)
            and not geometry.faces_using_edge(target.id) and target.id not in project.edge_sections)


@dataclass(frozen=True)
class LostLineLoad:
    """The part of one line load that lies in openings."""

    case: str
    load_id: str
    edges: tuple[int, ...]
    length: float
    whole: float
    per_length: float
    factor: float = 1.0

    @property
    def force(self) -> float:
        """The part of the load that is not applied, in N."""
        return self.length*self.per_length*abs(self.factor)

    def __str__(self) -> str:
        which = f"line {self.edges[0]}" if len(self.edges) == 1 else "lines " + ", ".join(map(str, self.edges))
        times = "" if self.factor == 1.0 else f", times {self.factor:g},"
        if self.length >= self.whole:
            return (f"the line load of {self.per_length:g} N/m{times} in load case {self.case} acts on nothing: all of its {self.whole:.4g} m "
                    f"lies in an opening ({which})")
        return (f"{self.length:.4g} m of the {self.whole:.4g} m of the line load of {self.per_length:g} N/m{times} in load case {self.case} lies "
                f"in an opening ({which}): {self.force:.4g} N of {self.whole*self.per_length*abs(self.factor):.4g} N is not applied")


def _openings(project: Any) -> bool:
    return project is not None and not project.mesh_only and any(OPENING_TAG in tags for tags in project.geometry.tags.values())


def lost_part(project: Any, case: str, load: Any, targets: Iterable[Any], factor: float = 1.0) -> LostLineLoad | None:
    """What a line load on ``targets`` loses, times the factor that the load case, combination or time gives it."""
    edges = [target for target in targets if isinstance(target, EntityRef) and target.kind == "edge"]
    gone = [target.id for target in edges if in_opening(project, target)]
    if not gone or factor == 0.0:
        return None
    length = {target.id: project.geometry.edge_length(target.id) for target in edges}
    return LostLineLoad(case, load.id, tuple(gone), sum(length[edge] for edge in gone), sum(length.values()),
                        float(np.linalg.norm(load.force_per_length)), float(factor))


def lost_line_loads(project: Any) -> tuple[LostLineLoad, ...]:
    """The line loads of the project, as they are defined, that lose a part to openings."""
    if not _openings(project):
        return ()
    from .load_assignment import attribute_targets

    made = []
    for name, case in project.load_cases.items():
        for load in case.line_loads:
            try:
                made.append(lost_part(project, name, load, attribute_targets(project, load)))
            except (KeyError, ValueError):                       # the check of the model names a load without a place
                continue
    return tuple(item for item in made if item is not None)


class LostWhenBuilt:
    """What the line loads of the load cases that are built lose, with the factors they are built with.

    It is kept apart from the solver's load cases, which some solver routes accept only as they are defined.
    """

    def __init__(self, project: Any):
        self._project = project
        self._openings = _openings(project)
        self._known: dict[Any, LostLineLoad | None] = {}
        self._largest: dict[str, LostLineLoad] = {}
        self._told: set[str] = set()

    def note(self, case: str, load: Any, factor: float) -> None:
        if not self._openings:
            return
        key = load.region, load.ref                              # the geometry is looked at once for each place of a load
        if key not in self._known:
            from .load_assignment import attribute_targets

            self._known[key] = lost_part(self._project, case, load, attribute_targets(self._project, load))
        found = self._known[key]
        if found is None:
            return
        lost = replace(found, case=case, load_id=load.id, factor=float(factor),
                       per_length=float(np.linalg.norm(load.force_per_length)))
        self._add(lost)

    def _add(self, lost: LostLineLoad) -> None:
        if lost.load_id not in self._largest or lost.force > self._largest[lost.load_id].force:
            self._largest[lost.load_id] = lost

    def one_case(self) -> LostWhenBuilt:
        """For one load case of a batch; the geometry that has been looked at is shared."""
        made = LostWhenBuilt(self._project)
        made._known = self._known
        return made

    def add(self, other: LostWhenBuilt) -> None:
        for lost in other._largest.values():
            self._add(lost)

    def news(self) -> tuple[str, ...]:
        """One text for each line load that has not been told yet, for a stream of load cases."""
        new = [lost for identifier, lost in self._largest.items() if identifier not in self._told]
        self._told.update(lost.load_id for lost in new)
        return tuple(map(str, new))

    def warning(self) -> str | None:
        """The same as one text, or None; of the steps of a series the one that loses most."""
        return "; ".join(map(str, self._largest.values())) or None


def told_warnings(info: Any) -> tuple[str, ...]:
    """The warnings that a solution, or the summary of a saved one, carries for its reader."""
    return tuple(str(info[key]) for key in ("load_warning", "mesh_warning") if info and info.get(key))


def lost_load_warning(project: Any) -> str | None:
    """``lost_line_loads`` as one text, or None."""
    return "; ".join(map(str, lost_line_loads(project))) or None
