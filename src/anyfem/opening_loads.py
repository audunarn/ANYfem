"""What a line load loses where an opening takes the plate away from its edge.

ANYgeometry tags the parts of a cut plate edge that lie in the opening (``cut_opening_edge``).  Without a beam or another plate
there is nothing there for a load to act on: the solver build leaves these parts out, and the total load is less than before the cut.  That is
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
    several: bool = False                                        # ``case`` names more than one

    @property
    def force(self) -> float:
        """The part of the load that is not applied, in N."""
        return self.length*self.per_length*abs(self.factor)

    def __str__(self) -> str:
        which = f"line {self.edges[0]}" if len(self.edges) == 1 else "lines " + ", ".join(map(str, self.edges))
        plural = "s" if self.several else ""
        times = "" if self.factor == 1.0 else f", times {self.factor:g},"
        if self.length >= self.whole:
            return (f"the line load of {self.per_length:g} N/m{times} in load case{plural} {self.case} acts on nothing: "
                    f"all of its {self.whole:.4g} m lies in an opening ({which})")
        return (f"{self.length:.4g} m of the {self.whole:.4g} m of the line load of {self.per_length:g} N/m{times} "
                f"in load case{plural} {self.case} lies in an opening ({which}): {self.force:.4g} N of {self.whole*self.per_length*abs(self.factor):.4g} N is not applied")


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
    """What the line loads of one load case or combination lose, with the factors that it is built with.

    It is kept apart from the solver's load case, which some solver routes accept only as it is defined.  A load that several
    load cases of a combination share, as the steps of a series do, counts once, with the sum of what they put on the edge.
    """

    def __init__(self, project: Any, known: dict[Any, LostLineLoad | None] | None = None):
        self._project = project
        self._known = {} if known is None else known
        #: by the load and its place: the lost part, and the force per length, factor and load case of each use
        self._found: dict[Any, tuple[LostLineLoad, list[tuple[np.ndarray, float, str]]]] = {}

    def note(self, case: str, load: Any, factor: float) -> None:
        if "openings" not in self._known:
            self._known["openings"] = _openings(self._project)
        if not self._known["openings"]:
            return
        place = load.region, load.ref                            # the geometry is looked at once for each place of a load
        if place not in self._known:
            from .load_assignment import attribute_targets

            self._known[place] = lost_part(self._project, case, load, attribute_targets(self._project, load))
        if self._known[place] is None:
            return
        _found, uses = self._found.setdefault((load.id, place), (replace(self._known[place], load_id=load.id), []))
        uses.append((np.asarray(load.force_per_length, dtype=float), float(factor), case))

    def take(self, other: LostWhenBuilt, factor: float) -> None:
        """Add what ``other`` loses, times ``factor``."""
        for key, (found, uses) in other._found.items():
            self._found.setdefault(key, (found, []))[1].extend((force, factor*each, case) for force, each, case in uses)

    def items(self) -> tuple[LostLineLoad, ...]:
        made = []
        for found, uses in self._found.values():
            forces, factors, cases = zip(*uses)
            if all(np.array_equal(force, forces[0]) for force in forces):
                force, factor = forces[0], sum(factors)
            else:                                                # a copy of the load with another size: together
                force, factor = sum(force*each for force, each in zip(forces, factors)), 1.
            made.append(replace(found, case=_names(cases), several=len(set(cases)) > 1, factor=factor,
                                per_length=float(np.linalg.norm(force))))
        return tuple(lost for lost in made if lost.force)

    def warning(self) -> str | None:
        """The same as one text, or None."""
        return "; ".join(map(str, self.items())) or None


def _names(cases: Iterable[str]) -> str:
    names = list(dict.fromkeys(cases))
    if len(names) > 4:
        names = [*names[:3], f"{len(names)-3} more"]
    return " and ".join([", ".join(names[:-1]), names[-1]] if len(names) > 1 else names)


class LostInCases:
    """The same for a batch or stream of load cases."""

    def __init__(self, project: Any):
        self._project = project
        self._known: dict[Any, LostLineLoad | None] = {}
        self._largest: dict[str, LostLineLoad] = {}
        self._told: set[tuple[str, Any]] = set()
        self._news: list[str] = []
        self.latest: LostWhenBuilt | None = None                 # what the case that was added last loses

    def again(self) -> LostInCases:
        """For another run over the same project: everything is told again."""
        made = LostInCases(self._project)
        made._known = self._known
        return made

    def one_case(self) -> LostWhenBuilt:
        return LostWhenBuilt(self._project, self._known)

    def add(self, made: LostWhenBuilt, source: Any) -> str | None:
        """Take over what one case lost, and return it as a text.  ``source``: the steps of one series have the same."""
        self.latest = made
        for lost in made.items():
            if lost.load_id not in self._largest or lost.force > self._largest[lost.load_id].force:
                self._largest[lost.load_id] = lost
            if (lost.load_id, source) not in self._told:
                self._told.add((lost.load_id, source))
                self._news.append(str(lost))
        return made.warning()

    def news(self) -> tuple[str, ...]:
        """What has not been told yet: one text for each line load in each load case, combination or series."""
        news, self._news = tuple(self._news), []
        return news

    def warning(self) -> str | None:
        """One text for the batch: for each line load the case that loses most of it."""
        return "; ".join(map(str, self._largest.values())) or None


def told_warnings(info: Any) -> tuple[str, ...]:
    """The warnings that a solution, or the summary of a saved one, carries for its reader."""
    return tuple(str(info[key]) for key in ("load_warning", "mesh_warning") if info and info.get(key))


def lost_load_warning(project: Any) -> str | None:
    """``lost_line_loads`` as one text, or None."""
    return "; ".join(map(str, lost_line_loads(project))) or None
