"""What a line load loses where an opening takes the plate away from its edge.

ANYgeometry tags the parts of a cut plate edge that lie in the opening (``cut_opening_edge``).  Without a beam there is nothing
there for a load to act on: the solver build leaves these parts out, and the total load is less than before the cut.  That is
told to the user wherever the load or the cut is shown.
"""
from __future__ import annotations

from dataclasses import dataclass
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

    def __str__(self) -> str:
        which = f"line {self.edges[0]}" if len(self.edges) == 1 else "lines " + ", ".join(map(str, self.edges))
        if self.length >= self.whole:
            return (f"the line load of {self.per_length:g} N/m in load case {self.case} acts on nothing: all of its {self.whole:.4g} m "
                    f"lies in an opening ({which})")
        return (f"{self.length:.4g} m of the {self.whole:.4g} m of the line load of {self.per_length:g} N/m in load case {self.case} lies in "
                f"an opening ({which}): {self.length*self.per_length:.4g} N of {self.whole*self.per_length:.4g} N is not applied")


def lost_line_loads(project: Any, cases: Iterable[str] | None = None) -> tuple[LostLineLoad, ...]:
    """The line loads of these load cases, or of all, that lose a part to openings."""
    if project is None or project.mesh_only or OPENING_TAG not in {tag for tags in project.geometry.tags.values() for tag in tags}:
        return ()
    from .load_assignment import attribute_targets

    made = []
    for name in (project.load_cases if cases is None else cases):
        for load in project.load_cases[name].line_loads:
            try:
                targets = attribute_targets(project, load)
            except (KeyError, ValueError):                       # the check of the model names a load without a place
                continue
            edges = [target for target in targets if isinstance(target, EntityRef) and target.kind == "edge"]
            gone = [target.id for target in edges if in_opening(project, target)]
            if gone:
                length = {target.id: project.geometry.edge_length(target.id) for target in edges}
                made.append(LostLineLoad(name, load.id, tuple(gone), sum(length[edge] for edge in gone), sum(length.values()),
                                         float(np.linalg.norm(load.force_per_length))))
    return tuple(made)


def told_warnings(info: Any) -> tuple[str, ...]:
    """The warnings that a solution, or the summary of a saved one, carries for its reader."""
    return tuple(str(info[key]) for key in ("load_warning", "mesh_warning") if info and info.get(key))


def lost_load_warning(project: Any, cases: Iterable[str] | None = None) -> str | None:
    """The same as one text, or None."""
    lost = lost_line_loads(project, cases)
    return "; ".join(map(str, lost)) if lost else None
