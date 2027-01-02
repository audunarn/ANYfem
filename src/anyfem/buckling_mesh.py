"""The setting "mesh for buckling": enough elements in every plate panel that can be checked.

A buckling check needs to know how the stress varies over a panel, thus at least two rows of elements each way.  Where a
side of such a panel would get one element, it gets two; no other size is asked for.  Panels that are refused for another
reason (an opening, a free edge, ...) ask for nothing, and neither does a side that has two elements or more already.

Every way of the mesher to divide an edge begins with its length over the element size, rounded, and only makes it finer.
Only a side that rounds to one is therefore asked for.  The mesher's own solution with a minimum of two there tells how many
elements it gets.  Opposite sides of a plate have the same number, so the sides opposite to it follow, from plate to plate.
Numbers of divisions that the user gave stay as they are.

The SmartMapped method takes one element size only.  There the whole model gets the size that gives the shortest side two.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["BucklingDivisions", "buckling_divisions", "checkable_panels"]

ROWS = 2
#: Of the length of a side, for a point on it: rounding only.
ON_SIDE = 1e-9


@dataclass(frozen=True)
class BucklingDivisions:
    edges: dict                             # prepared edge -> number of elements
    panels: tuple[int, ...] = ()            # that asked for them
    checkable: int = 0
    kept: tuple[int, ...] = ()              # panels left with one row, because the user gave the number of elements
    problem: str = ""                       # why the setting could not do anything
    size: float | None = None               # element size that does the same, used everywhere

    def record(self, local=True) -> dict:
        """What was done; ``local``: on single edges, else by a smaller element size in the whole model."""
        everywhere = self.size if self.edges and not local else None
        return {"edges": len(self.edges) if local else 0, "size_everywhere": everywhere, "panels": len(self.panels), "checkable": self.checkable,
                "kept_by_user": len(self.kept), "problem": self.problem}


def checkable_panels(project, panels):
    """Numbers of the panels that the buckling check accepts without loads, and the frames of all.

    The very check is asked, so that both always agree.  A reason that comes from the loads is not known here.
    """
    from .panel_buckling import PanelLoads, check_panels, panel_frames
    from .panel_mesh import MeshPanels, attributes
    count = len(panels)
    found = MeshPanels(tuple(panels), ((),) * count, ("",) * count, attributes=attributes(project))
    frames = panel_frames(project, found)
    nothing = np.zeros((count, 1))
    results = check_panels(project, found, frames, PanelLoads(nothing, nothing, nothing, nothing, np.zeros((4, 2, count, 1)), ((),) * count))
    return tuple(number for number, (result,) in enumerate(results) if result.use is not None), frames


def buckling_divisions(project, geometry, prepared, target_size, refinements=(), overrides=None, *, mapped=False, growth=None) -> BucklingDivisions:
    """Divisions of the prepared edges that give each checkable panel two rows of elements each way.

    ``mapped``: the mesher is told to map every plate, and then balances the sides of a plate more strictly.
    ``growth``: the largest ratio of neighbouring elements, where the way of meshing has such a limit.
    """
    from anygeometry import Plane
    from anymesher.refinement import SizeField
    from anymesher.seeding import SeedingConflict, edge_demand, solve_seeding
    if prepared is None or prepared.problem:
        return BucklingDivisions({}, problem="the mesh was made without panels" if prepared is None else prepared.problem)
    numbers, frames = checkable_panels(project, prepared.panels)
    single = {}                             # panel -> its sides that are one edge
    for number in numbers:
        if prepared.faces[number] and not prepared.reasons[number]:
            single[number] = _single_edges(geometry, prepared.faces[number], frames[number])
    asked = {edge for edges in single.values() for edge in edges}
    given = dict(overrides or {})
    field = SizeField(geometry, target_size, tuple(refinements), active_faces=tuple(geometry.faces))
    short = [edge for edge in sorted(asked - set(given)) if round(edge_demand(geometry, edge, field)) < ROWS]
    if not short:
        return BucklingDivisions({}, checkable=len(numbers), kept=_one_row(single, given))
    flat = () if mapped else tuple(face.id for face in geometry.faces.values() if isinstance(face.surface, Plane))
    try:
        found = solve_seeding(geometry, size_field=field, overrides=given, minimum_divisions=dict.fromkeys(short, ROWS),
                              maximum_adjacent_growth=growth, localized_structured_face_ids=flat).divisions
    except SeedingConflict as refusal:
        return BucklingDivisions({}, checkable=len(numbers), problem=f"the divisions could not be found: {refusal}")
    edges = {edge: int(found[edge]) for edge in sorted(_followers(geometry, short) - set(given))}
    kept = _one_row(single, found)
    return BucklingDivisions(edges, tuple(number for number, own in single.items() if set(short) & set(own) and number not in kept), len(numbers), kept,
                             size=min(geometry.edge_length(edge) for edge in short) / ROWS)


def _followers(geometry, edges):
    """The edges, and all that lie opposite to one of them on a plate with four sides, again and again."""
    pairs, users = [], {}
    for face in geometry.faces.values():
        if len(face.corners) == 4 and not face.holes:
            sides = [tuple(item.edge for item in side) for side in face.sides()]
            pairs += (sides[0] + sides[2], sides[1] + sides[3])
    for number, pair in enumerate(pairs):
        for edge in pair:
            users.setdefault(edge, []).append(number)
    reached, waiting = set(edges), list(edges)
    while waiting:
        for number in users.pop(waiting.pop(), ()):
            new = set(pairs[number]) - reached
            reached |= new
            waiting += new
    return reached


def _one_row(single, divisions):
    return tuple(number for number, edges in single.items() if any(divisions.get(edge, ROWS) < ROWS for edge in edges))


def _single_edges(geometry, faces, frame):
    """The sides of a panel that consist of one edge."""
    uses = {}
    for face in faces:
        for item in geometry.faces[face].loop:
            uses[item.edge] = uses.get(item.edge, 0) + 1
    if frame.cylinder is not None and frame.cylinder.straight is not None:
        return _single_edges_of_strip(geometry, [edge for edge, count in uses.items() if count == 1], frame)
    sides = {}
    for edge, count in uses.items():
        if count > 1:                       # between two parts of the panel
            continue
        ends = frame.unrolled(geometry.sample_edge(edge, np.array([0., 1.]))) - frame.origin
        for name, direction, size in (("across", frame.across, frame.width), ("along", frame.along, frame.length)):
            for place in (0., size):
                if np.abs(ends @ direction - place).max() <= ON_SIDE * max(frame.length, frame.width):
                    sides.setdefault((name, bool(place)), []).append(edge)
    return tuple(edges[0] for edges in sides.values() if len(edges) == 1)


def _single_edges_of_strip(geometry, edges, frame):
    """The same with slanted ends, which are at no one place along the axis: an edge there belongs to the end on its side of the plate's middle."""
    places = {edge: (frame.unrolled(geometry.sample_edge(edge, np.array([0., 1.]))) - frame.origin) @ np.column_stack([frame.along, frame.across / frame.width])
              for edge in edges}
    straight = [[edge for edge in edges if np.abs(places[edge][:, 1] - side).max() <= ON_SIDE] for side in (0., 1.)]
    if not all(straight):
        return ()
    first, last = (np.concatenate([places[edge][:, 0] for edge in side]) for side in straight)
    first, last = (first.min() + first.max()) / 2, (last.min() + last.max()) / 2
    ends = [], []
    for edge in set(edges) - set(straight[0]) - set(straight[1]):
        along, across = places[edge].mean(axis=0)
        ends[int(along > first + (last - first) * across)].append(edge)
    return tuple(side[0] for side in (*straight, *ends) if len(side) == 1)
