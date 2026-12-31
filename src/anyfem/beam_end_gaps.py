"""Beam ends that stop a small gap off a plate: listed as a warning, never moved or connected (owner decision 332(d)).

A beam is connected to a plate only where it is on it. An end that is off by a fraction of a millimetre looks connected
on the screen and hangs free in the calculation. The model is read only; the distances are ANYgeometry's."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Sequence

import numpy as np

#: A larger gap than this (metres) is taken as meant.
GAP_LIMIT = 1.0e-3
#: Beam ends named in one message; the others are counted.
ENDS_NAMED = 10
#: On other surfaces than those of ``_reach`` the nearest point is found by iteration: a smaller distance is none.
_ITERATED = 1.0e-7
#: Two lines go on straight where the cosine of their directions is below this (3 mrad, lines drawn to the millimetre).
_STRAIGHT = -1.0 + 5.0e-6


@dataclass(frozen=True)
class BeamEndGap:
    """One beam end: the lines of the beams that end there, its point, the nearest plate and the gap in metres.

    The gap is None where the distance to that plate could not be measured."""

    edges: tuple[int, ...]
    point: int
    position: tuple[float, float, float]
    face: int
    gap: float | None
    names: tuple[str, ...] = ()

    @property
    def text(self) -> str:
        place = ", ".join(f"{value:.6g}" for value in self.position)
        beams = "beam " + "".join(f"'{name}' " for name in self.names) + "on edge " + ", ".join(map(str, self.edges))
        gap = "distance not known" if self.gap is None else f"{self.gap * 1000:.3g} mm"
        return f"{beams}, end at point {self.point} ({place}): {gap} from face {self.face}"


def project_beam_end_gaps(project: Any, *, check: Callable[[], None] | None = None) -> tuple[BeamEndGap, ...]:
    """:func:`beam_end_gaps` of a project, without the points that a connection made by hand names, or a line of it."""

    geometry, tied = project.geometry, set()
    if not project.beam_edges:
        return ()
    for connection in project.connections:
        try:
            targets = project.connection_targets(connection)
        except Exception:           # a selection that is out of date or wrong: the solve says so, not this warning
            continue
        for target in targets:
            if target.kind == "vertex":
                tied.add(target.id)
            elif target.kind == "edge":
                tied.update((geometry.edges[target.id].start, geometry.edges[target.id].end))
    return tuple(item for item in beam_end_gaps(geometry, project.beam_edges, check=check) if item.point not in tied)


def beam_end_gaps(geometry: Any, beam_edges: Iterable[int], *, limit: float = GAP_LIMIT,
                  check: Callable[[], None] | None = None) -> tuple[BeamEndGap, ...]:
    """The beam ends that are off every plate, but less than ``limit`` from one; each with its nearest plate.

    Not an end: a line that goes on straight in the next one of the same beam, also where other beams end at that point. Not listed: an end on some plate, and an end
    whose beam meets that plate within the last piece in which it stays closer to it than ``limit``."""

    beams: dict[int, list[int]] = {}
    for edge_id in sorted(set(map(int, beam_edges))):
        edge = geometry.edges[edge_id]
        if edge.start != edge.end:
            beams.setdefault(edge.start, []).append(edge_id)
            beams.setdefault(edge.end, []).append(edge_id)
    on_outline = {vertex for face in geometry.faces.values() for loop in (face.loop, *face.holes) for use in loop
                  for vertex in (geometry.edges[use.edge].start, geometry.edges[use.edge].end)}
    ends = [vertex for vertex in sorted(beams) if vertex not in on_outline]
    boxes = {face: box for face in sorted(geometry.faces) if (box := geometry.conservative_face_bounds(face)) is not None}
    if not ends or not boxes:
        return ()
    faces, bounds = list(boxes), np.array(list(boxes.values()), dtype=float)
    found = []
    for vertex in ends:
        if check is not None:
            check()
        position = np.asarray(geometry.vertex_position(vertex), dtype=float)
        near = np.flatnonzero(np.all((bounds[:, :3] - limit <= position) & (position <= bounds[:, 3:] + limit), axis=1))
        if not len(near) or not (loose := _loose(geometry, vertex, beams[vertex])):
            continue
        distances = [(float(_distance(geometry, faces[row], position[None])[0][0]), faces[row]) for row in near]
        if any(gap <= _reach(geometry, face) for gap, face in distances):
            continue
        close = sorted((gap, face) for gap, face in distances if gap < limit)
        if any(_meets(geometry, edge, vertex, face, limit) for edge in beams[vertex] for _gap, face in close):
            continue
        close = close or [(None, face) for gap, face in distances if gap != gap]
        if close:
            gap, face = close[0]
            names = {geometry.members[member].name for edge in loose for member in geometry.members_using_edge(edge)}
            found.append(BeamEndGap(loose, vertex, tuple(map(float, position)), face, gap,
                                    tuple(sorted(filter(None, names)))))
    return tuple(found)


def beam_end_warning(gaps: Sequence[BeamEndGap], *, limit: float = GAP_LIMIT) -> str | None:
    """One message for all of them, or None."""

    if not gaps:
        return None
    named = "; ".join(item.text for item in gaps[:ENDS_NAMED])
    more = len(gaps) - ENDS_NAMED
    return (f"{len(gaps)} beam end(s) stop less than {limit * 1000:g} mm from a plate and are not connected to it: "
            + named + (f"; and {more} more" if more > 0 else ""))


def beam_end_summary(gaps: Sequence[BeamEndGap]) -> dict[str, Any]:
    """The entries of a mesh summary: the message, and every end. Empty without such an end."""

    return {"beam_end_warning": beam_end_warning(gaps), "beam_end_gaps": [item.text for item in gaps]} if gaps else {}


def _reach(geometry: Any, face: int) -> float:
    """The distance up to which a point is on a plate: the model's own, as for connecting."""

    from anygeometry import Cone, Cylinder, Plane, Straight

    outline = geometry.faces[face]
    exact = isinstance(outline.surface, (Plane, Cylinder, Cone)) or all(
        isinstance(geometry.edges[use.edge].curve, Straight) for loop in (outline.loop, *outline.holes) for use in loop)
    return geometry.tolerance.length if exact else max(geometry.tolerance.length, _ITERATED)


def _distance(geometry: Any, face: int, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The distances of points from a plate and the ways to its nearest points; not a number where ANYgeometry cannot tell."""

    from anygeometry import GeometryError

    try:
        nearest, _uv, distances = geometry.project_to_face_many(face, positions)
    except GeometryError:
        return np.full(len(positions), np.nan), np.zeros((len(positions), 3))
    return np.asarray(distances, dtype=float), np.asarray(nearest, dtype=float) - positions


def _loose(geometry: Any, vertex: int, edges: Sequence[int]) -> tuple[int, ...]:
    """The lines that end at the point: without each two that go on straight there as one beam drawn in two lines."""

    if len(edges) < 2:
        return tuple(edges)
    owners = {edge: frozenset(geometry.members_using_edge(edge)) for edge in edges}
    here = np.asarray(geometry.vertex_position(vertex), dtype=float)
    ways = {}
    for edge in edges:
        step = _along(geometry, edge, vertex, np.array([1.0e-3]))[0] - here
        ways[edge] = step / np.linalg.norm(step)
    left = list(edges)
    for first in edges:
        for second in left:
            if (first in left and first < second and owners[first] == owners[second]
                    and float(ways[first] @ ways[second]) < _STRAIGHT):
                left = [edge for edge in left if edge not in (first, second)]
                break
    return tuple(left)


def _along(geometry: Any, edge: int, vertex: int, parameters: np.ndarray) -> np.ndarray:
    """Points of a line, by the parameter from its end at ``vertex``."""

    from_start = geometry.edges[edge].start == vertex
    return np.asarray(geometry.sample_edge(edge, parameters if from_start else 1.0 - parameters), dtype=float)


def _meets(geometry: Any, edge: int, vertex: int, face: int, limit: float) -> bool:
    """Whether a beam reaches a plate before it leaves it: its end only sticks out by the gap."""

    from anygeometry import Straight

    length = float(geometry.edge_length(edge))
    # The distance along a straight line has one dip for each part of the plate; few places are enough to see it.
    growth = 3.0 if isinstance(geometry.edges[edge].curve, Straight) else 1.5
    steps, step = [0.0], min(limit / 8, length / 8)
    while step < length:
        steps.append(step / length)
        step *= growth
    stations, reach = np.array([*steps, 1.0]), _reach(geometry, face)

    def at(places):
        return _distance(geometry, face, _along(geometry, edge, vertex, places))

    distances, ways = at(stations)
    leaves = np.flatnonzero(~(distances < limit))
    last = int(leaves[0]) if len(leaves) else len(stations) - 1
    if np.any(distances[:last + 1] <= reach):
        return True
    for row in range(last):
        other_side = float(ways[row] @ ways[row + 1]) < 0
        nearest = row and distances[row] <= min(distances[row - 1], distances[row + 1]) < max(
            distances[row - 1], distances[row + 1]) - reach
        if not (other_side or nearest):
            continue
        low, high = stations[row - 1 if nearest else row], stations[row + 1]
        while (high - low) * length > reach / 4:
            places = np.linspace(low, high, 9)
            close = int(np.argmin(at(places)[0]))
            step, (low, high) = high - low, (places[max(close - 1, 0)], places[min(close + 1, 8)])
            if not high - low < step:
                break
        if at(np.array([(low + high) / 2]))[0][0] <= 10 * reach:
            return True
    return False
