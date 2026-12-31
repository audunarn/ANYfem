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

    from anygeometry import GeometryError

    from .model.regions import RegionError

    geometry, tied = project.geometry, set()
    if not project.beam_edges:
        return ()
    for connection in project.connections:
        try:
            targets = project.connection_targets(connection)
        except (GeometryError, RegionError, KeyError):          # out of date; the solve says so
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

    Not an end: a point where one beam goes on straight in the next line. Not listed: an end on some plate, and an end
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
        if not len(near) or _goes_on(geometry, vertex, beams[vertex]):
            continue
        distances = [(_distance(geometry, faces[row], position)[0], faces[row]) for row in near]
        if any(gap <= _reach(geometry, face) for gap, face in distances):
            continue
        close = sorted((gap, face) for gap, face in distances if gap < limit)
        if any(_meets(geometry, edge, vertex, face, limit) for edge in beams[vertex] for _gap, face in close):
            continue
        close = close or [(None, face) for gap, face in distances if gap != gap]
        if close:
            gap, face = close[0]
            names = {geometry.members[member].name for edge in beams[vertex] for member in geometry.members_using_edge(edge)}
            found.append(BeamEndGap(tuple(beams[vertex]), vertex, tuple(map(float, position)), face, gap,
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


def _reach(geometry: Any, face: int) -> float:
    """The distance up to which a point is on a plate: the model's own, as for connecting."""

    from anygeometry import Cone, Cylinder, Plane, Straight

    outline = geometry.faces[face]
    exact = isinstance(outline.surface, (Plane, Cylinder, Cone)) or all(
        isinstance(geometry.edges[use.edge].curve, Straight) for loop in (outline.loop, *outline.holes) for use in loop)
    return geometry.tolerance.length if exact else max(geometry.tolerance.length, _ITERATED)


def _distance(geometry: Any, face: int, position: np.ndarray) -> tuple[float, np.ndarray]:
    """The distance from a plate and the way to its nearest point; not a number where ANYgeometry cannot tell."""

    from anygeometry import GeometryError

    try:
        nearest, _uv, distance = geometry.project_to_face(face, position)
    except GeometryError:
        return np.nan, np.zeros(3)
    return float(distance), np.asarray(nearest, dtype=float) - position


def _goes_on(geometry: Any, vertex: int, edges: Sequence[int]) -> bool:
    """Whether the point is inside one beam drawn in two lines, that is straight there."""

    if len(edges) != 2:
        return False
    here = np.asarray(geometry.vertex_position(vertex), dtype=float)
    ways = []
    for edge in edges:
        step = _along(geometry, edge, vertex, np.array([1.0e-3]))[0] - here
        ways.append(step / np.linalg.norm(step))
    return float(ways[0] @ ways[1]) < -1.0 + 1.0e-4


def _along(geometry: Any, edge: int, vertex: int, parameters: np.ndarray) -> np.ndarray:
    """Points of a line, by the parameter from its end at ``vertex``."""

    from_start = geometry.edges[edge].start == vertex
    return np.asarray(geometry.sample_edge(edge, parameters if from_start else 1.0 - parameters), dtype=float)


def _meets(geometry: Any, edge: int, vertex: int, face: int, limit: float) -> bool:
    """Whether a beam reaches a plate before it leaves it: its end only sticks out by the gap."""

    length = float(geometry.edge_length(edge))
    steps, step = [], min(limit / 8, length / 8)
    while step < length:
        steps.append(step)
        step *= 1.5
    stations, reach = [0.0, *(step / length for step in steps), 1.0], _reach(geometry, face)

    def at(station):
        return _distance(geometry, face, _along(geometry, edge, vertex, np.array([station]))[0])

    last, before = 0.0, at(0.0)[1]
    for station in stations[1:]:
        distance, way = at(station)
        if distance <= reach:
            return True
        if float(before @ way) < 0:             # on the other side of the plate now, or only past its corner
            low, high = last, station
            for _ in range(80):
                third = (high - low) / 3
                if at(low + third)[0] <= at(high - third)[0]:
                    high -= third
                else:
                    low += third
            if at((low + high) / 2)[0] <= 10 * reach:
                return True
        if not distance < limit:
            return False
        last, before = station, way
    return False
