"""Beam ends that stop a small gap off a plate: listed as a warning, never moved or connected (owner decision 332(d)).

A beam is connected to a plate only where it is on it. An end that is off by a fraction of a millimetre looks connected
on the screen and hangs free in the calculation. The model is read only; the distances are ANYgeometry's."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

#: A larger gap than this (metres) is taken as meant.
GAP_LIMIT = 1.0e-3
#: A beam that is on the plate this close to its end (metres) is joined there: its end only sticks out.
NEAR_END = 0.1
#: Points with such beam ends that one message names; the other ends are counted.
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

    if not getattr(project, "beam_edges", None):
        return ()
    geometry, tied = project.geometry, set()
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

    Not an end: a line that goes on straight in the next one of the same beam, also where other beams end at that point.
    Not listed: an end on some plate, and one of a beam that is on that plate within ``NEAR_END`` of the end. Each beam
    of a joint counts by itself."""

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
    positions = np.array([geometry.vertex_position(vertex) for vertex in ends], dtype=float)
    measured: dict[int, list[tuple[float, int]]] = {}
    on_plate = np.zeros(len(ends), dtype=bool)
    for face, box in zip(faces, bounds):
        if check is not None:
            check()
        near = np.flatnonzero(~on_plate & np.all((box[:3] - limit <= positions) & (positions <= box[3:] + limit), axis=1))
        if len(near):
            near = near[_over(geometry, face, positions[near], limit)]
        if len(near):
            distances = _distance(geometry, face, positions[near])[0]
            on_plate[near[distances <= _reach(geometry, face)]] = True
            for row, gap in zip(near, distances):
                if not gap >= limit:                        # also where it is not known
                    measured.setdefault(int(row), []).append((float(gap), face))
    found = []
    for row, distances in sorted(measured.items()):
        if check is not None:
            check()
        vertex, position = ends[row], positions[row]
        if on_plate[row]:
            continue
        ending = [edge for edge in beams[vertex] if _goes_on(geometry, vertex, edge, beams[vertex]) is None]
        close = sorted((gap, face) for gap, face in distances if gap < limit)
        unknown = next(((None, face) for gap, face in distances if gap != gap), None)
        nearest: dict[tuple[float | None, int], list[int]] = {}
        for edge in ending:
            first = next((item for item in close if not _meets(geometry, edge, vertex, item[1], beams)), unknown)
            if first is not None:
                nearest.setdefault(first, []).append(edge)
        for (gap, face), loose in nearest.items():
            names = {geometry.members[member].name for edge in loose for member in geometry.members_using_edge(edge)}
            found.append(BeamEndGap(tuple(loose), vertex, tuple(map(float, position)), face, gap,
                                    tuple(sorted(filter(None, names)))))
    return tuple(found)


def beam_end_warning(gaps: Sequence[BeamEndGap], *, limit: float = GAP_LIMIT) -> str | None:
    """One message for all of them, or None."""

    if not gaps:
        return None
    named = "; ".join(item.text for item in gaps[:ENDS_NAMED])
    more = sum(len(item.edges) for item in gaps[ENDS_NAMED:])
    return (f"{sum(len(item.edges) for item in gaps)} beam end(s) stop less than {limit * 1000:g} mm from a plate without touching it there: "
            + named + (f"; and {more} more" if more > 0 else ""))


def beam_end_summary(gaps: Sequence[BeamEndGap]) -> dict[str, Any]:
    """The entries of a mesh summary: the message, and every end. Empty without such an end."""

    return {"beam_end_warning": beam_end_warning(gaps), "beam_end_gaps": [item.text for item in gaps]} if gaps else {}


def beam_end_record(app: Any, record: Any = None) -> Any:
    """The mesh record whose warning is shown: of a mesh kept for inspection, also after a later job; else ``record``."""

    kept = getattr(app, "_inspection_mesh", None)
    if kept is None:
        return record
    return app.project.mesh_records.get(next((key for key, mesh in app._meshes.items() if mesh is kept), None), record)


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


def _goes_on(geometry: Any, vertex: int, edge: int, edges: Iterable[int]) -> int | None:
    """The line in which a beam goes on at a point: another of its member, or without one a line that goes on straight."""

    owners = set(geometry.members_using_edge(edge))
    others = [line for line in edges if line != edge and set(geometry.members_using_edge(line)) == owners]
    if owners or not others:
        return min(others, default=None)
    here = np.asarray(geometry.vertex_position(vertex), dtype=float)

    def way(line):
        step = _along(geometry, line, vertex, np.array([1.0e-3]))[0] - here
        return step / np.linalg.norm(step)

    straight, best = min((float(way(edge) @ way(line)), line) for line in others)
    return best if straight < _STRAIGHT else None


def _along(geometry: Any, edge: int, vertex: int, parameters: np.ndarray) -> np.ndarray:
    """Points of a line, by the parameter from its end at ``vertex``."""

    from_start = geometry.edges[edge].start == vertex
    return np.asarray(geometry.sample_edge(edge, parameters if from_start else 1.0 - parameters), dtype=float)


def _flat(geometry: Any, face: int) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """The starts and ends of the sides of a flat plate with straight sides, and its normal; else None."""

    from anygeometry import Straight

    plate = geometry.faces[face]
    lines = [geometry.edges[use.edge] for loop in (plate.loop, *plate.holes) for use in loop]
    if not all(isinstance(line.curve, Straight) for line in lines):
        return None
    starts, ends = (np.array([geometry.vertex_position(getattr(line, end)) for line in lines], dtype=float)
                    for end in ("start", "end"))
    middle = starts.mean(axis=0)
    normal = np.linalg.svd(starts - middle, full_matrices=True)[2][2]
    off = np.abs((np.concatenate([starts, ends]) - middle) @ normal).max()
    return (starts, ends, normal) if off <= geometry.tolerance.length else None


def _over(geometry: Any, face: int, positions: np.ndarray, limit: float) -> np.ndarray:
    """Which points can be close to a plate: for a flat one those near the rectangle around it, along its longest side.

    An opening does not matter. An arc lies within the distance of two of its points from them."""

    from anygeometry import Arc, Straight

    everything = np.ones(len(positions), dtype=bool)
    places, spread, longest = [], 0.0, np.zeros(3)
    for use in geometry.faces[face].loop:
        curve = geometry.edges[use.edge].curve
        if not isinstance(curve, (Straight, Arc)):
            return everything
        points = np.asarray(geometry.sample_edge(use.edge, np.linspace(0.0, 1.0, 2 if isinstance(curve, Straight) else 17)), dtype=float)
        steps = np.diff(points, axis=0)
        if isinstance(curve, Arc):
            spread = max(spread, float(np.linalg.norm(steps, axis=1).max()))
        longest = max(longest, steps[0], key=np.linalg.norm)
        places.append(points)
    corners = np.concatenate(places)
    middle = corners.mean(axis=0)
    normal = np.linalg.svd(corners - middle, full_matrices=True)[2][2]
    if np.abs((corners - middle) @ normal).max() > geometry.tolerance.length:
        return everything
    along = longest / np.linalg.norm(longest)
    axes = np.array([along, np.cross(normal, along), normal])
    corners, places, room = corners @ axes.T, positions @ axes.T, limit + np.array([spread, spread, 0.0])
    return np.all((corners.min(axis=0) - room <= places) & (places <= corners.max(axis=0) + room), axis=1)


def _meets(geometry: Any, edge: int, vertex: int, face: int, beams: Mapping[int, Sequence[int]]) -> bool:
    """Whether a beam is on a plate somewhere within ``NEAR_END`` of its end at the point ``vertex``."""

    left, passed = NEAR_END, set()
    while edge is not None and left > 0 and edge not in passed:
        passed.add(edge)
        if _touches(geometry, edge, vertex, face, left):
            return True
        left -= float(geometry.edge_length(edge))
        vertex = geometry.edges[edge].end if geometry.edges[edge].start == vertex else geometry.edges[edge].start
        edge = _goes_on(geometry, vertex, edge, beams.get(vertex, ()))
    return False


def _touches(geometry: Any, edge: int, vertex: int, face: int, reach: float) -> bool:
    """Whether a line is on a plate within a length ``reach`` from its end at ``vertex``."""

    from anygeometry import Straight

    on_plate, flat = _reach(geometry, face), _flat(geometry, face)
    if flat is not None and isinstance(geometry.edges[edge].curve, Straight):
        # It comes onto the plate where it goes through the plane, or in the plane where it crosses a side.
        first, last = _along(geometry, edge, vertex, np.array([0.0, 1.0]))
        length = float(np.linalg.norm(last - first))
        way, (starts, ends, normal) = (last - first) / length, flat
        sides = ends - starts
        across = np.cross(way, sides)
        size = np.einsum("ij,ij->i", across, across)
        with np.errstate(divide="ignore", invalid="ignore"):
            places = np.append(np.einsum("ij,ij->i", np.cross(starts - first, sides), across) / size,
                               (starts[0] - first) @ normal / (way @ normal))
        places = places[(places >= 0) & (places <= min(length, reach))]
        return bool(len(places)) and bool(np.any(_distance(geometry, face, first + places[:, None] * way)[0] <= on_plate))

    # Another line or plate: close places by length, then the nearest point between them.
    parameters = np.linspace(0.0, 1.0, 513)
    points = _along(geometry, edge, vertex, parameters)
    lengths = np.append(0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1)))
    end = min(float(lengths[-1]), reach)
    steps = np.unique(np.concatenate([np.linspace(0.0, end, 41), end * 1.5 ** -np.arange(24.0)]))
    stations = np.interp(steps, lengths, parameters)

    def at(places):
        return _distance(geometry, face, _along(geometry, edge, vertex, places))

    distances, ways = at(stations)
    if np.any(distances <= on_plate):
        return True
    around = np.concatenate([[np.inf], distances, [np.inf]])
    for row in range(len(stations)):
        before, after = around[row], around[row + 2]
        other_side = row + 1 < len(stations) and float(ways[row] @ ways[row + 1]) < 0
        dip = distances[row] <= min(before, after) and max(
            value for value in (before, after) if value < np.inf) > distances[row] + on_plate
        if not (other_side or dip):
            continue
        low, high = stations[max(row - 1, 0) if dip else row], stations[min(row + 1, len(stations) - 1)]
        for _ in range(40):
            places = np.linspace(low, high, 9)
            found = at(places)[0]
            if np.any(found <= on_plate):
                return True
            close = int(np.argmin(found))
            low, high = places[max(close - 1, 0)], places[min(close + 1, 8)]
            if (high - low) * lengths[-1] <= on_plate / 4:
                break
        if at(np.array([(low + high) / 2]))[0][0] <= 10 * on_plate:
            return True
    return False
