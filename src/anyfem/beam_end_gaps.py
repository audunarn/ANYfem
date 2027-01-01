"""Beam ends that stop a small gap off a plate, or are on it and not joined to it: listed, never moved or connected (owner decision 332(d)).

A beam is connected to a plate only where it is on it. An end that is off by a fraction of a millimetre looks connected
on the screen and hangs free in the calculation. So does one on a plate where ANYgeometry could not make the joint, as on a
plate whose corners are some nanometres off its own stored plane; that is read from the nodes of the finished mesh. The model is read only; the distances are ANYgeometry's."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
from anygeometry.entities import EntityRef

#: A larger gap than this (metres) is taken as meant.
GAP_LIMIT = 1.0e-3
#: A beam that is on the plate this close to its end (metres) is joined there: its end only sticks out.
NEAR_END = 0.1
#: Points with such beam ends that one message names; the other ends are counted.
ENDS_NAMED = 10
#: On other surfaces than flat ones, cylinders and cones the nearest point is found by iteration: a smaller distance is none.
_ITERATED = 1.0e-7
#: Places looked at along a beam beside a plate that is not flat, before the lowest of them decides. A curved beam with a
#: dip onto the plate between two places (a very short knot span) can be listed although it is on the plate.
_PLACES = 48
#: Two lines go on straight where they bend less than this (rad), as where one line was split. It is the same however long they are.
_STRAIGHT = 1.0e-4


@dataclass(frozen=True)
class BeamEndGap:
    """One beam end: the lines of the beams that end there and a name for each, its point, the nearest plate and the gap in metres.

    The gap is None where the distance to that plate could not be measured. ``joined`` is False for an end that is on the plate
    within the tolerance while the mesh has no node of a plate there for it."""

    edges: tuple[int, ...]
    point: int
    position: tuple[float, float, float]
    face: int
    gap: float | None
    names: tuple[str, ...] = ()
    joined: bool | None = None

    @property
    def text(self) -> str:
        place = ", ".join(f"{value:.6g}" for value in self.position)
        names = self.names or ("",) * len(self.edges)
        beams = ", ".join((f"beam '{name}'" if name else "beam") + f" on edge {edge}" for name, edge in zip(names, self.edges))
        if self.joined is False:
            return f"{beams}, end at point {self.point} ({place}): on face {self.face}, not joined"
        gap = "distance not known" if self.gap is None else f"{self.gap * 1000:.3g} mm"
        return f"{beams}, end at point {self.point} ({place}): {gap} from face {self.face}"


@dataclass(frozen=True)
class BeamEndsNotChecked:
    """In place of the ends: the check did not work, and why. A warning must not cost the mesh that it is about."""

    reason: str

    @property
    def text(self) -> str:
        return f"beam ends near plates were not checked: {self.reason}"


def checked_beam_end_gaps(project: Any, *, mesh: Any = None, check: Callable[[], None] | None = None) -> tuple[BeamEndGap | BeamEndsNotChecked, ...]:
    """:func:`project_beam_end_gaps` for a finished mesh: an error of it is an entry, but what ``check`` raises is raised."""

    stopped = []

    def ask() -> None:
        try:
            check()
        except BaseException:
            stopped.append(True)
            raise

    try:
        return project_beam_end_gaps(project, mesh=mesh, check=None if check is None else ask)
    except Exception as error:
        if stopped:
            raise
        return (BeamEndsNotChecked(f"{type(error).__name__}: {error}"),)


def project_beam_end_gaps(project: Any, *, mesh: Any = None, check: Callable[[], None] | None = None) -> tuple[BeamEndGap, ...]:
    """:func:`beam_end_gaps` of a project and :func:`unjoined_beam_ends` of its mesh, without those that a connection names.

    That is a connection made by hand, to the point or a line of it."""

    if not getattr(project, "beam_edges", None):
        return ()
    geometry, tied, held = project.geometry, set(), set()
    joined = None if mesh is None else _MeshJoints(geometry, project.beam_edges, mesh)
    found = beam_end_gaps(geometry, project.beam_edges, check=check, joined=joined)
    if joined is not None:
        found += unjoined_beam_ends(geometry, project.beam_edges, mesh, check=check, joined=joined)
    if not found or not project.connections:
        return found
    one = _in_one_place(geometry, geometry.vertices)
    points = {one[item.point] for item in found}
    lines, curves = _lines_through(geometry, sorted(points), one)
    among = [EntityRef("vertex", vertex) for vertex, first in one.items() if first in points]
    among += [EntityRef("edge", edge) for edge in sorted({*lines, *curves})]
    for connection in project.connections:
        if check is not None:
            check()
        try:
            targets = project.connection_targets(connection, among=among)
        except Exception:           # a selection that is out of date or wrong: the solve says so, not this warning
            continue
        for target in targets:
            if target.kind == "vertex":
                tied.add(one.get(target.id))
                held.add(None if mesh is None else mesh.node_of_vertex.get(target.id))
            elif target.kind == "edge":
                held.update(() if mesh is None else mesh.nodes_of_edge.get(target.id, ()))
                tied |= lines.get(target.id, set())
                for point in curves.pop(target.id, ()):         # measured only for a curve that a connection holds
                    if point not in tied and geometry.closest_edge_point(target.id, geometry.vertex_position(point))[2] <= _ITERATED:
                        tied.add(point)
                        lines.setdefault(target.id, set()).add(point)

    def loose(item, edge):
        # A connection holds the nodes of its points and lines. In a mesh a beam is held if its own end node is one of them.
        node = None if joined is None else joined.end_node(item.point, edge)
        return one[item.point] not in tied if node is None else node not in held

    return tuple(item if edges == item.edges else replace(item, edges=edges, names=_names(geometry, edges))
                 for item in found if (edges := tuple(edge for edge in item.edges if loose(item, edge))))


def _lines_through(geometry: Any, points: Sequence[int], one: Mapping[int, int]) -> tuple[dict[int, set[int]], dict[int, list[int]]]:
    """The lines that end at some of these points or go through them, with those points: the mesh has a node of the line there.

    And the curves that can go through others of them."""

    from anygeometry import Straight

    places = np.array([geometry.vertex_position(point) for point in points], dtype=float)
    through = {edge: {one[item.start], one[item.end]} & set(points) for edge, item in geometry.edges.items()}
    curves: dict[int, list[int]] = {}

    def away(known):
        start, way = known[:, 0, None], (known[:, 1] - known[:, 0])[:, None]
        share = np.clip(((places - start) * way).sum(axis=2) / np.maximum((way * way).sum(axis=2), 1.0e-300), 0.0, 1.0)
        return np.linalg.norm(start + share[..., None] * way - places, axis=2)

    straight = [edge for edge, item in geometry.edges.items() if isinstance(item.curve, Straight)]
    if straight:
        known = np.array([[geometry.vertex_position(geometry.edges[edge].start), geometry.vertex_position(geometry.edges[edge].end)]
                          for edge in straight], dtype=float)
        for row, column in zip(*np.nonzero(away(known) <= geometry.tolerance.length)):
            through[straight[row]].add(points[column])
    for edge in geometry.edges.keys() - set(straight):
        known = np.asarray(geometry.sample_edge(edge, np.linspace(0.0, 1.0, 17)), dtype=float)
        # A part of the curve is longer than its chord by no more than the whole is longer than all chords: so far it can be from it.
        chords = np.linalg.norm(np.diff(known, axis=0), axis=1)
        more = max(float(geometry.edge_length(edge)) - float(chords.sum()), 0.0) + 1.0e-6 * float(chords.sum())
        reach = np.sqrt((chords + more) ** 2 - chords ** 2)[:, None] / 2 + _ITERATED
        near = (away(np.stack([known[:-1], known[1:]], axis=1)) <= reach).any(axis=0)
        if rest := [points[column] for column in np.flatnonzero(near) if points[column] not in through[edge]]:
            curves[edge] = rest
    return {edge: at for edge, at in through.items() if at}, curves


def _in_one_place(geometry: Any, vertices: Iterable[int]) -> dict[int, int]:
    """For each point the lowest of those in the same place: they are one in the mesh, as where two lines were drawn apart."""

    from scipy.spatial import cKDTree

    vertices = sorted(vertices)
    one = {vertex: vertex for vertex in vertices}
    places = np.array([geometry.vertex_position(vertex) for vertex in vertices], dtype=float).reshape(-1, 3)
    for low, high in sorted(cKDTree(places).query_pairs(geometry.tolerance.length)):
        one[vertices[high]] = min(one[vertices[high]], one[vertices[low]])
    return one


def beam_end_gaps(geometry: Any, beam_edges: Iterable[int], *, limit: float = GAP_LIMIT,
                  check: Callable[[], None] | None = None, joined: _MeshJoints | None = None) -> tuple[BeamEndGap, ...]:
    """The beam ends that are off every plate, but less than ``limit`` from one; each with its nearest plate.

    Not an end: a line that goes on straight in the next one of the same beam, also where other beams end at that point.
    Not listed: an end on some plate, and one of a beam that is on that plate within ``NEAR_END`` of the end. Each beam
    of a joint counts by itself. With ``joined`` a beam that the mesh joins to a plate there counts as on it."""

    lines = sorted(set(map(int, beam_edges)))
    one = _in_one_place(geometry, {vertex for line in lines for vertex in (geometry.edges[line].start, geometry.edges[line].end)})
    beams: dict[int, list[int]] = {}
    for edge_id in lines:
        start, end = (one[vertex] for vertex in (geometry.edges[edge_id].start, geometry.edges[edge_id].end))
        if start != end:
            beams.setdefault(start, []).append(edge_id)
            beams.setdefault(end, []).append(edge_id)
    joints = _Joints(geometry, {vertex: beams.get(first, ()) for vertex, first in one.items()})
    on_outline = {vertex for face in geometry.faces.values() for loop in (face.loop, *face.holes) for use in loop
                  for vertex in (geometry.edges[use.edge].start, geometry.edges[use.edge].end)}
    ends = [vertex for vertex in sorted(beams) if vertex not in on_outline]
    boxes = {face: box for face in sorted(geometry.faces) if (box := geometry.conservative_face_bounds(face)) is not None}
    if not ends or not boxes:
        return ()
    faces, bounds = list(boxes), np.array(list(boxes.values()), dtype=float)
    positions = np.array([geometry.vertex_position(vertex) for vertex in ends], dtype=float)
    measured: dict[int, list[tuple[float, int]]] = {}
    plates: dict[int, _Plate] = {}
    on_plate = np.zeros(len(ends), dtype=bool)
    for face, box in zip(faces, bounds):
        if check is not None:
            check()
        near = np.flatnonzero(~on_plate & np.all((box[:3] - limit <= positions) & (positions <= box[3:] + limit), axis=1))
        if len(near):
            plates[face] = plate = _Plate(geometry, face)
            tight = None if plate.curved is None else plate.curved.box()
            if tight is not None:                               # the box above is that of the whole surface it is cut from
                near = near[np.all((tight[0] - limit <= positions[near]) & (positions[near] <= tight[1] + limit), axis=1)]
            distances = plate.distance(positions[near])[0]
            on_plate[near[distances <= plate.reach]] = True
            for row, gap in zip(near, distances):
                if gap != gap and plate.surely_off(positions[row], limit):
                    continue
                if not gap >= limit:                        # also where it is not known
                    measured.setdefault(int(row), []).append((float(gap), face))
    found = []
    for row, distances in sorted(measured.items()):
        if check is not None:
            check()
        vertex, position = ends[row], positions[row]
        if on_plate[row]:
            continue
        ending = [edge for edge in beams[vertex] if joints.goes_on(vertex, edge) is None]
        close = sorted((gap, face) for gap, face in distances if gap < limit)
        unknown = [(None, face) for gap, face in distances if gap != gap]
        nearest: dict[tuple[float | None, int, int], list[int]] = {}
        for edge in ending:
            line = geometry.edges[edge]                         # with its own point, where several are in one place
            point = line.start if _starts(geometry, edge, vertex) else line.end
            if joined is not None and joined.tip(point, edge):
                continue
            first = next((item for item in close if not (joined is not None and joined.near(point, edge, item[1]))
                          and not _meets(geometry, edge, vertex, plates[item[1]], joints)), None)
            for first in ([first] if first else []) + [item for item in unknown if joined is None or not joined.near(point, edge, item[1])]:
                nearest.setdefault((*first, point), []).append(edge)    # any whose distance is not known can be the nearest
        for (gap, face, point), loose in nearest.items():
            found.append(BeamEndGap(tuple(loose), point, tuple(map(float, position)), face, gap, _names(geometry, loose)))
    return tuple(found)


def _names(geometry: Any, edges: Sequence[int]) -> tuple[str, ...]:
    names = tuple("', '".join(sorted({geometry.members[member].name or f"Beam {member}" for member in geometry.members_using_edge(edge)}))
                  for edge in edges)
    return names if any(names) else ()


def unjoined_beam_ends(geometry: Any, beam_edges: Iterable[int], mesh: Any, *,
                       check: Callable[[], None] | None = None, joined: _MeshJoints | None = None) -> tuple[BeamEndGap, ...]:
    """The beam ends on a plate with elements whose own node is in no plate element, nor coupled to one.

    Not listed: an end whose beam has a node of that plate within ``NEAR_END`` of it."""

    joined = joined or _MeshJoints(geometry, beam_edges, mesh)
    loose = joined.loose()
    if not loose:
        return ()
    ends = sorted(loose)
    positions = np.array([geometry.vertex_position(vertex) for vertex in ends], dtype=float)
    nearest: dict[tuple[int, int], tuple[float, int]] = {}
    for face in sorted(geometry.faces):
        if check is not None:
            check()
        box = geometry.conservative_face_bounds(face) if mesh.elements_of_face.get(face) else None
        if box is None:
            continue
        box = np.array(box, dtype=float)
        near = np.flatnonzero(np.all((box[:3] - _ITERATED <= positions) & (positions <= box[3:] + _ITERATED), axis=1))
        if not len(near):
            continue
        plate = _Plate(geometry, face)
        for row, gap in zip(near, plate.distance(positions[near])[0]):
            if not gap <= plate.reach:
                continue
            for edge in loose[ends[row]]:
                if not joined.near(ends[row], edge, face):
                    nearest[int(row), edge] = min(nearest.get((int(row), edge), (math.inf, 0)), (float(gap), face))
    found: dict[tuple[int, int, float], list[int]] = {}
    for (row, edge), (gap, face) in sorted(nearest.items()):
        found.setdefault((row, face, gap), []).append(edge)
    return tuple(BeamEndGap(tuple(edges), ends[row], tuple(map(float, positions[row])), face, gap, _names(geometry, edges), joined=False)
                 for (row, face, gap), edges in found.items())


class _MeshJoints:
    """Where the elements of the beams are joined to plate elements: by a common node, or by a coupling to nodes of a plate.

    The beams are followed by their own elements: with an eccentricity these have other nodes than the line."""

    def __init__(self, geometry: Any, beam_edges: Iterable[int], mesh: Any) -> None:
        self._geometry, self._mesh, self._shells, self._coupled = geometry, mesh, mesh.shells, {}
        for item in mesh.couplings.values():                    # a node without weight takes no part
            if held := [int(node) for node, weight in zip(item.plate_nodes, item.weights) if weight]:
                self._coupled.setdefault(held[0], []).append((int(item.beam_node), held))
        self._plated = self._nodes_of(self._shells)
        self._faces: dict[int, set[int]] = {}
        self._close: dict[tuple[int, int], set[int]] = {}
        self._lines = [edge for edge in sorted(set(map(int, beam_edges)))
                       if any(element in mesh.beams for element in mesh.elements_of_edge.get(edge, ()))]
        self._one = one = _in_one_place(geometry, {vertex for line in self._lines
                                                   for vertex in (geometry.edges[line].start, geometry.edges[line].end)})
        beams: dict[int, list[int]] = {}
        for edge in self._lines:
            for vertex in {geometry.edges[edge].start, geometry.edges[edge].end}:
                beams.setdefault(one[vertex], []).append(edge)
        self._joints = _Joints(geometry, {vertex: beams[first] for vertex, first in one.items()})

    def _nodes_of(self, elements: Iterable[int]) -> set[int]:
        """The nodes of some plate elements, and the beam nodes that are coupled to these alone."""

        nodes = {int(node) for element in elements for node in self._shells.get(element, ())}
        return nodes | {beam_node for node in nodes & self._coupled.keys() for beam_node, held in self._coupled[node]
                        if nodes.issuperset(held)}

    def loose(self) -> dict[int, list[int]]:
        """The points where beams end without a joint, and the lines of these beams."""

        loose: dict[int, list[int]] = {}
        for edge in self._lines:
            start, end = self._geometry.edges[edge].start, self._geometry.edges[edge].end
            for vertex in (start, end) if self._one[start] != self._one[end] else ():
                if self._joints.goes_on(vertex, edge) is None and not self.tip(vertex, edge):
                    loose.setdefault(vertex, []).append(edge)
        return loose

    def tip(self, vertex: int, edge: int) -> bool:
        """Whether the end of a line is joined to some plate."""

        return self.end_node(vertex, edge) in self._plated

    def end_node(self, vertex: int, edge: int) -> int | None:
        """The node of the elements of a line at its end, if it has elements."""

        along = self._along(vertex, edge)
        return along[0][0] if along else None

    def near(self, vertex: int, edge: int, face: int) -> bool:
        """Whether a beam is joined to this plate within ``NEAR_END`` along it of its end, also in the lines in which it goes on."""

        if face not in self._faces:
            self._faces[face] = self._nodes_of(self._mesh.elements_of_face.get(face, ()))
        if (vertex, edge) not in self._close:
            close = self._close[vertex, edge] = set()
            left, passed, at, line, last = NEAR_END, set(), vertex, edge, None
            while line is not None and left > 0 and line not in passed:
                passed.add(line)
                along = self._along(at, line)
                if not along or last not in (None, along[0][0]):    # the mesh has no common node of the two lines
                    break
                last = along[-1][0]
                close |= {node for node, way in along if way <= left}
                left -= float(self._geometry.edge_length(line))
                at = self._geometry.edges[line].end if _starts(self._geometry, line, at) else self._geometry.edges[line].start
                line = self._joints.goes_on(at, line)
        return not self._faces[face].isdisjoint(self._close[vertex, edge])

    def _along(self, vertex: int, edge: int) -> list[tuple[int, float]]:
        """The nodes of the elements of a line from its end at ``vertex`` on, with the way to each."""

        nodes, links = self._mesh.nodes, {}
        for element in self._mesh.elements_of_edge.get(edge, ()):
            chain = tuple(map(int, self._mesh.beams.get(element, ())))
            for first, second in zip(chain, chain[1:]):
                links.setdefault(first, []).append(second)
                links.setdefault(second, []).append(first)
        ends = [node for node, others in links.items() if len(others) == 1]
        if not ends:
            return []
        place = self._geometry.vertex_position(vertex)
        node, way, along, before = min(ends, key=lambda item: math.dist(nodes[item], place)), 0.0, [], None
        while node is not None:
            along.append((node, way))
            after = next((other for other in links[node] if other != before), None)
            if after is not None:
                way += math.dist(nodes[node], nodes[after])
            node, before = after, node
        return along


def beam_end_lines(summary: Mapping[str, Any]) -> list[str]:
    """The warning of a mesh summary and the ends that it only counts, a line for each."""

    warning = summary.get("beam_end_warning")
    if not warning:
        return []
    return [f"warning: {warning}", *(f"  {end}" for end in summary.get("beam_end_gaps", ()) if end not in warning)]


def beam_end_warning(gaps: Sequence[BeamEndGap], *, limit: float = GAP_LIMIT) -> str | None:
    """One message for all of them, or None."""

    if not gaps:
        return None
    if isinstance(gaps[0], BeamEndsNotChecked):
        return gaps[0].text[0].upper() + gaps[0].text[1:]
    first = [set(list(dict.fromkeys(item.point for item in gaps if (item.joined is False) == loose))[:ENDS_NAMED]) for loose in (False, True)]
    parts = []
    for kind, what in (("gap", f"stop less than {limit * 1000:g} mm from a plate without touching it there"),
                       ("unknown", "are near a plate whose distance ANYgeometry cannot measure"),
                       ("unjoined", "are on a plate but not joined to it in the mesh")):
        items = [item for item in gaps if kind == ("unjoined" if item.joined is False else "unknown" if item.gap is None else "gap")]
        points = first[kind == "unjoined"]
        named = [item.text for item in items if item.point in points]
        ends = {(item.point, edge) for item in items for edge in item.edges}        # one can be near several such plates
        more = sum(point not in points for point, _edge in ends)
        if items:
            parts.append(f"{len(ends)} beam end(s) {what}: "
                         + "; ".join([*named, *([f"and {more} more"] if more else [])]))
    return ". ".join(parts)


def beam_end_summary(gaps: Sequence[BeamEndGap]) -> dict[str, Any]:
    """The entries of a mesh summary: the message, and every end. Empty without such an end."""

    return {"beam_end_warning": beam_end_warning(gaps), "beam_end_gaps": [item.text for item in gaps]} if gaps else {}


def beam_end_record(app: Any, record: Any = None) -> Any:
    """The mesh record whose warning is shown: of the mesh that is there, also after a later job that made none.

    A mesh kept for inspection goes before the active one; without a mesh it is ``record``."""

    kept = getattr(app, "_inspection_mesh", None)
    if kept is not None:
        shown = next((key for key, mesh in app._meshes.items() if mesh is kept), None)
    else:
        shown = getattr(app, "mesh_record_id", None) if getattr(app, "mesh", None) is not None else None
    return app.project.mesh_records.get(shown, record)


def _around(corners: np.ndarray) -> bool:
    """Whether a closed line in the plane goes around the origin."""

    way = np.roll(corners, -1, axis=0) - corners
    cut = (corners[:, 1] > 0) != (np.roll(corners[:, 1], -1) > 0)
    return bool(np.count_nonzero(corners[cut, 0] - corners[cut, 1] * way[cut, 0] / way[cut, 1] > 0) % 2)


class _Plate:
    """A plate and how near a point must be to be on it: the model's own tolerance, as for connecting."""

    def __init__(self, geometry: Any, face: int) -> None:
        from anygeometry import Cone, Cylinder, GeometryError, Plane
        from anygeometry.flat_plates import CurvedPlate, flat_plate

        try:
            self.flat = flat_plate(geometry, face)
            self.curved = CurvedPlate(geometry, face) if self.flat is None else None
        except GeometryError:
            self.flat = self.curved = None
        exact = self.flat is not None or isinstance(geometry.faces[face].surface, (Plane, Cylinder, Cone))
        self._geometry, self._face = geometry, face
        self.reach = geometry.tolerance.length if exact else max(geometry.tolerance.length, _ITERATED)

    def surely_off(self, position: np.ndarray, limit: float) -> bool:
        """Whether a point is ``limit`` or more from the whole surface that the plate is cut from, or from its part of a cone."""

        from anygeometry import Cone

        if self.curved is not None and self.curved.at_least(position)[0] >= limit:
            return True
        geometry = self._geometry
        surface = geometry.faces[self._face].surface
        if not isinstance(surface, Cone):
            return False
        # The nearest place on the whole cone is on the plate, or the nearest one of the plate is on its outline.
        across = np.stack([surface.radial_direction, np.cross(surface.axis, surface.radial_direction)], axis=1)
        there = (position - surface.origin) @ across
        radius, height = float(np.linalg.norm(there)), float((position - surface.origin) @ surface.axis)
        slope = (surface.radius_end - surface.radius_start) / surface.height
        level = (height + slope * (radius - surface.radius_start)) / (1.0 + slope * slope)
        foot = surface.radius_start + slope * level
        if foot <= 0.0:                                         # beyond the tip: there is no surface
            foot, level = 0.0, -surface.radius_start / slope
        if math.hypot(radius - foot, height - level) >= limit:
            return True
        loop, outline = geometry.faces[self._face].loop, []
        for use in loop:                                        # so many that a chord is off an arc of 20 m by 2e-6 m
            places = np.asarray(geometry.sample_edge(use.edge, np.linspace(0.0, 1.0, 2049)), dtype=float)
            outline.append((places if use.forward else places[::-1])[:-1])
        if _around((np.concatenate(outline) - surface.origin) @ across - there * (foot / radius if radius else 0.0)):
            return False
        return min(geometry.closest_edge_point(use.edge, position)[2] for use in loop) >= limit

    def distance(self, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The distances of points and the ways to the nearest points; not a number where ANYgeometry cannot tell."""

        from anygeometry import GeometryError

        unknown = np.full(len(positions), np.nan), np.zeros((len(positions), 3))
        if self.flat is None and self.curved is None:
            return unknown
        try:
            nearest, distances = (self.flat or self.curved).nearest(positions)
        except GeometryError:
            return unknown
        return np.asarray(distances, dtype=float), np.asarray(nearest, dtype=float) - positions


_BY_ITSELF = re.compile(r"assigned beam \d+")                  # also of a line that was split or joined since


class _Joints(dict):
    """The beam lines at each point, and which of them go on in each other there."""

    def __init__(self, geometry: Any, lines: Mapping[int, Sequence[int]]) -> None:
        super().__init__(lines)
        self._geometry, self._pairs = geometry, {}

    def goes_on(self, vertex: int, edge: int) -> int | None:
        """The line in which a beam goes on at a point: another of its member, or without one a line that goes on straight.

        Assigning a section to a line without a member gives it one of its own (``Project._ensure_beam_ownership``), which says
        nothing about where the beam ends: for lines of two such members it counts whether they go on straight."""

        if vertex not in self._pairs:
            self._pairs[vertex] = self._paired(vertex)
        return self._pairs[vertex].get(edge)

    def _paired(self, vertex: int) -> dict[int, int]:
        geometry, pairs, members = self._geometry, {}, {}
        for line in self.get(vertex, ()):
            members.setdefault(frozenset(geometry.members_using_edge(line)), []).append(line)
        for owners, lines in members.items():
            if owners and len(lines) > 1:
                pairs.update((line, min(other for other in lines if other != line)) for line in lines)
        # Of the others each goes on in one line only, the straightest first.
        free = [line for line in self.get(vertex, ()) if line not in pairs and not _by_hand(geometry, line)]
        if len(free) > 1:
            ways = np.array([_way(geometry, vertex, line) for line in free])
            bends = np.linalg.norm(ways[:, None] + ways[None], axis=2)
            for _bend, first, second in sorted((float(bends[a, b]), free[a], free[b]) for a, b in zip(*np.nonzero(bends <= _STRAIGHT)) if a < b):
                if first not in pairs and second not in pairs:
                    pairs[first], pairs[second] = second, first
        return pairs


def _by_hand(geometry: Any, edge: int) -> bool:
    """Whether a line is in a member that was not made by assigning a section."""

    return any(not _BY_ITSELF.fullmatch(geometry.members[member].name or "") for member in geometry.members_using_edge(edge))


def _way(geometry: Any, vertex: int, edge: int) -> np.ndarray:
    """The direction in which a line leaves a point, exact enough for small bends; two such cancel where the lines go straight on."""

    from anygeometry import Straight

    near = 1.0 if isinstance(geometry.edges[edge].curve, Straight) else 1.0e-6
    here, there = _along(geometry, edge, vertex, np.array([0.0, near]))
    return (there - here) / np.linalg.norm(there - here)


def _along(geometry: Any, edge: int, vertex: int, parameters: np.ndarray) -> np.ndarray:
    """Points of a line, by the parameter from its end at ``vertex``."""

    return np.asarray(geometry.sample_edge(edge, parameters if _starts(geometry, edge, vertex) else 1.0 - parameters), dtype=float)


def _starts(geometry: Any, edge: int, vertex: int) -> bool:
    """Whether the end of a line at ``vertex``, or at the same place, is its start."""

    start, end = geometry.edges[edge].start, geometry.edges[edge].end
    if vertex in (start, end):
        return vertex == start
    here, first, last = (np.asarray(geometry.vertex_position(item), dtype=float) for item in (vertex, start, end))
    return bool(np.linalg.norm(first - here) <= np.linalg.norm(last - here))


def _meets(geometry: Any, edge: int, vertex: int, plate: _Plate, beams: _Joints) -> bool:
    """Whether a beam is on a plate somewhere within ``NEAR_END`` of its end at the point ``vertex``."""

    left, passed = NEAR_END, set()
    while edge is not None and left > 0 and edge not in passed:
        passed.add(edge)
        if _touches(geometry, edge, vertex, plate, left):
            return True
        left -= float(geometry.edge_length(edge))
        vertex = geometry.edges[edge].end if _starts(geometry, edge, vertex) else geometry.edges[edge].start
        edge = beams.goes_on(vertex, edge)
    return False


def _touches(geometry: Any, edge: int, vertex: int, plate: _Plate, reach: float) -> bool:
    """Whether a line is on a plate within a length ``reach`` from its end at ``vertex``."""

    from anygeometry import Straight

    if plate.flat is not None and isinstance(geometry.edges[edge].curve, Straight):
        ends = _along(geometry, edge, vertex, np.array([0.0, 1.0]))
        if plate.flat.decides(*ends):
            length = plate.flat.first_contact(*ends)
            return length is not None and length <= reach
    if plate.curved is not None and isinstance(geometry.edges[edge].curve, Straight):
        share = min(1.0, reach / max(float(geometry.edge_length(edge)), 1.0e-12))
        if plate.curved.off_line(*_along(geometry, edge, vertex, np.array([0.0, share]))):
            return False

    # Another line or plate. A distance changes by no more than the way along the line, which rules out most of it; where the
    # plate changes sides the crossing is looked for. What is left after ``_PLACES`` runs close beside the plate: its lowest
    # place decides.
    parameters = np.linspace(0.0, 1.0, 513)
    points = _along(geometry, edge, vertex, parameters)
    lengths = np.append(0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1)))
    # Many places are measured at once first, and finer where the plate can still be reached between two of them.
    measure = plate.curved.at_least if plate.flat is None else lambda points: plate.flat.nearest(points)[1]
    most = 32768 if plate.curved is not None and plate.curved.by_formula else 4096
    steps = np.linspace(0.0, min(float(lengths[-1]), reach), 257)
    least, measured = measure(_along(geometry, edge, vertex, np.interp(steps, lengths, parameters))), 0
    while least.any():
        near = np.flatnonzero(least[:-1] + least[1:] <= np.diff(steps) + 2 * _ITERATED)
        if not len(near):
            return False
        if least.min() <= _ITERATED:
            break
        wanted = np.max((steps[near + 1] - steps[near]) / (least[near] + least[near + 1]))      # so many parts are short enough
        parts = min(8, max(2, int(wanted * 1.1) + 1))
        measured += len(near) * parts
        if measured > most:
            break
        between = steps[near, None] + np.diff(steps)[near, None] * np.arange(1, parts) / parts
        found = measure(_along(geometry, edge, vertex, np.interp(between.ravel(), lengths, parameters)))
        order = np.argsort(np.append(steps, between.ravel()), kind="stable")
        steps, least = np.append(steps, between.ravel())[order], np.append(least, found)[order]

    def at(places):
        distances, ways = plate.distance(_along(geometry, edge, vertex, np.interp(places, lengths, parameters)))
        return [(float(place), float(distance), way) for place, distance, way in zip(places, distances, ways)]

    left, right = seen = at([0.0, min(float(lengths[-1]), reach)])
    open_parts = [(left, right)]
    for step in range(_PLACES):
        if left[1] <= plate.reach or right[1] <= plate.reach:
            return True
        open_parts = [(a, b) for a, b in open_parts if a[1] + b[1] - 2 * plate.reach <= b[0] - a[0]]
        if not open_parts:
            return False
        left, right = min(open_parts, key=lambda part: (
            float(part[0][2] @ part[1][2]) >= 0, part[0][1] + part[1][1] - part[1][0] + part[0][0]))
        open_parts.remove((left, right))
        across = float(left[2] @ right[2]) < 0 and step % 3 < 2
        middle, = at([left[0] + (right[0] - left[0]) * left[1] / (left[1] + right[1]) if across
                    else (left[0] + left[1] + right[0] - right[1]) / 2])
        open_parts += [(left, middle), (middle, right)]
        seen.append(middle)
        left = right = middle
    seen.sort(key=lambda item: item[0])
    for _ in range(12):
        lowest = min(range(len(seen)), key=lambda row: seen[row][1])
        if seen[lowest][1] <= plate.reach:
            return True
        if seen[lowest][1] > max(b[0] - a[0] for a, b in zip(seen, seen[1:])) / 2 + plate.reach:
            return False
        seen = at(np.linspace(seen[max(lowest - 1, 0)][0], seen[min(lowest + 1, len(seen) - 1)][0], 9))
    return min(seen, key=lambda item: item[1])[1] <= 10 * plate.reach
