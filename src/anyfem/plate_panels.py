"""Plate panels: the fields between the lines where plates and beams meet a plate.

ANYgeometry's intersection plan already divides every plate into cells and says what lies on each line.  A panel is
one cell, or several that only a helper cut of the planner or a seam within one surface keeps apart.  Nothing is
searched for in space and nothing here changes a project.

Whatever a buckling check could not use as it is gets a reason: ``refused`` when the facts are known (an opening, a free
long side, two thicknesses), ``unclear`` when they are not (unknown crossings, a small knuckle).  A panel without a reason is
``ready``: a flat rectangle of one thickness, held on its long sides, with every crossing known.  Its short sides are held
or free; a free one is an end of the panel, and its ``kinds`` say so.

There is no local update.  The search is a few percent of the time that finding the crossings takes after an edit, so it
is always made in full, and the panels after an edit are those of a new calculation.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

import numpy as np

__all__ = ["GIRDER_DEPTH_RATIO", "KNUCKLE_COSINE", "Panel", "PanelLine", "PanelSet", "PanelSide", "divided_plates", "place_tolerance", "same_places",
           "find_panels"]

#: Plates at a smaller angle than this (20 degrees) form a knuckle, which may or may not hold a panel.
KNUCKLE_COSINE = math.cos(math.radians(20.))
#: Where two beams cross on a plate, one that is this much deeper carries the other.
GIRDER_DEPTH_RATIO = 1.5
#: Plates that share an edge lie in one plane up to this angle (its sine): .1 mm on 1 km, far below any built plate, and
#: above the rounding of coordinates in a file.
SAME_DIRECTION = 1e-7
SQUARE = math.cos(math.radians(5.))         # a web or flange within this of the plate's normal has a depth on it
BEAMS_CONTINUE = .94                # cosine: of a beam that ends in a point and one that begins there
CURVE_POINTS = 17
_STATIONS = np.linspace(0., 1., CURVE_POINTS)


@dataclass(frozen=True, slots=True)
class PanelLine:
    """One line of the plan as a panel sees it."""
    kind: str                       # plate | beam | knuckle | smooth | free | unknown (and seam | helper, inside a panel)
    points: tuple                   # two for a straight line
    plates: tuple = ()              # the other plates that meet here at an angle
    beams: tuple = ()               # geometry edges of the beams
    plate: int = 0                  # the plate that it lies on
    role: str = ""                  # of the beams on this plate: girder | stiffener | equal, "" when they cross no other


@dataclass(frozen=True, slots=True)
class PanelSide:
    """Lines that together form one straight side, or one curved line."""
    kinds: tuple
    plates: tuple
    beams: tuple
    roles: tuple
    length: float
    straight: bool
    start: tuple
    end: tuple


@dataclass(frozen=True, slots=True)
class Panel:
    cells: tuple                    # (plate, cell of the plan) pairs
    sides: tuple                    # of the outline, in order
    openings: int
    shape: str                      # rectangle | triangle | quadrilateral | polygon | curved outline | curved plate | unknown
    length: float | None            # of a rectangle
    width: float | None
    thickness: float | None
    material: str | None
    refused: tuple                  # reasons, in words
    unclear: tuple
    loops: tuple                    # PanelLine loops, the outline first; empty when it does not close
    inside: tuple                   # PanelLines that end inside

    @property
    def status(self) -> str:
        return "unclear" if self.unclear else "refused" if self.refused else "ready"


@dataclass(frozen=True, slots=True)
class PanelSet:
    panels: tuple
    #: Plates that could not be divided at all, so that they have no panels.
    undivided: tuple = ()


def _unit(vector):
    length = math.sqrt(sum(value * value for value in vector))
    return tuple(value / length for value in vector) if length else None


def _cross(a, b):
    return a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _sine(a, b):
    return math.sqrt(sum(value * value for value in _cross(a, b)))


def _one_direction(directions):
    """Whether every two directions agree: small angles between neighbours may add up."""
    different = np.array(sorted(set(directions)))
    return not len(different) or all(
        np.linalg.norm(np.cross(different[index], different[index + 1:]), axis=1).max(initial=0.) <= SAME_DIRECTION
        for index in range(len(different) - 1))


class _Surface:
    """Type, size and normal of a plate's surface; the normal of a kind that is not listed here is unknown."""

    def __init__(self, support):
        from anygeometry import Cone, Cylinder, Plane
        self.kind = next((kind for kind in (Plane, Cylinder, Cone) if type(support) is kind), None)
        self.flat = self.kind is Plane
        self.shape = ()
        if self.flat:
            self._normal = _unit(tuple(map(float, support.normal)))
        elif self.kind is not None:
            self.origin, self.axis = tuple(map(float, support.origin)), tuple(map(float, support.axis))
            slope = (0. if self.kind is Cylinder else
                     (float(support.radius_end) - float(support.radius_start)) / float(support.height))
            self.shape, self._slope = (float(support.radius) if self.kind is Cylinder else slope,), slope

    def normal(self, point):
        if self.flat or self.kind is None:
            return self._normal if self.flat else None
        offset = tuple(a - b for a, b in zip(point, self.origin))
        along = _dot(offset, self.axis)
        radial = _unit(tuple(a - along * b for a, b in zip(offset, self.axis)))
        return None if radial is None else _unit(tuple(a - self._slope * b for a, b in zip(radial, self.axis)))

    def relation(self, other, point):
        """How the other plate leaves the line through ``point``: seam | smooth | knuckle | plate | unknown."""
        one, two = self.normal(point), other.normal(point)
        if one is None or two is None:
            return "unknown"
        cosine = _dot(one, two)
        if _sine(one, two) > SAME_DIRECTION:
            return "knuckle" if abs(cosine) > KNUCKLE_COSINE + 1e-12 else "plate"
        if self.flat and other.flat:
            return "seam"
        same = (self.kind is other.kind and cosine > 0 and _sine(self.axis, other.axis) <= SAME_DIRECTION
                and abs(self.shape[0] - other.shape[0]) <= 1e-9 * max(1., abs(self.shape[0])))
        return "seam" if same else "smooth"


@dataclass(frozen=True, slots=True)
class _Outline:
    """A plate that nothing divides, in the form of the plan's arrangements."""
    face_id: int
    paths: tuple
    cells: tuple
    support: object
    world_tolerance: float


class _Path:
    """One path of the plan on one plate."""
    __slots__ = ("line", "members", "ends", "middle", "seam_to")

    def __init__(self, line, members, seam_to):
        self.line, self.members, self.seam_to = line, members, seam_to
        self.ends = self.middle = None


class _Beams:
    """The beams of the plan's members: their edges and section depth."""

    def __init__(self, project, geometry):
        self.edges, self.on_edge = defaultdict(list), defaultdict(list)
        for use in geometry.member_edge_uses.values():
            self.edges[use.member_id].append(use.edge_id)
            self.on_edge[use.edge_id].append(use.member_id)
        self._project, self._frames, self._depths, self._boxes = project, {}, {}, None

    def sections(self, edges):
        return {self._project.beam_sections.get(self._project.edge_sections.get(edge)) for edge in edges}

    def along(self, member, points, tolerance):
        """The edges of a member that a path lies on; all of them when that cannot be told."""
        edges = self.edges[member]
        if len(edges) == 1:
            return edges
        if len(points) == 2:
            stations = [tuple(a + part * (b - a) for a, b in zip(*points)) for part in (.01, .5, .99)]
        else:
            stations = [points[1], points[len(points) // 2], points[-2]]
        return [edge for edge in edges if any(self._distance(edge, point) <= tolerance for point in stations)] or edges

    def _distance(self, edge, point):
        from anygeometry import Straight
        geometry = self._project.geometry
        item = geometry.edges[edge]
        if type(item.curve) is not Straight:
            return geometry.closest_edge_point(edge, point)[2]
        start, end = (geometry.vertices[vertex].position for vertex in (item.start, item.end))
        step, offset = (tuple(float(a - b) for a, b in zip(other, start)) for other in (end, point))
        part = min(1., max(0., _dot(step, offset) / (_dot(step, step) or 1.)))
        return math.dist(offset, tuple(part * value for value in step))

    def _near(self, point):
        """The plates whose box holds the point."""
        geometry = self._project.geometry
        if self._boxes is None:
            faces = sorted(geometry.faces)
            boxes = [geometry.conservative_face_bounds(face) for face in faces]
            boxes = np.array([(-np.inf,) * 3 + (np.inf,) * 3 if box is None else box for box in boxes], dtype=float).reshape(-1, 6)
            sizes = np.linalg.norm(np.where(np.isfinite(boxes[:, 3:]), boxes[:, 3:] - boxes[:, :3], 0.), axis=1)
            wide = np.array([2 * geometry.tolerance.effective_surface_residual(max(1., size)) for size in sizes])[:, None]
            self._boxes = np.array(faces), boxes[:, :3] - wide, boxes[:, 3:] + wide
        faces, low, high = self._boxes
        return faces[np.all((low <= point) & (point <= high), axis=1)].tolist()

    def frame(self, edge):
        """Directions of the flange and the web, as everywhere in the program; None without a section or direction.

        Elsewhere a freely curved plate far from the beam can make the search for its plate fail.  Here it does not.
        """
        if edge not in self._frames:
            try:
                axes = self._project.beam_section_frame(edge, near=self._near)[1:]
            except (ValueError, KeyError, ArithmeticError):
                axes = None
            self._frames[edge] = axes
        return self._frames[edge]

    def depth(self, edges, normal):
        """Height of the profile over a plate; None without a section, with more than one height, or when it leans."""
        if normal is None:
            return None
        key = edges, normal
        if key not in self._depths:
            depths = {self._depth(edge, normal) for edge in edges}
            self._depths[key] = depths.pop() if len(depths) == 1 else None
        return self._depths[key] or None

    def _depth(self, edge, normal):
        section = self._project.beam_sections.get(self._project.edge_sections.get(edge))
        frame = None if section is None else self.frame(edge)
        if frame is None:
            return None
        along, up = (_dot(direction.tolist(), normal) for direction in frame)         # flange, web
        if max(abs(along), abs(up)) < SQUARE:
            return None
        spans = [(y * along + z * up, (wide * abs(along) + high * abs(up)) / 2)
                 for y, z, wide, high in section.profile_rectangles() if wide > 0 and high > 0]
        if not spans:
            return None
        return max(middle + half for middle, half in spans) - min(middle - half for middle, half in spans)


def curve_points(curve):
    """Two points of a line, and a fixed number of any other curve."""
    from anygeometry.arrangement_geometry import LinePath
    if type(curve) is LinePath:
        return tuple(map(float, curve.start)), tuple(map(float, curve.end))
    return tuple(map(tuple, np.asarray(curve.evaluate(_STATIONS), dtype=float).tolist()))


def _paths(arrangement, own, faces_of, beams, surfaces, flat_relations):
    """What lies on each path of one plate."""
    face = arrangement.face_id
    surface, found = surfaces[face], []
    for path in arrangement.paths:
        points, edge = curve_points(path.curve), path.source_edge
        plates, members = set(path.owners), set(path.member_ids)
        if edge is not None:
            # The plan does not repeat a beam or a plate that already uses the plate's own edge.
            members.update(beams.on_edge.get(edge, ()))
            if edge in own:
                plates |= faces_of[edge]
        plates.discard(face)
        middle, relations = points[len(points) // 2], {}
        if len(points) == 2:
            middle = tuple((a + b) / 2 for a, b in zip(*points))
        for other in plates:
            other_surface = surfaces.get(other)
            if other_surface is None:
                relations[other] = "unknown"
            elif surface.flat and other_surface.flat:
                key = (face, other)
                relation = flat_relations.get(key)
                if relation is None:
                    relation = flat_relations[key] = surface.relation(other_surface, middle)
                relations[other] = relation
            else:
                relations[other] = surface.relation(other_surface, middle)
        kinds = set(relations.values())
        kind = ("plate" if "plate" in kinds else "beam" if members else
                next((name for name in ("unknown", "knuckle", "smooth", "seam") if name in kinds), None))
        if kind is None:
            kind = "free" if edge in own else "helper" if path.decomposition else "unknown"
        lines = () if not members else (edge,) if edge in beams.on_edge else tuple(
            sorted({item for member in members for item in beams.along(member, points, 10 * arrangement.world_tolerance)}))
        line = PanelLine(kind, points, tuple(sorted(other for other, name in relations.items() if name != "seam")), lines, face)
        found.append(_Path(line, tuple(sorted(members)),
                           tuple(sorted(other for other, name in relations.items() if name == "seam"))))
    return found


def place_tolerance(arrangements):
    """Points of two plates within this are one place.  Lines on one plate that are closer give an unclear panel."""
    return max((10 * float(item.world_tolerance) for item in arrangements.values()), default=1e-8)


def _corners(geometry, arrangements, surfaces, tolerances):
    """Corners of warped plates on flat ones, as contacts.

    The plan has a warped plate with four straight sides only when it lies on one side of every flat plate.  Then it can
    meet one along a side, which the plan gives, or in a corner, which it does not.
    """
    flat = [face for face in arrangements if surfaces[face].flat]
    warped = [face for face in geometry.faces if face not in arrangements]
    if not flat or not warped:
        return []
    normals = np.array([surfaces[face].normal(None) for face in flat])
    offsets = np.einsum("ij,ij->i", normals, np.array([arrangements[face].support.origin for face in flat], dtype=float))
    near_flat, corners = np.array([tolerances[face] for face in flat]), {}
    for face in warped:                             # corner -> tolerance of the largest warped plate there
        ring = {vertex for use in geometry.faces[face].loop for vertex in (geometry.edges[use.edge].start, geometry.edges[use.edge].end)}
        size = np.ptp([geometry.vertices[vertex].position for vertex in ring], axis=0)
        near = 10 * geometry.tolerance.effective_length(float(np.linalg.norm(size)))
        corners.update({vertex: max(near, corners.get(vertex, 0.)) for vertex in ring})
    found = []
    for vertex in sorted(corners):
        point = tuple(map(float, geometry.vertices[vertex].position))
        near = np.flatnonzero(np.abs(normals @ point - offsets) <= np.maximum(near_flat, corners[vertex]))
        if len(near):
            found.append((point, tuple(flat[index] for index in near), ()))
    return found


def same_places(points, tolerance, groups=None):
    """Numbers for points, equal only for points within ``tolerance`` of one of them in every coordinate.

    Points of different ``groups`` are different places; ``tolerance`` may then be a list, with one value per group.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    tolerance = np.broadcast_to(np.asarray(tolerance, dtype=float), len(points))
    numbers, count = np.zeros(len(points), dtype=np.int64) if groups is None else np.asarray(groups, dtype=np.int64), 0
    while len(points):
        for axis in range(3):                   # again until nothing changes: only points of one place may link two others
            order = np.lexsort((points[:, axis], numbers))
            steps = ((np.diff(points[order, axis], prepend=points[order[:1], axis]) > tolerance[order])
                     | (np.diff(numbers[order], prepend=numbers[order[:1]]) > 0))
            numbers[order] = np.cumsum(steps)
        found = int(numbers.max()) + 1
        if found == count:
            break
        count = found
    # Points may still hang together in a chain that is longer than the tolerance.
    order = np.argsort(numbers, kind="stable")
    starts = np.flatnonzero(np.diff(numbers[order], prepend=-1))
    long = np.zeros(len(starts), dtype=bool)
    if len(starts):
        long = np.any(np.maximum.reduceat(points[order], starts) - np.minimum.reduceat(points[order], starts)
                      > tolerance[order[starts], None], axis=1)
    for group in np.flatnonzero(long).tolist():
        left = np.flatnonzero(numbers == group)
        while len(left):
            near = np.all(np.abs(points[left] - points[left[0]]) <= tolerance[left[0]], axis=1)
            numbers[left[near]] = count
            left, count = left[~near], count + 1
    return numbers.tolist()


def _roles(beams, parts, surfaces):
    """Role of each member on each plate, from the places on the plate where its line meets that of another member.

    The plan's contacts would not do: beams that share a point of the model are none.  One role for the whole beam on
    the plate: what carries another beam is a girder, also where a deeper one carries it in turn.
    """
    found = defaultdict(set)
    for face, paths in parts.items():
        positions, together = {}, set()             # place, member, member of beams with a path in common there
        meeting = defaultdict(dict)                 # place -> member -> direction there, whether it goes on, edges
        for path in paths:
            if path.members:
                points = path.line.points
                together.update((place, *pair) for pair in combinations(sorted(path.members), 2) for place in path.ends)
                for place, one, two in ((path.ends[0], points[0], points[1]), (path.ends[1], points[-1], points[-2])):
                    direction = _unit(tuple(b - a for a, b in zip(one, two)))
                    positions[place] = one
                    for member in path.members:
                        known = meeting[place].get(member)
                        edges = tuple(edge for edge in path.line.beams if member in beams.on_edge[edge])
                        meeting[place][member] = ((direction, False, edges) if known is None else
                                                  (known[0], True, tuple(sorted({*known[2], *edges}))))
        for place, members in meeting.items():
            for (one, (first, on, mine)), (two, (second, further, others)) in combinations(members.items(), 2):
                # Along one line, or one beam that ends where the next one, in nearly the same direction, begins.
                if (place, min(one, two), max(one, two)) in together or (
                        first and second and not (on or further) and _dot(first, second) < -BEAMS_CONTINUE):
                    continue
                deep, shallow = (beams.depth(edges, surfaces[face].normal(positions[place])) for edges in (mine, others))
                roles = "equal", "equal"
                if deep is not None and shallow is not None:
                    ratio = GIRDER_DEPTH_RATIO * (1 - 1e-9)             # 0.15 to 0.1 is 1.5
                    if deep >= ratio * shallow:
                        roles = "girder", "stiffener"
                    elif shallow >= ratio * deep:
                        roles = "stiffener", "girder"
                found[face, one].add(roles[0])
                found[face, two].add(roles[1])
    return {key: next(role for role in ("equal", "girder", "stiffener") if role in given) for key, given in found.items()}


def _loops(paths):
    """Closed loops of ``(path, forward)``, or None when a point does not have exactly two line ends."""
    at = defaultdict(list)
    for index, path in enumerate(paths):
        for end in path.ends:
            at[end].append(index)
    if any(len(ends) != 2 for ends in at.values()):
        return None
    left, loops = set(range(len(paths))), []
    for first in range(len(paths)):
        if first not in left:
            continue
        left.discard(first)
        loop, (start, place) = [(paths[first], True)], paths[first].ends
        while place != start:
            index = next(item for item in at[place] if item in left)
            left.discard(index)
            path, forward = paths[index], paths[index].ends[0] == place
            loop.append((path, forward))
            place = path.ends[1] if forward else path.ends[0]
        loops.append(loop)
    return loops


def _oriented(line, forward):
    return line if forward else PanelLine(line.kind, line.points[::-1], line.plates, line.beams, line.plate, line.role)


def _size(loop):
    """Area of a flat loop, times two."""
    total, origin = (0., 0., 0.), loop[0].points[0]
    for line in loop:
        for a, b in zip(line.points, line.points[1:]):
            cross = _cross(tuple(x - y for x, y in zip(a, origin)), tuple(x - y for x, y in zip(b, origin)))
            total = tuple(x + y for x, y in zip(total, cross))
    return math.sqrt(_dot(total, total))


def _sides(loop):
    def continues(one, two):
        if len(one.points) != 2 or len(two.points) != 2:
            return False
        first, second = (_unit(tuple(b - a for a, b in zip(*line.points))) for line in (one, two))
        return bool(first and second) and _sine(first, second) <= SAME_DIRECTION and _dot(first, second) > 0

    start = next((index for index in range(len(loop)) if not continues(loop[index - 1], loop[index])), 0)
    groups = []
    for line in loop[start:] + loop[:start]:
        if groups and continues(groups[-1][-1], line):
            groups[-1].append(line)
        else:
            groups.append([line])
    def straight(group):
        return len(group[0].points) == 2 and (len(group) == 1 or _one_direction(
            _unit(tuple(b - a for a, b in zip(*line.points))) for line in group))

    union = lambda group, name: tuple(sorted({item for line in group for item in getattr(line, name)}))    # noqa: E731
    return tuple(PanelSide(
        tuple(sorted({line.kind for line in group})), union(group, "plates"), union(group, "beams"),
        tuple(sorted({line.role for line in group if line.role})),
        sum(math.dist(a, b) for line in group for a, b in zip(line.points, line.points[1:])),
        straight(group), group[0].points[0], group[-1].points[-1]) for group in groups)


def _shape(sides):
    """Shape, length and width of a flat outline."""
    if not all(side.straight for side in sides):
        return "curved outline", None, None
    if len(sides) == 4:
        steps = [tuple(b - a for a, b in zip(side.start, side.end)) for side in sides]
        lengths = [math.sqrt(_dot(step, step)) for step in steps]
        if all(abs(_dot(steps[i], steps[i - 1])) <= SAME_DIRECTION * lengths[i] * lengths[i - 1] for i in range(4)):
            return "rectangle", max(lengths[:2]), min(lengths[:2])
    return {3: "triangle", 4: "quadrilateral"}.get(len(sides), "polygon"), None, None


def _free_only_at_ends(loops, sides, shape):
    """Whether only short sides of a rectangle are free, or parts of them: such a side is an end of the panel, as where a model is cut.

    A free long side is no support for the plate, and in a square (to 1e-6) neither side is the short one.
    """
    if shape != "rectangle" or any(line.kind == "free" for loop in loops[1:] for line in loop):
        return False
    both = [sides[number].length + sides[number + 2].length for number in (0, 1)]       # the same from whichever side one starts
    return all(both[number % 2] < both[1 - number % 2] * (1 - 1e-6) for number, side in enumerate(sides) if "free" in side.kinds)


SHAPE_REASONS = {"triangle": "a triangle", "quadrilateral": "four sides, but not a rectangle",
                 "polygon": "more than four sides", "curved outline": "a curved side"}
UNCLEAR_SIDES = {"knuckle": "a knuckle of less than 20 degrees", "smooth": "a flat plate continues as a curved one",
                 "unknown": "a side that could not be judged"}


def _contact_faces(contact):
    """The plates of one of ANYgeometry's special contacts on curved plates; None when it does not say."""
    found = {number for name in ("face_ids", "faces") for number in getattr(contact, name, None) or () if type(number) is int}
    for owner in (contact, getattr(contact, "event", None)):
        for name in ("face_id", "plane_face_id", "cone", "cylinder"):
            number = getattr(owner, name, None)
            if type(number) is int:
                found.add(number)
    return found or None


def _unknown_plates(geometry, plan, parts, surfaces, has_beams):
    """Reason per plate of which some crossing is not known."""
    from anygeometry.nurbs import NurbsSurface
    reasons, divided = {}, {face for face, _paths in getattr(plan, "loose", ())}
    unsure = [(item, "crossings of this plate that could not be calculated") for item in getattr(plan, "refused", ())]
    unsure += [(item, "crossings of this plate that are only approximate") for item in getattr(plan, "approximate", ())]
    for item, reason in unsure:
        faces = [number for kind, number in item.operands if kind == "face"]
        for face in faces:
            reasons.setdefault(face, reason)
        # A beam or a plate that is refused by itself was compared with no plate: it may cross any of them.  Only a
        # plate in ``loose`` was, as it was refused afterwards.
        if len(item.operands) < 2 and not divided.intersection(faces):
            for face in parts:
                reasons.setdefault(face, "a beam or plate of which no crossing could be calculated")
    for name in ("interior_contacts", "cone_interior_contacts", "coincident_contacts", "skew_contacts"):
        for contact in getattr(plan, name, ()):
            for face in _contact_faces(contact) or parts:
                reasons.setdefault(face, "a contact with a curved plate that does not divide this one")
    if not hasattr(plan, "refused") and any(isinstance(face.surface, NurbsSurface) for face in geometry.faces.values()):
        for face in parts:                          # a plan, unlike a survey, does not say which crossing it missed
            reasons.setdefault(face, "crossings with the freely curved plates of the model may be missing")
    if has_beams:
        for face in parts:
            if surfaces[face].kind is None:         # a beam can miss the outline and still meet the part that bulges
                reasons.setdefault(face, "crossings with beams are not certain on a freely curved plate")
    return reasons


def _holds(polygon, point, normal):
    """Whether a flat outline, as ``(points, openings)``, holds the point."""
    drop = max(range(3), key=lambda axis: abs(normal[axis]))
    x, y = (axis for axis in range(3) if axis != drop)
    inside = False
    for loop in polygon:
        for line in loop:
            for a, b in zip(line.points, line.points[1:]):
                if (a[y] > point[y]) != (b[y] > point[y]) and point[x] < a[x] + (point[y] - a[y]) * (b[x] - a[x]) / (b[y] - a[y]):
                    inside = not inside
    return inside


def divided_plates(geometry, plan) -> dict:
    """The plan's division by plate.  A plate that the plan leaves out, as nothing meets it, is one cell in its outline.

    A plate whose crossings could not be calculated gets its outline too; :func:`find_panels` calls it unclear.
    """
    from anygeometry import GeometryError
    from anygeometry.material_arrangement import ArrangementCell, MaterialDomain
    found = {item.face_id: item for item in plan.arrangements}
    for face in geometry.faces:
        if face in found:
            continue
        try:
            domain = MaterialDomain.from_model(geometry, face)
        except (GeometryError, ValueError, TypeError):
            continue                                # no outline on this kind of surface
        paths, loops = [], []
        for loop in domain.boundaries:
            loops.append(tuple((len(paths) + index, True) for index in range(len(loop))))
            paths += loop
        if loops:
            ends = np.array([point for path in paths for point in curve_points(path.curve)], dtype=float)
            tolerance = geometry.tolerance.effective_length(float(np.linalg.norm(np.ptp(ends, axis=0))))     # as the plan
            found[face] = _Outline(face, tuple(paths), (ArrangementCell(loops[0], tuple(loops[1:])),), domain.support, tolerance)
    return found


def _connected(parts):
    """A number per plate, the same for plates that continue each other in one surface."""
    parent = {face: face for face in parts}

    def root(face):
        while parent[face] != face:
            parent[face] = parent[parent[face]]
            face = parent[face]
        return face

    for face, paths in parts.items():
        for other in {other for path in paths for other in path.seam_to if other in parent}:
            parent[root(face)] = root(other)
    return {face: root(face) for face in parts}


def find_panels(project, geometry, plan, divided=None) -> PanelSet:
    """The panels of every plate of ``geometry``, a copy of the project's own model, from its plan or survey."""
    own = {number: {use.edge for loop in (face.loop, *face.holes) for use in loop} for number, face in geometry.faces.items()}
    faces_of = defaultdict(set)
    for face, edges in own.items():
        for edge in edges:
            faces_of[edge].add(face)
    beams = _Beams(project, geometry)
    arrangements = divided_plates(geometry, plan) if divided is None else divided
    surfaces = {face: _Surface(geometry.faces[face].surface if face not in arrangements else arrangements[face].support)
                for face in geometry.faces}
    flat_relations = {}
    parts = {face: _paths(item, own[face], faces_of, beams, surfaces, flat_relations) for face, item in arrangements.items()}

    # One number per place, also for the same place on a plate that continues this one.
    contacts = [(contact.position, (contact.face_id,), tuple(sorted({member for member, _ in contact.member_parameters})))
                for contact in plan.contacts]
    contacts += [(contact.position, contact.face_ids, ()) for contact in plan.face_contacts]
    # Each plate has its own tolerance, so that a large plate somewhere in the model changes nothing on a small one.
    tolerances = {face: 10 * float(item.world_tolerance) for face, item in arrangements.items()}
    contacts += _corners(geometry, arrangements, surfaces, tolerances)
    paths = [path for found in parts.values() for path in found]
    group = _connected(parts)
    wide = defaultdict(float)
    for face, number in group.items():
        wide[number] = max(wide[number], tolerances[face])
    groups = [group[face] for face, found in parts.items() for _path in found for _ in range(3)]
    places = [point for path in paths for point in (path.line.points[0], path.line.points[-1], path.line.points[len(path.line.points) // 2])]
    numbers = same_places(places, [wide[number] for number in groups], groups)
    for index, path in enumerate(paths):
        path.ends = tuple(numbers[3 * index:3 * index + 2])
        path.middle = None if len(path.line.points) == 2 else numbers[3 * index + 2]
    roles = _roles(beams, parts, surfaces)
    for face, found in parts.items():
        for path in found:
            if path.line.kind == "beam":
                given = {roles.get((face, member), "") for member in path.members}
                role = next((name for name in ("equal", "girder", "stiffener") if name in given), "")
                if role:
                    path.line = PanelLine("beam", path.line.points, path.line.plates, path.line.beams, face, role)

    # Join the cells on both sides of a helper cut, and of a seam where one surface continues in the next plate.
    parent = {}

    def root(cell):
        while parent[cell] != cell:
            parent[cell] = parent[parent[cell]]
            cell = parent[cell]
        return cell

    users, seams = defaultdict(list), defaultdict(list)
    for face, item in arrangements.items():
        found = parts[face]
        for number, cell in enumerate(item.cells):
            parent[face, number] = face, number
            for loop in (cell.outer, *cell.holes):
                for index, _forward in loop:
                    users[face, index].append((face, number))
                    if found[index].line.kind == "seam":
                        seams[frozenset(found[index].ends), found[index].middle].append((face, number))
    joined, unmatched = set(), set()
    for (face, index), cells in users.items():
        path = parts[face][index]
        if path.line.kind == "helper" and len(cells) == 2:
            parent[root(cells[0])] = root(cells[1])
            joined.add((face, index))
        elif path.line.kind == "seam":
            others = [cell for cell in seams[frozenset(path.ends), path.middle] if cell[0] in path.seam_to]
            if len(others) == 1 and len(cells) == 1:
                parent[root(cells[0])] = root(others[0])
                joined.add((face, index))
            else:
                unmatched.update(cells)
    groups = defaultdict(list)
    for cell in sorted(parent):
        groups[root(cell)].append(cell)

    # The planner ties a point inside a plate to the outline with helper cuts; these, and seams that were joined,
    # are not lines of the panel.
    reached = {}
    touched = defaultdict(list)                     # plate -> points inside it that no line reaches
    for position, faces, members in contacts:
        for face in faces:
            if face not in parts:
                continue
            if face not in reached:
                reached[face] = np.array([path.line.points[end] for index, path in enumerate(parts[face])
                                          if path.line.kind != "helper" and (face, index) not in joined for end in (0, -1)],
                                         dtype=float).reshape(-1, 3)
            if not np.any(np.all(np.abs(reached[face] - np.asarray(position, dtype=float)) <= tolerances[face], axis=1)):
                touched[face].append((position, bool(members)))
    unknown = _unknown_plates(geometry, plan, parts, surfaces, bool(beams.edges))
    cell_paths = {}
    for (face, index), cells in users.items():
        for cell in cells:
            cell_paths.setdefault(cell, []).append((face, index))
    panels = tuple(_panel(project, cells, cell_paths, parts, joined, bool(unmatched.intersection(cells)), surfaces,
                          unknown, touched, beams) for cells in groups.values())
    return PanelSet(tuple(sorted(panels, key=lambda panel: panel.cells[0])),
                    tuple(sorted(set(geometry.faces) - {face for face, item in arrangements.items() if item.cells})))


def _panel(project, cells, cell_paths, parts, joined, unmatched, surfaces, unknown, touched, beams):
    counts = defaultdict(list)
    for cell in cells:
        for key in cell_paths.get(cell, ()):
            if key not in joined:
                path = parts[key[0]][key[1]]
                # Each of two plates in one plane has its own copy of a line on their seam.
                counts[(frozenset(path.ends), path.middle) if path.seam_to else key].append(path)
    border, inside = [], []
    for found in counts.values():
        if len(found) > 1:
            inside += found
        else:
            border += found
    faces = sorted({face for face, _number in cells})
    curved = not all(surfaces[face].flat for face in faces)
    refused, unclear = [], sorted({unknown[face] for face in faces if face in unknown})
    if len(faces) > 1 and not curved and not _one_direction(surfaces[face].normal(None) for face in faces):
        unclear.append("plates that are not quite in one plane")
    if unmatched:
        unclear.append("a seam that differs between its two plates")
    sections = [project.plate_sections.get(project.face_sections.get(face)) for face in faces]
    thicknesses, materials = ({None if section is None else getattr(section, name) for section in sections}
                              for name in ("thickness", "material"))
    if None in thicknesses:
        refused.append("a plate without a thickness")
    elif len(thicknesses) > 1:
        refused.append("two thicknesses")
    elif len(materials) > 1:
        refused.append("two materials")
    elif not materials <= set(project.materials):
        refused.append("a plate without a material")

    loops, sides, shape, length, width = _loops(border), (), "unknown", None, None
    if not loops:
        loops = ()
        unclear.append("an outline that does not close or touches itself")
    else:
        loops = [tuple(_oriented(path.line, forward) for path, forward in loop) for loop in loops]
        if len(loops) > 1:
            loops.sort(key=_size, reverse=True)     # the outline of a flat plate holds its openings
        sides = _sides(loops[0])
        if curved:
            shape = "curved plate"
        else:
            shape, length, width = _shape(sides)
    if curved:
        refused.append("a curved plate")
    elif len(loops) > 1:
        refused.append("an opening")
    if shape in SHAPE_REASONS:
        refused.append(SHAPE_REASONS[shape])
    for path in inside:
        refused.append("a beam that ends inside" if path.line.kind == "beam" else "a plate that ends inside")
    for face in faces:
        for position, by_beam in touched.get(face, ()):
            # On a curved plate, and when the outline is not known, the point may lie in this panel.
            if curved or not loops or _holds(loops, position, surfaces[face]._normal):
                refused.append("a beam that meets it in a point" if by_beam else "a plate that touches it in a point")
    lines = [line for loop in loops for line in loop]
    kinds = {line.kind for line in lines}
    if "free" in kinds and not _free_only_at_ends(loops, sides, shape):
        refused.append("a free edge")
    unclear += [reason for kind, reason in UNCLEAR_SIDES.items() if kind in kinds]
    if any(line.kind == "beam" and None in beams.sections(line.beams) for line in lines):
        unclear.append("a beam without a section")
    return Panel(tuple(cells), sides, 0 if curved else max(0, len(loops) - 1), shape, length, width,
                 thicknesses.pop() if len(thicknesses) == 1 else None, materials.pop() if len(materials) == 1 else None,
                 tuple(dict.fromkeys(refused)), tuple(dict.fromkeys(unclear)), tuple(loops), tuple(path.line for path in inside))
