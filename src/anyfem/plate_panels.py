"""Plate panels: the fields between the lines where plates and beams meet a plate.

ANYgeometry finds the fields in its intersection plan, with their lines, shape and doubts (``anygeometry.plate_fields``).  Here
they get their engineering meaning: supports, knuckles, girders and stiffeners, plate properties, and whether a buckling check
can use them.  Nothing is searched for in space and nothing here changes a project.

A plate on a cylinder between two sides along the axis is a panel too (:class:`PanelCylinder`): a ``curved rectangle``, or a ``curved strip``
when an end is cut in another way than square to the axis.  Any other curved plate is refused.

Whatever a buckling check could not use as it is gets a reason: ``refused`` when the facts are known (an opening, a free
long side, two thicknesses), ``unclear`` when they are not (unknown crossings, a small knuckle).  A panel without a reason is
``ready``: a rectangle, flat or on a cylinder, or a strip, of one thickness, held on its long sides, with every crossing known.  Its short sides are held
or free; a free one is an end of the panel, and its ``kinds`` say so.

A flat rectangle with rectangular openings is divided further, into rectangles (``anygeometry.plate_openings``).  Nothing holds
the plate along the new lines, so these panels are refused as "beside an opening".

There is no local update.  The search is a few percent of the time that finding the crossings takes after an edit, so it
is always made in full, and the panels after an edit are those of a new calculation.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import combinations
from types import SimpleNamespace

import numpy as np

__all__ = ["GIRDER_DEPTH_RATIO", "KNUCKLE_COSINE", "Panel", "PanelCylinder", "PanelLine", "PanelSet", "PanelSide", "find_panels"]

#: Plates at a smaller angle than this (20 degrees) form a knuckle, which may or may not hold a panel.
KNUCKLE_COSINE = math.cos(math.radians(20.))
#: Where two beams cross on a plate, one that is this much deeper carries the other.
GIRDER_DEPTH_RATIO = 1.5
SQUARE = math.cos(math.radians(5.))         # a web or flange within this of the plate's normal has a depth on it
BEAMS_CONTINUE = .94                # cosine: of a beam that ends in a point and one that begins there
ONE_CYLINDER = 2e-7                 # of the radius, and of a direction: two plates on one cylinder
_SMALL_KNUCKLE = math.acos(KNUCKLE_COSINE + 1e-12)


@dataclass(frozen=True, slots=True)
class PanelLine:
    """One line of the plate's division as a panel sees it."""
    kind: str                       # plate | beam | knuckle | smooth | free | open | unknown | seam (that differs between its plates)
    points: tuple                   # two for a straight line
    plates: tuple = ()              # the other plates that meet here at an angle
    beams: tuple = ()               # geometry edges of the beams
    plate: int = 0                  # the plate that it lies on
    role: str = ""                  # of the beams on this plate: girder | stiffener | equal, "" when they cross no other
    whole: tuple = ()               # points of the whole line, where ``points`` are a part of it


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
class PanelCylinder:
    """Where a curved rectangle or strip lies on its cylinder, and the surface rolled out into a plane.

    The plane touches the cylinder along the middle of the panel.  A point keeps its height along the axis, its distance from the
    surface, and the length of its arc from the middle, so that the panel is a flat rectangle there, or the part of one between its ends.
    """
    radius: float
    angle: float                    # round the axis, radians
    centre: tuple                   # the point of the axis at half of the length
    axis: tuple                     # unit direction; which of the two ways does not matter and follows the model's axes
    outward: tuple                  # unit direction from the axis to the middle of the panel
    length: float                   # along the axis, also where that is the shorter way; of a strip from its lowest to its highest place
    width: float                    # along the arc
    straight: float | None = None   # of a strip only: its longer straight side, which is the length of its check (owner, 2026-12-31)
    rise: float = 0.                # of a strip only: the most that one of its ends goes along the axis
    bend: bool = False              # of a strip only: an end where one other plate goes on at an angle and nothing else holds the two

    def _base(self):
        axis, outward = np.array(self.axis), np.array(self.outward)
        return np.array(self.centre), axis, outward, np.cross(axis, outward)

    def _turn(self, points):
        """Height, angle from the middle and distance from the axis."""
        centre, axis, outward, round_ = self._base()
        offset = np.asarray(points, dtype=float) - centre
        out, side = offset @ outward, offset @ round_
        return offset @ axis, np.arctan2(side, out), np.hypot(out, side)

    def unrolled(self, points) -> np.ndarray:
        """Places in space as places in the plane, or off it."""
        centre, axis, outward, round_ = self._base()
        height, angle, distance = (item[..., None] for item in self._turn(points))
        return centre + height * axis + self.radius * angle * round_ + distance * outward

    def rolled(self, points) -> np.ndarray:
        """Places in the plane as places in space."""
        centre, axis, outward, round_ = self._base()
        offset = np.asarray(points, dtype=float) - centre
        angle = (offset @ round_ / self.radius)[..., None]
        return centre + (offset @ axis)[..., None] * axis + (offset @ outward)[..., None] * (np.cos(angle) * outward + np.sin(angle) * round_)

    def surface(self, points) -> np.ndarray:
        """Places beside the surface, as on a chord, moved onto it square to the axis."""
        centre, axis, outward, _round_ = self._base()
        flat = self.unrolled(points)
        return self.rolled(flat + (self.radius - (flat - centre) @ outward)[..., None] * outward)

    def unrolled_vector(self, vector, point) -> np.ndarray:
        """A direction at a place in space, turned with the surface there into the plane."""
        _centre, axis, outward, round_ = self._base()
        angle, vector = float(self._turn(point)[1]), np.asarray(vector, dtype=float)
        out, side = vector @ outward, vector @ round_
        return ((vector @ axis)[..., None] * axis + (out * math.cos(angle) + side * math.sin(angle))[..., None] * outward
                + (side * math.cos(angle) - out * math.sin(angle))[..., None] * round_)

    def turned_back(self, vector, point) -> np.ndarray:
        """A direction in the plane as the one in space that it is at this place of the model."""
        _centre, axis, outward, round_ = self._base()
        angle = float(self._turn(point)[1])
        out, side = vector @ outward, vector @ round_
        return (vector @ axis * axis + (out * math.cos(angle) - side * math.sin(angle)) * outward
                + (side * math.cos(angle) + out * math.sin(angle)) * round_)

    def holds(self, surface) -> bool:
        """Whether a surface of ANYgeometry is this cylinder, within the same limits."""
        from anygeometry.surfaces import Cylinder
        if not isinstance(surface, Cylinder):
            return False
        axis = np.asarray(surface.axis, dtype=float)
        return self.same(SimpleNamespace(radius=float(surface.radius), centre=np.asarray(surface.origin, dtype=float), axis=axis / np.linalg.norm(axis)))

    def same(self, other) -> bool:
        """Whether two panels lie on one cylinder, within what ANYgeometry allows where it joins plates."""
        if other is None or abs(self.radius - other.radius) > ONE_CYLINDER * self.radius:
            return False
        centre, axis, *_rest = self._base()
        offset = np.subtract(other.centre, centre)
        return bool(np.linalg.norm(np.cross(axis, other.axis)) <= ONE_CYLINDER
                    and np.linalg.norm(offset - offset @ axis * axis) <= ONE_CYLINDER * (self.radius + np.linalg.norm(offset)))


@dataclass(frozen=True, slots=True)
class Panel:
    cells: tuple                    # (plate, cell of the plan) pairs, as of the plate field; panels beside an opening may share them
    sides: tuple                    # of the outline, in order
    openings: int
    shape: str                      # rectangle | triangle | quadrilateral | polygon | curved outline | curved rectangle | curved strip | curved plate | unknown
    length: float | None            # of a rectangle; of a curved one along the axis, also where that is the shorter way; of a strip its longer straight side
    width: float | None             # of a curved one the length of the arc
    thickness: float | None
    material: str | None
    refused: tuple                  # reasons, in words
    unclear: tuple
    loops: tuple                    # PanelLine loops, the outline first; empty when it does not close.  Beside an opening with
                                    # the plate in its rounded corners, which the sides leave out
    inside: tuple                   # PanelLines that end inside
    regions: tuple = ()             # of one beside an opening: what of each plate is in it, as ANYgeometry gives it
    cylinder: PanelCylinder | None = None                   # of a curved rectangle or strip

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


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


class _Beams:
    """The beams of the plan's members: their edges and section depth."""

    def __init__(self, project, geometry):
        self.edges, self.on_edge = defaultdict(list), defaultdict(list)
        for use in geometry.member_edge_uses.values():
            self.edges[use.member_id].append(use.edge_id)
            self.on_edge[use.edge_id].append(use.member_id)
        self._project, self._frames, self._depths, self._going, self._boxes, self._curves = project, {}, {}, {}, None, {}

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
        return [edge for edge in edges if any(self._lies_on(edge, point, tolerance) for point in stations)] or edges

    def goes_on(self, member):
        """Whether it is certain that no two edges of a member lie on each other: straight ones, one after the other in some direction."""
        if member not in self._going:
            from anygeometry import Straight
            geometry, edges = self._project.geometry, [self._project.geometry.edges[edge] for edge in self.edges[member]]
            ends = np.array([[geometry.vertices[vertex].position for vertex in (edge.start, edge.end)] for edge in edges], dtype=float)
            along = ends @ (ends.reshape(-1, 3)[np.argmax(np.linalg.norm(ends.reshape(-1, 3) - ends[0, 0], axis=1))] - ends[0, 0])
            along = np.sort(along, axis=1)[np.argsort(along.min(axis=1))]
            steps = np.ptp(along, axis=1) > .001 * np.ptp(along)            # one square to the direction could lie on the next
            self._going[member] = len(edges) == 1 or bool(all(type(edge.curve) is Straight for edge in edges) and np.all(steps) and np.all(
                along[1:, 0] >= along[:-1, 1] - 1e-12 * np.ptp(along)))
        return self._going[member]

    def _lies_on(self, edge, point, tolerance):
        """Whether the point is within the tolerance of the edge.  An arc whose box is farther away is not measured."""
        if edge not in self._curves:
            from anygeometry import EllipticArc
            curve, box = self._project.geometry.edges[edge].curve, None
            if type(curve) is EllipticArc and abs(curve.start_angle) + abs(curve.sweep_angle) <= 100:
                # With such angles (radians) its points and its box are rounded by less than 1e-12 of these lengths.
                low, high = (tuple(map(float, corner)) for corner in curve.bounds())
                box = low, high, 1e-12 * sum(math.hypot(*vector) for vector in (curve.center, curve.u_vector, curve.v_vector))
            self._curves[edge] = box
        if self._curves[edge] is not None:
            low, high, spare = self._curves[edge]
            if math.hypot(*(max(a - at, at - b, 0.) for a, b, at in zip(low, high, point))) > 2 * tolerance + spare:
                return False
        return self._distance(edge, point) <= tolerance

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


def _panel_line(line, beams, tolerance) -> PanelLine:
    """What lies on a line of ANYgeometry, without the role of the beams."""
    if not line.members and not line.plates:
        return PanelLine("free" if line.kind == "boundary" else "unknown", line.points, plate=line.face)
    kinds = {"plate" if other.relation == "angle" and _SMALL_KNUCKLE <= other.angle <= math.pi - _SMALL_KNUCKLE else
             {"angle": "knuckle", "tangent": "smooth", "continues": "seam"}.get(other.relation, "unknown") for other in line.plates}
    kind = "plate" if "plate" in kinds else "beam" if line.members else next(
        name for name in ("unknown", "knuckle", "smooth", "seam") if name in kinds)
    own = {member: (line.edge,) for member in beams.on_edge.get(line.edge, ()) if beams.goes_on(member)}
    edges = {edge for member in line.members for edge in own.get(member) or beams.along(member, line.points, tolerance)}
    edges = tuple(sorted(edges | {line.edge} if line.members and line.edge in beams.on_edge else edges))    # and any other that lies here
    return PanelLine(kind, line.points, tuple(other.face for other in line.plates if other.relation != "continues"), edges, line.face)


def _roles(beams, plates, seen):
    """Role of each member on each plate, from the places on the plate where its line meets that of another member.

    The plan's contacts would not do: beams that share a point of the model are none.  One role for the whole beam on
    the plate: what carries another beam is a girder, also where a deeper one carries it in turn.
    """
    found = defaultdict(set)
    for plate in plates:
        positions, together = {}, set()             # place, member, member of beams with a line in common there
        meeting = defaultdict(dict)                 # place -> member -> direction there, whether it goes on, edges
        for line in plate.lines:
            if line.members:
                points, along = line.points, seen[line.face, line.number].beams
                together.update((place, *pair) for pair in combinations(line.members, 2) for place in line.ends)
                for place, one, two in ((line.ends[0], points[0], points[1]), (line.ends[1], points[-1], points[-2])):
                    direction = _unit(tuple(b - a for a, b in zip(one, two)))
                    positions[place] = one
                    for member in line.members:
                        known = meeting[place].get(member)
                        edges = tuple(edge for edge in along if member in beams.on_edge[edge])
                        meeting[place][member] = ((direction, False, edges) if known is None else
                                                  (known[0], True, tuple(sorted({*known[2], *edges}))))
        for place, members in meeting.items():
            for (one, (first, on, mine)), (two, (second, further, others)) in combinations(members.items(), 2):
                # Along one line, or one beam that ends where the next one, in nearly the same direction, begins.
                if (place, min(one, two), max(one, two)) in together or (
                        first and second and not (on or further) and _dot(first, second) < -BEAMS_CONTINUE):
                    continue
                deep, shallow = (beams.depth(edges, plate.normal(positions[place])) for edges in (mine, others))
                roles = "equal", "equal"
                if deep is not None and shallow is not None:
                    ratio = GIRDER_DEPTH_RATIO * (1 - 1e-9)             # 0.15 to 0.1 is 1.5
                    if deep >= ratio * shallow:
                        roles = "girder", "stiffener"
                    elif shallow >= ratio * deep:
                        roles = "stiffener", "girder"
                found[plate.face, one].add(roles[0])
                found[plate.face, two].add(roles[1])
    return {key: _first_role(given) for key, given in found.items()}


def _first_role(given):
    return next((role for role in ("equal", "girder", "stiffener") if role in given), "")


def _side(lines, *place):
    if len(lines) == 1:                             # most sides; what lies on one line is sorted already
        line, = lines
        return PanelSide((line.kind,), line.plates, line.beams, (line.role,) if line.role else (), *place)
    union = lambda name: tuple(sorted({item for line in lines for item in getattr(line, name)}))    # noqa: E731
    return PanelSide(tuple(sorted({line.kind for line in lines})), union("plates"), union("beams"),
                     tuple(sorted({line.role for line in lines if line.role})), *place)


def _free_only_at_ends(loops, sides, shape, cylinder=None):
    """Whether only short sides of a rectangle are free, or parts of them: such a side is an end of the panel, as where a model is cut.

    A free long side is no support for the plate, and in a square (to 1e-6) neither side is the short one.  The sides of a curved one
    along the axis are the long ones of its check, so only its arcs can be ends.
    """
    if cylinder is not None:
        return cylinder.width < (cylinder.straight or cylinder.length) * (1 - 1e-6) and not any("free" in side.kinds and not _round(side, cylinder.axis) for side in sides)
    if shape != "rectangle" or any(line.kind == "free" for loop in loops[1:] for line in loop):
        return False
    both = [sides[number].length + sides[number + 2].length for number in (0, 1)]       # the same from whichever side one starts
    return all(both[number % 2] < both[1 - number % 2] * (1 - 1e-6) for number, side in enumerate(sides) if "free" in side.kinds)


OPENING, BESIDE_OPENING = "an opening", "beside an opening"
SHAPE_REASONS = {"triangle": "a triangle", "quadrilateral": "four sides, but not a rectangle",
                 "polygon": "more than four sides", "curved outline": "a curved side"}
UNCLEAR_SIDES = {"knuckle": "a knuckle of less than 20 degrees", "smooth": "a flat plate continues as a curved one",
                 "unknown": "a side that could not be judged"}
#: ANYgeometry's codes for what is not known about a field. An unknown angle to one plate at a line matters only where nothing
#: else holds the panel; the kinds of its sides tell that.
DOUBTS = {"refused_crossing": "crossings of this plate that could not be calculated",
          "approximate_crossing": "crossings of this plate that are only approximate",
          "not_compared": "a beam or plate of which no crossing could be calculated",
          "special_contact": "a contact with a curved plate that does not divide this one",
          "freeform_plates": "crossings with the freely curved plates of the model may be missing",
          "members_at_freeform": "crossings with beams are not certain on a freely curved plate",
          "unknown_relation": None,
          "not_one_plane": "plates that are not quite in one plane", "seam_mismatch": "a seam that differs between its two plates",
          "contact_field": "a point contact on a curved plate of which the field is not known",
          "straight_side": "a side of which it is not certain that it is straight",
          "short_line": "a side so short that its two ends may be one point",
          "open_outline": "an outline that does not close or touches itself"}


#: Why ANYgeometry does not divide a field round its openings; None where a curved plate or a doubt says it already.
NOT_DIVIDED = {"curved_field": None, "undecided_field": None, "not_a_rectangle": "an outline that is not quite a rectangle",
               "other_opening": "an opening that is not a rectangle along its sides",
               "openings_touch": "openings with rectangles round them that touch each other or the edge of the plate",
               "edges_too_close": "openings with edges that are nearly, but not quite, in line",
               "line_at_opening": "a line that ends at an opening or in a rounded corner of it",
               "curved_seam": "plates that meet along a curve"}


def _round(side, axis):
    """Whether a side, or a part of it, goes round the axis and not along it.

    A side along the axis leans by 1e-7 at most, and an end goes round by a hundredth of its rise at least; ANYgeometry has nothing between.
    """
    step = np.subtract(side.end, side.start)
    return bool(np.linalg.norm(np.cross(step, axis)) > 1e-3 * np.linalg.norm(step))


def _cylinder(field, sides, divisions):
    """``(PanelCylinder, its four sides)`` of a curved rectangle or strip; an end can have come in several pieces.  ``None``: not certain."""
    strip = field.shape == "curved strip"
    given = (field.side_lengths, field.ends) if strip else (field.axial_length,)
    if not (strip or field.shape == "curved rectangle") or None in (*given, field.arc_width, field.angle, field.axis, field.radius):
        return None
    length, straight = (field.ends[1][1] - field.ends[0][0], float(max(field.side_lengths))) if strip else (field.axial_length, None)
    rise = float(max(high - low for low, high in field.ends)) if strip else 0.
    centre, axis = (np.array(item, dtype=float) for item in field.axis)
    axis = axis / np.linalg.norm(axis)
    axis = axis * np.sign(axis[np.argmax(np.abs(axis) > .5)])           # the same however the cylinder is stored: one component is above 0.57
    groups = []
    for side in sides:
        if groups and _round(groups[-1][-1], axis) == _round(side, axis):
            groups[-1].append(side)
        else:
            groups.append([side])
    if len(groups) > 1 and _round(groups[0][0], axis) == _round(groups[-1][0], axis):
        groups[0] = groups.pop() + groups[0]
    if len(groups) != 4:
        return None
    joined = tuple(own[0] if len(own) == 1 else PanelSide(
        *(tuple(sorted({item for side in own for item in getattr(side, name)})) for name in ("kinds", "plates", "beams", "roles")),
        sum(side.length for side in own), all(side.straight for side in own), own[0].start, own[-1].end) for own in groups)
    arc = next(own for own in groups if _round(own[0], axis))
    turned = lambda point: (lambda offset: offset - offset @ axis * axis)(np.subtract(point, centre))           # noqa: E731
    first, last = turned(arc[0].start), turned(arc[-1].end)
    # The middle of the arc is half of its angle from each end, on the side where its points are.
    half, points = field.angle / 2, [point for line in field.loops[0] for point in line.points]
    for way in (1, -1):
        outward = first * math.cos(half) + way * np.cross(axis, first) * math.sin(half)
        outward = outward / np.linalg.norm(outward)
        made = PanelCylinder(float(field.radius), float(field.angle), tuple(centre.tolist()), tuple(axis.tolist()), tuple(outward.tolist()),
                             float(length), float(field.arc_width), straight, rise)
        place = made.unrolled(np.array([*points, arc[-1].end])) - centre
        tangent, near = np.cross(axis, outward), 1e-3 * min(made.width, made.length)
        if (np.abs(place @ axis).max() <= made.length / 2 + near and np.abs(place @ tangent).max() <= made.width / 2 + near
                and abs(abs(place[-1] @ tangent) - made.width / 2) <= near
                and abs(abs((made.unrolled(first + centre) - centre) @ tangent) - made.width / 2) <= near):
            face = field.cells[0][0]            # ANYgeometry's normals point away from the axis, whatever the plate's own normal does
            at = made.rolled(centre + made.radius * outward)
            return (made, joined) if np.dot(divisions[face].normal(at), outward) > .99 else None
    return None


class _Joints:
    """What the plates do at their common lines; each plate is gone through once."""

    def __init__(self, divisions):
        self._divisions, self._known = divisions, {}

    def _of(self, face):
        """``({other plate: lines of this one with it}, {line: how many cells it bounds})``"""
        if face not in self._known:
            division, lines, uses = self._divisions.get(face), defaultdict(list), defaultdict(int)
            for line in division.lines if division is not None else ():
                for other in {plate.face for plate in line.plates}:
                    lines[other].append(line)
            for loops in division.cells if division is not None else ():
                for number, _forward in (item for loop in loops for item in loop):
                    uses[number] += 1
            self._known[face] = lines, uses
        return self._known[face]

    def through(self, face, line) -> bool:
        """Whether a plate, or that with one that continues it, is on both sides of a line of another plate."""
        lines, uses = self._of(face)
        for own in lines.get(line.face, ()):
            places, ends = np.array([line.points[0], line.points[-1]]), np.array([own.points[0], own.points[-1]])
            if min(np.abs(ends - places).max(), np.abs(ends[::-1] - places).max()) <= 10 * self._divisions[face].tolerance:
                return uses[own.number] > 1 or any(other.relation in ("continues", "tangent") for other in own.plates)
        return False

    def passes(self, line) -> bool:
        """Whether the plate of this line is itself on both sides of it."""
        return self._of(line.face)[1][line.number] > 1

    def square(self, face, line) -> bool:
        """Whether two plates are square to 10 degrees all along a line.  The angle that the line has is that in its middle.

        At the points of the line half a degree less is asked for, because the angle can be a little larger between two of them.
        """
        one, two = self._divisions.get(line.face), self._divisions.get(face)
        if one is None or two is None:
            return False
        for point in line.points:
            normals = one.normal(point), two.normal(point)
            if None in normals or abs(float(np.dot(*normals))) > math.sin(math.radians(9.5)):
                return False
        return True


def _bare_bend(field, axis, joints) -> bool:
    """Whether the plate of a strip only goes on as one other plate, at an angle, somewhere along one of its ends.

    A beam there, a third plate, or one of the two that goes on past the line holds them.  So does a corner that is square to 10 degrees: each
    plate holds the other in its own plane.  What is not certain counts as a bend.
    """
    for side in field.sides:
        for line in side.lines if _round(side, axis) else ():
            if len(line.plates) != 1 or line.members or line.plates[0].relation in ("continues", "tangent"):
                continue
            face = line.plates[0].face
            if not (joints.passes(line) or joints.through(face, line) or joints.square(face, line)):
                return True
    return False


def _doubts(field):
    """One reason per plate, the first, and those that concern the whole field."""
    plates, whole = {}, []
    for doubt in field.undecided:
        reason = DOUBTS.get(doubt.code, "crossings that are not certain")
        if reason is None:
            continue
        if doubt.face is None:
            whole.append(reason)
        else:
            plates.setdefault(doubt.face, reason)
    return sorted(set(plates.values())) + whole


def in_project_numbers(fields, closure):
    """Plate fields of the working model of ``closure``, with the numbers of the project's own plates, lines and members.

    The working model is numbered without gaps, so the numbers differ once a plate, a line or a member has been deleted.
    """
    number = {(work.kind, work.id): source.id for source, work in closure.source_to_work.items()}
    if all(work == source for (_kind, work), source in number.items()):
        return fields

    def faces(given):
        return tuple(number["face", face] for face in given)

    def members(given):
        return tuple(number["member", member] for member in given)

    def line(given):
        return replace(given, face=number["face", given.face], edge=None if given.edge is None else number["edge", given.edge],
                       members=members(given.members), plates=tuple(replace(plate, face=number["face", plate.face]) for plate in given.plates))

    def lines(given):
        return tuple(map(line, given))

    def field(given):
        return replace(
            given, cells=tuple((number["face", face], cell) for face, cell in given.cells), loops=tuple(map(lines, given.loops)),
            sides=tuple(replace(side, lines=lines(side.lines)) for side in given.sides), inside=lines(given.inside),
            contacts=tuple(replace(contact, face=number["face", contact.face], members=members(contact.members), plates=faces(contact.plates))
                           for contact in given.contacts),
            undecided=tuple(replace(doubt, face=None if doubt.face is None else number["face", doubt.face],
                                    operands=tuple((kind, number[kind, item]) for kind, item in doubt.operands)) for doubt in given.undecided))

    return replace(fields, fields=tuple(map(field, fields.fields)), undivided=faces(fields.undivided),
                   plates=tuple(replace(plate, face=number["face", plate.face], lines=lines(plate.lines)) for plate in fields.plates))


def find_panels(project, geometry, plan, found=None) -> PanelSet:
    """The panels of every plate of ``geometry``, a copy of the project's own model, from its plan or survey.

    ``found`` are the plate fields of the plan, if the caller has them already.
    """
    from anygeometry.plate_openings import round_openings
    if found is None:
        from anygeometry.plate_fields import plate_fields
        found = plate_fields(geometry, plan)
    beams = _Beams(project, geometry)
    seen = {(line.face, line.number): _panel_line(line, beams, plate.tolerance) for plate in found.plates for line in plate.lines}
    roles = _roles(beams, found.plates, seen)
    for plate in found.plates if roles else ():
        for line in plate.lines:
            known = seen[line.face, line.number]
            role = _first_role({roles.get((line.face, member)) for member in line.members}) if known.kind == "beam" else ""
            if role:
                seen[line.face, line.number] = PanelLine("beam", known.points, known.plates, known.beams, known.plate, role)
    divided, why, divisions = {}, {}, {plate.face: plate for plate in found.plates}
    joints = _Joints(divisions)
    for item in round_openings(found, least_angle=_SMALL_KNUCKLE):
        if item.parts:
            divided[item.field] = item.parts
        else:
            told = item.reason == "not_a_rectangle" and found.fields[item.field].shape != "rectangle"           # by its shape
            why[item.field] = None if told else NOT_DIVIDED.get(item.reason, "an opening that the plate could not be divided around")
    panels = [panel for number, field in enumerate(found.fields) for panel in (
        [_beside(project, field, part, seen, beams) for part in divided[number]] if number in divided else
        [_whole(project, field, seen, beams, why.get(number), divisions, joints)])]
    if divided:
        panels.sort(key=lambda panel: panel.cells[0])
    return PanelSet(tuple(panels), found.undivided)


def _seen(line, points, seen):
    """A line of ANYgeometry as a panel sees it, between these points."""
    known = seen[line.face, line.number]
    return known if points is known.points else PanelLine(
        known.kind, points, known.plates, known.beams, known.plate, known.role, () if points == known.points[::-1] else known.points)


def _whole(project, field, seen, beams, why, divisions, joints):
    loops = tuple(tuple(_seen(line, line.points, seen) for line in loop) for loop in field.loops)
    sides = tuple(_side([seen[line.face, line.number] for line in side.lines], side.length, side.straight, side.start, side.end)
                  for side in field.sides)
    cylinder, sides = _cylinder(field, sides, divisions) or (None, sides)
    if cylinder is not None and cylinder.straight is not None and _bare_bend(field, cylinder.axis, joints):
        cylinder = replace(cylinder, bend=True)
    shape = field.shape if cylinder else "curved plate" if field.shape in ("curved", "curved rectangle", "curved strip") else field.shape
    return _panel(project, field, shape, sides, loops, [line for loop in loops for line in loop], seen, beams, field.curved and not cylinder,
                  (OPENING, why) if len(loops) > 1 else (), cylinder=cylinder)


def _beside(project, field, part, seen, beams):
    """The panel of a rectangle beside an opening.  The lines on its sides decide about it, and its outline is what is drawn."""
    def drawn(item):
        return PanelLine("open", item.points, plate=item.face) if item.line is None else _seen(item.line, item.points, seen)

    rim = {(line.face, line.number) for loop in field.loops[1:] for line in loop}
    lines = [[drawn(item) for item in side.lines] for side in part.sides]
    sides = tuple(_side(there, side.length, True, side.start, side.end) for there, side in zip(lines, part.sides))
    free = any(item.line and (item.face, item.line.number) in rim and seen[item.face, item.line.number].kind == "free"
               for side in part.sides for item in side.lines)
    return _panel(project, part, "rectangle", sides, (tuple(map(drawn, part.outline)),), [line for there in lines for line in there],
                  seen, beams, False, (BESIDE_OPENING,), free, part.regions)


def _panel(project, field, shape, sides, loops, lines, seen, beams, curved, opening, free=False, regions=(), cylinder=None):
    """A field, or a part of one, with its reasons, ``opening`` those that an opening gives.

    ``free``: a side has a free edge of an opening, which is no end of the panel.
    """
    faces = sorted({face for face, _number in field.cells})
    inside = tuple(_seen(line, line.points, seen) for line in field.inside)
    refused, unclear = [], _doubts(field)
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
    if curved:
        refused.append("a curved plate")
    else:
        refused += filter(None, opening)
    if shape in SHAPE_REASONS:
        refused.append(SHAPE_REASONS[shape])
    refused += ["a beam that ends inside" if line.kind == "beam" else "a plate that ends inside" for line in inside]
    refused += [reason for contact in field.contacts for there, reason in (
        (contact.members, "a beam that meets it in a point"), (contact.plates, "a plate that touches it in a point")) if there]
    kinds = {line.kind for line in lines}
    if free or "free" in kinds and not _free_only_at_ends(loops, sides, shape, cylinder):
        refused.append("a free edge")
    unclear += [reason for kind, reason in UNCLEAR_SIDES.items() if kind in kinds]
    if any(line.beams and None in beams.sections(line.beams) for line in lines):
        unclear.append("a beam without a section")
    return Panel(field.cells, sides, 0 if curved else max(0, len(loops) - 1), shape,
                 *((field.length, field.width) if cylinder is None else (cylinder.straight or cylinder.length, cylinder.width)), thicknesses.pop() if len(thicknesses) == 1 else None,
                 materials.pop() if len(materials) == 1 else None, tuple(dict.fromkeys(refused)), tuple(dict.fromkeys(unclear)),
                 loops, inside, regions, cylinder)
