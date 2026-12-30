"""Plate panels: the fields between the lines where plates and beams meet a plate.

ANYgeometry finds the fields in its intersection plan, with their lines, shape and doubts (``anygeometry.plate_fields``).  Here
they get their engineering meaning: supports, knuckles, girders and stiffeners, plate properties, and whether a buckling check
can use them.  Nothing is searched for in space and nothing here changes a project.

Whatever a buckling check could not use as it is gets a reason: ``refused`` when the facts are known (an opening, a free
long side, two thicknesses), ``unclear`` when they are not (unknown crossings, a small knuckle).  A panel without a reason is
``ready``: a flat rectangle of one thickness, held on its long sides, with every crossing known.  Its short sides are held
or free; a free one is an end of the panel, and its ``kinds`` say so.

A flat rectangle with rectangular openings is divided further, into rectangles (``anygeometry.plate_openings``).  Nothing holds
the plate along the new lines, so these panels are refused as "beside an opening".

There is no local update.  The search is a few percent of the time that finding the crossings takes after an edit, so it
is always made in full, and the panels after an edit are those of a new calculation.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

import numpy as np

__all__ = ["GIRDER_DEPTH_RATIO", "KNUCKLE_COSINE", "Panel", "PanelLine", "PanelSet", "PanelSide", "find_panels"]

#: Plates at a smaller angle than this (20 degrees) form a knuckle, which may or may not hold a panel.
KNUCKLE_COSINE = math.cos(math.radians(20.))
#: Where two beams cross on a plate, one that is this much deeper carries the other.
GIRDER_DEPTH_RATIO = 1.5
SQUARE = math.cos(math.radians(5.))         # a web or flange within this of the plate's normal has a depth on it
BEAMS_CONTINUE = .94                # cosine: of a beam that ends in a point and one that begins there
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
class Panel:
    cells: tuple                    # (plate, cell of the plan) pairs, as of the plate field; panels beside an opening may share them
    sides: tuple                    # of the outline, in order
    openings: int
    shape: str                      # rectangle | triangle | quadrilateral | polygon | curved outline | curved plate | unknown
    length: float | None            # of a rectangle
    width: float | None
    thickness: float | None
    material: str | None
    refused: tuple                  # reasons, in words
    unclear: tuple
    loops: tuple                    # PanelLine loops, the outline first; empty when it does not close.  Beside an opening with
                                    # the plate in its rounded corners, which the sides leave out
    inside: tuple                   # PanelLines that end inside
    regions: tuple = ()             # of one beside an opening: what of each plate is in it, as ANYgeometry gives it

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


def _free_only_at_ends(loops, sides, shape):
    """Whether only short sides of a rectangle are free, or parts of them: such a side is an end of the panel, as where a model is cut.

    A free long side is no support for the plate, and in a square (to 1e-6) neither side is the short one.
    """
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
    divided, why = {}, {}
    for item in round_openings(found, least_angle=_SMALL_KNUCKLE):
        if item.parts:
            divided[item.field] = item.parts
        else:
            told = item.reason == "not_a_rectangle" and found.fields[item.field].shape != "rectangle"           # by its shape
            why[item.field] = None if told else NOT_DIVIDED.get(item.reason, "an opening that the plate could not be divided around")
    panels = [panel for number, field in enumerate(found.fields) for panel in (
        [_beside(project, field, part, seen, beams) for part in divided[number]] if number in divided else
        [_whole(project, field, seen, beams, why.get(number))])]
    if divided:
        panels.sort(key=lambda panel: panel.cells[0])
    return PanelSet(tuple(panels), found.undivided)


def _seen(line, points, seen):
    """A line of ANYgeometry as a panel sees it, between these points."""
    known = seen[line.face, line.number]
    return known if points is known.points else PanelLine(
        known.kind, points, known.plates, known.beams, known.plate, known.role, () if points == known.points[::-1] else known.points)


def _whole(project, field, seen, beams, why):
    loops = tuple(tuple(_seen(line, line.points, seen) for line in loop) for loop in field.loops)
    sides = tuple(_side([seen[line.face, line.number] for line in side.lines], side.length, side.straight, side.start, side.end)
                  for side in field.sides)
    return _panel(project, field, "curved plate" if field.shape == "curved" else field.shape, sides, loops,
                  [line for loop in loops for line in loop], seen, beams, field.curved, (OPENING, why) if len(loops) > 1 else ())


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


def _panel(project, field, shape, sides, loops, lines, seen, beams, curved, opening, free=False, regions=()):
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
    if free or "free" in kinds and not _free_only_at_ends(loops, sides, shape):
        refused.append("a free edge")
    unclear += [reason for kind, reason in UNCLEAR_SIDES.items() if kind in kinds]
    if any(line.beams and None in beams.sections(line.beams) for line in lines):
        unclear.append("a beam without a section")
    return Panel(field.cells, sides, 0 if curved else max(0, len(loops) - 1), shape,
                 field.length, field.width, thicknesses.pop() if len(thicknesses) == 1 else None,
                 materials.pop() if len(materials) == 1 else None, tuple(dict.fromkeys(refused)), tuple(dict.fromkeys(unclear)),
                 loops, inside, regions)
