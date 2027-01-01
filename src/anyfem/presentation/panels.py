"""What the Panels view draws, prepared where the intersections are calculated; the window only shows it."""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, replace

import numpy as np

from ..plate_panels import Panel, PanelSet, _dot, _unit, find_panels, in_project_numbers

__all__ = ["PanelView", "describe_panel", "describe_plate", "panel_at", "panel_scene", "prepare_panel_view"]

NOT_CALCULATED = "#c3c9cf"
#: Status, its text in the legend and the fill colour.
STATUSES = (("ready", "Ready for a check", "#8fc9a8"), ("refused", "Refused", "#e6a08a"), ("unclear", "Unclear", "#f2d16b"))
#: Line type, its text, colour and width.  Of two that share a line the first is drawn.
LINE_LOOKS = (("unclear", "Unclear line (small knuckle, or not known)", "#ef6c00", 4), ("free", "Free edge", "#c62828", 4),
              ("plate", "Another plate", "#78909c", 2), ("equal", "Beam with unclear role", "#ad1457", 3),
              ("girder", "Girder", "#7e57c2", 4), ("stiffener", "Stiffener", "#1565c0", 2),
              ("beam", "Beam that crosses no other", "#00838f", 2), ("open", "Open line beside an opening: nothing holds the plate", "#37474f", 1))
ANGLE_STEP = np.pi / 18             # between display points round a curved plate


@dataclass(frozen=True)
class PanelView:
    """Panels without their lines, and packed polygons and polylines: a large model has some ten thousand."""
    panels: tuple = ()
    undivided: tuple = ()
    fill_points: np.ndarray | None = None       # all polygons, one after another
    fill_sizes: np.ndarray | None = None        # points per polygon
    fill_panels: np.ndarray | None = None       # panel per polygon
    fill_plates: np.ndarray | None = None       # plate per polygon
    whole: tuple = ()                           # (plate, panels) drawn as the plate itself: its surface has no simple chart
    line_points: np.ndarray | None = None
    line_sizes: np.ndarray | None = None
    line_kinds: tuple = ()
    line_plates: tuple = ()                     # the plates that it lies on
    error: str = ""

    def fills(self):
        ends = np.cumsum(self.fill_sizes)
        return np.split(self.fill_points, ends[:-1]) if len(ends) else []

    def lines(self):
        ends = np.cumsum(self.line_sizes)
        return np.split(self.line_points, ends[:-1]) if len(ends) else []


# ---------------------------------------------------------------------- in the worker
def prepare_panel_view(project, geometry, plan, closure=None) -> PanelView:
    """Never raises: the lines of the Intersections view, which come along, do not depend on it.

    With a ``closure`` the ``geometry`` is its working model, which has numbers of its own."""
    try:
        from anygeometry.plate_fields import plate_fields
        fields = plate_fields(geometry, plan)
        if closure is not None:
            fields, geometry = in_project_numbers(fields, closure), project.geometry
        return _pack(find_panels(project, geometry, plan, fields), {plate.face: plate for plate in fields.plates})
    except Exception as error:                  # noqa: BLE001 - shown to the user, with no panels
        return PanelView(error=f"{type(error).__name__}: {error}")


def _line_kind(line):
    if line.kind == "beam":
        return line.role or "beam"
    return line.kind if line.kind in ("plate", "free", "open") else "unclear"


def _cross(a, b):
    return a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]


def _match_open_lines(lines, single):
    """Cut the open lines that only one panel has at the ends of the others: the panels on the two sides can have them in other pieces."""
    ends = {place: point for _key, places, line, _size in single for place, point in zip(places, line)}
    names, points = list(ends), np.array(list(ends.values()))
    for key, (first, last), (start, end), size in single:
        kind, _points, plates = lines.pop(key)
        step = np.subtract(end, start)
        long = float(np.linalg.norm(step))
        along = (points - start) @ step / long
        away = np.linalg.norm(points - start - along[:, None] * step / long, axis=1)
        stops = [(0., first, start), *sorted((float(along[row]), names[row], ends[names[row]]) for row in np.flatnonzero(
            (away <= size) & (along > size) & (along < long - size)).tolist()), (long, last, end)]
        for (_at, one, a), (_to, two, b) in zip(stops, stops[1:]):
            if one != two:
                lines.setdefault((min(one, two), max(one, two), None), (kind, (a, b), set()))[2].update(plates)


def _pack(found: PanelSet, divisions) -> PanelView:
    from anygeometry.plate_fields import same_places
    rank = {kind: index for index, (kind, *_rest) in enumerate(LINE_LOOKS)}
    lines, polygons, owners, plates, whole = {}, [], [], [], {}
    drawn = [[(line, line.whole or line.points) for line in (*(line for loop in panel.loops for line in loop), *panel.inside)]
             for panel in found.panels]
    single = {}                                         # the open lines that only one panel has, else None
    places = iter(same_places([point for items in drawn for _line, points in items for point in (
        points[0], points[-1], points[len(points) // 2])],
        [divisions[line.plate].tolerance for items in drawn for line, _points in items for _point in range(3)]))     # each with that of its plate
    for index, panel in enumerate(found.panels):
        for line, points in drawn[index]:
            kind = _line_kind(line)
            one, two, middle = next(places), next(places), next(places)
            key = min(one, two), max(one, two), middle if len(points) > 2 else None
            known = lines.get(key)
            if known is None or rank[kind] < rank[known[0]]:
                lines[key] = kind, _thinned(points), known[2] if known else set()
            lines[key][2].add(line.plate)
            if kind == "open" and one != two:
                single[key] = None if key in single else (key, (one, two), points, divisions[line.plate].tolerance)
        for plate, made in _fill(panel, divisions):
            if made is None:
                whole.setdefault(plate, []).append(index)
                continue
            polygons += made
            owners += [index] * len(made)
            plates += [plate] * len(made)
    _match_open_lines(lines, [item for key, item in single.items() if item and lines[key][0] == "open"])
    drawn = [points for _kind, points, _plates in lines.values()]
    return PanelView(
        tuple(replace(panel, loops=(), inside=(), regions=()) for panel in found.panels), found.undivided,
        np.concatenate(polygons) if polygons else np.empty((0, 3)), np.array([len(item) for item in polygons], dtype=np.int64),
        np.array(owners, dtype=np.int64), np.array(plates, dtype=np.int64),
        tuple((plate, tuple(items)) for plate, items in sorted(whole.items())),
        np.array([point for points in drawn for point in points], dtype=float).reshape(-1, 3),
        np.array([len(points) for points in drawn], dtype=np.int64), tuple(kind for kind, _points, _plates in lines.values()),
        tuple(tuple(sorted(faces)) for _kind, _points, faces in lines.values()))


def _fill(panel: Panel, divisions):
    """``(plate, polygons)`` for each plate of the panel; None instead of polygons when it has no chart."""
    if panel.shape == "rectangle" and len(panel.cells) == 1 and not panel.openings and not panel.regions:
        ring = np.array([side.start for side in panel.sides])
        normal = divisions[panel.cells[0][0]].surface.normal
        return [(panel.cells[0][0], [ring if _dot(_cross(ring[1] - ring[0], ring[2] - ring[1]), normal) > 0 else ring[::-1]])]
    faces = {face for face, _number in panel.cells}
    if len(faces) == 1 and panel.loops:
        face = next(iter(faces))
        made = _chart_polygons(divisions[face].surface, [_ring(line.points for line in loop) for loop in panel.loops])
        if made is not None:
            return [(face, made)]
    if panel.regions:                                   # its cells are those of other panels too
        return [(face, _chart_polygons(divisions[face].surface, [np.array(ring) for ring in rings])) for face, rings in panel.regions]
    found = []
    for face, number in panel.cells:
        item = divisions[face]
        found.append((face, _chart_polygons(item.surface, [
            _ring(item.lines[index].points[::1 if forward else -1] for index, forward in loop) for loop in item.cells[number]])))
    return found


def _ring(lines):
    return np.array([point for points in lines for point in _thinned(points)[:-1]], dtype=float)


def _thinned(points):
    """Every second, fourth ... point of a curve that hardly bends; the same ones from either end.

    No point that is left out is further than .2 % of the length of the curve from the polyline: over ``n`` steps a chord
    is at most ``n * n / 8`` times the largest second difference away.
    """
    if len(points) == 2:
        return points
    steps = [tuple(b - a for a, b in zip(*pair)) for pair in zip(points[:-4:4], points[4::4])]
    lengths, bend = [math.hypot(*step) for step in steps], 0.
    if not all(lengths):
        return points
    for one, two, product in zip(steps, steps[1:], (a * b for a, b in zip(lengths, lengths[1:]))):
        bend += math.acos(max(-1., min(1., (one[0] * two[0] + one[1] * two[1] + one[2] * two[2]) / product)))
    wanted = bend * 4 / 3 / ANGLE_STEP
    turn = max((a[0] - 2 * b[0] + c[0]) ** 2 + (a[1] - 2 * b[1] + c[1]) ** 2 + (a[2] - 2 * b[2] + c[2]) ** 2
               for a, b, c in zip(points, points[1:], points[2:]))
    allowed = (8 * .002 * sum(lengths)) ** 2
    return points[::next((every for every in (16, 8, 4, 2) if 16 / every >= wanted and every ** 4 * turn <= allowed), 1)]


def _chart_polygons(support, rings):
    """Convex polygons, anticlockwise about the surface normal, of the region between rings of points.

    On a plane, cylinder or cone; None on another surface.
    """
    from anygeometry import Cone, Cylinder, Plane
    if type(support) is Plane:
        normal = tuple(map(float, support.normal))
        smallest = min(range(3), key=lambda axis: abs(normal[axis]))
        first = _unit(_cross(normal, tuple(float(axis == smallest) for axis in range(3))))
        first, second, origin = np.array(first), np.array(_cross(normal, first)), rings[0][0]
        flat = [np.stack(((ring - origin) @ first, (ring - origin) @ second), axis=1) for ring in rings]
        if len(flat) == 1 and _convex(flat[0]):
            return [rings[0] if _area(flat[0]) > 0 else rings[0][::-1]]
        return [origin + item[:, :1] * first + item[:, 1:] * second for item in _slabs(flat)]
    if type(support) not in (Cylinder, Cone):
        return None
    axis, origin = np.asarray(support.axis, dtype=float), np.asarray(support.origin, dtype=float)
    first = np.asarray(support.radial_direction, dtype=float)
    second = np.array(_cross(axis.tolist(), first.tolist()))
    if type(support) is Cylinder:
        start, slope = float(support.radius), 0.
    else:
        start, slope = float(support.radius_start), (float(support.radius_end) - float(support.radius_start)) / float(support.height)
    flat = []
    for ring in rings:
        offset = ring - origin
        angle = np.unwrap(np.arctan2(offset @ second, offset @ first))
        if abs(angle[-1] - angle[0] + (angle[0] - angle[-1] + np.pi) % (2 * np.pi) - np.pi) > 1e-6:
            return None                         # goes once round
        if flat:                                # an opening, on the same turn as the outline
            angle = angle + 2 * np.pi * np.round((flat[0][:, 0].mean() - angle.mean()) / (2 * np.pi))
        flat.append(_without_straight_points(np.stack((angle, offset @ axis), axis=1), max(start, 1e-300)))
    low, high = flat[0].min(axis=0), flat[0].max(axis=0)
    stations = np.linspace(low[0], high[0], max(2, int(np.ceil((high[0] - low[0]) / ANGLE_STEP)) + 1))
    if len(flat) == 1 and abs(_area(flat[0])) >= (1 - 1e-9) * np.prod(high - low):
        made = [np.array(((a, low[1]), (b, low[1]), (b, high[1]), (a, high[1]))) for a, b in zip(stations, stations[1:])]
    else:
        made = _slabs(flat, stations)
    if not made:
        return []
    sizes = [len(item) for item in made]
    angle, along = np.concatenate(made).T
    radius = start + slope * along
    points = origin + along[:, None] * axis + (radius * np.cos(angle))[:, None] * first + (radius * np.sin(angle))[:, None] * second
    return np.split(points, np.cumsum(sizes)[:-1])


def _without_straight_points(ring, radius):
    """Without the points inside straight lines of the chart, which most curves on a cylinder are."""
    step = (_next(ring) - ring) * (radius, 1.)
    before = np.concatenate((step[-1:], step[:-1]))
    turn = np.abs(before[:, 0] * step[:, 1] - before[:, 1] * step[:, 0])
    keep = turn > 1e-6 * np.linalg.norm(before, axis=1) * np.linalg.norm(step, axis=1)
    return ring[keep] if keep.sum() >= 3 else ring


def _next(ring):
    return np.concatenate((ring[1:], ring[:1]))


def _area(ring):
    after = _next(ring)
    return .5 * float((ring[:, 0] * after[:, 1] - after[:, 0] * ring[:, 1]).sum())


def _convex(ring):
    step = _next(ring) - ring
    after = _next(step)
    turn = step[:, 0] * after[:, 1] - step[:, 1] * after[:, 0]
    size = np.abs(step).max(axis=1)
    small = 1e-12 * max(1e-300, float(size.max())) * (size + _next(size))       # rounding; a little recess of a long plate is more
    return len(ring) < 4 or bool(np.all(turn >= -small) or np.all(turn <= small))


def _slabs(rings, stations=()):
    """Trapezoids between the vertical lines through every point: right for any outline with openings."""
    begin = np.concatenate(rings)
    end = np.concatenate([_next(ring) for ring in rings])
    cuts = np.unique(np.concatenate((begin[:, 0], np.asarray(stations, dtype=float))))
    cuts = cuts[np.concatenate(([True], np.diff(cuts) > 1e-9 * max(1e-300, cuts[-1] - cuts[0])))]
    low, high = np.minimum(begin[:, 0], end[:, 0]), np.maximum(begin[:, 0], end[:, 0])
    polygons = []
    for left, right in zip(cuts, cuts[1:]):
        middle = (left + right) / 2
        a, b = (item[(low < middle) & (high > middle)] for item in (begin, end))
        slope = (b[:, 1] - a[:, 1]) / (b[:, 0] - a[:, 0])
        order = np.argsort(a[:, 1] + slope * (middle - a[:, 0]))
        ends = np.minimum(a[:, 1], b[:, 1]), np.maximum(a[:, 1], b[:, 1])       # a line can end a little before the slab does
        at = [np.clip(a[:, 1] + slope * (x - a[:, 0]), *ends)[order] for x in (left, right)]
        for one in range(0, len(order) - 1, 2):
            polygons.append(np.array(((left, at[0][one]), (right, at[1][one]), (right, at[1][one + 1]), (left, at[0][one + 1]))))
    return polygons


# ---------------------------------------------------------------------- in the window
def panel_scene(scene, found, *, mesh=False):
    """The model with its panels filled by status and their side lines by type.

    ``found`` is the present :class:`~anyfem.presentation.intersections.IntersectionSet`.  Without panels every plate is
    grey and the note says why.  A click selects the plate, as in the ordinary view.
    """
    from anygeometry.entities import EntityRef
    from ..ui.scene import Polyline
    result = scene.copy()
    if mesh:
        result.legend = {"title": "Plate panels", "entries": (), "note": "The panels are shown in Model"}
        return result
    view = None if found is None else found.panels
    ready = view is not None and not view.error
    result.points = []
    result.faces, result.lines = [], []
    colour = {status: value for status, _text, value in STATUSES}
    by_plate, whole = {}, {}
    if ready:
        for polygon, index, plate in zip(view.fills(), view.fill_panels.tolist(), view.fill_plates.tolist()):
            by_plate.setdefault(plate, []).append((polygon, index))
        for plate, items in view.whole:
            whole[plate] = max((view.panels[index].status for index in items), key=("ready", "refused", "unclear").index)
            by_plate.pop(plate, None)
    unknown = set()
    for patch in scene.faces:
        if getattr(patch.ref, "kind", "face") == "edge":
            continue                            # the bodies of beams would hide the panels
        polygons, colours, owners, visible, groups, done = [], [], [], [], [], set()
        for number, polygon in enumerate(patch.polygons):
            seen = patch.owners_for_polygon(number) if patch.polygon_visibility_owners is None else patch.polygon_visibility_owners[number]
            plate = next((ref.id for ref in seen if getattr(ref, "kind", None) == "face"), None)
            mine = patch.owners_for_polygon(number), seen
            if plate in by_plate:
                if plate not in done:
                    done.add(plate)
                    for shape, index in by_plate[plate]:
                        polygons.append(shape)
                        colours.append(colour[view.panels[index].status])
                        owners.append(mine[0]); visible.append(mine[1]); groups.append(("panel", index))
                continue
            polygons.append(polygon)
            colours.append(colour[whole[plate]] if plate in whole else NOT_CALCULATED)
            owners.append(mine[0]); visible.append(mine[1]); groups.append(("plate", plate))
            if plate not in whole:
                unknown.add(plate)
        result.faces.append(replace(
            patch, polygons=polygons, colors=colours, polygon_node_ids=None, outline_groups=groups, filled=True,
            polygon_owners=None if patch.polygon_owners is None else owners,
            polygon_visibility_owners=None if patch.polygon_visibility_owners is None else visible))
    entries = []
    if ready:
        looks = {kind: (text, value, width) for kind, text, value, width in LINE_LOOKS}
        plates = {number: EntityRef("face", number) for faces in view.line_plates for number in faces}
        for points, kind, faces in zip(view.lines(), view.line_kinds, view.line_plates):
            _text, value, width = looks[kind]
            result.lines.append(Polyline(None, points, color=value, width=width, annotation=True,
                                         hidden_with=tuple(plates[number] for number in faces)))
        counts, kinds = Counter(panel.status for panel in view.panels), set(view.line_kinds)
        entries = [(f"{text}: {counts[status]}", value) for status, text, value in STATUSES if counts[status]]
        entries += [(text, value) for kind, text, value, _width in LINE_LOOKS if kind in kinds]
    if unknown and result.faces:
        entries.insert(0, ("Plates not divided" if ready else "Not calculated", NOT_CALCULATED))
    result.legend = {"title": "Plate panels", "entries": entries, "note": _note(found, view, ready, bool(result.faces))}
    return result


def _note(found, view, ready, plates):
    if not plates:
        return "No plates to show"
    if view is not None and view.error:
        return f"The panels could not be found: {view.error}"
    if not ready:
        return "Not calculated" if found is None else found.note
    notes = []
    for label, name in (("Refused", "refused"), ("Unclear", "unclear")):
        counts = Counter(reason for panel in view.panels for reason in getattr(panel, name))
        if counts:
            notes.append(f"{label}: " + ", ".join(f"{reason} ({count})" for reason, count in counts.most_common()))
    if view.undivided:
        notes.append(f"{len(view.undivided)} plate(s) could not be divided into panels")
    if found.note:
        notes.append(found.note)
    if view.panels:
        notes.append("Click a panel for its sides and reasons")
    return ". ".join(notes)


def _met(points, sizes, origin, direction):
    """``(distance, polygon, its triangle, u, v)`` of the plane polygons that a ray meets, nearest first.

    The triangle is given by its second point: it has the first point of the polygon, this one and the next, and the
    ray meets it at the first point + u (second - first) + v (next - first).
    """
    starts = np.cumsum(sizes) - sizes
    fans = sizes - 2                            # triangles that share the first point of the polygon
    owner = np.repeat(np.arange(len(fans)), fans)
    second = np.repeat(starts, fans) + np.arange(len(owner)) - np.repeat(np.cumsum(fans) - fans, fans) + 1
    corner = points[starts[owner]]
    one, two = points[second] - corner, points[second + 1] - corner
    across, away = np.cross(direction, two), origin - corner
    size = np.einsum("ij,ij->i", one, across)
    met = np.abs(size) > 0                      # not a ray along the plate, nor a triangle without area
    owner, second = owner[met], second[met]
    one, two, across, away, size = one[met], two[met], across[met], away[met], size[met]
    u = np.einsum("ij,ij->i", away, across) / size
    turned = np.cross(away, one)
    v = turned @ direction / size
    distance = np.einsum("ij,ij->i", two, turned) / size
    met = np.flatnonzero((u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (distance > 0))
    return sorted((float(distance[item]), int(owner[item]), int(second[item]), float(u[item]), float(v[item]))
                  for item in met)


def _place(points, sizes, polygon, second, u, v):
    """The corners of the triangle that a ray meets, and their shares in the place where it does."""
    first = int(np.sum(sizes[:polygon]))
    return points[[first, second, second + 1]], np.maximum((1 - u - v, u, v), 0)


def kept(planes, place) -> bool:
    """Whether section planes leave a place of a drawn polygon (see :func:`_place`).

    Like the viewer, from the distances of the corners: those of the place itself are lost in rounding for a plate
    along or nearly along the plane.
    """
    corners, shares = place
    return all(sum(share * plane.signed_distance(corner) for share, corner in zip(shares, corners)) >= 0
               for plane in planes)


def panel_at(view, origin, direction, shown=lambda plate, place: True, scene=None):
    """``(plate, panel, point, place)`` where a ray first meets a plate, or None; for the place see :func:`_place`.

    ``shown`` says what is not hidden or cut away.  The panel is None on a plate that ``scene`` draws without its panels.
    """
    origin, direction = np.asarray(origin, dtype=float), np.asarray(direction, dtype=float)
    met = [] if not len(view.fill_sizes) else [
        (distance, int(view.fill_plates[item]), int(view.fill_panels[item]),
         (view.fill_points, view.fill_sizes, item, *where))
        for distance, item, *where in _met(view.fill_points, view.fill_sizes, origin, direction)]
    plain = {*view.undivided, *(plate for plate, _panels in view.whole)}
    if plain and scene is not None:
        polygons, plates = [], []
        for patch in scene.faces:
            for number, polygon in enumerate(patch.polygons):
                seen = (patch.owners_for_polygon(number) if patch.polygon_visibility_owners is None
                        else patch.polygon_visibility_owners[number])
                plate = next((ref.id for ref in seen if getattr(ref, "kind", None) == "face"), None)
                if plate in plain and len(polygon) > 2:
                    polygons.append(np.asarray(polygon, dtype=float)); plates.append(plate)
        if polygons:
            sizes = np.array([len(polygon) for polygon in polygons])
            points = np.concatenate(polygons)
            met += [(distance, plates[item], None, (points, sizes, item, *where)) for distance, item, *where in
                    _met(points, sizes, origin, direction)]
    for distance, plate, panel, where in sorted(met, key=lambda item: item[0]):
        place = _place(*where)
        if shown(plate, place):
            return plate, panel, origin + distance * direction, place
    return None


SIDE_NAMES = {"plate": "another plate", "beam": "beam", "free": "free edge", "knuckle": "small knuckle",
              "smooth": "smooth change to a curved plate", "unknown": "not known", "open": "open to the panel beside it",
              "seam": "seam that differs between its two plates"}
ROLE_NAMES = {"girder": "girder", "stiffener": "stiffener", "equal": "beam with unclear role"}


def describe_plate(view, plate) -> str:
    """In words, for a plate whose panels are not drawn one by one; empty for any other."""
    if plate in view.undivided:
        return f"Plate {plate} could not be divided into panels"
    panels = [view.panels[index] for owner, items in view.whole if owner == plate for index in items]
    if not panels:
        return ""
    reasons = sorted({f"Unclear: {reason}" for panel in panels for reason in panel.unclear}
                     | {f"Refused: {reason}" for panel in panels for reason in panel.refused})
    return "\n".join([f"Plate {plate}: {len(panels)} panel(s), not drawn one by one on this kind of surface", *reasons])


def describe_panel(panel, project) -> str:
    """The panel in words, a line each."""
    size = "" if panel.length is None else (f" {project.units.format(panel.length, 'length')}"
                                            f" x {project.units.format(panel.width, 'length')}")
    text = [f"Panel: {panel.shape}{size}"]
    plates = sorted({face for face, _number in panel.cells})
    thickness = "thickness not known" if panel.thickness is None else project.units.format(panel.thickness, "length")
    text.append(f"Plate {', '.join(map(str, plates))}, {thickness}, {panel.material or 'material not known'}")
    for number, side in enumerate(panel.sides[:6], 1):
        names = []
        for kind in side.kinds:
            name, sections = SIDE_NAMES[kind], ", ".join(sorted({str(project.edge_sections.get(edge)) for edge in side.beams}))
            if kind == "beam":
                name = f"{' and '.join(ROLE_NAMES[role] for role in side.roles) or name} ({sections})"
            elif kind == "plate" and side.beams and "beam" not in side.kinds:
                name += f", with beam ({sections})"
            names.append(name)
        text.append(f"Side {number}, {project.units.format(side.length, 'length')}: {', '.join(names)}")
    if len(panel.sides) > 6:
        text.append(f"and {len(panel.sides) - 6} more sides")
    text += [f"Unclear: {reason}" for reason in panel.unclear] + [f"Refused: {reason}" for reason in panel.refused]
    if panel.status == "ready":
        text.append("Ready for a check")
    return "\n".join(text)
