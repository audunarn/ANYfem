"""The elements of each plate panel.

The mesher divides a plate along the cells of the intersection plan and lists the elements per cell; afterwards the lists
are merged to the authored plates.  Here the panels are found from that very plan, before it is applied, and the lists
are kept.  A panel and its elements therefore always belong together, also when the model is edited after the mesh.
The same is done for a panel on a cylinder, rolled out into a plane (``plate_panels.PanelCylinder``); of a strip the nodes show where its ends are.

Nothing is searched for in space.  The areas, centres and edges of the elements are compared with the exact outline as a check.
Nothing here changes the mesh, its hash or the project.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field, replace
from itertools import chain
from types import SimpleNamespace

import numpy as np

from .plate_panels import Panel, PanelLine, _round, find_panels, in_project_numbers

__all__ = ["MeshPanels", "PanelListener", "PreparedPanels", "attributes"]

#: Of the area and the size of a panel: rounding, far below any wrong or missing element.
AREA_TOLERANCE = 1e-9
CENTRE_TOLERANCE = 1e-9
#: m per m, for a node on the outline.
ON_LINE = 1e-7
#: m, for a node on the cylinder of its panel.
ON_CYLINDER = 1e-6
#: The same for a strip with slanted ends: the mesher puts nodes between these up to some micrometres beside the cylinder.
STRIP_ON_CYLINDER = 1e-5
#: Of the length of an element side inside such a strip: how far its middle node can be from the line between its corners.
MOST_BOW = .1


def attributes(project) -> tuple:
    """What the panels take from the project beside the plan.  With another answer than when they were found, they are out of date."""
    return (str(project.geometry.model_id), int(project.geometry.revision),
            *(dict(getattr(project, name)) for name in ("face_sections", "plate_sections", "edge_sections", "beam_sections")),
            deepcopy(dict(project.materials)))          # the only ones that can be changed in place


@dataclass(frozen=True)
class MeshPanels:
    """Panels with their elements; ``reasons`` has a text for each panel whose elements could not be proved, else ""."""
    panels: tuple[Panel, ...] = ()
    elements: tuple[tuple[int, ...], ...] = ()
    reasons: tuple[str, ...] = ()
    undivided: tuple[int, ...] = ()
    problem: str = ""                       # why the mesh has no panels at all
    attributes: tuple | None = field(default=None, compare=False, repr=False)       # of the project then, see ``attributes``

    def renumbered(self, elements) -> MeshPanels:
        """For the same mesh with other element numbers; ``elements`` gives the new number of every old one."""
        return replace(self, elements=tuple(tuple(int(elements[number]) for number in own) for own in self.elements))


class PanelListener:
    """Finds the panels of a mesh job when it has its plan (``plan_listener`` of the structural preparation)."""

    def __init__(self, project, closure):
        self._project, self._closure = project, closure
        self._found, self._fields, self._attributes = None, None, None
        self._cells, self._work, self._problem = {}, {}, "the mesh was made without an intersection plan"

    def __call__(self, geometry, plan):
        # A failure here must not stop the mesh: the mesh then has no panels, and says why.
        try:
            self._problem = self._unusable()
            if not self._problem:
                self._attributes = attributes(self._project)
                from anygeometry.plate_fields import plate_fields
                # In the numbers of the project, as ``current`` needs them too
                self._fields = in_project_numbers(plate_fields(geometry, plan), self._closure)
                self._found = find_panels(self._project, self._project.geometry, None, self._fields)
                self._work = {source.id: work.id for source, work in self._closure.source_to_work.items() if source.kind == "face"}
                cells = {item.face_id: len(item.cells) for item in plan.arrangements}
                self._cells = {face: cells[work] for face, work in self._work.items() if work in cells}
        except Exception as error:          # noqa: BLE001
            self._found, self._problem = None, f"the panels could not be found: {type(error).__name__}: {error}"

    def _unusable(self):
        project, geometry = self._project, self._project.geometry
        members = {source.id for source in self._closure.source_to_work if source.kind == "member"}         # those in the mesh
        owned = {use.edge_id for use in geometry.member_edge_uses.values() if use.member_id in members}
        if not owned >= set(project.edge_sections) or project.mesh_members() != members:
            return "the mesh leaves out a beam that may divide a plate"
        return ""

    def prepared(self, working) -> PreparedPanels:
        """After the plan is applied: the prepared plates of each panel."""
        from anygeometry import EntityRef
        if self._found is None:
            return PreparedPanels((), (), (), (), self._problem)
        children = {}
        for face in {face for panel in self._found.panels for face, _cell in panel.cells}:
            work = self._work[face]
            made = tuple(item.id for item in working.resolve_ref(EntityRef("face", work)))
            if not made and work in working.faces:
                made = (work,)
            children[face] = made if len(made) == self._cells.get(face, 1) else ()
        return _placed(self._found, children, self._fields, self._attributes)


def _placed(found, children, fields, known_attributes):
    faces, reasons = [], []
    for panel in found.panels:
        known = all(children.get(face) for face, _cell in panel.cells)
        faces.append(tuple(children[face][cell] for face, cell in panel.cells) if known else ())
        reasons.append("" if known else "the mesh divided the plate in another way than the plan")
    return PreparedPanels(found.panels, tuple(faces), tuple(reasons), found.undivided, "", known_attributes, children, fields)


@dataclass(frozen=True)
class PreparedPanels:
    panels: tuple[Panel, ...]
    faces: tuple[tuple[int, ...], ...]      # prepared plates of each panel
    reasons: tuple[str, ...]
    undivided: tuple[int, ...]
    problem: str = ""
    attributes: tuple | None = field(default=None, compare=False, repr=False)
    children: dict = field(default_factory=dict, compare=False, repr=False)         # plate -> its prepared plates, one per cell
    fields: object = field(default=None, compare=False, repr=False)               # of the plan: only that model at that revision gives them

    def __deepcopy__(self, memo):
        return self                         # immutable, and kept with the prepared model

    def current(self, project) -> PreparedPanels:
        """For the project as it is now.  The kept preparation has the right plates and cells, but sections may have changed."""
        if self.problem or self.fields is None:
            return self
        now = attributes(project)
        if now == self.attributes:
            return self
        try:                                # the fields have the numbers of the project
            return _placed(find_panels(project, project.geometry, None, self.fields), self.children, self.fields, now)
        except Exception as error:          # noqa: BLE001
            return PreparedPanels((), (), (), (), f"the panels could not be found again: {type(error).__name__}: {error}")

    def on_mesh(self, mesh) -> MeshPanels:
        """The elements of each panel, from a mesh whose lists are still those of the prepared plates."""
        elements, reasons = [], []
        for panel, faces, reason in zip(self.panels, self.faces, self.reasons):
            own = tuple(int(element) for face in faces for element in mesh.elements_of_face.get(face, ()))
            if not reason:
                reason = "a panel without elements" if not own else _differs(panel, own, mesh)
            elements.append(own)
            reasons.append(reason)
        return MeshPanels(self.panels, tuple(elements), tuple(reasons), self.undivided, self.problem, self.attributes)


def element_corners(mesh, element) -> np.ndarray:
    """Corner points, without middle nodes."""
    nodes = mesh.quads.get(element)
    nodes = mesh.tris[element][:3] if nodes is None else nodes[:4]
    return np.array([mesh.nodes[node] for node in nodes], dtype=float)


def polygon_measures(points, origin):
    """Vector area of a flat polygon, and its first moment ``integral (x - origin) dA`` along that vector's direction."""
    x = np.asarray(points, dtype=float) - origin
    parts = np.cross(x, np.roll(x, -1, axis=0)) / 2
    vector = parts.sum(axis=0)
    size = float(np.linalg.norm(vector))
    if not size:
        return vector, np.zeros(3)
    return vector, ((parts @ (vector / size))[:, None] * (x + np.roll(x, -1, axis=0)) / 3).sum(axis=0)


def exact_outline(panel) -> bool:
    """Whether straight lines bound the panel, so that its polygon is exact; on a cylinder when it is rolled out."""
    return panel.cylinder is not None or bool(panel.loops) and panel.shape != "curved plate" and all(len(line.points) == 2 for loop in panel.loops for line in loop)


def panel_measures(panel, origin):
    """Area and first moment of the outline less the openings."""
    area, moment = 0., np.zeros(3)
    for number, loop in enumerate(panel.loops):
        vector, first = polygon_measures([point for line in loop for point in line.points[:-1]], origin)
        sign = -1 if number else 1
        area, moment = area + sign * float(np.linalg.norm(vector)), moment + sign * first
    return area, moment


def _differs(panel, elements, mesh) -> str:
    """Why the elements do not fill the outline exactly; "" when they do, or when a curved outline cannot tell."""
    if not exact_outline(panel):
        return ""
    if panel.cylinder is not None:
        strip = panel.cylinder.straight is not None
        panel, mesh = (_strip_rolled_out if strip else _rolled_out)(panel, elements, mesh)
        if mesh is None:
            return "elements that are not on the cylinder of the panel"
        if isinstance(mesh, str):
            return mesh
    origin = np.array(panel.loops[0][0].points[0])
    area, moment = panel_measures(panel, origin)
    size = max(float(np.linalg.norm(np.subtract(line.points[0], origin))) for line in panel.loops[0])
    total, first = 0., np.zeros(3)
    for element in elements:
        vector, part = polygon_measures(element_corners(mesh, element), origin)
        total, first = total + float(np.linalg.norm(vector)), first + part
    if abs(total - area) > AREA_TOLERANCE * area:
        return f"elements with another area than the panel ({total:.9g} and {area:.9g} m2)"
    if np.linalg.norm(first - moment) > CENTRE_TOLERANCE * area * size:
        return "elements in another place than the panel"
    # Area and place alone cannot tell a missing element from two that are there twice.  All elements turned the same way
    # round, an edge inside the panel is used once in each direction, and the others lie on the outline.  Then every place
    # of the panel is covered equally often, and with the area right that is once.
    normal = polygon_measures([point for line in panel.loops[0] for point in line.points[:-1]], origin)[0]
    uses = Counter()
    for element in elements:
        own, corners = _nodes(mesh, element)
        if polygon_measures(corners, origin)[0] @ normal < 0:
            own = own[::-1]
        uses.update(zip(own, (*own[1:], own[0])))
        if not _straight(mesh, element):
            return "elements with a curved side"
    if max(uses.values()) > 1:
        return "elements that lie over each other"
    border = [np.array([mesh.nodes[node] for node in edge], dtype=float) for edge in uses if edge[::-1] not in uses]
    lines = [np.array((line.points[0], line.points[-1]), dtype=float) for loop in panel.loops for line in loop]
    if not all(any(_on_line(edge, line, ON_LINE * max(size, 1.)) for line in lines) for edge in border):
        return "elements that leave a gap"
    return ""


def _rolled_out(panel, elements, mesh):
    """The panel with straight lines between its corners as outline, and the nodes of these elements, both in the plane of its cylinder."""
    cylinder = panel.cylinder
    nodes = sorted({node for element in elements for node in (mesh.quads.get(element) or mesh.tris[element])})
    places = cylinder.unrolled(np.array([mesh.nodes[node] for node in nodes], dtype=float))
    middle, axis, outward = (np.array(item) for item in (cylinder.centre, cylinder.axis, cylinder.outward))
    if np.abs((places - middle) @ outward - cylinder.radius).max() > (ON_CYLINDER if cylinder.straight is None else STRIP_ON_CYLINDER):
        return panel, None
    corners = [tuple(cylinder.unrolled(side.start).tolist()) for side in panel.sides]
    flat = replace(panel, cylinder=None, loops=(tuple(PanelLine("", pair) for pair in zip(corners, corners[1:] + corners[:1])),))
    return flat, SimpleNamespace(nodes=dict(zip(nodes, places)), quads=mesh.quads, tris=mesh.tris)


def _strip_rolled_out(panel, elements, mesh):
    """As :func:`_rolled_out` for a strip: its ends are the lines between the nodes there, once these are shown to be on them.

    An end is a curve, and the sides of the elements are straight.  So the lines between the nodes bound the elements, and the nodes are
    compared with the curve.
    """
    cylinder = panel.cylinder
    flat, rolled = _rolled_out(panel, elements, mesh)
    if rolled is None:
        return panel, None
    found = strip_border(panel, elements, mesh)
    if isinstance(found, str):
        return panel, found
    axis, across = np.array(cylinder.axis), np.cross(cylinder.axis, cylinder.outward)
    middles, joined = middle_nodes(mesh, elements), {}
    for element in elements:
        own, count = mesh.quads.get(element) or mesh.tris[element], 4 if element in mesh.quads else 3
        for at, pair in enumerate(element_sides(mesh, element)):
            if joined.setdefault(frozenset(pair), middle := own[count + at] if len(own) > count else None) != middle:
                return panel, "elements that are not joined"
    outline = []
    for side, nodes in zip(panel.sides, found):
        places = np.array([rolled.nodes[node] for node in nodes])
        corners = cylinder.unrolled(np.array([side.start, side.end]))
        if np.linalg.norm(places[[0, -1]] - corners, axis=1).max() > ON_LINE * max(cylinder.length, 1.):
            return panel, "elements that do not reach the corners of the panel"
        if _round(side, axis):
            drawn = cylinder.unrolled(np.array([point for line in panel.loops[0] for point in line.points])) - cylinder.centre
            between = [rolled.nodes[middles[pair]] for pair in map(frozenset, zip(nodes, nodes[1:])) if pair in middles]
            if not _on_end(np.array([*places, *between]) - cylinder.centre, drawn, axis, across, cylinder) or not _along_edges(nodes, middles, mesh):
                return panel, "elements that leave a gap"
            outline += [(tuple(one.tolist()), tuple(two.tolist())) for one, two in zip(places, places[1:])]
        else:
            outline.append((tuple(places[0].tolist()), tuple(places[-1].tolist())))
    # Towards a curved end the element sides across the strip follow it, so that their middle nodes are not between the corners.  Two elements
    # share each of them, so nothing is left out or there twice; the corners alone count here, also for the areas.  The long sides are straight.
    straight = {frozenset(pair) for side, nodes in zip(panel.sides, found) if not _round(side, axis) for pair in zip(nodes, nodes[1:])}
    for pair, middle in middles.items():
        if pair not in straight:
            one, two = (rolled.nodes[node] for node in pair)
            if np.linalg.norm(rolled.nodes[middle] - (one + two) / 2) > MOST_BOW * np.linalg.norm(one - two):
                return panel, "elements with a curved side"
            rolled.nodes[middle] = (one + two) / 2
    return replace(flat, loops=(tuple(PanelLine("", pair) for pair in outline),)), rolled


def _along_edges(nodes, middles, mesh) -> bool:
    """Whether the nodes at an end are all those that the mesh has on the edges there.  Without an element the others would fit their own outline."""
    wanted = list(zip(nodes, nodes[1:]))
    here, pairs = set(nodes), set()
    for line in mesh.nodes_of_edge.values():
        if not here.isdisjoint(line):
            pairs |= {(frozenset((one, two)), None) for one, two in zip(line, line[1:])} | {
                (frozenset((one, two)), middle) for one, middle, two in zip(line, line[1:], line[2:])}
    return all((frozenset(pair), middles.get(frozenset(pair))) in pairs for pair in wanted)


def _on_end(places, drawn, axis, across, cylinder) -> bool:
    """Whether nodes are on an end of the outline as it is drawn, which is a little inside of its bends."""
    near = 1e-3 * min(cylinder.width, cylinder.straight)
    flat, lines = (np.column_stack([item @ axis, item @ across]) for item in (places, drawn))
    starts, steps = lines, np.roll(lines, -1, axis=0) - lines
    size = np.einsum("ij,ij->i", steps, steps)
    for place in flat:
        part = np.clip(np.einsum("ij,ij->i", place - starts, steps) / np.where(size > 0, size, 1.), 0., 1.)
        if np.linalg.norm(starts + part[:, None] * steps - place, axis=1).min() > near:
            return False
    return True


def strip_border(panel, elements, mesh):
    """The corner nodes of the elements along each side of a strip, in the order of its sides and from their start to their end; or why not.

    They come from the sides that one element only has, which are one closed line with the corners of the panel on it.
    """
    after = {}
    uses = Counter(frozenset(pair) for pair in chain(*(element_sides(mesh, element) for element in elements)))
    unrolled = panel.cylinder.unrolled
    axis, across = np.array(panel.cylinder.axis), np.cross(panel.cylinder.axis, panel.cylinder.outward)
    for element in elements:
        places = unrolled(element_corners(mesh, element)) - panel.cylinder.centre
        pairs = element_sides(mesh, element)
        if _turned(np.column_stack([places @ axis, places @ across])) < 0:
            pairs = [pair[::-1] for pair in pairs]
        for one, two in pairs:
            if uses[frozenset((one, two))] == 1:
                if one in after:
                    return "elements that leave a gap"
                after[one] = two
    if not after or max(uses.values()) > 2:
        return "elements that lie over each other"
    line = [next(iter(after))]
    while after.get(line[-1]) not in (None, line[0]) and len(line) <= len(after):
        line.append(after[line[-1]])
    if len(line) != len(after):
        return "elements that leave a gap"
    places = unrolled(np.array([mesh.nodes[node] for node in line], dtype=float)) - panel.cylinder.centre
    corners = unrolled(np.array([side.start for side in panel.sides])) - panel.cylinder.centre
    if _turned(np.column_stack([corners @ axis, corners @ across])) < 0:
        line, places = line[::-1], places[::-1]
    at = [int(np.linalg.norm(places - corner, axis=1).argmin()) for corner in corners]
    line, at = line[at[0]:] + line[:at[0]], [(item - at[0]) % len(line) for item in at] + [len(line)]
    if sorted(set(at)) != at:
        return "elements that do not reach the corners of the panel"
    line.append(line[0])
    return tuple(tuple(line[start:end + 1]) for start, end in zip(at, at[1:]))


def middle_nodes(mesh, elements) -> dict:
    """``{both ends of an element side: its middle node}`` of 8- and 6-node elements."""
    found = {}
    for element in elements:
        own, count = mesh.quads.get(element) or mesh.tris[element], 4 if element in mesh.quads else 3
        found.update((frozenset((own[at], own[(at + 1) % count])), middle) for at, middle in enumerate(own[count:2 * count]))
    return found


def element_sides(mesh, element):
    own = (mesh.quads.get(element) or mesh.tris[element][:3])[:4]
    return list(zip(own, (*own[1:], own[0])))


def _turned(places) -> float:
    """Twice the area of a polygon, with its sign."""
    x, y = places.T
    return float(x @ np.roll(y, -1) - y @ np.roll(x, -1))


def _nodes(mesh, element):
    """Corner nodes, and their places."""
    nodes = (mesh.quads.get(element) or mesh.tris[element][:3])[:4]
    return tuple(nodes), [mesh.nodes[node] for node in nodes]


def _straight(mesh, element) -> bool:
    """Whether the nodes on the sides of an 8- or 6-node element lie on the lines between its corners."""
    nodes = mesh.quads.get(element) or mesh.tris[element]
    count = 4 if element in mesh.quads else 3
    for number, middle in enumerate(nodes[count:2 * count]):
        line = np.array([mesh.nodes[nodes[number]], mesh.nodes[nodes[(number + 1) % count]]], dtype=float)
        if not _on_line(np.array([mesh.nodes[middle]], dtype=float), line, ON_LINE * float(np.linalg.norm(line[1] - line[0]))):
            return False
    return True


def _on_line(points, line, tolerance) -> bool:
    step = line[1] - line[0]
    length = float(np.linalg.norm(step))
    offset = points - line[0]
    along = offset @ step / length
    return bool((np.abs(along - length / 2) <= length / 2 + tolerance).all()
                and (np.linalg.norm(offset - np.outer(along, step / length), axis=1) <= tolerance).all())
