"""The elements of each plate panel.

The mesher divides a plate along the cells of the intersection plan and lists the elements per cell; afterwards the lists
are merged to the authored plates.  Here the panels are found from that very plan, before it is applied, and the lists
are kept.  A panel and its elements therefore always belong together, also when the model is edited after the mesh.

Nothing is searched for in space.  The areas, centres and edges of the elements are compared with the exact outline as a check.
Nothing here changes the mesh, its hash or the project.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .plate_panels import Panel, find_panels

__all__ = ["MeshPanels", "PanelListener", "PreparedPanels", "attributes"]

#: Of the area and the size of a panel: rounding, far below any wrong or missing element.
AREA_TOLERANCE = 1e-9
CENTRE_TOLERANCE = 1e-9
#: m per m, for a node on the outline.
ON_LINE = 1e-7


def attributes(project) -> tuple:
    """What the panels take from the project beside the plan.  With another answer than when they were found, they are out of date."""
    return (str(project.geometry.model_id), int(project.geometry.revision),
            *(dict(getattr(project, name)) for name in ("face_sections", "plate_sections", "edge_sections", "beam_sections", "materials")))


@dataclass(frozen=True)
class MeshPanels:
    """Panels with their elements; ``reasons`` has a text for each panel whose elements could not be proved, else ""."""
    panels: tuple[Panel, ...] = ()
    elements: tuple[tuple[int, ...], ...] = ()
    reasons: tuple[str, ...] = ()
    undivided: tuple[int, ...] = ()
    problem: str = ""                       # why the mesh has no panels at all
    attributes: tuple | None = field(default=None, compare=False, repr=False)       # of the project then, see ``attributes``


class PanelListener:
    """Finds the panels of a mesh job when it has its plan (``plan_listener`` of the structural preparation)."""

    def __init__(self, project, closure):
        self._project, self._closure = project, closure
        self._found, self._plan, self._attributes = None, None, None
        self._cells, self._problem = {}, "the mesh was made without an intersection plan"

    def __call__(self, geometry, plan):
        # A failure here must not stop the mesh: the mesh then has no panels, and says why.
        try:
            self._problem = self._unusable(geometry)
            if not self._problem:
                self._attributes = attributes(self._project)
                self._found, self._plan = find_panels(self._project, geometry, plan), plan
                self._cells = {item.face_id: len(item.cells) for item in plan.arrangements}
        except Exception as error:          # noqa: BLE001
            self._found, self._problem = None, f"the panels could not be found: {type(error).__name__}: {error}"

    def _unusable(self, geometry):
        project = self._project
        if any(source.id != work.id for source, work in self._closure.source_to_work.items()
               if source.kind in ("face", "edge", "member")):
            return "the mesh job numbered the plates anew"
        owned = {use.edge_id for use in geometry.member_edge_uses.values()}
        if not owned >= set(project.edge_sections) or project.mesh_members() != set(geometry.members):
            return "the mesh leaves out a beam that may divide a plate"
        return ""

    def prepared(self, working) -> PreparedPanels:
        """After the plan is applied: the prepared plates of each panel."""
        from anygeometry import EntityRef
        if self._found is None:
            return PreparedPanels((), (), (), (), self._problem)
        children = {}
        for face in {face for panel in self._found.panels for face, _cell in panel.cells}:
            made = tuple(item.id for item in working.resolve_ref(EntityRef("face", face)))
            if not made and face in working.faces:
                made = (face,)
            children[face] = made if len(made) == self._cells.get(face, 1) else ()
        return _placed(self._found, children, self._plan, self._attributes)


def _placed(found, children, plan, known_attributes):
    faces, reasons = [], []
    for panel in found.panels:
        known = all(children.get(face) for face, _cell in panel.cells)
        faces.append(tuple(children[face][cell] for face, cell in panel.cells) if known else ())
        reasons.append("" if known else "the mesh divided the plate in another way than the plan")
    return PreparedPanels(found.panels, tuple(faces), tuple(reasons), found.undivided, "", known_attributes, children, plan)


@dataclass(frozen=True)
class PreparedPanels:
    panels: tuple[Panel, ...]
    faces: tuple[tuple[int, ...], ...]      # prepared plates of each panel
    reasons: tuple[str, ...]
    undivided: tuple[int, ...]
    problem: str = ""
    attributes: tuple | None = field(default=None, compare=False, repr=False)
    children: dict = field(default_factory=dict, compare=False, repr=False)         # plate -> its prepared plates, one per cell
    plan: object = field(default=None, compare=False, repr=False)

    def __deepcopy__(self, memo):
        return self                         # immutable, and kept with the prepared model

    def current(self, project) -> PreparedPanels:
        """For the project as it is now.  The kept preparation has the right plates and cells, but sections may have changed."""
        if self.problem or self.plan is None:
            return self
        now = attributes(project)
        if now == self.attributes:
            return self
        try:                                # the numbers of the plates are those of the project, see ``_unusable``
            return _placed(find_panels(project, project.geometry, self.plan), self.children, self.plan, now)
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
    """Whether straight lines bound the panel, so that its polygon is exact."""
    return bool(panel.loops) and panel.shape != "curved plate" and all(len(line.points) == 2 for loop in panel.loops for line in loop)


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
    # Area and place alone cannot tell a missing element from two that are there twice.
    if len(set(elements)) != len(elements):
        return "elements that are counted twice"
    nodes = {element: (mesh.quads.get(element) or mesh.tris[element][:3])[:4] for element in elements}
    uses = Counter(frozenset(pair) for own in nodes.values() for pair in zip(own, (*own[1:], own[0])))
    if max(uses.values()) > 2:
        return "elements that lie over each other"
    border = [np.array([mesh.nodes[node] for node in edge], dtype=float) for edge, count in uses.items() if count == 1]
    lines = [np.array((line.points[0], line.points[-1]), dtype=float) for loop in panel.loops for line in loop]
    if not all(any(_on_line(edge, line, ON_LINE * max(size, 1.)) for line in lines) for edge in border):
        return "elements that leave a gap"
    return ""


def _on_line(points, line, tolerance) -> bool:
    step = line[1] - line[0]
    length = float(np.linalg.norm(step))
    offset = points - line[0]
    along = offset @ step / length
    return bool((np.abs(along - length / 2) <= length / 2 + tolerance).all()
                and (np.linalg.norm(offset - np.outer(along, step / length), axis=1) <= tolerance).all())
