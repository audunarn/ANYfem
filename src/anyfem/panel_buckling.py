"""Buckling checks of the plate panels of a solved mesh, with ANYbuckling: DNV-RP-C201, or its semi-analytical method.

Units and signs at each step:

=====================  =======================================================================================
solver                 N/m membrane force, tension positive; Pa pressure, positive along the element's normal
``PanelLoads``         MPa, COMPRESSION positive; MPa pressure, positive when it pushes along ``PanelFrame.normal``
ANYbuckling            m, Pa, COMPRESSION positive; pressure positive towards the front of the panel, which is ``PanelFrame.normal``
=====================  =======================================================================================

How a panel is checked (end conditions, what a free edge means, limits of the formulas, names of the checks) is decided by
:mod:`anybuckling.panels`.  This module says what holds each edge, and with which stresses.

Mean membrane force of an element.  For a displacement ``v`` with the constant strain ``E`` the work of the element's
forces is ``v . K u = E : integral N dA``.  Three such fields give the three mean forces from the stiffness matrix that
the solve already has, exactly (:class:`MembraneOperator`).  Stresses are not recovered, and the mean over an element's
recovery stations, which is wrong for 8-node plates without their Gauss weights, is not needed.

What is not certain is refused with a reason.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from itertools import chain, product

import numpy as np

from .panel_check_methods import METHODS, RP_C201, SEMI_ANALYTICAL
from .panel_mesh import MeshPanels, STRIP_ON_CYLINDER, attributes, element_corners, element_sides, middle_nodes, polygon_measures, strip_border
from .plate_panels import PanelCylinder
from .panel_pressure import FORCES, NOTHING, PER_ELEMENT, TRIANGLES, forces_on, known_for_each_element, lost_on, pressure_over, several_for_each_element, sources, surfaces_for_each_element

__all__ = ["MembraneOperator", "PanelFrame", "PanelLoads", "PanelResult", "PanelStiffener", "check_panels", "combined", "panel_edges",
           "METHODS", "RP_C201", "SEMI_ANALYTICAL", "panel_frames", "solution_loads"]

TOO_FEW = ("too few elements to show how the stress varies over the panel: at least two rows each way are needed, which smaller "
           "elements give, and in most panels the mesh setting \"mesh for buckling\"")
ONE_ROW_LINEAR = .10                        # added to the usage factor with one row of linear elements (owner, 2026-12-28)
# A warning from here to 1, any addition included (owner, 2026-12-28; two rows or more of 8-node elements 2026-12-30)
NEAR_LIMIT = {"linear": .95, "8-node": .90, "8-node, more rows": .95}
# One row with triangles of 3 nodes is checked, and always has this warning (owner, 2026-12-30)
UNCERTAIN = ("NOT RELIABLE: one row of 3-node triangles. The usage factor can be far too low: in tests the right one was up to 6.48 for a panel that passed. "
             "Use a finer mesh here")
ESTIMATED = "pressure change estimated from neighbouring elements"
OPEN_SIDE = ("the pressure is known for each element only, and at a side of the panel no plate beside it in the same plane shows how it changes: "
             "the pressure, and so the usage factor, can be too low. Give the pressure as an equation, or use a finer mesh here")
TOO_OPTIMISTIC = "too optimistic"           # in the warnings of ANYbuckling that say so of its method
C208_LIMITS = (.016, .04, .063, .1)      # thickness classes of the steel table [m]
STIFFENER_TYPES = {"T-bar": "T", "Angle": "L", "L-bulb": "L-bulb", "Flatbar": "FB"}
STRESSES = {"sigma_x1", "sigma_x2", "sigma_y1", "sigma_y2", "tau_xy", "pressure"}
UPRIGHT = math.cos(math.radians(5.))        # of a web on its plate
DIRECTIONS = ("ux", "uy", "uz", "rx", "ry", "rz")
UNEVEN = ("one row of elements and several pressures that are known for each element only, on elements of uneven shape: the values can be of "
          "different places in the elements")
SAME_PLACE = 1e-6                           # m, for the ends of two beams
EDITED = "plates, beams or materials were changed after the mesh was made: make a new mesh"
CONSTANT_STRAIN = 1e-6                      # relative error allowed in an element's response to a constant strain
CURVED_STRAIN = 1e-3                        # the same for an element on a cylinder, whose shape is not exactly that of the cylinder
STRIP_STRAIN = 5e-3                         # the same in a strip: at a slanted end elements are warped (.24 % at most in the tripod example, 6 mm out of plane)

# What the check knows.  Anything else in a model, a load case or a result refuses the panels, by name; ANYfem's tests list
# what there is (test_panel_buckling_known.py).
MODEL = {"name", "mesh", "materials", "boundary_conditions", "load_cases", "current_material", "constraint_equations",
         "imperfection_metadata"}           # the nodes that it moved are looked for
MESH = {"nodes", "elements", "dof_manager", "point_masses", "concentrated_masses", "element_activity", "revisions"}
LOADS = {"name", "nodal_loads", "element_loads", "pressure_loads", "gravity", "added_node_masses", "follower_pressure"}
BEAMS = {"BeamElement", "QuadraticBeamElement"}
LINKS = {"CoupledBeamShellElement", "InterpolatedBeamShellMPCElement"}
SPRINGS = {"SpringConnectorElement"}        # between the reference points of a connection
ANALYSES = {"linear_static", "linear_static_many"}
SLANTED = "calculated as a rectangle with the length of its longer straight side: the ends of this curved plate are not both square to the axis"
STEEP = ("the ends of this curved plate are cut more steeply, or one of its straight sides is shorter, than in the comparisons with shell models "
         "(an end that rises by the width of the plate at most, and straight sides of at least that): the usage factor can be too low")
BEND = ("this curved plate ends at a bend where only one other plate goes on, and no ring or third plate holds the two: compression pushes them sideways there, "
        "which this check does not include, and shell models with such a bend carried much less. The usage factor can be much too low: check the strength of the bend itself, or hold it with a ring")
_CURVED = "curved"                          # marks the sides of panels on cylinders, by their place, among those by their ends


@dataclass(frozen=True)
class PanelFrame:
    """Directions of a rectangular panel, or of the rectangle round a strip with slanted ends: along its length, along its width, and the normal of its plate.

    Those of a panel on a cylinder are in the plane into which the cylinder is rolled out: its length is along the axis, its width along
    the arc, and the normal points to the axis, whichever way the plate and the cylinder are stored.  Every place and direction of the
    model goes through :meth:`unrolled` or :meth:`unrolled_vector` first; for a flat panel they change nothing.
    """
    origin: np.ndarray                      # a corner
    along: np.ndarray
    across: np.ndarray
    normal: np.ndarray
    length: float
    width: float
    cylinder: PanelCylinder | None = None

    def unrolled(self, points):
        return points if self.cylinder is None else self.cylinder.unrolled(points)

    def rolled(self, points):
        """Back to places in the model."""
        return points if self.cylinder is None else self.cylinder.rolled(points)

    def unrolled_vector(self, vector, point):
        """A direction at a place of the model."""
        return vector if self.cylinder is None else self.cylinder.unrolled_vector(vector, point)


@dataclass(frozen=True)
class PanelStiffener:
    """A stiffener on one side of a panel, and what the check needs to know of its surroundings."""
    section: str
    front: bool                             # on the side that the normal points to
    other_width: float                      # of the plate on its other side, measured across the stiffener
    continues: tuple[bool, bool]            # past the start and the end of the side, in the directions of the frame


@dataclass(frozen=True)
class OwnBending:
    """The stiffeners' own bending under the pressure on their spans, which is in the stresses along them (``anyfem.panel_own_bending``)."""
    mean: np.ndarray                        # (panels, cases), MPa
    slopes: np.ndarray                      # (2 directions, panels, cases)
    across: np.ndarray                      # per panel: whether the stiffeners stand across its length
    most: np.ndarray                        # per panel: MPa for each MPa of pressure along the normal, the most that a panel's own pressure gives
    reasons: dict = field(default_factory=dict)             # (panel, case) -> why it is not known
    curved: np.ndarray | None = None        # per panel: on a cylinder, where it is all bending of the stiffeners between their ends
    corners: np.ndarray | None = None       # of those: (estimates, first and last side, start and end, panels, cases), MPa; each side has its own stiffener


@dataclass(frozen=True)
class PanelLoads:
    """Mean and linear variation over each panel (rows) in each load case (columns), MPa, compression positive."""
    along: np.ndarray                       # stress along the length
    across: np.ndarray
    shear: np.ndarray
    pressure: np.ndarray                    # positive along the frame's normal
    slopes: np.ndarray                      # (4 quantities, 2 directions, panels, cases): change from side to side; NaN unknown
    reasons: tuple[tuple[str, ...], ...]    # per panel: what is not known about its loads in any case
    case_reasons: dict = field(default_factory=dict)        # (panel, case) -> what is not known in that case only
    moved: bool = False                     # the stresses of every case contain a given movement of a support
    coarse: frozenset = frozenset()         # panels whose mesh does not show how the stress varies, in any case or combination
    beyond: np.ndarray | None = None        # (panels, cases): the most that the pressure on an element differs from mean and variation
    attributes: tuple | None = field(default=None, compare=False, repr=False)       # of the project, as in ``MeshPanels``
    linear: frozenset = frozenset()         # panels with one row of linear elements, to whose usage factor 10 % is added
    one_row: frozenset = frozenset()        # panels with one row of elements, linear or not
    own: OwnBending | None = None           # still in the stresses; the check takes it out
    four_nodes: frozenset = frozenset()     # panels with linear elements, one row or more
    estimated: frozenset = frozenset()      # (panel, case) where the pressure is known for each element only, and one row does not show its change
    three_nodes: frozenset = frozenset()    # panels with one row of elements, with triangles of 3 nodes among them
    open_side: frozenset = frozenset()      # (panel, case) as in estimated, also without a pressure, with a side where nothing shows the change
    ending: dict | None = None              # of curved panels without stiffeners: at how many ends and straight sides the plate does not go on
    middle: dict | None = None              # of panels with slanted ends: the middle of the plate from that of the frame, in lengths and widths of it


@dataclass(frozen=True)
class PanelResult:
    panel: int
    case: int
    use: float | None                       # None: refused
    governs: str = ""
    checks: dict = field(default_factory=dict)
    inputs: dict = field(default_factory=dict)
    reasons: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    edition: str = ""
    beta: str = ""                          # of the twisting of stiffeners (RP-C201 section 7.5.2) that ANYbuckling used
    clause: str = ""                        # of the check that governs
    before: float | None = None             # usage factor before the addition for one row of linear elements
    warnings: tuple[str, ...] = ()          # the result stands, but the mesh may be too coarse for it, or a part counts twice
    own_bending: float | None = None        # the stiffeners' own bending under the pressure that was taken out, mean over the panel, MPa; None: not taken out
    method: str = RP_C201                   # of METHODS, also for a refused panel
    uncertain: bool = False                 # one row of 3-node triangles: a pass is not to be relied on
    information: dict = field(default_factory=dict)         # usage factors of other standards by name, of a curved panel: they never count; None: there is none


def panel_frames(project, found: MeshPanels) -> tuple:
    """A frame for each panel that is a rectangle, flat or on a cylinder, or a strip on one, else None."""
    frames = []
    if found.attributes is not None and found.attributes != attributes(project):
        return (None,) * len(found.panels)                  # the plates may be gone; ``check_panels`` says why
    for panel in found.panels:
        if panel.cylinder is not None:
            frames.append(_rolled_out(panel.cylinder))
            continue
        if panel.shape != "rectangle":
            frames.append(None)
            continue
        long, short = panel.sides[0], panel.sides[1]
        corner, start = long.end, long.start
        if long.length < short.length:                      # begin with the long side
            long, corner, start = short, short.start, short.end
            other = panel.sides[0].start
        else:
            other = short.end
        along, across = np.subtract(start, corner), np.subtract(other, corner)
        length, width = float(np.linalg.norm(along)), float(np.linalg.norm(across))
        along, across = along / length, across / width
        normal = np.asarray(project.geometry.faces[panel.cells[0][0]].surface.normal, dtype=float)
        normal = normal / np.linalg.norm(normal)
        frames.append(PanelFrame(np.array(corner, dtype=float), along, across, normal, length, width))
    return tuple(frames)


def _rolled_out(cylinder) -> PanelFrame:
    centre, along, outward = (np.array(item, dtype=float) for item in (cylinder.centre, cylinder.axis, cylinder.outward))
    across = np.cross(along, outward)
    corner = centre + cylinder.radius * outward - cylinder.length / 2 * along - cylinder.width / 2 * across
    return PanelFrame(corner, along, across, -outward, cylinder.length, cylinder.width, cylinder)


def _extent(panel, frame) -> tuple:
    """Length and width with the longest of opposite edges: a shape within the tolerance of a rectangle is not made shorter.

    The length of a panel on a cylinder is along the axis, also where that is the shorter way; ANYbuckling says whether it takes that.
    Of a strip it is that of its longer straight side.
    """
    if _slanted(frame):
        spans = {name: np.abs(np.subtract(*frame.unrolled(np.array([side.start, side.end]))) @ np.column_stack([frame.along, frame.across]))
                 for name, side in zip(_places(panel, frame), panel.sides)}
        return (float(max(frame.cylinder.straight, spans["first"][0], spans["last"][0])), float(max(frame.width, spans["start"][1], spans["end"][1])))
    if frame.cylinder is not None:
        ends = [frame.unrolled(np.array([side.start, side.end])) @ np.column_stack([frame.along, frame.across]) for side in panel.sides]
        return tuple(max(size, *(float(abs(end[1, at] - end[0, at])) for end in ends)) for at, size in enumerate((frame.length, frame.width)))
    one, two = (max(panel.sides[at].length, panel.sides[at + 2].length) for at in (0, 1))
    if abs(np.subtract(panel.sides[0].end, panel.sides[0].start) @ frame.along) < abs(np.subtract(panel.sides[1].end, panel.sides[1].start) @ frame.along):
        one, two = two, one
    length, width = max(one, frame.length), max(two, frame.width)
    return max(length, width), width        # a square within the tolerance


def _slanted(frame) -> bool:
    """Whether a panel is a strip, of which the frame is the rectangle round it."""
    return frame.cylinder is not None and frame.cylinder.straight is not None


def _places(panel, frame) -> tuple:
    """Which side each one is: start or end of the length, first or last of the width."""
    if not _slanted(frame):
        return tuple(_place(frame, side) for side in panel.sides)
    middles = [(np.add(*frame.unrolled(np.array([side.start, side.end]))) / 2 - frame.origin) @ np.column_stack([frame.along, frame.across]) for side in panel.sides]
    ends = [at for at, middle in enumerate(middles) if abs(middle[1] / frame.width - .5) < .25]         # halfway round; the others are at 0 and 1
    low = min(ends, key=lambda at: middles[at][0])                      # both go over the same width, and one is above the other everywhere
    return tuple(("start" if at == low else "end") if at in ends else "first" if middle[1] < frame.width / 2 else "last" for at, middle in enumerate(middles))


class _Outline:
    """The nodes on each side of a strip, also those in the middle of element sides.  Its ends are curves, so places alone do not tell."""

    def __init__(self, panel, frame, elements, mesh):
        found = strip_border(panel, elements, mesh)
        if isinstance(found, str):                          # refused before, by the same function
            raise ValueError(found)
        self.names, self.nodes, self.steps, self.pairs = _places(panel, frame), {}, {}, {}
        middles = middle_nodes(mesh, elements)
        for name, side, nodes in zip(self.names, panel.sides, found):
            line = []
            for one, two in zip(nodes, nodes[1:]):
                self.pairs[frozenset((one, two))] = (0, int(name == "end")) if name in ("start", "end") else (1, int(name == "last"))
                line += [one, *filter(None, (middles.get(frozenset((one, two))),))]
            line.append(nodes[-1])
            places = frame.unrolled(np.array([mesh.nodes[node] for node in line], dtype=float))
            around = [places[min(at + 1, len(line) - 1)] - places[max(at - 1, 0)] for at in range(len(line))]
            self.nodes[name] = frozenset(line)
            self.steps[side.start, side.end] = {node: step / np.linalg.norm(step) for node, step in zip(line, around)}
        self.every = frozenset().union(*self.nodes.values())

    def reached(self, corners) -> bool:
        """Whether an element with these corner nodes goes from one side to the opposite one."""
        return any(not self.nodes[one].isdisjoint(corners) and not self.nodes[other].isdisjoint(corners) for one, other in (("start", "end"), ("first", "last")))


def _outline(panel, frame, elements, mesh):
    return _Outline(panel, frame, elements, mesh) if _slanted(frame) else None


class MembraneOperator:
    """Mean membrane forces of the elements of rectangular panels as a matrix on the displacements.

    Made once per solved model; a load case is then one product.  ``reasons`` names the panels with an element that does
    not answer a constant strain with the constant stress of its material, so that the principle would not hold.
    """

    def __init__(self, built, found: MeshPanels, frames):
        model, self.mesh, self.found, self.found_frames = built.fe_model, built.mesh, found, frames
        self.model, self.project = model, getattr(built, "project", None)
        self.moved = (any(value for item in model.boundary_conditions for value in item.dof_constraints.values())
                      or any(equation.rhs for equation in model.constraint_equations))
        unknown = _unknown_part(model, built.mesh) or _solved_otherwise(built, found)
        shifted = {name for name, point in built.mesh.nodes.items() if name in model.mesh.nodes and not np.allclose(
            (model.mesh.nodes[name].x, model.mesh.nodes[name].y, model.mesh.nodes[name].z), point, rtol=0, atol=SAME_PLACE)}
        shifted |= {master for node, (_foot, masters) in _links(built.mesh).items() if node in shifted for master in masters} if shifted else set()
        self.reasons, rows, self.panel, self.element = {}, [], [], []
        self._rows, self._turning = self._two_rows(built.mesh, found, frames), {}
        area, place, thickness, normal = [], [], [], []
        for number, (frame, elements, wrong) in enumerate(zip(frames, found.elements, found.reasons)):
            if frame is None or wrong:
                continue
            if unknown:
                self.reasons[number] = unknown
                continue
            if shifted and shifted & _panel_nodes(frame, elements, built.mesh)[0]:
                self.reasons[number] = "a plate or stiffener that was solved in another shape, as with an imperfection"
                continue
            one_row = number not in self._rows
            made = [self._element(model, built.mesh, frame, element, found.panels[number], one_row) for element in elements]
            reason = next((item for item in made if isinstance(item, str)), None)
            if reason:
                self.reasons[number] = reason
                continue
            if one_row:
                self._turning[number] = [(turning, dofs) for _work, dofs, *_, turning in made]
            for element, (work, dofs, size, centre, thick, direction, _turning) in zip(elements, made):
                rows.append((work, dofs))
                self.panel.append(number)
                self.element.append(element)
                area.append(size)
                place.append(centre)
                thickness.append(thick)
                normal.append(direction)
        self.panel, self.element = np.array(self.panel, dtype=int), np.array(self.element, dtype=int)
        self.area, self.thickness = np.array(area), np.array(thickness)
        self.place, self.normal = np.array(place).reshape(-1, 2), np.array(normal)      # +1: element normal along the panel's
        held, self.connected = _held_between(model, built.mesh, found, frames, self.project)
        for number, reason in held.items():
            self.reasons.setdefault(number, reason)
        wide = max((len(dofs) for _work, dofs in rows), default=0)
        self._work, self._dofs = np.zeros((len(rows), 3, wide)), np.zeros((len(rows), wide), dtype=int)
        for row, (work, dofs) in enumerate(rows):
            self._work[row, :, :len(dofs)], self._dofs[row, :len(dofs)] = work, dofs

    @staticmethod
    def _two_rows(mesh, found, frames) -> set:
        """The panels in which no element reaches from one side to the opposite one."""
        kept = set()
        for number, (frame, elements) in enumerate(zip(frames, found.elements)):
            if frame is None or not elements or found.reasons[number]:
                continue
            if _slanted(frame):
                outline = _Outline(found.panels[number], frame, elements, mesh)
                if not any(outline.reached((mesh.quads.get(element) or mesh.tris[element][:3])[:4]) for element in elements):
                    kept.add(number)
                continue
            axes, size = np.array([frame.along, frame.across]).T, np.array([frame.length, frame.width])
            places = [(frame.unrolled(element_corners(mesh, element)) - frame.origin) @ axes / size for element in elements]
            if not any(((place.min(axis=0) < 1e-6) & (place.max(axis=0) > 1 - 1e-6)).any() for place in places):
                kept.add(number)
        return kept

    @staticmethod
    def _element(model, mesh, frame, element, panel=None, one_row=False):
        shell = model.mesh.elements.get(element)
        if shell is None:
            return "an element that the solver does not have"
        if panel is not None and panel.thickness is not None and abs(float(shell.thickness) - panel.thickness) > 1e-9 * panel.thickness:
            return "a panel that was solved with another thickness"
        material = model.materials[shell.material_name]
        elastic, poisson = (getattr(material, name, None) for name in ("E", "nu"))
        if elastic is None or poisson is None:
            elastic, poisson = getattr(material, "elastic_modulus", None), getattr(material, "poisson_ratio", None)
        if elastic is None or poisson is None:
            return "a material that is not isotropic"
        if frame.cylinder is not None:
            return MembraneOperator._on_cylinder(model, mesh, frame, element, shell, material, elastic, poisson, one_row)
        points = np.array([mesh.nodes[node] for node in shell.node_ids], dtype=float) - frame.origin
        fields = np.zeros((3, len(points), 6))
        x, y = points @ frame.along, points @ frame.across
        fields[0, :, :3] = x[:, None] * frame.along
        fields[1, :, :3] = y[:, None] * frame.across
        fields[2, :, :3] = (y[:, None] * frame.along + x[:, None] * frame.across) / 2
        fields = fields.reshape(3, -1)
        stiffness = np.asarray(shell.compute_stiffness_matrix(model.mesh, material), dtype=float)
        work = fields @ stiffness
        vector, moment = polygon_measures(element_corners(mesh, element), frame.origin)
        size, thickness = float(np.linalg.norm(vector)), float(shell.thickness)
        # The same fields as displacements: the element must answer with the plane stress of its material.
        plane = elastic * thickness / (1 - poisson ** 2)
        wanted = size * plane * np.array([[1, poisson, 0], [poisson, 1, 0], [0, 0, (1 - poisson) / 2]])
        if np.abs(work @ fields.T - wanted).max() > CONSTANT_STRAIN * size * plane:
            return "an element that does not carry a constant membrane stress exactly"
        centre = moment / size
        direction = float(vector @ frame.normal) / size
        if abs(abs(direction) - 1) > 1e-9:
            return "an element that does not lie in its plate"
        place = centre @ frame.along, centre @ frame.across
        turning = _linear_strains(points - centre, frame) @ stiffness / size if one_row else None
        return work / size, list(shell.get_dof_mapping(model.mesh)), size, place, thickness, direction, turning

    @staticmethod
    def _on_cylinder(model, mesh, frame, element, shell, material, elastic, poisson, one_row):
        """As :meth:`_element`, for an element whose nodes are on a cylinder, with the axis and the tangent at the element as directions.

        An element with straight sides is flat: the fields are those of a flat panel in its own plane.  On one with curved sides the
        movement away from the axis strains it round the cylinder without bending it, and the one along the axis that grows with the
        arc shears it.
        """
        nodes = np.array([mesh.nodes[node] for node in shell.node_ids], dtype=float)
        corners, flat = element_corners(mesh, element), frame.unrolled(element_corners(mesh, element))
        places = frame.unrolled(nodes)
        if np.abs((places - frame.origin) @ frame.normal).max() > (STRIP_ON_CYLINDER if _slanted(frame) else SAME_PLACE):
            return "an element that does not lie in its plate"
        vector, moment = polygon_measures(flat, frame.origin)
        size, thickness = float(np.linalg.norm(vector)), float(shell.thickness)
        centre, direction = moment / size, float(vector @ frame.normal) / size
        plane, _moment = polygon_measures(corners, corners[0])
        true = float(np.linalg.norm(plane))
        up = plane / true * direction                       # towards the axis
        along = frame.along - frame.along @ up * up
        along = along / np.linalg.norm(along)
        handed = float(np.sign(np.cross(frame.along, frame.across) @ frame.normal))
        across = handed * np.cross(up, along)
        own = PanelFrame(nodes[0], along, across, up, 1., 1.)
        points = nodes - polygon_measures(corners, corners[0])[1] / true - corners[0]
        if _slanted(frame) and len(nodes) >= 2 * len(corners):          # its sides can be curved in the plane too
            size, exact, _second = _measures((places - frame.origin - centre) @ np.column_stack([frame.along, frame.across]), len(corners))
            centre, points = centre + exact[0] * frame.along + exact[1] * frame.across, points - exact[0] * along - exact[1] * across
        fields = np.zeros((3, len(nodes), 6))
        x, y = points @ along, points @ across
        if np.abs(points @ up).max() <= CONSTANT_STRAIN * np.sqrt(true):
            fields[0, :, :3], fields[1, :, :3] = x[:, None] * along, y[:, None] * across
            fields[2, :, :3] = (y[:, None] * along + x[:, None] * across) / 2
        else:
            true, out = size, nodes - np.array(frame.cylinder.centre)
            out = out - (out @ frame.along)[:, None] * frame.along
            arc = (places - frame.origin - centre) @ frame.across
            fields[0, :, :3], fields[1, :, :3] = x[:, None] * frame.along, out
            fields[2, :, :3] = arc[:, None] * frame.along
            fields[2, :, 3:] = handed * out / np.linalg.norm(out, axis=1)[:, None] / 2
        fields = fields.reshape(3, -1)
        stiffness = np.asarray(shell.compute_stiffness_matrix(model.mesh, material), dtype=float)
        work, plane = fields @ stiffness, elastic * thickness / (1 - poisson ** 2)
        wanted = true * plane * np.array([[1, poisson, 0], [poisson, 1, 0], [0, 0, (1 - poisson) / 2]])
        if np.abs(work @ fields.T - wanted).max() > (STRIP_STRAIN if _slanted(frame) else CURVED_STRAIN) * true * plane:
            return "an element that does not carry a constant membrane stress well enough on the cylinder"
        turning = _linear_strains(points, own) @ stiffness / size if one_row else None
        return (work / true, list(shell.get_dof_mapping(model.mesh)), size, (centre @ frame.along, centre @ frame.across), thickness,
                direction, turning)

    def forces(self, displacements) -> np.ndarray:
        """Mean ``(along, across, shear)`` membrane force of each element, N/m, tension positive: (3, elements, cases)."""
        u = np.asarray(displacements, dtype=float)
        u = u.reshape(len(u), -1)
        return np.einsum("eij,ejc->iec", self._work, u[self._dofs], optimize=True)

    def changes(self, number, own, stress, displacements) -> np.ndarray:
        """Change of the three stresses over the length and the width of a panel with one row of elements: (3, 2, cases).

        By virtual work, as the mean force: the moment of the stress about the middle of the panel is the work of the elements' own
        nodal forces on a strain that grows linearly from there.  ``own`` are its elements here, ``stress`` their mean stresses, MPa.
        """
        frame, area = self.found_frames[number], self.area[own]
        u = np.asarray(displacements, dtype=float).reshape(len(displacements), -1)
        size = np.array([frame.length, frame.width])
        if _slanted(frame):
            return self._changes_of_strip(number, own, stress, u, size)
        arm = self.place[own] - size / 2                    # places are measured from the corner that the frame starts in
        moment = np.einsum("e,ied,eic->idc", area, np.broadcast_to(arm, (3, *arm.shape)), stress.transpose(1, 0, 2))
        for element, (turning, dofs) in zip(own, self._turning[number]):
            moment -= (turning @ u[dofs]).reshape(3, 2, -1) * self.area[element] / self.thickness[element] / 1e6
        return 12 * moment / area.sum() / size[None, :, None]

    def _changes_of_strip(self, number, own, stress, u, size) -> np.ndarray:
        """The same over the rectangle round a strip: the moments are about the middle of its own area, with the second moments of that."""
        frame, area = self.found_frames[number], self.area[own]
        arm = self.place[own] - area @ self.place[own] / area.sum()
        moment = np.einsum("e,ied,eic->idc", area, np.broadcast_to(arm, (3, *arm.shape)), stress.transpose(1, 0, 2))
        second = np.einsum("e,ed,ef->df", area, arm, arm)
        for element, (turning, dofs) in zip(own, self._turning[number]):
            moment -= (turning @ u[dofs]).reshape(3, 2, -1) * self.area[element] / self.thickness[element] / 1e6
            name = int(self.element[element])
            nodes = self.mesh.quads.get(name) or self.mesh.tris[name]
            places = (frame.unrolled(np.array([self.mesh.nodes[node] for node in nodes], dtype=float)) - frame.origin) @ np.column_stack([frame.along, frame.across])
            second += _measures(places - self.place[element], 4 if name in self.mesh.quads else 3)[2]
        return np.einsum("idc,df->ifc", moment, np.linalg.inv(second)) * size[None, :, None]


def _measures(places, count) -> tuple:
    """Area, middle and second moments about the origin of an element in the plane, from its ``count`` corners and then any middle nodes.

    Exact for the sides of 8- and 6-node elements, which are parabolas: integrals along the outline, with enough Gauss points.
    """
    one = places[:count]
    two = np.roll(one, -1, axis=0)
    middle = places[count:2 * count] if len(places) >= 2 * count else (one + two) / 2
    area, first, second = 0., np.zeros(2), np.zeros((2, 2))
    for at, weight in zip(*np.polynomial.legendre.leggauss(5)):
        x = at * (at - 1) / 2 * one + (1 - at * at) * middle + at * (at + 1) / 2 * two
        step = (at - .5) * one - 2 * at * middle + (at + .5) * two
        part = weight * (x[:, 0] * step[:, 1] - x[:, 1] * step[:, 0])           # of a sector from the origin, twice its area
        area, first, second = area + part.sum() / 2, first + part @ x / 3, second + np.einsum("p,pi,pj->ij", part, x, x) / 4
    return abs(area), first / area, second * np.sign(area)


def _linear_strains(points, frame) -> np.ndarray:
    """Movements of nodes, about the middle of their element, that strain it linearly: (6, movements).

    Along the length, along the width and shear, each growing along the length and along the width, with the turning about the normal
    that goes with them.  In that order the other two strains are zero.
    """
    x, y = points @ frame.along, points @ frame.across
    none, up = np.zeros_like(x), np.cross(frame.along, frame.across)
    made = np.zeros((6, len(points), 6))
    for row, (u, v, turn) in enumerate((
            (x * x / 2, none, none), (x * y, -x * x / 2, -x),
            (-y * y / 2, x * y, y), (none, y * y / 2, none),
            (none, x * x / 2, x / 2), (y * y / 2, none, -y / 2))):
        made[row, :, :3] = u[:, None] * frame.along + v[:, None] * frame.across
        made[row, :, 3:] = turn[:, None] * up
    return made.reshape(6, -1)


def _pressures(operator, solver_cases):
    """Pressure on each element along its panel's normal, Pa: (elements, cases)."""
    found = np.zeros((len(operator.element), len(solver_cases)))
    for column, case in enumerate(solver_cases):
        loads = case.pressure_loads
        found[:, column] = [_number(loads.get(element, 0.)) for element in operator.element.tolist()]
    return found * operator.normal[:, None]


def _number(value) -> float:
    """A pressure that is one number; others give no number, so that the panel is refused."""
    return float(value) if np.ndim(value) == 0 else math.nan


def _unknown_part(model, mesh) -> str:
    """The first thing in the model that this check does not know, or nothing."""
    for owner, known in ((model, MODEL), (model.mesh, MESH)):
        for name, value in vars(owner).items() if hasattr(owner, "__dict__") else ():
            if name not in known and not name.startswith("_") and not _empty(value):      # private names are the solver's own stores
                return f"something in the model that the check does not know: {name}"
    if not _empty(getattr(model.mesh, "element_activity", None)):
        return "elements that were taken away in the solution"
    attached = _attached(mesh)
    for name, element in model.mesh.elements.items():
        kind = type(element).__name__
        if not (name in mesh.quads or name in mesh.tris or (name in mesh.beams and kind in BEAMS) or (name in mesh.couplings and kind in LINKS)
                or (kind in SPRINGS and not attached.intersection(element.node_ids))):      # a plate element shows itself what it is
            return f"an element that the check does not know: {kind}"
    dofs = {dof for node in model.mesh.nodes.values() for dof in node.dofs}
    if any(int(term[0]) not in dofs for equation in model.constraint_equations for term in equation.terms):
        return "a constraint that is not on a node"
    if any(name not in DIRECTIONS for item in model.boundary_conditions for name in item.dof_constraints):
        return "a support in a direction that the check does not know"
    return ""


def _solved_otherwise(built, found) -> str:
    """Whether the model was built with other plates, beams or materials than the panels were found with, though they may be put back now."""
    project, faces = getattr(built, "project", None), getattr(built, "shell_faces", None)
    if project is None or found.attributes is None:
        return ""
    reason = "a model that was solved with other plates, beams or materials than those of the mesh"
    _model, _revision, plate_of, plates, beam_of, beams, materials = found.attributes
    elements = built.fe_model.mesh.elements
    if any(name not in built.fe_model.materials or built.fe_model.materials[name] != item.build() for name, item in materials.items()):
        return reason
    for element, face in (faces or {}).items():
        section = plates.get(plate_of.get(face))
        if section is None or (elements[element].thickness, elements[element].material_name) != (section.thickness, section.material):
            return reason
    for edge, names in built.mesh.elements_of_edge.items():
        own = [elements[name] for name in names if name in built.mesh.beams and name in elements]
        section = beams.get(beam_of.get(edge))
        if own and edge in beam_of:
            wanted = None if section is None else dict(section.properties(orientation=project.beam_section_frame(edge)[2]))
            if any(item.material_name != section.material or not _same(item.cross_section, wanted) for item in own):
                return reason
    return ""


def _same(one, other) -> bool:
    return other is not None and one.keys() == other.keys() and all(np.array_equal(one[name], other[name]) for name in one)


def _empty(value) -> bool:
    return value is None or value is False or (hasattr(value, "__len__") and len(value) == 0)


def _unknown_load(case) -> str:
    """The first thing in a load case that this check does not know, or nothing."""
    names = [name for name, value in vars(case).items() if name not in LOADS and not _empty(value)]
    if names:
        return f"something in the load case that the check does not know: {names[0].strip('_')}"
    if getattr(case, "element_loads", None):
        return "a load on elements that is not a pressure"
    return ""


def _nodal(case, model):
    """Forces and moments on nodes, with the weight of the masses there: [(node, six numbers)]."""
    loads = [(node, np.zeros(6) + np.pad(np.asarray(load, dtype=float), (0, 6 - len(load)))) for node, load in case.nodal_loads.items()]
    if model is None or getattr(case, "gravity", None) is None:
        return loads
    gravity = np.asarray(case.gravity, dtype=float)
    masses = [(node, mass, np.zeros(3)) for group in (getattr(model.mesh, "point_masses", {}), getattr(case, "added_node_masses", {}))
              for node, mass in group.items()]
    masses += [(node, item.mass, np.asarray(item.offset, dtype=float)) for node, items in getattr(model.mesh, "concentrated_masses", {}).items() for item in items]
    return loads + [(node, np.concatenate([mass * gravity, np.cross(offset, mass * gravity)])) for node, mass, offset in masses]


def _other_loads(found, frames, solver_cases, mesh, model=None):
    """Loads across a plate or its stiffeners that are no pressure: (panel, case) -> reasons."""
    reasons, nodes, held, links = defaultdict(list), {}, {}, _links(mesh)
    for column, case in enumerate(solver_cases):
        nodal = _nodal(case, model)
        unknown = _unknown_load(case) or ("" if all(np.isfinite(load).all() for _node, load in nodal) else "a force that is not a number")
        if unknown:
            for number in range(len(found.panels)):
                reasons[number, column].append(unknown)
            continue
        gravity = np.zeros(3) if getattr(case, "gravity", None) is None else np.asarray(case.gravity, dtype=float)
        loaded = defaultdict(list)          # node -> forces and moments, those on a beam's own node as they reach the plate
        for node, load in nodal:
            if load.any():
                foot, masters = links.get(node, (None, (node,)))
                moment = load[3:] if foot is None else load[3:] + np.cross(np.subtract(mesh.nodes[node], foot), load[:3])
                for master in masters:
                    loaded[master].append((load[:3], moment))
        for number, (frame, elements) in enumerate(zip(frames, found.elements)):
            if frame is None:
                continue
            if not _off_plate(frame, gravity) <= 1e-9 * np.linalg.norm(gravity):
                reasons[number, column].append("weight across the plate, which the check does not have yet")
            if not loaded:
                continue
            if number not in nodes:
                nodes[number], inside = _panel_nodes(frame, elements, mesh)
                outline = _outline(found.panels[number], frame, elements, mesh) if inside and not found.reasons[number] else None
                # Without a node inside, a force on the plate shows on its outline only.
                held[number] = _on_supports(found.panels[number], nodes[number], mesh, frame, outline) if inside else {}
            if any(_bends(frame, [frame.unrolled_vector(part, mesh.nodes[node]) for part in load], held[number].get(node))
                   for node in nodes[number] & loaded.keys() for load in loaded[node]):
                reasons[number, column].append("a force across the plate that is not a pressure")
    return {key: tuple(value) for key, value in reasons.items()}


def _off_plate(frame, direction) -> float:
    """The most of a direction that is across the plate anywhere in the panel; on a cylinder all of it that is not along the axis."""
    if frame.cylinder is None:
        return abs(direction @ frame.normal)
    return float(np.linalg.norm(direction - direction @ frame.along * frame.along))


def _bends(frame, load, sides) -> bool:
    """Whether a force and moment on a node of a panel bend its plate or stiffeners; ``sides``: directions of the held sides there."""
    force, moment = load
    size = np.linalg.norm(moment) + np.linalg.norm(force) * frame.width
    moment = moment - (moment @ frame.normal) * frame.normal        # about the normal it turns no plate out of its plane
    if sides is None:
        return bool(abs(force @ frame.normal) > 1e-9 * np.linalg.norm(force) or np.linalg.norm(moment) > 1e-9 * size)
    # A girder or plate takes the force, and the moment that bends itself.  In a corner each of the two takes its part.
    if any(np.linalg.norm(np.cross(sides[0], side)) > .5 for side in sides[1:]):
        return False
    return bool(abs(moment @ sides[0]) > 1e-9 * size)


def _links(mesh) -> dict:
    """The nodes that a beam away from its plate has for itself: node -> its foot on the plate, and the nodes that carry it."""
    found = {}
    for link in mesh.couplings.values():
        if hasattr(link, "beam_node"):
            weights = [(int(node), float(weight)) for node, weight in zip(link.plate_nodes, link.weights) if abs(weight) > 1e-9]
            node = int(link.beam_node)
        else:
            node, weights = int(link[0]), [(int(link[1]), 1.)]
        found[node] = sum(weight * np.asarray(mesh.nodes[name], dtype=float) for name, weight in weights), tuple(name for name, _weight in weights)
    return found


def _panel_nodes(frame, elements, mesh):
    nodes = {node for element in elements for node in (mesh.quads.get(element) or mesh.tris[element])}
    if _slanted(frame):
        uses = Counter(frozenset(pair) for element in elements for pair in element_sides(mesh, element))
        middles = middle_nodes(mesh, elements)
        return nodes, nodes - {node for pair, count in uses.items() if count == 1 for node in (*pair, middles.get(pair))}
    return nodes, {node for node in nodes if _inside(frame, mesh.nodes[node])}


def _attached(mesh) -> set:
    """The nodes of plates and beams; others are reference points of connections."""
    return {node for group in (mesh.quads, mesh.tris, mesh.beams) for nodes in group.values() for node in nodes}


def _constraints(model):
    """What is held, node by node: [(direction, turning axis, value)], and the nodes tied to other nodes."""
    own = {dof: (node, axis) for node, item in model.mesh.nodes.items() for axis, dof in enumerate(item.dofs)}
    single, tied = defaultdict(list), {}                    # tied: node -> whether its equation has a value of its own
    for item in model.boundary_conditions:
        for name, value in item.dof_constraints.items():
            parts = np.array([name == other for other in DIRECTIONS], dtype=float)
            for node in item.node_ids:
                single[node].append((parts[:3], parts[3:], value))
    for equation in model.constraint_equations:
        terms = [(*own.get(int(term[0]), (None, 0)), float(term[1])) for term in equation.terms]
        nodes = {node for node, _axis, _factor in terms}
        if len(nodes) == 1:
            parts = np.zeros(6)
            for _node, axis, factor in terms:
                parts[axis] += factor
            single[nodes.pop()].append((parts[:3], parts[3:], equation.rhs))
        else:
            for node in nodes:
                tied[node] = tied.get(node, False) or bool(equation.rhs)
    return single, tied


def _held_between(model, mesh, found, frames, project=None):
    """Panels with something between their held sides that is neither their plate nor their stiffeners: panel -> reason.

    A pillar, a support or a rigid connection there pushes on the plate without being a load.  Second answer: the panels
    with a connection on their nodes, through which a load on its reference point can bend them.
    """
    links, users, surfaces = _links(mesh), defaultdict(set), _Surfaces(mesh, project)
    for name, element in model.mesh.elements.items():
        for node in element.node_ids if name not in mesh.couplings else ():        # a link names plate nodes that it does not use; see _links
            users[node].add(name)
    fixed, tied = _constraints(model)
    attached = _attached(mesh)
    far = any(value for node, items in fixed.items() if node not in attached for _direction, _axis, value in items)     # a moved reference point
    beam_nodes = defaultdict(set)           # node of the plate -> nodes of the beams that stand on it
    for node, (_foot, masters) in links.items():
        for master in masters:
            beam_nodes[master].add(node)
    reasons, connected = {}, set()
    for number, (panel, frame, elements, wrong) in enumerate(zip(found.panels, frames, found.elements, found.reasons)):
        if frame is None or wrong or panel.status != "ready":
            continue
        nodes, inside = _panel_nodes(frame, elements, mesh)
        every = nodes.union(*(beam_nodes.get(node, ()) for node in nodes))
        if any(name in tied for name in every):
            connected.add(number)
        if any(tied.get(name) or (far and name in tied) for name in every) or any(
                _given(frame, _rolled_supports(frame, mesh, node, fixed.get(node, ())), [item for name in beam_nodes.get(node, ()) for item in fixed.get(name, ())]) for node in nodes):
            reasons[number] = "a given movement of a support that bends the plate"
            continue
        outline = _outline(panel, frame, elements, mesh)
        held = _on_supports(panel, nodes, mesh, frame, outline)
        ends = _on_sides([side for side in panel.sides if _side_kind(side)[0] == "free"], nodes, mesh, frame, outline)
        lines = _on_sides([side for side in panel.sides if _side_kind(side)[0] == "stiffener"], nodes, mesh, frame, outline)
        for node in nodes:
            names = {node} | beam_nodes[node]
            if node in held:
                continue
            if node not in ends and any(name in tied or any(_across(frame, direction, axis) for direction, axis, _value in _rolled_supports(
                    frame, mesh, node, fixed.get(name, ()))) for name in names):
                reasons[number] = "a support or a rigid connection on the plate between its sides"
            elif not all(_belongs(frame, mesh, user, lines.get(node), surfaces) for name in names for user in users[name]):
                reasons[number] = "something that stands on the plate between its sides"
            if number in reasons:
                break
    return reasons, connected


def _rolled_supports(frame, mesh, node, items):
    """Supports of a place with their directions in the plane of the panel."""
    if frame.cylinder is None:
        return items
    return [(*(frame.unrolled_vector(part, mesh.nodes[node]) for part in (direction, axis)), value) for direction, axis, value in items]


def _across(frame, direction, axis) -> bool:
    """Whether holding a point in this direction, or against turning about this axis, acts on the bending of the plate."""
    if not (direction.any() or axis.any()):                 # a name that is not known here
        return True
    return bool(abs(direction @ frame.normal) > 1e-9 * np.linalg.norm(direction)
                or np.linalg.norm(np.cross(axis, frame.normal)) > 1e-9 * np.linalg.norm(axis))


def _given(frame, own, others) -> bool:
    """Whether the supports of one place together move it so that the plate bends; ``others``: those on the beam that stands off it there."""
    if not any(value for _direction, _axis, value in (*own, *others)):
        return False
    if others:
        return True
    # Held apart, movements in the plate and across it do not follow from each other; one support in both directions connects them.
    return any(_across(frame, direction, axis) and (value or np.linalg.norm(np.cross(direction, frame.normal)) > 1e-9 * np.linalg.norm(direction)
                                                    or abs(axis @ frame.normal) > 1e-9 * np.linalg.norm(axis)) for direction, axis, value in own)


def _belongs(frame, mesh, element, line, surfaces) -> bool:
    """Whether an element lies in the plate, or is the stiffener on this line."""
    nodes = mesh.quads.get(element) or mesh.tris.get(element)
    if nodes:
        return surfaces.on(element, frame) and max(abs(np.subtract(frame.unrolled(mesh.nodes[node]), frame.origin) @ frame.normal) for node in nodes) <= (STRIP_ON_CYLINDER if _slanted(frame) else SAME_PLACE)
    nodes = mesh.beams.get(element)
    if nodes is None or line is None:
        return False
    step = np.subtract(frame.unrolled(mesh.nodes[nodes[-1]]), frame.unrolled(mesh.nodes[nodes[0]]))
    return bool(np.linalg.norm(np.cross(step, line[0])) <= 1e-6 * np.linalg.norm(step))


def _on_supports(panel, nodes, mesh, frame, outline=None) -> dict:
    """The nodes on the sides that girders or plates hold, with the directions of those sides."""
    return _on_sides([side for side in panel.sides if _side_kind(side)[0] in ("plate", "girder")], nodes, mesh, frame, outline)


def _on_sides(sides, nodes, mesh, frame, outline=None) -> dict:
    held, names = {}, sorted(nodes)
    if outline is not None:
        for side in sides:
            for node, step in outline.steps[side.start, side.end].items():
                held.setdefault(node, []).append(step)
        return held
    places = frame.unrolled(np.array([mesh.nodes[node] for node in names], dtype=float))
    for side in sides:
        start = np.array(frame.unrolled(side.start), dtype=float)
        step = np.subtract(frame.unrolled(side.end), start)
        offset = places - start
        away = np.linalg.norm(offset - np.outer(offset @ step / (step @ step), step), axis=1)
        for name, distance in zip(names, away):
            if distance <= SAME_PLACE:
                held.setdefault(name, []).append(step / np.linalg.norm(step))
    return held


def _inside(frame, point):
    offset = np.subtract(frame.unrolled(point), frame.origin)
    return 1e-9 < offset @ frame.along < frame.length - 1e-9 and 1e-9 < offset @ frame.across < frame.width - 1e-9


def panel_loads(operator: MembraneOperator, found: MeshPanels, frames, displacements, solver_cases, mesh) -> PanelLoads:
    """Stresses and pressure of each panel in each load case (columns of ``displacements``, one solver case for each).

    The displacements must be those of a linear static solution of just these cases; ``solution_loads`` makes sure of that.
    """
    count, cases = len(found.panels), len(solver_cases)
    stress = -operator.forces(displacements) / operator.thickness[None, :, None] / 1e6
    values = np.concatenate([stress, _pressures(operator, solver_cases)[None] / 1e6])
    total = np.bincount(operator.panel, operator.area, count)
    mean, slopes = np.full((4, count, cases), np.nan), np.full((4, 2, count, cases), np.nan)
    for kind in range(4):
        for case in range(cases):
            mean[kind, :, case] = np.divide(np.bincount(operator.panel, operator.area * values[kind, :, case], count), total,
                                            out=np.full(count, np.nan), where=total > 0)
    beyond, coarse, linear, one_row, four_nodes, estimated, three_nodes, open_side = np.zeros((count, cases)), set(), set(), {}, set(), set(), set(), set()
    order = np.argsort(operator.panel, kind="stable")
    bounds = np.searchsorted(operator.panel[order], np.arange(count + 1))
    middle = {}
    for number, frame in enumerate(frames):
        own = order[bounds[number]:bounds[number + 1]]
        if frame is None or not len(own):
            continue
        if any(len(mesh.quads.get(name) or mesh.tris[name]) < 6 for name in operator.element[own].tolist()):
            four_nodes.add(number)
        place = operator.place[own] / (frame.length, frame.width) - .5
        plane = np.column_stack([np.ones(len(own)), place])
        if number not in operator._rows or np.linalg.matrix_rank(plane, tol=1e-6) < 3:
            # One row of elements: their own nodal forces show how the stress varies, and the loads how the pressure does.
            names = operator.element[own].tolist()
            if number in operator._rows:    # two rows by the sides, but all in one line
                beyond[number] = np.abs(values[3, own] - mean[3, number]).max(axis=0)
                coarse.add(number)
                continue
            if _slanted(frame):
                middle[number] = operator.area[own] @ place / total[number]
            slopes[3, :, number] = 0.       # no pressure, unless the loads say otherwise
            slopes[:3, :, number] = operator.changes(number, own, values[:3, own], displacements)
            one_row[number] = own
            if number in four_nodes:
                linear.add(number)
            if any(len(mesh.tris.get(name, ())) == 3 for name in names):
                three_nodes.add(number)
            if _slanted(frame):             # the pressure comes below, as it is in the middle of the frame
                mean[:3, number] -= np.einsum("kdc,d->kc", slopes[:3, :, number], middle[number])
            continue
        root = np.sqrt(operator.area[own])
        matrix = np.linalg.pinv(plane * root[:, None])
        slopes[:, :, number] = np.einsum("ie,ke,kec->kic", matrix[1:], np.broadcast_to(root, (4, len(own))), values[:, own])
        # A pressure on a part of the panel only does not follow a plane; the largest difference is added to it.
        followed = mean[3, number] + (place - operator.area[own] @ place / total[number]) @ slopes[3, :, number]
        rest = np.abs(values[3, own] - followed).max(axis=0)
        beyond[number] = np.where(rest > 1e-12 * np.abs(values[3, own]).max(axis=0), rest, 0.)
        if _slanted(frame):                 # its middle is not that of its frame, in the middle of which the check takes the stresses
            middle[number] = operator.area[own] @ place / total[number]
            mean[:, number] -= np.einsum("kdc,d->kc", slopes[:, :, number], middle[number])
    reasons = tuple(tuple(filter(None, (found.reasons[number], operator.reasons.get(number)))) for number in range(count))
    others = _other_loads(found, frames, solver_cases, mesh, operator.model)
    for number, case, why in _pressures_of_loads(operator, mesh, frames, solver_cases, one_row, mean, slopes, beyond, estimated, open_side):
        others[number, case] = (*others.get((number, case), ()), why)
    for column, case in enumerate(solver_cases):
        forced = forces_on(mesh, case)
        for number, names in enumerate(found.elements if forced else ()):
            if not forced.isdisjoint(names):
                others[number, column] = (*others.get((number, column), ()), FORCES)
    for number, column, why in _lost(found, frames, solver_cases, mesh, one_row, operator.project):
        if why not in others.get((number, column), ()):
            others[number, column] = (*others.get((number, column), ()), why)
    attached = _attached(mesh) if operator.connected else ()
    for column, case in enumerate(solver_cases):
        if operator.connected and any(load.any() for node, load in _nodal(case, operator.model) if node not in attached):
            for number in operator.connected:
                others[number, column] = (*others.get((number, column), ()), "a load that reaches a side through a connection")
    return PanelLoads(*mean, slopes, reasons, others, operator.moved, frozenset(coarse), beyond, found.attributes, frozenset(linear),
                      frozenset(one_row), None, frozenset(four_nodes), frozenset(estimated), frozenset(three_nodes), frozenset(open_side),
                      _ending(found, frames, mesh, operator.project), middle)


def _ending(found, frames, mesh, project) -> dict:
    """``panel -> (ends, straight sides)`` of the curved panels without stiffeners: the number where the plate does not go on smoothly."""
    wanted = [number for number, frame in enumerate(frames) if frame is not None and frame.cylinder is not None and not found.reasons[number]
              and not any(_side_kind(side)[0] == "stiffener" for side in found.panels[number].sides)]
    beside = _Beside(mesh, project) if wanted else None
    return {number: beside.ending(found.elements[number], frames[number], _outline(found.panels[number], frames[number], found.elements[number], mesh))
            for number in wanted}


def _lost(found, frames, solver_cases, mesh, one_row, project=None):
    """``(panel, case, why)`` for each panel that a pressure can concern of which nothing is known."""
    beside = None
    for case, item in enumerate(solver_cases):
        lost, lost_beside = lost_on(mesh, item)
        for number, names in enumerate(found.elements if lost else ()):
            why = next((lost[name] for name in names if name in lost), None)
            if not why and lost_beside and number in one_row:           # the elements beside it can show how the pressure changes over the panel
                beside = _Beside(mesh, project) if beside is None else beside
                near = (other for name in names for others in beside.sides(name, frames[number]) for other, _corners in others)
                why = next((lost_beside[name] for name in near if name in lost_beside), None)
            if why:
                yield number, case, why


def _pressures_of_loads(operator, mesh, frames, solver_cases, one_row, mean, slopes, beyond, estimated, open_side):
    """Pressure over the panels with one row of elements, from the loads themselves, put into the three arrays; and what is not known."""
    index = {operator.element[item]: item for own in one_row.values() for item in own}
    corners, beside = {int(name): element_corners(mesh, int(name)) for name in index}, None
    surface = {int(operator.element[item]): frames[number].cylinder.surface for number, own in one_row.items() if frames[number].cylinder is not None for item in own}
    middles = {}                            # at a slanted end the sides of 8- and 6-node elements are curved, and reach past the lines between their corners
    for number, own in one_row.items():
        for name in operator.element[own].tolist() if _slanted(frames[number]) else ():
            nodes, count = mesh.quads.get(name) or mesh.tris[name], len(corners[name])
            if len(nodes) >= 2 * count:
                middles[name] = np.array([mesh.nodes[node] for node in nodes[count:2 * count]], dtype=float)
    for case, item in enumerate(solver_cases):
        if not one_row or not (item.pressure_loads or sources(item)):
            continue                        # zero, as put there already
        found, each = pressure_over(mesh, item, corners, on=surface, middles=middles), known_for_each_element(mesh, item)
        surfaces = surfaces_for_each_element(mesh, item) if each else ()
        for number, own in one_row.items():
            names, frame = operator.element[own].tolist(), frames[number]
            why, estimate = next((found[name] for name in names if isinstance(found[name], str)), None), None
            if each and not why:            # also beside a panel that has no such part itself
                beside = _Beside(mesh, operator.project) if beside is None else beside
                estimate, why = _part_for_each_element(mesh, item, each, beside, frame, names, found, [operator.area[index[name]] for name in names])
            if why:
                yield number, case, why
                continue
            # A panel that is given as dry too: the water can begin beyond the middle of its elements
            if each and (estimate is not None or not surfaces.isdisjoint(names)) and not all(beside.shown(name, frame) for name in names):
                open_side.add((number, case))
            points = frame.unrolled(np.vstack([found[name][0] for name in names])) - frame.origin
            place = np.column_stack([points @ frame.along / frame.length, points @ frame.across / frame.width]) - .5
            values = np.concatenate([found[name][1] * operator.normal[index[name]] for name in names]) / 1e6
            weights = np.concatenate([np.full(len(found[name][1]), operator.area[index[name]] / len(found[name][1])) for name in names])
            plane, root = np.column_stack([np.ones(len(place)), place]), np.sqrt(weights)
            level, *change = np.linalg.lstsq(plane * root[:, None], values * root, rcond=None)[0]
            rest = np.abs(values - plane @ (level, *change)).max()
            rest = rest if rest > 1e-12 * np.abs(values).max() else 0.
            if estimate is not None:
                level, rest = level + estimate[0], rest + estimate[1]
                if any(estimate):
                    estimated.add((number, case))
            mean[3, number, case], slopes[3, :, number, case], beyond[number, case] = level, change, rest


def _part_for_each_element(mesh, case, each, beside, frame, names, found, areas):
    """``((mean, most by which it differs) in MPa, why not)`` of the part of the pressure that is known for each element only; both ``None``: no such part here."""
    near = sorted({other for name in names for others in beside.sides(name, frame) for other, *_rest in others} - set(names))
    if each.isdisjoint((*names, *near)):
        return None, None
    if _uneven(beside, frame, (*names, *near)) and several_for_each_element(mesh, case, (*names, *near)):
        return None, TRIANGLES if any(name in mesh.tris for name in names) else UNEVEN
    around = pressure_over(mesh, case, {name: element_corners(mesh, name) for name in near if name in each}, middle=True)
    why = next((item for item in around.values() if isinstance(item, str)), None)
    if why:
        return None, why
    rest = dict.fromkeys(near, 0.) | {name: item[2] or 0. for name, item in (*around.items(), *((name, found[name]) for name in names))}
    mean = float(np.average([rest[name] * beside.turned(name, frame) for name in names], weights=areas)) / 1e6
    most = _estimated_pressure(rest, beside, frame, names, mean)
    if most is None:
        return None, TRIANGLES if any(name in mesh.tris for name in names) else PER_ELEMENT
    return (mean, most), None


class _Surfaces:
    """The surfaces of the plates that the elements are of.  A flat plate between two lines of a cylinder, or one on another cylinder, can have
    the corners of its elements on it too, so places alone do not tell.  Without a project nothing is known, and the places decide."""

    def __init__(self, mesh, project=None):
        self._surface = None if project is None else {name: getattr(project.geometry.faces.get(face), "surface", None)
                                                      for face, names in mesh.elements_of_face.items() for name in names}
        self._held = {}

    def on(self, name, frame) -> bool:
        """Whether the plate of an element can be on the surface of a panel.  For a flat panel the places of the nodes tell all."""
        if frame.cylinder is None or self._surface is None:
            return True
        surface = self._surface.get(name)
        key = frame.cylinder, id(surface)
        if key not in self._held:
            self._held[key] = frame.cylinder.holds(surface)
        return self._held[key]

    def flat(self, name) -> bool:
        """Whether the plate of an element is flat, or not known to be curved."""
        return self._surface is None or type(self._surface.get(name)).__name__ in ("Plane", "CoonsSurface", "NoneType")


class _Beside:
    """The elements that share a whole side with an element and lie in the plane, or on the cylinder, of its panel, wherever they are in
    the model."""

    def __init__(self, mesh, project=None):
        self.mesh, self._users = mesh, defaultdict(list)
        self._surfaces = _Surfaces(mesh, project)
        for group in (mesh.quads, mesh.tris):
            for name in group:
                for pair in chain(*self._pairs(name)):
                    self._users[pair].append(name)

    def _pairs(self, name):
        """Of each side its ends, and with a middle node each half too: there can be a smaller element beside it."""
        nodes, count = self.mesh.quads.get(name), 4
        if nodes is None:
            nodes, count = self.mesh.tris[name], 3
        sides = list(zip(nodes[:count], (*nodes[1:count], nodes[0])))
        middles = nodes[count:2 * count] if len(nodes) >= 2 * count else ()
        return [[frozenset(side), *(frozenset((end, middle)) for middle in middles[at:at + 1] for end in side)] for at, side in enumerate(sides)]

    def place(self, name, frame):
        """The corners along the length and the width of the panel, or None out of its plane."""
        if not self._surfaces.on(name, frame):
            return None
        nodes = self.mesh.quads.get(name) or self.mesh.tris[name]                   # also those in the middle of the sides
        flat = (frame.unrolled(element_corners(self.mesh, name)) - frame.origin) @ np.column_stack([frame.along, frame.across])
        out = (frame.unrolled(np.array([self.mesh.nodes[node] for node in nodes])) - frame.origin) @ frame.normal
        far = np.abs(out).max() > 1e-4 * frame.width or np.ptp(out) > 1e-4 * np.ptp(flat, axis=0).min()      # beside it, or at an angle
        return None if far else flat

    def turned(self, name, frame):
        """1, or -1 with the normal the other way than the panel."""
        corners = frame.unrolled(element_corners(self.mesh, name))
        return 1. if polygon_measures(corners, corners[0])[0] @ frame.normal > 0 else -1.

    def shown(self, name, frame) -> bool:
        """Whether there is an element along the whole of every side."""
        beside = lambda pair: any(other != name and self.place(other, frame) is not None for other in self._users.get(pair, ()))
        return all(beside(whole) or (bool(halves) and all(map(beside, halves))) for whole, *halves in self._pairs(name))

    def ending(self, names, frame, outline=None) -> tuple:
        """At how many of the two ends and of the two straight sides of a panel on a cylinder no plate goes on in the same direction: one on
        the same cylinder, or a flat one that touches it along a straight side; past an arc none can."""
        size, open_, own = np.array([frame.length, frame.width]), set(), set(names)
        for name in names:
            corners = element_corners(self.mesh, name)
            places = (frame.unrolled(corners) - frame.origin) @ np.column_stack([frame.along, frame.across]) / size
            for at, (whole, *halves) in enumerate(self._pairs(name)):
                after = (at + 1) % len(corners)
                lines = [(way, end) for way in (0, 1) for end in (0, 1) if abs(places[at, way] - end) < 1e-6 and abs(places[after, way] - end) < 1e-6]
                if outline is not None:
                    lines = [outline.pairs[whole]] if whole in outline.pairs else []
                if not lines:
                    continue
                middle, (way, end) = (corners[at] + corners[after]) / 2, lines[0]
                normal = frame.cylinder.turned_back(frame.normal, middle)
                away = frame.cylinder.turned_back((frame.along, frame.across)[way] * (2 * end - 1), middle)
                if outline is not None:                     # square to the line, away from the element
                    step, inward = ((places[item] - places[at]) @ np.diag(size) for item in (after, (at + 2) % len(corners)))
                    out = step @ inward * step - step @ step * inward
                    away = frame.cylinder.turned_back(np.column_stack([frame.along, frame.across]) @ (out / np.linalg.norm(out)), middle)
                on = lambda pair: any(other not in own and self._follows(other, frame, normal, middle, away, way == 1) for other in self._users.get(pair, ()))     # noqa: E731
                if not (on(whole) or (bool(halves) and all(map(on, halves)))):
                    open_.update(lines)
        return tuple(sum((way, end) in open_ for end in (0, 1)) for way in (0, 1))

    def _follows(self, name, frame, normal, middle, away, straight) -> bool:
        corners = element_corners(self.mesh, name)
        if not (_middle(corners) - middle) @ away > 0:      # back over the panel
            return False
        if self.place(name, frame) is not None:
            return True
        area, _moment = polygon_measures(corners, corners[0])
        return bool(straight and self._surfaces.flat(name) and abs(area @ normal) > (1 - 1e-6) * np.linalg.norm(area))

    def sides(self, name, frame):
        """``[(element, corners)]`` for each side, in the order of the corners."""
        return [[(other, corners) for other in dict.fromkeys(other for pair in pairs for other in self._users.get(pair, ()))
                 if other != name and (corners := self.place(other, frame)) is not None] for pairs in self._pairs(name)]


def _middle(corners):
    return corners.mean(axis=0)


def _area_middle(corners):
    one, two = corners[0], corners[1:] - corners[0]
    areas = two[:-1, 0] * two[1:, 1] - two[1:, 0] * two[:-1, 1]              # of triangles from the first corner
    return one + areas @ (two[:-1] + two[1:]) / (3 * areas.sum())


def _uneven(beside, frame, names) -> bool:
    """Whether the middle of the corners and of the area of an element are not the same place."""
    places = [beside.place(name, frame) for name in names]
    return any(corners is not None and np.abs(_middle(corners) - _area_middle(corners)).max() > 1e-6 * np.ptp(corners, axis=0).min() for corners in places)


def _estimated_pressure(rest, beside, frame, names, mean):
    """As :func:`_estimated_with`; the value of an element can be of the middle of its corners or of its area, so the higher counts."""
    found = [_estimated_with(rest, beside, frame, names, mean, middle) for middle in (_middle, _area_middle)]
    if None in found:
        return None
    return max(found) if max(found) > NOTHING / 1e6 else 0.


def _estimated_with(rest, beside, frame, names, mean, centre):
    """The most, MPa, by which a pressure on a panel with one row can differ from its mean, when it is known for each element only.

    ``rest`` has the pressure on each element along its own normal, Pa.  The highest and the lowest value of the panel's elements and of
    those beside them count (owner, 2026-12-28).  The value beside a side is taken as far from it as the middle of the panel's element
    at least, and without an element there from the change on the other side; a corner of a rectangular element is halfway between two of
    these places.  The corners themselves count too, with an even change, for elements of other shapes.  So a pressure that varies evenly
    is never more in a corner of the panel.  ``None``: nothing shows the change in one of the two directions.
    """
    value = lambda name: rest[name] * beside.turned(name, frame) / 1e6
    values, own = [], set(names)
    around = {name: beside.sides(name, frame) for name in names}
    if not any(rest[name] for name in (*names, *(other for sides in around.values() for others in sides for other, _corners in others))):
        return 0.
    for name in names:
        corners, level = beside.place(name, frame), value(name)
        if corners is None or len(corners) != 4:
            return None
        middle = centre(corners)
        near = [(value(other), centre(place) - middle) for others in around[name] for other, place in others]
        size = np.ptp(corners, axis=0)
        places = np.array([offset / size for _value, offset in near]).reshape(-1, 2)
        if len(places) < 2 or np.linalg.matrix_rank(places / np.linalg.norm(places, axis=1)[:, None], tol=1e-3) < 2:     # two directions
            return None
        gradient = np.linalg.lstsq(places, np.array([item - level for item, _offset in near]), rcond=None)[0] / size
        beyond = []                         # of each side: change of the pressure to the place twice as far away as the side
        for at, others in enumerate(around[name]):
            one, two = corners[at], corners[(at + 1) % 4]
            outward = (one + two) / 2 - middle
            reach = 2 * float(np.linalg.norm(outward))
            outward = 2 * outward / reach
            changes = []
            for other, place in others:
                offset = centre(place) - middle
                straight = float(offset @ outward)
                if straight > .1 * reach:
                    change = (value(other) - level - float(gradient @ (offset - straight * outward))) * max(1., reach / straight)
                else:                       # beside the end of the side rather than beyond it
                    change = float(gradient @ outward) * reach
                changes.append(change)
                if other not in own:
                    values.append(value(other))
            beyond.append((changes, any(other in own for other, _place in others)))
        values += [level, *(level + (corners - middle) @ gradient)]
        for at, (changes, inside) in enumerate(beyond):
            if inside:
                continue
            side = (corners[at] + corners[(at + 1) % 4]) / 2 - middle
            changes = changes or [-change for change in beyond[(at + 2) % 4][0]] or [2 * float(gradient @ side)]
            values += [level + change for change in changes]
    if not np.isfinite(values).all():
        return None
    return max(max(values) - mean, mean - min(values), 0.)


def solution_loads(operator: MembraneOperator, found: MeshPanels, frames, solutions, mesh) -> PanelLoads:
    """Stresses and pressure of each panel in each solution.

    Taken are only converged linear static solutions of this very model on its supports; any other refuses all panels in its case.
    """
    from types import SimpleNamespace
    from .post.results import LinearSolution
    count, cases = len(found.panels), len(solutions)
    if operator.found is not found or operator.mesh is not mesh:
        reasons = {(number, case): ("a result of another mesh",) for number in range(count) for case in range(cases)}
        return PanelLoads(*np.full((4, count, cases), np.nan), np.full((4, 2, count, cases), np.nan), tuple((reason,) if reason else () for reason in found.reasons),
                          reasons, attributes=found.attributes)
    wrong, nothing = {}, SimpleNamespace(pressure_loads={}, nodal_loads={})
    analysis = lambda item: (item.info.get("result_case") or {}).get("analysis_case", {}).get("analysis_type")
    for case, item in enumerate(solutions):
        if type(item) is not LinearSolution:
            wrong[case] = "a result that is not linear static"
        elif (item.info.get("constraint_mode") == "nullspace" or "case_results" in item.info
              or (item.info.get("nullspace_info") or {}).get("rank") != 0):         # the solver can take that route by itself
            wrong[case] = "a result of a model without enough supports"
        elif {status for status in (item.info.get("status"), (item.info.get("convergence_info") or {}).get("status")) if status} != {"converged"}:
            wrong[case] = "a solution that did not converge"
        elif item.info.get("load_compression"):
            wrong[case] = "a result put together from the load shapes of many cases: solve them with load_tolerance=None"
        elif item.built.mesh is not mesh:
            wrong[case] = "a result of another mesh"
        elif "inertia_relief" in item.info:
            wrong[case] = "a result with inertia forces, which the check does not have yet"
        elif analysis(item) not in ANALYSES:
            wrong[case] = f"a kind of solution that the check does not know: {analysis(item)}"
        elif item.built.fe_model is not operator.model:
            wrong[case] = "a result of another model"
    size = max((len(item.displacements) for case, item in enumerate(solutions) if case not in wrong), default=1 + int(operator._dofs.max(initial=0)))
    moved = np.column_stack([np.zeros(size) if case in wrong else item.displacements for case, item in enumerate(solutions)])
    loads = panel_loads(operator, found, frames, moved, [nothing if case in wrong or item.built.load_case is None else item.built.load_case for case, item in enumerate(solutions)], mesh)
    for case, reason in wrong.items():
        for number in range(len(found.panels)):
            loads.case_reasons[number, case] = (reason, *loads.case_reasons.get((number, case), ()))
    return loads


def combined(loads: PanelLoads, factors) -> PanelLoads:
    """Load combinations of linear results: ``factors[combination][case]``.  No new solution is needed.

    What a pressure differs from its linear variation is added without regard to its place and sign: too much where two cases cancel, never
    too little.
    """
    factors = np.atleast_2d(np.asarray(factors, dtype=float)).T
    reasons = defaultdict(list)
    for (number, case), why in loads.case_reasons.items():
        for column in np.flatnonzero(factors[case]).tolist():
            reasons[number, column] += why
    if loads.moved:                         # it is there once, whatever the factors
        for column in np.flatnonzero(np.abs(factors.sum(axis=0) - 1) > 1e-12).tolist():
            for number in range(len(loads.along)):
                reasons[number, column].append("a combination whose factors do not add to 1, with a given movement of a support")
    return PanelLoads(*(_sum(values, factors) for values in (loads.along, loads.across, loads.shear, loads.pressure, loads.slopes)), loads.reasons,
                      {key: tuple(dict.fromkeys(why)) for key, why in reasons.items()}, loads.moved, loads.coarse,
                      None if loads.beyond is None else _sum(loads.beyond, np.abs(factors)), loads.attributes, loads.linear,
                      loads.one_row, None if loads.own is None else _combined_bending(loads.own, factors), loads.four_nodes,
                      frozenset((number, column) for number, case in loads.estimated for column in np.flatnonzero(factors[case]).tolist()),
                      loads.three_nodes, frozenset((number, column) for number, case in loads.open_side for column in np.flatnonzero(factors[case]).tolist()),
                      loads.ending, loads.middle)


def _combined_bending(own: OwnBending, factors) -> OwnBending:
    reasons = defaultdict(list)
    for (number, case), why in own.reasons.items():
        for column in np.flatnonzero(factors[case]).tolist():
            reasons[number, column] += why
    return OwnBending(_sum(own.mean, factors), _sum(own.slopes, factors), own.across, own.most, {key: tuple(dict.fromkeys(why)) for key, why in reasons.items()}, own.curved,
                      None if own.corners is None else _sum(own.corners, factors))


def own_bending_taken_out(loads: PanelLoads, variation: bool = True):
    """``(loads, taken out, change taken out, left)``: without the stiffeners' own bending, as far as the pressure on each panel itself can cause it; MPa.

    RP-C201 adds the bending of that pressure.  The rest comes from pressure on other panels, and nothing else counts it: compression from
    it stays.  A mean tension from it is taken out all the same, because a stiffener with tension in its plate from bending has the more
    compression in its flange.  The second is the mean over the panel, the third the most by which it differs from that in a corner.  Where
    the change over the panel is not known, the limit is that of the mean.  Without ``variation`` the last two are of the mean alone.

    On a cylinder compression from the bending stays, and tension from it is taken out: at each end of each of the two stiffeners by
    itself, because bending of one must not hide that of the other, and linear between them, which is nowhere less than there is.
    """
    own = loads.own
    if own is None:
        nothing = np.zeros(loads.along.shape)
        return loads, nothing, nothing, nothing
    change = lambda slopes: np.abs(np.nan_to_num(slopes)).sum(axis=0) / 2
    most = np.maximum(np.nan_to_num(loads.pressure) * own.most[:, None], 0.)
    highest = own.mean + change(own.slopes)                         # compression, in a corner of the panel
    share = np.where(highest > most, most / np.where(highest > most, highest, 1.), 1.)
    mean, slopes = share * own.mean + (1 - share) * np.minimum(own.mean, 0.), share * own.slopes
    if own.curved is not None and own.curved.any():
        there = own.corners[:, :, :, own.curved]
        there = there if variation else np.broadcast_to(there.mean(axis=2, keepdims=True), there.shape)
        tension = np.minimum(there.min(axis=0), 0.)
        twist = np.abs(tension[0, 0] + tension[1, 1] - tension[0, 1] - tension[1, 0]) / 4            # a plane through the four is this far off
        mean[own.curved] = tension.mean(axis=(0, 1)) - twist
        slopes[0, own.curved], slopes[1, own.curved] = (tension[:, 1] - tension[:, 0]).mean(axis=0), (tension[1] - tension[0]).mean(axis=0)
    along, across, all_slopes = loads.along.copy(), loads.across.copy(), loads.slopes.copy()
    for direction, (stress, rows) in enumerate(((along, ~own.across), (across, own.across))):
        stress[rows] -= mean[rows]
        all_slopes[direction][:, rows] -= slopes[:, rows]
    left, taken = np.abs(own.mean - mean), np.zeros_like(mean)
    if variation:
        left, taken = left + change(own.slopes - slopes), change(slopes)
    if own.curved is not None and own.curved.any():
        left[own.curved] = np.maximum(there, 0.).max(axis=(0, 1, 2))
    return replace(loads, along=along, across=across, slopes=all_slopes), mean, taken, left


def stress_breaks(found: MeshPanels, frames, loads: PanelLoads) -> np.ndarray:
    """How much the stress breaks at the long sides of each panel (rows) in each case (columns), over the panel's own stress.

    The stress across a stiffener or a plate at an angle goes on in the next panel, because those carry forces along their own line
    only.  Where the linear stresses of two panels do not meet at their shared side, the mesh does not show the stress as it is.  At
    the ends of a panel there is a break with fine meshes too, so they do not count.  A side without a known panel next to it gives 0, and
    so does one between a flat panel and one on a cylinder.
    """
    stress = np.stack([loads.along, loads.across, loads.shear])
    known = (np.isfinite(stress).all(axis=0) & np.isfinite(loads.slopes[:3]).all(axis=(0, 1))).any(axis=1)         # in one case at least
    use = [number for number, frame in enumerate(frames) if frame is not None and known[number] and found.panels[number].thickness]
    breaks = np.zeros(loads.along.shape)
    if not use:
        return breaks
    corners = np.array([[frames[at].rolled(frames[at].origin + frames[at].along * (frames[at].length * x) + frames[at].across * (frames[at].width * y))
                         for x in (0, 1) for y in (0, 1)] if not _slanted(frames[at]) else [side.start for side in found.panels[at].sides] for at in use])
    normals, flat = np.array([frames[at].normal for at in use]), np.array([frames[at].cylinder is None for at in use])

    def at_point(number, point, direction):
        """Normal stress in a direction, times the thickness."""
        frame, offset = frames[number], point - frames[number].origin
        one, two, shear = (stress[:, number] + loads.slopes[:3, 0, number] * (offset @ frame.along / frame.length - .5)
                           + loads.slopes[:3, 1, number] * (offset @ frame.across / frame.width - .5))
        x, y = direction @ frame.along, direction @ frame.across
        return (x * x * one + y * y * two + 2 * x * y * shear) * found.panels[number].thickness

    for number in use:
        frame = frames[number]
        offsets, tolerance = frame.unrolled(corners) - frame.origin, 1e-4 * frame.width
        if frame.cylinder is None:
            same = (np.abs(offsets @ frame.normal).max(axis=1) < tolerance) & (np.abs(np.abs(normals @ frame.normal) - 1) < 1e-6) & flat
        else:
            same = ~flat & (np.abs(offsets @ frame.normal).max(axis=1) < tolerance)         # and on the same cylinder, see below
        along, across = offsets @ frame.along, offsets @ frame.across
        itself = use.index(number)
        for side, touch in ((0., across.max(axis=1)), (frame.width, across.min(axis=1))):
            reach = 0., frame.length
            if _slanted(frame):
                mine = along[itself][np.abs(across[itself] - side) < tolerance]
                reach = mine.min(), mine.max()
            for other in np.flatnonzero(same & (np.abs(touch - side) < tolerance)).tolist():
                shared = along[other][np.abs(across[other] - side) < tolerance]             # a corner alone is no shared side
                low, high = max(shared.min(), reach[0]), min(shared.max(), reach[1])
                if frame.cylinder is not None and not frame.cylinder.same(frames[use[other]].cylinder):
                    continue
                for place in (low, high) if high - low > tolerance else ():                 # linear between them, so largest at one of them
                    point = frame.origin + frame.along * place + frame.across * side
                    there = frames[use[other]].unrolled(frame.rolled(point))
                    step = at_point(use[other], there, frame.across if frame.cylinder is None else frames[use[other]].across) - at_point(number, point, frame.across)
                    breaks[number] = np.fmax(breaks[number], np.abs(step) / found.panels[number].thickness)         # without NaN
    own = np.sqrt(stress[0] ** 2 - stress[0] * stress[1] + stress[1] ** 2 + 3 * stress[2] ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(breaks > 1e-6, breaks / own, 0.)         # MPa


def _warnings(use, one_row, linear, broken, three_nodes=False) -> tuple:
    """What to look at in a panel that passes; a panel that fails needs no warning, except that its factor can be far too low."""
    made = (UNCERTAIN,) if three_nodes else ()
    if not use <= 1:
        return made
    if use >= NEAR_LIMIT["linear" if linear else "8-node" if one_row else "8-node, more rows"]:
        with_these = "one element between stiffeners" if one_row else "linear elements" if linear else "this mesh"
        made += (f"close to the limit with {with_these}: check with a finer mesh",)
    if use * (1 + broken) > 1:
        made += (f"stress concentration: at the edge to the next panel the stress changes at once by {broken:.0%} of the stress in this panel; "
                 "smaller elements are needed here",)
    return made


def _sum(values, factors):
    """``values @ factors``; a case that is not in a combination cannot spoil it."""
    lost = ~np.isfinite(values)
    if not lost.any():
        return values @ factors
    return np.where(lost.astype(float) @ (factors != 0).astype(float) > 0, np.nan, np.where(lost, 0., values) @ factors)


class _Ends:
    """Ends of the beams on the plates: whether a beam goes on past a point."""

    def __init__(self, project, panels):
        self._at, self._project, seen = defaultdict(list), project, set()
        self._cylinders = {face: panel.cylinder for panel in panels if panel.cylinder is not None for face, _cell in panel.cells}
        for panel in panels:
            for loop in panel.loops:
                for line in loop:
                    if not line.beams or len(line.points) != 2 or (line.plate, frozenset(line.points)) in seen:
                        continue
                    seen.add((line.plate, frozenset(line.points)))
                    sections = {project.edge_sections.get(beam) for beam in line.beams}
                    for one, two in (line.points, line.points[::-1]):
                        step = np.subtract(two, one)
                        self._at[self._key(one)].append((np.array(one), step / np.linalg.norm(step), line.plate, sections, line.beams))

    @staticmethod
    def _key(point):
        return tuple(round(value, 3) for value in point)

    def goes_on(self, point, direction, plate, section, up):
        """Whether a beam with this section, its web on the side of the plate that ``up`` points to, leaves the point in this direction, on the same plate or on another
        one of the same cylinder.  One that stands on the other side of the plate is another stiffener."""
        cylinder = self._cylinders.get(plate)
        # The plate itself tells, because one with an opening or a slanted end is no panel that has a cylinder
        surface = lambda face: getattr(self._project.geometry.faces.get(face), "surface", None)             # noqa: E731
        same = lambda face: face == plate or (cylinder is not None and cylinder.holds(surface(face)))       # noqa: E731
        base = [round(value, 3) for value in point]
        for key in {self._key(np.add(point, (i * 1e-5, j * 1e-5, k * 1e-5))) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)} | {tuple(base)}:
            for place, step, face, sections, beams in self._at.get(key, ()):
                if (same(face) and np.linalg.norm(place - point) <= SAME_PLACE and step @ direction > 1 - 1e-9
                        and sections == {section} and all(np.asarray(self._project.beam_section_frame(beam)[2]) @ up > 0 for beam in beams)):
                    return True
        return False


def panel_edges(project, found: MeshPanels, frames):
    """What holds each panel, and per panel the reasons why that cannot be said.

    ``edges[panel]`` is ``(ends, sides)`` in the directions of the frame: the edges at the start and the end of the length, and
    those at the start and the end of the width.  Each is "plate", "girder", "free" or a :class:`PanelStiffener`.
    """
    panels, goes_on = found.panels, _Ends(project, found.panels).goes_on
    users = defaultdict(list)
    for number, panel in enumerate(panels):
        for side, item in enumerate(panel.sides):
            users[frozenset((item.start, item.end))].append((number, side))
            if panel.cylinder is not None:
                users[_near(item.start, item.end)].append((number, side))
    edges, reasons = [], []
    for number, (panel, frame) in enumerate(zip(panels, frames)):
        own, why = {}, []
        if frame is not None and panel.status == "ready":
            for side, (item, place) in enumerate(zip(panel.sides, _places(panel, frame))):
                held, unclear = _side_kind(item)
                if held == "stiffener":
                    held, unclear = ((None, "slanted ends of a curved plate with stiffeners") if _slanted(frame) else
                                     _stiffener(project, panels, frames, users, goes_on, number, side))
                own[place] = held
                why += [unclear] if unclear else []
        edges.append(((own["start"], own["end"]), (own["first"], own["last"])) if own and not why else None)
        reasons.append(tuple(dict.fromkeys(why)))
    return tuple(edges), tuple(reasons)


def _place(frame, side) -> str:
    middle = np.add(frame.unrolled(side.start), frame.unrolled(side.end)) / 2 - frame.origin
    along, across = middle @ frame.along / frame.length, middle @ frame.across / frame.width
    if abs(along - .5) > abs(across - .5):
        return "start" if along < .5 else "end"
    return "first" if across < .5 else "last"


def _isotropic(material) -> bool:
    return getattr(material, "symmetry", "isotropic") == "isotropic"


def specified_yield(material, *thicknesses):
    """The specified minimum yield stress [Pa] for the thickest of the parts; ``None`` when it is not known.

    The steels of ANYmaterial's DNV-RP-C208 table hold true stresses, a little above the specified minimum (357.0 for 355 MPa),
    and lower in thicker plates.  RP-C201 uses the specified minimum, which is the table value rounded down to 5 MPa.
    Any other yield stress was entered by the user and is used as it is.
    """
    from anymaterial import available_grades, dnv_c208_steel_properties
    entered = getattr(material, "yield_stress", None)
    if not entered or not entered > 0:
        return None
    for grade in available_grades():
        known = {}
        for limit in (*C208_LIMITS, *thicknesses):
            try:
                known[limit] = float(dnv_c208_steel_properties(grade, limit)["sigma_yield"])
            except ValueError:
                known[limit] = None
        if any(value == entered for value in known.values()):
            values = [entered, *(known[thickness] for thickness in thicknesses)]
            return None if None in values else math.floor(min(values) / 5e6 + 1e-9) * 5e6
    return float(entered)


def _side_kind(side):
    """What holds a side, and why that is not clear."""
    if side.kinds == ("plate",):
        return "girder" if "girder" in side.roles else "plate", ""
    if side.kinds == ("free",):
        return "free", ""
    if side.kinds != ("beam",) or len(side.roles) > 1:
        return None, "a side that is held in different ways"
    # A beam that crosses no other beam spans between the plates at its ends.
    held = {"girder": "girder", "stiffener": "stiffener", "": "stiffener"}.get(side.roles[0] if side.roles else "")
    return held, "" if held else "a beam of which it is not clear whether it is a stiffener or a girder"


def _stiffener(project, panels, frames, users, goes_on, number, index):
    """The stiffener on a side, and why it cannot be described."""
    panel, frame, side = panels[number], frames[number], panels[number].sides[index]
    if frame.cylinder is not None and _place(frame, side) in ("start", "end"):
        return None, "a stiffener round the cylinder"
    names = {project.edge_sections.get(beam) for beam in side.beams}
    section = project.beam_sections.get(names.pop()) if len(names) == 1 else None
    if section is None:
        return None, "a stiffener with more than one section"
    if section.profile not in STIFFENER_TYPES:
        return None, f"a stiffener of the type {section.profile}"
    if section.material != panel.material:
        yields = {project.materials[name].yield_stress for name in (section.material, panel.material)}
        if len(yields) > 1:
            return None, "a stiffener of another steel than its plate"
        one, two = (project.materials[name] for name in (section.material, panel.material))
        if not (_isotropic(one) and _isotropic(two) and one.elastic_modulus == two.elastic_modulus and one.poisson_ratio == two.poisson_ratio):
            return None, "a stiffener of another stiffness than its plate"
    lean = {round(float(frame.unrolled_vector(np.asarray(project.beam_section_frame(beam)[2]), side.start) @ frame.normal), 9) for beam in side.beams}
    if len(lean) != 1 or abs(next(iter(lean))) < UPRIGHT:
        return None, "a stiffener that does not stand upright on its plate"
    if not all(_on_its_plate(project, beam, section, panel.thickness) for beam in side.beams):
        return None, "a stiffener that is modelled away from its plate"
    others = [(other, place) for other, place in users[frozenset((side.start, side.end))]
              if other != number and panels[other].cells[0][0] == panel.cells[0][0]] if frame.cylinder is None else _beside_on_cylinder(
                  panels, users, number, side)
    if len(others) != 1:
        return None, "a stiffener with another division of the plate on its other side"
    other = panels[others[0][0]]
    if other.status != "ready":
        return None, "the plate on the other side of a stiffener: " + (other.unclear + other.refused)[0]
    neighbour = frames[others[0][0]]
    if neighbour is None:
        return None, "the plate on the other side of a stiffener: a panel that is not a rectangle"
    if _slanted(neighbour):
        return None, "the plate on the other side of a stiffener: a curved plate with slanted ends"
    if (other.thickness, other.material) != (panel.thickness, panel.material):
        return None, "a stiffener between two thicknesses or steels"
    direction, start, end = np.subtract(side.end, side.start) / side.length, side.start, side.end
    if direction @ (frame.along + frame.across) < 0:                    # one of the two, in the direction of the frame
        direction, start, end = -direction, end, start
    length, width = _extent(other, neighbour)
    width = width if abs(direction @ neighbour.along) > .5 else length
    plate = panel.cells[0][0]
    up = np.asarray(project.beam_section_frame(side.beams[0])[2], dtype=float)
    continues = goes_on(start, -direction, plate, section.name, up), goes_on(end, direction, plate, section.name, up)
    return PanelStiffener(section.name, next(iter(lean)) > 0, width, continues), ""


def _near(start, end, off=(0, 0, 0)):
    """The millimetre that the middle of a side lies in, or one beside it."""
    return (_CURVED, *(math.floor((one + two) * 500) + step for one, two, step in zip(start, end, off)))


def _beside_on_cylinder(panels, users, number, side):
    """The panels on the same cylinder with this very side; there each panel can be a plate of its own."""
    def same_side(other):
        pair = np.array([other.start, other.end])
        return min(np.linalg.norm(pair - np.array(ends), axis=1).max() for ends in ((side.start, side.end), (side.end, side.start))) <= SAME_PLACE
    near = {item for off in product((-1, 0, 1), repeat=3) for item in users.get(_near(side.start, side.end, off), ())}
    return [(other, at) for other, at in sorted(near)
            if other != number and same_side(panels[other].sides[at]) and panels[number].cylinder.same(panels[other].cylinder)]


def _on_its_plate(project, beam, section, thickness) -> bool:
    """Whether the beam's neutral axis lies between the plate's middle and where the profile stands on the plate."""
    _axis, sideways, up = (np.asarray(item, dtype=float) for item in project.beam_section_frame(beam))
    offset = np.asarray(project.beam_offset_vector(beam), dtype=float)
    beside, above = section.centroid_from_attachment()
    side, height = offset @ sideways, offset @ up
    return (-SAME_PLACE <= height <= above + thickness / 2 + SAME_PLACE
            and min(beside, 0.) - SAME_PLACE <= side <= max(beside, 0.) + SAME_PLACE)


def check_panels(project, found: MeshPanels, frames, loads: PanelLoads, *, method=RP_C201, material_factor=1.15, variation=True, progress=None):
    """Results of every panel in every load case: ``results[panel][case]``.

    ``method`` is one of :data:`METHODS`.  ``progress(done, count)`` is called before each panel; with the semi-analytical method one can
    take minutes.

    The linear variation of the stresses over a panel counts, and a panel with too few elements to know it is refused.
    ``variation=False`` uses the mean stresses only, for comparison; that can hide an overloaded panel.
    """
    if method not in METHODS:
        raise ValueError(f"unknown method of the panel check: {method!r}")
    ask, edition = _of_anybuckling(method)
    from anybuckling.panels import check_panel, panel_refusals
    cases = range(loads.along.shape[1])

    def refused(number, case, *why):
        return PanelResult(number, case, None, reasons=tuple(dict.fromkeys(why)), edition=edition, method=method)

    now = attributes(project)
    if found.attributes != now or loads.attributes not in (None, now):              # nothing else can be asked of another model
        return tuple(tuple(refused(number, case, EDITED) for case in cases) for number in range(len(found.panels)))
    edges, unclear = panel_edges(project, found, frames)
    loads, *own_bending = own_bending_taken_out(loads, variation)
    broken = stress_breaks(found, frames, loads) if variation else np.zeros(loads.along.shape)
    results = []
    for number, panel in enumerate(found.panels):
        if progress is not None:
            progress(number, len(found.panels))
        reasons, made = (*panel.unclear, *panel.refused, *unclear[number], *loads.reasons[number]), None
        if not reasons and frames[number] is None:
            reasons = ("a panel that is not a rectangle",)
        if not reasons and not _isotropic(project.materials[panel.material]):
            reasons = ("a material that is not isotropic",)
        if not reasons:
            strength = specified_yield(project.materials[panel.material], panel.thickness, *(
                part for pair in edges[number] for item in pair if isinstance(item, PanelStiffener) for part in _parts(project.beam_sections[item.section])))
            if strength is None:
                reasons = ("a material without a known yield stress for this thickness",)
        if not reasons:
            try:
                made, names = _described(project, panel, frames[number], edges[number], strength)
                reasons = tuple(item.text for item in panel_refusals(made, **ask))
            except ValueError as refusal:           # its range of values is ANYbuckling's to say
                reasons = (f"ANYbuckling does not take these values: {refusal}",)
        if reasons:
            results.append(tuple(refused(number, case, *reasons) for case in cases))
            continue
        own, given = {}, {}
        for case in cases:
            why = loads.case_reasons.get((number, case), ())
            if not why and not all(math.isfinite(item[number, case]) for item in (loads.along, loads.across, loads.shear, loads.pressure)):
                why = ("a load case without valid stresses or pressure",)
            if not why and variation and (number in loads.coarse or not np.isfinite(loads.slopes[:, :, number, case]).all()):
                why = (TOO_FEW,)
            if not why and variation and loads.beyond is not None and not math.isfinite(loads.beyond[number, case]):
                why = ("a load case without valid stresses or pressure",)
            if why:
                own[case] = refused(number, case, *why)
                continue
            try:
                given[case] = _load(loads, number, case, variation)
            except ValueError as refusal:
                own[case] = refused(number, case, f"ANYbuckling does not take these values: {refusal}")
        try:
            checked = check_panel(made, given.values(), gamma_M=material_factor, **ask)
        except ValueError as refusal:
            own.update((case, refused(number, case, f"ANYbuckling does not take these values: {refusal}")) for case in given)
        else:
            own.update((case, _result(number, case, result, names, number in loads.linear, number in loads.one_row, number in loads.four_nodes, variation and (number, case) in loads.estimated and _pressed(loads, number, case),
                                      float(broken[number, case]), _own_bending(loads, *own_bending, number, case, names, variation), method, number in loads.three_nodes, variation and (number, case) in loads.open_side,
                                      panel.cylinder is not None, (0, 0) if panel.cylinder is None or names else (loads.ending or {}).get(number)))
                       for case, result in zip(given, checked))
        if _slanted(frames[number]):
            own = {case: _of_strip(result, panel, frames[number]) for case, result in own.items()}
        results.append(tuple(own[case] for case in cases))
    return tuple(results)


def _of_strip(result, panel, frame):
    """The result of a curved plate with slanted ends, with what is to be said of these."""
    if result.use is None:
        return result
    shorter = min(side.length for name, side in zip(_places(panel, frame), panel.sides) if name in ("first", "last"))
    steep = max(frame.cylinder.rise / frame.width, frame.width / shorter) > 1 + 1e-6
    return replace(result, notes=(SLANTED, *result.notes), warnings=result.warnings + (STEEP,) * steep + (BEND,) * frame.cylinder.bend)


def _of_anybuckling(method):
    """What to ask ANYbuckling for, and what it calls the edition of the method."""
    from anybuckling import panels
    if method == RP_C201:
        return {}, panels.EDITION
    if not hasattr(panels, "SEMI_ANALYTICAL"):
        raise ValueError("the semi-analytical method needs a newer ANYbuckling than the one that is installed")
    return {"method": panels.SEMI_ANALYTICAL}, panels.SEMI_ANALYTICAL_EDITION


def _pressed(loads, number, case, variation=True) -> bool:
    """Whether there is a pressure to check."""
    changes = (loads.slopes[3, :, number, case], 0. if loads.beyond is None else loads.beyond[number, case]) if variation else ()
    return any(np.any(item) for item in (loads.pressure[number, case], *changes))


def _plate_ends(ending) -> str:
    """What is said of a curved panel without stiffeners whose plate does not go on past all of its edges."""
    if ending is None:
        where = "it is not known whether the plate goes on past the edges of this curved panel"
    else:
        words = [f"{'one' if count == 1 else 'both'} of its {name}" for count, name in zip(ending, ("ends", "straight sides")) if count]
        where = f"the plate of this curved panel does not go on in the same direction past {' and '.join(words)}"
    return where + ": the usage factor can be too low, because in the comparisons with shell models it does so on all sides"


def _bending_left(left, curved, method) -> str:
    """What is said of the bending that stays in the stress."""
    if curved:
        return (f"up to {left:.1f} MPa of the bending of the stiffeners between their ends stays in the stress along them, although "
                f"{'RP-C201' if method == RP_C201 else 'the method'} adds the bending from the pressure itself: on a cylinder it cannot be told apart from what the "
                "ring girders give. This is on the safe side")
    return f"up to {left:.1f} MPa of the stiffeners' bending under pressure stays in the stress along them: more than the mean pressure on this panel accounts for"


def _own_bending(loads, taken, change, left, number, case, names, variation=True):
    """The stiffeners' own bending: the mean taken out (``None``: nothing could be), the change over the panel taken out, what stays because of other panels, MPa, and why some counts twice."""
    if not names:
        return 0., 0., 0., ()
    pressed = _pressed(loads, number, case, variation)
    if loads.own is not None:
        why = loads.own.reasons.get((number, case), ()) if variation or pressed else ()             # nothing is added without a pressure
        value, changes = float(taken[number, case]), float(change[number, case])
        return None if why and not value and not changes else value, changes, float(left[number, case]), why
    return (None, 0., 0., ("this was not asked for",)) if pressed else (0., 0., 0., ())


def _load(loads, number, case, variation):
    """One load case of a panel for ANYbuckling, in Pa."""
    from anybuckling.panels import PanelLoad
    changes = loads.slopes[:, :, number, case] if variation else np.zeros((4, 2))
    values = [tuple(float(value) * 1e6 for value in (mean[number, case], *change))
              for mean, change in zip((loads.along, loads.across, loads.shear, loads.pressure), changes)]
    if not variation and loads.middle and number in loads.middle:           # the stresses are those in the middle of the frame
        values = [(value + float(change @ loads.middle[number]) * 1e6, *zero) for (value, *zero), change in zip(values, loads.slopes[:, :, number, case])]
    beyond = float(loads.beyond[number, case]) * 1e6 if variation and loads.beyond is not None else 0.
    return PanelLoad(*values, pressure_spread=beyond)


def _described(project, panel, frame, edges, strength):
    """The panel in ANYbuckling's words, and the name of the section of each of its stiffeners."""
    from anybuckling import panels
    from anybuckling.panels import EdgeStiffener, Panel, StiffenerSection
    names, on = {}, {}
    if frame.cylinder is not None:          # the normal of the frame, the front of the panel, points to the axis
        if not hasattr(panels, "Cylinder"):
            raise ValueError("the check of a curved panel needs a newer ANYbuckling than the one that is installed")
        on = {"cylinder": panels.Cylinder(frame.cylinder.radius, "front")}

    def edge(item):
        if not isinstance(item, PanelStiffener):
            return item
        section = project.beam_sections[item.section]
        kind = STIFFENER_TYPES[section.profile]
        if kind == "FB":
            made = StiffenerSection(kind, hw=section.flange_thickness, tw=section.flange_width)
        else:
            made = StiffenerSection(kind, section.web_height, section.web_thickness, section.flange_width, section.flange_thickness)
        made = EdgeStiffener(made, item.other_width, item.continues, "front" if item.front else "back")
        names.setdefault(made, item.section)
        return made

    ends, sides = (tuple(edge(item) for item in pair) for pair in edges)
    material = project.materials[panel.material]
    return Panel(*_extent(panel, frame), panel.thickness, ends, sides, E=material.elastic_modulus, nu=material.poisson_ratio, fy=strength, **on), names


def _result(number, case, made, names, linear=False, one_row=False, four_nodes=False, estimated=False, broken=0., own=(0., 0., 0., ()), method=RP_C201,
            three_nodes=False, open_side=False, curved=False, ending=(0, 0)) -> PanelResult:
    if made.status != "calculated":
        return PanelResult(number, case, None, reasons=tuple(item.text for item in made.refusals), edition=made.edition, method=method)
    inputs = {name: value / 1e6 if name in STRESSES else value for name, value in made.inputs.items()}
    inputs["stiffener"] = names.get(inputs["stiffener"])
    if curved:                              # what ANYbuckling calculated with; the pressure among the inputs is what the ring force leaves
        inputs |= {"radius": made.readings["radius"], "pressure carried round the cylinder": made.readings["pressure carried round the cylinder"] / 1e6}
    notes = made.notes + tuple(f"not checked: {item}" if curved else f"{item} is not checked" for item in made.not_checked)
    use, before = made.uf, None
    if linear:                              # the checks keep their own values
        use, before = made.uf * (1 + ONE_ROW_LINEAR), made.uf
        notes += (f"{ONE_ROW_LINEAR:.0%} is added to the usage factor, from {before:.3f} to {use:.3f}: with one row of linear elements over "
                  "the panel the calculated stresses can be too low",)
    if estimated:
        notes += (ESTIMATED,)
    warnings, more = _warnings(use, one_row, linear or four_nodes, broken, three_nodes), ()
    if open_side:                           # above 1 too: the factor can be higher still
        warnings += (OPEN_SIDE,)
    own, change, left, why = own
    if why:
        more += ("the stiffeners' own bending under the pressure is not all taken out of the stress and counts twice: " + "; ".join(why),)
    if curved and own is not None and max(abs(own), change) >= .05:
        notes += (f"{-own:.1f} MPa of tension from the bending of the stiffeners (mean over the panel; up to {change:.1f} MPa more or less at its ends) is "
                  "not counted in the stress along them, because it could hide compression",)
    elif own is not None and max(abs(own), change) >= .05:
        most = f" (mean over the panel; up to {change:.1f} MPa more or less in its corners)" if change >= .05 else ""
        notes += (f"{own:+.1f} MPa of the stiffeners' own bending under the pressure{most} is taken out of the stress along them, because "
                  f"{'RP-C201' if method == RP_C201 else 'the method'} adds that bending itself",)
    if left >= .05:
        notes += (_bending_left(left, curved, method),)
    # Those of the check itself, such as a pressure close to the limit p0 of (7.8)
    given = getattr(made, "warnings", ())
    if curved:                              # one that the method can allow too much holds whatever the usage factor is
        warnings += tuple(text for text in given if TOO_OPTIMISTIC in text)
        given = tuple(text for text in given if TOO_OPTIMISTIC not in text)
        if ending is None or any(ending):
            warnings += (_plate_ends(ending),)
    more += tuple(text + f" (before the {ONE_ROW_LINEAR:.0%} are added)" * linear for text in given)
    if use <= 1:
        warnings += more
    else:
        notes += more
    return PanelResult(number, case, use, made.governing, made.checks, inputs, (), notes, made.edition,
                       made.readings.get("torsional buckling beta (7.5.2)", "no stiffener") if method == RP_C201 else "", made.clause, before,
                       warnings, own, method, three_nodes, dict(getattr(made, "information", {})))


def _parts(section):
    """Thicknesses of web and flange."""
    return (section.flange_width,) if section.profile == "Flatbar" else (section.web_thickness, section.flange_thickness)
