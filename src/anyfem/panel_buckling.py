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
from collections import defaultdict
from dataclasses import dataclass, field, replace
from itertools import chain

import numpy as np

from .panel_check_methods import METHODS, RP_C201, SEMI_ANALYTICAL
from .panel_mesh import MeshPanels, attributes, element_corners, polygon_measures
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


@dataclass(frozen=True)
class PanelFrame:
    """Directions of a rectangular panel: along its length, along its width, and the normal of its plate."""
    origin: np.ndarray                      # a corner
    along: np.ndarray
    across: np.ndarray
    normal: np.ndarray
    length: float
    width: float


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


def panel_frames(project, found: MeshPanels) -> tuple:
    """A frame for each panel that is a rectangle, else None."""
    frames = []
    if found.attributes is not None and found.attributes != attributes(project):
        return (None,) * len(found.panels)                  # the plates may be gone; ``check_panels`` says why
    for panel in found.panels:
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


def _extent(panel, frame) -> tuple:
    """Length and width with the longest of opposite edges: a shape within the tolerance of a rectangle is not made shorter."""
    one, two = (max(panel.sides[at].length, panel.sides[at + 2].length) for at in (0, 1))
    if abs(np.subtract(panel.sides[0].end, panel.sides[0].start) @ frame.along) < abs(np.subtract(panel.sides[1].end, panel.sides[1].start) @ frame.along):
        one, two = two, one
    length, width = max(one, frame.length), max(two, frame.width)
    return max(length, width), width        # a square within the tolerance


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
        held, self.connected = _held_between(model, built.mesh, found, frames)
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
            if frame is None or not elements:
                continue
            axes, size = np.array([frame.along, frame.across]).T, np.array([frame.length, frame.width])
            places = [(element_corners(mesh, element) - frame.origin) @ axes / size for element in elements]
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
        arm = self.place[own] - size / 2                    # places are measured from the corner that the frame starts in
        moment = np.einsum("e,ied,eic->idc", area, np.broadcast_to(arm, (3, *arm.shape)), stress.transpose(1, 0, 2))
        for element, (turning, dofs) in zip(own, self._turning[number]):
            moment -= (turning @ u[dofs]).reshape(3, 2, -1) * self.area[element] / self.thickness[element] / 1e6
        return 12 * moment / area.sum() / size[None, :, None]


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
            if not abs(gravity @ frame.normal) <= 1e-9 * np.linalg.norm(gravity):
                reasons[number, column].append("weight across the plate, which the check does not have yet")
            if not loaded:
                continue
            if number not in nodes:
                nodes[number], inside = _panel_nodes(frame, elements, mesh)
                # Without a node inside, a force on the plate shows on its outline only.
                held[number] = _on_supports(found.panels[number], nodes[number], mesh) if inside else {}
            if any(_bends(frame, load, held[number].get(node)) for node in nodes[number] & loaded.keys() for load in loaded[node]):
                reasons[number, column].append("a force across the plate that is not a pressure")
    return {key: tuple(value) for key, value in reasons.items()}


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


def _held_between(model, mesh, found, frames):
    """Panels with something between their held sides that is neither their plate nor their stiffeners: panel -> reason.

    A pillar, a support or a rigid connection there pushes on the plate without being a load.  Second answer: the panels
    with a connection on their nodes, through which a load on its reference point can bend them.
    """
    links, users = _links(mesh), defaultdict(set)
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
                _given(frame, fixed.get(node, ()), [item for name in beam_nodes.get(node, ()) for item in fixed.get(name, ())]) for node in nodes):
            reasons[number] = "a given movement of a support that bends the plate"
            continue
        held = _on_supports(panel, nodes, mesh)
        ends = _on_sides([side for side in panel.sides if _side_kind(side)[0] == "free"], nodes, mesh)
        lines = _on_sides([side for side in panel.sides if _side_kind(side)[0] == "stiffener"], nodes, mesh)
        for node in nodes:
            names = {node} | beam_nodes[node]
            if node in held:
                continue
            if node not in ends and any(name in tied or any(_across(frame, direction, axis) for direction, axis, _value in fixed.get(name, ()))
                                        for name in names):
                reasons[number] = "a support or a rigid connection on the plate between its sides"
            elif not all(_belongs(frame, mesh, user, lines.get(node)) for name in names for user in users[name]):
                reasons[number] = "something that stands on the plate between its sides"
            if number in reasons:
                break
    return reasons, connected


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


def _belongs(frame, mesh, element, line) -> bool:
    """Whether an element lies in the plate, or is the stiffener on this line."""
    nodes = mesh.quads.get(element) or mesh.tris.get(element)
    if nodes:
        return max(abs(np.subtract(mesh.nodes[node], frame.origin) @ frame.normal) for node in nodes) <= SAME_PLACE
    nodes = mesh.beams.get(element)
    if nodes is None or line is None:
        return False
    step = np.subtract(mesh.nodes[nodes[-1]], mesh.nodes[nodes[0]])
    return bool(np.linalg.norm(np.cross(step, line[0])) <= 1e-6 * np.linalg.norm(step))


def _on_supports(panel, nodes, mesh) -> dict:
    """The nodes on the sides that girders or plates hold, with the directions of those sides."""
    return _on_sides([side for side in panel.sides if _side_kind(side)[0] in ("plate", "girder")], nodes, mesh)


def _on_sides(sides, nodes, mesh) -> dict:
    held, names = {}, sorted(nodes)
    places = np.array([mesh.nodes[node] for node in names], dtype=float)
    for side in sides:
        start, step = np.array(side.start, dtype=float), np.subtract(side.end, side.start)
        offset = places - start
        away = np.linalg.norm(offset - np.outer(offset @ step / (step @ step), step), axis=1)
        for name, distance in zip(names, away):
            if distance <= SAME_PLACE:
                held.setdefault(name, []).append(step / np.linalg.norm(step))
    return held


def _inside(frame, point):
    offset = np.subtract(point, frame.origin)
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
            slopes[3, :, number] = 0.       # no pressure, unless the loads say otherwise
            slopes[:3, :, number] = operator.changes(number, own, values[:3, own], displacements)
            one_row[number] = own
            if number in four_nodes:
                linear.add(number)
            if any(len(mesh.tris.get(name, ())) == 3 for name in names):
                three_nodes.add(number)
            continue
        root = np.sqrt(operator.area[own])
        matrix = np.linalg.pinv(plane * root[:, None])
        slopes[:, :, number] = np.einsum("ie,ke,kec->kic", matrix[1:], np.broadcast_to(root, (4, len(own))), values[:, own])
        # A pressure on a part of the panel only does not follow a plane; the largest difference is added to it.
        followed = mean[3, number] + (place - operator.area[own] @ place / total[number]) @ slopes[3, :, number]
        rest = np.abs(values[3, own] - followed).max(axis=0)
        beyond[number] = np.where(rest > 1e-12 * np.abs(values[3, own]).max(axis=0), rest, 0.)
    reasons = tuple(tuple(filter(None, (found.reasons[number], operator.reasons.get(number)))) for number in range(count))
    others = _other_loads(found, frames, solver_cases, mesh, operator.model)
    for number, case, why in _pressures_of_loads(operator, mesh, frames, solver_cases, one_row, mean, slopes, beyond, estimated, open_side):
        others[number, case] = (*others.get((number, case), ()), why)
    for column, case in enumerate(solver_cases):
        forced = forces_on(mesh, case)
        for number, names in enumerate(found.elements if forced else ()):
            if not forced.isdisjoint(names):
                others[number, column] = (*others.get((number, column), ()), FORCES)
    for number, column, why in _lost(found, frames, solver_cases, mesh, one_row):
        if why not in others.get((number, column), ()):
            others[number, column] = (*others.get((number, column), ()), why)
    attached = _attached(mesh) if operator.connected else ()
    for column, case in enumerate(solver_cases):
        if operator.connected and any(load.any() for node, load in _nodal(case, operator.model) if node not in attached):
            for number in operator.connected:
                others[number, column] = (*others.get((number, column), ()), "a load that reaches a side through a connection")
    return PanelLoads(*mean, slopes, reasons, others, operator.moved, frozenset(coarse), beyond, found.attributes, frozenset(linear),
                      frozenset(one_row), None, frozenset(four_nodes), frozenset(estimated), frozenset(three_nodes), frozenset(open_side))


def _lost(found, frames, solver_cases, mesh, one_row):
    """``(panel, case, why)`` for each panel that a pressure can concern of which nothing is known."""
    beside = None
    for case, item in enumerate(solver_cases):
        lost, lost_beside = lost_on(mesh, item)
        for number, names in enumerate(found.elements if lost else ()):
            why = next((lost[name] for name in names if name in lost), None)
            if not why and lost_beside and number in one_row:           # the elements beside it can show how the pressure changes over the panel
                beside = _Beside(mesh) if beside is None else beside
                near = (other for name in names for others in beside.sides(name, frames[number]) for other, _corners in others)
                why = next((lost_beside[name] for name in near if name in lost_beside), None)
            if why:
                yield number, case, why


def _pressures_of_loads(operator, mesh, frames, solver_cases, one_row, mean, slopes, beyond, estimated, open_side):
    """Pressure over the panels with one row of elements, from the loads themselves, put into the three arrays; and what is not known."""
    index = {operator.element[item]: item for own in one_row.values() for item in own}
    corners, beside = {int(name): element_corners(mesh, int(name)) for name in index}, None
    for case, item in enumerate(solver_cases):
        if not one_row or not (item.pressure_loads or sources(item)):
            continue                        # zero, as put there already
        found, each = pressure_over(mesh, item, corners), known_for_each_element(mesh, item)
        surfaces = surfaces_for_each_element(mesh, item) if each else ()
        for number, own in one_row.items():
            names, frame = operator.element[own].tolist(), frames[number]
            why, estimate = next((found[name] for name in names if isinstance(found[name], str)), None), None
            if each and not why:            # also beside a panel that has no such part itself
                beside = _Beside(mesh) if beside is None else beside
                estimate, why = _part_for_each_element(mesh, item, each, beside, frame, names, found, [operator.area[index[name]] for name in names])
            if why:
                yield number, case, why
                continue
            # A panel that is given as dry too: the water can begin beyond the middle of its elements
            if each and (estimate is not None or not surfaces.isdisjoint(names)) and not all(beside.shown(name, frame) for name in names):
                open_side.add((number, case))
            points = np.vstack([found[name][0] for name in names]) - frame.origin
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


class _Beside:
    """The elements that share a whole side with an element and lie in the plane of its panel, wherever they are in the model."""

    def __init__(self, mesh):
        self.mesh, self._users = mesh, defaultdict(list)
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
        nodes = self.mesh.quads.get(name) or self.mesh.tris[name]                   # also those in the middle of the sides
        flat = (element_corners(self.mesh, name) - frame.origin) @ np.column_stack([frame.along, frame.across])
        out = (np.array([self.mesh.nodes[node] for node in nodes]) - frame.origin) @ frame.normal
        far = np.abs(out).max() > 1e-4 * frame.width or np.ptp(out) > 1e-4 * np.ptp(flat, axis=0).min()      # beside it, or at an angle
        return None if far else flat

    def turned(self, name, frame):
        """1, or -1 with the normal the other way than the panel."""
        corners = element_corners(self.mesh, name)
        return 1. if polygon_measures(corners, corners[0])[0] @ frame.normal > 0 else -1.

    def shown(self, name, frame) -> bool:
        """Whether there is an element along the whole of every side."""
        beside = lambda pair: any(other != name and self.place(other, frame) is not None for other in self._users.get(pair, ()))
        return all(beside(whole) or (bool(halves) and all(map(beside, halves))) for whole, *halves in self._pairs(name))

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
                      loads.three_nodes, frozenset((number, column) for number, case in loads.open_side for column in np.flatnonzero(factors[case]).tolist()))


def _combined_bending(own: OwnBending, factors) -> OwnBending:
    reasons = defaultdict(list)
    for (number, case), why in own.reasons.items():
        for column in np.flatnonzero(factors[case]).tolist():
            reasons[number, column] += why
    return OwnBending(_sum(own.mean, factors), _sum(own.slopes, factors), own.across, own.most, {key: tuple(dict.fromkeys(why)) for key, why in reasons.items()})


def own_bending_taken_out(loads: PanelLoads, variation: bool = True):
    """``(loads, taken out, change taken out, left)``: without the stiffeners' own bending, as far as the pressure on each panel itself can cause it; MPa.

    RP-C201 adds the bending of that pressure.  The rest comes from pressure on other panels, and nothing else counts it: compression from
    it stays.  A mean tension from it is taken out all the same, because a stiffener with tension in its plate from bending has the more
    compression in its flange.  The second is the mean over the panel, the third the most by which it differs from that in a corner.  Where
    the change over the panel is not known, the limit is that of the mean.  Without ``variation`` the last two are of the mean alone.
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
    along, across, all_slopes = loads.along.copy(), loads.across.copy(), loads.slopes.copy()
    for direction, (stress, rows) in enumerate(((along, ~own.across), (across, own.across))):
        stress[rows] -= mean[rows]
        all_slopes[direction][:, rows] -= slopes[:, rows]
    left, taken = np.abs(own.mean - mean), np.zeros_like(mean)
    if variation:
        left, taken = left + change(own.slopes - slopes), change(slopes)
    return replace(loads, along=along, across=across, slopes=all_slopes), mean, taken, left


def stress_breaks(found: MeshPanels, frames, loads: PanelLoads) -> np.ndarray:
    """How much the stress breaks at the long sides of each panel (rows) in each case (columns), over the panel's own stress.

    The stress across a stiffener or a plate at an angle goes on in the next panel, because those carry forces along their own line
    only.  Where the linear stresses of two panels do not meet at their shared side, the mesh does not show the stress as it is.  At
    the ends of a panel there is a break with fine meshes too, so they do not count.  A side without a known panel next to it gives 0.
    """
    stress = np.stack([loads.along, loads.across, loads.shear])
    known = (np.isfinite(stress).all(axis=0) & np.isfinite(loads.slopes[:3]).all(axis=(0, 1))).any(axis=1)         # in one case at least
    use = [number for number, frame in enumerate(frames) if frame is not None and known[number] and found.panels[number].thickness]
    breaks = np.zeros(loads.along.shape)
    if not use:
        return breaks
    corners = np.array([[frames[at].origin + frames[at].along * (frames[at].length * x) + frames[at].across * (frames[at].width * y)
                         for x in (0, 1) for y in (0, 1)] for at in use])
    normals = np.array([frames[at].normal for at in use])

    def at_point(number, point, direction):
        """Normal stress in a direction, times the thickness."""
        frame, offset = frames[number], point - frames[number].origin
        one, two, shear = (stress[:, number] + loads.slopes[:3, 0, number] * (offset @ frame.along / frame.length - .5)
                           + loads.slopes[:3, 1, number] * (offset @ frame.across / frame.width - .5))
        x, y = direction @ frame.along, direction @ frame.across
        return (x * x * one + y * y * two + 2 * x * y * shear) * found.panels[number].thickness

    for number in use:
        frame = frames[number]
        offsets, tolerance = corners - frame.origin, 1e-4 * frame.width
        same = (np.abs(offsets @ frame.normal).max(axis=1) < tolerance) & (np.abs(np.abs(normals @ frame.normal) - 1) < 1e-6)
        along, across = offsets @ frame.along, offsets @ frame.across
        for side, touch in ((0., across.max(axis=1)), (frame.width, across.min(axis=1))):
            for other in np.flatnonzero(same & (np.abs(touch - side) < tolerance)).tolist():
                shared = along[other][np.abs(across[other] - side) < tolerance]             # a corner alone is no shared side
                low, high = max(shared.min(), 0.), min(shared.max(), frame.length)
                for place in (low, high) if high - low > tolerance else ():                 # linear between them, so largest at one of them
                    point = frame.origin + frame.along * place + frame.across * side
                    step = at_point(use[other], point, frame.across) - at_point(number, point, frame.across)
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
        self._at, seen = defaultdict(list), set()
        for panel in panels:
            for loop in panel.loops:
                for line in loop:
                    if not line.beams or len(line.points) != 2 or (line.plate, frozenset(line.points)) in seen:
                        continue
                    seen.add((line.plate, frozenset(line.points)))
                    sections = {project.edge_sections.get(beam) for beam in line.beams}
                    for one, two in (line.points, line.points[::-1]):
                        step = np.subtract(two, one)
                        self._at[self._key(one)].append((np.array(one), step / np.linalg.norm(step), line.plate, sections))

    @staticmethod
    def _key(point):
        return tuple(round(value, 3) for value in point)

    def goes_on(self, point, direction, plate, section):
        """Whether a beam with this section leaves the point in this direction, on the same plate."""
        base = [round(value, 3) for value in point]
        for key in {self._key(np.add(point, (i * 1e-5, j * 1e-5, k * 1e-5))) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)} | {tuple(base)}:
            for place, step, face, sections in self._at.get(key, ()):
                if (face == plate and np.linalg.norm(place - point) <= SAME_PLACE and step @ direction > 1 - 1e-9
                        and sections == {section}):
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
    edges, reasons = [], []
    for number, (panel, frame) in enumerate(zip(panels, frames)):
        own, why = {}, []
        if frame is not None and panel.status == "ready":
            for side, item in enumerate(panel.sides):
                held, unclear = _side_kind(item)
                if held == "stiffener":
                    held, unclear = _stiffener(project, panels, frames, users, goes_on, number, side)
                own[_place(frame, item)] = held
                why += [unclear] if unclear else []
        edges.append(((own["start"], own["end"]), (own["first"], own["last"])) if own and not why else None)
        reasons.append(tuple(dict.fromkeys(why)))
    return tuple(edges), tuple(reasons)


def _place(frame, side) -> str:
    middle = np.add(side.start, side.end) / 2 - frame.origin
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
    lean = {round(float(np.asarray(project.beam_section_frame(beam)[2]) @ frame.normal), 9) for beam in side.beams}
    if len(lean) != 1 or abs(next(iter(lean))) < UPRIGHT:
        return None, "a stiffener that does not stand upright on its plate"
    if not all(_on_its_plate(project, beam, section, panel.thickness) for beam in side.beams):
        return None, "a stiffener that is modelled away from its plate"
    others = [(other, place) for other, place in users[frozenset((side.start, side.end))]
              if other != number and panels[other].cells[0][0] == panel.cells[0][0]]
    if len(others) != 1:
        return None, "a stiffener with another division of the plate on its other side"
    other = panels[others[0][0]]
    if other.status != "ready":
        return None, "the plate on the other side of a stiffener: " + (other.unclear + other.refused)[0]
    neighbour = frames[others[0][0]]
    if neighbour is None:
        return None, "the plate on the other side of a stiffener: a panel that is not a rectangle"
    if (other.thickness, other.material) != (panel.thickness, panel.material):
        return None, "a stiffener between two thicknesses or steels"
    direction, start, end = np.subtract(side.end, side.start) / side.length, side.start, side.end
    if direction @ (frame.along + frame.across) < 0:                    # one of the two, in the direction of the frame
        direction, start, end = -direction, end, start
    length, width = _extent(other, neighbour)
    width = width if abs(direction @ neighbour.along) > .5 else length
    plate = panel.cells[0][0]
    continues = goes_on(start, -direction, plate, section.name), goes_on(end, direction, plate, section.name)
    return PanelStiffener(section.name, next(iter(lean)) > 0, width, continues), ""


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
                                      float(broken[number, case]), _own_bending(loads, *own_bending, number, case, names, variation), method, number in loads.three_nodes, variation and (number, case) in loads.open_side))
                       for case, result in zip(given, checked))
        results.append(tuple(own[case] for case in cases))
    return tuple(results)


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
    beyond = float(loads.beyond[number, case]) * 1e6 if variation and loads.beyond is not None else 0.
    return PanelLoad(*values, pressure_spread=beyond)


def _described(project, panel, frame, edges, strength):
    """The panel in ANYbuckling's words, and the name of the section of each of its stiffeners."""
    from anybuckling.panels import EdgeStiffener, Panel, StiffenerSection
    names = {}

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
    return Panel(*_extent(panel, frame), panel.thickness, ends, sides, E=material.elastic_modulus, nu=material.poisson_ratio, fy=strength), names


def _result(number, case, made, names, linear=False, one_row=False, four_nodes=False, estimated=False, broken=0., own=(0., 0., 0., ()), method=RP_C201,
            three_nodes=False, open_side=False) -> PanelResult:
    if made.status != "calculated":
        return PanelResult(number, case, None, reasons=tuple(item.text for item in made.refusals), edition=made.edition, method=method)
    inputs = {name: value / 1e6 if name in STRESSES else value for name, value in made.inputs.items()}
    inputs["stiffener"] = names.get(inputs["stiffener"])
    notes = made.notes + tuple(f"{item} is not checked" for item in made.not_checked)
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
    if own is not None and max(abs(own), change) >= .05:
        most = f" (mean over the panel; up to {change:.1f} MPa more or less in its corners)" if change >= .05 else ""
        notes += (f"{own:+.1f} MPa of the stiffeners' own bending under the pressure{most} is taken out of the stress along them, because "
                  f"{'RP-C201' if method == RP_C201 else 'the method'} adds that bending itself",)
    if left >= .05:
        notes += (f"up to {left:.1f} MPa of the stiffeners' bending under pressure stays in the stress along them: more than the mean pressure on this panel accounts for",)
    # Those of the check itself, such as a pressure close to the limit p0 of (7.8)
    more += tuple(text + f" (before the {ONE_ROW_LINEAR:.0%} are added)" * linear for text in getattr(made, "warnings", ()))
    if use <= 1:
        warnings += more
    else:
        notes += more
    return PanelResult(number, case, use, made.governing, made.checks, inputs, (), notes, made.edition,
                       made.readings.get("torsional buckling beta (7.5.2)", "no stiffener") if method == RP_C201 else "", made.clause, before,
                       warnings, own, method, three_nodes)


def _parts(section):
    """Thicknesses of web and flange."""
    return (section.flange_width,) if section.profile == "Flatbar" else (section.web_thickness, section.flange_thickness)
