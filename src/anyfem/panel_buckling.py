"""Buckling checks of the plate panels of a solved mesh, with ANYbuckling (DNV-RP-C201).  Prototype.

Units and signs at each step:

=====================  =======================================================================================
solver                 N/m membrane force, tension positive; Pa pressure, positive along the element's normal
``PanelLoads``         MPa, COMPRESSION positive; MPa pressure, positive when it pushes along ``PanelFrame.normal``
ANYbuckling            mm, MPa, COMPRESSION positive; pressure without sign, with the side that it acts on
=====================  =======================================================================================

A pressure that pushes along the normal acts on the plate's back.  With the stiffener in front (on the normal's side)
that is the plate side, else the stiffener side.

Mean membrane force of an element.  For a displacement ``v`` with the constant strain ``E`` the work of the element's
forces is ``v . K u = E : integral N dA``.  Three such fields give the three mean forces from the stiffness matrix that
the solve already has, exactly (:class:`MembraneOperator`).  Stresses are not recovered, and the mean over an element's
recovery stations, which is wrong for 8-node plates without their Gauss weights, is not needed.

What is not certain is refused with a reason.  Girders are not checked, and that is said (``PanelResult.notes``).
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .panel_mesh import MeshPanels, attributes, element_corners, polygon_measures

__all__ = ["MembraneOperator", "PanelFrame", "PanelLoads", "PanelResult", "PanelStiffener", "check_panels", "combined", "panel_frames",
           "panel_stiffeners", "solution_loads"]

METHOD = "DNV-RP-C201 - prescriptive"
TOO_FEW = ("too few elements to know how the stress varies over the panel: the mesh needs at least two rows each way, "
           "which smaller elements give, and in most panels the mesh setting \"mesh for buckling\"")
C208_LIMITS = (.016, .04, .063, .1)      # thickness classes of the steel table [m]
EDITION = "DNV-RP-C201, 2010 edition (ANYbuckling)"
STIFFENER_TYPES = {"T-bar": "T", "Angle": "L", "L-bulb": "L-bulb", "Flatbar": "FB"}
UPRIGHT = math.cos(math.radians(5.))        # of a web on its plate
DIRECTIONS = ("ux", "uy", "uz", "rx", "ry", "rz")
SAME_PLACE = 1e-6                           # m, for the ends of two beams
EDITED = "plates, beams or materials were changed after the mesh was made: make a new mesh"
CONSTANT_STRAIN = 1e-6                      # relative error allowed in an element's response to a constant strain
FREE_END = "a free end of the panel: calculated as held there, which is not safe where the structure really ends"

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
    along_length: bool                      # else along the width
    front: bool                             # on the side that the normal points to
    span: float
    spacing: float                          # the wider of the plates on its two sides
    continuous: bool                        # goes on past both ends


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
    edition: str = EDITION
    beta: str = ""                          # of the twisting of stiffeners (RP-C201 section 7.5.2) that ANYbuckling used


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


class MembraneOperator:
    """Mean membrane forces of the elements of rectangular panels as a matrix on the displacements.

    Made once per solved model; a load case is then one product.  ``reasons`` names the panels with an element that does
    not answer a constant strain with the constant stress of its material, so that the principle would not hold.
    """

    def __init__(self, built, found: MeshPanels, frames):
        model, self.mesh, self.found = built.fe_model, built.mesh, found
        self.model = model
        self.moved = (any(value for item in model.boundary_conditions for value in item.dof_constraints.values())
                      or any(equation.rhs for equation in model.constraint_equations))
        unknown = _unknown_part(model, built.mesh) or _solved_otherwise(built, found)
        shifted = {name for name, point in built.mesh.nodes.items() if name in model.mesh.nodes and not np.allclose(
            (model.mesh.nodes[name].x, model.mesh.nodes[name].y, model.mesh.nodes[name].z), point, rtol=0, atol=SAME_PLACE)}
        shifted |= {master for node, (_foot, masters) in _links(built.mesh).items() if node in shifted for master in masters} if shifted else set()
        self.reasons, rows, self.panel, self.element = {}, [], [], []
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
            made = [self._element(model, built.mesh, frame, element, found.panels[number]) for element in elements]
            reason = next((item for item in made if isinstance(item, str)), None)
            if reason:
                self.reasons[number] = reason
                continue
            for element, (work, dofs, size, centre, thick, direction) in zip(elements, made):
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
        self._rows = self._two_rows(built.mesh, found, frames)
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
    def _element(model, mesh, frame, element, panel=None):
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
        work = fields @ np.asarray(shell.compute_stiffness_matrix(model.mesh, material), dtype=float)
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
        return work / size, list(shell.get_dof_mapping(model.mesh)), size, (centre @ frame.along, centre @ frame.across), thickness, direction

    def forces(self, displacements) -> np.ndarray:
        """Mean ``(along, across, shear)`` membrane force of each element, N/m, tension positive: (3, elements, cases)."""
        u = np.asarray(displacements, dtype=float)
        u = u.reshape(len(u), -1)
        return np.einsum("eij,ejc->iec", self._work, u[self._dofs], optimize=True)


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
        if not inside:                      # one row of elements, refused for that
            continue
        held = _on_supports(panel, nodes, mesh)
        ends = _on_sides([side for side in panel.sides if _side_kind(side, panel) == "free end"], nodes, mesh)
        lines = _on_sides([side for side in panel.sides if _side_kind(side, panel) == "stiffener"], nodes, mesh)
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
    return _on_sides([side for side in panel.sides if _side_kind(side, panel) == "support"], nodes, mesh)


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
    beyond, coarse = np.zeros((count, cases)), set()
    order = np.argsort(operator.panel, kind="stable")
    bounds = np.searchsorted(operator.panel[order], np.arange(count + 1))
    for number, frame in enumerate(frames):
        own = order[bounds[number]:bounds[number + 1]]
        if frame is None or not len(own):
            continue
        place = operator.place[own] / (frame.length, frame.width) - .5
        plane = np.column_stack([np.ones(len(own)), place])
        if number not in operator._rows or np.linalg.matrix_rank(plane, tol=1e-6) < 3:
            beyond[number] = np.abs(values[3, own] - mean[3, number]).max(axis=0)
            coarse.add(number)
            continue                        # one row of elements does not show how the stress varies across it
        root = np.sqrt(operator.area[own])
        matrix = np.linalg.pinv(plane * root[:, None])
        slopes[:, :, number] = np.einsum("ie,ke,kec->kic", matrix[1:], np.broadcast_to(root, (4, len(own))), values[:, own])
        # A pressure on a part of the panel only does not follow a plane; the largest difference is added to it.
        followed = mean[3, number] + (place - operator.area[own] @ place / total[number]) @ slopes[3, :, number]
        rest = np.abs(values[3, own] - followed).max(axis=0)
        beyond[number] = np.where(rest > 1e-12 * np.abs(values[3, own]).max(axis=0), rest, 0.)
    reasons = tuple(tuple(filter(None, (found.reasons[number], operator.reasons.get(number)))) for number in range(count))
    others = _other_loads(found, frames, solver_cases, mesh, operator.model)
    attached = _attached(mesh) if operator.connected else ()
    for column, case in enumerate(solver_cases):
        if operator.connected and any(load.any() for node, load in _nodal(case, operator.model) if node not in attached):
            for number in operator.connected:
                others[number, column] = (*others.get((number, column), ()), "a load that reaches a side through a connection")
    return PanelLoads(*mean, slopes, reasons, others, operator.moved, frozenset(coarse), beyond, found.attributes)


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
    loads = panel_loads(operator, found, frames, moved, [nothing if case in wrong else item.built.load_case for case, item in enumerate(solutions)], mesh)
    for case, reason in wrong.items():
        for number in range(len(found.panels)):
            loads.case_reasons[number, case] = (reason, *loads.case_reasons.get((number, case), ()))
    return loads


def combined(loads: PanelLoads, factors) -> PanelLoads:
    """Load combinations of linear results: ``factors[combination][case]``.  No new solution is needed."""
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
                      None if loads.beyond is None else _sum(loads.beyond, np.abs(factors)), loads.attributes)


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


def panel_stiffeners(project, found: MeshPanels, frames):
    """The stiffeners on the sides of each panel, and per panel the reasons why they cannot be checked."""
    panels, ends = found.panels, _Ends(project, found.panels)
    users = defaultdict(list)
    for number, panel in enumerate(panels):
        for side, item in enumerate(panel.sides):
            users[frozenset((item.start, item.end))].append((number, side))
    stiffeners, reasons = [], []
    for number, (panel, frame) in enumerate(zip(panels, frames)):
        own, why = [], []
        if frame is not None and panel.status == "ready":
            kinds = [_side_kind(side, panel) for side in panel.sides]
            why += [kind for kind in kinds if kind not in ("support", "stiffener", "free end")]
            for side, kind in enumerate(kinds):
                if kind != "stiffener":
                    continue
                made = _stiffener(project, panels, frames, users, ends, number, side, kinds)
                (why if isinstance(made, str) else own).append(made)
        stiffeners.append(tuple(own))
        reasons.append(tuple(dict.fromkeys(why)))
    return tuple(stiffeners), tuple(reasons)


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


def _side_kind(side, panel):
    if side.kinds == ("plate",):
        return "support"
    if side.kinds == ("free",):                 # an end of the panel, as where the model is cut; in a square neither side is the short one
        return "free end" if side.length < (panel.length + panel.width) / 2 and panel.width < panel.length * (1 - 1e-6) else "a free long side"
    if side.kinds != ("beam",) or len(side.roles) > 1:
        return "a side that is held in different ways"
    role = side.roles[0] if side.roles else ""
    # A beam that crosses no other beam spans between the plates at its ends.
    return {"girder": "support", "stiffener": "stiffener", "": "stiffener"}.get(role, "a beam of which it is not clear whether it is a stiffener or a girder")


def _stiffener(project, panels, frames, users, ends, number, index, kinds):
    panel, frame, side = panels[number], frames[number], panels[number].sides[index]
    at_ends = [kinds[index - 1], kinds[(index + 1) % 4]]
    if at_ends == ["free end"] * 2:             # nothing says how long it is
        return "a stiffener that is free at both ends"
    if not set(at_ends) <= {"support", "free end"}:
        return "a stiffener that no girder or plate carries at its ends"
    names = {project.edge_sections.get(beam) for beam in side.beams}
    section = project.beam_sections.get(names.pop()) if len(names) == 1 else None
    if section is None:
        return "a stiffener with more than one section"
    if section.profile not in STIFFENER_TYPES:
        return f"a stiffener of the type {section.profile}"
    if section.material != panel.material:
        yields = {project.materials[name].yield_stress for name in (section.material, panel.material)}
        if len(yields) > 1:
            return "a stiffener of another steel than its plate"
        one, two = (project.materials[name] for name in (section.material, panel.material))
        if not (_isotropic(one) and _isotropic(two) and one.elastic_modulus == two.elastic_modulus and one.poisson_ratio == two.poisson_ratio):
            return "a stiffener of another stiffness than its plate"
    lean = {round(float(np.asarray(project.beam_section_frame(beam)[2]) @ frame.normal), 9) for beam in side.beams}
    if len(lean) != 1 or abs(next(iter(lean))) < UPRIGHT:
        return "a stiffener that does not stand upright on its plate"
    if not all(_on_its_plate(project, beam, section, panel.thickness) for beam in side.beams):
        return "a stiffener that is modelled away from its plate"
    others = [(other, place) for other, place in users[frozenset((side.start, side.end))]
              if other != number and panels[other].cells[0][0] == panel.cells[0][0]]
    if len(others) != 1:
        return "a stiffener with another division of the plate on its other side"
    other = panels[others[0][0]]
    if other.status != "ready":
        return "the plate on the other side of a stiffener: " + (other.unclear + other.refused)[0]
    if (other.thickness, other.material) != (panel.thickness, panel.material):
        return "a stiffener between two thicknesses or steels"
    direction = np.subtract(side.end, side.start) / side.length
    along = abs(direction @ frame.along) > .5
    widths = [frame.width if along else frame.length]
    neighbour = frames[others[0][0]]
    widths.append(neighbour.width if abs(direction @ neighbour.along) > .5 else neighbour.length)
    if side.length < max(widths) * (1 - 1e-9):
        return "a stiffener whose span is shorter than its spacing"
    plate = panel.cells[0][0]
    continuous = (ends.goes_on(side.end, direction, plate, section.name) and ends.goes_on(side.start, -direction, plate, section.name))
    return PanelStiffener(section.name, bool(along), next(iter(lean)) > 0, side.length, max(widths), continuous)


def _on_its_plate(project, beam, section, thickness) -> bool:
    """Whether the beam's neutral axis lies between the plate's middle and where the profile stands on the plate."""
    _axis, sideways, up = (np.asarray(item, dtype=float) for item in project.beam_section_frame(beam))
    offset = np.asarray(project.beam_offset_vector(beam), dtype=float)
    beside, above = section.centroid_from_attachment()
    side, height = offset @ sideways, offset @ up
    return (-SAME_PLACE <= height <= above + thickness / 2 + SAME_PLACE
            and min(beside, 0.) - SAME_PLACE <= side <= max(beside, 0.) + SAME_PLACE)


def _turned(loads, number, case, along, variation, ends=(1, 1)):
    """Loads with x along (or across) the panel's length: x at both sides, y at both ends, shear, pressure along the normal.

    ``ends``: for x and y, whether the most compressive (1) or the most tensile (-1) end counts for the change that the
    standard has no term for.
    """
    mean = [float(item[number, case]) for item in (loads.along, loads.across, loads.shear, loads.pressure)]
    slopes = loads.slopes[:, :, number, case] if variation else np.zeros((4, 2))
    (x, y), (one, two) = ((0, 1), (0, 1)) if along else ((1, 0), (1, 0))        # quantity, and direction of its slope
    x1, x2 = (mean[x] + sign * slopes[x][two] / 2 + ends[0] * abs(slopes[x][one]) / 2 for sign in (-1, 1))
    y1, y2 = (mean[y] + sign * slopes[y][one] / 2 + ends[1] * abs(slopes[y][two]) / 2 for sign in (-1, 1))
    shear = abs(mean[2]) + np.abs(slopes[2]).sum() / 2
    spread = float(np.abs(slopes[3]).sum() / 2)
    if variation and loads.beyond is not None:
        spread += float(loads.beyond[number, case])
    return x1, x2, y1, y2, float(shear), mean[3], spread


def check_panels(project, found: MeshPanels, frames, loads: PanelLoads, *, material_factor=1.15, variation=True):
    """Results of every panel in every load case: ``results[panel][case]``.

    The linear variation of the stresses over a panel counts, and a panel with too few elements to know it is refused.
    ``variation=False`` uses the mean stresses only, for comparison; that can hide an overloaded panel.  A stiffener that does not go on past both ends is calculated both as
    continuous and as sniped, and the higher use counts.
    """
    cases = loads.along.shape[1]
    now = attributes(project)
    if found.attributes != now or loads.attributes not in (None, now):              # nothing else can be asked of another model
        return tuple(tuple(PanelResult(number, case, None, reasons=(EDITED,)) for case in range(cases)) for number in range(len(found.panels)))
    stiffeners, unclear = panel_stiffeners(project, found, frames)
    results = []
    for number, panel in enumerate(found.panels):
        reasons = (*panel.unclear, *panel.refused, *unclear[number], *loads.reasons[number])
        if not reasons and frames[number] is None:
            reasons = ("a panel that is not a rectangle",)
        strength = None if reasons else specified_yield(project.materials[panel.material], panel.thickness, *(
            part for item in stiffeners[number] for part in _parts(project.beam_sections[item.section])))
        if not reasons and strength is None:
            reasons = ("a material without a known yield stress for this thickness",)
        if not reasons and not _isotropic(project.materials[panel.material]):
            reasons = ("a material that is not isotropic",)
        if reasons:
            results.append(tuple(PanelResult(number, case, None, reasons=tuple(dict.fromkeys(reasons))) for case in range(cases)))
            continue
        try:
            checks = _Checks(project, panel, frames[number], stiffeners[number], material_factor, strength)
        except ValueError as refusal:               # its range of values is ANYbuckling's to say
            results.append(tuple(PanelResult(number, case, None, reasons=(f"ANYbuckling does not take these values: {refusal}",)) for case in range(cases)))
            continue
        own = []
        for case in range(cases):
            why = loads.case_reasons.get((number, case), ())
            if not why and not all(math.isfinite(item[number, case]) for item in (loads.along, loads.across, loads.shear, loads.pressure)):
                why = ("a load case without valid stresses or pressure",)
            if not why and variation and (number in loads.coarse or not np.isfinite(loads.slopes[:, :, number, case]).all()):
                why = (TOO_FEW,)
            if not why and variation and loads.beyond is not None and not math.isfinite(loads.beyond[number, case]):
                why = ("a load case without valid stresses or pressure",)
            try:
                own.append(PanelResult(number, case, None, reasons=why) if why else checks.result(loads, number, case, variation))
            except ValueError as refusal:
                own.append(PanelResult(number, case, None, reasons=(f"ANYbuckling does not take these values: {refusal}",)))
        results.append(tuple(own))
    return tuple(results)


def _parts(section):
    """Thicknesses of web and flange."""
    return (section.flange_width,) if section.profile == "Flatbar" else (section.web_thickness, section.flange_thickness)


class _Checks:
    """ANYbuckling's models of one panel: one per stiffener and end condition, or the plate alone."""

    def __init__(self, project, panel, frame, stiffeners, material_factor, strength):
        from anybuckling import FlatStru
        material = project.materials[panel.material]
        self.refused, self.models, self.notes = [], [], []
        def model(kind, spacing, span):
            made = FlatStru(kind)
            made.set_material(mat_yield=strength / 1e6, emodule=material.elastic_modulus / 1e6,
                              material_factor=material_factor, poisson=material.poisson_ratio)
            made.set_plate_geometry(spacing=spacing * 1e3, thickness=panel.thickness * 1e3, span=span * 1e3)
            return made

        if not stiffeners:
            self.models.append((model("Flat plate, unstiffened", frame.width, frame.length), None, "plate"))
        for item in dict.fromkeys(stiffeners):
            section = project.beam_sections[item.section]
            flat = section.profile == "Flatbar"
            height, web = (section.flange_thickness, section.flange_width) if flat else (section.web_height, section.web_thickness)
            for support in ("Continuous",) if item.continuous else ("Continuous", "Sniped"):
                made = model("Flat plate, stiffened", item.spacing, item.span)
                made.set_stiffener(hw=height * 1e3, tw=web * 1e3, bf=section.flange_width * 1e3, tf=section.flange_thickness * 1e3,
                                   stf_type=STIFFENER_TYPES[section.profile])
                self.models.append((made, item, support))
            if not item.continuous:
                self.notes.append("a stiffener that ends at a support: calculated as continuous and as sniped, the higher counts")
        if any(side.kinds == ("free",) for side in panel.sides):
            self.notes.append(FREE_END)
        if any("girder" in side.roles for side in panel.sides):
            self.notes.append("the girder itself is not checked")

    def _turns(self, varies):
        """The models, each with the most compressive and the most tensile end where the stress changes from end to end."""
        for made, item, support in self.models:
            x, y = (0, 1) if item is None or item.along_length else (1, 0)
            for one in (1, -1) if varies[x][x] else (1,):
                for two in (1, -1) if varies[y][y] else (1,):
                    yield made, item, support, (one, two)

    def result(self, loads, number, case, variation) -> PanelResult:
        use, governs, kept, inputs, notes, betas = -1., "", {}, {}, list(self.notes), {}
        varies = loads.slopes[:, :, number, case] if variation else np.zeros((4, 2))
        for made, item, support, ends in self._turns(varies):
            along = item is None or item.along_length
            x1, x2, y1, y2, shear, push, spread = _turned(loads, number, case, along, variation, ends)
            pressure, front = abs(push) + spread, item is None or item.front
            side = "plate side" if (push >= 0) == front else "stiffener side"
            if spread > abs(push):
                side = "both sides"
            made.set_stresses(pressure=pressure, sigma_x1=x1, sigma_x2=x2, sigma_y1=y1, sigma_y2=y2, tau_xy=shear)
            options = dict(calculation_method=METHOD, pressure_side=side)
            if item is not None:            # no pressure on the next span is the safe side for the buckling length
                options.update(stiffener_support=support, min_lat_press_adj_span=0.)
            made.set_buckling_parameters(**options)
            found = made.get_buckling_results()
            checks = _named(found, support if item is not None else "")
            beta = "no stiffener" if item is None else (found.get("Local buckling") or {}).get("Torsional buckling beta")
            if not beta:
                return PanelResult(number, case, None, reasons=("this ANYbuckling does not say which beta it used",))
            betas[str(beta)] = None
            if item is not None:
                local = checks.pop("limits", None)
                if local and _too_slender(made, local):
                    return PanelResult(number, case, None, reasons=("a stiffener too slender for the formulas (RP-C201 section 9.1)",))
            else:
                checks.pop("limits", None)
            for name, value in checks.items():
                if not value >= 0:          # also NaN
                    return PanelResult(number, case, None, reasons=(f"the check '{name}' gave no valid number",))
                kept[name] = max(value, kept.get(name, 0.))
                if value > use:
                    use, governs = value, name
                    inputs = dict(sigma_x1=x1, sigma_x2=x2, sigma_y1=y1, sigma_y2=y2, tau_xy=shear, pressure=pressure,
                                  pressure_side=side if pressure else "", stiffener=None if item is None else item.section, support=support,
                                  spacing=item.spacing if item else made.Plate.spacing / 1e3, span=item.span if item else made.Plate.span)
        return PanelResult(number, case, use, governs, kept, inputs, (), tuple(dict.fromkeys(notes)), beta="; ".join(betas))


def _named(results, support):
    """All usage factors of one ANYbuckling result, with a name; those of its separate checks too."""
    checks = {f"{part}: {name}": float(value) for part in (("Plate", "Stiffener") if support else ("Plate",))
              for name, value in results[part].items()}
    local = results.get("Local buckling") or {}
    if "Sniped end plate yield" in local:
        checks["Plate: yield where the stiffener ends"] = float(local["Sniped end plate yield"])
    checks["limits"] = local.get("Stiffener")
    return checks


def _too_slender(made, limits):
    height, outstand = (float(value) for value in limits)
    stiffener = made.Stiffeners
    kind = stiffener.get_stiffener_type()
    flange = 0. if kind == "FB" else stiffener.b - stiffener.tw / 2 if kind in ("L", "L-bulb") else (stiffener.b - stiffener.tw) / 2
    return bool(height and stiffener.hw > height * (1 + 1e-9)) or bool(outstand and flange > outstand * (1 + 1e-9))
