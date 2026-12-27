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

from .panel_mesh import MeshPanels, element_corners, polygon_measures

__all__ = ["MembraneOperator", "PanelFrame", "PanelLoads", "PanelResult", "PanelStiffener", "check_panels", "combined", "panel_frames",
           "panel_loads", "panel_stiffeners"]

METHOD = "DNV-RP-C201 - prescriptive"
TOO_FEW = ("too few elements to know how the stress varies over the panel: the mesh needs at least two rows each way, "
           "which the mesh setting \"mesh for buckling\" gives")
C208_LIMITS = (.016, .04, .063, .1)      # thickness classes of the steel table [m]
EDITION = "DNV-RP-C201, 2010 edition (ANYbuckling)"
STIFFENER_TYPES = {"T-bar": "T", "Angle": "L", "L-bulb": "L-bulb", "Flatbar": "FB"}
UPRIGHT = math.cos(math.radians(5.))        # of a web on its plate
SAME_PLACE = 1e-6                           # m, for the ends of two beams
CONSTANT_STRAIN = 1e-6                      # relative error allowed in an element's response to a constant strain
FREE_END = "a free end of the panel: calculated as held there, which is not safe where the structure really ends"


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
    reasons: tuple[tuple[str, ...], ...]    # per panel: what is not known about its loads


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
        model = built.fe_model
        self.reasons, rows, self.panel, self.element = {}, [], [], []
        area, place, thickness, normal = [], [], [], []
        for number, (frame, elements, wrong) in enumerate(zip(frames, found.elements, found.reasons)):
            if frame is None or wrong:
                continue
            made = [self._element(model, built.mesh, frame, element) for element in elements]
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
        wide = max((len(dofs) for _work, dofs in rows), default=0)
        self._work, self._dofs = np.zeros((len(rows), 3, wide)), np.zeros((len(rows), wide), dtype=int)
        for row, (work, dofs) in enumerate(rows):
            self._work[row, :, :len(dofs)], self._dofs[row, :len(dofs)] = work, dofs

    @staticmethod
    def _element(model, mesh, frame, element):
        shell = model.mesh.elements.get(element)
        if shell is None:
            return "an element that the solver does not have"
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
        found[:, column] = [float(loads.get(element, 0.)) for element in operator.element.tolist()]
    return found * operator.normal[:, None]


def _other_loads(found, frames, solver_cases, mesh):
    """Panels with a force across the plate that is no pressure: panel -> reason."""
    reasons = {}
    for case in solver_cases:
        if getattr(case, "element_loads", None):
            return {number: "a load on elements that is not a pressure" for number in range(len(found.panels))}
        loaded = {node: np.asarray(load, dtype=float)[:3] for node, load in case.nodal_loads.items() if np.any(np.asarray(load)[:3])}
        if not loaded:
            continue
        for number, (frame, elements) in enumerate(zip(frames, found.elements)):
            if frame is None or number in reasons:
                continue
            nodes = {node for element in elements for node in (mesh.quads.get(element) or mesh.tris[element])}
            inside = [node for node in nodes if _inside(frame, mesh.nodes[node])]
            # Without a node inside, a force on the plate shows on its outline only.
            if any(abs(loaded[node] @ frame.normal) > 0 for node in (inside or nodes) if node in loaded):
                reasons[number] = "a force across the plate that is not a pressure"
    return reasons


def _inside(frame, point):
    offset = np.subtract(point, frame.origin)
    return 1e-9 < offset @ frame.along < frame.length - 1e-9 and 1e-9 < offset @ frame.across < frame.width - 1e-9


def panel_loads(operator: MembraneOperator, found: MeshPanels, frames, displacements, solver_cases, mesh) -> PanelLoads:
    """Stresses and pressure of each panel in each load case (columns of ``displacements``, one solver case for each)."""
    count, cases = len(found.panels), len(solver_cases)
    stress = -operator.forces(displacements) / operator.thickness[None, :, None] / 1e6
    values = np.concatenate([stress, _pressures(operator, solver_cases)[None] / 1e6])
    total = np.bincount(operator.panel, operator.area, count)
    mean, slopes = np.full((4, count, cases), np.nan), np.full((4, 2, count, cases), np.nan)
    for kind in range(4):
        for case in range(cases):
            mean[kind, :, case] = np.divide(np.bincount(operator.panel, operator.area * values[kind, :, case], count), total,
                                            out=np.full(count, np.nan), where=total > 0)
    order = np.argsort(operator.panel, kind="stable")
    bounds = np.searchsorted(operator.panel[order], np.arange(count + 1))
    for number, frame in enumerate(frames):
        own = order[bounds[number]:bounds[number + 1]]
        if frame is None or not len(own):
            continue
        place = operator.place[own] / (frame.length, frame.width) - .5
        if np.linalg.matrix_rank(np.column_stack([np.ones(len(own)), place]), tol=1e-6) < 3:
            continue                        # one row of elements does not show how the stress varies across it
        root = np.sqrt(operator.area[own])
        matrix = np.linalg.pinv(np.column_stack([np.ones(len(own)), place]) * root[:, None])
        slopes[:, :, number] = np.einsum("ie,ke,kec->kic", matrix[1:], np.broadcast_to(root, (4, len(own))), values[:, own])
    others = _other_loads(found, frames, solver_cases, mesh)
    reasons = tuple(tuple(filter(None, (found.reasons[number], operator.reasons.get(number), others.get(number))))
                    for number in range(count))
    return PanelLoads(*mean, slopes, reasons)


def combined(loads: PanelLoads, factors) -> PanelLoads:
    """Load combinations of linear results: ``factors[combination][case]``.  No new solution is needed."""
    factors = np.atleast_2d(np.asarray(factors, dtype=float)).T
    return PanelLoads(loads.along @ factors, loads.across @ factors, loads.shear @ factors, loads.pressure @ factors,
                      loads.slopes @ factors, loads.reasons)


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
    lean = {round(float(np.asarray(project.beam_section_frame(beam)[2]) @ frame.normal), 9) for beam in side.beams}
    if len(lean) != 1 or abs(next(iter(lean))) < UPRIGHT:
        return "a stiffener that does not stand upright on its plate"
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


def _turned(loads, number, case, along, variation):
    """Loads with x along (or across) the panel's length: x at both sides, y at both ends, shear, pressure along the normal."""
    mean = [float(item[number, case]) for item in (loads.along, loads.across, loads.shear, loads.pressure)]
    slopes = loads.slopes[:, :, number, case] if variation else np.zeros((4, 2))
    (x, y), (one, two) = ((0, 1), (0, 1)) if along else ((1, 0), (1, 0))        # quantity, and direction of its slope
    # The most compressive end counts for the change that the standard has no term for.
    x1, x2 = (mean[x] + sign * slopes[x][two] / 2 + abs(slopes[x][one]) / 2 for sign in (-1, 1))
    y1, y2 = (mean[y] + sign * slopes[y][one] / 2 + abs(slopes[y][two]) / 2 for sign in (-1, 1))
    shear = abs(mean[2]) + np.abs(slopes[2]).sum() / 2
    spread = float(np.abs(slopes[3]).sum() / 2)
    return x1, x2, y1, y2, float(shear), mean[3], spread


def check_panels(project, found: MeshPanels, frames, loads: PanelLoads, *, material_factor=1.15, variation=True):
    """Results of every panel in every load case: ``results[panel][case]``.

    The linear variation of the stresses over a panel counts, and a panel with too few elements to know it is refused.
    ``variation=False`` uses the mean stresses only, for comparison; that can hide an overloaded panel.  A stiffener that does not go on past both ends is calculated both as
    continuous and as sniped, and the higher use counts.
    """
    stiffeners, unclear = panel_stiffeners(project, found, frames)
    cases = loads.along.shape[1]
    results = []
    for number, panel in enumerate(found.panels):
        reasons = (*panel.unclear, *panel.refused, *unclear[number], *loads.reasons[number])
        if not reasons and frames[number] is None:
            reasons = ("a panel that is not a rectangle",)
        strength = None if reasons else specified_yield(project.materials[panel.material], panel.thickness, *(
            part for item in stiffeners[number] for part in _parts(project.beam_sections[item.section])))
        if not reasons and strength is None:
            reasons = ("a material without a known yield stress for this thickness",)
        if not reasons and variation and np.isnan(loads.slopes[:, :, number]).any():
            reasons = (TOO_FEW,)
        if reasons:
            results.append(tuple(PanelResult(number, case, None, reasons=tuple(dict.fromkeys(reasons))) for case in range(cases)))
            continue
        checks = _Checks(project, panel, frames[number], stiffeners[number], material_factor, strength)
        results.append(tuple(checks.result(loads, number, case, variation) for case in range(cases)))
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

    def result(self, loads, number, case, variation) -> PanelResult:
        use, governs, kept, inputs, notes, betas = -1., "", {}, {}, list(self.notes), {}
        for made, item, support in self.models:
            along = item is None or item.along_length
            x1, x2, y1, y2, shear, push, spread = _turned(loads, number, case, along, variation)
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
