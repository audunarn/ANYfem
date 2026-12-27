"""Plate edges, and where other plates and beams meet the inside of a plate.

Display only: nothing here changes a project, declares a joint or judges a
connection.  "Inside" is decided per plate face:

* a line is internal to a face when it is not on that face's own boundary;
* a boundary shared by three or more faces is internal too, because a plate
  that was split along a joint still has that joint in its middle;
* a corner or a seam between two plates is outline, never an intersection;
* a beam on a seam between two plates is internal unless the plates form a corner.

Three sources use that one rule: shared geometry edges (instant), ANYgeometry's
read-only intersection plan (complete, possibly slow) and a finished mesh.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace

import numpy as np

__all__ = ["IntersectionSet", "geometry_intersections", "mesh_intersections", "topology_intersections"]

CURVE_SAMPLES = 33
#: Two plate normals further apart than this (cosine of 20 degrees) form a corner.
CORNER_COSINE = 0.94


def _no_points():
    return np.empty((0, 3))


@dataclass(frozen=True)
class IntersectionSet:
    """Display lines; ``complete`` is False whenever some may be missing, and ``note`` says why.

    ``plate_edges`` are the plate boundaries that are not themselves a joint of three or more plates;
    ``edge_ids`` names their geometry edges, and is empty for a mesh.  ``edge_seams`` holds the two
    faces of an edge where one surface simply continues, and None for every other edge.
    ``points`` are beams that end in or pass through a plate, ``plate_points`` plates that only touch.
    The four ``approximate_`` fields are the same for crossings with a warped or NURBS plate that are calculated for display
    only; such a line is in no other field, and the view draws it dashed, a point as a cross.
    ``unknown_edges`` outline the plates of which some crossings could not be calculated.
    ``panels`` is the same plan for the Panels view (:class:`anyfem.presentation.panels.PanelView`), None without a plan.
    ``refusal`` is the reason alone when there are only shared edges because the crossings could not be calculated.
    """

    plate_lines: tuple = ()
    beam_lines: tuple = ()
    points: np.ndarray = field(default_factory=_no_points)
    plate_points: np.ndarray = field(default_factory=_no_points)
    complete: bool = True
    note: str = ""
    plate_edges: tuple = ()
    edge_ids: tuple = ()
    edge_seams: tuple = ()
    unknown_edges: tuple = ()
    panels: object = None
    refusal: str = ""
    approximate_plate_lines: tuple = ()
    approximate_beam_lines: tuple = ()
    approximate_points: np.ndarray = field(default_factory=_no_points)
    approximate_plate_points: np.ndarray = field(default_factory=_no_points)


def _face_edges(geometry):
    return {face_id: {use.edge for loop in (face.loop, *face.holes) for use in loop}
            for face_id, face in geometry.faces.items()}


def _beam_edges(project):
    return {int(edge) for edge in project.edge_sections} | {
        use.edge_id for use in project.geometry.member_edge_uses.values()}


def _flat_normal(geometry, face_id):
    """Unit normal of a flat face, or None for a curved or undecided one."""
    from anygeometry import Plane, Straight
    face = geometry.faces[face_id]
    if isinstance(face.surface, Plane):
        normal, ring = np.asarray(face.surface.normal, dtype=float), None
    else:
        edges = [geometry.edges[use.edge] for use in face.loop]
        if not all(isinstance(edge.curve, Straight) for edge in edges):
            return None
        ring = np.array([geometry.vertex_position(edge.start if use.forward else edge.end)
                         for use, edge in zip(face.loop, edges)], dtype=float)
        ring = ring - ring.mean(axis=0)
        normal = np.cross(ring, np.roll(ring, -1, axis=0)).sum(axis=0)
    length = float(np.linalg.norm(normal))
    if not length:
        return None
    normal = normal / length
    if ring is not None and np.max(np.abs(ring @ normal)) > 1e-6 * np.max(np.linalg.norm(ring, axis=1)):
        return None
    return normal


def _warped(geometry, face_id):
    """Whether it is a four-point plate that is not flat."""
    from anygeometry import CoonsSurface, Straight
    face = geometry.faces[face_id]
    return (len(face.loop) == 4 and (face.surface is None or isinstance(face.surface, CoonsSurface))
            and all(isinstance(geometry.edges[use.edge].curve, Straight) for use in face.loop) and _flat_normal(geometry, face_id) is None)


def _is_corner(geometry, first, second):
    """True only for two flat plates at an angle; an undecided pair is drawn, not hidden."""
    normals = [_flat_normal(geometry, face) for face in (first, second)]
    return all(normal is not None for normal in normals) and abs(float(normals[0] @ normals[1])) < CORNER_COSINE


def _continues(geometry, first, second):
    """True when two plates are pieces of one surface; an undecided pair is a real edge."""
    from anygeometry import Cone, Cylinder
    normals = [_flat_normal(geometry, face) for face in (first, second)]
    if all(normal is not None for normal in normals):
        return abs(float(normals[0] @ normals[1])) >= CORNER_COSINE
    one, two = (geometry.faces[face].surface for face in (first, second))
    if type(one) is not type(two) or not isinstance(one, (Cylinder, Cone)):
        return False
    shape = [(surface.radius, 0.) if isinstance(surface, Cylinder) else
             (0., (surface.radius_end - surface.radius_start) / surface.height) for surface in (one, two)]
    return abs(float(one.axis @ two.axis)) > 1 - 1e-9 and bool(np.allclose(np.abs(shape[0]), np.abs(shape[1])))


def _internal_beam(geometry, faces):
    faces = sorted(set(faces))
    return len(faces) > 2 or (len(faces) == 2 and not _is_corner(geometry, *faces))


def _sample(curve):
    from anygeometry import Straight
    from anygeometry.arrangement_geometry import LinePath
    count = 2 if isinstance(curve, (Straight, LinePath)) else CURVE_SAMPLES
    return np.asarray(curve.evaluate(np.linspace(0., 1., count)), dtype=float).reshape(-1, 3)


class _Lines:
    """Lines once each: both plates of a joint report it, possibly reversed.  A line that is also found exactly is exact."""

    def __init__(self):
        self._items, self._approximate = {}, {}

    def add(self, points, approximate=False):
        rounded = np.round(points, 7) + 0.
        ends = sorted((tuple(rounded[0]), tuple(rounded[-1])))
        middle = tuple(np.round(points[len(points) // 2], 5) + 0.) if len(points) > 2 else ()
        (self._approximate if approximate else self._items).setdefault((*ends, middle), points)

    def result(self):
        return tuple(self._items.values())

    def approximate(self):
        return tuple(points for key, points in self._approximate.items() if key not in self._items)


GAP = .6                            # the part of a dash and its gap that is left out
DASHES_LIMIT = 2500                 # of all lines of one type together, as each dash is a line of the viewer; but at least two of each line


def scene_size(lines):
    """The diagonal of the box around the lines."""
    return float(np.linalg.norm(np.ptp(np.vstack(lines), axis=0))) if lines else 0.


def dashed(lines, size):
    """The lines in dashes, one per 1/12 of ``size`` but at least two of each line, which starts and ends with one; a closed line
    starts and ends in a gap.

    The gaps are longer than the dashes: the viewer draws the ends of a thick line half its thickness longer.
    """
    lines = [np.asarray(line, dtype=float) for line in lines]
    along = [np.concatenate(((0.,), np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1)))) for line in lines]
    wanted = np.array([max(2., np.round(at[-1] / size * 12 + GAP)) if size > 0 and at[-1] > 0 else 2. for at in along])
    if wanted.sum() > DASHES_LIMIT:
        wanted = np.maximum(2., np.floor(wanted * (DASHES_LIMIT / wanted.sum())))
    result = []
    for line, at, count in zip(lines, along, wanted.astype(int)):
        closed = at[-1] > 0 and np.linalg.norm(line[-1] - line[0]) <= 1e-6 * at[-1]
        step = at[-1] / (count if closed else count - GAP)
        starts = (np.arange(count) + closed * GAP / 2) * step
        for start, end in zip(starts, (*(starts[:-1] + (1 - GAP) * step), at[-1] - closed * step * GAP / 2)):
            inside = line[(at > start) & (at < end)]
            ends = [[np.interp(place, at, line[:, axis]) for axis in range(3)] for place in (start, end)]
            result.append(np.vstack((ends[:1], inside, ends[1:])))
    return result


def short_middles(lines, size):
    """The middles of lines so short that the dashes of a thick line run together on the screen; a cross marks them as well."""
    lines = [np.asarray(line, dtype=float) for line in lines]
    return np.array([line[len(line) // 2] if len(line) > 2 else line.mean(axis=0) for line in lines
                     if np.linalg.norm(np.diff(line, axis=0), axis=1).sum() < size / 20]).reshape(-1, 3)


def crosses(points, size):
    """Three short lines through each point, not along the axes, which plates and beams often follow."""
    arms = size / 80 * np.array(((1., 1., 1.), (1., -1., 1.), (1., 1., -1.))) / np.sqrt(3.)
    return [np.array((point - arm, point + arm)) for point in points for arm in arms]


def topology_intersections(project) -> IntersectionSet:
    """Plate edges and joints that are shared edges.  Never complete: crossings without an edge are missing."""
    from anygeometry import Straight
    geometry = project.geometry

    def key(edge_id):
        # Straight edges between the same two points coincide even when each plate has its own.
        edge = geometry.edges[edge_id]
        return ((min(edge.start, edge.end), max(edge.start, edge.end))
                if isinstance(edge.curve, Straight) else edge_id)

    owners, drawn = defaultdict(set), {}
    for face_id, edges in _face_edges(geometry).items():
        for edge in edges:
            owners[key(edge)].add(face_id)
            drawn.setdefault(key(edge), edge)
    beams = {key(edge) for edge in _beam_edges(project) if edge in geometry.edges}
    plates, traces, outline = _Lines(), _Lines(), {}
    for shared, faces in owners.items():
        joint, trace = len(faces) > 2, shared in beams and _internal_beam(geometry, faces)
        edge = drawn[shared]
        count = 2 if isinstance(geometry.edges[edge].curve, Straight) else CURVE_SAMPLES
        points = np.asarray(geometry.sample_edge(edge, np.linspace(0., 1., count)), dtype=float)
        if joint:
            plates.add(points)
        else:
            outline[edge] = points, tuple(sorted(faces)) if len(faces) == 2 and _continues(geometry, *faces) else None
        if trace:
            traces.add(points)
    return IntersectionSet(plates.result(), traces.result(), complete=False, note="Only shared edges are shown",
                           plate_edges=tuple(points for points, _seam in outline.values()), edge_ids=tuple(outline),
                           edge_seams=tuple(seam for _points, seam in outline.values()))


def geometry_intersections(project, handover=None) -> IntersectionSet:
    """Every internal intersection of the authored geometry, from ANYgeometry's plan.

    The plan is made on a private copy and never applied.  A model without a plan gives the crossings that
    ANYgeometry can find (``survey_intersections``), marked incomplete, with the plates it could not calculate.
    ``handover`` (:class:`anyfem.plan_handover.PlanHandover`) keeps the steps from one calculation to the next.
    """
    from anygeometry import ConnectionIntent, GeometryError, IntersectionBatchPolicy
    from ..plan_handover import PlanHandover, PlanRequest

    if handover is None:
        handover = PlanHandover(PlanRequest(""))
    geometry = project.geometry.clone(include_features=True, preserve_identity=True)
    owned = {use.edge_id for use in geometry.member_edge_uses.values()}
    for edge in sorted(set(map(int, project.edge_sections)) - owned):
        geometry.add_member((edge,))
    operands = [geometry.handle("face", face) for face in sorted(geometry.faces)]
    operands += [geometry.handle("member", member) for member in sorted(geometry.members)]
    if not geometry.faces:
        return IntersectionSet()
    policy, curved = IntersectionBatchPolicy(ConnectionIntent.CONNECT), _has_nurbs_face(geometry)
    if curved:
        found = handover.survey(geometry, operands, policy)
        if found is not None:
            return _with_refusals(geometry, _from_plan(project, geometry, found, topology_intersections(project)), found)
    try:
        plan = handover.plan(geometry, operands, policy)
    except GeometryError as error:
        shared, plan = topology_intersections(project), handover.survey(geometry, operands, policy)
        if plan is None:
            return replace(shared, refusal=str(error),
                           note=f"Only shared edges are shown. The other crossings could not be calculated: {error}")
        # Without a refused crossing the reason concerns meshing only, such as a warped plate that nothing meets.
        found = _from_plan(project, geometry, plan, shared)
        return _with_refusals(geometry, found, plan)
    found = _from_plan(project, geometry, plan, topology_intersections(project))
    if curved:                                  # a planning mode without the survey
        found = replace(found, complete=False, note=". ".join(filter(None, (
            "Crossings with NURBS plates may be missing", found.note))))
    return found


def _has_nurbs_face(geometry):
    """A plan says nothing about a crossing with a NURBS face: it has the curve in another form, or it does not know that
    it missed one.  The survey names what it cannot calculate."""
    from anygeometry.nurbs import NurbsSurface
    return any(isinstance(face.surface, NurbsSurface) for face in geometry.faces.values())


REFUSALS_NAMED = 3


def _with_refusals(geometry, found, survey):
    """Say which crossings are unknown or only approximate, if any, and outline the plates of the unknown ones."""
    refused, approximate = survey.refused, getattr(survey, "approximate", ())
    if not refused and not approximate:
        return found

    def name(kind, number):
        if kind == "face":
            return f"face {number}"
        edges = sorted({use.edge_id for use in geometry.member_edge_uses.values() if use.member_id == number})
        return "beam on edge " + ", ".join(map(str, edges))         # the member itself may be of this copy only

    def pair(item):
        return " with ".join(name(*operand) for operand in item.operands)

    def some(lines):
        more = len(lines) - REFUSALS_NAMED
        return "; ".join(lines[:REFUSALS_NAMED]) + (f"; and {more} more" if more > 0 else "")

    notes = []
    if refused:
        notes.append("Crossings not calculated: " + some([pair(item) + (
            " (they overlap in one plane)" if "positive-area overlap" in item.reason else f" ({item.reason})") for item in refused]))
    if approximate:
        notes.append("Crossings that are approximate, and may be incomplete: " + some(list(map(pair, approximate))))
    faces = {number for item in refused for kind, number in item.operands if kind == "face"}
    edges = {use.edge: None for face in sorted(faces) for loop in (geometry.faces[face].loop, *geometry.faces[face].holes)
             for use in loop}
    return replace(found, complete=False, note=". ".join(filter(None, (*notes, found.note))), unknown_edges=tuple(
        np.asarray(geometry.sample_edge(edge, np.linspace(0., 1., CURVE_SAMPLES)), dtype=float) for edge in edges))


def _from_plan(project, geometry, plan, shared):
    from .panels import prepare_panel_view
    # The plan does not repeat a beam that already uses a plate's own edge, so shared edges come first.
    boundary = _face_edges(geometry)
    plates, traces = _Lines(), _Lines()
    near, refused = ({frozenset(item.operands) for item in getattr(plan, name, ())} for name in ("approximate", "refused"))
    loose, unproved = getattr(plan, "loose", ()), near | refused

    def approximate(pairs, face, kind, others):
        """Whether the plate meets all of these approximately only; one exact crossing makes the place exact."""
        return bool(others) and all(frozenset((("face", face), (kind, other))) in pairs for other in others)

    for points in shared.plate_lines:
        plates.add(points)
    for points in shared.beam_lines:
        traces.add(points)
    on_path = defaultdict(list)
    for display, (face_id, paths) in (*((False, (item.face_id, item.paths)) for item in plan.arrangements), *((True, item) for item in loose)):
        own = boundary[face_id]
        for path in paths:
            faces = set(path.owners)
            if path.decomposition and not path.member_ids and not faces - {face_id}:
                continue                # a helper cut of the planner, not a joint
            points = _sample(path.curve)
            # An arrangement is exact, and so is a side of a warped plate on a flat one.  A pair that the survey gave up on keeps the
            # approximate lines found until then; an exact calculation that is refused leaves none.
            rough = display and path.source_edge is None and approximate(unproved, face_id, "face", faces - {face_id})
            if not rough:                   # a dash does not show where a beam meets the plate
                on_path[face_id] += [points[0], points[-1]]
            inside = path.source_edge not in own
            if len(faces) > 2 or (inside and faces - {face_id}):
                plates.add(points, rough)
            if path.member_ids and (inside or _internal_beam(geometry, faces)):
                traces.add(points, rough)
    beam_points, plate_points, near_beam_points, near_plate_points = {}, {}, {}, {}
    contacts = [(contact, (contact.face_id,), near_beam_points if approximate(
        unproved if contact.face_id is not None and _warped(geometry, contact.face_id) else near, contact.face_id, "member",
        {member for member, _at in contact.member_parameters}) else beam_points) for contact in plan.contacts]
    contacts += [(contact, contact.face_ids, near_plate_points if approximate(
        near, contact.face_ids[0], "face", contact.face_ids[1:]) else plate_points) for contact in plan.face_contacts]
    for contact, face_ids, found in contacts:
        # A beam-to-beam contact has no face; one on a drawn line or on the outline ends a path there.
        position = np.asarray(contact.position, dtype=float)
        limit = max(1e-7, 10 * contact.world_tolerance)
        for face in face_ids:
            if face is None:
                continue
            ends = on_path.get(face)
            if ends and np.min(np.linalg.norm(np.asarray(ends) - position, axis=1)) <= limit:
                continue
            found.setdefault(tuple(np.round(position, 7) + 0.), position)
    special = sum(len(getattr(plan, name, ())) for name in (
        "interior_contacts", "cone_interior_contacts", "coincident_contacts", "skew_contacts"))
    note = f"{special} curved contact(s) may not be drawn" if special else ""

    def positions(found):                       # a cross also where a dot is: the beam meets another plate there
        return np.array(list(found.values()), dtype=float).reshape(-1, 3)
    return IntersectionSet(plates.result(), traces.result(), positions(beam_points), positions(plate_points),
                           approximate_plate_lines=plates.approximate(), approximate_beam_lines=traces.approximate(),
                           approximate_points=positions(near_beam_points),
                           approximate_plate_points=positions(near_plate_points), complete=not special, note=note,
                           plate_edges=shared.plate_edges, edge_ids=shared.edge_ids, edge_seams=shared.edge_seams,
                           panels=prepare_panel_view(project, geometry, plan))


def mesh_intersections(mesh) -> IntersectionSet:
    """Plate edges and internal intersections as connected in a finished mesh."""
    shells = {**mesh.quads, **mesh.tris}
    if not shells:
        return IntersectionSet()
    corners = [mesh.corners_of(element) for element in shells]
    # Quadratic elements list one mid-side node per side after the corners; -1 stands for none.
    sides = [nodes[len(item):2 * len(item)] or (-1,) * len(item) for nodes, item in zip(shells.values(), corners)]
    rows, pairs, middles, normals = [], [], [], np.empty((len(corners), 3))
    for size in (3, 4):
        index = np.array([i for i, item in enumerate(corners) if len(item) == size], dtype=np.int64)
        if not len(index):
            continue
        nodes = np.array([corners[i] for i in index], dtype=np.int64)
        middle = np.array([sides[i] for i in index], dtype=np.int64)
        xyz = np.array([[mesh.nodes[node] for node in item] for item in nodes.tolist()], dtype=float)
        normal = np.cross(xyz[:, 2] - xyz[:, 0], xyz[:, -1] - xyz[:, 1])
        normals[index] = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-300)
        for k in range(size):
            pairs.append(np.sort(nodes[:, [k, (k + 1) % size]], axis=1))
            middles.append(middle[:, k])
            rows.append(index)
    pairs, middles, rows = (np.concatenate(item) for item in (pairs, middles, rows))
    edges, inverse, counts = np.unique(pairs, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(inverse.reshape(-1), kind="stable")
    first = np.concatenate(([0], np.cumsum(counts)[:-1]))
    middles = middles[order[first]]
    one, two = rows[order[first]], rows[order[first + counts - 1]]
    corner = (counts == 2) & (np.abs(np.einsum("ij,ij->i", normals[one], normals[two])) < CORNER_COSINE)
    joint, field_edge = counts > 2, (counts == 2) & ~corner
    face_of = {element: face for face, elements in mesh.elements_of_face.items() for element in elements}
    face = np.array([face_of.get(element, -1) for element in shells], dtype=np.int64)
    outline = (counts == 1) | corner | (field_edge & (face[one] != face[two]))
    seams = tuple(tuple(pair) if smooth else None for pair, smooth in zip(
        np.stack((face[one], face[two]), axis=1)[outline].tolist(), field_edge[outline].tolist()))

    def line(nodes):
        return np.array([mesh.nodes[node] for node in nodes], dtype=float)

    plates, plate_edges = (tuple(line([start, middle, end] if middle >= 0 else [start, end])
                                 for (start, end), middle in zip(edges[kind].tolist(), middles[kind].tolist()))
                           for kind in (joint, outline))
    inside = {tuple(edge) for edge in edges[joint | field_edge].tolist()}
    covered = {*edges[~field_edge].reshape(-1).tolist(), *middles[~field_edge].tolist()}   # joints, corners, free edges
    # An eccentric or tied beam stands off the plate: follow its couplings back to the plate.
    plate_node, tied_at = {}, {}
    for coupling in mesh.couplings.values():
        if coupling.is_node_to_node:
            plate_node[int(coupling.beam_node)] = coupling.plate_node
        else:
            tied_at[int(coupling.beam_node)] = np.asarray(coupling.weights) @ line(coupling.plate_nodes)
    shell_nodes = {*edges.reshape(-1).tolist(), *middles.tolist()} - {-1}
    traces, tied_lines, ends, tied_ends = {}, [], set(), set()
    for nodes in mesh.beams.values():
        nodes = [plate_node.get(int(node), int(node)) for node in nodes]
        first_end, last_end = nodes[0], nodes[-1]
        ends.update((first_end, last_end))
        key = (min(first_end, last_end), max(first_end, last_end))
        if key in inside:
            middle = [node for node in nodes[1:-1] if node in shell_nodes]
            traces.setdefault(key, line([first_end, *middle, last_end]))
        elif all(node in tied_at or node in shell_nodes for node in key) and any(node in tied_at for node in key):
            tied_lines.append(np.array([tied_at.get(node, mesh.nodes[node]) for node in (first_end, last_end)]))
            covered.update(key)
    covered.update(node for key in traces for node in key)
    points = [mesh.nodes[node] for node in sorted((ends & shell_nodes) - covered)]
    points += [tied_at[node] for node in sorted((ends & set(tied_at)) - covered)]
    tied = int(mesh.automatic_shell_connections)
    notes = [f"{tied} tied plate joint(s) are not drawn"] if tied else []
    if np.any(field_edge & (face[one] < 0) & (face[two] < 0)):
        notes.append("Plate seams in one plane are unknown: the mesh does not name the plates")
    note = ". ".join(notes)
    return IntersectionSet(plates, (*traces.values(), *tied_lines), np.array(points, dtype=float).reshape(-1, 3),
                           complete=not tied, note=note, plate_edges=plate_edges, edge_seams=seams)


def shared_intersections(project, handover) -> IntersectionSet | None:
    """The same lines from the plan a mesh job makes or already made; None when the two may differ.

    A mesh leaves out members without a beam section, and some models are planned on another route.
    """
    import anygeometry
    from .._batch_prepare import make_policy
    from ..structural_preparation import batch_operands, seam_policy_of
    geometry = project.geometry
    owned = {use.edge_id for use in geometry.member_edge_uses.values()}
    seam_policy = seam_policy_of(project.native_mesh_settings)
    if (not geometry.faces or seam_policy is not None or not owned >= set(project.edge_sections)
            or project.mesh_members() != set(geometry.members) or _has_nurbs_face(geometry)):
        return None
    policy = make_policy(None, seam_policy)
    try:
        working = project.extract_mesh_closure(**handover.closure_options).working_model
        operands = batch_operands(working, tuple(sorted(working.members)))
        # Sheets are planned plate by plate, so both ways of asking agree unless one takes a special route.
        parts = [working.handle(kind, i) for kind, ids in (("face", working.faces), ("member", working.members)) for i in sorted(ids)]
        if not all(handover.transferable(working, asked, policy) for asked in (operands, parts)):
            return None
        plan = handover.adopt(working, operands, policy)
        if plan is None:
            plan = handover.plan(working, operands, policy)
            handover.record(plan)
    except anygeometry.GeometryError:
        return None                             # the authored model gives the refusal its own numbers
    return _from_plan(project, working, plan, topology_intersections(project))


@dataclass(frozen=True)
class SharedIntersections:
    lines: IntersectionSet
    plan: object = None                         # a PlanPacket made on the way, for the next mesh

    def without_cache(self):
        """For :mod:`anyfem.job_process`, when the complete result cannot be sent."""
        return SharedIntersections(self.lines)


def intersect_snapshot_project(*, project, plan_request=None, progress=None, cancellation_token=None):
    """Importable entry point for the application worker process."""
    if progress is not None:
        progress("Calculating internal intersections")
    if plan_request is None:
        return geometry_intersections(project)
    from ..plan_handover import PlanHandover
    handover = PlanHandover(plan_request, send=progress)
    lines = shared_intersections(project, handover)
    if lines is None:
        lines = geometry_intersections(project, handover)
    return SharedIntersections(lines, handover.produced)


def _prepare_worker():
    """What a worker that waits for its model can do already: load the planner, and read what a store is bound to."""
    import anygeometry
    from . import panels                                             # noqa: F401
    from .. import _batch_prepare, structural_preparation            # noqa: F401
    geometry = anygeometry.GeometryModel()
    for ring in (((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)), ((.5, 0, -1), (.5, 1, -1), (.5, 1, 1), (.5, 0, 1))):
        geometry.add_plate(geometry.add_points(ring))
    store = anygeometry.IntersectionReuse()
    anygeometry.plan_intersections(geometry, [geometry.handle("face", face) for face in geometry.faces],
                                   policy=anygeometry.ConnectionIntent.CONNECT, reuse=store)
    anygeometry.IntersectionReuse.from_bytes(store.to_bytes())


intersect_snapshot_project.prepare_worker = _prepare_worker
