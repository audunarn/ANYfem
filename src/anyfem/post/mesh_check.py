"""Is the mesh fine enough for the local bending stress of plates under pressure?

A plate between supporting lines bends locally under pressure, with the largest
stress at those lines.  Stress is recovered inside the elements, so with few
elements between the lines that peak is missed and the reported stress is too low,
while displacements can already be good.  This module only finds such places; it
changes no number.

The limits were measured on 2026-12-28 with flat plates clamped at all edges, side
ratio 1 to 4 and thickness 6 to 25 mm: with ``NEEDED`` elements across, the largest
reported von Mises stress was at most about 20 % below the converged one.  That is across
the shorter span.  Along the longer one ``LEAST`` elements gave 73 to 168 % of the converged
stress (measured 2026-12-30, side ratio 1 to 3), and one element 0 to 13 %.  On a square plate enough
one way keeps the largest stress, but the stress at the sides across the coarser way is too low.

It speaks only for flat, regular plating between stiffeners and other plates, and is
silent everywhere else.  From every cell (a quadrilateral, or two triangles sharing
their one longest edge) it walks both ways in both directions, to a line that carries the
plate: a beam along the cell sides, fastened at least at every fourth one, or a junction
where at least three plates meet, two of them 30 degrees or more apart.
Supports and folds between two plates do not count as such lines.

A walk is given up at the edge of the plating, a fold, a warped, strongly skewed or
curved cell, a cell a beam crosses other than along its sides, an unpaired triangle, a
cell with a quiet node (:func:`quiet_nodes`) or of a curved face, and where the walking direction bends.
The shorter of the two spans decides, and of two spans about as long (``_EQUAL``) the one with
fewer of the elements it needs; if a direction that was given up could be the shorter one, nothing
is claimed.  But either span needs its ``LEAST``, whatever the other one is.  Elements are
counted; how their size varies along the way is not looked at.

A beam that does not follow the cell sides holds the plating only where it is fastened
to it; near one that lies along the plating nothing is said.

Only the ordinary linear static solves of one or several load cases use this, after they
are done, from the finished model and the element pressures of its load cases as they are
then (:func:`coarse_mesh_warning`).  Streamed and prepared solves, inertia relief, buckling,
nonlinear solves and imported decks do not, and pressure that enters as nodal forces (wave-following and
prescribed OrcaWave pressure) is not seen.
"""

from __future__ import annotations

import math
from itertools import chain
from typing import Any, Callable, Iterable, Mapping

import numpy as np
from anyfesolver.control import SolveCancelled
from anygeometry import CoonsSurface, Plane, RuledSurface

# Elements between supporting lines, by the number of nodes of the shell element.
NEEDED = {3: 16, 4: 16, 6: 8, 8: 6}
# The same along the longer of two spans, by the number that is needed across the shorter one.
LEAST = {16: 4, 8: 4, 6: 2}

_STEPS = 128  # cells walked from the start cell, each way: enough to tell which span is the shorter one
_BALLS = 8  # along a beam that lies across the shells
_LOOKS = 20  # cells looked at for the beams across a plate, per cell of it
_PLAIN = 0.1  # degrees: the two sides of an edge, or the two halves of a cell, are in one plane
_BEND = 10.0  # degrees in the plane: a walk may bend no more
_JUNCTION = 30.0  # degrees between two of the planes that meet at a junction
_ACROSS = np.cos(np.radians(45.0))
_PATCH = 1.0  # degrees: neighbouring shells that turn no more belong to one plate for a beam across them
_SQUARE = 0.05  # a direction held with no more than this part of it square to a plate is in its plane
_FASTENED = 4.0  # shell sides between two points where a beam along them is fastened to the plating
_EQUAL = 1.1  # spans within this ratio count as equally long: the plate bends about as much both ways
_LONGER = 1.02  # a direction given up is not the shorter one only when walked this much further

_BOWED = 0.01  # of its length: a beam with a loose middle node further out does not follow a straight side
_NO_PRESSURE = 1e-6  # Pa: what is left where pressures cancel up to rounding

# How a walk goes on from one side of a cell, or how it ended.
_STEP, _CARRY, _UNKNOWN = range(3)


class MeshCheck:
    """The strips of one mesh; ask it per load case.

    It says nothing at the ``quiet`` nodes, nor on the shells ``left_out``.
    """

    def __init__(self, mesh: Any, quiet: Iterable[int] = (), left_out: Iterable[int] = (),
                 safe_point: Callable[[], Any] = lambda: None) -> None:
        shells = mesh.shells
        ids = np.array(sorted(shells), dtype=np.int64)
        connectivity = [shells[key] for key in ids.tolist()]
        # Element -> (elements across, elements needed) where too few, the worst place first.
        self.few: dict[int, tuple[int, int]] = {}
        if not connectivity:
            return
        kinds = np.fromiter(map(len, connectivity), dtype=np.int64, count=len(connectivity))
        node_ids = np.array(sorted(mesh.nodes), dtype=np.int64)
        points = np.concatenate(list(map(mesh.nodes.__getitem__, node_ids.tolist()))).astype(float).reshape(-1, 3)
        # The first four node ids of every shell; a triangle repeats its third.
        flat = np.fromiter(chain.from_iterable(connectivity), dtype=np.int64, count=int(kinds.sum()))
        offset = np.cumsum(kinds) - kinds
        fourth = np.where(np.isin(kinds, (4, 8)), 3, 2)
        corners = np.searchsorted(node_ids, flat[offset[:, None] + np.column_stack(
            (np.zeros_like(fourth), np.ones_like(fourth), np.full_like(fourth, 2), fourth))])
        placed = np.searchsorted(node_ids, flat)
        silent = np.isin(node_ids, np.fromiter(quiet, dtype=np.int64))
        under, crossed = _beam_lines(mesh, node_ids, points, corners, placed, kinds, safe_point)
        safe_point()
        cells, members = _cells(points, corners, np.isin(kinds, (3, 6)), under)
        table = np.zeros(10, dtype=np.int64)
        for nodes, needed in NEEDED.items():
            table[nodes] = needed
        need = table[kinds[members[:, 0]]]
        second = members[:, 1] >= 0
        odd = crossed | _bowed(points, placed, offset, kinds, corners)
        held = np.logical_or.reduceat(silent[placed], offset) | np.isin(ids, np.fromiter(left_out, dtype=np.int64))
        odd, held = (some[members[:, 0]] | second & some[members[:, 1]] for some in (odd, held))
        need[second] = np.maximum(need[second], table[kinds[members[second, 1]]])
        safe_point()
        count, needed = _strips(points, cells, need, odd, held, under, safe_point)
        cell = np.empty(len(ids), dtype=np.int64)  # per shell
        cell[members[:, 0]] = np.arange(len(members))
        cell[members[second, 1]] = np.flatnonzero(second)
        count, needed = count[cell], needed[cell]
        low = np.flatnonzero((count > 0) & (count < needed))
        low = low[np.lexsort((ids[low], count[low] / needed[low]))]
        self.few = dict(zip(ids[low].tolist(), zip(count[low].tolist(), needed[low].tolist())))

    def worst(self, pressures: Mapping[int, Any]) -> int | None:
        """The element of the worst place among those under pressure."""

        few = self.few
        near = few if 8 * len(pressures) >= len(few) else sorted(  # a small patch: look at its elements alone
            filter(few.__contains__, pressures), key=lambda key: (few[key][0] / few[key][1], key))
        problem = None
        for key in near:
            if key in pressures:
                try:
                    if _presses(pressures[key]):
                        return key
                except SolveCancelled:
                    raise
                except Exception as exc:  # the next place may be read
                    problem = problem or exc
        if problem is not None:
            raise problem
        return None


def _presses(value: Any) -> bool:
    size = abs(value) if type(value) is float else np.abs(np.asarray(value, dtype=float)).max(initial=0.0)
    return bool(size > _NO_PRESSURE)


def _any_presses(pressures: Mapping[int, Any]) -> bool:
    try:
        return any(map(_presses, pressures.values()))
    except SolveCancelled:
        raise
    except Exception:  # told where it is looked at
        return True


def warning_text(across: int, needed: int, element: int) -> str:
    enough = f"about {needed} are needed"
    if needed in LEAST.values():
        enough = f"at least {needed} are needed, and more where this is the shorter way"
    return (
        "The mesh is too coarse for local plate bending stress under pressure: down to "
        f"{across} {'element' if across == 1 else 'elements'} between supporting lines (near element {element}), "
        f"{enough}. The local surface stress and von Mises there can be much too low. "
        "The panel buckling check does not depend on this."
    )


def coarse_mesh_warning(built: Any, cases: Iterable[Any], safe_point: Callable[[], Any] = lambda: None) -> str | None:
    """The one warning about the worst of these solved load cases, named where there are several.

    A failed check is told as text: it never costs the solution.  ``safe_point`` is called
    before each case and while the mesh is searched, and may raise ``SolveCancelled``.
    """

    if getattr(built, "shell_faces", None) is None:  # not built from faces: what it is made of is not known
        return None
    cases, check, worst, unread = tuple(cases), None, None, []
    failed = "the mesh could not be checked for local plate bending stress"
    for number, case in enumerate(cases, 1):
        safe_point()
        try:
            named = f"load case {case.name}: " if len(cases) > 1 else ""
        except SolveCancelled:
            raise
        except Exception:
            named = f"load case number {number}: "
        try:
            pressures = getattr(case, "pressure_loads", None)
            if not pressures or not _any_presses(pressures):
                continue
        except SolveCancelled:
            raise
        except Exception as exc:
            unread.append(f"{named}{failed} ({type(exc).__name__})")
            continue
        if check is None:
            try:
                held = _held(built)
                check = MeshCheck(built.mesh, quiet_nodes(built, held), silent_shells(built, held), safe_point)
            except SolveCancelled:
                raise
            except Exception as exc:  # it would fail again for every case
                return f"{failed} ({type(exc).__name__})"
        try:
            key = check.worst(pressures)
        except SolveCancelled:
            raise
        except Exception as exc:
            unread.append(f"{named}{failed} ({type(exc).__name__})")
            continue
        if key is not None:
            across, needed = check.few[key]
            if worst is None or across / needed < worst[0]:
                worst = across / needed, named + warning_text(across, needed, key)
    if worst is None:
        return unread[0] if unread else None
    return worst[1] + (f" Not all load cases were looked at: {unread[0]}." if unread else "")


def quiet_nodes(built: Any, held: Any = None) -> set[int]:
    """The nodes beside which the check says nothing.

    Those of ties between shells and between the nodes of supports, and those that an
    imperfection moved.  For what else holds a node see :func:`silent_shells`.
    """

    model, mesh = built.fe_model, built.mesh
    quiet = set((held or _held(built))[0])
    if mesh.couplings:
        # Welds of a plate edge inside other elements; a tied beam is the check's own business.
        shell_nodes = set(chain.from_iterable(mesh.shells.values()))
        beam_nodes = set(chain.from_iterable(mesh.beams.values()))
        for tied, plate, _ in _ties(mesh):
            if tied in shell_nodes or tied not in beam_nodes:
                quiet.update((tied, plate))
    # Whether an imperfection was built in is told by the nodes: the project may have been edited since.
    keys, solved = list(mesh.nodes), model.mesh.nodes
    if keys:
        moved = np.array([(node.x, node.y, node.z) for node in map(solved.__getitem__, keys)])
        moved -= np.concatenate([mesh.nodes[key] for key in keys]).reshape(-1, 3)
        quiet.update(keys[at] for at in np.flatnonzero(np.abs(moved).max(axis=1) > 1.0e-9).tolist())
    return quiet


def _held(built: Any) -> tuple[set[int], dict[int, list[tuple[bool, np.ndarray]]]]:
    """The nodes that constraints of the solved model join, and how supports and rigid
    connections hold the others: (whether from turning, the direction or axis)."""

    model = built.fe_model
    quiet: set[int] = set()
    held: dict[int, list[tuple[bool, np.ndarray]]] = {}
    for condition in model.boundary_conditions:
        ways = [(name[0] == "r", np.eye(3)["xyz".index(name[1])]) for name in condition.dof_constraints]
        for key in condition.node_ids:
            held.setdefault(key, []).extend(ways)
    for equation in model.constraint_equations:  # as of a support in a turned system
        if equation.source_id.startswith("connection:"):
            continue
        terms = [(*model.mesh.dof_manager.get_dof_info(dof)[:2], factor) for dof, factor in equation.terms]
        if len({(key, local > 2) for key, local, _ in terms}) > 1:
            quiet.update(key for key, _, _ in terms)
        else:
            held.setdefault(terms[0][0], []).append(
                (terms[0][1] > 2, _unit(sum(factor * np.eye(3)[local % 3] for _, local, factor in terms))))
    for resolved in built.connections.values():
        if resolved.connection.tied_by == "rigid" and len(resolved.node_ids) > 1:  # one node just takes the reference along
            for equation in resolved.equations:
                key, local = equation.dependent
                held.setdefault(int(key), []).append((local > 2, np.eye(3)[local % 3]))
    return quiet, held


def silent_shells(built: Any, held: Any = None) -> list[int]:
    """The shells on which the check says nothing: of faces that are not flat or that the project
    no longer has, and those that a support or a rigid connection holds at a node, square to
    their plane or from turning out of it.

    Being held in its own plane does not matter for the bending of a plate, so a guide on
    the joint of a deck and a wall may matter for the one and not for the other.  Nor does a
    connection that only spreads a load.
    """

    mesh, held = built.mesh, (held or _held(built))[1]
    out = _curved_shells(built)
    for element_id, nodes in mesh.shells.items() if held else ():
        if not held.keys().isdisjoint(nodes):
            corners = nodes[:4] if len(nodes) in (4, 8) else (*nodes[:3], nodes[2])
            normal = _normal(np.array([[mesh.nodes[key] for key in corners]]))[0]
            if any((np.linalg.norm(np.cross(way, normal)) if turns else abs(way @ normal)) > _SQUARE
                   for key in held.keys() & nodes for turns, way in held[key]):
                out.append(element_id)
    return out


def _curved_shells(built: Any) -> list[int]:
    geometry = built.project.geometry
    flat = {key for key in set(built.shell_faces.values()) if key in geometry.faces and _is_flat(geometry, key)}
    return [element_id for element_id, face_id in built.shell_faces.items() if face_id not in flat]


def _is_flat(geometry: Any, face_id: int) -> bool:
    """Whether a face lies in one plane, to a millionth of its width, by the points that define it.

    Neither its mesh nor points on it can tell: they may miss a local bulge.  A surface
    lies within the hull of these points; one of another kind counts as not flat.
    """

    from anygeometry.exact_curves import EllipticArc
    from ..application.plate_curves import edge_spans

    face = geometry.faces[face_id]
    surface = face.surface
    if isinstance(surface, Plane):
        return True
    if getattr(surface, "controls", None) is not None:  # NURBS
        points = np.reshape(surface.controls, (-1, 3))
    elif isinstance(surface, RuledSurface):
        points = np.vstack((surface.first_boundary, surface.second_boundary))
    elif isinstance(surface, CoonsSurface) and surface.bottom is not None:
        points = np.vstack((surface.bottom, surface.right, surface.top, surface.left))
    elif surface is None or isinstance(surface, CoonsSurface):  # given by its sides
        try:
            parts = []
            for oriented in face.loop:
                curve = geometry.edges[oriented.edge].curve
                if isinstance(curve, EllipticArc):  # within its ends and where their tangents meet, bit by bit
                    bits = 2 * max(1, math.ceil(abs(curve.sweep_angle) / (math.pi / 2)))
                    angle = curve.start_angle + curve.sweep_angle * np.arange(bits + 1) / bits
                    away = np.where(np.arange(bits + 1) % 2, 1.0 / math.cos(curve.sweep_angle / bits), 1.0)[:, None]
                    parts.append(np.array(curve.center) + away * (np.outer(np.cos(angle), curve.u_vector)
                                                                  + np.outer(np.sin(angle), curve.v_vector)))
                elif all(hasattr(curve, name) for name in ("center", "radial", "tangent")):  # another conic, in the plane of three points of it
                    parts.append(np.asarray(curve.evaluate(np.array([0.0, 0.5, 1.0])), dtype=float))
                elif hasattr(curve, "pcurve"):  # drawn on a NURBS surface: flat where that is
                    move = np.asarray(curve.transform, dtype=float)
                    parts.append(np.reshape(curve.support.controls, (-1, 3)) @ move[:3, :3].T + move[:3, 3])
                else:
                    parts.extend(span[:, :3] / span[:, 3:] for span in edge_spans(geometry, oriented.edge))
        except SolveCancelled:
            raise
        except Exception:  # a curve without control points
            return False
        points = np.vstack(parts)
    else:
        return False
    points = points - points.mean(axis=0)
    size = np.ptp(points @ np.linalg.svd(points, full_matrices=False)[2].T, axis=0)
    return bool(size[2] <= 1.0e-6 * size[1])


def _ties(mesh) -> list[tuple[int, int, float]]:
    """(tied node, plate node, weight) of the couplings, without the plate nodes that carry nothing."""

    ties = []
    for coupling in mesh.couplings.values():
        if hasattr(coupling, "beam_node"):
            ties.extend((coupling.beam_node, node, weight)
                        for node, weight in zip(coupling.plate_nodes, coupling.weights) if abs(weight) > 1e-12)
        else:
            ties.append((coupling[0], coupling[1], 1.0))
    return ties


# ----------------------------------------------------------------------
def _beam_lines(mesh, node_ids, points, corners, shell_nodes, kinds, safe_point):
    """Keys of the shell sides a beam runs along, and the shells a beam crosses elsewhere.

    A beam runs along sides when both its ends, and every node of it that sits on a
    shell corner, follow shell sides.  Any other beam, a pillar for instance, holds the
    plating only where it is fastened: it crosses the shells there.
    One that lies along a plate with both ends fastened crosses every shell in the plane of
    that plate that may be under it.
    """

    size, beams = len(node_ids), list(mesh.beams.values())
    crossed = np.zeros(len(corners), dtype=bool)
    if not beams:
        return np.empty(0, dtype=np.int64), crossed
    lengths = np.fromiter(map(len, beams), dtype=np.int64, count=len(beams))
    along = np.fromiter(chain.from_iterable(beams), dtype=np.int64, count=int(lengths.sum()))
    owner = np.repeat(np.arange(len(beams)), lengths)
    last = np.cumsum(lengths) - 1
    first = last - lengths + 1
    # A beam node stands for itself, or for the plate nodes it is coupled to.
    ties = _ties(mesh)
    table = np.unique(np.array([tie[:2] for tie in ties], dtype=np.int64).reshape(-1, 2), axis=0)  # may be given twice
    direct = ~np.isin(along, table[:, 0])
    low = np.searchsorted(table[:, 0], along, side="left")
    many = np.where(direct, 0, np.searchsorted(table[:, 0], along, side="right") - low)
    at = np.repeat(low - np.cumsum(many) + many, many) + np.arange(int(many.sum()))
    position = np.concatenate((np.flatnonzero(direct), np.repeat(np.arange(len(along)), many)))
    held = np.concatenate((along[direct], table[at, 1]))
    node = np.minimum(np.searchsorted(node_ids, held), size - 1)
    plate = np.zeros(size, dtype=bool)
    plate[shell_nodes] = True
    keep = (node_ids[node] == held) & plate[node]
    position, node = position[keep], node[keep]

    # The one shell corner each beam node sits on (-1: none, or several), and the steps between them.
    corner = np.zeros(size, dtype=bool)
    corner[corners] = True
    alone = (np.bincount(position, minlength=len(along))[position] == 1) & corner[node]
    sits = np.full(len(along), -1, dtype=np.int64)
    sits[position[alone]] = node[alone]
    on = np.flatnonzero(sits >= 0)
    on, after = on[:-1], on[1:]
    same = owner[on] == owner[after]
    beam, a, b = owner[on[same]], sits[on[same]], sits[after[same]]
    key = np.minimum(a, b) * size + np.maximum(a, b)
    ends = points[np.searchsorted(node_ids, np.column_stack((along[first], along[last])))]
    direction = _unit(ends[:, 1] - ends[:, 0])
    follows = _among(key, np.sort(_side_keys(corners, size), axis=None))
    follows &= np.abs(np.einsum("ij,ij->i", _unit(points[b] - points[a]), direction[beam])) >= _ACROSS
    # A straight beam does not follow a side that is curved in its plane.
    bent = _bent_sides(points, shell_nodes, kinds, corners)
    # Nor does one that bows away from the straight way between its ends, unless its middle is
    # fastened too, to the same side or at a corner of its own (then ``follows`` tells).
    held_at = np.bincount(position, minlength=len(along)) > 0
    middle = points[np.searchsorted(node_ids, along[np.where(lengths > 2, first + 1, first)])]
    way = middle - ends[:, 0]
    out = np.linalg.norm(way - np.einsum("ij,ij->i", way, direction)[:, None] * direction, axis=1)
    straight = out <= _BOWED * np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)
    follows &= ~(_among(key, bent) & straight[beam])
    runs = (sits[first] >= 0) & (sits[last] >= 0)
    halfway = first + (lengths > 2)
    away = np.zeros(len(along), dtype=bool)  # fastened elsewhere than to the side between the two ends
    side = np.minimum(sits[first], sits[last]) * size + np.maximum(sits[first], sits[last])
    side_of, middle_of = _middle_nodes(shell_nodes, kinds, corners, size)
    its = np.full(len(beams), -1, dtype=np.int64)
    if len(side_of):
        place = np.minimum(np.searchsorted(side_of, side), len(side_of) - 1)
        its = np.where(side_of[place] == side, middle_of[place], -1)
    whose = owner[position]
    away[position[(node != sits[first][whose]) & (node != sits[last][whose]) & (node != its[whose])]] = True
    runs &= held_at[halfway] & (~away[halfway] | (sits[halfway] >= 0)) | straight
    runs[beam[~follows]] = False
    ends_only = np.zeros(len(beams), dtype=bool)
    keys = key[runs[beam]]
    other = np.flatnonzero(~runs & held_at[first] & held_at[last])
    if len(other):
        found, longer, more, partly = _beside(
            mesh, other, beams, node_ids, points, corners, shell_nodes, kinds, keys, bent, safe_point)
        runs[found] = ends_only[longer] = True
        keys = np.concatenate((keys, more))
        crossed |= partly

    stray = ~runs[owner[position]]
    if stray.any():
        from scipy.sparse import csr_matrix

        def member(rows, columns, shape):
            made = csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, columns)), shape=shape)
            made.data[:] = 1
            return made

        shells = np.repeat(np.arange(len(corners)), kinds)
        shared = (member(shells, shell_nodes, (len(corners), size))
                  @ member(node[stray], owner[position[stray]], (size, len(beams)))).tocoo()
        normal = _normal(points[corners[shared.row]])
        steep = np.abs(np.einsum("ij,ij->i", normal, direction[shared.col])) > _ACROSS
        # The most its end, or the middle node of a bowed one, rises from the plane its first end is over.
        rise = np.abs(np.einsum("ij,ikj->ik", normal, np.stack((ends[:, 1], middle), axis=1)[shared.col]
                                - ends[shared.col, :1])).max(axis=1)
        cell = points[corners[shared.row]]
        cell = np.linalg.norm(np.roll(cell, -1, axis=1) - cell, axis=2).max(axis=1)  # its longest side
        # A brace that leaves the plating by more than a cell only stands on it.
        lies = ~steep & (rise <= cell)
        crossed[shared.row] = True

        lies &= (~(runs | ends_only) & held_at[first] & held_at[last])[shared.col]
        middle = ends.mean(axis=1)
        reach, aside = np.zeros(len(beams)), out.copy()  # of the nodes it is fastened to: from its middle, from its axis
        off = points[node] - middle[owner[position]]
        np.maximum.at(reach, owner[position], np.linalg.norm(off, axis=1))
        off -= np.einsum("ij,ij->i", off, direction[owner[position]])[:, None] * direction[owner[position]]
        np.maximum.at(aside, owner[position], np.linalg.norm(off, axis=1))
        at = np.flatnonzero(lies & (reach[shared.col] > 0.0))
        if len(at):
            crossed |= _within(points[corners], _patches(points, corners), middle, direction, reach, aside,
                               shared.col[at], shared.row[at], safe_point)
    return np.sort(keys), crossed


def _middle_nodes(shell_nodes, kinds, corners, size):
    """Sorted keys of the quadratic sides, and the middle node of each."""

    offset, keys, nodes = np.cumsum(kinds) - kinds, [np.empty(0, dtype=np.int64)], [np.empty(0, dtype=np.int64)]
    for number, around in ((6, 3), (8, 4)):
        row = np.flatnonzero(kinds == number)
        for side in range(around):
            a, b = corners[row, side], corners[row, (side + 1) % around]
            keys.append(np.minimum(a, b) * size + np.maximum(a, b))
            nodes.append(shell_nodes[offset[row] + around + side])
    keys, at = np.unique(np.concatenate(keys), return_index=True)
    return keys, np.concatenate(nodes)[at]


def _patches(points, corners) -> np.ndarray:
    """A number per shell, the same for those joined side to side in about one plane, also past a junction."""

    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    centre, keys = points[corners].mean(axis=1), _side_keys(corners, len(points)).ravel()
    order = np.argsort(keys, kind="stable")
    order = order[np.count_nonzero(keys < 0):]
    keys, joined = keys[order], []
    for shift in range(1, len(keys)):
        same = np.flatnonzero(keys[shift:] == keys[:-shift])
        if not len(same):
            break
        a, b = order[same] // 4, order[same + shift] // 4
        turn = _turn(points, keys[same] // len(points), keys[same] % len(points), centre[a], centre[b])
        joined.append(np.column_stack((a, b))[turn < _PATCH])
    a, b = np.concatenate(joined or [np.empty((0, 2), dtype=np.int64)]).T
    return connected_components(csr_matrix((np.ones(len(a), dtype=np.int8), (a, b)), shape=(len(corners),) * 2),
                                directed=False)[1]


def _beside(mesh, which, beams, node_ids, points, corners, shell_nodes, kinds, done, bent, safe_point):
    """Beams that run straight along shell sides with other stations than the shell corners.

    As where a stiffener has its own element size, or linear beams meet at the middle of a
    quadratic side.  Returns those of ``which``; the ones that pass more than ``_FASTENED``
    sides, which hold the plating at their ends only and are no lines; the keys of the sides
    the first cover over their whole length; and the shells at sides they cover only partly.
    """

    size = len(node_ids)
    sides = _side_keys(corners, size)
    corner = np.zeros(size, dtype=bool)
    corner[corners] = True
    about = np.full((size, 2), -1, dtype=np.int64)  # the corners of the side a middle node is on
    offset = np.cumsum(kinds) - kinds
    for number, around in ((6, 3), (8, 4)):
        row = np.flatnonzero(kinds == number)
        for side in range(around):
            about[shell_nodes[offset[row] + around + side]] = corners[row][:, (side, (side + 1) % around)]
    about[corner] = np.flatnonzero(corner)[:, None]

    # The points of the plating the two ends are fastened to: (end, plate node, weight).
    ends = np.array([(beams[one][0], beams[one][-1]) for one in which.tolist()], dtype=np.int64).ravel()
    tied = _ties(mesh)
    loose = np.setdiff1d(ends, np.array([node for node, _, _ in tied], dtype=np.int64))
    tied.extend((node, node, 1.0) for node in loose.tolist())
    tied.sort()
    source, target, weight = (np.array(column) for column in zip(*tied))
    low, high = np.searchsorted(source, ends), np.searchsorted(source, ends, side="right")
    many = high - low
    entry = np.repeat(low - np.cumsum(many) + many, many) + np.arange(int(many.sum()))
    end_of = np.repeat(np.arange(len(ends)), many)
    held, weight = np.searchsorted(node_ids, target[entry]), weight[entry]
    foot = np.zeros((len(ends), 3))
    np.add.at(foot, end_of, points[held] * weight[:, None])
    total = np.bincount(end_of, weight, len(ends))
    a, b = (foot / np.where(np.abs(total) > 1e-12, total, 1.0)[:, None]).reshape(-1, 2, 3).transpose(1, 0, 2)
    length, axis = np.linalg.norm(b - a, axis=1), _unit(b - a)
    slack = 1e-5 * length
    own = points[np.searchsorted(node_ids, ends)].reshape(-1, 2, 3)
    way = _unit(own[:, 1] - own[:, 0])
    good = (length > 0.0) & (np.abs(np.einsum("ij,ij->i", way, axis)) >= _ACROSS)
    pinned = np.full(len(which), np.nan)  # where along it is fastened between its ends too
    inner = [(at, node) for at, one in enumerate(which.tolist()) for node in beams[one][1:-1]]
    if inner:
        at, node = np.array(inner, dtype=np.int64).T
        bow = np.linalg.norm(np.cross(points[np.searchsorted(node_ids, node)] - own[at, 0], way[at]), axis=1)
        good[at[bow > 1e-3 * length[at]]] = False
        fast = np.isin(node, source) | np.isin(node, node_ids[shell_nodes])
        where = np.einsum("ij,ij->i", points[np.searchsorted(node_ids, node)] - own[at, 0], way[at])
        pinned[at[fast]] = (where / np.linalg.norm(own[at, 1] - own[at, 0], axis=1) * length[at])[fast]
    # One shell corner on the way of each beam to start from; most stray beams have none.
    begin, beam = about[held].ravel(), np.repeat(end_of // 2, 2)
    near = np.linalg.norm(np.cross(points[begin] - a[beam], axis[beam]), axis=1) <= slack[beam]
    near &= (begin >= 0) & good[beam]
    walks, first = np.unique(beam[near], return_index=True)
    begin = begin[near][first]

    found, longer, covered = [], [], {}
    if len(walks):
        lines = np.unique(sides[sides >= 0])
        start, to = np.concatenate((lines // size, lines % size)), np.concatenate((lines % size, lines // size))
        order = np.argsort(start, kind="stable")
        start, to = start[order], to[order]
    for number, (one, at) in enumerate(zip(walks.tolist(), begin.tolist())):
        if number % 256 == 0:
            safe_point()
        passed, stretch = [], []
        for sign, goal in ((1.0, length[one]), (-1.0, 0.0)):
            node, place = at, float((points[at] - a[one]) @ axis[one])
            while sign * (goal - place) > slack[one]:
                ahead = to[np.searchsorted(start, node):np.searchsorted(start, node, side="right")]
                step = sign * ((points[ahead] - points[node]) @ axis[one])
                off = np.linalg.norm(np.cross(points[ahead] - a[one], axis[one]), axis=1)
                fits = np.flatnonzero((step > slack[one]) & (off <= slack[one]))
                if not len(fits):
                    break
                nearest = fits[np.argmin(step[fits])]
                following, step = int(ahead[nearest]), float(step[nearest])
                low, high = sorted((place, place + sign * step))
                shared = min(high, length[one]) - max(low, 0.0)
                if shared > slack[one]:
                    part = (np.array((max(low, 0.0), min(high, length[one]))) - place) * sign / step
                    stretch.append((max(low, 0.0), min(high, length[one]), abs(part[1] - part[0])))
                    part = np.sort(part if node < following else 1.0 - part)
                    passed.append((min(node, following) * size + max(node, following), *part.tolist()))
                node, place = following, place + sign * step
            else:
                continue
            break  # the sides end before the beam does
        else:
            keys = np.array([key for key, _, _ in passed], dtype=np.int64)
            if not passed or _among(keys, bent).any():
                continue
            total = sum(sides for _, _, sides in stretch)  # the sides between its ends, and up to where it is fastened
            before = 0.0 if np.isnan(pinned[one]) else sum(
                sides * np.clip((pinned[one] - low) / (high - low), 0.0, 1.0) for low, high, sides in stretch)
            if max(before, total - before) > _FASTENED * (1.0 + 1e-6):
                longer.append(int(which[one]))
                continue
            found.append(int(which[one]))
            for key, low, high in passed:
                covered.setdefault(key, []).append((low, high))
    keys = np.fromiter(covered, dtype=np.int64, count=len(covered))
    whole = np.zeros(len(keys), dtype=bool)
    for at, parts in enumerate(covered.values()):  # beams may lie over each other
        reached = 0.0
        for low, high in sorted(parts):
            if low > reached + 1e-3:
                break
            reached = max(reached, high)
        whole[at] = reached > 1.0 - 1e-3
    whole |= np.isin(keys, done)
    partly = _among(sides.ravel(), np.sort(keys[~whole])).reshape(sides.shape).any(axis=1)
    return np.array(found, dtype=np.int64), np.array(longer, dtype=np.int64), keys[whole], partly


def _within(cells, patch, middle, direction, reach, aside, beam, foot, safe_point) -> np.ndarray:
    """The cells that may be under a beam, in the plates it is fastened to: a few too many, never too few.

    A beam is taken as ``_BALLS`` balls along its ``direction``, as far as ``reach`` from its
    ``middle``, wider by what it is fastened ``aside``.

    Only cells of the ``patch`` of a cell at its end (``foot``) and in the plane of that cell:
    not those of another deck, however close, or of a wall.
    """

    from scipy.spatial import cKDTree

    within = np.zeros(len(cells), dtype=bool)
    if not len(beam):
        return within
    centre = cells.mean(axis=1)
    radius = np.linalg.norm(cells - centre[:, None], axis=2).max(axis=1)

    def near(some, beams):  # which of ``some`` cells are in a ball
        found, wide = np.zeros(len(some), dtype=bool), reach / _BALLS + aside
        size = np.ceil(np.log2(wide[beams]))  # balls of about one size at a time: then the nearest one is enough
        for one in np.unique(size):
            these = beams[size == one]
            along = (np.arange(_BALLS) * 2 + 1 - _BALLS)[None, :, None] / _BALLS * (reach[these, None] * direction[these])[:, None]
            found |= cKDTree((middle[these][:, None] + along).reshape(-1, 3)).query(centre[some])[0] <= wide[these].max() + radius[some]
        return some[found]

    some = near(np.arange(len(cells)), np.unique(beam))
    if not len(some):
        return within
    some = some[np.argsort(patch[some], kind="stable")]
    lot = patch[some]
    normal, home, foot = _normal(cells[foot]), patch[foot], centre[foot]
    by_home = np.argsort(home, kind="stable")
    # The planes, by their normal with one sign and their distance from the origin.
    largest = np.take_along_axis(normal, np.abs(np.round(normal, 6)).argmax(axis=1)[:, None], axis=1)
    normal = normal * np.where(largest < 0.0, -1.0, 1.0)
    away = np.einsum("ij,ij->i", normal, foot)
    _, first, plane = np.unique(np.column_stack((home, np.round(np.column_stack((normal, away)), 5))), axis=0,
                                return_index=True, return_inverse=True)
    plane = plane.ravel()
    order = np.argsort(plane, kind="stable")
    pool, own, tree, widest, facing, looks = -1, some[:0], None, 0.0, None, 0
    for one, group in zip(first.tolist(), np.split(beam[order], np.cumsum(np.bincount(plane))[:-1])):
        safe_point()
        if home[one] != pool:  # the planes come sorted by patch
            pool = home[one]
            own = some[np.searchsorted(lot, pool):np.searchsorted(lot, pool, side="right")]
            looks = _LOOKS * len(own)
            if len(own):
                facing, tree, widest = _normal(cells[own]), cKDTree(centre[own]), radius[own].max()
        if not len(own):
            continue
        if looks < 0:  # very many beams over each other: every cell within their reach, whatever its plane
            low, high = np.searchsorted(home, (pool, pool + 1), sorter=by_home)
            within[near(own, np.unique(beam[by_home[low:high]]))] = True
            own = own[:0]
            continue
        group = np.unique(group)
        # Only the cells about these beams: many panels, each with its own plane, stay cheap.
        around, most = middle[group].mean(axis=0), reach[group].max()
        far = np.linalg.norm(middle[group] - around, axis=1).max() + most + widest
        at = np.array(tree.query_ball_point(around, far * (1.0 + 1e-9)), dtype=np.int64)
        looks -= len(at)
        off = np.abs(centre[own[at]] @ normal[one] - away[one])
        # Folds that count as flat may add up on the way.
        flush = (np.abs(facing[at] @ normal[one]) >= _ACROSS) & (off <= 0.1 * radius[own[at]] + 2.0 * np.radians(_PLAIN) * most)
        within[near(own[at[flush]], group)] = True
    return within


def _bent_sides(points, nodes, kinds, corners) -> np.ndarray:
    """Sorted keys of the quadratic sides with their middle node off the straight way between the corners."""

    offset, keys = np.cumsum(kinds) - kinds, [np.empty(0, dtype=np.int64)]
    for number, sides in ((6, 3), (8, 4)):
        row = np.flatnonzero(kinds == number)
        for side in range(sides):
            first, second = corners[row, side], corners[row, (side + 1) % sides]
            way = points[second] - points[first]
            off = np.linalg.norm(np.cross(points[nodes[offset[row] + sides + side]] - points[first], _unit(way)), axis=1)
            off = off > 0.01 * np.linalg.norm(way, axis=1)
            keys.append(np.minimum(first, second)[off] * len(points) + np.maximum(first, second)[off])
    return np.unique(np.concatenate(keys))


def _bowed(points, nodes, offset, kinds, corners) -> np.ndarray:
    """The quadratic shells with a middle node out of their plane."""

    bowed = np.zeros(len(kinds), dtype=bool)
    for number, sides in ((6, 3), (8, 4)):
        row = np.flatnonzero(kinds == number)
        for side in range(sides):
            first, second = corners[row, side], corners[row, (side + 1) % sides]
            middle = nodes[offset[row] + sides + side]
            rise = np.einsum("ij,ij->i", points[middle] - points[first], _normal(points[corners[row]]))
            half = np.linalg.norm(points[second] - points[first], axis=1) / 2
            bowed[row] |= np.abs(rise) > np.tan(np.radians(_PLAIN)) * half
    return bowed


def _unit(vectors: np.ndarray) -> np.ndarray:
    length = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.where(length > 0.0, length, 1.0)


def _turn(points, first, second, one, two) -> np.ndarray:
    """Degrees the plating turns over the edge ``first``-``second``.

    ``one`` and ``two`` are a point inside each side.  Node order and winding
    do not matter: only the directions away from the edge are compared.
    """

    start = points[first]
    along = _unit(points[second] - start)
    out = []
    for inside in (one, two):
        vector = inside - start
        out.append(_unit(vector - np.einsum("ni,ni->n", vector, along)[:, None] * along))
    sine = np.linalg.norm(np.cross(out[0], out[1]), axis=1)
    return np.degrees(np.arctan2(sine, -np.einsum("ni,ni->n", out[0], out[1])))


def _normal(xyz: np.ndarray) -> np.ndarray:
    return _unit(np.cross(xyz[:, 2] - xyz[:, 0], xyz[:, 3] - xyz[:, 1]))


def _among(keys, some) -> np.ndarray:
    """``np.isin`` for sorted ``some``; its hashing is slow for the regular side keys."""

    if not len(some):
        return np.zeros(len(keys), dtype=bool)
    return some[np.minimum(np.searchsorted(some, keys), len(some) - 1)] == keys


def _side_keys(corners, size) -> np.ndarray:
    """The four side keys per shell or cell (-1: no side; a triangle repeats its third corner)."""

    after = np.roll(corners, -1, axis=1)
    return np.where(corners != after, np.minimum(corners, after) * size + np.maximum(corners, after), -1)


def _cells(points, corners, triangle, under):
    """Corner nodes and shells (-1: no second one) of every cell."""

    shells = len(corners)
    partner = np.full(shells, -1, dtype=np.int64)
    opposite = np.zeros(shells, dtype=np.int64)  # local edge of a paired triangle
    tri = np.flatnonzero(triangle)
    if len(tri):
        size = len(points)
        first = corners[tri][:, (0, 1, 2)]
        second = corners[tri][:, (1, 2, 0)]
        length = np.linalg.norm(points[second] - points[first], axis=2)
        longest = length >= length.max(axis=1, keepdims=True) * (1.0 - 1e-6)
        key = np.minimum(first, second) * size + np.maximum(first, second)
        # An edge shared by more than two shells joins no pair.
        every = _side_keys(corners, size).ravel()
        unique, number = np.unique(every[every >= 0], return_counts=True)
        row, local = np.nonzero(longest & (number[np.searchsorted(unique, key)] == 2))
        order = np.argsort(key[row, local], kind="stable")
        row, local = row[order], local[order]
        match = np.flatnonzero(key[row, local][1:] == key[row, local][:-1])
        a, ea, b, eb = row[match], local[match], row[match + 1], local[match + 1]
        u, v = first[a, ea], second[a, ea]
        centre = points[corners[tri]][:, :3].mean(axis=1)
        fine = _turn(points, u, v, centre[a], centre[b]) < _PLAIN
        fine &= ~_among(key[a, ea], under)
        a, ea, b, eb = a[fine], ea[fine], b[fine], eb[fine]
        # Several equally long edges would leave the choice to the node numbers: such a triangle joins none.
        choices = np.bincount(np.concatenate((a, b)), minlength=len(tri))
        alone = (choices[a] == 1) & (choices[b] == 1)
        a, ea, b, eb = a[alone], ea[alone], b[alone], eb[alone]
        partner[tri[a]], partner[tri[b]] = tri[b], tri[a]
        opposite[tri[a]], opposite[tri[b]] = ea, eb

    index = np.flatnonzero(~triangle | (partner < 0) | (np.arange(shells) < partner))
    cells = corners[index].copy()
    members = np.column_stack((index, partner[index]))
    pair = np.flatnonzero(partner[index] >= 0)
    if len(pair):
        one, two = index[pair], partner[index[pair]]
        rows = np.arange(len(pair))
        edge = opposite[one]
        a = corners[one]
        start, end, apex = a[rows, edge], a[rows, (edge + 1) % 3], a[rows, (edge + 2) % 3]
        far = corners[two][rows, (opposite[two] + 2) % 3]
        cells[pair] = np.column_stack((apex, start, far, end))
    return cells, members


def _strips(points, cells, need, odd, held, under, safe_point):
    """Per cell, elements across the deciding span (0: none) and elements needed.

    Nothing is said about an ``odd`` cell or a ``held`` one, but where a way ends at a held one
    the support is not nearer than the middle of that cell: no node on the near side is held.
    """

    number = len(cells)
    keys = _side_keys(cells, len(points)).ravel()
    slot = np.flatnonzero(keys >= 0)  # a slot is one side of one cell: 4 * cell + side
    edges, edge_of, count = np.unique(keys[slot], return_inverse=True, return_counts=True)
    edge = np.full(4 * number, -1, dtype=np.int64)
    edge[slot] = edge_of
    order = slot[np.argsort(edge_of, kind="stable")]
    start = np.concatenate(([0], np.cumsum(count)[:-1]))

    # Flat cells: both ways of halving them give two halves in one plane (never so for a triangle).
    xyz = points[cells]
    normal, centre = _normal(xyz), xyz.mean(axis=1)
    side = np.roll(xyz, -1, axis=1) - xyz
    halves = [_unit(np.cross(side[:, i], side[:, (i + 1) % 4])) for i in range(4)]
    flat = np.ones(number, dtype=bool)
    for i in (0, 1):
        flat &= np.einsum("ij,ij->i", halves[i], halves[i + 2]) >= np.cos(np.radians(_PLAIN))
    # The ways from side to opposite side, out over each side.
    middle = xyz + side / 2
    out = _unit(middle - np.roll(middle, 2, axis=1))
    held = held & flat & ~odd
    clean = flat & ~odd & ~held & (np.abs(np.einsum("ij,ij->i", out[:, 0], out[:, 1])) <= _ACROSS)

    two = np.flatnonzero(count == 2)
    one_slot, two_slot = order[start[two]], order[start[two] + 1]
    twin = np.full(4 * number, -1, dtype=np.int64)
    twin[one_slot], twin[two_slot] = two_slot, one_slot
    turn = np.zeros(len(edges))
    turn[two] = _turn(points, edges[two] // len(points), edges[two] % len(points),
                      centre[one_slot // 4], centre[two_slot // 4])

    # The largest angle between two of the plates that meet at a junction.
    apart = np.zeros(len(edges))
    group = edge[order]
    turned = np.arange(len(order)) - start[group]
    for shift in range(1, int(count.max(initial=0)) // 2 + 1):
        some = np.flatnonzero((count[group] > 2) & (shift <= count[group] // 2))
        other = start[group[some]] + (turned[some] + shift) % count[group[some]]
        cosine = np.abs(np.einsum("ij,ij->i", normal[order[some] // 4], normal[order[other] // 4]))
        np.maximum.at(apart, group[some], np.degrees(np.arccos(np.clip(cosine, 0.0, 1.0))))

    # How a walk goes on over each side; later lines overrule earlier ones.
    action = np.full(4 * number, _UNKNOWN, dtype=np.int8)
    times = np.where(edge >= 0, count[edge], 0)
    shared = twin >= 0
    degrees = np.where(shared, turn[edge], 0.0)
    action[shared & (degrees < _PLAIN)] = _STEP
    action[(times > 2) & (apart[edge] >= _JUNCTION - 1e-6)] = _CARRY
    # A warped cell has no plane to meet others at an angle.
    warped = ~flat & (cells[:, 2] != cells[:, 3])
    action[(np.bincount(edge_of, warped[slot // 4], len(edges)) > 0)[edge]] = _UNKNOWN
    action[_among(keys, under)] = _CARRY
    clean &= ~(shared & (degrees >= _PLAIN) & (action != _CARRY)).reshape(number, 4).any(axis=1)
    over = np.flatnonzero(action == _STEP)
    action[over[~clean[twin[over] // 4]]] = _UNKNOWN

    end, steps, last, most = _walk(action, twin ^ 2, clean, out.reshape(-1, 3), need, middle.reshape(-1, 3), safe_point)

    # The two directions of each cell: sides 0 and 2, sides 1 and 3.
    across = 1 + steps[:, :2] + steps[:, 2:]
    needed = np.maximum(most[:, :2], most[:, 2:])
    # The width between the last sides, square to them: a crooked way there does not add to it.
    middle, rim = middle.reshape(-1, 3), _unit(side).reshape(-1, 3)
    beyond = twin[last]
    halfway = (end == _UNKNOWN) & (beyond >= 0) & held[beyond // 4]
    reached = middle[last]
    reached[halfway] = (reached[halfway] + middle[beyond[halfway] ^ 2]) / 2
    way = reached[:, :2] - reached[:, 2:]
    width = (np.linalg.norm(np.cross(way, rim[last[:, :2]]), axis=2)
             + np.linalg.norm(np.cross(way, rim[last[:, 2:]]), axis=2)) / 2
    span = (end[:, :2] == _CARRY) & (end[:, 2:] == _CARRY)
    # A direction that was given up may be the shorter one, unless it was already walked further.
    usable = span & (span | (width > _LONGER * width[:, ::-1]))[:, ::-1]
    rank = np.where(usable, width, np.inf)
    equal = usable.all(axis=1) & (width.max(axis=1) <= _EQUAL * width.min(axis=1))
    share = across / np.maximum(needed, 1)
    coarser = np.where(share[:, 0] == share[:, 1], across[:, 1] < across[:, 0], share[:, 1] < share[:, 0])
    pick = np.where(equal, coarser, np.argmin(rank, axis=1))
    rows = np.arange(number)
    decides = usable[rows, pick] & clean
    # Whichever is the shorter one, either needs its least.
    table = np.zeros(max(LEAST) + 1, dtype=np.int64)
    table[list(LEAST)] = list(LEAST.values())
    counts = np.column_stack((np.where(decides, across[rows, pick], 0),
                              np.where(span & clean[:, None], across, 0)))
    needs = np.column_stack((needed[rows, pick], table[needed]))
    few = np.where((counts > 0) & (counts < needs), counts / np.maximum(needs, 1), np.inf)
    worst = np.argmin(few, axis=1)  # the first where none is
    return counts[rows, worst], needs[rows, worst]


def _walk(action, following, clean, out, need, middle, safe_point):
    """For every side of every cell, how the walk over that side ends within ``_STEPS`` cells.

    Returns the end, the cells walked, the side it ended at and the largest need met.
    One that bends in the plane, or has not ended, is unknown.  After every sixteen steps only
    those go on that can still tell something: beside a span with too few cells, if they
    may turn out to be shorter.
    """

    limit = np.cos(np.radians(_BEND))
    owner = np.arange(len(action)) // 4

    def cosine(one, two):
        return np.einsum("ij,ij->i", out.take(one, axis=0), out.take(two, axis=0))

    over = np.flatnonzero(action == _STEP)
    straight = np.ones(len(action), dtype=bool)  # a step that turns nothing needs no look back at the start
    straight[over] = cosine(over, following[over]) > 1.0 - 1e-9
    turning = np.zeros(len(action), dtype=bool)
    last = np.arange(len(action))
    end = np.full(len(action), -1, dtype=np.int8)
    steps = np.zeros(len(action), dtype=np.int64)
    most = np.repeat(need, 4)
    live = np.flatnonzero(np.repeat(clean, 4))
    for step in range(_STEPS):
        safe_point()
        live = live[action[last[live]] == _STEP]
        if step and step % 16 == 0 and len(live):
            done = ((end < 0) & (action[last] == _CARRY)).reshape(-1, 4)
            place = middle[last].reshape(-1, 4, 3)
            wide = np.linalg.norm(place[:, :2] - place[:, 2:], axis=2)
            few = done[:, :2] & done[:, 2:] & (1 + steps.reshape(-1, 4)[:, :2] + steps.reshape(-1, 4)[:, 2:] < max(LEAST))
            wanted = (few & (wide[:, ::-1] < 1.5 * wide))[:, ::-1]  # the other direction is not yet known to be longer
            live = live[wanted[owner[live], live % 2]]
        if not len(live):
            break
        to = following[last[live]]
        turning[live] |= ~straight[last[live]]
        look = np.flatnonzero(turning[live])
        if len(look):
            end[live[look]] = np.where(cosine(live[look], to[look]) < limit, _UNKNOWN, -1)
            on = end[live] < 0
            live, to = live[on], to[on]
        last[live] = to
        steps[live] += 1
        most[live] = np.maximum(most[live], need[owner[to]])
    ended = end < 0
    end[ended] = action[last[ended]]
    end[end == _STEP] = _UNKNOWN
    return tuple(values.reshape(-1, 4) for values in (end, steps, last, most))
