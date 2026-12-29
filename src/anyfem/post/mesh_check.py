"""Is the mesh fine enough for the local bending stress of plates under pressure?

A plate between supporting lines bends locally under pressure, with the largest
stress at those lines.  Stress is recovered inside the elements, so with few
elements between the lines that peak is missed and the reported stress is too low,
while displacements can already be good.  This module only finds such places; it
changes no number.

The limits were measured on 2026-12-28 with flat plates clamped at all edges, side
ratio 1 to 4 and thickness 6 to 25 mm: with ``NEEDED`` elements across, the largest
reported von Mises stress was at most about 20 % below the converged one.

It speaks only for flat, regular plating between stiffeners and other plates, and is
silent everywhere else.  From every cell (a quadrilateral, or two triangles sharing
their longest edge) it walks both ways in both directions, to a line that carries the
plate: a beam along the cell sides, or a junction where at least three plates meet.
Supports and folds between two plates do not count as such lines.

A walk is given up at the edge of the plating, a fold, a warped, strongly skewed or
curved cell, a cell a beam crosses other than along its sides, an unpaired triangle, a
cell with a ``quiet`` node, and where the walking direction bends.  Quiet are the nodes
of supports, connections and welds between separate meshes, of curved faces, and those a built-in imperfection moved
(``BuiltModel.quiet_nodes``).  The shorter of the two spans decides, and of two equally
long spans the one with more elements; if a direction that was given up could be the
shorter one, nothing is claimed.

Only linear static solves use this: inertia relief, buckling and nonlinear routes
do not check the mesh.
"""

from __future__ import annotations

import json
from collections import Counter
from itertools import chain
from typing import Any, Iterable

import numpy as np

# Elements between supporting lines, by the number of nodes of the shell element.
NEEDED = {3: 16, 4: 16, 6: 8, 8: 6}

_STEPS = 16  # cells walked from the start cell, each way
_PLAIN = 0.1  # degrees: the two sides of an edge, or the two halves of a cell, are in one plane
_BEND = 10.0  # degrees in the plane: a walk may bend no more
_JUNCTION = 30.0  # degrees between two of the planes that meet at a junction
_ACROSS = np.cos(np.radians(45.0))
_EQUAL = 1.0 + 1e-6  # spans within this ratio count as equally long
_LONGER = 1.02  # a direction given up is not the shorter one only when walked this much further

# How a walk goes on from one side of a cell, or how it ended.
_STEP, _CARRY, _UNKNOWN = range(3)


class MeshCheck:
    """The strips of one mesh; ask it per load case.  It says nothing at the ``quiet`` nodes."""

    def __init__(self, mesh: Any, quiet: Iterable[int] = ()) -> None:
        shells = mesh.shells
        self.ids = np.array(sorted(shells), dtype=np.int64)
        connectivity = [shells[key] for key in self.ids.tolist()]
        self.count = np.zeros(0, dtype=np.int64)
        self.low = np.zeros(0, dtype=bool)  # per shell: in a cell with too few across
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
        under, crossed = _beam_lines(mesh, node_ids, points, corners, placed, kinds)
        cells, members = _cells(points, corners, np.isin(kinds, (3, 6)), under)
        table = np.zeros(10, dtype=np.int64)
        for nodes, needed in NEEDED.items():
            table[nodes] = needed
        need = table[kinds[members[:, 0]]]
        second = members[:, 1] >= 0
        odd = crossed | _bowed(points, placed, offset, kinds, corners)
        odd |= np.logical_or.reduceat(silent[placed], offset)
        odd = odd[members[:, 0]] | second & odd[members[:, 1]]
        need[second] = np.maximum(need[second], table[kinds[members[second, 1]]])
        self.count, self.needed = _strips(points, cells, need, odd, under)
        self.cell = np.empty(len(self.ids), dtype=np.int64)  # per shell
        self.cell[members[:, 0]] = np.arange(len(members))
        self.cell[members[second, 1]] = np.flatnonzero(second)
        self.low = ((self.count > 0) & (self.count < self.needed))[self.cell]

    def coarse(self, loaded: Iterable[int]) -> dict[int, tuple[int, int]]:
        """Loaded element -> (elements across, elements needed), only where too few."""

        shell = self._loaded_coarse(loaded)
        if not len(shell):
            return {}
        cell = self.cell[shell]
        return dict(zip(self.ids[shell].tolist(), zip(self.count[cell].tolist(), self.needed[cell].tolist())))

    def worst(self, loaded: Iterable[int]) -> tuple[float, int, int, int] | None:
        """(ratio, across, needed, element) of the strip with fewest for what it needs."""

        shell = self._loaded_coarse(loaded)
        if not len(shell):
            return None
        cell = self.cell[shell]
        ratio = self.count[cell] / self.needed[cell]
        best = np.lexsort((self.ids[shell], ratio))[0]
        return (float(ratio[best]), int(self.count[cell[best]]), int(self.needed[cell[best]]),
                int(self.ids[shell[best]]))

    def _loaded_coarse(self, loaded: Iterable[int]) -> np.ndarray:
        """Where in ``ids`` the loaded shells with too few across are; looks only at the loaded ones."""

        loaded = np.fromiter(loaded, dtype=np.int64)
        if not len(self.low):
            return loaded[:0]
        at = np.minimum(np.searchsorted(self.ids, loaded), len(self.ids) - 1)
        return at[(self.ids[at] == loaded) & self.low[at]]


def warning_text(across: int, needed: int, element: int) -> str:
    return (
        "The mesh is too coarse for local plate bending stress under pressure: down to "
        f"{across} {'element' if across == 1 else 'elements'} between supporting lines (near element {element}), "
        f"about {needed} are needed. The local surface stress and von Mises there can be much too low. "
        "The panel buckling check does not depend on this."
    )


def loaded_shells(solver_case: Any, mesh: Any = None,
                  previews: dict[str, tuple[int, ...]] | None = None) -> set[int]:
    """The elements a solver load case presses on.

    ``pressure_loads`` with a non-zero value, and the elements of the pressures the
    builder assembled as nodal forces and noted (``build._note_pressure``) that do
    not cancel.  The prescribed ones are found on ``mesh``; ``previews`` keeps what
    was read from their bindings, so a series reads each of them once.

    Known limit: pressures given in different ways (on elements, prescribed, wave
    following) are looked at apart, so where one cancels another they still count.
    """

    from ..solve.build import LARGEST, pressure_notes

    noted = dict(pressure_notes(solver_case))
    loaded = _nonzero(getattr(solver_case, "pressure_loads", None) or {},
                      _ROUNDING * max(noted.pop(LARGEST, ()), default=0.0))
    waves = noted.get(None, ())
    if waves:
        ids, at = np.unique(np.concatenate([ids for ids, _ in waves]), return_inverse=True)
        loaded.update(ids[_remains(at, np.concatenate([values for _, values in waves]), len(ids))].tolist())
    prescribed = {binding: parts for binding, parts in noted.items() if binding is not None}
    if prescribed and mesh is not None:
        loaded.update(_prescribed(prescribed, mesh, {} if previews is None else previews))
    return loaded


_ROUNDING = 1e-12  # of the largest pressure that was added: what cancelled pressures can leave


def _nonzero(loads: Any, rounding: float = 0.0) -> set[int]:
    """The keys with a value that is not zero, nor the rounding of a sum."""

    try:
        values = np.fromiter(loads.values(), dtype=float, count=len(loads))
        return set(np.fromiter(loads, dtype=np.int64, count=len(loads))[np.abs(values) > rounding].tolist())
    except (TypeError, ValueError):  # values that are not plain numbers
        return {int(key) for key, value in loads.items() if np.any(np.asarray(value))}


def _prescribed(noted: dict, mesh: Any, previews: dict) -> set[int]:
    """The elements the bindings name whose corners all keep a force from the prescribed pressures.

    Only these contributions are summed, so other loads cannot bring back a cancelled
    pressure; histories that give equal and opposite forces cancel.  Pressures on
    different sets of elements are summed apart, since they also press on shared nodes:
    an element in more than one such set cannot be told and is left out.
    """

    scopes: dict[tuple[int, ...], list] = {}
    for binding, parts in noted.items():
        if binding not in previews:
            try:
                named = json.loads(binding).get("preview_element_ids") or ()
                previews[binding] = tuple(sorted(set(map(int, named))))
            except (AttributeError, TypeError, ValueError):  # it does not say where it presses
                previews[binding] = ()
        if previews[binding]:
            scopes.setdefault(previews[binding], []).extend(parts)
    times = Counter(chain.from_iterable(scopes))
    quads, tris = mesh.quads, mesh.tris  # ``mesh.shells`` copies them all, for every case
    pressed: set[int] = set()
    for scope, parts in scopes.items():
        nodes, at = np.unique(np.concatenate([ids for ids, _ in parts]), return_inverse=True)
        vectors = np.concatenate([values for _, values in parts])
        net = np.zeros((len(nodes), vectors.shape[1]))
        np.add.at(net, at, vectors)
        largest = np.zeros(len(nodes))
        np.maximum.at(largest, at, np.linalg.norm(vectors, axis=1))
        kept = set(nodes[np.linalg.norm(net, axis=1) > 1e-9 * largest].tolist())
        for key in scope:
            corners = tris[key][:3] if key in tris else quads.get(key, ())[:4]
            if times[key] == 1 and corners and kept.issuperset(corners):
                pressed.add(key)
    return pressed


def _remains(at: np.ndarray, values: np.ndarray, count: int) -> np.ndarray:
    """Whether the sum of the values of each index is more than rounding."""

    gross = np.bincount(at, np.abs(values), count)
    return np.abs(np.bincount(at, values, count)) > 1e-9 * gross


def stored_warning(summary: Any, index: int) -> str | None:
    """The warning of the displayed case in a result artifact's summary."""

    cases = summary.get("case_mesh_warnings")
    if not cases:
        return summary.get("mesh_warning")
    return cases[index] if 0 <= index < len(cases) else None


class CaseWarnings:
    """The warning of each load case on one model; the strips are built once.

    ``quiet`` are the nodes the built model says to keep silent about; None, when it
    does not know them, keeps silent altogether.
    A failed check is told as text: it never costs the solution.
    """

    def __init__(self, mesh: Any, quiet: Iterable[int] | None) -> None:
        self.mesh, self.quiet = mesh, quiet
        self._check: MeshCheck | None = None
        self.worst: tuple[float, str] | None = None  # over all cases asked for
        self.previews: dict[str, tuple[int, ...]] = {}
        self._last: tuple[frozenset[int], str | None] = (frozenset(), None)
        self._plain: tuple[Any, frozenset[int]] | None = None  # element pressure keys, all loaded

    def __call__(self, solver_case: Any) -> str | None:
        return self._tell(lambda: self._pressed(solver_case))

    def _pressed(self, solver_case: Any) -> Any:
        """:func:`loaded_shells`, without reading the same element pressures again."""

        from ..solve.build import LARGEST, pressure_notes

        loads = getattr(solver_case, "pressure_loads", None) or {}
        noted = pressure_notes(solver_case)
        plain = noted.keys() <= {LARGEST}
        if self._plain is not None and plain and loads.keys() == self._plain[0]:
            largest = max(noted.get(LARGEST, ()), default=0.0)
            try:
                if (min(map(abs, loads.values())) > _ROUNDING * largest) if largest else all(loads.values()):
                    return self._plain[1]
            except (TypeError, ValueError):  # values that are not plain numbers
                pass
        loaded = loaded_shells(solver_case, self.mesh, self.previews)
        if loads and plain and len(loaded) == len(loads):
            loaded = frozenset(loaded)
            self._plain = (dict.fromkeys(loads).keys(), loaded)
        return loaded

    def elements(self, loaded: Iterable[int]) -> str | None:
        """The warning for a pressure on these elements."""

        return self._tell(lambda: loaded if isinstance(loaded, (set, frozenset)) else set(loaded))

    def _tell(self, pressed: Any) -> str | None:
        try:
            loaded = pressed()
            if not loaded or self.quiet is None:
                return None
            if loaded is self._last[0] or loaded == self._last[0]:  # a series presses on the same elements case after case
                return self._last[1]
            if self._check is None:
                self._check = MeshCheck(self.mesh, self.quiet)
            found = self._check.worst(loaded)
            text = None if found is None else warning_text(*found[1:])
            self._last = (frozenset(loaded), text)
            if found is None:
                return None
            ratio = found[0]
        except Exception as exc:
            ratio, text = np.inf, (
                f"the mesh could not be checked for local plate bending stress ({type(exc).__name__}: {exc})")
        if self.worst is None or ratio < self.worst[0]:
            self.worst = (ratio, text)
        return text


# ----------------------------------------------------------------------
def _beam_lines(mesh, node_ids, points, corners, shell_nodes, kinds):
    """Keys of the shell sides a beam runs along, and the shells a beam crosses elsewhere.

    A beam runs along sides when both its ends, and every node of it that sits on a
    shell corner, follow shell sides.  Any other beam crosses each shell it lies in, is
    tied to by more than one node or passes over between its ties.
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
    tied: list[tuple[int, int]] = []
    coupled: list[int] = []
    for coupling in mesh.couplings.values():
        if hasattr(coupling, "beam_node"):
            coupled.append(coupling.beam_node)
            tied.extend((coupling.beam_node, node)
                        for node, weight in zip(coupling.plate_nodes, coupling.weights) if abs(weight) > 1e-12)
        else:
            coupled.append(coupling[0])
            tied.append((coupling[0], coupling[1]))
    table = np.unique(np.array(tied, dtype=np.int64).reshape(-1, 2), axis=0)  # a tie may be given twice
    direct = ~np.isin(along, np.array(coupled, dtype=np.int64))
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
    runs = (sits[first] >= 0) & (sits[last] >= 0)
    runs[beam[~follows]] = False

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
        lies = np.abs(np.einsum("ij,ij->i", normal, direction[shared.col])) <= _ACROSS
        crossed[shared.row[(shared.data >= 2) | lies]] = True

        # The way of these beams along the plating: through the plate nodes they are tied to.
        own = points[np.searchsorted(node_ids, along)]
        ties = np.bincount(position, minlength=len(along))
        way = own.copy()
        for axis in range(3):
            total = np.bincount(position, points[node, axis], len(along))
            way[ties > 0, axis] = total[ties > 0] / ties[ties > 0]
        shift = float(np.linalg.norm(way - own, axis=1)[~runs[owner]].max())
        step = np.flatnonzero((owner[:-1] == owner[1:]) & ~runs[owner[:-1]])
        # Between two ties the way is on the plating; elsewhere it may be off by as much as the ties.
        aside = np.where((ties[step] > 0) & (ties[step + 1] > 0), 0.0, shift)
        # Cells of about one size at a time: a few large ones would make every search wide.
        cells = points[corners]
        size_class = np.floor(np.log2(np.ptp(cells, axis=1).max(axis=1)))
        for one in np.unique(size_class):
            these = np.flatnonzero(size_class == one)
            crossed[these[_passed(cells[these], way[step], way[step + 1], aside)]] = True
    return np.sort(key[runs[beam]]), crossed


def _passed(cells, start, end, aside) -> np.ndarray:
    """The cells that the straight lines pass over or along, at most ``aside`` off their plane.

    All of them when that is many times their size: too many would have to be looked at.
    """

    from scipy.spatial import cKDTree

    passed = np.zeros(len(cells), dtype=bool)
    centre = cells.mean(axis=1)
    radius = np.linalg.norm(cells - centre[:, None], axis=2).max(axis=1)
    normal = _normal(cells)
    side = np.roll(cells, -1, axis=1) - cells
    outward = _unit(np.cross(side, normal[:, None]).reshape(-1, 3)).reshape(-1, 4, 3)
    outward *= np.where(np.einsum("ijk,ijk->ij", outward, cells - centre[:, None]) < 0.0, -1.0, 1.0)[:, :, None]
    if len(aside) and aside.max() > 6.0 * radius.max():
        return np.ones(len(cells), dtype=bool)
    # Pieces about as long as the cells, so that a long line has few cells to look at.
    length = np.linalg.norm(end - start, axis=1)
    parts = np.maximum(np.ceil(length / (4.0 * np.median(radius))), 1).astype(np.int64)
    line = np.repeat(np.arange(len(start)), parts)
    nth = np.arange(len(line)) - np.repeat(np.cumsum(parts) - parts, parts)
    way = ((end - start) / parts[:, None])[line]
    begin = start[line] + nth[:, None] * way
    aside = aside[line]
    tree = cKDTree(centre)
    reach = np.linalg.norm(way, axis=1) / 2 + radius.max() + aside
    amount = np.cumsum(tree.query_ball_point(begin + way / 2, reach, return_length=True)) // 200_000
    for some in np.split(np.arange(len(line)), np.flatnonzero(np.diff(amount)) + 1):
        a, d = begin[some], way[some]
        size = np.linalg.norm(d, axis=1)
        near = tree.query_ball_point(a + d / 2, reach[some])
        many = np.fromiter(map(len, near), dtype=np.int64, count=len(near))
        cell = np.fromiter(chain.from_iterable(near), dtype=np.int64, count=int(many.sum()))
        piece = np.repeat(np.arange(len(near)), many)
        a, d, size, off_plane = a[piece], d[piece], size[piece], aside[some][piece]
        lies = np.abs(np.einsum("ij,ij->i", normal[cell], d)) <= _ACROSS * size
        cell, a, d, size, off_plane = cell[lies], a[lies], d[lies], size[lies], off_plane[lies]
        # The part of the line between all four sides, a thousandth wider: along a side counts too.
        off = np.einsum("ijk,ijk->ij", outward[cell], a[:, None] - cells[cell]) - 1e-3 * radius[cell, None]
        rate = np.einsum("ijk,ik->ij", outward[cell], d)
        with np.errstate(divide="ignore", invalid="ignore"):
            at = -off / rate
        flat = np.abs(rate) <= 1e-12 * size[:, None]
        enters = np.where(rate < 0.0, at, 0.0)
        leaves = np.where(rate > 0.0, at, 1.0)
        enters[flat], leaves[flat] = 0.0, 1.0
        enter, leave = np.maximum(enters.max(axis=1), 0.0), np.minimum(leaves.min(axis=1), 1.0)
        middle = a + ((enter + leave) / 2)[:, None] * d
        height = np.abs(np.einsum("ij,ij->i", normal[cell], middle - centre[cell]))
        over = ~(flat & (off > 0.0)).any(axis=1) & ((leave - enter) * size > 1e-2 * radius[cell])
        passed[cell[over & (height <= off_plane + radius[cell])]] = True
    return passed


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
        # Equal longest edges give a triangle several candidates: mutual first choices pair.
        taken = np.zeros(len(tri), dtype=bool)
        for _ in range(3):
            free = ~(taken[a] | taken[b])
            a, ea, b, eb = a[free], ea[free], b[free], eb[free]
            if not len(a):
                break
            rank = np.arange(len(a))
            choice = np.full(len(tri), len(a), dtype=np.int64)
            np.minimum.at(choice, a, rank)
            np.minimum.at(choice, b, rank)
            mutual = np.flatnonzero((choice[a] == rank) & (choice[b] == rank))
            taken[a[mutual]] = taken[b[mutual]] = True
            partner[tri[a[mutual]]] = tri[b[mutual]]
            partner[tri[b[mutual]]] = tri[a[mutual]]
            opposite[tri[a[mutual]]] = ea[mutual]
            opposite[tri[b[mutual]]] = eb[mutual]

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


def _strips(points, cells, need, odd, under):
    """Per cell, elements across the deciding span (0: none) and elements needed."""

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
    clean = flat & ~odd & (np.abs(np.einsum("ij,ij->i", out[:, 0], out[:, 1])) <= _ACROSS)

    two = np.flatnonzero(count == 2)
    one_slot, two_slot = order[start[two]], order[start[two] + 1]
    twin = np.full(4 * number, -1, dtype=np.int64)
    twin[one_slot], twin[two_slot] = two_slot, one_slot
    turn = np.zeros(len(edges))
    turn[two] = _turn(points, edges[two] // len(points), edges[two] % len(points),
                      centre[one_slot // 4], centre[two_slot // 4])

    # Plates that meet at a junction, compared with the first of them.
    lead = normal[order[start] // 4]
    cosine = np.abs(np.einsum("ij,ij->i", normal[order // 4], lead[edge[order]]))
    apart = np.zeros(len(edges))
    np.maximum.at(apart, edge[order], np.degrees(np.arccos(np.clip(cosine, 0.0, 1.0))))

    # How a walk goes on over each side; later lines overrule earlier ones.
    action = np.full(4 * number, _UNKNOWN, dtype=np.int8)
    times = np.where(edge >= 0, count[edge], 0)
    shared = twin >= 0
    degrees = np.where(shared, turn[edge], 0.0)
    action[shared & (degrees < _PLAIN)] = _STEP
    action[(times > 2) & (apart[edge] >= _JUNCTION)] = _CARRY
    # A warped cell has no plane to meet others at an angle.
    warped = ~flat & (cells[:, 2] != cells[:, 3])
    action[(np.bincount(edge_of, warped[slot // 4], len(edges)) > 0)[edge]] = _UNKNOWN
    action[_among(keys, under)] = _CARRY
    clean &= ~(shared & (degrees >= _PLAIN) & (action != _CARRY)).reshape(number, 4).any(axis=1)
    over = np.flatnonzero(action == _STEP)
    action[over[~clean[twin[over] // 4]]] = _UNKNOWN

    end, steps, last, most = _walk(action, twin ^ 2, clean, out.reshape(-1, 3), need)

    # The two directions of each cell: sides 0 and 2, sides 1 and 3.
    across = 1 + steps[:, :2] + steps[:, 2:]
    needed = np.maximum(most[:, :2], most[:, 2:])
    # The width between the last sides, square to them: a crooked way there does not add to it.
    middle, rim = middle.reshape(-1, 3), _unit(side).reshape(-1, 3)
    way = middle[last[:, :2]] - middle[last[:, 2:]]
    width = (np.linalg.norm(np.cross(way, rim[last[:, :2]]), axis=2)
             + np.linalg.norm(np.cross(way, rim[last[:, 2:]]), axis=2)) / 2
    span = (end[:, :2] == _CARRY) & (end[:, 2:] == _CARRY)
    # A direction that was given up may be the shorter one, unless it was already walked further.
    usable = span & (span | (width > _LONGER * width[:, ::-1]))[:, ::-1]
    rank = np.where(usable, width, np.inf)
    equal = usable.all(axis=1) & (width.max(axis=1) <= _EQUAL * width.min(axis=1))
    pick = np.where(equal, np.argmax(across, axis=1), np.argmin(rank, axis=1))
    rows = np.arange(number)
    decides = usable[rows, pick] & clean
    return np.where(decides, across[rows, pick], 0), needed[rows, pick]


def _walk(action, following, clean, out, need):
    """For every side of every cell, how the walk over that side ends within ``_STEPS`` cells.

    Returns the end, the cells walked, the side it ended at and the largest need met.
    A walk that has not ended is unknown, like one that bends in the plane.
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
    for _ in range(_STEPS):
        live = live[action[last[live]] == _STEP]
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
