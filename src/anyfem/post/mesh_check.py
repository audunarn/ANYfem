"""Is the mesh fine enough for the local bending stress of plates under pressure?

A plate between supporting lines bends locally under pressure, with the largest
stress at those lines.  Stress is recovered inside the elements, so with few
elements between the lines that peak is missed and the reported stress is too low,
while displacements can already be good.  This module only finds such places; it
changes no number.

The limits were measured on 2026-12-28 with flat plates clamped at all edges, side
ratio 1 to 4 and thickness 6 to 25 mm: with ``NEEDED`` elements across, the largest
reported von Mises stress was at most about 20 % below the converged one.

It speaks only for flat, regular plating between clear supporting lines, and is
silent everywhere else.  From every cell (a quadrilateral, or two triangles sharing
their longest edge) it walks both ways in both directions, to a line that carries the
plate: a beam along the cell sides, another plate, a fold, a support across the plate.
A walk is given up at a warped, strongly skewed or curved cell, at a cell a beam
crosses other than along its sides, at an unpaired triangle, and where the walking
direction bends.  The shorter of the two spans decides, and of two equally long
spans the one with more elements; if a direction that was given up could be the
shorter one, nothing is claimed.

Only linear static solves use this: inertia relief, buckling and nonlinear routes
do not check the mesh.
"""

from __future__ import annotations

import json
from itertools import chain
from typing import Any, Iterable, Sequence

import numpy as np

# Elements between supporting lines, by the number of nodes of the shell element.
NEEDED = {3: 16, 4: 16, 6: 8, 8: 6}

_STEPS = 16  # cells walked from the start cell, each way
_PLAIN = 2.0  # degrees: the two sides of an edge, or the two halves of a cell, are in one plane
_CURVED = 10.0  # degrees: from here a turn may be an isolated knuckle; a walk may bend no more
_JUNCTION = 30.0  # degrees between two of the planes that meet at a junction
_FOLD = 60.0 - 1e-6  # degrees: always a fold (a hexagonal tube of one element a side)
_OVERLAP = 150.0  # degrees: beyond this the two sides lie on each other, which is no corner
_HELD = 0.9  # of the direction across the plate that a support must hold
_ACROSS = np.cos(np.radians(45.0))
_EQUAL = 1.0 + 1e-6  # spans within this ratio count as equally long
_LONGER = 1.02  # a direction given up is not the shorter one only when walked this much further

# How a walk goes on from one side of a cell, or how it ended.
_STEP, _CARRY, _FREE, _UNKNOWN, _BENT = range(5)


class MeshCheck:
    """The strips of one mesh with one set of supports; ask it per load case.

    ``supports`` holds, per place that is held, node ids and the global unit
    directions (one per row, or such rows per node) in which those nodes cannot move.
    """

    def __init__(self, mesh: Any, supports: Sequence[tuple[Iterable[int], Any]] = ()) -> None:
        shells = mesh.shells
        self.ids = np.array(sorted(shells), dtype=np.int64)
        connectivity = [shells[key] for key in self.ids.tolist()]
        self.count = np.zeros(0, dtype=np.int64)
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
        middles, bowed = _middles(node_ids, points, flat, offset, kinds, corners)
        under, crossed = _beam_lines(mesh, node_ids, points, corners, np.searchsorted(node_ids, flat))
        held = _Held(supports, node_ids, middles)
        cells, members = _cells(points, corners, np.isin(kinds, (3, 6)), under, held)
        self.members = members  # per cell: its one or two shells (-1: none)
        table = np.zeros(10, dtype=np.int64)
        for nodes, needed in NEEDED.items():
            table[nodes] = needed
        need = table[kinds[members[:, 0]]]
        second = members[:, 1] >= 0
        odd = bowed | crossed
        odd = odd[members[:, 0]] | second & odd[members[:, 1]]
        need[second] = np.maximum(need[second], table[kinds[members[second, 1]]])
        self.count, self.needed = _strips(points, cells, need, odd, under, held)

    def coarse(self, loaded: Iterable[int]) -> dict[int, tuple[int, int]]:
        """Loaded element -> (elements across, elements needed), only where too few."""

        cell, element = self._loaded_coarse(loaded)
        found: dict[int, tuple[int, int]] = {}
        for index, ids in zip(cell.tolist(), element.tolist()):
            for key in ids:
                if key >= 0:
                    found[key] = (int(self.count[index]), int(self.needed[index]))
        return found

    def worst(self, loaded: Iterable[int]) -> tuple[float, int, int, int] | None:
        """(ratio, across, needed, element) of the strip with fewest for what it needs."""

        cell, element = self._loaded_coarse(loaded)
        if not len(cell):
            return None
        ratio = self.count[cell] / self.needed[cell]
        first = np.where(element >= 0, element, np.iinfo(np.int64).max).min(axis=1)
        best = np.lexsort((first, ratio))[0]
        return (float(ratio[best]), int(self.count[cell[best]]), int(self.needed[cell[best]]), int(first[best]))

    def _loaded_coarse(self, loaded: Iterable[int]) -> tuple[np.ndarray, np.ndarray]:
        """The too coarse cells with a loaded shell, and those shells' ids per cell."""

        if not len(self.count):
            return np.empty(0, dtype=np.int64), np.empty((0, 2), dtype=np.int64)
        mask = np.isin(self.ids, np.fromiter(loaded, dtype=np.int64))
        element = np.where((self.members >= 0) & mask[self.members], self.ids[self.members], -1)
        cell = np.flatnonzero((self.count > 0) & (self.count < self.needed) & (element >= 0).any(axis=1))
        return cell, element[cell]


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

    Only these contributions are summed, so other loads cannot bring back a
    cancelled pressure; histories that give equal and opposite forces cancel.
    """

    named: set[int] = set()
    for binding in noted:
        if binding not in previews:
            try:
                previews[binding] = tuple(map(int, json.loads(binding).get("preview_element_ids") or ()))
            except (AttributeError, TypeError, ValueError):  # it does not say where it presses
                previews[binding] = ()
        named.update(previews[binding])
    if not named:
        return named
    parts = [part for some in noted.values() for part in some]
    nodes, at = np.unique(np.concatenate([ids for ids, _ in parts]), return_inverse=True)
    vectors = np.concatenate([values for _, values in parts])
    net = np.zeros((len(nodes), vectors.shape[1]))
    np.add.at(net, at, vectors)
    largest = np.zeros(len(nodes))
    np.maximum.at(largest, at, np.linalg.norm(vectors, axis=1))
    kept = set(nodes[np.linalg.norm(net, axis=1) > 1e-9 * largest].tolist())
    shells = mesh.shells
    return {key for key in named
            if key in shells and kept.issuperset(shells[key][:3 if len(shells[key]) in (3, 6) else 4])}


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

    ``supports`` are those the model was built with; without them, the project's.
    A failed check is told as text: it never costs the solution.
    """

    def __init__(self, project: Any, mesh: Any, supports: Iterable[Any] | None = None) -> None:
        self.project, self.mesh, self.supports = project, mesh, supports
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
            if not loaded:
                return None
            if loaded is self._last[0] or loaded == self._last[0]:  # a series presses on the same elements case after case
                return self._last[1]
            if self._check is None:
                from ..solve.build import support_directions

                self._check = MeshCheck(self.mesh, support_directions(self.project, self.mesh, self.supports))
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
def _beam_lines(mesh, node_ids, points, corners, shell_nodes):
    """Keys of the shell sides a beam runs along, and the shells a beam crosses elsewhere.

    A beam runs along sides when both its ends, and every node of it that sits on a
    shell corner, follow shell sides.  Any other beam crosses each shell it lies in or
    is tied to by more than one corner.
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
    follows = np.isin(key, _side_keys(corners, size))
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

        shells = np.repeat(np.arange(len(corners)), 4)
        shared = (member(shells, corners.ravel(), (len(corners), size))
                  @ member(node[stray], owner[position[stray]], (size, len(beams)))).tocoo()
        normal = _normal(points[corners[shared.row]])
        lies = np.abs(np.einsum("ij,ij->i", normal, direction[shared.col])) <= _ACROSS
        crossed[shared.row[(shared.data >= 2) | lies]] = True
    return np.unique(key[runs[beam]]), crossed


class _Held:
    """What the supports hold: per node, and per side of a shell within one support."""

    def __init__(self, supports: Sequence[tuple[Iterable[int], Any]], node_ids: np.ndarray,
                 middles: tuple[np.ndarray, np.ndarray]) -> None:
        self.size, self.groups = len(node_ids), max(len(supports), 1)
        self.sides, self.middle = middles
        self.keys = np.empty(0, dtype=np.int64)  # node * groups + support, sorted
        self.held = np.zeros((0, 3, 3))  # on the translations that support fixes there
        self.projector = np.zeros((self.size, 3, 3))  # on those that all supports fix at each node
        if not len(supports):
            return
        nodes = [np.fromiter(nodes, dtype=np.int64) for nodes, _ in supports]
        many = [len(some) for some in nodes]
        group = np.repeat(np.arange(len(nodes)), many)
        nodes = np.concatenate(nodes)
        rows = [np.asarray(directions, dtype=float) for _, directions in supports]
        fixed = np.empty((len(nodes), 3, 3))
        start = 0
        for some, count in zip(rows, many):
            fixed[start:start + count] = np.swapaxes(some, -1, -2) @ some
            start += count
        known = np.isin(nodes, node_ids)
        at = np.searchsorted(node_ids, nodes[known])
        self.keys, entry = np.unique(at * self.groups + group[known], return_inverse=True)
        self.held = np.zeros((len(self.keys), 3, 3))
        np.add.at(self.held, entry, fixed[known])
        self.held = _projectors(self.held)
        np.add.at(self.projector, self.keys // self.groups, self.held)
        self.projector = _projectors(self.projector)

    def node(self, nodes: np.ndarray, normals: np.ndarray) -> np.ndarray:
        return np.einsum("ni,nij,nj->n", normals, self.projector[nodes], normals) >= _HELD - 1e-9

    def _by(self, group: np.ndarray, nodes: np.ndarray, normals: np.ndarray) -> np.ndarray:
        """Whether that support holds each node across the plate."""

        key = nodes * self.groups + group
        at = np.minimum(np.searchsorted(self.keys, key), len(self.keys) - 1)
        across = np.einsum("ni,nij,nj->n", normals, self.held[at], normals)
        return (self.keys[at] == key) & (across >= _HELD - 1e-9)

    def whole(self, cells: np.ndarray, normals: np.ndarray) -> np.ndarray:
        """Whether one support holds all corners of each cell across the plate: it does not bend."""

        held = np.zeros(len(cells), dtype=bool)
        start = np.searchsorted(self.keys, cells[:, 0] * self.groups)
        supports = np.searchsorted(self.keys, (cells[:, 0] + 1) * self.groups) - start
        for number in range(supports.max(initial=0)):
            row = np.flatnonzero((supports > number) & ~held)
            group = self.keys[start[row] + number] % self.groups
            for corner in range(cells.shape[1]):
                fine = self._by(group, cells[row, corner], normals[row])
                row, group = row[fine], group[fine]
            held[row] = True
        return held

    def edge(self, first: np.ndarray, second: np.ndarray, normals: np.ndarray) -> np.ndarray:
        """Whether one support holds each edge across the plate at all of its nodes.

        Two supports that each hold one end, such as posts, do not hold what is between.
        """

        held = np.zeros(len(first), dtype=bool)
        start = np.searchsorted(self.keys, first * self.groups)
        supports = np.searchsorted(self.keys, (first + 1) * self.groups) - start
        side = np.minimum(first, second) * self.size + np.maximum(first, second)
        at = np.searchsorted(self.sides, side, side="left")
        many = np.searchsorted(self.sides, side, side="right") - at
        for number in range(supports.max(initial=0)):
            edge = np.flatnonzero((supports > number) & ~held)
            group = self.keys[start[edge] + number] % self.groups
            whole = self._by(group, first[edge], normals[edge]) & self._by(group, second[edge], normals[edge])
            edge, group = edge[whole], group[whole]
            for step in range(many[edge].max(initial=0)):  # shells that meet there may have separate middle nodes
                more = many[edge] > step
                fine = ~more
                fine[more] = self._by(group[more], self.middle[at[edge[more]] + step], normals[edge[more]])
                edge, group = edge[fine], group[fine]
            held[edge] = True
        return held


def _projectors(total: np.ndarray) -> np.ndarray:
    """The projectors on the ranges of these sums of projectors."""

    # Supports along global axes are already projectors once clipped; only others need the eigenvectors.
    diagonal = np.einsum("nii->ni", total)
    mixed = np.abs(total).sum(axis=(1, 2)) - np.abs(diagonal).sum(axis=1) > 0.0
    diagonal[~mixed] = diagonal[~mixed] > 0.0
    some = np.flatnonzero(mixed)
    if len(some):
        values, vectors = np.linalg.eigh(total[some])
        keep = vectors * (values > 1e-9)[:, None, :]
        total[some] = keep @ np.swapaxes(keep, 1, 2)
    return total


def _middles(node_ids, points, flat, offset, kinds, corners):
    """Side keys of the quadratic shells, sorted, with every distinct middle node of each,
    and the shells a middle node lies out of the plane of."""

    size = len(node_ids)
    pairs = [np.empty((0, 2), dtype=np.int64)]
    bowed = np.zeros(len(kinds), dtype=bool)
    for nodes, sides in ((6, 3), (8, 4)):
        row = np.flatnonzero(kinds == nodes)
        for side in range(sides):
            first, second = corners[row, side], corners[row, (side + 1) % sides]
            middle = np.searchsorted(node_ids, flat[offset[row] + sides + side])
            pairs.append(np.column_stack(
                (np.minimum(first, second) * size + np.maximum(first, second), middle)))
            rise = np.einsum("ij,ij->i", points[middle] - points[first], _normal(points[corners[row]]))
            half = np.linalg.norm(points[second] - points[first], axis=1) / 2
            bowed[row] |= np.abs(rise) > np.tan(np.radians(_PLAIN)) * half
    pairs = np.concatenate(pairs)
    pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
    new = np.ones(len(pairs), dtype=bool)
    new[1:] = (pairs[1:] != pairs[:-1]).any(axis=1)
    return (pairs[new, 0], pairs[new, 1]), bowed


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


def _side_keys(corners, size) -> np.ndarray:
    """The four side keys per shell or cell (-1: no side; a triangle repeats its third corner)."""

    after = np.roll(corners, -1, axis=1)
    return np.where(corners != after, np.minimum(corners, after) * size + np.maximum(corners, after), -1)


def _cells(points, corners, triangle, under, held):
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
        normal = _unit(np.cross(points[v] - points[u], centre[a] - points[u]))
        fine = _turn(points, u, v, centre[a], centre[b]) < _PLAIN
        fine &= ~np.isin(key[a, ea], under)
        # Held at both ends is a support along it, but not where it cuts the corner of two held sides.
        apex = np.roll(corners[tri][:, :3], 1, axis=1)  # opposite each local edge
        fine &= ~held.edge(u, v, normal) | held.node(apex[a, ea], normal) | held.node(apex[b, eb], normal)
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


def _strips(points, cells, need, odd, under, held):
    """Per cell, elements across the deciding span (0: none) and elements needed."""

    number = len(cells)
    keys = _side_keys(cells, len(points)).ravel()
    slot = np.flatnonzero(keys >= 0)  # a slot is one side of one cell: 4 * cell + side
    edges, edge_of, count = np.unique(keys[slot], return_inverse=True, return_counts=True)
    edge = np.full(4 * number, -1, dtype=np.int64)
    edge[slot] = edge_of
    order = slot[np.argsort(edge_of, kind="stable")]
    start = np.concatenate(([0], np.cumsum(count)[:-1]))
    ends = np.column_stack((edges // len(points), edges % len(points)))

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
    turn[two] = _turn(points, ends[two, 0], ends[two, 1], centre[one_slot // 4], centre[two_slot // 4])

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
    action[shared & (degrees >= _FOLD) & (degrees <= _OVERLAP)] = _CARRY
    # A knuckle carries when the next sides of both neighbours turn less than half as much.
    facing = np.arange(4 * number) ^ 2
    next_turn = np.where(times[facing] == 2, degrees[facing], 0.0)
    next_turn[np.repeat(~flat, 4)] = np.inf
    knuckle = np.flatnonzero(shared & (degrees >= _CURVED) & (degrees < _FOLD))
    alone = (next_turn[knuckle] < degrees[knuckle] / 2) & (next_turn[twin[knuckle]] < degrees[knuckle] / 2)
    action[knuckle[alone]] = _CARRY
    action[(times > 2) & (apart[edge] >= _JUNCTION)] = _CARRY
    # A warped cell has no plane to fold or meet at an angle.
    warped = ~flat & (cells[:, 2] != cells[:, 3])
    action[(np.bincount(edge_of, warped[slot // 4], len(edges)) > 0)[edge]] = _UNKNOWN
    action[times == 1] = _FREE
    supported = held.edge(ends[edge[slot], 0], ends[edge[slot], 1], normal[slot // 4])
    action[slot[supported]] = _CARRY
    action[np.isin(keys, under)] = _CARRY
    clean &= ~(shared & (degrees >= _PLAIN) & (action != _CARRY)).reshape(number, 4).any(axis=1)
    over = np.flatnonzero(action == _STEP)
    action[over[~clean[twin[over] // 4]]] = _UNKNOWN

    end, steps, last, most = _walk(action, facing[twin], clean, out.reshape(-1, 3), normal, need)

    # The two directions of each cell: sides 0 and 2, sides 1 and 3.
    across = 1 + steps[:, :2] + steps[:, 2:]
    needed = np.maximum(most[:, :2], most[:, 2:])
    # The width between the last sides, square to them: a crooked way there does not add to it.
    middle, rim = middle.reshape(-1, 3), _unit(side).reshape(-1, 3)
    way = middle[last[:, :2]] - middle[last[:, 2:]]
    width = (np.linalg.norm(np.cross(way, rim[last[:, :2]]), axis=2)
             + np.linalg.norm(np.cross(way, rim[last[:, 2:]]), axis=2)) / 2
    span = (end[:, :2] == _CARRY) & (end[:, 2:] == _CARRY)
    settled = span | (end[:, :2] == _FREE) | (end[:, 2:] == _FREE)
    # A direction that was given up may be the shorter one, unless it was already walked further.
    usable = span & (settled | (width > _LONGER * width[:, ::-1]))[:, ::-1]
    rank = np.where(usable, width, np.inf)
    equal = usable.all(axis=1) & (width.max(axis=1) <= _EQUAL * width.min(axis=1))
    pick = np.where(equal, np.argmax(across, axis=1), np.argmin(rank, axis=1))
    rows = np.arange(number)
    decides = usable[rows, pick] & clean & ~(end == _BENT).any(axis=1) & ~held.whole(cells, normal)
    return np.where(decides, across[rows, pick], 0), needed[rows, pick]


def _walk(action, following, clean, out, normal, need):
    """For every side of every cell, how the walk over that side ends within ``_STEPS`` cells.

    Returns the end, the cells walked, the side it ended at and the largest need met.
    A walk that has not ended is unknown, like one that bends in the plane; one that
    leaves the plane shows curved plating.
    """

    limit = np.cos(np.radians(_CURVED))
    owner = np.arange(len(action)) // 4

    def cosines(one, two):  # between the planes, and between the ways
        return (np.abs(np.einsum("ij,ij->i", normal.take(owner[one], axis=0), normal.take(owner[two], axis=0))),
                np.einsum("ij,ij->i", out.take(one, axis=0), out.take(two, axis=0)))

    over = np.flatnonzero(action == _STEP)
    straight = np.ones(len(action), dtype=bool)  # a step that turns nothing needs no look back at the start
    straight[over] = np.minimum(*cosines(over, following[over])) > 1.0 - 1e-9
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
            plane, way = cosines(live[look], to[look])
            end[live[look]] = np.where(plane < limit, _BENT, np.where(way < limit, _UNKNOWN, -1))
            on = end[live] < 0
            live, to = live[on], to[on]
        last[live] = to
        steps[live] += 1
        most[live] = np.maximum(most[live], need[owner[to]])
    ended = end < 0
    end[ended] = action[last[ended]]
    end[end == _STEP] = _UNKNOWN
    return tuple(values.reshape(-1, 4) for values in (end, steps, last, most))
