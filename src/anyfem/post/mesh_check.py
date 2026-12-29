"""Is the mesh fine enough for the local bending stress of plates under pressure?

A plate between supporting lines bends locally under pressure, with the largest
stress at those lines.  Stress is recovered inside the elements, so with few
elements between the lines that peak is missed and the reported stress is too low,
while displacements can already be good.  This module only finds such places; it
changes no number.

The limits were measured on 2026-12-28 with flat plates clamped at all edges, side
ratio 1 to 4 and thickness 6 to 25 mm: with ``NEEDED`` elements across, the largest
reported von Mises stress was at most about 20 % below the converged one.

The method is a strip walk.  From every cell (a quadrilateral, or two triangles
sharing their longest edge) and in both its directions, neighbour by neighbour, until
a line that carries the plate (a beam, another plate, a fold, a support across the
plate) or something else (a free edge, curved plating, an unpaired triangle).  A
direction is a span only when both ends carry, and the shorter span decides.  Where
the walk cannot tell, nothing is claimed.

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

_STEPS = 16  # cells walked from the start cell, each way; a power of two
_PLAIN = 2.0  # degrees: the two sides of an edge are in one plane
_CURVED = 10.0  # degrees: from here a turn may be an isolated knuckle
_FOLD = 60.0 - 1e-6  # degrees: always a fold (a hexagonal tube of one element a side)
_OVERLAP = 150.0  # degrees: beyond this the two sides lie on each other, which is no corner
_HELD = 0.9  # of the direction across the plate that a support must hold
_ACROSS = np.cos(np.radians(45.0))

# How a walk goes on from one side of a cell.
_STEP, _CARRY, _FREE, _UNKNOWN, _NOEND, _BENT = range(6)


class MeshCheck:
    """The strips of one mesh with one set of supports; ask it per load case.

    ``supports`` holds, per entry, node ids and the global unit directions (one
    per row) in which those nodes cannot move.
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
        beams = _Beams(mesh, node_ids, points, corners)
        held = _Held(supports, node_ids, _middles(node_ids, flat, offset, kinds, corners))
        cells, members = _cells(points, corners, np.isin(kinds, (3, 6)), beams, held)
        self.members = members  # per cell: its one or two shells (-1: none)
        table = np.zeros(10, dtype=np.int64)
        for nodes, needed in NEEDED.items():
            table[nodes] = needed
        need = table[kinds[members[:, 0]]]
        second = members[:, 1] >= 0
        need[second] = np.maximum(need[second], table[kinds[members[second, 1]]])
        self.count, self.needed = _strips(points, cells, need, beams, held)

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


class Noted:
    """What the noted pressures of one mesh need, read once and not per load case."""

    def __init__(self, mesh: Any) -> None:
        self.mesh = mesh
        self._shells: Any = None
        self._corners: dict[int, tuple[int, ...]] = {}
        self._bindings: dict[str, tuple[int, ...]] = {}

    def preview(self, binding: str) -> tuple[int, ...]:
        """The elements a prescribed history says it presses on; none where it does not say."""

        found = self._bindings.get(binding)
        if found is None:
            try:
                found = tuple(int(key) for key in json.loads(binding).get("preview_element_ids") or ())
            except (AttributeError, TypeError, ValueError):
                found = ()
            self._bindings[binding] = found
        return found

    def pushed(self, element: int, nodes: set[int]) -> bool:
        """Whether every corner of the element is in ``nodes``."""

        corners = self._corners.get(element)
        if corners is None:
            if self._shells is None:
                self._shells = self.mesh.shells
            corners = self._corners[element] = (
                tuple(self.mesh.corners_of(element)) if element in self._shells else ())
        return bool(corners) and nodes.issuperset(corners)


def loaded_shells(solver_case: Any, mesh: Any = None, noted: Noted | None = None) -> set[int]:
    """The elements a solver load case presses on.

    ``pressure_loads`` with a non-zero value, and the elements the builder noted for
    the pressures it assembled as nodal forces (wave-following and prescribed).  A
    noted element counts only while each of its corners still has a force: loads may
    cancel.  Without a mesh the noted elements cannot be judged and are left out.
    """

    loaded = set()
    for key, value in (getattr(solver_case, "pressure_loads", None) or {}).items():
        if np.any(np.asarray(value)):
            loaded.add(int(key))
    named = set(getattr(solver_case, "_anyfem_pressure_shells", ()))
    bindings = getattr(solver_case, "_anyfem_pressure_bindings", ())
    if (named or bindings) and mesh is not None:
        noted = Noted(mesh) if noted is None else noted
        for binding in bindings:
            named.update(noted.preview(binding))
        forced = {int(node) for node, vector in solver_case.nodal_loads.items()
                  if np.any(np.asarray(vector)[:3])}
        loaded.update(key for key in named if noted.pushed(key, forced))
    return loaded


def stored_warning(summary: Any, index: int) -> str | None:
    """The warning of the displayed case in a result artifact's summary."""

    cases = summary.get("case_mesh_warnings")
    if not cases:
        return summary.get("mesh_warning")
    return cases[index] if 0 <= index < len(cases) else None


class CaseWarnings:
    """The warning of each load case on one model; the strips are built once.

    A failed check is told as text: it never costs the solution.
    """

    def __init__(self, project: Any, mesh: Any) -> None:
        self.project, self.mesh = project, mesh
        self._check: MeshCheck | None = None
        self.worst: tuple[float, str] | None = None  # over all cases asked for
        self.noted = Noted(mesh)

    def __call__(self, solver_case: Any) -> str | None:
        return self._tell(lambda: loaded_shells(solver_case, self.mesh, self.noted))

    def elements(self, loaded: Iterable[int]) -> str | None:
        """The warning for a pressure on these elements."""

        return self._tell(lambda: set(loaded))

    def _tell(self, pressed: Any) -> str | None:
        try:
            loaded = pressed()
            if not loaded:
                return None
            if self._check is None:
                from ..solve.build import support_directions

                self._check = MeshCheck(self.mesh, support_directions(self.project, self.mesh))
            found = self._check.worst(loaded)
            if found is None:
                return None
            ratio, text = found[0], warning_text(*found[1:])
        except Exception as exc:
            ratio, text = np.inf, (
                f"the mesh could not be checked for local plate bending stress ({type(exc).__name__}: {exc})")
        if self.worst is None or ratio < self.worst[0]:
            self.worst = (ratio, text)
        return text


# ----------------------------------------------------------------------
class _Beams:
    """Which plate corner nodes each beam element holds."""

    def __init__(self, mesh: Any, node_ids: np.ndarray, points: np.ndarray, corners: np.ndarray) -> None:
        self.size = len(node_ids)
        self.count = len(mesh.beams)
        lengths = np.fromiter(map(len, mesh.beams.values()), dtype=np.int64, count=self.count)
        along = np.fromiter(chain.from_iterable(mesh.beams.values()), dtype=np.int64, count=int(lengths.sum()))
        owner = np.repeat(np.arange(self.count), lengths)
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
        table = np.array(tied, dtype=np.int64).reshape(-1, 2)
        table = table[np.argsort(table[:, 0], kind="stable")]
        direct = ~np.isin(along, np.array(coupled, dtype=np.int64))
        low = np.searchsorted(table[:, 0], along, side="left")
        many = np.where(direct, 0, np.searchsorted(table[:, 0], along, side="right") - low)
        total = int(many.sum())
        at = np.repeat(low - np.cumsum(many) + many, many) + np.arange(total)
        position = np.concatenate((np.flatnonzero(direct), np.repeat(np.arange(len(along)), many)))
        held = np.concatenate((along[direct], table[at, 1]))
        plate = np.zeros(self.size, dtype=bool)
        plate[corners] = True
        node = np.minimum(np.searchsorted(node_ids, held), self.size - 1)
        keep = (node_ids[node] == held) & plate[node]
        self.row, self.node = owner[position[keep]], node[keep]
        touching = np.zeros(len(along), dtype=bool)
        touching[position[keep]] = True
        last = np.cumsum(lengths) - 1
        first = last - lengths + 1
        ends = np.searchsorted(node_ids, np.column_stack((along[first], along[last])))
        self.origin = points[ends[:, 0]]
        self.direction = points[ends[:, 1]] - points[ends[:, 0]]
        self.attached = touching[first] & touching[last]  # both ends on the plate
        self.keys = self.row * self.size + self.node

    def incidence(self, node: np.ndarray, other: np.ndarray, count: int):
        """Sparse nodes x ``count`` table of which node belongs to which."""

        from scipy.sparse import csr_matrix

        made = csr_matrix((np.ones(len(node), dtype=np.int32), (node, other)), shape=(self.size, count))
        made.data[:] = 1
        return made

    def on_one(self, first: np.ndarray, second: np.ndarray) -> np.ndarray:
        """Whether each pair of nodes is held by one and the same beam element."""

        if not self.count or not len(first):
            return np.zeros(len(first), dtype=bool)
        table = self.incidence(self.node, self.row, self.count)
        return np.asarray(table[first].multiply(table[second]).sum(axis=1)).ravel() > 0


class _Held:
    """What the supports hold: per node, and per side of a quadratic shell its middle node."""

    def __init__(self, supports: Sequence[tuple[Iterable[int], Any]], node_ids: np.ndarray,
                 middles: tuple[np.ndarray, np.ndarray]) -> None:
        self.size = len(node_ids)
        self.keys, self.middle = middles
        total = np.zeros((self.size, 3, 3))
        for nodes, directions in supports:
            nodes = np.fromiter(nodes, dtype=np.int64)
            directions = np.asarray(directions, dtype=float).reshape(-1, 3)
            at = np.searchsorted(node_ids, nodes[np.isin(nodes, node_ids)])
            np.add.at(total, at, directions.T @ directions)
        # Supports along global axes are already projectors once clipped; only others need the eigenvectors.
        diagonal = np.einsum("nii->ni", total)
        mixed = np.abs(total).sum(axis=(1, 2)) - np.abs(diagonal).sum(axis=1) > 0.0
        diagonal[~mixed] = diagonal[~mixed] > 0.0
        some = np.flatnonzero(mixed)
        if len(some):
            values, vectors = np.linalg.eigh(total[some])
            keep = vectors * (values > 1e-9)[:, None, :]
            total[some] = keep @ np.swapaxes(keep, 1, 2)
        self.projector = total  # on the translations fixed at each node

    def node(self, nodes: np.ndarray, normals: np.ndarray) -> np.ndarray:
        return np.einsum("ni,nij,nj->n", normals, self.projector[nodes], normals) >= _HELD - 1e-9

    def edge(self, first: np.ndarray, second: np.ndarray, normals: np.ndarray) -> np.ndarray:
        """Whether each edge is held across the plate at all of its nodes."""

        held = self.node(first, normals) & self.node(second, normals)
        if len(self.keys):
            key = np.minimum(first, second) * self.size + np.maximum(first, second)
            at = np.minimum(np.searchsorted(self.keys, key), len(self.keys) - 1)
            quadratic = np.flatnonzero(self.keys[at] == key)
            held[quadratic] &= self.node(self.middle[at[quadratic]], normals[quadratic])
        return held


def _middles(node_ids, flat, offset, kinds, corners) -> tuple[np.ndarray, np.ndarray]:
    """Sorted side keys of the quadratic shells, and the middle node of each."""

    size = len(node_ids)
    keys, middles = [np.empty(0, dtype=np.int64)], [np.empty(0, dtype=np.int64)]
    for nodes, sides in ((6, 3), (8, 4)):
        row = np.flatnonzero(kinds == nodes)
        for side in range(sides):
            first, second = corners[row, side], corners[row, (side + 1) % sides]
            keys.append(np.minimum(first, second) * size + np.maximum(first, second))
            middles.append(np.searchsorted(node_ids, flat[offset[row] + sides + side]))
    key, at = np.unique(np.concatenate(keys), return_index=True)
    return key, np.concatenate(middles)[at]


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


def _side_keys(corners, triangle, size) -> np.ndarray:
    """Per shell or cell, the four side keys (-1: no side)."""

    first = corners.copy()
    second = np.roll(corners, -1, axis=1)
    second[triangle, 2] = corners[triangle, 0]
    first[triangle, 3] = -1
    key = np.minimum(first, second) * size + np.maximum(first, second)
    return np.where((first >= 0) & (first != second), key, -1)


def _cells(points, corners, triangle, beams, held):
    """Corner nodes (-1: no fourth corner) and shells of every cell."""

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
        every = _side_keys(corners, triangle, size).ravel()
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
        fine &= ~beams.on_one(u, v)
        fine &= ~held.edge(u, v, normal)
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
    cells[triangle[index] & (partner[index] < 0), 3] = -1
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


def _strips(points, cells, need, beams, held):
    """Per cell, elements across the deciding span (0: none) and elements needed."""

    number = len(cells)
    size = len(points)
    single = cells[:, 3] < 0  # an unpaired triangle
    keys = _side_keys(cells, single, size).ravel()
    slot = np.flatnonzero(keys >= 0)  # a slot is one side of one cell: 4 * cell + side
    edges, edge_of, count = np.unique(keys[slot], return_inverse=True, return_counts=True)
    edge = np.full(4 * number, -1, dtype=np.int64)
    edge[slot] = edge_of
    order = slot[np.argsort(edge_of, kind="stable")]
    start = np.concatenate(([0], np.cumsum(count)[:-1]))
    ends = np.column_stack((edges // size, edges % size))

    xyz = points[np.where(cells < 0, cells[:, 2:3], cells)]
    normal = _unit(np.cross(xyz[:, 2] - xyz[:, 0], xyz[:, 3] - xyz[:, 1]))
    normal[single] = _unit(np.cross(xyz[single, 1] - xyz[single, 0], xyz[single, 2] - xyz[single, 0]))
    centre = xyz.mean(axis=1)
    centre[single] = xyz[single, :3].mean(axis=1)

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

    carried, crossing = _beam_lines(points, cells, single, beams, edge, len(edges))

    # How a walk goes on over each side; later lines overrule earlier ones.
    action = np.full(4 * number, _UNKNOWN, dtype=np.int8)
    times = np.where(edge >= 0, count[edge], 0)
    shared = twin >= 0
    degrees = np.where(shared, turn[edge], 0.0)
    action[shared & (degrees < _PLAIN)] = _STEP
    action[shared & (degrees >= _FOLD) & (degrees <= _OVERLAP)] = _CARRY
    # A knuckle carries when the next sides of both neighbours turn less than half as much.
    facing = (np.arange(4 * number) // 4) * 4 + (np.arange(4 * number) + 2) % 4
    next_turn = np.where(times[facing] == 2, degrees[facing], 0.0)
    next_turn[np.repeat(single, 4)] = np.inf
    knuckle = np.flatnonzero(shared & (degrees >= _CURVED) & (degrees < _FOLD))
    alone = (next_turn[knuckle] < degrees[knuckle] / 2) & (next_turn[twin[knuckle]] < degrees[knuckle] / 2)
    action[knuckle[alone]] = _CARRY
    action[times == 1] = _FREE
    n = normal[slot // 4]
    supported = held.edge(ends[edge[slot], 0], ends[edge[slot], 1], n)
    action[slot[supported]] = _CARRY
    junction = slot[times[slot] > 2]
    action[junction] = np.where(apart[edge[junction]] >= _CURVED, _CARRY, _UNKNOWN)
    action[slot[carried[edge[slot]]]] = _CARRY
    curved = shared & (degrees >= _PLAIN) & (action != _CARRY)

    # What a walk meets when it enters a cell over each side.
    middle = np.zeros((4 * number, 3))
    middle[slot] = (points[ends[edge[slot], 0]] + points[ends[edge[slot], 1]]) / 2
    paired = slot[~single[slot // 4]]
    way = np.zeros((4 * number, 3))
    way[paired] = middle[facing[paired]] - middle[paired]
    length = np.linalg.norm(way, axis=1)
    enter = np.where(np.repeat(single, 4), _UNKNOWN, _STEP).astype(np.int8)
    cell_of, beam_of = crossing
    crossed = np.zeros(number, dtype=bool)
    crossed[cell_of] = True
    reach = length.copy()  # what a walk that enters over a side still covers in that cell
    if len(cell_of):
        flat = normal[cell_of]
        direction = beams.direction[beam_of]
        direction = direction - np.einsum("ij,ij->i", direction, flat)[:, None] * flat
        # A beam that stands out of the plate is a point on it, not a line across it.
        lies = np.linalg.norm(direction, axis=1) > _ACROSS * np.linalg.norm(beams.direction[beam_of], axis=1)
        usable = beams.attached[beam_of] & lies & ~single[cell_of]
        for side in range(4):
            at = 4 * cell_of + side
            over = usable & (np.abs(np.einsum("ij,ij->i", _unit(way[at]), _unit(direction))) < _ACROSS)
            enter[at[~over & (enter[at] != _CARRY)]] = _UNKNOWN
            enter[at[over]] = _CARRY  # crossing any beam carries, whatever else crosses
        # How far across the cell the first of these beams lies.
        first = np.full(4 * number, np.inf)
        for side in range(4):
            at = 4 * cell_of + side
            below = np.einsum("ij,ij->i", np.cross(way[at], direction), flat)
            offset = np.einsum("ij,ij->i", np.cross(beams.origin[beam_of] - middle[at], direction), flat)
            over = usable & (np.abs(np.einsum("ij,ij->i", _unit(way[at]), _unit(direction))) < _ACROSS)
            over &= below != 0.0
            np.minimum.at(first, at[over], offset[over] / below[over])
        met = np.isfinite(first)
        reach[met] = np.clip(first[met], 0.0, 1.0) * length[met]

    end, walked, distance, most = _walk(action, enter, twin, facing, degrees, reach, np.repeat(need, 4))

    # The two directions of each cell: sides 0 and 2, sides 1 and 3.
    end = end.reshape(number, 4)
    walked = walked.reshape(number, 4)
    far = distance.reshape(number, 4)
    most = most.reshape(number, 4)
    across = 1 + walked[:, :2] + walked[:, 2:]
    total = length.reshape(number, 4)[:, :2] + far[:, :2] + far[:, 2:]
    needed = np.maximum(most[:, :2], most[:, 2:])
    span = (end[:, :2] == _CARRY) & (end[:, 2:] == _CARRY)
    open_ended = (end[:, :2] == _NOEND) | (end[:, 2:] == _NOEND)
    # A direction that did not end rules out a span longer than what was walked there.
    usable = span & ~(open_ended[:, ::-1] & (total > total[:, ::-1]))
    rank = np.where(usable, total, np.inf)
    pick = np.where(
        np.isclose(rank[:, 0], rank[:, 1], rtol=1e-9, atol=0.0),
        np.argmax(across, axis=1),
        np.argmin(rank, axis=1),
    )
    rows = np.arange(number)
    # Curved plating: the limits were not measured for it, so nothing is claimed there.
    bent = curved.reshape(number, 4).any(axis=1) | (end == _BENT).any(axis=1)
    decides = usable[rows, pick] & ~single & ~crossed & ~bent
    return np.where(decides, across[rows, pick], 0), needed[rows, pick]


def _walk(action, enter, twin, facing, degrees, length, need):
    """For every side of every cell, how the walk over that side ends within ``_STEPS`` cells.

    Returns the end, the cells walked, their length and the largest need met.  The
    steps are doubled (1, 2, 4 ... cells at a time) rather than taken one by one.
    """

    slots = len(action)
    sink = slots  # a walk that entered a cell crossed by a beam: it stops there, carried
    jump = np.arange(slots + 1)
    kind = np.append(action, np.int8(_CARRY))
    gain = np.zeros((3, slots + 1))  # cells, length, turn
    most = np.append(need, 0)
    over = np.flatnonzero(action == _STEP)
    entry = twin[over]
    meets = enter[entry]
    kind[over[meets == _UNKNOWN]] = _UNKNOWN
    counted = meets != _UNKNOWN
    over, entry, meets = over[counted], entry[counted], meets[counted]
    jump[over] = np.where(meets == _STEP, facing[entry], sink)
    gain[0, over] = 1.0
    gain[1, over] = length[entry]
    gain[2, over] = degrees[over]
    most[over] = np.maximum(most[over], need[entry])
    for _ in range(_STEPS.bit_length() - 1):
        gain += gain.take(jump, axis=1)
        most = np.maximum(most, most[jump])
        jump = jump[jump]
    end = kind[jump[:slots]]
    end[end == _STEP] = _NOEND
    end[gain[2, :slots] > _CURVED] = _BENT  # many small turns add up to a curve
    return end, gain[0, :slots].astype(np.int64), gain[1, :slots], most[:slots]


def _beam_lines(points, cells, single, beams, edge, edges):
    """Edges under a beam, and the (cell, beam) pairs where a beam crosses a cell."""

    carried = np.zeros(edges, dtype=bool)
    nothing = np.empty(0, dtype=np.int64)
    if not beams.count:
        return carried, (nothing, nothing)
    present = cells >= 0
    of_cells = beams.incidence(cells[present], np.nonzero(present)[0], len(cells))
    shared = (of_cells.T @ beams.incidence(beams.node, beams.row, beams.count)).tocoo()
    two = shared.data >= 2
    cell, beam = shared.row[two].astype(np.int64), shared.col[two].astype(np.int64)
    if not len(cell):
        return carried, (nothing, nothing)
    member = (cells[cell] >= 0) & np.isin(beam[:, None] * beams.size + cells[cell], beams.keys)
    held = member.sum(axis=1)
    diagonal = (held == 2) & ~single[cell] & ((member[:, 0] & member[:, 2]) | (member[:, 1] & member[:, 3]))
    crossed = (held >= 3) | diagonal

    following = np.roll(member, -1, axis=1)
    following[single[cell], 2] = member[single[cell], 0]
    side = member & following
    # Only a beam that runs along a side lies under it, not one tied to both its ends at one point.
    after = np.roll(cells[cell], -1, axis=1)
    after[single[cell], 2] = cells[cell[single[cell]], 0]
    run = _unit(points[after] - points[cells[cell]])
    side &= np.abs(np.einsum("nki,ni->nk", run, _unit(beams.direction[beam]))) >= _ACROSS - 1e-9
    edge_at = edge.reshape(len(cells), 4)[cell]
    code = beam[:, None] * edges + edge_at
    # A side of a cell the same beam crosses is not under it: the beam runs beside it.
    beside = code[crossed][edge_at[crossed] >= 0]
    under = side & ~crossed[:, None] & (edge_at >= 0)
    carried[edge_at[under & ~np.isin(code, beside)]] = True
    return carried, (cell[crossed], beam[crossed])
