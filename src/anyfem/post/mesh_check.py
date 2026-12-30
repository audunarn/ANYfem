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
their one longest edge) it walks both ways in both directions, to a line that carries the
plate: a beam along the cell sides, fastened at least at every fourth one, or a junction where at least three plates meet,
two of them 30 degrees or more apart.
Supports and folds between two plates do not count as such lines.

A walk is given up at the edge of the plating, a fold, a warped, strongly skewed or
curved cell, a cell a beam crosses other than along its sides, an unpaired triangle, a
cell with a ``quiet`` node, and where the walking direction bends.  Quiet are the nodes
of supports, connections and welds between separate meshes, of curved faces, and those a built-in imperfection moved
(``BuiltModel.quiet_nodes``).  The shorter of the two spans decides, and of two equally
long spans the one with more of the elements it needs; if a direction that was given up could be the
shorter one, nothing is claimed.

A beam that does not follow the cell sides holds the plating only where it is fastened
to it; near one that lies along the plating nothing is said.  Prescribed (imported
OrcaWave) pressure is not checked.  A result has one warning, about its worst load case.

Only linear static solves use this: inertia relief, buckling and nonlinear routes
do not check the mesh.
"""

from __future__ import annotations

from itertools import chain, islice
from typing import Any, Iterable, Mapping

import numpy as np

# Elements between supporting lines, by the number of nodes of the shell element.
NEEDED = {3: 16, 4: 16, 6: 8, 8: 6}

_STEPS = 16  # cells walked from the start cell, each way
_PLAIN = 0.1  # degrees: the two sides of an edge, or the two halves of a cell, are in one plane
_BEND = 10.0  # degrees in the plane: a walk may bend no more
_JUNCTION = 30.0  # degrees between two of the planes that meet at a junction
_ACROSS = np.cos(np.radians(45.0))
_FASTENED = 4.0  # shell sides between two points where a beam along them is fastened to the plating
_EQUAL = 1.0 + 1e-6  # spans within this ratio count as equally long
_LONGER = 1.02  # a direction given up is not the shorter one only when walked this much further

# How a walk goes on from one side of a cell, or how it ended.
_STEP, _CARRY, _UNKNOWN = range(3)


class MeshCheck:
    """The strips of one mesh; ask it per load case.  It says nothing at the ``quiet`` nodes."""

    def __init__(self, mesh: Any, quiet: Iterable[int] = ()) -> None:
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
        count, needed = _strips(points, cells, need, odd, under)
        cell = np.empty(len(ids), dtype=np.int64)  # per shell
        cell[members[:, 0]] = np.arange(len(members))
        cell[members[second, 1]] = np.flatnonzero(second)
        count, needed = count[cell], needed[cell]
        low = np.flatnonzero((count > 0) & (count < needed))
        low = low[np.lexsort((ids[low], count[low] / needed[low]))]
        self.few = dict(zip(ids[low].tolist(), zip(count[low].tolist(), needed[low].tolist())))
        self._keys = np.sort(ids[low])
        self._rank = np.argsort(ids[low])  # of each key, its place in ``few``
        self._places: dict[int, tuple[Any, np.ndarray]] = {}

    def worst(self, pressures: Mapping[int, Any], limit: float = 0.0) -> int | None:
        """The element of the worst place among those with a pressure larger than ``limit``."""

        if 8 * len(pressures) < len(self.few):  # a small patch: look at its elements alone
            return min((key for key in filter(self.few.__contains__, pressures) if _presses(pressures[key], limit)),
                       key=lambda key: (self.few[key][0] / self.few[key][1], key), default=None)
        pressed = filter(pressures.__contains__, self.few)
        for key in islice(pressed, 64):
            if _presses(pressures[key], limit):
                return key
        if not _PLAIN_NUMBERS.issuperset(map(type, pressures.values())):
            return next((key for key in pressed if _presses(pressures[key], limit)), None)
        # Most are zero, as where load cases cancel: look at all sizes in one go.
        sizes = np.abs(np.fromiter(pressures.values(), dtype=float, count=len(pressures)))
        kept = np.fromiter(pressures, dtype=np.int64, count=len(pressures))[sizes > limit]
        return next(filter(set(kept.tolist()).__contains__, pressed), None) if len(kept) else None

    def worst_in_waves(self, waves: Iterable[tuple[Any, Any]]) -> int | None:
        """The element of the worst place where these (element ids, pressures) do not cancel."""

        waves = tuple(waves)
        if not waves or not self.few:
            return None
        at = np.concatenate([self._places_of(ids) for ids, _ in waves])
        values = np.concatenate([values for _, values in waves])
        size = len(self._keys)
        net = np.bincount(at, values, size + 1)[:size]
        gross = np.bincount(at, np.abs(values), size + 1)[:size]
        kept = np.flatnonzero(np.abs(net) > 1e-9 * gross)  # more than rounding
        return next(islice(self.few, int(kept[0]), None)) if len(kept) else None

    def pressed(self, pressures: Mapping[int, Any], limit: float, waves: Iterable[tuple[Any, Any]]):
        """Places in ``few``, ascending, and their pressures: one source of :meth:`worst_of_sources`."""

        some = {key: float(np.sum(pressures[key])) for key in filter(self.few.__contains__, pressures)
                if _presses(pressures[key], limit)}
        if not self.few:
            return np.empty(0, dtype=np.int64), np.empty(0)
        at = np.concatenate([self._look_up(tuple(some)), *(self._places_of(ids) for ids, _ in waves)])
        values = np.concatenate([np.fromiter(some.values(), dtype=float, count=len(some)),
                                 *(values for _, values in waves)])
        kept = np.flatnonzero((at < len(self.few)) & (values != 0.0))
        kept = kept[np.argsort(at[kept], kind="stable")]
        return at[kept], values[kept]

    def worst_of_sources(self, sources: Iterable[tuple[float, tuple[np.ndarray, np.ndarray]]]) -> int | None:
        """The element of the worst place where these (factor, pressed) do not cancel."""

        sources = [(factor, at, values) for factor, (at, values) in sources if len(at)]
        for stop in (512, len(self.few)) if sources else ():  # the worst places alone are nearly always enough
            cuts = [int(np.searchsorted(at, stop)) for _, at, _ in sources]
            at = np.concatenate([at[:cut] for (_, at, _), cut in zip(sources, cuts)])
            values = np.concatenate([factor * values[:cut] for (factor, _, values), cut in zip(sources, cuts)])
            kept = np.flatnonzero(np.abs(np.bincount(at, values, stop)) > 1e-9 * np.bincount(at, np.abs(values), stop))
            if len(kept):
                return next(islice(self.few, int(kept[0]), None))
        return None

    def _places_of(self, ids: Any) -> np.ndarray:
        """:meth:`_look_up`, once for the one object with element ids that all frames of a wave history share."""

        known = self._places.get(id(ids))
        if known is None:
            if len(self._places) >= 64:
                self._places.clear()
            known = self._places[id(ids)] = (ids, self._look_up(ids))  # kept with ``ids``: no other gets its id
        return known[1]

    def _look_up(self, ids: Any) -> np.ndarray:
        """The place in ``few`` of each element, and one past its end for the others."""

        asked = np.asarray(ids, dtype=np.int64)
        near = np.minimum(np.searchsorted(self._keys, asked), len(self._keys) - 1)
        return np.where(self._keys[near] == asked, self._rank[near], len(self._keys))


_PLAIN_NUMBERS = frozenset((bool, int, float, *(np.dtype(code).type for code in
                                                np.typecodes["AllInteger"] + np.typecodes["Float"] + "?")))
_PLAIN_IDS = frozenset(map(id, _PLAIN_NUMBERS))  # not even the hash of a type of the caller's is asked for


def plain(value: Any) -> bool:
    """Whether looking at this number, or array of numbers, runs no code of the caller's."""

    return id(type(value)) in _PLAIN_IDS or type(value) is np.ndarray and value.dtype.kind in "biuf"


def _presses(value: Any, limit: float) -> bool:
    if type(value) is np.ndarray:
        return plain(value) and bool(value.any())
    if type(value) is tuple or type(value) is list:
        return all(map(plain, value)) and any(value)
    return plain(value) and bool(abs(value) > limit)


def warning_text(across: int, needed: int, element: int) -> str:
    return (
        "The mesh is too coarse for local plate bending stress under pressure: down to "
        f"{across} {'element' if across == 1 else 'elements'} between supporting lines (near element {element}), "
        f"about {needed} are needed. The local surface stress and von Mises there can be much too low. "
        "The panel buckling check does not depend on this."
    )


def first_warning(labels: Iterable[str], warnings: Iterable[str | None]) -> str:
    """The line for the progress log about the first case of a block that has a warning."""

    return next(f"warning: case {label}: {text}" for label, text in zip(labels, warnings) if text)


_ROUNDING = 1e-12  # of the largest pressure that was added: what cancelled pressures can leave


class CaseWarnings:
    """The warning of each load case on one model; the strips are built once.

    A case presses on the elements of its ``pressure_loads`` and of the wave pressures the
    builder assembled as nodal forces and noted (``build._note_pressure``).  Prescribed
    (imported) nodal pressures are not known by element: they count as no pressure.  Known
    limit: the two kinds are looked at apart, so where one cancels the other they still count.

    ``quiet`` are the nodes the built model says to keep silent about; None, when it
    does not know them, keeps silent altogether.
    A failed check is told as text: it never costs the solution.
    """

    def __init__(self, mesh: Any, quiet: Iterable[int] | None) -> None:
        self.mesh, self.quiet = mesh, quiet
        self._check: MeshCheck | None = None
        self.worst: tuple[float, int, str] | None = None  # over all cases asked for

    def __call__(self, solver_case: Any) -> str | None:
        found = self.find(solver_case)
        return None if found is None else found[2]

    def find(self, solver_case: Any) -> tuple[float, int, str] | None:
        """(elements across for those needed, element, warning) of the worst place, or None.

        The least of several is the worst.
        """

        if self.quiet is None:
            return None
        try:
            loads, limit, waves = self._read(solver_case)
            if not loads and not waves:
                return None
            if self._check is None:
                self._check = MeshCheck(self.mesh, self.quiet)
            places = (self._check.worst(loads, limit),
                      self._check.worst_in_waves(waves))
            found = min(((across / needed, key, warning_text(across, needed, key)) for key in places
                         if key is not None for across, needed in (self._check.few[key],)), default=None)
        except Exception as exc:
            found = (np.inf, 0, _failed(exc))
        if found is not None and (self.worst is None or found[0] < self.worst[0]):
            self.worst = found
        return found

    @staticmethod
    def _read(solver_case: Any):
        from ..solve.build import LARGEST, pressure_notes

        loads = getattr(solver_case, "pressure_loads", None)
        notes = pressure_notes(solver_case)
        return (loads if type(loads) is dict else {},
                _ROUNDING * max(notes.get(LARGEST, ()), default=0.0), notes.get(None, ()))

    def source(self, solver_case: Any) -> Any:
        """What :meth:`combined` needs of one load source: what it presses on, or why that is not known."""

        if self.quiet is None:
            return None
        try:
            loads, limit, waves = self._read(solver_case)
            if not loads and not waves:
                return None
            if self._check is None:
                self._check = MeshCheck(self.mesh, self.quiet)
            found = self._check.pressed(loads, limit, waves)
            return found if len(found[0]) else None
        except Exception as exc:
            return _failed(exc)

    def combined(self, parts: Iterable[tuple[float, Any]]) -> str | None:
        """The warning where these (factor, source) press together, or None."""

        try:
            parts = [(factor, source) for factor, source in parts if source is not None and factor != 0.0]
            key = (None if self._check is None else
                   self._check.worst_of_sources(part for part in parts if type(part[1]) is tuple))
            if key is not None:
                return warning_text(*self._check.few[key], key)
            return next((source for _, source in parts if type(source) is str), None)
        except Exception as exc:
            return _failed(exc)


def _failed(exc: Exception) -> str:
    return f"the mesh could not be checked for local plate bending stress ({type(exc).__name__}: {exc})"


# ----------------------------------------------------------------------
def _beam_lines(mesh, node_ids, points, corners, shell_nodes, kinds):
    """Keys of the shell sides a beam runs along, and the shells a beam crosses elsewhere.

    A beam runs along sides when both its ends, and every node of it that sits on a
    shell corner, follow shell sides.  Any other beam, a pillar for instance, holds the
    plating only where it is fastened: it crosses the shells there.
    One that lies along the plating with both ends fastened to it crosses every shell in
    the ball around the plate nodes it is fastened to; its way there is not followed.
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
    # A straight beam does not follow a side that is curved in its plane.
    bent = _bent_sides(points, shell_nodes, kinds, corners)
    follows &= ~(_among(key, bent) & (lengths[beam] == 2))
    runs = (sits[first] >= 0) & (sits[last] >= 0)
    runs[beam[~follows]] = False
    ends_only = np.zeros(len(beams), dtype=bool)
    keys = key[runs[beam]]
    held_at = np.bincount(position, minlength=len(along)) > 0
    other = np.flatnonzero(~runs & held_at[first] & held_at[last])
    if len(other):
        found, longer, more, partly = _beside(
            mesh, other, beams, node_ids, points, corners, shell_nodes, kinds, keys, bent)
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
        rise = np.abs(np.einsum("ij,ij->i", normal, direction[shared.col]))
        cell = points[corners[shared.row]]
        cell = np.linalg.norm(np.roll(cell, -1, axis=1) - cell, axis=2).max(axis=1)  # its longest side
        # A brace that leaves the plating by more than a cell only stands on it.
        lies = (rise <= _ACROSS) & (rise * np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)[shared.col] <= cell)
        crossed[shared.row] = True

        along_plating = ~(runs | ends_only) & held_at[first] & held_at[last]
        along_plating[shared.col[~lies]] = False
        middle = ends.mean(axis=1)
        reach = np.zeros(len(beams))
        np.maximum.at(reach, owner[position], np.linalg.norm(points[node] - middle[owner[position]], axis=1))
        some = np.flatnonzero(along_plating & (reach > 0.0))
        crossed |= _within(points[corners], middle[some], reach[some])
    return np.sort(keys), crossed


def _beside(mesh, which, beams, node_ids, points, corners, shell_nodes, kinds, done, bent):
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
    tied = []
    for coupling in mesh.couplings.values():
        if hasattr(coupling, "beam_node"):
            tied.extend((coupling.beam_node, node, weight)
                        for node, weight in zip(coupling.plate_nodes, coupling.weights) if abs(weight) > 1e-12)
        else:
            tied.append((coupling[0], coupling[1], 1.0))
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
    inner = [(at, node) for at, one in enumerate(which.tolist()) for node in beams[one][1:-1]]
    if inner:
        at, node = np.array(inner, dtype=np.int64).T
        bow = np.linalg.norm(np.cross(points[np.searchsorted(node_ids, node)] - own[at, 0], way[at]), axis=1)
        good[at[bow > 1e-3 * length[at]]] = False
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
    for one, at in zip(walks.tolist(), begin.tolist()):
        passed = []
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
            if sum(high - low for _, low, high in passed) > _FASTENED * (1.0 + 1e-6):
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


def _within(cells, middle, reach) -> np.ndarray:
    """The cells that may come within ``reach`` of a ``middle``: a few too many, never too few."""

    from scipy.spatial import cKDTree

    centre = cells.mean(axis=1)
    radius = np.linalg.norm(cells - centre[:, None], axis=2).max(axis=1)
    within = np.zeros(len(cells), dtype=bool)
    # Balls of about one size at a time: then the nearest one is enough to look at.
    size = np.ceil(np.log2(reach))
    for one in np.unique(size):
        these = size == one
        within |= cKDTree(middle[these]).query(centre)[0] <= reach[these].max() + radius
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
    share = across / np.maximum(needed, 1)
    finer = np.where(share[:, 0] == share[:, 1], across[:, 1] > across[:, 0], share[:, 1] > share[:, 0])
    pick = np.where(equal, finer, np.argmin(rank, axis=1))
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
