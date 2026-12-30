"""The coarse-mesh check against counts taken from the beam positions a deck was made from.

Nothing here uses the check's own geometry: a random rectangular deck knows between
which lines each of its elements lies.  A clean deck must give exactly those counts; a
damaged one must per element give a count that is true and too few, or nothing.
"""

from __future__ import annotations

import numpy as np
import pytest

from anymesher.mesh import Coupling, Mesh

from anyfem.post.mesh_check import MeshCheck

DAMAGES = ("warped", "shifted", "tied", "duplicate", "point")
# The measured limits, written out here: the elements needed, by the number of nodes.
NEEDS = {3: 16, 4: 16, 6: 8, 8: 6}
LEAST = {3: 4, 4: 4, 6: 4, 8: 2}  # along the longer of two spans


class Deck:
    """Cells between random lines; every array is indexed (column, row)."""

    def __init__(self, seed: int) -> None:
        self.rng = rng = np.random.default_rng(seed)
        self.nodes = int(rng.choice([3, 4, 6, 8]))
        both = rng.random() < 0.5
        self.lines, self.at, self.edges = [], [], []
        for axis in range(2):
            bays = int(rng.integers(1, 5)) if both or axis == 0 else 1
            cells = [int(rng.integers(1, 9 if bays > 1 else 17)) for _ in range(bays)]
            if sum(cells) == 1:
                cells = [2]
            steps = [rng.uniform(0.7, 1.3, n) * rng.uniform(0.5, 1.5) for n in cells]
            self.at.append(np.concatenate(([0.0], np.cumsum(np.concatenate(steps)))) * rng.uniform(0.2, 2.0))
            kind = [str(rng.choice(["beam", "clamp", "free"], p=[0.45, 0.35, 0.2])) for _ in range(2)]
            self.edges.append(kind)
            stations = np.concatenate(([0], np.cumsum(cells)))
            keep = [kind[0] == "beam"] + [True] * (len(stations) - 2) + [kind[1] == "beam"]
            self.lines.append(stations[np.array(keep)])
        self.shape = tuple(len(at) - 1 for at in self.at)
        self.point = {}  # (2 i, 2 j) -> plane position; odd ones are middle nodes
        for i in range(2 * self.shape[0] + 1):
            for j in range(2 * self.shape[1] + 1):
                self.point[i, j] = np.array([self._half(0, i), self._half(1, j), 0.0])
        self.extra: list = []  # beams the damage adds: per beam two ends (position, tied corners, weights)
        self.twice: list = []  # cells that get a second sheet
        self.size = min(np.diff(at).min() for at in self.at)

    def _half(self, axis, index):
        at = self.at[axis]
        return (at[index // 2] + at[(index + 1) // 2]) / 2

    def expected(self, cell):
        """The worst of ``shortfalls`` at a cell, or None."""

        return min(self.shortfalls(cell), key=lambda one: one[0] / one[1], default=None)

    def shortfalls(self, cell):
        """(elements across, needed) of the span that decides at a cell, and of either for its least, where too few.

        A cell on a clamped edge is silent, and a way across ends there as at the edge of
        the deck: such a direction is only known not to be shorter than what was seen.
        """

        spans, seen = [], []
        for axis in range(2):
            index, last = cell[axis], self.shape[axis]
            first = 1 if self.edges[axis][0] == "clamp" else 0  # the cells that may speak
            last -= self.edges[axis][1] == "clamp"
            if not first <= index < last:
                return []
            below = [line for line in self.lines[axis].tolist() if first <= line <= index]
            above = [line for line in self.lines[axis].tolist() if index < line <= last]
            low, high = max(below, default=first), min(above, default=last)
            seen.append(self.at[axis][high] - self.at[axis][low])
            for clamped, line, cell_there in ((not below and first == 1, low, 0), (not above and last < self.shape[axis], high, last)):
                if clamped:  # the clamped edge itself is not nearer than the middle of its cells
                    seen[-1] += (self.at[axis][cell_there + 1] - self.at[axis][cell_there]) / 2
            if below and above:
                spans.append((seen[-1], high - low))
        least = LEAST[self.nodes]
        told = [(count, least) for _, count in spans if count < least]
        if not spans or len(spans) == 1 and max(seen) <= 1.02 * spans[0][0]:
            return told
        spans.sort()
        nearly = [count for width, count in spans if width <= 1.1 * spans[0][0]]
        count, need = min(nearly), NEEDS[self.nodes]
        return [(count, need)] * (count < need) + told

    def damage(self, kind):
        rng, (nx, ny) = self.rng, self.shape
        corners = [(2 * i, 2 * j) for i in range(nx + 1) for j in range(ny + 1)]
        cells = [(i, j) for i in range(nx) for j in range(ny)]
        some = [cells[k] for k in rng.choice(len(cells), min(len(cells), int(rng.integers(1, 5))), replace=False)]
        if kind == "warped":
            for k in rng.choice(len(corners), min(len(corners), int(rng.integers(1, 6))), replace=False):
                self.point[corners[k]] = self.point[corners[k]] + (0, 0, rng.uniform(-1, 1) * self.size)
        elif kind == "shifted":
            amount = rng.uniform(0.05, 0.45)
            # Where the silent cells begin stays, as the lines do: ``expected`` measures from there.
            still = [set(lines.tolist()) | {end for end, kind in zip((1, size - 1), edges) if kind == "clamp"}
                     for lines, edges, size in zip(self.lines, self.edges, self.shape)]
            for i, j in corners:
                for axis, index in enumerate((i // 2, j // 2)):
                    if 0 < index < self.shape[axis] and index not in still[axis]:
                        move = np.zeros(3)
                        move[axis] = rng.uniform(-amount, amount) * np.diff(self.at[axis])[index - 1:index + 1].min()
                        self.point[i, j] = self.point[i, j] + move
        elif kind == "duplicate":
            self.twice = some if rng.random() < 0.5 else cells
        else:
            for i, j in some:
                around = [(2 * i, 2 * j), (2 * i + 2, 2 * j), (2 * i + 2, 2 * j + 2), (2 * i, 2 * j + 2)]
                ends = []
                for _ in range(2):
                    u, v = rng.uniform(0.0, 1.0, 2)
                    if kind == "point" and rng.random() < 0.5:
                        u = 0.0  # on a side
                    weights = np.array([(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v])
                    ends.append((sum(w * self.point[c] for w, c in zip(weights, around)), around, weights))
                if kind == "point":
                    ends[1] = (ends[0][0] + rng.uniform(-1, 1, 3) * self.size, None, None)
                self.extra.append(ends)
        # Sides stay straight: a middle node lies halfway between its corners.
        for (i, j) in self.point:
            if i % 2 or j % 2:
                a, b = (i - i % 2, j - j % 2), (i + i % 2, j + j % 2)
                self.point[i, j] = (self.point[a] + self.point[b]) / 2

    def build(self):
        rng, (nx, ny) = self.rng, self.shape
        turn, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        shift = rng.uniform(-50, 50, 3)
        place = lambda point: turn @ np.asarray(point, float) + shift
        mesh = Mesh()
        middle = self.nodes in (6, 8)
        names = [key for key in self.point if middle or not (key[0] % 2 or key[1] % 2)]
        if self.nodes == 8:
            names = [key for key in names if not (key[0] % 2 and key[1] % 2)]
        ids = dict(zip(names, (rng.permutation(len(names)) + 1).tolist()))
        for key in sorted(ids, key=ids.get):
            mesh.nodes[ids[key]] = place(self.point[key])
        self.cell_of = {}

        def shell(cell, corners):
            corners = [corners[(k + start) % len(corners)] for start in [int(rng.integers(len(corners)))]
                       for k in range(len(corners))]
            if rng.random() < 0.5:
                corners = corners[::-1]
            nodes = [ids[c] for c in corners]
            if middle:
                nodes += [ids[(a[0] + b[0]) // 2, (a[1] + b[1]) // 2]
                          for a, b in zip(corners, corners[1:] + corners[:1])]
            key = len(self.cell_of) + 1
            self.cell_of[key] = cell
            (mesh.tris if len(corners) == 3 else mesh.quads)[key] = tuple(nodes)

        for i, j in [(i, j) for i in range(nx) for j in range(ny)] + self.twice:
            a, b, c, d = (2 * i, 2 * j), (2 * i + 2, 2 * j), (2 * i + 2, 2 * j + 2), (2 * i, 2 * j + 2)
            if self.nodes in (4, 8):
                shell((i, j), [a, b, c, d])
            elif (i, j) in self.twice or rng.random() < 0.5:
                shell((i, j), [a, b, c]), shell((i, j), [a, c, d])
            else:
                shell((i, j), [a, b, d]), shell((i, j), [b, c, d])

        clamped = []
        number, extra = 10 ** 6, 10 ** 6
        for axis in range(2):
            clamps = [end for end, kind in zip((0, self.shape[axis]), self.edges[axis]) if kind == "clamp"]
            for line in self.lines[axis].tolist() + clamps:
                nodes = [ids[(2 * line, k) if axis == 0 else (k, 2 * line)]
                         for k in range(0, 2 * self.shape[1 - axis] + 1, 1 if middle else 2)]
                if line in clamps:
                    clamped += nodes
                    continue
                if rng.random() < 0.5:  # an offset beam, coupled node to node
                    below = []
                    for node in nodes:
                        extra += 1
                        mesh.nodes[extra] = mesh.nodes[node] + turn @ (0, 0, -0.2)
                        mesh.couplings[extra] = Coupling(extra, (node,), (1.0,), (0.0, 0.0, -0.2))
                        below.append(extra)
                    nodes = below
                step = 2 if middle else 1
                for k in range(0, len(nodes) - step, step):
                    number += 1
                    part = nodes[k:k + step + 1]
                    mesh.beams[number] = tuple(part if rng.random() < 0.5 else part[::-1])
        for ends in self.extra:
            made = []
            for position, around, weights in ends:
                extra += 1
                mesh.nodes[extra] = place(position)
                if around is not None:
                    mesh.couplings[extra] = Coupling(
                        extra, tuple(ids[c] for c in around), tuple(weights.tolist()), (0.0, 0.0, 0.0))
                made.append(extra)
            number += 1
            mesh.beams[number] = tuple(made)
        return mesh, clamped


def _found(deck):
    mesh, clamped = deck.build()
    # Some rows of elements carry no pressure.
    dry = set(np.flatnonzero(deck.rng.random(deck.shape[1]) < 0.2).tolist())
    loaded = [key for key, cell in deck.cell_of.items() if cell[1] not in dry]
    few = MeshCheck(mesh, clamped).few
    return loaded, {key: few[key] for key in loaded if key in few}


@pytest.mark.parametrize("block", range(4))
def test_clean_decks_give_the_counts_of_their_lines(block):
    for seed in range(1000 * block, 1000 * block + 40):
        deck = Deck(seed)
        loaded, found = _found(deck)
        wanted = {key: deck.expected(deck.cell_of[key]) for key in loaded}
        assert found == {key: value for key, value in wanted.items() if value}, seed


@pytest.mark.parametrize("damage", DAMAGES)
def test_damaged_decks_give_the_right_count_or_nothing(damage):
    told = 0
    for seed in range(10000, 10120):
        deck = Deck(seed)
        deck.damage(damage)
        loaded, found = _found(deck)
        told += len(found)
        wrong = {key: (value, deck.expected(deck.cell_of[key])) for key, value in found.items()
                 if value not in deck.shortfalls(deck.cell_of[key])}
        assert not wrong, (seed, deck.nodes, deck.shape, wrong)
    assert told  # silence everywhere would pass the comparison
