"""Is the mesh fine enough for the local bending stress of plates under pressure?

A plate field between stiffeners bends locally under pressure, with the largest
stress at its edges.  Stress is recovered inside the elements, so with few elements
between the stiffeners that peak is missed and the reported stress is too low, while
displacements can already be good.  This module only finds such fields; it changes no
number.

The limits were measured on 2026-12-28 with flat plates clamped at all edges, side
ratio 1 to 4 and thickness 6 to 25 mm: with ``NEEDED`` elements across, the largest
reported von Mises stress was at most about 20 % below the converged one.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

# Elements between stiffeners, by the number of nodes of the shell element.
NEEDED = {3: 16, 4: 16, 6: 8, 8: 6}
_KINDS = {3: "3-node", 4: "4-node", 6: "6-node", 8: "8-node"}
_FLAT = np.cos(np.radians(10.0))  # neighbours that turn more are a fold or a curved shell


@dataclass(frozen=True)
class CoarseField:
    """One plate field under pressure with too few elements across."""

    elements: tuple[int, ...]
    across: int  # elements between the supporting lines, at the widest place
    needed: int
    nodes_per_element: int


def coarse_pressure_fields(
    mesh: Any, pressures: Iterable[Mapping[int, float]], supports: Sequence[Any] = ()
) -> list[CoarseField]:
    """The fields of ``mesh`` that carry pressure in any case and are too coarse.

    A field is flat plating bounded by beams, other plates, folds and supports across
    the plate.  A free edge does not hold the plate, so it does not bound a field.
    Curved plating is left out: the limits were not measured for it.
    """

    loaded = {key for case in pressures for key, value in case.items() if value}
    shells = mesh.shells
    ids = np.array(sorted(shells), dtype=np.int64)
    loaded_mask = np.isin(ids, np.fromiter(loaded, dtype=np.int64, count=len(loaded)))
    if not loaded_mask.any():
        return []

    node_ids = np.array(sorted(mesh.nodes), dtype=np.int64)
    points = np.array([mesh.nodes[key] for key in node_ids.tolist()], dtype=float)
    kinds = np.array([len(shells[key]) for key in ids.tolist()])
    corners = np.where(np.isin(kinds, (3, 6)), 3, 4)
    # A triangle repeats its last corner, which gives it one edge of no length.
    quads = np.searchsorted(node_ids, np.array(
        [(*shells[key][:n], shells[key][n - 1])[:4] for key, n in zip(ids.tolist(), corners.tolist())]
    ))
    normals = np.cross(points[quads[:, 2]] - points[quads[:, 0]], points[quads[:, 3]] - points[quads[:, 1]])
    lengths = np.linalg.norm(normals, axis=1)
    normals /= np.where(lengths > 0.0, lengths, 1.0)[:, None]

    held = np.zeros(len(node_ids), dtype=bool)  # nodes on a line that carries the plate
    size = len(node_ids)
    beam_edges = _beam_edges(mesh, node_ids, held)
    supported = _supported_nodes(supports, node_ids)

    # Edges between corners, sorted so that the shells on one edge stand together.
    first, second = quads.ravel(), np.roll(quads, -1, axis=1).ravel()
    keys = np.minimum(first, second) * size + np.maximum(first, second)
    owner = np.repeat(np.arange(len(ids)), 4)
    real = first != second
    order = np.argsort(keys[real], kind="stable")
    keys, owner = keys[real][order], owner[real][order]
    edges, start, count = np.unique(keys, return_index=True, return_counts=True)
    ends = np.column_stack((edges // size, edges % size))
    one = owner[start]
    two = owner[np.minimum(start + 1, len(owner) - 1)]
    across_plate = np.abs(normals[one]) > 0.7
    line = np.isin(edges, beam_edges) | (count > 2)
    line |= (count == 2) & (np.abs(np.einsum("ij,ij->i", normals[one], normals[two])) < _FLAT)
    line |= np.any(supported[ends[:, 0]] & supported[ends[:, 1]] & across_plate, axis=1)
    held[ends[line].ravel()] = True

    joined = (count == 2) & ~line
    field = _components(len(ids), one[joined], two[joined])

    # Rows of elements from the nearest carrying line to each node.
    most = max(NEEDED.values()) // 2
    depth = np.where(held, 0, most)
    for _ in range(most - 1):
        reach = depth[quads].min(axis=1) + 1
        before = depth.copy()
        np.minimum.at(depth, quads.ravel(), np.repeat(reach, 4))
        if np.array_equal(before, depth):
            break

    fields = int(field.max()) + 1
    deepest = np.zeros(fields, dtype=np.int64)
    np.maximum.at(deepest, field, depth[quads].max(axis=1))
    carries = np.bincount(field[loaded_mask], minlength=fields) > 0
    mean = np.column_stack([np.bincount(field, normals[:, k], fields) for k in range(3)])
    mean /= np.maximum(np.linalg.norm(mean, axis=1), 1e-300)[:, None]
    flat = np.ones(fields, dtype=bool)
    np.logical_and.at(flat, field, np.abs(np.einsum("ij,ij->i", normals, mean[field])) >= _FLAT)
    needed = np.zeros(fields, dtype=np.int64)
    np.maximum.at(needed, field, np.array([NEEDED[n] for n in range(3, 9) if n in NEEDED])[
        np.searchsorted(sorted(NEEDED), kinds)])

    bounded = np.zeros(fields, dtype=bool)
    np.logical_or.at(bounded, field, held[quads].any(axis=1))
    found = []
    for index in np.flatnonzero(carries & flat & bounded & (2 * deepest < needed)).tolist():
        members = np.flatnonzero(field == index)
        # Every node on a carrying line: one element across.  Otherwise 2 d or 2 d + 1.
        found.append(CoarseField(
            tuple(ids[members].tolist()), max(1, 2 * int(deepest[index])), int(needed[index]),
            int(kinds[members][np.argmax([NEEDED[k] for k in kinds[members].tolist()])]),
        ))
    return found


def coarse_mesh_warning(
    mesh: Any, pressures: Iterable[Mapping[int, float]], supports: Sequence[Any] = ()
) -> str | None:
    """One sentence for the user, or ``None`` when no field is too coarse."""

    found = coarse_pressure_fields(mesh, pressures, supports)
    if not found:
        return None
    fewest = min(found, key=lambda field: (field.across / field.needed, field.elements))
    kinds = sorted({field.nodes_per_element for field in found})
    need = " or ".join(f"{NEEDED[kind]} {_KINDS[kind]} elements" for kind in kinds)
    fields = "1 plate field" if len(found) == 1 else f"{len(found)} plate fields"
    return (
        f"the mesh is coarse for local plate stress: {fields} under pressure with as few as "
        f"{fewest.across} {'element' if fewest.across == 1 else 'elements'} between stiffeners "
        f"(near element {fewest.elements[0]}). The stress there can be much too low; about {need} "
        "are needed to come within 20 %"
    )


def _beam_edges(mesh: Any, node_ids: np.ndarray, held: np.ndarray) -> np.ndarray:
    """Keys of the plate edges under beams; marks every plate node that holds one."""

    under: dict[int, tuple[int, ...]] = {}
    for coupling in mesh.couplings.values():
        if hasattr(coupling, "beam_node"):
            under[int(coupling.beam_node)] = tuple(
                int(node) for node, weight in zip(coupling.plate_nodes, coupling.weights) if abs(weight) > 1e-12)
        else:
            under[int(coupling[0])] = (int(coupling[1]),)
    pairs = []
    for nodes in mesh.beams.values():
        plate = [under.get(int(node), (int(node),)) for node in nodes]
        held[np.searchsorted(node_ids, [key for group in plate for key in group])] = True
        # Any two of the nodes: only the pair at the ends is an edge between corners.
        single = [group[0] for group in plate if len(group) == 1]
        pairs.extend(combinations(single, 2))
    if not pairs:
        return np.empty(0, dtype=np.int64)
    ends = np.searchsorted(node_ids, np.array(pairs))
    return ends.min(axis=1) * len(node_ids) + ends.max(axis=1)


def _supported_nodes(supports: Sequence[Any], node_ids: np.ndarray) -> np.ndarray:
    """Per node, which global translations a support holds."""

    held = np.zeros((len(node_ids), 3), dtype=bool)
    for support in supports:
        nodes = np.asarray(support.node_ids, dtype=np.int64)
        at = np.searchsorted(node_ids, nodes[np.isin(nodes, node_ids)])
        for axis, name in enumerate(("ux", "uy", "uz")):
            if name in support.dof_constraints:
                held[at, axis] = True
    return held


def _components(count: int, one: np.ndarray, two: np.ndarray) -> np.ndarray:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    links = coo_matrix((np.ones(len(one), dtype=np.int8), (one, two)), shape=(count, count))
    return connected_components(links, directed=False)[1]
