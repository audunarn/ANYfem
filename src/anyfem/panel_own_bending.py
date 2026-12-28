"""The bending of the stiffeners under the pressure on their own span, taken out of the stress along them.

DNV-RP-C201 adds the moment of the pressure between the ends of a stiffener itself.  The plate stress of a solved model has the
same bending in it, so it would count twice.  It is found with one more load case for each case with pressure: the pressure on the
stiffened panels, less the same forces moved to the ends of their stiffeners.  Such a case is in balance, so what it gives is the
bending of the spans and nothing of the frames, girders or the hull.

The forces are moved as RP-C201 divides them: across the panel by the distance to its two sides, along a stiffener by the distance to
its two ends.  The share of a side without a stiffener stays along that side.  The forces and their moment are the same.  A free end
is no exception: the bending between the ends is the same there, and the rest is that of the end that moves.

A panel for which that cannot be done keeps its stress as it was solved, and its result says so.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

import numpy as np

from .panel_buckling import SAME_PLACE, PanelLoads, PanelStiffener, panel_edges, panel_loads
from .panel_mesh import element_corners, polygon_measures

__all__ = ["moved_loads", "without_own_bending"]

EACH = 1e-6                                 # part of a side that may be missing in its elements


def stiffened_direction(edges) -> int | None:
    """0: the stiffeners stand on the long sides, 1: on the ends, ``None``: there are none."""
    ends, sides = edges
    for direction, pair in enumerate((sides, ends)):
        if any(isinstance(item, PanelStiffener) for item in pair):
            return direction
    return None


def moved_loads(project, found, frames, solver_cases, mesh, *, edges=None):
    """What has to be solved, and where that is not possible.

    Returns a load case for each solver case, or ``None`` where nothing is moved, and ``(panel, case) -> reason`` for the panels
    with stiffeners whose own bending cannot be found.
    """
    edges, unclear = panel_edges(project, found, frames) if edges is None else edges
    made, stays = [], []
    ways = [_way(number, found, frames[number], edges[number], unclear[number], mesh) for number in range(len(found.panels))]
    for case in solver_cases:
        given, nodes, kept = {}, defaultdict(lambda: np.zeros(3)), {}
        for number, elements in enumerate(found.elements):
            own = {element: case.pressure_loads[element] for element in elements if np.any(case.pressure_loads.get(element, 0.))}
            if not own or ways[number] is None:                         # no pressure, or no stiffener that it bends
                continue
            if not isinstance(ways[number], str) and not all(np.ndim(value) == 0 and np.isfinite(value) for value in own.values()):
                kept[number] = "a pressure that is not one number for each element"
            elif isinstance(ways[number], str):
                kept[number] = ways[number]
            else:
                given.update(own)
                _move(own, mesh, *ways[number], nodes)
        made.append(_case(case, given, nodes) if given else None)
        stays.append(kept)
    reasons, near = {}, _neighbours(found, mesh, {number for kept in stays for number in kept})
    for column, kept in enumerate(stays):
        for number, reason in kept.items():
            for other in (number, *near[number]):
                if edges[other] is not None and stiffened_direction(edges[other]) is not None:
                    reasons.setdefault((other, column), reason if other == number else f"next to it is {reason}")
    return made, reasons


def _case(case, pressures, nodes):
    from anyfesolver.boundary import LoadCase
    made = LoadCase(f"own bending: {case.name}")
    for element, value in pressures.items():
        made.pressure_loads[element] = float(value)
    for node, force in nodes.items():
        made.add_nodal_load(node, np.concatenate([-force, np.zeros(3)]))
    return made


def _way(number, found, frame, edges, unclear, mesh):
    """``(corner, direction and length, direction and width, two sides)`` of the stiffened span, ``None`` without a stiffener, or a reason."""
    if frame is None:
        return "a panel that is not a rectangle"
    if edges is None:
        return (unclear or ("a panel whose sides are not clear",))[0]
    direction = stiffened_direction(edges)
    if direction is None:
        return None
    sides = edges[1 - direction]
    span, across = (frame.along, frame.length), (frame.across, frame.width)
    if direction:
        span, across = across, span
    holds = []
    for side, item in enumerate(sides):
        start = frame.origin + side * across[1] * across[0]
        held = _ends_of(start, *span, found.elements[number], mesh) if isinstance(item, PanelStiffener) else _pieces(start, *span, found.elements[number], mesh)
        if held is None:
            return "a side without a mesh node where it is needed"
        holds.append((isinstance(item, PanelStiffener), held))
    return frame.origin, span, across, holds


def _ends_of(start, direction, length, elements, mesh):
    used = sorted({node for element in elements for node in (mesh.quads.get(element) or mesh.tris[element])})
    points = np.array([mesh.nodes[node] for node in used], dtype=float)
    found = []
    for place in (start, start + length * direction):
        distance = np.linalg.norm(points - place, axis=1)
        if distance.min() > 10 * SAME_PLACE:
            return None
        found.append(used[int(distance.argmin())])
    return found


def _pieces(start, direction, length, elements, mesh):
    """The element edges on a side: ``[(place of both ends as parts of the side, nodes)]``, with the middle node as the third."""
    pieces = []
    for element in elements:
        nodes = mesh.quads.get(element) or mesh.tris[element]
        corners = len(element_corners(mesh, element))
        for at in range(corners):
            pair = [nodes[at], nodes[(at + 1) % corners]]
            offsets = np.array([mesh.nodes[node] for node in pair], dtype=float) - start
            along = offsets @ direction
            if np.linalg.norm(offsets - along[:, None] * direction, axis=1).max() < 10 * SAME_PLACE:
                pieces.append((along / length, pair + ([nodes[corners + at]] if len(nodes) == 2 * corners else [])))
    total = sum(abs(places[1] - places[0]) for places, _nodes in pieces)
    return pieces if abs(total - 1) < EACH else None


def _move(pressures, mesh, origin, span, across, holds, nodes):
    """Add the forces of the pressures at the ends of the stiffeners, and along the sides without one, to ``nodes``."""
    whole, first = np.zeros((2, 3)), np.zeros((2, 3))                   # per side: the force, and its moment along the span
    for element, value in pressures.items():
        corners = element_corners(mesh, element)
        area, moment = polygon_measures(corners, origin)
        place, force = moment / np.linalg.norm(area), float(value) * area
        along, beside = place @ span[0] / span[1], place @ across[0] / across[1]
        for side, share in enumerate((1 - beside, beside)):
            whole[side] += share * force
            first[side] += share * along * force
    for (stiffener, held), force, moment in zip(holds, whole, first):
        if stiffener:
            nodes[held[0]] += force - moment
            nodes[held[1]] += moment
            continue
        change = 12 * (moment - force / 2)                              # linear along the side, with the same middle
        for places, at in held:
            size = abs(places[1] - places[0])
            one, two = (force + change * (place - .5) for place in places)
            if len(at) == 3:                                            # the shape functions of three nodes
                parts = one / 6, two / 6, (one + two) / 3
            else:
                parts = (2 * one + two) / 6, (one + 2 * two) / 6
            for node, part in zip(at, parts):
                nodes[node] += size * part


def _neighbours(found, mesh, wanted) -> dict:
    """The panels that share a node with one of these and lie in the same plane."""
    users, normals = defaultdict(set), {}
    if not wanted:
        return {}
    for number, elements in enumerate(found.elements):
        for element in elements:
            for node in mesh.quads.get(element) or mesh.tris[element]:
                users[node].add(number)
        if elements:
            corners = element_corners(mesh, elements[0])
            area, _moment = polygon_measures(corners, corners[0])
            normals[number] = area / np.linalg.norm(area)
    return {number: {other for element in found.elements[number] for node in mesh.quads.get(element) or mesh.tris[element] for other in users[node]
                     if other != number and abs(normals[other] @ normals[number]) > 1 - 1e-6} for number in wanted}


def without_own_bending(operator, found, frames, solutions, loads: PanelLoads, mesh) -> PanelLoads:
    """The loads of ``solution_loads`` without the bending of the stiffeners on their own span, from one more solution."""
    from anyfesolver import solve_linear_many
    from .post.results import LinearSolution
    use = [case for case, item in enumerate(solutions) if type(item) is LinearSolution and item.built.fe_model is operator.model]
    cases = [solutions[case].built.load_case for case in use]
    edges = panel_edges(operator.project, found, frames)
    made, wrong = moved_loads(operator.project, found, frames, cases, mesh, edges=edges)
    reasons = {(number, use[column]): why for (number, column), why in wrong.items()}
    solved = [column for column, case in enumerate(made) if case is not None]
    own = np.zeros(loads.along.shape)
    along, across = loads.along, loads.across
    slopes = loads.slopes
    if solved:
        wanted = [made[column] for column in solved]
        if operator.moved:                  # the given movement of a support is in every solution
            wanted.append(_case(cases[0], {}, {}))
        moved, info = solve_linear_many(operator.model, wanted, constraint_mode="auto", allow_unbalanced_free_free=False)
        if info.get("status") != "converged" or not np.isfinite(moved).all():
            why = "its load case did not converge"
            reasons.update({(number, use[column]): why for column in solved for number in range(len(found.panels))
                            if edges[0][number] is not None and stiffened_direction(edges[0][number]) is not None})
        else:
            moved = moved[:, :len(solved)] - (moved[:, len(solved):] if operator.moved else 0.)
            from types import SimpleNamespace
            nothing = SimpleNamespace(pressure_loads={}, nodal_loads={})
            found_loads = panel_loads(operator, found, frames, moved, [nothing] * len(solved), mesh)
            along, across, slopes = along.copy(), across.copy(), slopes.copy()
            for column, case in enumerate(use[item] for item in solved):
                for number, edge in enumerate(edges[0]):
                    direction = None if edge is None else stiffened_direction(edge)
                    if direction is None or (number, case) in reasons:
                        continue
                    stress = (along, across)[direction]
                    own[number, case] = (found_loads.along, found_loads.across)[direction][number, column]
                    stress[number, case] -= own[number, case]
                    slopes[direction, :, number, case] -= found_loads.slopes[direction, :, number, column]
    return replace(loads, along=along, across=across, slopes=slopes, own=own, own_reasons=reasons)
