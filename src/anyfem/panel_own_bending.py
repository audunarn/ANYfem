"""The bending of the stiffeners under the pressure on their own span, taken out of the stress along them.

DNV-RP-C201 adds the moment of the pressure between the ends of a stiffener itself.  The plate stress of a solved model has the
same bending in it, so it would count twice.  It is found with one more load case for each case with pressure: the pressure on the
stiffened panels, less the same forces moved to the ends of their stiffeners.  Such a case is in balance, so what it gives is the
bending of the spans and nothing of the frames, girders or the hull.

The forces are moved as RP-C201 divides them: across the panel by the distance to its two sides, along a stiffener by the distance to
its two ends.  The share of a side without a stiffener stays along that side.  The forces and their moment are the same.  A free end
is no exception: the bending between the ends is the same there, and the rest is that of the end that moves.

Pressure on one panel also bends the stiffeners of the panels beside it.  RP-C201 adds the bending of a panel's own pressure only, so no
more is taken out than that pressure can cause: the mean stress of a span with free rotation at its ends (:func:`_most`).  On a dry panel
that is nothing.  How much is taken out is therefore decided in each load combination, when the panels are checked
(:func:`anyfem.panel_buckling.own_bending_taken_out`).

A panel for which that cannot be done keeps its stress as it was solved, and its result says so.

On a cylinder the forces cannot be moved like this.  The ring force carries a part of the pressure, and how much follows from how far the
skin moves inwards together with the ring girders.  Without the pressure on the ends of its spans a girder moves back, and the spans then
bend otherwise than they did.  What the span and the movement of the girders each give to the bending cannot be told apart with one more
solution.  So there nothing is solved: all bending of the stiffeners between their ends is read from the turning of these ends
(:func:`_measured`), compression from it stays in the stress, and tension from it is not counted.  Both are on the safe side.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from .panel_buckling import SAME_PLACE, OwnBending, PanelLoads, PanelStiffener, panel_edges, panel_loads
from .panel_mesh import element_corners, polygon_measures

__all__ = ["moved_loads", "without_own_bending"]

EACH = 1e-6                                 # part of a side that may be missing in its elements
SHELL = 1.10                                # what a shell model may bend more than beam theory (2 %), and its linear part in a corner of the panel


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
                if edges[other] is not None and frames[other].cylinder is None and stiffened_direction(edges[other]) is not None:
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
    if frame is None or frame.cylinder is not None:
        return "a panel that is not a rectangle"            # only said of a flat panel beside it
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
    """The nodes along a side without a stiffener, as ``(places as parts of the side, nodes)``, in order."""
    places, total = {}, 0.
    for element in elements:
        nodes = mesh.quads.get(element) or mesh.tris[element]
        corners = len(element_corners(mesh, element))
        for at in range(corners):
            pair = [nodes[at], nodes[(at + 1) % corners]] + ([nodes[corners + at]] if len(nodes) == 2 * corners else [])
            offsets = np.array([mesh.nodes[node] for node in pair], dtype=float) - start
            along = offsets @ direction
            if np.linalg.norm(offsets - along[:, None] * direction, axis=1).max() < 10 * SAME_PLACE:
                places.update(zip(pair, (along / length).tolist()))
                total += abs(along[1] - along[0]) / length
    nodes = sorted(places, key=places.get)
    return (np.array([places[node] for node in nodes]), nodes) if abs(total - 1) < EACH else None


def _move(pressures, mesh, origin, span, across, holds, nodes):
    """Add the forces of the pressures at the ends of the stiffeners, and along the sides without one, to ``nodes``.

    The force of each triangle of an element is put in the middles of its sides, a third in each.  That gives the integral of the shares
    exactly, because they are of the second degree.  On a side without a stiffener each force goes to the nodes before and after it: another
    formula from each node to the next, so the triangle is cut there.
    """
    cuts = np.unique(np.concatenate([held[0] for stiffener, held in holds if not stiffener] or [np.zeros(0)]))
    for element, value in pressures.items():
        corners = element_corners(mesh, element) - origin
        for at in range(1, len(corners) - 1):
            for triangle in _cut(corners[[0, at, at + 1]], span[0] / span[1], cuts):
                force = float(value) / 6 * np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
                middles = (triangle + triangle[[1, 2, 0]]) / 2
                middle = float(triangle.mean(axis=0) @ span[0] / span[1])       # which two nodes: the same for the whole triangle
                for along, beside in zip((middles @ span[0] / span[1]).tolist(), (middles @ across[0] / across[1]).tolist()):
                    for (stiffener, held), share in zip(holds, (1 - beside, beside)):
                        if stiffener:
                            nodes[held[0]] += share * (1 - along) * force
                            nodes[held[1]] += share * along * force
                            continue
                        places, names = held
                        next_ = min(max(int(np.searchsorted(places, middle)), 1), len(names) - 1)
                        part = (along - places[next_ - 1]) / (places[next_] - places[next_ - 1])
                        nodes[names[next_ - 1]] += share * (1 - part) * force
                        nodes[names[next_]] += share * part * force


def _cut(triangle, direction, cuts):
    """The triangle in triangles that have none of the places ``cuts`` along ``direction`` inside them."""
    along = triangle @ direction
    inside = cuts[(cuts > along.min() + 1e-9) & (cuts < along.max() - 1e-9)]
    if not len(inside):
        return [triangle]
    rest, made = [(float(at), point) for at, point in zip(along, triangle)], []
    for cut in (*inside.tolist(), math.inf):
        before, after = [], []
        for (at, point), (next_, other) in zip(rest, (*rest[1:], rest[0])):
            if at <= cut:
                before.append((at, point))
            if at >= cut:
                after.append((at, point))
            if (at - cut) * (next_ - cut) < 0 and math.isfinite(cut):
                between = (cut, point + (cut - at) / (next_ - at) * (other - point))
                before.append(between)
                after.append(between)
        made += [np.array([before[0][1], before[at][1], before[at + 1][1]]) for at in range(1, len(before) - 1)]
        rest = after
    return made


def _most(project, panel, frame, edges, direction) -> float:
    """The mean stress along the stiffeners per pressure along the normal, for a span with free rotation at its ends.

    Its mean moment, ``q L^2 / 12``, is also the moment that RP-C201 adds at the ends.  By beam theory with the whole plate between the
    stiffeners; a shell model gives a little more, hence :data:`SHELL`.
    """
    width, span = (frame.width, frame.length) if not direction else (frame.length, frame.width)
    found = []
    for item in edges[1 - direction]:
        if not isinstance(item, PanelStiffener):
            continue
        spacing, axis, inertia = _with_plate(project, panel, width, item)
        found.append((1 if item.front else -1) * spacing * span ** 2 / 12 * axis / inertia * SHELL)
    return float(np.mean(found))


def _with_plate(project, panel, width, item):
    """Spacing of a stiffener, height of its neutral axis with the whole plate between the stiffeners above the middle of the plate, and
    the moment of inertia."""
    section, spacing, thickness = project.beam_sections[item.section], (width + item.other_width) / 2, panel.thickness
    parts = [(w * h, z + thickness / 2, w * h ** 3 / 12) for _y, z, w, h in section.profile_rectangles()]
    parts.append((spacing * thickness, 0., spacing * thickness ** 3 / 12))
    area, first = sum(part[0] for part in parts), sum(part[0] * part[1] for part in parts)
    axis = first / area
    return spacing, axis, sum(own + size * (place - axis) ** 2 for size, place, own in parts)


def _end_stresses(turned, moved, length, elastic, axis, inertia, soft, load):
    """The plate stress at the start and the end of a stiffener from its bending, compression positive: ``(3 estimates, 2, cases)``.

    With ``t`` the turning of a cross-section, the plate at the distance ``a`` from the neutral axis is shortened by ``a t'``.  The mean of
    ``t'`` over the span is the difference of ``t`` at its ends over ``L``, whatever the load and the ring force are.  The linear part of
    ``t'`` changes over the length by ``12 / L^2 ((t_0 + t_1) L / 2 + w_1 - w_0)`` when ``t = -w'``, with ``w`` the movement of the ends.

    Shear of the web adds ``soft = 12 E I / (G A L^2)`` times the change between the very ends of ``t'``.  With a linear ``t'`` that is the
    same change.  A load that changes by ``load`` (per length) over the span makes them differ by ``-a load L^2 / (60 I)``.  It is the pressure
    minus what the ring force carries, where both are taken to change evenly.  Hence three estimates: without shear, with it, and with it and
    the load.  What counts is the worst of them.
    """
    mean = elastic * axis * (turned[1] - turned[0]) / length
    change = elastic * axis * 12 / length ** 2 * ((turned[0] + turned[1]) * length / 2 + moved[1] - moved[0])
    uneven = -axis * load * length ** 2 / (60 * inertia)
    return np.array([(mean - item / 2, mean + item / 2) for item in (change, change / (1 + soft), (change - soft * uneven) / (1 + soft))])


def _measured(operator, panel, frame, edges, elements, mesh, displacements, pressure):
    """The plate stress from the bending of the stiffeners between their ends, MPa, compression positive: ``(3 estimates, first and last side,
    start and end, columns of displacements)``, see :func:`_end_stresses`.  ``None`` without a mesh node at an end.  For a panel on a
    cylinder; a side without a stiffener has what the other side has.  ``pressure``: how much the pressure that the ring force leaves changes over
    the length, MPa.
    """
    project, made = operator.project, {}
    material = project.materials[panel.material]
    elastic = material.elastic_modulus / 1e6
    for side, item in enumerate(edges[1]):
        if not isinstance(item, PanelStiffener):
            continue
        start = frame.origin + side * frame.width * frame.across
        ends = _ends_of(frame.rolled(start), frame.along, frame.length, elements, mesh)
        if ends is None:
            return None
        turned, moved = [], []
        for node in ends:
            own = displacements[operator.model.mesh.nodes[node].dofs]
            normal = frame.cylinder.turned_back(frame.normal, mesh.nodes[node])
            turned.append(np.cross(frame.along, own[3:].T) @ normal)
            moved.append(normal @ own[:3])
        spacing, axis, inertia = _with_plate(project, panel, frame.width, item)
        _y, _z, thick, height = project.beam_sections[item.section].profile_rectangles()[0]                 # the web
        soft = 12 * 2 * (1 + material.poisson_ratio) * inertia / (5 / 6 * thick * height * frame.length ** 2)
        made[side] = _end_stresses(turned, moved, frame.length, elastic, axis if item.front else -axis, inertia, soft, spacing * pressure)
    return np.stack([made.get(side, made.get(1 - side)) for side in (0, 1)], axis=1)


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


def _on_cylinders(operator, found, frames, solutions, edges, own, loads, mesh):
    """Put the bending of the stiffeners of panels on a cylinder into ``own``.  Where it cannot be read it may hide compression: refused."""
    from .post.results import LinearSolution
    cases = [case for case, item in enumerate(solutions) if type(item) is LinearSolution and item.built.fe_model is operator.model]
    numbers = [number for number in np.flatnonzero(own.curved).tolist() if edges[number] is not None and found.elements[number] and stiffened_direction(edges[number]) is not None]
    if not numbers or not cases:
        return loads
    moved, lost = np.column_stack([solutions[case].displacements for case in cases]), {}
    for number in numbers:
        # The ring force carries stress x thickness / radius.  How it changes over the length shows what girders that move give the span.
        carried = loads.slopes[1, 0, number, cases] * found.panels[number].thickness / frames[number].cylinder.radius
        found_ = _measured(operator, found.panels[number], frames[number], edges[number], found.elements[number], mesh, moved,
                           np.nan_to_num(loads.slopes[3, 0, number, cases] - carried))
        if found_ is None:
            lost.update(((number, case), (*loads.case_reasons.get((number, case), ()), "a stiffener without a mesh node at its end")) for case in cases)
        else:
            own.corners[:, :, :, number, cases] = found_
            found_ = found_[0]
            own.mean[number, cases] = found_.mean(axis=(0, 1))
            own.slopes[0, number, cases], own.slopes[1, number, cases] = (found_[:, 1] - found_[:, 0]).mean(axis=0), (found_[1] - found_[0]).mean(axis=0)
    return replace(loads, case_reasons={**loads.case_reasons, **lost}) if lost else loads


def without_own_bending(operator, found, frames, solutions, loads: PanelLoads, mesh) -> PanelLoads:
    """The loads of ``solution_loads`` with the bending of the stiffeners on their own span, from one more solution.

    The stresses in it stay as they are; the check takes the bending out, in each combination.
    """
    from anyfesolver import solve_linear_many
    from .post.results import LinearSolution
    use = [case for case, item in enumerate(solutions) if type(item) is LinearSolution and item.built.fe_model is operator.model
           and item.built.load_case is not None]                    # none: a given movement only, so no pressure
    cases = [solutions[case].built.load_case for case in use]
    edges = panel_edges(operator.project, found, frames)
    made, wrong = moved_loads(operator.project, found, frames, cases, mesh, edges=edges)
    reasons = {(number, use[column]): (why,) for (number, column), why in wrong.items()}
    solved = [column for column, case in enumerate(made) if case is not None]
    panels = range(len(found.panels))
    curved = np.array([frame is not None and frame.cylinder is not None for frame in frames], dtype=bool)
    ways = [None if edge is None or on else stiffened_direction(edge) for edge, on in zip(edges[0], curved)]
    own = OwnBending(np.zeros(loads.along.shape), np.zeros((2, *loads.along.shape)), np.array([way == 1 for way in ways], dtype=bool), np.array([
        0. if ways[number] is None else _most(operator.project, found.panels[number], frames[number], edges[0][number], ways[number])
        for number in panels]), reasons, curved, np.zeros((3, 2, 2, *loads.along.shape)) if curved.any() else None)
    loads = _on_cylinders(operator, found, frames, solutions, edges[0], own, loads, mesh)
    if solved:
        wanted = [made[column] for column in solved]
        if operator.moved:                  # the given movement of a support is in every solution
            wanted.append(_case(cases[0], {}, {}))
        moved, info = solve_linear_many(operator.model, wanted, constraint_mode="auto", allow_unbalanced_free_free=False)
        if info.get("status") != "converged" or not np.isfinite(moved).all():
            reasons.update({(number, use[column]): ("its load case did not converge",) for column in solved for number in panels if ways[number] is not None})
        else:
            moved = moved[:, :len(solved)] - (moved[:, len(solved):] if operator.moved else 0.)
            nothing = SimpleNamespace(pressure_loads={}, nodal_loads={})
            bent = panel_loads(operator, found, frames, moved, [nothing] * len(solved), mesh)
            for column, case in enumerate(use[item] for item in solved):
                for number, way in enumerate(ways):
                    if way is not None and (number, case) not in reasons:
                        own.mean[number, case] = (bent.along, bent.across)[way][number, column]
                        own.slopes[:, number, case] = bent.slopes[way, :, number, column]
    return replace(loads, own=own)
