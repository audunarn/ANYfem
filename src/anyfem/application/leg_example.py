"""Tripod leg section example: the straight middle part of one leg, with beams for all stiffening.

The same cylinder as the columns of the floating tripod example, without its joints: the skin is plates, and the longitudinal
stiffeners and the ring girders are beam elements inside it.  Both ends are square, so every panel between two stiffeners and
two ring girders is a rectangle when the skin is unrolled.  The skin has one plate per panel, which the beams follow.

A line has one web direction, so the lines are short (one bay or one stiffener spacing) and the sections say where their webs
point: straight to the axis at the middle of the line.  The automatic direction would take the normal in the middle of a plate,
which on a cylinder is not the normal at a stiffener.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from anygeometry.entities import EntityRef, OrientedEdge
from anygeometry.exact_curves import EllipticArc
from anygeometry.surfaces import Cylinder

from .. import commands
from ..model.attributes import fixed
from ..model.materials import steel
from ..model.project import Project
from ..model.records import AnalysisDefinition
from ..model.sections import BeamSection, PlateSection


@dataclass(frozen=True)
class LegDimensions:
    """Main dimensions in metres; the load in newtons."""

    radius: float = 6.0                   # diameter 12 m, as the columns of the tripod example
    ring_spacing: float = 4.0
    bays: int = 5                         # between ring girders; there is one at each end too
    base_z: float = -16.0                 # still water level at z = 0
    stiffeners_per_turn: int = 48         # 7.5 degree pitch; below 36 the Panels view cannot tell girders from stiffeners
    skin_thickness: float = .022
    stiffener: tuple[float, float] = (.300, .014)                             # flat bar: height, thickness
    ring_girder: tuple[float, float, float, float] = (.600, .014, .200, .020)  # T-bar: web height, web, flange width, flange
    axial_force: float = 100.e6           # compression, along the edge of the skin at the top
    target_size: float = .5
    steel_grade: str = "S355"


LEG_DIMENSIONS = LegDimensions()
LEG_NAME = "Tripod leg section — 12 m diameter, ring girders at 4 m"
_ANALYSIS_NAME = "Linear static - water pressure and axial compression"
_WATER = 1025. * 9.81                     # N/m3


def _names(d: LegDimensions) -> tuple[str, str]:
    (h, t), (hw, tw, b, tf) = d.stiffener, d.ring_girder
    return (f"Stiffener FB {h * 1000:g}×{t * 1000:g}", f"Ring girder T{hw * 1000:g}×{tw * 1000:g}/{b * 1000:g}×{tf * 1000:g}")


def leg_description(d: LegDimensions = LEG_DIMENSIONS) -> str:
    stiffener, girder = _names(d)
    height = d.bays * d.ring_spacing
    return (
        "The straight middle part of one leg of a generic tripod (not a specific design), without its joints: a vertical cylinder of "
        f"{2 * d.radius:g} m diameter and {height:g} m length, from z = {d.base_z:g} m to z = {d.base_z + height:g} m. "
        f"{d.steel_grade} skin of {d.skin_thickness * 1000:g} mm. All stiffening is beam elements on the inside: "
        f"{d.stiffeners_per_turn} longitudinal stiffeners ({stiffener.removeprefix('Stiffener ')}) at {360 / d.stiffeners_per_turn:g}°, and "
        f"{d.bays + 1} ring girders ({girder.removeprefix('Ring girder ')}) at {d.ring_spacing:g} m, also at both ends. "
        "Illustrative loads: water pressure from outside up to z = 0, and "
        f"{d.axial_force / 1e6:g} MN axial compression along the top edge. The skin is fixed at the bottom. "
        "Gravity, waves and the forces from the rest of the tripod are not included, so this is not a design load case.")


def _directions(count: int, half: bool = False) -> list[tuple[float, float]]:
    """Unit vectors around the axis, from +X, exact on the axes; ``half``: in the middle between them."""
    exact = {0: (1., 0.), 1: (0., 1.), 2: (-1., 0.), 3: (0., -1.)}
    result = []
    for j in range(count):
        turn = (j + .5 * half) / count
        result.append(exact[int(4 * turn)] if (4 * turn).is_integer() else (math.cos(math.tau * turn), math.sin(math.tau * turn)))
    return result


def tripod_leg_section(d: LegDimensions = LEG_DIMENSIONS) -> Project:
    """Build the leg section example project."""

    R, N, bays = float(d.radius), int(d.stiffeners_per_turn), int(d.bays)
    if N < 8 or N % 4 or N != d.stiffeners_per_turn:
        raise ValueError("stiffeners_per_turn must be a multiple of 4, and at least 8")
    if bays < 1 or bays != d.bays:
        raise ValueError("bays must be a whole number of at least 1")
    if min(R, d.ring_spacing, d.skin_thickness, d.target_size, *d.stiffener, *d.ring_girder) <= 0.:
        raise ValueError("dimensions must be positive")
    if max(d.stiffener[0], d.ring_girder[0] + d.ring_girder[3]) >= R:
        raise ValueError("stiffeners and ring girders must be lower than the radius")

    project = Project(name=LEG_NAME if d == LEG_DIMENSIONS else "Tripod leg section")
    stack = commands.CommandStack(project)
    stack.run(commands.AddMaterial(steel(d.steel_grade, max(d.skin_thickness, d.stiffener[1], d.ring_girder[1], d.ring_girder[3]))))
    skin = f"Skin {d.skin_thickness * 1000:g} mm"
    stack.run(commands.AddPlateSection(PlateSection(skin, d.skin_thickness, d.steel_grade)))
    g = project.geometry
    levels = [d.base_z + i * d.ring_spacing for i in range(bays + 1)]
    at_stiffener, between = _directions(N), _directions(N, half=True)

    points = [[g.add_point(R * c, R * s, z) for c, s in at_stiffener] for z in levels]
    rings = [[g.add_curve(row[j], row[(j + 1) % N], EllipticArc((0., 0., z), (R, 0., 0.), (0., R, 0.), math.tau * j / N, math.tau / N))
              for j in range(N)] for z, row in zip(levels, points)]
    stiffeners = [[g.add_line(low[j], high[j]) for low, high in zip(points, points[1:])] for j in range(N)]
    part = g.add_part(name="Leg section")
    faces = []
    for i in range(bays):
        for j in range(N):
            loop = (OrientedEdge(rings[i][j], True), OrientedEdge(stiffeners[(j + 1) % N][i], True),
                    OrientedEdge(rings[i + 1][j], False), OrientedEdge(stiffeners[j][i], False))
            # The seam of the full turn of the surface lies outside the plate, one pitch before it.
            faces.append(g.add_face_from_loop(loop, (0, 1, 2, 3), surface=Cylinder(
                (0., 0., levels[0] - 1.), (0., 0., 1.), (1., 0., 0.), R, levels[-1] - levels[0] + 2.,
                start_angle=math.tau * (j - 1) / N, sweep_angle=math.tau)))
    g.add_sheet(faces, part_id=part, name="Skin")
    project.assign_plates(faces, skin)

    stiffener, girder = _names(d)
    # Before the sections: a line without a member gets one of its own when a section is assigned.
    g.add_members([[OrientedEdge(e, True) for e in lines] for lines in (*stiffeners, *rings)], part_id=part, names=[
        *(f"{stiffener} {j + 1}" for j in range(N)), *(f"{girder} z = {z:g} m" for z in levels)])
    (h, t), (hw, tw, b, tf) = d.stiffener, d.ring_girder
    for name, profile, directions, lines, pitch in (
            (stiffener, dict(profile="Flatbar", flange_width=t, flange_thickness=h), at_stiffener, stiffeners, 0.),
            (girder, dict(profile="T-bar", web_height=hw, web_thickness=tw, flange_width=b, flange_thickness=tf), between,
             list(zip(*rings)), .5)):
        for j, (c, s) in enumerate(directions):
            section = f"{name} at {360 * (j + pitch) / N:06.2f}°"
            stack.run(commands.AddBeamSection(BeamSection(section, material=d.steel_grade, web_direction=(-c, -s, 0.),
                                                          offset_mode="automatic", **profile)))
            project.assign_beams(lines[j], section)
    for name, kind, items in (("Skin", "face", faces), ("Longitudinal stiffeners", "edge", [e for line in stiffeners for e in line]),
                              ("Ring girders", "edge", [e for ring in rings for e in ring])):
        g.add_to_group(name, [EntityRef(kind, item) for item in items])

    for edge in rings[0]:
        stack.run(commands.AddSupport(fixed(EntityRef("edge", edge), name=f"Fixed z = {levels[0]:g} m")))
    for edge in rings[-1]:
        stack.run(commands.AddLineLoad(EntityRef("edge", edge), (0., 0., -d.axial_force / (math.tau * R))))
    wet = [face for i in range(bays) if levels[i] < 0. for face in faces[i * N:(i + 1) * N]]
    if wet:
        for face in wet:
            stack.run(commands.AddWetSurface(EntityRef("face", face), name="Skin, outside", fluid_side="away_from_point",
                                             interior_point=(0., 0., .5 * (levels[0] + levels[-1]))))
        stack.run(commands.AddWetPressure(expression=f"{_WATER:g} * max(0, -z)", name="Water pressure up to z = 0"))
    project.target_size = d.target_size
    project.add_analysis(AnalysisDefinition(_ANALYSIS_NAME))
    return project
