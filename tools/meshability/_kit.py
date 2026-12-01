"""Shared building kit for the meshability details (study harness, no product code).

A builder returns a :class:`Detail`: a small ANYfem project with sections, supports and one
load case, plus the peak point and peak faces the matrix refines around. Builders never set
mesh settings; the case runner owns size, refinement and method.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np


@dataclass
class Detail:
    project: object
    peak_point: Tuple[float, float, float]
    peak_faces: Tuple[int, ...]
    thickness: float  # governing plate thickness at the peak, metres
    reference: Optional[float] = None  # reference peak (Pa), where one exists
    reference_note: str = ""
    zone_radius: Optional[float] = None  # peak-zone radius (m); default 5 t
    load_case: str = "default"
    notes: Dict[str, object] = field(default_factory=dict)


class Sketch:
    """Deduplicating point/line/arc helper over an ANYgeometry model."""

    def __init__(self, geometry, digits: int = 9, normal=None):
        self.g = geometry
        self.normal = None if normal is None else np.asarray(normal, float)
        self.digits = digits
        self.points: Dict[Tuple[float, float, float], int] = {}
        self.lines: Dict[frozenset, int] = {}

    def p(self, xyz: Sequence[float]) -> int:
        key = tuple(round(float(v), self.digits) + 0.0 for v in xyz)
        if key not in self.points:
            self.points[key] = self.g.add_point(*key)
        return self.points[key]

    def line(self, a, b) -> int:
        ia, ib = self.p(a), self.p(b)
        key = frozenset((ia, ib))
        if key not in self.lines:
            self.lines[key] = self.g.add_line(ia, ib)
        return self.lines[key]

    def arc(self, a, via, b) -> int:
        ia, iv, ib = self.p(a), self.p(via), self.p(b)
        key = frozenset((ia, ib, ("arc", iv)))
        if key not in self.lines:
            self.lines[key] = self.g.add_arc(ia, iv, ib)
        return self.lines[key]

    def polyline(self, pts, close=True):
        pts = list(pts)
        pairs = list(zip(pts, pts[1:] + (pts[:1] if close else [])))
        return [self.line(a, b) for a, b in pairs]

    def face(self, edges, surface=None) -> int:
        """A face on an explicit support; planar by default (fitted through the loop's points)."""

        if surface is None:
            surface = self.plane_of(edges)
        return self.g.add_face(list(edges), surface=surface)

    def plane_of(self, edges):
        from anygeometry.surfaces import Plane

        pts = []
        for e in edges:
            edge = self.g.edges[e]
            pts += [np.asarray(self.g.vertex_position(v), float) for v in (edge.start, edge.end)]
        pts = np.unique(np.round(np.asarray(pts), 12), axis=0)
        # Origin and u along the first given edge (the barge builder's convention). A plane whose u axis
        # is rotated off the face's edges was refused by structural preparation ("canonical face contact
        # exceeds its qualified tolerance") on an L-junction that prepares with edge-aligned axes; that
        # sensitivity is recorded as a finding (findings/plane_axis_prep_repro.py).
        first = self.g.edges[edges[0]]
        o = np.asarray(self.g.vertex_position(first.start), float)
        u = np.asarray(self.g.vertex_position(first.end), float) - o
        n = None
        for p in pts:
            c = np.cross(u, p - o)
            if np.linalg.norm(c) > 1e-9 * max(1.0, np.linalg.norm(u)) ** 2:
                n = c
                break
        if n is None:
            raise ValueError("degenerate face loop")
        if self.normal is not None and float(np.dot(n, self.normal)) < 0.0:
            n = -n
        u = u / np.linalg.norm(u)
        n = n / np.linalg.norm(n)
        v = np.cross(n, u)
        return Plane(o, u, v)

    def quad(self, a, b, c, d) -> int:
        return self.face(self.polyline([a, b, c, d]))


def arc_points(center, radius, a0_deg, a1_deg, plane=("x", "y"), offset=0.0):
    """Start, mid and end points of a circular arc in an axis plane."""

    axes = {"x": 0, "y": 1, "z": 2}
    i, j = axes[plane[0]], axes[plane[1]]
    k = 3 - i - j
    out = []
    for a in (a0_deg, 0.5 * (a0_deg + a1_deg), a1_deg):
        v = [0.0, 0.0, 0.0]
        v[i] = center[i] + radius * math.cos(math.radians(a))
        v[j] = center[j] + radius * math.sin(math.radians(a))
        v[k] = center[k] + offset
        out.append(tuple(v))
    return out


def new_project(name: str, sections: Dict[str, float], grade: str = "S355"):
    from anyfem import Project, steel

    project = Project(name=name)
    tmax = max(sections.values())
    project.add_material(steel(grade, tmax))
    for section, t in sections.items():
        project.add_plate_section(section, thickness=t, material=grade)
    return project


def edges_where(project, predicate: Callable[[np.ndarray, np.ndarray], bool]):
    """Edge ids whose straight end points satisfy ``predicate(start, end)``."""

    g = project.geometry
    out = []
    for eid, edge in g.edges.items():
        a = np.asarray(g.vertex_position(edge.start), float)
        b = np.asarray(g.vertex_position(edge.end), float)
        if predicate(a, b):
            out.append(int(eid))
    return sorted(out)


def faces_near(project, point, radius):
    """Faces whose bounding box comes within ``radius`` of ``point``."""

    g = project.geometry
    fids = sorted(g.faces)
    bounds = g.entity_bounds_many(tuple(("face", f) for f in fids))
    p = np.asarray(point, float)
    out = []
    for fid, b in zip(fids, bounds):
        lo, hi = np.asarray(b[:3]), np.asarray(b[3:])
        d = np.linalg.norm(np.maximum(0.0, np.maximum(lo - p, p - hi)))
        if d <= radius:
            out.append(int(fid))
    return tuple(out)
