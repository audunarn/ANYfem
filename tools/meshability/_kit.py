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

    def face(self, edges, surface=None, normal=None) -> int:
        """A face on an explicit support whose loop runs counter-clockwise about the support normal.

        Planar by default: the chart is the loop's bounding rectangle (``plane_of``). ``add_face`` orders the
        loop itself and may pick the direction opposing the support normal; strict quad_first then refused a
        flat plate at S3 adjudication ("edge has equal traversal in elements", findings/loop_orientation_repro.py).
        So an opposing loop is reversed and created with the same corner detection ``add_face`` uses.
        """

        from anygeometry.entities import OrientedEdge

        if surface is None:
            surface = self.plane_of(edges, normal)
        u, v = getattr(surface, "u_vector", None), getattr(surface, "v_vector", None)
        if u is None or v is None:  # non-planar supports keep add_face's own loop
            return self.g.add_face(list(edges), surface=surface)
        loop = self.g.order_loop(list(edges))
        pts = []
        for item in loop:
            edge = self.g.edges[item.edge]
            pts.append(np.asarray(self.g.vertex_position(edge.start if item.forward else edge.end), float))
        newell = sum(np.cross(a, b) for a, b in zip(pts, pts[1:] + pts[:1]))
        if float(np.dot(newell, np.cross(np.asarray(u, float), np.asarray(v, float)))) >= 0.0:
            return self.g.add_face(list(edges), surface=surface)
        reverse = tuple(OrientedEdge(item.edge, not item.forward) for item in reversed(loop))
        corners = self.g._detect_corners(reverse) if len(reverse) >= 4 else None  # read only, as add_face does
        return self.g.add_face_from_loop(reverse, corners, surface=surface)

    def plane_of(self, edges, normal=None):
        """Plane whose chart [0, 1]^2 is the loop's bounding rectangle in an orthonormal in-plane frame.

        A Plane chart that does not cover every loop vertex is clamped in preparation and refused there
        ("canonical face contact exceeds its qualified tolerance"; findings/plane_chart_cover_repro.py).
        The normal follows ``normal`` or the sketch's hint when given.
        """

        from anygeometry.surfaces import Plane

        pts = []
        for e in edges:
            edge = self.g.edges[e]
            pts += [np.asarray(self.g.vertex_position(v), float) for v in (edge.start, edge.end)]
        pts = np.unique(np.round(np.asarray(pts), 12), axis=0)
        c = pts.mean(axis=0)
        _, _, vt = np.linalg.svd(pts - c)
        n = vt[2]
        hint = normal if normal is not None else self.normal
        if hint is not None and float(np.dot(n, hint)) < 0.0:
            n = -n
        e1 = vt[0] - float(np.dot(vt[0], n)) * n
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        q = (pts - c) @ np.column_stack((e1, e2))
        lo, hi = q.min(axis=0), q.max(axis=0)
        origin = c + lo[0] * e1 + lo[1] * e2
        return Plane(origin, (hi[0] - lo[0]) * e1, (hi[1] - lo[1]) * e2)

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
