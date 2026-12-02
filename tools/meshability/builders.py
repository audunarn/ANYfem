"""The 14 small meshability details (plan 2.2). Each ``build_Dxx()`` returns a :class:`Detail`.

Units: metres, newtons, pascals. All details are small (a few hundred to a few thousand elements
at the finest level) and carry one load case, ``default``.
"""

from __future__ import annotations

import math

import numpy as np

from anyfem.model import pinned, support
from anyfem.model.attributes import fixed

from _kit import Detail, Sketch, arc_points, edges_where, faces_near, new_project

SIGMA = 100.0e6  # nominal gross membrane stress for tension details, Pa


def _heywood_kt_gross(d_over_w: float) -> float:
    """Heywood fit for a central circular hole in a finite-width strip, gross-section Kt."""

    r = 1.0 - d_over_w
    return (2.0 + r ** 3) / r


# --------------------------------------------------------------------------------------------
def build_D01():
    """Plate with a circular hole in tension. Kt reference (Heywood, gross section)."""

    t, W, L, R = 0.010, 0.40, 0.80, 0.040
    project = new_project("D01 plate with hole", {"plate": t})
    s = Sketch(project.geometry, normal=(0, 0, 1))
    h = W / 2
    faces = []
    with project.geometry.transaction():
        # Four quadrant faces around the hole inside the central square, plus two end blocks.
        corners = [((h, 0), (h, h), (0, h)), ((0, h), (-h, h), (-h, 0)),
                   ((-h, 0), (-h, -h), (0, -h)), ((0, -h), (h, -h), (h, 0))]
        for q, (c0, c1, c2) in enumerate(corners):
            a0 = 90.0 * q
            p0, pm, p1 = arc_points((0, 0, 0), R, a0, a0 + 90.0)
            edges = [s.arc(p0, pm, p1), s.line(p1, (*c2, 0)), s.line((*c2, 0), (*c1, 0)),
                     s.line((*c1, 0), (*c0, 0)), s.line((*c0, 0), p0)]
            faces.append(s.face(edges))
        for sign in (1, -1):
            x0, x1 = sign * h, sign * L / 2
            faces.append(s.quad((x0, -h, 0), (x1, -h, 0), (x1, 0, 0), (x0, 0, 0)))
            faces.append(s.quad((x0, 0, 0), (x1, 0, 0), (x1, h, 0), (x0, h, 0)))
    for f in faces:
        project.assign_plate(f, "plate")
    left = edges_where(project, lambda a, b: abs(a[0] + L / 2) < 1e-9 and abs(b[0] + L / 2) < 1e-9)
    right = edges_where(project, lambda a, b: abs(a[0] - L / 2) < 1e-9 and abs(b[0] - L / 2) < 1e-9)
    for e in left:
        project.add_support(support(project.edge(e), ux=0.0, uz=0.0))
    # One mid-edge point holds the transverse rigid motion; ux on the whole edge holds rotation.
    project.add_support(support(project.point(s.p((-L / 2, 0, 0))), uy=0.0))
    for e in right:  # membrane problem: the loaded edge is held out of plane too
        project.add_support(support(project.edge(e), uz=0.0))
    case = project.load_case()
    for e in right:
        case.add_line_load(project.edge(e), (SIGMA * t, 0.0, 0.0))
    kt = _heywood_kt_gross(2 * R / W)
    return Detail(project, (0.0, R, 0.0), faces_near(project, (0.0, R, 0.0), 1e-9), t,
                  reference=kt * SIGMA,
                  reference_note=f"Heywood gross Kt={kt:.4f} (d/W={2 * R / W:.2f}); approximate, membrane peak at the hole edge")


BUILDERS = {"D01": build_D01}
