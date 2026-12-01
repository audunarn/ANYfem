"""Meshability details D09-D13 (plan 2.2, batch B). Each ``build_Dxx()`` returns a :class:`Detail`.

Units: metres, newtons, pascals. One load case, ``default``. D14 (HbeamBoth sub-part) is not
built: the HbeamBoth SAT is not part of the ANYfem repository (no test data file), see the
batch report.
"""

from __future__ import annotations

import math

import numpy as np

from anyfem.model import support

from _kit import Detail, Sketch, arc_points, edges_where, faces_near, new_project

SIGMA = 100.0e6  # nominal membrane stress for tension details, Pa
PRESSURE = 50.0e3  # lateral pressure, Pa


def _face(sk, edges, normal=None):
    """A planar face whose Plane chart [0, 1]^2 covers the whole loop.

    ``Sketch.face`` fits ``Plane(o, u, v)`` from the loop's points but its parallelogram need not
    contain every vertex; then ``face_local_uv`` clamps and structural preparation refuses with
    "canonical face contact exceeds its qualified tolerance" at T-junctions. Here the chart is
    the loop's bounding rectangle in an orthonormal in-plane frame (normal by the hint).
    """

    from anygeometry.surfaces import Plane

    g = sk.g
    pts = []
    for e in edges:
        edge = g.edges[e]
        pts += [np.asarray(g.vertex_position(v), float) for v in (edge.start, edge.end)]
    pts = np.unique(np.round(np.asarray(pts), 12), axis=0)
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c)
    n = vt[2]
    hint = normal if normal is not None else sk.normal
    if hint is not None and float(np.dot(n, hint)) < 0.0:
        n = -n
    e1 = vt[0] - float(np.dot(vt[0], n)) * n
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    q = (pts - c) @ np.column_stack((e1, e2))
    lo, hi = q.min(axis=0), q.max(axis=0)
    origin = c + lo[0] * e1 + lo[1] * e2
    return g.add_face(list(edges), surface=Plane(origin, (hi[0] - lo[0]) * e1, (hi[1] - lo[1]) * e2))


def _quad(sk, a, b, c, d, normal=None):
    return _face(sk, sk.polyline([a, b, c, d]), normal)


def _at_x(project, x):
    return edges_where(project, lambda a, b: abs(a[0] - x) < 1e-9 and abs(b[0] - x) < 1e-9)



# --------------------------------------------------------------------------------------------
def build_D09(stiffeners: str = "shell"):
    """3-bay stiffened panel under lateral pressure, edges simply supported.

    Plate 450 x 450 x 6 mm in z = 0, two longitudinal flat-bar stiffeners 100 x 8 mm (along x at
    y = 0.15, 0.30) on the +z side. ``stiffeners="shell"``: webs are shell strips normal to the
    plate; ``"beam"``: Flatbar beam elements on the plate lines (automatic offset, so the
    beam-shell coupling is eccentric MPCs). Peak: plate bending at the centre of an outer bay
    (simply supported on one long edge, continuous over the stiffener on the other); measured
    on the shell variant (L3/t4: 16.5 MPa there against 9.3 MPa on the stiffener line). Beam
    variant: the stiffener end reaction enters the plate at one node on the supported edge
    x = a, a point-load singularity outside the peak zone (65 MPa at L3/t4, not the detail's peak).
    """

    if stiffeners not in ("shell", "beam"):
        raise ValueError("stiffeners must be 'shell' or 'beam'")
    t, tw, hw = 0.006, 0.008, 0.100
    a, s = 0.45, 0.15
    sections = {"plate": t, "web": tw} if stiffeners == "shell" else {"plate": t}
    project = new_project(f"D09 3-bay stiffened panel ({stiffeners})", sections)
    g = project.geometry
    sk = Sketch(g, normal=(0, 0, 1))
    xs = (0.0, a / 2, a)  # mid-span split: the peak sits on a vertex line, plain quads only
    ys = (0.0, s, 2 * s, 3 * s)
    plate_faces, web_faces = [], []
    with g.transaction():
        for x0, x1 in zip(xs, xs[1:]):
            for y0, y1 in zip(ys, ys[1:]):
                plate_faces.append(_quad(sk, (x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)))
            if stiffeners == "shell":
                for y in ys[1:-1]:
                    web_faces.append(_face(sk, sk.polyline([(x0, y, 0), (x1, y, 0), (x1, y, hw), (x0, y, hw)])))
    for f in plate_faces:
        project.assign_plate(f, "plate")
    for f in web_faces:
        project.assign_plate(f, "web")
    if stiffeners == "beam":
        from anyfem.model.sections import BeamSection

        project.add_beam_section(BeamSection("FB 100x8", "Flatbar", "S355", flange_width=tw,
                                             flange_thickness=hw, web_direction=(0.0, 0.0, 1.0),
                                             offset_mode="automatic"))
        for y in ys[1:-1]:
            for x0, x1 in zip(xs, xs[1:]):
                project.assign_beam(sk.line((x0, y, 0), (x1, y, 0)), "FB 100x8")
    # Simply supported plate edges (uz = 0 on the boundary); in-plane rigid motion held at points.
    boundary = edges_where(project, lambda p, q: (abs(p[2]) < 1e-12 and abs(q[2]) < 1e-12) and (
        (abs(p[0]) < 1e-9 and abs(q[0]) < 1e-9) or (abs(p[0] - a) < 1e-9 and abs(q[0] - a) < 1e-9)
        or (abs(p[1]) < 1e-9 and abs(q[1]) < 1e-9) or (abs(p[1] - 3 * s) < 1e-9 and abs(q[1] - 3 * s) < 1e-9)))
    for e in boundary:
        project.add_support(support(project.edge(e), uz=0.0))
    project.add_support(support(project.point(sk.p((0, 0, 0))), ux=0.0, uy=0.0))
    project.add_support(support(project.point(sk.p((a, 0, 0))), uy=0.0))
    project.add_support(support(project.point(sk.p((0, 3 * s, 0))), ux=0.0))
    if stiffeners == "shell":
        # Transverse frames at the panel ends hold the web ends against tripping.
        for e in _at_x(project, 0.0) + _at_x(project, a):
            p0, p1 = (np.asarray(g.vertex_position(v)) for v in (g.edges[e].start, g.edges[e].end))
            if abs(p0[2] - p1[2]) > 1e-9:
                project.add_support(support(project.edge(e), uy=0.0, uz=0.0))
    case = project.load_case()
    for f in plate_faces:
        case.add_pressure(project.face(f), PRESSURE)
    peak = (a / 2, s / 2, 0.0)  # on the mid-span split line of the outer bay y in [0, s]
    pf = (plate_faces[0], plate_faces[3])  # the two outer-bay plate faces meeting at the peak
    return Detail(project, peak, pf, t, zone_radius=0.05,
                  notes={"stiffeners": stiffeners, "pressure_Pa": PRESSURE})


def build_D09_beam():
    return build_D09("beam")


# --------------------------------------------------------------------------------------------
def build_D10():
    """Stiffened panel with a circular cut-out (R = 30 mm) in the middle bay, tension along x.

    Plate 450 x 450 x 10 mm, two flat-bar shell stiffeners 60 x 8 mm at y = 0.15, 0.30. Uniform
    sigma = 100 MPa on plate and web ends at x = 0.6; x = 0 held in x. Peak at the hole edge
    (top of the hole, theta = 90 deg). No closed-form reference (stiffened, finite bay).
    """

    t, tw, hw = 0.010, 0.008, 0.060
    a, s, R = 0.45, 0.15, 0.030
    project = new_project("D10 stiffened panel with cut-out", {"plate": t, "web": tw})
    g = project.geometry
    sk = Sketch(g, normal=(0, 0, 1))
    h = s / 2
    xc, yc = a / 2, 1.5 * s
    xs = (0.0, xc - h, xc, xc + h, a)
    plate, webs = [], []
    with g.transaction():
        # Middle bay: four quadrant faces around the hole inside the s x s square, then end blocks.
        corners = [((h, 0), (h, h), (0, h)), ((0, h), (-h, h), (-h, 0)),
                   ((-h, 0), (-h, -h), (0, -h)), ((0, -h), (h, -h), (h, 0))]
        for q, (c0, c1, c2) in enumerate(corners):
            a0 = 90.0 * q
            p0, pm, p1 = arc_points((xc, yc, 0), R, a0, a0 + 90.0)
            P = lambda c: (xc + c[0], yc + c[1], 0.0)  # noqa: E731
            edges = [sk.arc(p0, pm, p1), sk.line(p1, P(c2)), sk.line(P(c2), P(c1)),
                     sk.line(P(c1), P(c0)), sk.line(P(c0), p0)]
            plate.append(_face(sk, edges))  # the arc bulges toward the corner: inside the chart
        for x0, x1 in ((0.0, xc - h), (xc + h, a)):
            plate.append(_quad(sk, (x0, s, 0), (x1, s, 0), (x1, yc, 0), (x0, yc, 0)))
            plate.append(_quad(sk, (x0, yc, 0), (x1, yc, 0), (x1, 2 * s, 0), (x0, 2 * s, 0)))
        # Outer bays and webs split at the same x stations (conforming, plain quads).
        for x0, x1 in zip(xs, xs[1:]):
            plate.append(_quad(sk, (x0, 0, 0), (x1, 0, 0), (x1, s, 0), (x0, s, 0)))
            plate.append(_quad(sk, (x0, 2 * s, 0), (x1, 2 * s, 0), (x1, 3 * s, 0), (x0, 3 * s, 0)))
            for y in (s, 2 * s):
                webs.append(_face(sk, sk.polyline([(x0, y, 0), (x1, y, 0), (x1, y, hw), (x0, y, hw)])))
    for f in plate:
        project.assign_plate(f, "plate")
    for f in webs:
        project.assign_plate(f, "web")
    left, right = _at_x(project, 0.0), _at_x(project, a)
    for e in left:
        project.add_support(support(project.edge(e), ux=0.0))
    for e in left + right:  # membrane problem: plate ends held out of plane
        p0, p1 = (np.asarray(g.vertex_position(v)) for v in (g.edges[e].start, g.edges[e].end))
        if abs(p0[2]) < 1e-12 and abs(p1[2]) < 1e-12:
            project.add_support(support(project.edge(e), uz=0.0))
    project.add_support(support(project.point(sk.p((0, 0, 0))), uy=0.0))
    case = project.load_case()
    for e in right:
        p0, p1 = (np.asarray(g.vertex_position(v)) for v in (g.edges[e].start, g.edges[e].end))
        thick = tw if abs(p0[2] - p1[2]) > 1e-9 else t
        case.add_line_load(project.edge(e), (SIGMA * thick, 0.0, 0.0))
    peak = (xc, yc + R, 0.0)
    return Detail(project, peak, (plate[0], plate[1]), t,
                  notes={"sigma_nominal_Pa": SIGMA, "hole_radius_m": R})


# --------------------------------------------------------------------------------------------
def build_D11():
    """Deck-flange clip with a width step (barge_fatigue._add_detail deck flange, local scale).

    A T (web 100 x 8 mm in y = 0, flange 100 x 10 mm in z = 0 pointing to +z) whose flange
    half-width tapers 50 -> 37.5 mm over 200 mm, stays 37.5 mm for 154 mm (the clip at the
    crossing of the two Ts, barge x = 2.5 .. 2.654) and widens back to 50 mm over 40 mm, as in
    the barge's deck_half / _FLAT_HALF. Uniform tension sigma = 100 MPa on the T's end at
    x = 0.6. Peak: the re-entrant corner where the clip ends and the short 40 mm taper starts.
    """

    tf, tw, hw = 0.010, 0.008, 0.100
    wide, narrow = 0.05, 0.0375
    xg = (0.0, 0.10, 0.30, 0.454, 0.494, 0.60)
    half = {0.0: wide, 0.10: wide, 0.30: narrow, 0.454: narrow, 0.494: wide, 0.60: wide}
    L = xg[-1]
    project = new_project("D11 deck-flange clip", {"flange": tf, "web": tw})
    g = project.geometry
    sk = Sketch(g)
    flange, web = [], []
    with g.transaction():
        for x0, x1 in zip(xg, xg[1:]):
            web.append(_face(sk, sk.polyline([(x0, 0, 0), (x1, 0, 0), (x1, 0, hw), (x0, 0, hw)])))
            for k in (-1, 1):
                ring = [(x0, 0, 0), (x1, 0, 0), (x1, k * half[x1], 0), (x0, k * half[x0], 0)]
                flange.append(_face(sk, sk.polyline(ring)))
    for f in flange:
        project.assign_plate(f, "flange")
    for f in web:
        project.assign_plate(f, "web")
    for e in _at_x(project, 0.0):
        project.add_support(support(project.edge(e), ux=0.0))
    project.add_support(support(project.point(sk.p((0, 0, 0))), uy=0.0, uz=0.0))
    project.add_support(support(project.point(sk.p((0, 0, hw))), uy=0.0))
    case = project.load_case()
    for e in _at_x(project, L):
        p0, p1 = (np.asarray(g.vertex_position(v)) for v in (g.edges[e].start, g.edges[e].end))
        thick = tw if abs(p0[2] - p1[2]) > 1e-9 else tf
        case.add_line_load(project.edge(e), (SIGMA * thick, 0.0, 0.0))
    peak = (0.454, narrow, 0.0)
    return Detail(project, peak, (flange[5], flange[7]), tf,
                  notes={"sigma_nominal_Pa": SIGMA, "source": "barge_fatigue._add_detail deck flange clip"})


# --------------------------------------------------------------------------------------------
def _bilge_support(L, p0, p1, p2):
    from anygeometry.nurbs import NurbsSurface

    rows = tuple(((0.0, y, z), (L, y, z)) for (y, z) in (p0, p1, p2))
    return NurbsSurface(2, 1, (0.0, 0.0, 0.0, 1.0, 1.0, 1.0), (0.0, 0.0, 1.0, 1.0), rows)


def build_D12(bilge: str = "single", with_frames: bool = True, split_shell: bool = True):
    """Curved hull patch, 0.6 m long (x), 10 mm shell, with two transverse frames (planar web
    strips 80 x 8 mm, concentric with the shell) at x = 0.2 and 0.4. External pressure 50 kPa
    on the shell; all four shell boundary edges pinned.

    ``bilge="single"`` (default, ``D12``): one Cylinder patch R = 0.3 m from -90 to 0 deg
    (bottom to a vertical side), split at -45 deg into two faces.
    ``bilge="cylinder"`` (``D12c``): a circular bilge (R = 0.3 m, -90..-45 deg) continued by a
    tangent Cylinder R = 0.6 m (-45..-10 deg).
    ``bilge="nurbs"`` (``D12n``): the bilge continued by a tangent NURBS patch (quadratic Bezier
    x straight) up to a vertical side.
    Both two-support forms refuse in structural preparation (reserved ANYgeometry intersection
    code: the tangent seam between the two supports), so the matrix runs ``D12``.
    Peak: frame-shell junction of the frame at x = 0.2, mid-way on the upper patch.
    """

    from anygeometry.nurbs import CurveOnSurface, NurbsCurve
    from anygeometry.surfaces import Cylinder, Plane

    if bilge not in ("single", "cylinder", "nurbs"):
        raise ValueError("bilge must be 'single', 'cylinder' or 'nurbs'")
    t, tw, hw = 0.010, 0.008, 0.080
    L, R = 0.60, 0.30
    stations = (0.0, 0.2, 0.4, 0.6)
    zc = 0.30  # bilge centre (y = 0, z = zc)
    th0, th1 = -90.0, -45.0
    n1 = np.array((math.cos(math.radians(th1)), math.sin(math.radians(th1))))
    p0 = (R * n1[0], zc + R * n1[1])
    if bilge == "single":
        R2, c2, s2 = R, (0.0, zc), 0.0
    elif bilge == "cylinder":
        R2, s2 = 0.60, -10.0
        c2 = (p0[0] - R2 * n1[0], p0[1] - R2 * n1[1])  # tangent at p0
    if bilge == "nurbs":
        tang = (math.sqrt(0.5), math.sqrt(0.5))
        p1 = (p0[0] + 0.15 * tang[0], p0[1] + 0.15 * tang[1])
        p2 = (p1[0], 0.45)
        second = _bilge_support(L, p0, p1, p2)
    else:
        p2 = (c2[0] + R2 * math.cos(math.radians(s2)), c2[1] + R2 * math.sin(math.radians(s2)))
        second = Cylinder(origin=(0.0, c2[0], c2[1]), axis=(1.0, 0.0, 0.0), radial_direction=(0.0, 1.0, 0.0),
                          radius=R2, height=L, start_angle=math.radians(th1),
                          sweep_angle=math.radians(s2 - th1))
    project = new_project(f"D12 curved hull patch ({bilge})", {"shell": t, "frame": tw})
    g = project.geometry
    sk = Sketch(g)
    cyl = Cylinder(origin=(0.0, 0.0, zc), axis=(1.0, 0.0, 0.0), radial_direction=(0.0, 1.0, 0.0),
                   radius=R, height=L, start_angle=math.radians(th0),
                   sweep_angle=math.radians(th1 - th0))
    # Each Cylinder support spans exactly its face's angles: a support overrunning the face
    # (as the tripod skins do) refuses in preparation once a transverse frame plane meets it
    # ("unresolved closed or degenerate arrangement edge"; repro in the batch report).
    shell, frames = [], []

    def X(x, yz):
        return (x, float(yz[0]), float(yz[1]))

    def arc_at(x, centre, r, a0, a1):
        return [(x, q[1], q[2]) for q in arc_points((x, centre[0], centre[1]), r, a0, a1, plane=("y", "z"))]

    arcs = {}

    def arc_edge(x, centre, r, a0, a1):
        """Exact circular arc in the plane x = const (EllipticArc, as the tripod builds rings)."""

        from anygeometry.exact_curves import EllipticArc

        key = (round(x, 9), round(centre[0], 9), round(centre[1], 9), round(r, 9), a0, a1)
        if key not in arcs:
            pts = arc_at(x, centre, r, a0, a1)
            curve = EllipticArc((x, centre[0], centre[1]), (0.0, r, 0.0), (0.0, 0.0, r),
                                math.radians(a0), math.radians(a1 - a0))
            arcs[key] = g.add_curve(sk.p(pts[0]), sk.p(pts[2]), curve)
        return arcs[key]

    def on_nurbs(q0, q1):  # a straight chart segment of the NURBS support
        return CurveOnSurface(second, NurbsCurve(1, (0.0, 0.0, 1.0, 1.0), (q0, q1)))

    cross = {}  # cross-section edge of the upper patch per station
    with g.transaction():
        for x in stations:
            if bilge == "nurbs":
                cross[x] = g.add_curve(sk.p(X(x, p0)), sk.p(X(x, p2)), on_nurbs((0.0, x / L), (1.0, x / L)))
            else:
                cross[x] = arc_edge(x, c2, R2, th1, s2)
        cuts = stations if split_shell else (stations[0], stations[-1])
        for x0, x1 in zip(cuts, cuts[1:]):
            a0, a1 = arc_at(x0, (0.0, zc), R, th0, th1), arc_at(x1, (0.0, zc), R, th0, th1)
            if bilge == "nurbs":
                # NURBS faces need exact chart curves on every edge (axial edges u = 0 / u = 1);
                # the u = 0 one is shared with the cylinder face.
                seam = g.add_curve(sk.p(X(x0, p0)), sk.p(X(x1, p0)), on_nurbs((0.0, x0 / L), (0.0, x1 / L)))
                side = g.add_curve(sk.p(X(x0, p2)), sk.p(X(x1, p2)), on_nurbs((1.0, x0 / L), (1.0, x1 / L)))
            else:
                seam, side = sk.line(X(x0, p0), X(x1, p0)), sk.line(X(x0, p2), X(x1, p2))
            shell.append(sk.face([arc_edge(x0, (0.0, zc), R, th0, th1), seam, arc_edge(x1, (0.0, zc), R, th0, th1),
                                  sk.line(a1[0], a0[0])], surface=cyl))
            shell.append(sk.face([cross[x0], side, cross[x1], seam], surface=second))
        for x in (stations[1:-1] if with_frames else ()):
            ao, ai = arc_at(x, (0.0, zc), R, th0, th1), arc_at(x, (0.0, zc), R - hw, th0, th1)
            # Frames lie in x = const; one chart rectangle covering the whole cross-section.
            fplane = Plane((x, -0.1, -0.1), (0.0, 0.7, 0.0), (0.0, 0.0, 0.7))
            frames.append(sk.face([arc_edge(x, (0.0, zc), R, th0, th1), sk.line(ao[2], ai[2]),
                                   arc_edge(x, (0.0, zc), R - hw, th0, th1), sk.line(ai[0], ao[0])],
                                  surface=fplane))
            if bilge == "nurbs":
                top_in = (x, p2[0] - hw, p2[1])
                inner = [sk.line(X(x, p2), top_in), sk.line(top_in, ai[2])]
            else:
                bi = arc_at(x, c2, R2 - hw, th1, s2)
                inner = [sk.line(X(x, p2), bi[2]), arc_edge(x, c2, R2 - hw, th1, s2)]
            frames.append(sk.face([cross[x]] + inner + [sk.line(ai[2], ao[2])], surface=fplane))
    for f in shell:
        project.assign_plate(f, "shell")
    for f in frames:
        project.assign_plate(f, "frame")
    # Pin every shell boundary edge: the two end stations, the bottom (y = 0) and top (p2) lines.
    bottom = edges_where(project, lambda a, b: abs(a[1]) < 1e-9 and abs(b[1]) < 1e-9 and abs(a[2]) < 1e-9
                         and abs(b[2]) < 1e-9)
    top = edges_where(project, lambda a, b: abs(a[2] - p2[1]) < 1e-9 and abs(b[2] - p2[1]) < 1e-9
                      and abs(a[1] - p2[0]) < 1e-9 and abs(b[1] - p2[0]) < 1e-9)
    for e in sorted(set(bottom + top + _at_x(project, 0.0) + _at_x(project, L))):
        project.add_support(support(project.edge(e), ux=0.0, uy=0.0, uz=0.0))
    case = project.load_case()
    for f in shell:
        case.add_pressure(project.face(f), PRESSURE)
    xpk = 0.2
    if bilge == "nurbs":
        pk = second.evaluate_many(np.asarray([[0.5, xpk / L]]))[0]
    else:
        am = math.radians(0.5 * (th1 + s2))
        pk = (xpk, c2[0] + R2 * math.cos(am), c2[1] + R2 * math.sin(am))
    peak = tuple(float(v) for v in pk)
    pf = tuple(shell[1:4:2]) + tuple(frames[1:2])  # upper patch on both sides of the frame, and the frame
    return Detail(project, peak, pf, t,
                  notes={"pressure_Pa": PRESSURE, "bilge": bilge})


def build_D12_cylinders():
    return build_D12("cylinder")


def build_D12_nurbs():
    return build_D12("nurbs")


# --------------------------------------------------------------------------------------------
def build_D13():
    """Cylinder-cylinder junction (tripod-node analogue): a brace tube (R = 60 mm, 8 mm) along z
    meets a chord tube (R = 150 mm, 12 mm, 0.6 m long, along x). The brace starts 100 mm above
    the chord axis, inside the chord, and crosses the chord wall; the crossing is left to
    structural preparation (reserved ANYgeometry intersection code). Chord ends pinned; brace
    pulled with 50 kN axial. Peak: the chord saddle point (y = R_brace).
    """

    from anygeometry.surfaces import Cylinder

    tc, tb = 0.012, 0.008
    Rc, Rb, Lc = 0.15, 0.06, 0.60
    zb0, zb1 = 0.10, 0.40
    F = 50.0e3
    project = new_project("D13 cylinder-cylinder junction", {"chord": tc, "brace": tb})
    g = project.geometry
    sk = Sketch(g)
    chord, brace = [], []
    with g.transaction():
        # Chord: four quarter faces centred on +z, -y, -z, +y (top face whole under the brace).
        for q in range(4):
            a0 = 45.0 + 90.0 * q
            ends = []
            for x in (-Lc / 2, Lc / 2):
                pts = [(x, Rc * math.cos(math.radians(a)), Rc * math.sin(math.radians(a)))
                       for a in (a0, a0 + 45.0, a0 + 90.0)]
                ends.append(pts)
            surf = Cylinder(origin=(-Lc / 2, 0.0, 0.0), axis=(1.0, 0.0, 0.0), radial_direction=(0.0, 1.0, 0.0),
                            radius=Rc, height=Lc, start_angle=math.radians(a0 - 5.0),
                            sweep_angle=math.radians(100.0))
            chord.append(sk.face([sk.arc(*ends[0]), sk.line(ends[0][2], ends[1][2]), sk.arc(*ends[1]),
                                  sk.line(ends[1][0], ends[0][0])], surface=surf))
        # Brace: two half tubes along z, seams at y = 0 (x = +-Rb).
        for q in range(2):
            a0 = 180.0 * q
            ends = []
            for z in (zb0, zb1):
                ends.append([(Rb * math.cos(math.radians(a)), Rb * math.sin(math.radians(a)), z)
                             for a in (a0, a0 + 90.0, a0 + 180.0)])
            surf = Cylinder(origin=(0.0, 0.0, zb0), axis=(0.0, 0.0, 1.0), radial_direction=(1.0, 0.0, 0.0),
                            radius=Rb, height=zb1 - zb0, start_angle=math.radians(a0 - 5.0),
                            sweep_angle=math.radians(190.0))
            brace.append(sk.face([sk.arc(*ends[0]), sk.line(ends[0][2], ends[1][2]), sk.arc(*ends[1]),
                                  sk.line(ends[1][0], ends[0][0])], surface=surf))
    for f in chord:
        project.assign_plate(f, "chord")
    for f in brace:
        project.assign_plate(f, "brace")
    for x in (-Lc / 2, Lc / 2):
        for e in _at_x(project, x):
            project.add_support(support(project.edge(e), ux=0.0, uy=0.0, uz=0.0))
    top = edges_where(project, lambda a, b: abs(a[2] - zb1) < 1e-9 and abs(b[2] - zb1) < 1e-9)
    case = project.load_case()
    q = F / (2.0 * math.pi * Rb)
    for e in top:
        case.add_line_load(project.edge(e), (0.0, 0.0, q))
    peak = (0.0, Rb, math.sqrt(Rc * Rc - Rb * Rb))
    return Detail(project, peak, faces_near(project, peak, 1e-6), tc,
                  notes={"brace_axial_N": F, "crossing": "left to structural preparation"})


BUILDERS = {"D09": build_D09, "D09b": build_D09_beam, "D10": build_D10, "D11": build_D11,
            "D12": build_D12, "D12c": build_D12_cylinders, "D12n": build_D12_nurbs, "D13": build_D13}
H0 = {"D09": 0.045, "D09b": 0.045, "D10": 0.032, "D11": 0.030, "D12": 0.070, "D12c": 0.070, "D12n": 0.070, "D13": 0.120}
EXPECTED = {"D09": "success", "D09b": "success", "D10": "success", "D11": "success",
            "D12": "success", "D12c": "reserved", "D12n": "reserved", "D13": "reserved"}
