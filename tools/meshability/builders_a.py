"""Meshability details D02-D08 (agentA batch). Each ``build_Dxx()`` returns a :class:`Detail`.

Units: metres, newtons, pascals. One load case, ``default``. Builders never set mesh settings.
"""

from __future__ import annotations

import math

import numpy as np

from anyfem.model import support
from anyfem.model.attributes import fixed

from _kit import Detail, Sketch, arc_points, edges_where, faces_near, new_project

SIGMA = 100.0e6  # nominal gross membrane stress for tension details, Pa


X, Y, Z = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)


def _pface(s, pts, u, v):
    """Planar face on an explicit orthonormal Plane (origin at the first point, u and v normalised).

    Used instead of ``Sketch.face``'s fitted plane (diagonal, non-unit u/v) because structural
    preparation refused an L-junction of split plates on the fitted planes and accepted the same
    geometry on axis-aligned ones (repro: C:/w/m0work/agentA/repro_d07_prep.py).
    """

    from anygeometry.surfaces import Plane

    u = np.asarray(u, float) / np.linalg.norm(u)
    v = np.asarray(v, float)
    v = v - np.dot(v, u) * u
    v = v / np.linalg.norm(v)
    return s.face(s.polyline(pts), surface=Plane(np.asarray(pts[0], float), u, v))


# --------------------------------------------------------------------------------- helpers
def _mirror4(s, quadrant_faces):
    """Build each first-quadrant face (list of ("L", a, b) / ("A", a, m, b) in x-y) in all 4 quadrants."""

    faces = []
    for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
        def m(p):
            return (sx * p[0], sy * p[1], 0.0)
        for spec in quadrant_faces:
            edges = []
            for e in spec:
                if e[0] == "L":
                    edges.append(s.line(m(e[1]), m(e[2])))
                else:
                    edges.append(s.arc(m(e[1]), m(e[2]), m(e[3])))
            if sx * sy < 0:
                edges.reverse()
            faces.append(s.face(edges))
    return faces


def _end_blocks(s, h, x_end, y_breaks):
    """Quads x in [h, x_end] (both signs) between consecutive +-y breaks (breaks given >= 0)."""

    ys = sorted({-y for y in y_breaks} | set(y_breaks))
    faces = []
    for sign in (1, -1):
        x0, x1 = sign * h, sign * x_end
        for y0, y1 in zip(ys, ys[1:]):
            pts = [(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)]
            if sign < 0:
                pts.reverse()
            faces.append(s.quad(*pts))
    return faces


def _tension_supports_and_load(project, s, L, t, stress=SIGMA):
    """D01 scheme: x = -L/2 held in ux, uz; one point in uy; x = +L/2 held in uz and loaded in +x."""

    left = edges_where(project, lambda a, b: abs(a[0] + L / 2) < 1e-9 and abs(b[0] + L / 2) < 1e-9)
    right = edges_where(project, lambda a, b: abs(a[0] - L / 2) < 1e-9 and abs(b[0] - L / 2) < 1e-9)
    for e in left:
        project.add_support(support(project.edge(e), ux=0.0, uz=0.0))
    project.add_support(support(project.point(s.p((-L / 2, 0, 0))), uy=0.0))
    for e in right:
        project.add_support(support(project.edge(e), uz=0.0))
    case = project.load_case()
    for e in right:
        case.add_line_load(project.edge(e), (stress * t, 0.0, 0.0))


# --------------------------------------------------------------------------------------------
def build_D02():
    """Rounded-rectangle slot (80 x 20 mm, end radius 10 mm) across the load in a plate in tension."""

    t, W, L = 0.010, 0.32, 0.48
    a, r = 0.040, 0.010  # half slot length (y), end radius = half slot width (x)
    yb = a - r
    h = W / 2
    project = new_project("D02 slot in tension", {"plate": t})
    s = Sketch(project.geometry, normal=(0, 0, 1))
    c45 = math.cos(math.radians(45.0))
    with project.geometry.transaction():
        quadrant = [
            [("L", (r, 0), (h, 0)), ("L", (h, 0), (h, yb)), ("L", (h, yb), (r, yb)), ("L", (r, yb), (r, 0))],
            [("A", (r, yb), (r * c45, yb + r * c45), (0, a)), ("L", (0, a), (0, h)), ("L", (0, h), (h, h)),
             ("L", (h, h), (h, yb)), ("L", (h, yb), (r, yb))],
        ]
        faces = _mirror4(s, quadrant) + _end_blocks(s, h, L / 2, (0.0, yb, h))
    for f in faces:
        project.assign_plate(f, "plate")
    _tension_supports_and_load(project, s, L, t)
    peak = (0.0, a, 0.0)
    peak_faces = (faces[1], faces[3])  # the two slot-end faces meeting at the slot tip
    # Rough estimate only (not a reference): equivalent ellipse 1 + 2 sqrt(a/r) = 5.0 (infinite
    # plate) overestimates a slot; finite width 2a/W = 0.25 raises it. No defensible closed form.
    return Detail(project, peak, peak_faces, t, reference=None,
                  reference_note="none: no defensible closed form for a rounded slot in a finite strip "
                                 "(equivalent-ellipse Kt=5.0 net of width effects is only indicative)",
                  notes={"nominal_gross_stress": SIGMA, "slot": "80x20 mm, r=10 mm, long axis across load"})


# --------------------------------------------------------------------------------------------
def build_D03():
    """Sharp-cornered rectangular cut-out (40 x 80 mm, long axis across the load) in a plate in tension."""

    t, W, L = 0.010, 0.32, 0.48
    c, a = 0.020, 0.040  # half cut-out size along x (load) and y
    h = W / 2
    project = new_project("D03 sharp cut-out in tension", {"plate": t})
    s = Sketch(project.geometry, normal=(0, 0, 1))
    with project.geometry.transaction():
        quadrant = [
            [("L", (c, 0), (h, 0)), ("L", (h, 0), (h, a)), ("L", (h, a), (c, a)), ("L", (c, a), (c, 0))],
            [("L", (c, a), (h, a)), ("L", (h, a), (h, h)), ("L", (h, h), (c, h)), ("L", (c, h), (c, a))],
            [("L", (0, a), (c, a)), ("L", (c, a), (c, h)), ("L", (c, h), (0, h)), ("L", (0, h), (0, a))],
        ]
        faces = _mirror4(s, quadrant) + _end_blocks(s, h, L / 2, (0.0, a, h))
    for f in faces:
        project.assign_plate(f, "plate")
    _tension_supports_and_load(project, s, L, t)
    peak = (c, a, 0.0)
    return Detail(project, peak, tuple(faces[:3]), t, reference=None,
                  reference_note="none: re-entrant 90 deg corner, the elastic peak is singular",
                  notes={"nominal_gross_stress": SIGMA, "cutout": "40 x 80 mm sharp corners"})


# --------------------------------------------------------------------------------------------
def build_D04(stiffener: str = "beam"):
    """Lightening hole (D = 100 mm) in a 500 x 250 web, flat-bar edge stiffener on the hole edge.

    ``stiffener="beam"``: flat bar 60 x 10 as centreline beam elements on the four hole arcs.
    ``stiffener="none"``: bare hole (diagnostic only). Web in pure shear tau = 50 MPa from edge
    shear flows on all four edges (self-equilibrated; supports carry no load).
    """

    from anyfem.model.sections import BeamSection

    t, L, H, R = 0.010, 0.50, 0.25, 0.050
    h = H / 2
    tau = 50.0e6  # mean shear stress over the gross web, Pa
    project = new_project("D04 web lightening hole with flat bar", {"web": t})
    s = Sketch(project.geometry, normal=(0, 0, 1))
    faces, arcs = [], []
    with project.geometry.transaction():
        corners = [((h, 0), (h, h), (0, h)), ((0, h), (-h, h), (-h, 0)),
                   ((-h, 0), (-h, -h), (0, -h)), ((0, -h), (h, -h), (h, 0))]
        for q, (c0, c1, c2) in enumerate(corners):
            p0, pm, p1 = arc_points((0, 0, 0), R, 90.0 * q, 90.0 * q + 90.0)
            arc = s.arc(p0, pm, p1)
            arcs.append(arc)
            edges = [arc, s.line(p1, (*c2, 0)), s.line((*c2, 0), (*c1, 0)),
                     s.line((*c1, 0), (*c0, 0)), s.line((*c0, 0), p0)]
            faces.append(s.face(edges))
        faces += _end_blocks(s, h, L / 2, (0.0, h))
    for f in faces:
        project.assign_plate(f, "web")
    if stiffener == "beam":
        project.add_beam_section(BeamSection("hole_fb", "Flatbar", "S355", flange_width=0.060,
                                             flange_thickness=0.010, offset_mode="centerline",
                                             web_direction=(0.0, 0.0, 1.0)))
        for e in arcs:
            project.assign_beam(e, "hole_fb")
    # Pure shear panel: self-equilibrated edge shear flows tau*t on all four edges (no clamped
    # corners); boundary held out of plane, one corner in ux, uy and a second corner in uy.
    case = project.load_case()
    for axis, half, sign_vec in ((0, L / 2, (0.0, 1.0, 0.0)), (1, h, (1.0, 0.0, 0.0))):
        for side in (1, -1):
            for e in edges_where(project, lambda a, b: abs(a[axis] - side * half) < 1e-9 and abs(b[axis] - side * half) < 1e-9):
                project.add_support(support(project.edge(e), uz=0.0))
                case.add_line_load(project.edge(e), tuple(side * tau * t * c for c in sign_vec))
    project.add_support(support(project.point(s.p((-L / 2, -h, 0))), ux=0.0, uy=0.0))
    project.add_support(support(project.point(s.p((L / 2, -h, 0))), uy=0.0))
    ang = math.radians(PEAK_ANGLE_D04)
    peak = (round(R * math.cos(ang), 12) + 0.0, round(R * math.sin(ang), 12) + 0.0, 0.0)
    near = tuple(faces[i] for i in range(4) if 90.0 * i - 1e-9 <= PEAK_ANGLE_D04 <= 90.0 * i + 90.0 + 1e-9)
    return Detail(project, peak, near, t, reference=None,
                  reference_note="none: stiffened hole under combined shear and bending",
                  notes={"stiffener": stiffener, "mean_shear": tau, "flat_bar": "60 x 10 centreline beams on arcs"})


PEAK_ANGLE_D04 = 90.0  # hole-edge angle of the peak (deg): crown, from a native h=12.5 mm run (peak flat 0-100 deg)


# --------------------------------------------------------------------------------------------
def build_D05():
    """Shell T-joint: web (y = 0) standing on a flange (z = 0); web bent as a cantilever from the flange."""

    tw, tf = 0.010, 0.012
    Lx, B, Hw = 0.15, 0.20, 0.10
    q = 100.0e6 * tw ** 2 / (6.0 * Hw)  # nominal web root bending stress 6 q Hw / tw^2 = 100 MPa
    project = new_project("D05 T-joint in bending", {"web": tw, "flange": tf})
    s = Sketch(project.geometry)
    with project.geometry.transaction():
        f1 = s.face(s.polyline([(0, 0, 0), (Lx, 0, 0), (Lx, B / 2, 0), (0, B / 2, 0)]))
        f2 = s.face(s.polyline([(0, -B / 2, 0), (Lx, -B / 2, 0), (Lx, 0, 0), (0, 0, 0)]))
        web = s.face(s.polyline([(0, 0, 0), (Lx, 0, 0), (Lx, 0, Hw), (0, 0, Hw)]))
    project.assign_plate(f1, "flange")
    project.assign_plate(f2, "flange")
    project.assign_plate(web, "web")
    for e in edges_where(project, lambda a, b: abs(abs(a[1]) - B / 2) < 1e-9 and abs(abs(b[1]) - B / 2) < 1e-9):
        project.add_support(fixed(project.edge(e)))
    case = project.load_case()
    for e in edges_where(project, lambda a, b: abs(a[2] - Hw) < 1e-9 and abs(b[2] - Hw) < 1e-9):
        case.add_line_load(project.edge(e), (0.0, q, 0.0))
    peak = (Lx / 2, 0.0, 0.0)
    return Detail(project, peak, (f1, f2, web), tw, reference=None,
                  reference_note="none: beam value 6qH/t^2 = 100 MPa is sigma_z only; anticlastic sigma_x "
                                 "and the free ends make the von Mises peak differ",
                  notes={"nominal_web_root_bending": 100.0e6})


# --------------------------------------------------------------------------------------------
def build_D06():
    """Cruciform: plate z = 0 (continuous, loaded in x tension) crossed by plate x = 0 along y."""

    t = 0.010
    Lh, B, Hh = 0.15, 0.15, 0.075
    project = new_project("D06 cruciform in tension", {"main": t, "cross": t})
    s = Sketch(project.geometry)
    with project.geometry.transaction():
        m1 = s.face(s.polyline([(-Lh, 0, 0), (0, 0, 0), (0, B, 0), (-Lh, B, 0)]))
        m2 = s.face(s.polyline([(0, 0, 0), (Lh, 0, 0), (Lh, B, 0), (0, B, 0)]))
        c1 = s.face(s.polyline([(0, 0, 0), (0, B, 0), (0, B, Hh), (0, 0, Hh)]))
        c2 = s.face(s.polyline([(0, 0, -Hh), (0, B, -Hh), (0, B, 0), (0, 0, 0)]))
    for f in (m1, m2):
        project.assign_plate(f, "main")
    for f in (c1, c2):
        project.assign_plate(f, "cross")
    L = 2 * Lh
    _tension_supports_and_load(project, s, L, t)
    peak = PEAK_D06
    return Detail(project, peak, (m1, m2, c1, c2), t, reference=None,
                  reference_note="none: shell cruciform, mild Poisson restraint at the crossing line",
                  notes={"nominal_gross_stress": SIGMA})


PEAK_D06 = (0.0, 0.0, 0.0)  # crossing-line end at the free edge y = 0 (from the (L0, none, auto) run)


# --------------------------------------------------------------------------------------------
def build_D07(snipe: float = 0.020, flange: bool = True, bracket: bool = True):
    """Knee bracket (200 x 200, flanged free edge) between a deck (z = 0) and a bulkhead (x = 0).

    Deck fixed at x = 0.5; bulkhead top (z = 0.4) loaded in +x: constant deck moment 0.4 q,
    transferred through the bracket; hot spot at the bracket toe on the deck (0.2, 0, 0).
    The 60 x 10 face flat on the free edge is sniped ``snipe`` (x and z) short of toe and heel.
    ``snipe=0`` runs it into the toe and heel: structural preparation refuses that model
    (repro: C:/w/m0work/agentA/repro_d07_fullflange_prep.py). ``flange``/``bracket`` are diagnostics.
    """

    td, tb, tk, tf = 0.012, 0.012, 0.010, 0.010
    Ld, Hb, B, a, bf = 0.50, 0.40, 0.20, 0.20, 0.060
    q = 2.0e4  # N/m on the bulkhead top edge
    project = new_project("D07 knee bracket", {"deck": td, "bulkhead": tb, "bracket": tk, "flange": tf})
    s = Sketch(project.geometry)
    ys = (-B / 2, 0.0, B / 2)
    deck, bhd = [], []
    with project.geometry.transaction():
        for x0, x1 in ((0.0, a), (a, Ld)):
            for y0, y1 in zip(ys, ys[1:]):
                deck.append(_pface(s, [(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)], X, Y))
        for z0, z1 in ((0.0, a), (a, Hb)):
            for y0, y1 in zip(ys, ys[1:]):
                bhd.append(_pface(s, [(0, y0, z0), (0, y1, z0), (0, y1, z1), (0, y0, z1)], Y, Z))
        p1, p2 = (a - snipe, 0.0, snipe), (snipe, 0.0, a - snipe)
        loop = [(0, 0, 0), (a, 0, 0)] + ([p1, p2] if (flange and snipe > 0) else []) + [(0, 0, a)]
        brk = [_pface(s, loop, X, Z)] if bracket else []
        flange = [_pface(s, [p1, p2, (p2[0], y, p2[2]), (p1[0], y, p1[2])], (-1, 0, 1), Y)
                  for y in (bf / 2, -bf / 2)] if flange else []
    for f in deck:
        project.assign_plate(f, "deck")
    for f in bhd:
        project.assign_plate(f, "bulkhead")
    for f in brk:
        project.assign_plate(f, "bracket")
    for f in flange:
        project.assign_plate(f, "flange")
    for e in edges_where(project, lambda p, r: abs(p[0] - Ld) < 1e-9 and abs(r[0] - Ld) < 1e-9):
        project.add_support(fixed(project.edge(e)))
    case = project.load_case()
    for e in edges_where(project, lambda p, r: abs(p[2] - Hb) < 1e-9 and abs(r[2] - Hb) < 1e-9):
        case.add_line_load(project.edge(e), (q, 0.0, 0.0))
    peak = (a, 0.0, 0.0)
    near = tuple(f for f in faces_near(project, peak, 1e-9) if f in deck)
    return Detail(project, peak, near, td, reference=None,
                  reference_note="none: bracket-toe hot spot (shell line-attachment end)",
                  notes={"nominal_deck_moment_per_m": q * Hb, "snipe": snipe,
                         "nominal_deck_bending_stress": 6.0 * q * Hb / td ** 2})


# --------------------------------------------------------------------------------------------
def build_D08(angle_deg: float = 150.0):
    """Knuckle: panel 1 (z = 0, x < 0) and panel 2 rising at 180 - angle_deg from the knuckle x = 0.

    Left end x = -L1 held in ux, uz (rotation free) plus one point in uy; far end of panel 2 held in
    uz and loaded in +x. The knuckle moment M = F e L1 / S (e = rise of panel 2, S = horizontal span)
    is statically determinate and largest at the knuckle.
    """

    t, L1, L2, W = 0.010, 0.20, 0.20, 0.20
    q = 1.0e5  # N/m
    phi = math.radians(180.0 - angle_deg)
    xe, ze = L2 * math.cos(phi), L2 * math.sin(phi)
    project = new_project(f"D08 knuckle {angle_deg:g} deg", {"plate": t})
    s = Sketch(project.geometry)
    with project.geometry.transaction():
        p1 = s.face(s.polyline([(-L1, 0, 0), (0, 0, 0), (0, W, 0), (-L1, W, 0)]))
        p2 = s.face(s.polyline([(0, 0, 0), (xe, 0, ze), (xe, W, ze), (0, W, 0)]))
    project.assign_plate(p1, "plate")
    project.assign_plate(p2, "plate")
    left = edges_where(project, lambda a, b: abs(a[0] + L1) < 1e-9 and abs(b[0] + L1) < 1e-9)
    right = edges_where(project, lambda a, b: (abs(a[0] - xe) < 1e-9 and abs(b[0] - xe) < 1e-9
                                               and abs(a[2] - ze) < 1e-9 and abs(b[2] - ze) < 1e-9))
    for e in left:
        project.add_support(support(project.edge(e), ux=0.0, uz=0.0))
    project.add_support(support(project.point(s.p((-L1, 0, 0))), uy=0.0))
    for e in right:
        project.add_support(support(project.edge(e), uz=0.0))
    case = project.load_case()
    for e in right:
        case.add_line_load(project.edge(e), (q, 0.0, 0.0))
    span = L1 + xe
    mk = q * ze * L1 / span
    peak = (0.0, W / 2, 0.0)
    return Detail(project, peak, (p1, p2), t, reference=None,
                  reference_note="none: beam knuckle value N/t + 6M/t^2 is sigma_x only; anticlastic "
                                 "and free-edge effects change the von Mises peak",
                  notes={"angle_deg": angle_deg, "knuckle_moment_per_m": mk,
                         "nominal_knuckle_stress": 6.0 * mk / t ** 2 + q / t})


BUILDERS = {"D02": build_D02, "D03": build_D03, "D04": build_D04, "D05": build_D05,
            "D06": build_D06, "D07": build_D07, "D08": build_D08}
H0 = {"D02": 0.03, "D03": 0.035, "D04": 0.03, "D05": 0.015, "D06": 0.025, "D07": 0.03, "D08": 0.02}
EXPECTED = {"D02": "success", "D03": "singular", "D04": "success", "D05": "success",
            "D06": "success", "D07": "singular", "D08": "success"}
