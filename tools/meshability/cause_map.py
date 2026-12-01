"""Per-triangle cause analysis on a (possibly refused) mesh: working-to-source face map, size transitions.

A refused mesh carries working-geometry face ids (structural preparation splits faces at intersections)
and the preparation lineage is only published with an admitted mesh, so the working-to-source map is
rebuilt geometrically (planar loop test; arcs approximated by chords). Size transitions are found on the
mesh itself: a geometry edge whose two sides lie on source faces with different requested sizes, which
includes intersection lines created by preparation. Diagnostic only.
"""

from __future__ import annotations

import collections
import math

import numpy as np

FLOOR = dict(min_angle=15.0, max_angle=150.0, edge_ratio=4.0)


def segs_dist(p, A, B):
    if len(A) == 0:
        return float("inf")
    AB = B - A
    t = np.clip(np.einsum("ij,ij->i", p - A, AB) / np.maximum(np.einsum("ij,ij->i", AB, AB), 1e-300), 0.0, 1.0)
    return float(np.min(np.linalg.norm(p - (A + t[:, None] * AB), axis=1)))


def poly_dist(p, pts):
    return segs_dist(p, pts[:-1], pts[1:]) if len(pts) > 1 else float(np.linalg.norm(p - pts[0]))


def tri_metrics(P):
    a, b, c = P
    angs = []
    for x, y, z in ((a, b, c), (b, c, a), (c, a, b)):
        u, v = y - x, z - x
        angs.append(math.degrees(math.atan2(np.linalg.norm(np.cross(u, v)), np.dot(u, v))))
    L = sorted(np.linalg.norm(e) for e in (b - a, c - b, a - c))
    return min(angs), max(angs), L[2] / L[0] if L[0] > 0 else float("inf")


class SourceLocator:
    def __init__(self, geometry):
        self.faces = []
        for f, face in geometry.faces.items():
            pts = []
            for item in face.loop:
                edge = geometry.edges[item.edge]
                v = edge.start if item.forward else edge.end
                pts.append(np.asarray(geometry.vertex_position(v), float))
            P = np.array(pts)
            n = np.zeros(3)
            for a, b in zip(P, np.roll(P, -1, axis=0)):
                n += np.cross(a, b)
            if np.linalg.norm(n) == 0:
                continue
            n /= np.linalg.norm(n)
            u = P[1] - P[0]
            u = u - n * np.dot(u, n)
            u /= np.linalg.norm(u)
            w = np.cross(n, u)
            c = P.mean(axis=0)
            self.faces.append((int(f), c, n, u, w, np.stack([(P - c) @ u, (P - c) @ w], axis=1)))

    def locate(self, p, tol):
        best = None
        for f, c, n, u, w, poly in self.faces:
            d = abs(float(np.dot(p - c, n)))
            if d > tol:
                continue
            x, y = float(np.dot(p - c, u)), float(np.dot(p - c, w))
            inside = False
            for (x1, y1), (x2, y2) in zip(poly, np.roll(poly, -1, axis=0)):
                if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
                    inside = not inside
            if inside and (best is None or d < best[0]):
                best = (d, f)
        return None if best is None else best[1]


def face_sizes(project, target, refinements):
    sizes = {int(f): target for f in project.geometry.faces}
    spheres = []
    for r in refinements:
        if r.ref is not None and r.ref.kind == "face":
            f = int(r.ref.id)
            sizes[f] = r.size if r.mode == "override" else min(sizes.get(f, target), r.size)
        elif r.center is not None:
            spheres.append((np.asarray(r.center, float), float(r.radius), float(r.size)))
    return sizes, spheres


def analyse(project, mesh, target, refinements):
    g = project.geometry
    sizes, spheres = face_sizes(project, target, refinements)
    xyz = {int(n): np.asarray(v, float) for n, v in mesh.nodes.items()}
    cells = {int(e): tuple(int(n) for n in c) for table in (mesh.tris, mesh.quads) for e, c in table.items()}
    face_of = {int(e): int(f) for f, els in mesh.elements_of_face.items() for e in els}
    extent = float(np.max(np.ptp(np.array(list(xyz.values())), axis=0)))
    tol = 1e-6 * max(1.0, extent)
    locator = SourceLocator(g)
    source_of = {}
    for wf, els in mesh.elements_of_face.items():
        wf = int(wf)
        if wf in g.faces:
            source_of[wf] = wf
            continue
        votes = collections.Counter()
        for e in list(els)[:5]:
            conn = cells[int(e)]
            c = np.mean([xyz[n] for n in (conn[:3] if int(e) in mesh.tris else conn[:4])], axis=0)
            votes[locator.locate(c, tol)] += 1
        source_of[wf] = votes.most_common(1)[0][0] if votes else None
    unmapped = sorted(f for f, s_ in source_of.items() if s_ is None)

    def size_of(wf):
        sf = source_of.get(wf)
        return None if sf is None else sizes.get(sf, target)

    pair_faces = collections.defaultdict(set)
    for e, conn in cells.items():
        corners = conn[:3] if e in mesh.tris else conn[:4]
        for a, b in zip(corners, corners[1:] + corners[:1]):
            pair_faces[frozenset((a, b))].add(face_of.get(e))
    edges = {}
    face_edges = collections.defaultdict(list)
    for e, nodes in mesh.nodes_of_edge.items():
        nodes = [int(n) for n in nodes]
        if len(nodes) < 2:
            continue
        pts = np.array([xyz[n] for n in nodes])
        wfs = sorted({f for a, b in zip(nodes, nodes[1:]) for f in pair_faces.get(frozenset((a, b)), ())
                      if f is not None})
        fsz = [x for x in (size_of(f) for f in wfs) if x is not None]
        length = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
        edges[int(e)] = {"pts": pts, "faces": wfs, "source_faces": [source_of.get(f) for f in wfs], "sizes": fsz,
                         "length": length, "divisions": len(pts) - 1,
                         "transition": bool(fsz) and max(fsz) > min(fsz) * (1 + 1e-9)}
        for f in wfs:
            face_edges[f].append(int(e))
    transition = [e for e, d in edges.items() if d["transition"]]
    TA = np.concatenate([edges[e]["pts"][:-1] for e in transition]) if transition else np.zeros((0, 3))
    TB = np.concatenate([edges[e]["pts"][1:] for e in transition]) if transition else np.zeros((0, 3))
    width = {}
    for f, els in mesh.elements_of_face.items():
        pts = np.array([xyz[n] for e in els for n in cells[int(e)]])
        if len(pts) < 3:
            continue
        c = pts - pts.mean(axis=0)
        _, _, vt = np.linalg.svd(c, full_matrices=False)
        proj = c @ vt[:2].T
        width[int(f)] = float(min(np.ptp(proj[:, 0]), np.ptp(proj[:, 1])))

    def local_size(f, p):
        s_ = size_of(f)
        if s_ is None:
            return None  # face not mapped to a source face: no size observation
        for c, r, sz in spheres:
            if np.linalg.norm(p - c) <= r:
                s_ = min(s_, sz)
        return s_

    rows, unmapped_rows = [], []
    for e, conn in sorted(mesh.tris.items()):
        P = np.array([xyz[int(n)] for n in conn[:3]])
        amin, amax, ratio = tri_metrics(P)
        cen = P.mean(axis=0)
        f = face_of.get(int(e))
        h = local_size(f, cen)
        violates = amin < FLOOR["min_angle"] or amax > FLOOR["max_angle"] or ratio > FLOOR["edge_ratio"]
        if h is None:  # unmapped face: raw shape metrics kept, no size observation
            unmapped_rows.append(int(e))
            rows.append({"id": int(e), "face": f, "source_face": None, "amin": amin, "amax": amax,
                         "edge_ratio": ratio, "violates": violates, "mapped": False, "centroid": cen.tolist(),
                         "nodes": P.tolist(), "local_size": None, "d_transition": None, "d_transition_h": None,
                         "face_width_h": None, "jump": None, "nearest_edges": []})
            continue
        dt = segs_dist(cen, TA, TB)
        near = sorted(((poly_dist(cen, edges[x]["pts"]), x) for x in face_edges.get(f, ())))[:2]
        jump = max([max(edges[x]["sizes"]) / min(edges[x]["sizes"]) for d, x in near
                    if edges[x]["transition"] and d / h <= 1.0] or [1.0])
        rows.append({"id": int(e), "face": f, "source_face": source_of.get(f), "amin": amin, "amax": amax,
                     "jump": jump, "mapped": True, "edge_ratio": ratio, "violates": violates,
                     "centroid": cen.tolist(), "nodes": P.tolist(), "local_size": h,
                     "d_transition": dt, "d_transition_h": dt / h,
                     "face_width_h": width.get(f, float("nan")) / h,
                     "nearest_edges": [{"edge": x, "distance_h": d / h, "length": edges[x]["length"],
                                        "divisions": edges[x]["divisions"],
                                        "length_over_size": edges[x]["length"] / h,
                                        "seed_over_size": edges[x]["length"] / edges[x]["divisions"] / h,
                                        "remainder": edges[x]["length"] / h - math.floor(edges[x]["length"] / h),
                                        "sizes_either_side": edges[x]["sizes"],
                                        "source_faces_either_side": edges[x]["source_faces"],
                                        "transition": edges[x]["transition"]} for d, x in near]})
    return rows, {"transition_edges": len(transition), "edges": len(edges), "source_faces": len(sizes),
                  "working_faces": len(source_of), "working_faces_unmapped": len(unmapped),
                  "triangles_unmapped": len(unmapped_rows),
                  "unmapped_note": "mapping is a planar loop test (arcs as chords); unmapped triangles keep their shape "
                                   "metrics but are excluded from the size-dependent tests"}


def summarise(rows):
    bad = [r for r in rows if r["violates"]]  # raw shape count over every triangle, mapped or not
    mapped = [r for r in rows if r.get("mapped", True)]
    mapped_bad = [r for r in mapped if r["violates"]]

    def frac(rs, pred):
        return sum(1 for r in rs if pred(r)) / len(rs) if rs else None

    tests = {
        "at_transition (<= 1 h)": lambda r: r["d_transition_h"] <= 1.0,
        "near_transition (<= 2 h)": lambda r: r["d_transition_h"] <= 2.0,
        "narrow_face (width < 3 h)": lambda r: r["face_width_h"] < 3.0,
        "next_to_face_edge (<= 0.5 h)": lambda r: bool(r["nearest_edges"]) and r["nearest_edges"][0]["distance_h"] <= 0.5,
        "transition_and_narrow (<= 1 h, width < 3 h)": lambda r: r["d_transition_h"] <= 1.0 and r["face_width_h"] < 3.0,
        "steep_jump_and_narrow (size ratio >= 3 within 1 h, width < 3 h)": lambda r: r["jump"] >= 3.0 and r["face_width_h"] < 3.0,
        "steep_jump (size ratio >= 3 within 1 h)": lambda r: r["jump"] >= 3.0,
        "next_to_off_size_seed (seed/h outside 0.8-1.25)": lambda r: any(
            x["distance_h"] <= 1.0 and not 0.8 <= x["seed_over_size"] <= 1.25 for x in r["nearest_edges"]),
    }
    out = {"triangles": len(rows), "violators": len(bad),
           "violator_min_angle": min((r["amin"] for r in bad), default=None),
           "unmapped_triangles": len(rows) - len(mapped), "unmapped_violators": len(bad) - len(mapped_bad),
           "size_tests_over": "mapped triangles only"}
    for name, pred in tests.items():
        fb, fa = frac(mapped_bad, pred), frac(mapped, pred)
        out[name] = {"violators": fb, "all_triangles": fa,
                     "enrichment": (fb / fa) if (fb is not None and fa) else None}
    def _r(x):
        return None if x is None else round(x, 3)

    out["all_rows_compact"] = [[r["id"], _r(r["amin"]), _r(r["d_transition_h"]), _r(r["face_width_h"]),
                                _r(r["jump"]), int(r["violates"])] for r in rows]
    out["angle_clusters"] = collections.Counter(round(r["amin"], 1) for r in bad).most_common(12)
    out["source_faces_with_violators"] = collections.Counter(r["source_face"] for r in bad).most_common(15)
    return out
