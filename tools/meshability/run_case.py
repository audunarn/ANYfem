"""Run ONE meshability case in this process and write one JSON record (plan 2.4).

usage: python run_case.py SPEC_JSON OUT_JSON

The runner starts one process per case with a hard timeout. This module only reads the product:
it builds a detail, meshes it with the requested public method and size, solves, recovers the
element peak, and records quality, timings, digests and typed outcomes. For a refused case it
then runs each route alone with ``MeshAutomationOptions(strict_method=True)`` and records each
result (route history is read-only: nothing is patched).
"""

from __future__ import annotations

import collections
import hashlib
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

RECORD_SCHEMA = "anyfem.meshability.case-record-v2"
ROUTES = ("smart_mapped", "quad_first", "auto", "native")
GLOBAL = tuple(f"global_{a}_{s}" for s in ("top", "bot") for a in ("xx", "yy", "zz", "xy", "yz", "xz"))


# ----------------------------------------------------------------------------------- outcomes
class TypedRefusal(Exception):
    """A product outcome the harness detects itself (never a harness defect)."""


class PostRefusal(TypedRefusal):
    """Stress recovery returned no value or a non-finite value for a solved shell element."""


class InspectionOnly(TypedRefusal):
    """Automation returned an inspection-only candidate: the mesh was refused for solving."""

    def __init__(self, reason, mesh):
        super().__init__(f"inspection_only: {reason}")
        self.reason = reason
        self.mesh = mesh


def gate_of_reason(reason):
    text = str(reason)
    if "T3 cell" in text:
        return "G1"
    if "qualified-S3" in text or "qualified S3" in text or "S3 admission" in text:
        return "G2"
    return "mesh_other"


class ProductError(Exception):
    """An exception raised by a product API call at a named stage (``product``); the only path to a refusal."""

    def __init__(self, stage, error):
        super().__init__(f"{stage}: {type(error).__name__}: {error}")
        self.stage = stage
        self.error = error


def product(stage, fn, *args, **kwargs):
    """Call a product API; any exception it raises is a product outcome of ``stage``."""

    try:
        return fn(*args, **kwargs)
    except (ProductError, TypedRefusal):
        raise
    except Exception as error:
        raise ProductError(stage, error) from error


def outcome_of(error, stage):
    """``(outcome, gate, underlying error)``: refusals only from product calls or typed refusals."""

    if isinstance(error, ProductError):
        return "REFUSED", classify(error.error, error.stage), error.error
    if isinstance(error, PostRefusal):
        return "REFUSED", "post", error
    if isinstance(error, InspectionOnly):
        return "REFUSED", gate_of_reason(error.reason), error
    return "CRASHED", "harness", error  # builder failures and any other harness defect


def raised_in_harness(error):
    """True when the innermost frame of ``error`` is harness code (tools/meshability): a harness defect.

    Product refusals are raised inside the product packages; deliberate typed refusals are TypedRefusal.
    """
    if isinstance(error, TypedRefusal):
        return False
    tb, last = error.__traceback__, None
    while tb is not None:
        last, tb = tb, tb.tb_next
    if last is None:
        return False
    try:
        return Path(last.tb_frame.f_code.co_filename).resolve().parent == HERE
    except (OSError, ValueError):
        return False


G3_FUNCTIONS = ("_qualified_s3_owner_normals", "assert_s3_admissible")
G3_FILE = ("anyfem", "solve", "build.py")


def _raised_in(error, functions):
    """Whether any error in the chain was raised from ANYfem's build admission functions (solve/build.py)."""

    for e in _chain(error):
        tb = e.__traceback__
        while tb is not None:
            code = tb.tb_frame.f_code
            parts = Path(code.co_filename).parts[-3:]
            if code.co_name in functions and tuple(x.lower() for x in parts) == G3_FILE:
                return True
            tb = tb.tb_next
    return False


def _chain(error):
    seen, out = set(), []
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        out.append(error)
        error = error.__cause__ or error.__context__
    return out


def classify(error, stage):
    """Gate id for a refusal: G1, G2, G3, preparation, mesh_other, solve, post or other."""

    from anymesher.errors import MeshError
    from anymesher.s3_quality import S3QualityError
    from anymesher.s3_repair import S3RepairError
    try:
        from anymesher.quad.validate import QuadQualityRejected
    except ImportError:  # pragma: no cover - older mesher
        from anymesher.quad.quality_gate import QuadQualityRejected
    chain = _chain(error)
    text = str(error)
    stage = next((k for k in ("solve", "mesh", "post") if stage == k or stage.endswith("_" + k)), stage)
    if stage == "solve":
        if (any(isinstance(e, S3QualityError) for e in chain) or "qualified S3 mesh" in text
                or _raised_in(error, G3_FUNCTIONS)):
            return "G3"
        return "solve"
    if stage == "post":
        return "post"
    if stage == "build":
        return "preparation"
    for e in chain:
        if isinstance(e, QuadQualityRejected) and "T3 cell" in str(e):
            return "G1"
    for e in chain:
        if isinstance(e, S3RepairError):
            return "G2"
    for e in chain:
        if isinstance(e, S3QualityError):
            return "G2"
    names = {type(e).__module__.split(".")[0] for e in chain}
    if "anygeometry" in names or "geometry cannot be meshed" in text or "structural" in text.lower() and "prepar" in text.lower():
        return "preparation"
    if any(isinstance(e, MeshError) or type(e).__module__.split(".")[0] == "anymesher" for e in chain):
        return "mesh_other"  # includes typed mesher refusals outside MeshError, e.g. SeedingConflict
    return "other"


def _location(error):
    out = {}
    for e in _chain(error):
        d = getattr(e, "__dict__", {})
        for key, name in (("quad_first_face", "face"), ("quad_first_location", "location"),
                          ("source_face_ids", "source_face")):
            if name not in out and d.get(key) is not None:
                v = d[key]
                out[name] = [float(x) for x in v] if name == "location" else (
                    [int(x) for x in v] if isinstance(v, (list, tuple)) else int(v))
    for name in ("face", "location", "source_face"):
        out.setdefault(name, "unavailable")
    return out


def repair_census(error_or_result):
    """Why a bounded S3 repair stopped, from its attempt audit (read-only)."""

    attempts = getattr(error_or_result, "attempts", None)
    if attempts is None:
        return None
    counts = collections.Counter(f"{a.action}:{a.status}" for a in attempts)
    limits = [a.detail for a in attempts if a.status == "limit"]
    if limits:
        stop = sorted(set(limits))
    elif any(a.action == "validate" and a.status == "rejected" for a in attempts):
        stop = ["validation_rejected"]
    else:
        stop = ["no_improving_operation"]
    admission = getattr(error_or_result, "admission", None)
    out = {"stop_reasons": stop, "operations": dict(sorted(counts.items())), "attempts": len(attempts)}
    if admission is not None:
        bad = [q for q in admission.elements if not q.admitted]
        out["violators"] = len(bad)
        out["s3_elements"] = len(admission.elements)
        out["violations"] = dict(collections.Counter(
            v.split(" is ")[0].split(" exceeds")[0].rsplit(" ", 1)[0] for q in bad for v in q.violations))
        out["worst"] = [dict(id=int(q.element_id), amin=round(float(q.minimum_angle_deg), 3),
                             amax=round(float(q.maximum_angle_deg), 3),
                             sj=round(float(q.minimum_scaled_jacobian), 4))
                        for q in sorted(bad, key=lambda q: q.minimum_angle_deg)[:20]]
    return out


# ----------------------------------------------------------------------------------- quality
EDGES = {
    "min_angle": (0, 5, 10, 15, 20, 25, 30, 40, 50, 60, 90),
    "max_angle": (60, 90, 120, 135, 150, 165, 180),
    "aspect": (1, 1.5, 2, 3, 4, 6, 10, 1e9),
    "scaled_jacobian": (-1, 0, 0.2, 0.4, 0.6, 0.8, 1.0001),
    "warp": (0, 1e-9, 1, 5, 10, 90),
}


def _hist(values, edges):
    counts, _ = np.histogram(np.asarray(values, float), bins=np.asarray(edges, float))
    return [int(c) for c in counts]


def quality(mesh, zone_center=None, zone_radius=None):
    from anymesher.quality_v2 import quad_quality, triangle_quality

    ids = sorted(int(n) for n in mesh.nodes)
    index = {n: i for i, n in enumerate(ids)}
    xyz = np.array([np.asarray(mesh.nodes[n], float) for n in ids]).reshape(-1, 3)
    out = {}
    tri_ids = sorted(mesh.tris)
    quad_ids = sorted(mesh.quads)
    # Corner nodes only (quadratic elements carry mid-side nodes after the corners).
    tq = triangle_quality(xyz, np.array([[index[n] for n in mesh.tris[e][:3]] for e in tri_ids]).reshape(-1, 3),
                          np.array(tri_ids, dtype=np.int64)) if tri_ids else None
    qq = quad_quality(xyz, np.array([[index[n] for n in mesh.quads[e][:4]] for e in quad_ids]).reshape(-1, 4),
                      np.array(quad_ids, dtype=np.int64)) if quad_ids else None
    for name, q in (("tri", tq), ("quad", qq)):
        if q is None:
            out[name] = {"count": 0}
            continue
        rec = {"count": len(q)}
        rec["min_angle_hist"] = _hist(q.minimum_angle, EDGES["min_angle"])
        rec["max_angle_hist"] = _hist(q.maximum_angle, EDGES["max_angle"])
        rec["aspect_hist"] = _hist(q.aspect_ratio, EDGES["aspect"])
        rec["scaled_jacobian_hist"] = _hist(q.scaled_jacobian, EDGES["scaled_jacobian"])
        rec["warp_hist"] = _hist(q.warpage, EDGES["warp"])
        rec["worst_min_angle"] = float(np.min(q.minimum_angle))
        rec["worst_max_angle"] = float(np.max(q.maximum_angle))
        rec["worst_scaled_jacobian"] = float(np.min(q.scaled_jacobian))
        if name == "tri":
            rec["below_floor_15"] = int(np.sum(q.minimum_angle < 15.0))
            rec["below_target_30"] = int(np.sum(q.minimum_angle < 30.0))
            rec["below_10"] = int(np.sum(q.minimum_angle < 10.0))
        out[name] = rec
    n_t, n_q = len(tri_ids), len(quad_ids)
    out["triangle_fraction"] = n_t / (n_t + n_q) if n_t + n_q else None
    if zone_center is not None:
        c = np.asarray(zone_center, float)

        def inside(conn):
            return np.linalg.norm(np.mean([xyz[index[n]] for n in conn], axis=0) - c) <= zone_radius
        zt = sum(1 for e in tri_ids if inside(mesh.tris[e]))
        zq = sum(1 for e in quad_ids if inside(mesh.quads[e]))
        out["zone_elements"] = zt + zq
        out["zone_triangle_fraction"] = zt / (zt + zq) if zt + zq else None
    return out


# ----------------------------------------------------------------------------------- digests
def _h(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def mesh_digest(mesh):
    nodes = [[int(n), [float(v).hex() for v in np.asarray(mesh.nodes[n], float)]] for n in sorted(mesh.nodes)]
    cells = [[kind, int(e), [int(n) for n in conn]] for kind, table in (("q", mesh.quads), ("t", mesh.tris), ("b", mesh.beams))
             for e, conn in sorted(table.items())]
    return _h({"nodes": nodes, "cells": cells})


def solve_digest(built):
    """Canonical solve digest: ANYfem's own complete fingerprints of what is solved.

    ``_solver_fingerprint`` canonicalises every node, the public state of every element (formulation, section,
    thickness, normals, offsets), every material, support and constraint equation, and refuses state it cannot
    fingerprint; ``_load_fingerprint`` hashes the assembled load vector of the case. Both are read-only.
    Limit: element and node ids are part of the digest, so an equivalent renumbered model gets a new digest and
    is then held to the 1 % drift rule instead of 1e-9 (stricter-to-looser, never a silent pass).
    """

    from anyfem.submodel import _load_fingerprint, _solver_fingerprint

    fm = built.fe_model
    return _h({"solver": _solver_fingerprint(fm), "load": _load_fingerprint(fm, built.load_case)})


# ----------------------------------------------------------------------------------- post
def element_peaks(solution, built):
    from anyfesolver import RecoveryConfig

    mesh = built.fe_model.mesh
    shells = sorted(int(e) for e, el in mesh.elements.items() if hasattr(el, "thickness") and len(el.node_ids) in (3, 4, 6, 8, 9))
    cfg = RecoveryConfig(element_ids=tuple(shells), components=GLOBAL, include_displacements=False,
                         include_reactions=False)
    rec = product("post", solution.stresses, return_global=True, recovery_config=cfg)
    es = rec.element_stresses
    peaks = {}
    missing = [e for e in shells if es.get(e) is None]
    if missing:
        raise PostRefusal(f"stress recovery returned nothing for {len(missing)} of {len(shells)} shell elements "
                          f"(first {missing[:10]})")
    for e in shells:
        d = es[e]
        best = -math.inf
        surfaces = {}
        for sfx in ("top", "bot"):
            c = {}
            for a in ("xx", "yy", "zz", "xy", "yz", "xz"):
                key = f"global_{a}_{sfx}"
                if key not in d:
                    raise PostRefusal(f"stress recovery of element {e} has no {key}")
                try:
                    values = np.atleast_1d(np.asarray(d[key], dtype=float))
                except (TypeError, ValueError) as error:
                    raise PostRefusal(f"stress recovery of element {e} has a non-numeric {key}") from error
                if values.size == 0 or not np.all(np.isfinite(values)):
                    raise PostRefusal(f"stress recovery of element {e} has an empty or non-finite {key}")
                c[a] = values
            surfaces[sfx] = c
        if len({v.shape for c in surfaces.values() for v in c.values()}) != 1:
            raise PostRefusal(f"stress recovery of element {e} has mismatched component shapes")
        for sfx in ("top", "bot"):
            c = surfaces[sfx]
            vm = np.sqrt(0.5 * ((c["xx"] - c["yy"]) ** 2 + (c["yy"] - c["zz"]) ** 2 + (c["zz"] - c["xx"]) ** 2)
                         + 3.0 * (c["xy"] ** 2 + c["yz"] ** 2 + c["xz"] ** 2))
            best = max(best, float(np.max(vm)))
        if not math.isfinite(best):
            raise PostRefusal(f"stress recovery of element {e} is not finite")
        peaks[e] = best
    if not peaks:
        raise PostRefusal("the solved model has no shell elements to recover")
    return peaks


def centroid(mesh, eid):
    el = mesh.elements[eid]
    pts = []
    for n in el.node_ids:
        nd = mesh.nodes[n]
        pts.append([nd.x, nd.y, nd.z] if hasattr(nd, "x") else list(np.asarray(nd, float)))
    return np.mean(np.asarray(pts, float), axis=0)


# ----------------------------------------------------------------------------------- case
def _builder(name):
    import importlib

    for module in ("builders", "builders_a", "builders_b", "cut_builders"):
        try:
            table = importlib.import_module(module).BUILDERS
        except ImportError:
            continue
        if name in table:
            return table[name]
    raise KeyError(f"no builder for {name!r}")


def refinements_for(spec, detail):
    from anygeometry.entities import EntityRef
    from anymesher.refinement import refine_at, size_override

    local = spec["local"]
    t = detail.thickness
    h = spec["size"]
    if local == "none":
        return []
    if local in ("t1", "t2", "t4"):
        k = int(local[1])
        return [refine_at(tuple(detail.peak_point), t / k, radius=4.0 * t, name=f"peak {local}")]
    if local.startswith("nc"):
        factor = {"nc7071": 0.7071, "nc5": 0.5}[local]
        return [size_override(EntityRef("face", f), h * factor, name=f"peak face {f} x{factor}")
                for f in detail.peak_faces]
    raise ValueError(local)


def mesh_once(project, spec, refinements, *, strategy, strict, t3_warning=False):
    """Build the request in harness code, then call the product's generate_mesh through the boundary."""

    from anymesher.recovery import MeshAutomationOptions

    size = float(spec["size"])
    options = dict(strategy=strategy, refinements=refinements, order="linear",
                   automation=MeshAutomationOptions(strict_method=strict))
    if t3_warning:
        options["quad_t3_angle_action"] = "warning"
    return product("mesh", project.generate_mesh, size, **options)


def run(spec):
    rec = {"schema": RECORD_SCHEMA, "id": spec["id"], "spec": spec, "timing_s": {}}
    T = rec["timing_s"]
    t0 = time.perf_counter()
    stage = "build"
    try:
        detail = _builder(spec["detail"])(**spec.get("builder_args", {}))
        T["prepare"] = time.perf_counter() - t0
        zone_r = detail.zone_radius or 5.0 * detail.thickness
        rec["detail"] = {"peak_point": list(detail.peak_point), "peak_faces": list(detail.peak_faces),
                         "thickness": detail.thickness, "reference": detail.reference,
                         "reference_note": detail.reference_note, "zone_radius": zone_r, **detail.notes}
        refinements = refinements_for(spec, detail)
        if any(r.mode == "refine" and r.size >= spec["size"] for r in refinements):
            # A refine zone no finer than the level's global size is not a local refinement: the mesher
            # rejects such a request by contract. Typed, excluded from the success denominators.
            rec["outcome"] = "NOT_APPLICABLE"
            rec["reason"] = f"local size {min(r.size for r in refinements):.6g} >= level size {spec['size']:.6g}"
            T["total"] = time.perf_counter() - t0
            return rec
        method = spec["method"]
        strategy = "quad_first" if method == "qf_t3warn" else method
        stage = "mesh"
        t = time.perf_counter()
        mesh = mesh_once(detail.project, spec, refinements, strategy=strategy, strict=False,
                         t3_warning=(method == "qf_t3warn"))
        T["mesh"] = time.perf_counter() - t
        diag = getattr(mesh, "hybrid_diagnostics", {}) or {}
        auto = diag.get("automation") if isinstance(diag.get("automation"), dict) else None
        if (auto or {}).get("status") == "inspection_only":
            # Automation published the refused candidate for inspection only: a typed refusal, never OK.
            reason = next((a.get("reason") for a in reversed(auto.get("attempts", ()))
                           if isinstance(a, dict) and a.get("status") == "inspection_only"), "") or ""
            raise InspectionOnly(reason, mesh)
        rec["mesh"] = {"nodes": len(mesh.nodes), "quads": len(mesh.quads), "tris": len(mesh.tris),
                       "beams": len(mesh.beams), "digest": mesh_digest(mesh),
                       "selected_method": (auto or {}).get("selected_method"),
                       "automation_status": (auto or {}).get("status"),
                       "attempts": [{k: str(v) for k, v in dict(a).items()} for a in (auto or {}).get("attempts", ())],
                       "automatic_fallback": diag.get("automatic_fallback")}
        t = time.perf_counter()
        rec["quality"] = quality(mesh, detail.peak_point, zone_r)
        T["quality"] = time.perf_counter() - t
        stage = "solve"
        from anyfem import solve_linear_static
        t = time.perf_counter()
        solution = product("solve", solve_linear_static, detail.project, mesh=mesh, load_case=detail.load_case)
        T["solve"] = time.perf_counter() - t
        built = solution.built
        rec["solve_digest"] = solve_digest(built)
        rec["element_types"] = dict(collections.Counter(type(e).__name__ for e in built.fe_model.mesh.elements.values()))
        stage = "post"
        t = time.perf_counter()
        peaks = element_peaks(solution, built)
        fm_mesh = built.fe_model.mesh
        c = np.asarray(detail.peak_point, float)
        zone = {e: v for e, v in peaks.items() if np.linalg.norm(centroid(fm_mesh, e) - c) <= zone_r}
        gmax = max(peaks, key=peaks.get)
        zmax = max(zone, key=zone.get) if zone else None
        rec["results"] = {"peak_vm": peaks[gmax], "peak_element": gmax,
                          "peak_location": [float(v) for v in centroid(fm_mesh, gmax)],
                          "zone_peak_vm": zone[zmax] if zmax is not None else None,
                          "zone_peak_element": zmax, "zone_elements": len(zone),
                          "reference": detail.reference,
                          "reference_error": (zone[zmax] / detail.reference - 1.0)
                          if (zmax is not None and detail.reference) else None,
                          "hotspot": None}
        T["post"] = time.perf_counter() - t
        rec["outcome"] = "OK"
    except Exception as caught:  # every non-OK outcome is typed
        rec["outcome"], rec["gate"], error = outcome_of(caught, stage)
        rec["stage"] = caught.stage if isinstance(caught, ProductError) else stage
        if isinstance(error, InspectionOnly):
            rec["inspection_only"] = True
            try:
                rec["inspection_quality"] = quality(error.mesh, detail.peak_point, zone_r)
            except Exception as q_error:  # the record stays typed even if the candidate cannot be measured
                rec["inspection_quality"] = {"error": str(q_error)[:200]}
        rec["exception"] = f"{type(error).__module__}.{type(error).__qualname__}"
        rec["chain"] = [f"{type(e).__module__}.{type(e).__qualname__}" for e in _chain(error)]
        rec["message"] = str(error)[:1500]
        rec["location"] = _location(error)
        for e in _chain(error):
            census = repair_census(e) if hasattr(e, "admission") else None
            if census is not None:
                rec["repair"] = census
                break
        rec["traceback_tail"] = traceback.format_exc().splitlines()[-6:]
        T.setdefault("mesh", time.perf_counter() - t0 - T.get("prepare", 0.0))
    T["total"] = time.perf_counter() - t0  # the case itself; route history is timed separately
    # Route history: one strict run per route for every product refusal (mesh, preparation, solve, post), except
    # on manifest-listed reserved details, whose refusals are expected (documented limit: their history adds
    # only time). A harness CRASHED record gets none.
    if rec["outcome"] == "REFUSED" and spec.get("expected") != "reserved" and spec.get("route_history", True):
        t = time.perf_counter()
        rec["routes"] = route_history(spec)
        T["routes"] = time.perf_counter() - t
    return rec


def route_history(spec):
    """One strict run per route on a fresh build (read-only route history)."""

    out = []
    for route in ROUTES:
        t = time.perf_counter()
        item = {"route": route}
        try:
            detail = _builder(spec["detail"])(**spec.get("builder_args", {}))
            mesh = mesh_once(detail.project, spec, refinements_for(spec, detail), strategy=route, strict=True)
            status = ((getattr(mesh, "hybrid_diagnostics", {}) or {}).get("automation") or {}).get("status")
            item["status"] = status
            item["outcome"] = "REFUSED" if status == "inspection_only" else "OK"
            if status == "inspection_only":
                attempts = (mesh.hybrid_diagnostics.get("automation") or {}).get("attempts", ())
                reason = next((a.get("reason") for a in reversed(attempts)
                               if isinstance(a, dict) and a.get("status") == "inspection_only"), "") or ""
                item["gate"] = gate_of_reason(reason)
                item["message"] = str(reason)[:400]
            item["elements"] = len(mesh.quads) + len(mesh.tris)
            item["tris"] = len(mesh.tris)
        except Exception as caught:
            item["outcome"], item["gate"], error = outcome_of(caught, "mesh")
            item["exception"] = f"{type(error).__module__}.{type(error).__qualname__}"
            item["message"] = str(error)[:400]
        item["seconds"] = time.perf_counter() - t
        out.append(item)
    return out


def main():
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = Path(sys.argv[2])
    rec = run(spec)
    rec["environment"] = environment()
    out.write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
    print(rec["id"], rec["outcome"], rec.get("gate", ""), round(rec["timing_s"]["total"], 1))


def environment():
    import anyfem
    import anyfesolver
    import anygeometry
    import anymesher

    return {"python": sys.version.split()[0],
            "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
            "packages": {m.__name__: str(Path(m.__file__).resolve().parent) for m in (anyfem, anyfesolver, anygeometry, anymesher)}}


if __name__ == "__main__":
    main()
