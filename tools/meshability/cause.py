"""Cause reproduction for sliver triangles (plan 2.6 step 2). Diagnostic only: no product change.

usage: python cause.py barge SCALE SIZING OUT_JSON
       python cause.py detail DETAIL LEVEL LOCAL SIZING OUT_JSON

SIZING is ``as_is`` or ``commensurate`` (the one controlled change: every requested size is snapped
to a power-of-two ladder of the finest size, geometry unchanged).

The quad-first T3 publication gate (G1) is set to warning for this diagnostic so that the candidate
mesh is produced (as in the 2026-11-30 census). Each run meshes once, strictly on the one route (a non-strict request can fall through to another route):
the typed S3 repair refusal gives the stop reasons, and the refused pre-repair candidate it carries
(``inspectable_result``, read only) is measured triangle by triangle against the S3 admission floor.

For every violator the record holds: coordinates, source face, the nearest geometry edges of its face,
the distance to the nearest size transition (an edge shared by faces with different requested sizes),
the requested sizes on either side, the seed divisions and division remainders of the nearest edges,
and the face's narrow width in units of the local size. The same quantities are summarised for all
triangles, so that each candidate explanation is tested as an enrichment ratio.
"""

from __future__ import annotations

import collections
import dataclasses
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from cause_map import analyse, summarise  # noqa: E402


def _ladder(size, base):
    return base * 2.0 ** round(math.log2(size / base))


def barge_project(scale, sizing):
    from anyfem.application.barge_fatigue import bracketed_barge_fatigue

    p = bracketed_barge_fatigue()
    p.refinements[:] = [dataclasses.replace(r, size=r.size * scale) for r in p.refinements]
    p.target_size = p.target_size * scale
    if sizing == "commensurate":
        base = min([r.size for r in p.refinements] + [p.target_size])
        p.refinements[:] = [dataclasses.replace(r, size=_ladder(r.size, base)) for r in p.refinements]
        p.target_size = _ladder(p.target_size, base)
    return p, p.target_size, list(p.refinements), "smart_mapped"


def detail_project(detail, level, local, sizing):
    import manifest
    import run_case

    spec = next(c for c in manifest.full() if c["detail"] == detail and c["level"] == level
                and c["local"] == local and c["method"] == "auto")
    builder = run_case._builder(detail)
    d = builder()
    refs = run_case.refinements_for(spec, d)
    size = spec["size"]
    if sizing == "commensurate":
        base = min([r.size for r in refs] + [size])
        refs = [dataclasses.replace(r, size=_ladder(r.size, base)) for r in refs]
        size = _ladder(size, base)
    d.project.refinements[:] = refs
    return d.project, size, refs, "quad_first"


def run(kind, args, sizing, out):
    from anymesher.recovery import MeshAutomationOptions
    import run_case

    t0 = time.perf_counter()
    if kind == "barge":
        project, target, refs, strategy = barge_project(float(args[0]), sizing)
    else:
        project, target, refs, strategy = detail_project(args[0], args[1], args[2], sizing)
    rec = {"schema": "anyfem.meshability.cause-record-v1", "kind": kind, "args": args, "sizing": sizing, "target": target, "strategy": strategy,
           "diagnostic": "quad_t3_angle_action=warning (G1 to warning, diagnostic only)",
           "requested_sizes": sorted({round(r.size, 6) for r in refs} | {round(target, 6)})}
    common = dict(strategy=strategy, refinements=refs, order="linear", quad_t3_angle_action="warning")
    t = time.perf_counter()
    candidate = None
    try:
        mesh = project.generate_mesh(target, automation=MeshAutomationOptions(strict_method=True), **common)
        auto = (getattr(mesh, "hybrid_diagnostics", {}) or {}).get("automation") or {}
        candidate = mesh
        if auto.get("status") == "inspection_only":  # published for inspection only: a refusal (r1 P2-10)
            reason = next((a.get("reason") for a in reversed(auto.get("attempts", ()))
                           if isinstance(a, dict) and a.get("status") == "inspection_only"), "") or ""
            rec["strict_outcome"] = "REFUSED"
            rec["strict_gate"] = run_case.gate_of_reason(reason)
            rec["strict_error"] = f"inspection_only: {str(reason)[:300]}"
            rec["candidate_source"] = "inspection_only result (refused candidate)"
        else:
            rec["strict_outcome"] = "OK"
            rec["candidate_source"] = "admitted mesh"
    except Exception as error:
        rec["strict_outcome"] = "REFUSED"
        rec["strict_gate"] = run_case.classify(error, "mesh")
        rec["strict_error"] = f"{type(error).__name__}: {str(error)[:300]}"
        for e in run_case._chain(error):
            if hasattr(e, "admission"):
                rec["repair"] = run_case.repair_census(e)
                inspectable = getattr(e, "inspectable_result", None)
                if inspectable is not None:  # the refused pre-repair candidate, read only
                    candidate = inspectable.mesh
                    rec["candidate_source"] = "S3RepairError.inspectable_result (pre-repair candidate)"
                break
    rec["strict_seconds"] = time.perf_counter() - t
    if candidate is not None:
        rows, info = analyse(project, candidate, target, refs)
        rec["mesh"] = {"nodes": len(candidate.nodes), "tris": len(candidate.tris), "quads": len(candidate.quads), **info}
        rec["summary"] = summarise(rows)
        rec["violators"] = [r for r in rows if r["violates"]]
    rec["seconds"] = time.perf_counter() - t0
    Path(out).write_text(json.dumps(rec, indent=1, default=float), encoding="utf-8")
    s = rec.get("summary", {})
    print(json.dumps({k: rec.get(k) for k in ("sizing", "candidate_source", "strict_outcome", "strict_gate", "seconds")}),
          json.dumps({k: s.get(k) for k in ("triangles", "violators", "violator_min_angle")}))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "barge":
        run("barge", a[1:2], a[2], a[3])
    else:
        run("detail", a[1:4], a[4], a[5])
