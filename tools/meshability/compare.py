"""Regression gate between two meshability runs (plan 2.5).

usage: python compare.py BASE_DIR NEW_DIR [--accept ACCEPT_JSON] [--time BASE_TIMES NEW_TIMES] [--json OUT]

Rules, by case id:
1. Coverage: the case ids of each run equal its run.json manifest list; BASE and NEW cover the same ids.
2. Outcome: no case that was OK in BASE may be REFUSED, TIMEOUT, CRASHED or missing in NEW.
3. Required metrics: every metric finite in BASE (zone peak, global peak, hot-spot where defined) stays finite.
4. Drift on BASE-OK cases, whatever the digest: |new - base| / max(|base|, 1e-6 * reference scale).
   Unchanged solve digest: drift <= 1e-9. Changed digest: drift > 1 % fails unless accepted by case id
   (ACCEPT_JSON: {"case_id": {"size": "...", "reason": "..."}}).
5. Time (optional, --time): paired sum of case times may regress by at most 10 %; inputs are directories of
   repeated interleaved runs, the median per case is used.
Exit status 0 = pass, 1 = fail. The verdict and every failure are printed and optionally written as JSON.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

METRICS = ("zone_peak_vm", "peak_vm", "hotspot")
DIGEST_DRIFT = 1.0e-9
CHANGED_DRIFT = 0.01
TIME_LIMIT = 0.10


def load(run_dir):
    run_dir = Path(run_dir)
    recs = {}
    for f in sorted((run_dir / "cases").glob("*.json")):
        if f.name.endswith(".spec.json"):
            continue
        r = json.loads(f.read_text(encoding="utf-8"))
        recs[r["id"]] = r
    meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8")) if (run_dir / "run.json").exists() else {}
    return recs, meta


def expected_ids(meta):
    """The manifest's ids for this run (recomputed from the profile and filters)."""

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import manifest

    specs = manifest.cases(meta["profile"])
    only = meta.get("only") or []
    if only:
        specs = [s for s in specs if any(o in s["id"] for o in only)]
    return {s["id"] for s in specs}


def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _scale(rec):
    ref = (rec.get("results") or {}).get("reference")
    if _finite(ref) and ref:
        return abs(ref)
    peak = (rec.get("results") or {}).get("peak_vm")
    return abs(peak) if _finite(peak) and peak else 1.0


def _metric(rec, name):
    res = rec.get("results") or {}
    if name.startswith("hotspot:"):  # one weld toe of a multi-toe hot-spot record
        v = (res.get("hotspot") or {}).get(name.split(":", 1)[1])
        return v.get("value_mpa") if isinstance(v, dict) else v
    v = res.get(name)
    if name == "hotspot" and isinstance(v, dict):
        v = v.get("value") if "value" in v else None
    return v


def metrics_of(*records):
    """METRICS plus one entry per weld toe when a record carries several hot-spots."""

    names = list(METRICS)
    for rec in records:
        hs = (rec.get("results") or {}).get("hotspot")
        if isinstance(hs, dict) and "value" not in hs:
            names += [f"hotspot:{k}" for k in sorted(hs) if f"hotspot:{k}" not in names]
    return names


def compare(base, new, accept=None, base_meta=None, new_meta=None):
    accept = accept or {}
    failures, notes = [], []
    if base_meta and new_meta:
        for label, recs, meta in (("BASE", base, base_meta), ("NEW", new, new_meta)):
            want = expected_ids(meta)
            missing = sorted(want - set(recs))
            extra = sorted(set(recs) - want)
            if missing:
                failures.append({"rule": "coverage", "run": label, "missing": missing[:50], "count": len(missing)})
            if extra:
                failures.append({"rule": "coverage", "run": label, "extra": extra[:50], "count": len(extra)})
    for cid in sorted(set(base) | set(new)):
        b, n = base.get(cid), new.get(cid)
        if b is None or n is None:
            failures.append({"rule": "coverage", "case": cid, "missing_in": "BASE" if b is None else "NEW"})
            continue
        if b["outcome"] != "OK":
            if n["outcome"] == "OK":
                notes.append({"case": cid, "note": "newly OK", "base": f"{b['outcome']}:{b.get('gate')}"})
            continue
        if n["outcome"] != "OK":
            failures.append({"rule": "outcome", "case": cid, "new": f"{n['outcome']}:{n.get('gate')}",
                             "message": (n.get("message") or "")[:200]})
            continue
        same = b.get("solve_digest") == n.get("solve_digest")
        floor = 1.0e-6 * _scale(b)
        for m in metrics_of(b, n):
            bv, nv = _metric(b, m), _metric(n, m)
            if not _finite(bv):
                continue
            if not _finite(nv):
                failures.append({"rule": "metric", "case": cid, "metric": m, "base": bv, "new": nv})
                continue
            drift = abs(nv - bv) / max(abs(bv), floor)
            if same and drift > DIGEST_DRIFT:
                failures.append({"rule": "drift_same_digest", "case": cid, "metric": m, "drift": drift})
            elif not same and drift > CHANGED_DRIFT:
                if cid in accept:
                    notes.append({"case": cid, "metric": m, "drift": drift, "accepted": accept[cid]})
                else:
                    failures.append({"rule": "drift", "case": cid, "metric": m, "drift": drift,
                                     "base": bv, "new": nv})
            elif not same:
                notes.append({"case": cid, "metric": m, "drift": drift, "note": "digest changed, within 1 %"})
    return failures, notes


def determinism(first, second):
    """Two runs of the same code: identical ids, outcomes, gates, digests and metric values."""

    problems = []
    for cid in sorted(set(first) | set(second)):
        a, b = first.get(cid), second.get(cid)
        if a is None or b is None:
            problems.append({"case": cid, "missing_in": "first" if a is None else "second"})
            continue
        pairs = [("outcome", a.get("outcome"), b.get("outcome")), ("gate", a.get("gate"), b.get("gate")),
                 ("mesh_digest", (a.get("mesh") or {}).get("digest"), (b.get("mesh") or {}).get("digest")),
                 ("solve_digest", a.get("solve_digest"), b.get("solve_digest"))]
        pairs += [(m, _metric(a, m), _metric(b, m)) for m in metrics_of(a, b)]
        for name, x, y in pairs:
            if x != y:
                problems.append({"case": cid, "field": name, "first": x, "second": y})
    return problems


def case_time(rec):
    t = rec.get("timing_s") or {}
    return t.get("total")


def paired_time(base_dirs, new_dirs):
    """Median per case over repeated runs, then the paired sum over cases present in all runs."""

    def medians(dirs):
        runs = [load(d)[0] for d in dirs]
        ids = set.intersection(*(set(r) for r in runs))
        out = {}
        for cid in ids:
            vals = [case_time(r[cid]) for r in runs]
            if all(_finite(v) for v in vals):
                out[cid] = statistics.median(vals)
        return out

    b, n = medians(base_dirs), medians(new_dirs)
    ids = sorted(set(b) & set(n))
    sb, sn = sum(b[i] for i in ids), sum(n[i] for i in ids)
    return {"cases": len(ids), "base_s": sb, "new_s": sn, "ratio": sn / sb if sb else None,
            "pass": (sn <= (1.0 + TIME_LIMIT) * sb) if sb else None}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("base", type=Path)
    ap.add_argument("new", type=Path)
    ap.add_argument("--accept", type=Path)
    ap.add_argument("--time", nargs=2, metavar=("BASE_GLOB_DIR", "NEW_GLOB_DIR"),
                    help="parent directories holding repeated runs (each subdirectory is one run)")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--determinism", action="store_true",
                    help="BASE and NEW are two runs of the same code: require identical outcomes and digests")
    args = ap.parse_args(argv)
    base, bmeta = load(args.base)
    new, nmeta = load(args.new)
    if args.determinism:
        problems = determinism(base, new)
        print(f"DETERMINISTIC={not problems} cases={len(base)}/{len(new)} differences={len(problems)}")
        for p in problems[:40]:
            print("DIFF", json.dumps(p, default=str)[:300])
        if args.json:
            args.json.write_text(json.dumps({"deterministic": not problems, "differences": problems}, indent=1,
                                            default=str), encoding="utf-8")
        return 0 if not problems else 1
    accept = json.loads(args.accept.read_text(encoding="utf-8")) if args.accept else {}
    failures, notes = compare(base, new, accept, bmeta or None, nmeta or None)
    verdict = {"base": str(args.base), "new": str(args.new), "cases_base": len(base), "cases_new": len(new),
               "failures": failures, "notes": notes}
    if args.time:
        bd = sorted(p for p in Path(args.time[0]).iterdir() if (p / "cases").is_dir())
        nd = sorted(p for p in Path(args.time[1]).iterdir() if (p / "cases").is_dir())
        verdict["time"] = paired_time(bd, nd)
        if verdict["time"]["pass"] is False:
            failures.append({"rule": "time", **verdict["time"]})
    verdict["pass"] = not failures
    if args.json:
        args.json.write_text(json.dumps(verdict, indent=1), encoding="utf-8")
    print(f"PASS={verdict['pass']} failures={len(failures)} notes={len(notes)} base={len(base)} new={len(new)}")
    for f in failures[:40]:
        print("FAIL", json.dumps(f)[:300])
    return 0 if verdict["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
