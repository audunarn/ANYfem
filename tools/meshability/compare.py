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


MIN_TIMING_RUNS = 3
SCHEMA = "anyfem.meshability.case-record-v2"


class GateError(Exception):
    """A run directory that cannot be judged (missing metadata, mismatched records): the gate fails."""


def load(run_dir):
    """Records keyed by case id plus the run metadata; fails closed on anything inconsistent."""

    run_dir = Path(run_dir)
    meta_path = run_dir / "run.json"
    if not meta_path.exists():
        raise GateError(f"{run_dir}: run.json is missing (an incomplete or foreign run)")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(meta.get("case_ids"), list) or not meta["case_ids"]:
        raise GateError(f"{run_dir}: run.json has no case_ids list")
    recs = {}
    for f in sorted((run_dir / "cases").glob("*.json")):
        if f.name.endswith(".spec.json"):
            continue
        try:
            r = json.loads(f.read_text(encoding="utf-8"))
        except ValueError as error:
            raise GateError(f"{f}: record is not valid JSON ({error})") from error
        if not isinstance(r, dict):
            raise GateError(f"{f}: record is a {type(r).__name__}, not an object")
        if r.get("id") != f.stem:
            raise GateError(f"{f}: record id {r.get('id')!r} does not match its file name")
        if r.get("schema") != SCHEMA:
            raise GateError(f"{f}: record schema {r.get('schema')!r} is not {SCHEMA!r} (never reinterpreted)")
        recs[r["id"]] = r
    return recs, meta


def expected_ids(meta):
    """The run's case ids; when the run names a manifest profile they must equal that profile's ids."""

    ids = set(meta["case_ids"])
    if len(ids) != len(meta["case_ids"]):
        raise GateError("run.json lists a case id twice")
    if not meta.get("profile") and not meta.get("synthetic"):
        raise GateError("run.json names no manifest profile")
    if meta.get("profile"):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import manifest

        if meta.get("manifest") != manifest.MANIFEST_VERSION:
            raise GateError(f"run manifest {meta.get('manifest')!r} is not {manifest.MANIFEST_VERSION!r}")
        specs = manifest.cases(meta["profile"])
        only = meta.get("only") or []
        if only:
            specs = [x for x in specs if any(o in x["id"] for o in only)]
        if ids != {x["id"] for x in specs}:
            raise GateError("run.json case_ids differ from the manifest profile")
    return ids


def schema_problems(*runs):
    """Records of another schema (e.g. v1 C1 records with MPa toes) are refused, never reinterpreted."""

    out = []
    for label, recs in runs:
        bad = sorted(cid for cid, r in recs.items() if r.get("schema") != SCHEMA)  # explicit marker required
        if bad:
            out.append({"rule": "schema", "run": label, "cases": bad[:20], "count": len(bad),
                        "note": f"records must be {SCHEMA}"})
    return out


def coverage(label, recs, meta):
    want = expected_ids(meta)
    out = []
    missing, extra = sorted(want - set(recs)), sorted(set(recs) - want)
    if missing:
        out.append({"rule": "coverage", "run": label, "missing": missing[:50], "count": len(missing)})
    if extra:
        out.append({"rule": "coverage", "run": label, "extra": extra[:50], "count": len(extra)})
    return out


def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _scale(rec):
    ref = (rec.get("results") or {}).get("reference")
    if _finite(ref) and ref:
        return abs(ref)
    peak = (rec.get("results") or {}).get("peak_vm")
    return abs(peak) if _finite(peak) and peak else 1.0


def _metric(rec, name):
    """A metric in pascals (the unit of the drift floor)."""

    res = rec.get("results") or {}
    if name.startswith("hotspot:"):  # one weld toe of a multi-toe hot-spot record
        v = (res.get("hotspot") or {}).get(name.split(":", 1)[1])
        if not isinstance(v, dict):
            return v
        if "value_pa" in v:
            return v["value_pa"]
        mpa = v.get("value_mpa")
        return mpa * 1.0e6 if _finite(mpa) else mpa
    if name.startswith("zone_peak:"):  # one zone of a multi-zone record
        v = (res.get("zone_peaks") or {}).get(name.split(":", 1)[1])
        return v.get("peak_vm") if isinstance(v, dict) else v
    v = res.get(name)
    if name == "hotspot" and isinstance(v, dict):
        v = v.get("value") if "value" in v else None
    return v


def metrics_of(*records):
    """METRICS plus one entry per weld toe when a record carries several hot-spots."""

    names = list(METRICS)
    for rec in records:
        res = rec.get("results") or {}
        hs = res.get("hotspot")
        if isinstance(hs, dict) and "value" not in hs:
            names += [f"hotspot:{k}" for k in sorted(hs) if f"hotspot:{k}" not in names]
        zones = res.get("zone_peaks")
        if isinstance(zones, dict):
            names += [f"zone_peak:{k}" for k in sorted(zones) if f"zone_peak:{k}" not in names]
    return names


def compare(base, new, base_meta, new_meta, accept=None):
    """Plan 2.5 regression gate. Both runs' metadata are required: coverage is never skipped."""

    accept = accept or {}
    failures, notes = [], []
    failures += coverage("BASE", base, base_meta) + coverage("NEW", new, new_meta)
    failures += schema_problems(("BASE", base), ("NEW", new))
    if expected_ids(base_meta) != expected_ids(new_meta):
        failures.append({"rule": "coverage", "note": "BASE and NEW cover different case ids"})
    foreign = {cid for recs in (base, new) for cid, r in recs.items() if r.get("schema") != SCHEMA}
    for cid in sorted(set(base) | set(new)):
        b, n = base.get(cid), new.get(cid)
        if cid in foreign:
            continue  # refused above by schema_problems; contents are never evaluated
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


def determinism(first, second, first_meta, second_meta):
    """Two runs of the same code: identical ids, outcomes, gates, digests and metric values; full coverage."""

    problems = coverage("first", first, first_meta) + coverage("second", second, second_meta)
    problems += schema_problems(("first", first), ("second", second))
    if expected_ids(first_meta) != expected_ids(second_meta):
        problems.append({"rule": "coverage", "note": "the two runs cover different case ids"})
    foreign = {cid for recs in (first, second) for cid, r in recs.items() if r.get("schema") != SCHEMA}
    for cid in sorted(set(first) | set(second)):
        a, b = first.get(cid), second.get(cid)
        if cid in foreign:
            continue  # refused above by schema_problems; contents are never evaluated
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


def paired_time(base_dirs, new_dirs, expected=None):
    """Median per case over at least three repeated runs per side, then the paired sum.

    Fails closed: fewer than three runs, runs covering different cases, or a missing or non-finite time in any
    run is a failure (``pass`` False with a ``problems`` list), never a dropped case.
    """

    problems = []

    def medians(label, dirs):
        if len(dirs) < MIN_TIMING_RUNS:
            problems.append(f"{label}: {len(dirs)} runs, at least {MIN_TIMING_RUNS} required")
            return {}
        runs, ids = [], None
        for d in dirs:
            try:
                recs, meta = load(d)
                want = expected_ids(meta)
            except GateError as error:
                problems.append(f"{label}: {error}")
                return {}
            if ids is None:
                ids = want
            if want != ids or (expected is not None and want != expected) or set(recs) != want:
                problems.append(f"{label}: repeat {Path(d).name} covers different cases "
                                f"({len(set(recs) - want)} extra, {len(want - set(recs))} missing records)")
            runs.append(recs)
        out = {}
        for cid in sorted(ids):
            kinds = {r[cid].get("outcome") for r in runs if cid in r}
            if kinds & {None, "CRASHED", "TIMEOUT"}:
                problems.append(f"{label}: case {cid} has a missing, crashed or timed-out timing repeat")
                continue
            vals = [case_time(r[cid]) if cid in r else None for r in runs]
            if not all(_finite(v) for v in vals):
                problems.append(f"{label}: case {cid} has a missing or non-finite time in some run")
                continue
            out[cid] = statistics.median(vals)
        return out

    b, n = medians("BASE", base_dirs), medians("NEW", new_dirs)
    for cid in sorted(set(b) & set(n)):  # the same work must be timed on both sides, in every repeat
        seen = {json.loads((Path(d) / "cases" / f"{cid}.json").read_text(encoding="utf-8")).get("outcome")
                for d in list(base_dirs) + list(new_dirs)}
        if len(seen) != 1:
            problems.append(f"case {cid} has differing outcomes across the timing repeats: {sorted(map(str, seen))}")
    if set(b) != set(n):
        problems.append(f"paired cases differ: {len(set(b) ^ set(n))} unpaired")
    ids = sorted(set(b) & set(n))
    sb, sn = sum(b[i] for i in ids), sum(n[i] for i in ids)
    ok = bool(ids) and sb > 0 and not problems and sn <= (1.0 + TIME_LIMIT) * sb
    return {"cases": len(ids), "base_s": sb, "new_s": sn, "ratio": sn / sb if sb else None, "pass": ok,
            "problems": problems[:50]}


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
    try:
        base, bmeta = load(args.base)
        new, nmeta = load(args.new)
        expected_ids(bmeta), expected_ids(nmeta)
    except GateError as error:
        print(f"PASS=False gate error: {error}")
        return 1
    if args.determinism:
        problems = determinism(base, new, bmeta, nmeta)
        print(f"DETERMINISTIC={not problems} cases={len(base)}/{len(new)} differences={len(problems)}")
        for p in problems[:40]:
            print("DIFF", json.dumps(p, default=str)[:300])
        if args.json:
            args.json.write_text(json.dumps({"deterministic": not problems, "differences": problems}, indent=1,
                                            default=str), encoding="utf-8")
        return 0 if not problems else 1
    accept = json.loads(args.accept.read_text(encoding="utf-8")) if args.accept else {}
    failures, notes = compare(base, new, bmeta, nmeta, accept)
    verdict = {"base": str(args.base), "new": str(args.new), "cases_base": len(base), "cases_new": len(new),
               "failures": failures, "notes": notes}
    if args.time:
        bd = sorted(p for p in Path(args.time[0]).iterdir() if (p / "cases").is_dir())
        nd = sorted(p for p in Path(args.time[1]).iterdir() if (p / "cases").is_dir())
        verdict["time"] = paired_time(bd, nd, expected_ids(bmeta))
        if verdict["time"]["pass"] is not True:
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
