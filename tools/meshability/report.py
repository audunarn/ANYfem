"""Markdown report for one meshability run: outcomes per gate, success rates per axis, timings.

usage: python report.py RUN_DIR [--out REPORT.md]

The headline is success under local refinement (t1, t2, t4, nc7071, nc5) on the fixed denominator:
product cases minus manifest-listed reserved refusals.
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from compare import expected_ids, load  # noqa: E402

LOCAL_REFINED = ("t1", "t2", "t4", "nc7071", "nc5")


def _key(r):
    return r["outcome"] if r["outcome"] != "REFUSED" else f"REFUSED:{r.get('gate')}"


def rate(recs):
    n = len(recs)
    ok = sum(r["outcome"] == "OK" for r in recs)
    return f"{ok}/{n} ({100.0 * ok / n:.1f} %)" if n else "0/0"


def build(run_dir):
    recs, meta = load(run_dir)
    # The denominator comes from the run's manifest ids: a missing record counts as MISSING, never as dropped.
    ids = expected_ids(meta)
    import manifest

    specs = {x["id"]: x for x in manifest.cases(meta["profile"])} if meta.get("profile") else {}
    extra = sorted(set(recs) - ids)
    for cid in sorted(ids - set(recs)):
        recs[cid] = {"id": cid, "spec": specs.get(cid, {"product": True, "expected": "success", "local": "?",
                                                         "method": "?", "level": "?", "detail": "?"}),
                     "outcome": "MISSING", "timing_s": {}}
    # Eligibility comes from the manifest spec, never from a record's own copy of it; extra records are ignored.
    allr = [dict(recs[cid], spec=specs[cid] if cid in specs else recs[cid].get("spec", {})) for cid in sorted(ids)]
    product = [r for r in allr if r["spec"].get("product")]
    not_applicable = [r for r in product if r["outcome"] == "NOT_APPLICABLE"]
    denom = [r for r in product if r["spec"].get("expected") != "reserved" and r["outcome"] != "NOT_APPLICABLE"]
    diag = [r for r in allr if not r["spec"].get("product")]
    lines = [f"# Meshability run: {Path(run_dir).name}", ""]
    if extra:
        lines += [f"**{len(extra)} record(s) not in this run's manifest were ignored:** {', '.join(extra[:20])}", ""]
    lines.append(f"- manifest `{meta.get('manifest')}`, profile `{meta.get('profile')}`, {meta.get('cases')} cases, "
                 f"{meta.get('workers')} workers, wall {meta.get('wall_s', 0):.0f} s")
    for repo, p in (meta.get("pins") or {}).items():
        lines.append(f"- {repo}: `{str(p.get('sha', ''))[:12]}`{' (dirty)' if p.get('dirty_tracked') else ''}")
    lines += ["", "## Headline", "",
              f"- Success under local refinement (fixed denominator): **{rate([r for r in denom if r['spec']['local'] in LOCAL_REFINED])}**",
              f"- Success, all product cases on the denominator: {rate(denom)}",
              f"- Excluded: reserved {sum(r['spec'].get('expected') == 'reserved' for r in product)}, "
              f"not applicable (local size >= level size) {len(not_applicable)}, diagnostic {len(diag)}", ""]
    lines += ["## Outcomes", "", "| outcome | product | diagnostic |", "|---|---|---|"]
    kp = collections.Counter(_key(r) for r in product)
    kd = collections.Counter(_key(r) for r in diag)
    for k in sorted(set(kp) | set(kd)):
        lines.append(f"| {k} | {kp.get(k, 0)} | {kd.get(k, 0)} |")
    for axis in ("method", "level", "local", "detail"):
        lines += ["", f"## Success by {axis} (denominator)", "", f"| {axis} | success | refusals by gate |", "|---|---|---|"]
        groups = collections.defaultdict(list)
        for r in denom:
            groups[r["spec"][axis]].append(r)
        for k in sorted(groups):
            g = collections.Counter(_key(r) for r in groups[k] if r["outcome"] != "OK")
            lines.append(f"| {k} | {rate(groups[k])} | {', '.join(f'{a} {b}' for a, b in sorted(g.items()))} |")
    # Repair stop reasons (S3 repair census) over all refused records that carry one.
    stops = collections.Counter()
    ops = collections.Counter()
    for r in allr:
        rep = r.get("repair")
        if rep:
            for s in rep["stop_reasons"]:
                stops[s] += 1
            for k, v in rep["operations"].items():
                ops[k] += v
    lines += ["", "## S3 repair stop reasons (refused records)", "", "| stop reason | records |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in stops.most_common()] or ["| none | 0 |"]
    lines += ["", f"Operations used in total: {dict(sorted(ops.items()))}"]
    # Timing.
    totals = [r["timing_s"].get("total") for r in allr if r["timing_s"].get("total") is not None]
    walls = [r["timing_s"].get("process_wall") for r in allr if r["timing_s"].get("process_wall") is not None]
    over = sorted(((r["timing_s"].get("total") or 0, r["id"]) for r in allr), reverse=True)[:10]
    lines += ["", "## Timing", ""]
    if totals:
        lines.append(f"- case total: median {statistics.median(totals):.1f} s, max {max(totals):.1f} s; "
                     f"cases over 30 s: {sum(t > 30 for t in totals)}")
        lines.append(f"- process wall (incl. import and route history): median {statistics.median(walls):.1f} s, "
                     f"max {max(walls):.1f} s")
        lines.append("- slowest: " + ", ".join(f"{i} {t:.1f} s" for t, i in over))
    # Quality tail on OK meshes.
    tails = [(r["quality"]["tri"].get("worst_min_angle"), r["id"]) for r in allr
             if r["outcome"] == "OK" and r.get("quality", {}).get("tri", {}).get("count")]
    if tails:
        tails.sort()
        lines += ["", "## Worst triangle minimum angle on admitted meshes", "",
                  ", ".join(f"{i} {a:.2f} deg" for a, i in tails[:10])]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    text = build(args.run_dir)
    out = args.out or args.run_dir / "report.md"
    out.write_text(text, encoding="utf-8")
    print(text[:1500])


if __name__ == "__main__":
    main()
