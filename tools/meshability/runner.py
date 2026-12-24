"""Run a meshability profile: one case per process, hard timeouts, own-process-tree kills only.

usage: python runner.py PROFILE OUTDIR [--workers 16] [--only ID_SUBSTRING ...] [--no-routes]

Writes OUTDIR/cases/<id>.json (one record per case) and OUTDIR/run.json (profile, manifest version,
pins, wall time). A case that times out or whose process dies is recorded as TIMEOUT or CRASHED with
the tail of its output; its process tree is killed by PID (taskkill /T on Windows), never by image name.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import manifest  # noqa: E402

RECORD_SCHEMA = "anyfem.meshability.case-record-v2"  # = run_case.RECORD_SCHEMA (checked in tests)

THREAD_ENV = {"OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",  # owner slot rule 2026-12-01
              "NUMEXPR_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1", "PYTHONHASHSEED": "0"}


def checked_record(rec, spec, limit):
    """The child's writer must stamp the current schema and this case's id; it is never stamped on its behalf."""

    if not isinstance(rec, dict) or rec.get("schema") != RECORD_SCHEMA or rec.get("id") != spec["id"]:
        shown = (rec.get("schema"), rec.get("id")) if isinstance(rec, dict) else (type(rec).__name__, None)
        return {"schema": RECORD_SCHEMA, "id": spec["id"], "spec": spec, "outcome": "CRASHED", "gate": "harness",
                "message": f"record writer produced schema/id {shown[0]!r} / {shown[1]!r}",
                "timing_s": {}, "deadline_s": limit}
    return rec


ROUTE_ALLOWANCE_S = 240  # separate budget for the strict per-route runs after a refusal


def run_one(spec, outdir, python, no_routes=False):
    """Run one case in its own process tree with a hard deadline; return its record."""

    from _proc import CaseProcess

    cases = outdir / "cases"
    spec = dict(spec)
    if no_routes:
        spec["route_history"] = False
    spec_path = cases / f"{spec['id']}.spec.json"
    out_path = cases / f"{spec['id']}.json"
    out_path.unlink(missing_ok=True)  # never read a stale record of an earlier run
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    env = dict(os.environ, **THREAD_ENV)
    if spec.get("h0") is None and spec["detail"].startswith("C"):  # confirmation model
        command = [python, str(HERE / "cut_builders.py"), spec["detail"], spec["level"], str(out_path)]
    else:
        command = [python, str(HERE / "run_case.py"), str(spec_path), str(out_path)]
    routes_eligible = (not no_routes and spec.get("route_history", True) and spec.get("expected") != "reserved"
                       and spec.get("h0") is not None)  # confirmation and reserved cases never run route history
    allowance = ROUTE_ALLOWANCE_S if routes_eligible else 0
    limit = spec["timeout_s"] + allowance
    started = time.perf_counter()
    log_path = cases / f"{spec['id']}.log"
    with open(log_path, "w", encoding="utf-8") as log:
        child = CaseProcess(command, stdout=log, env=env, cwd=str(HERE))
        try:
            state = child.wait(limit)
        finally:
            leftover = child.close()
    wall = time.perf_counter() - started
    outcome = None
    if state == "timeout":
        outcome = "TIMEOUT"
    elif child.proc.returncode != 0 or not out_path.exists():
        outcome = "CRASHED"
    if outcome is not None:
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-8:]
        rec = {"schema": RECORD_SCHEMA, "id": spec["id"], "spec": spec, "outcome": outcome,
               "gate": outcome.lower(), "returncode": child.proc.returncode, "log_tail": tail, "timing_s": {},
               "deadline_s": limit}
        out_path.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    try:
        written = json.loads(out_path.read_text(encoding="utf-8"))
    except ValueError:  # malformed JSON from the child: a harness defect, never an exception out of the runner
        written = None
    rec = checked_record(written, spec, limit)
    rec.setdefault("spec", spec)
    total = (rec.get("timing_s") or {}).get("total")
    if (rec.get("outcome") not in ("TIMEOUT", "CRASHED") and isinstance(total, (int, float))
            and total > spec["timeout_s"]):
        # The route allowance covers route history only: a primary case that ran past its own limit is a TIMEOUT.
        rec.update(late_outcome=rec["outcome"], outcome="TIMEOUT", gate="timeout")
    rec.setdefault("timing_s", {})["process_wall"] = wall
    rec["leftover_processes_killed"] = leftover
    rec["deadline_s"] = limit
    rec["route_allowance_s"] = allowance
    out_path.write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
    spec_path.unlink(missing_ok=True)
    return rec


def pins():
    out = {}
    roots = {"ANYfem": HERE.parents[1]}
    try:
        import importlib.util
        for mod, repo in (("anymesher", "ANYmesh"), ("anygeometry", "ANYgeometry"), ("anyfesolver", "ANYfeSolver")):
            spec = importlib.util.find_spec(mod)
            if spec and spec.origin:
                roots[repo] = Path(spec.origin).resolve().parents[2]
    except Exception:
        pass
    for repo, root in roots.items():
        try:
            sha = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                                 timeout=60).stdout.strip()
            dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
                                   capture_output=True, text=True, timeout=60).stdout.strip()
            out[repo] = {"sha": sha, "dirty_tracked": bool(dirty), "root": str(root)}
        except Exception as error:
            out[repo] = {"error": str(error)}
    return out


EXPECTED_PINS = {"ANYmesh": "a3a4378", "ANYgeometry": "3f1db90", "ANYfeSolver": "3bb126075"}  # m0env, 2026-12-01


def pin_problems(found, expected=EXPECTED_PINS):
    """Fail closed: every expected repo must be present, at the expected commit, with no tracked changes."""

    out = []
    for repo, sha in expected.items():
        got = found.get(repo) or {}
        if not str(got.get("sha", "")).startswith(sha):
            out.append(f"{repo}: commit {got.get('sha') or got.get('error') or 'unknown'!s} is not {sha}")
        elif got.get("dirty_tracked") is not False:
            out.append(f"{repo}: working tree is dirty or unknown")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("profile", choices=("full", "smoke", "confirm"))
    ap.add_argument("outdir", type=Path)
    ap.add_argument("--workers", type=int, default=8)  # owner load rule 2026-12-01: 8 inside a granted slot
    ap.add_argument("--only", nargs="*", default=())
    ap.add_argument("--no-routes", action="store_true")
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args(argv)
    if args.workers < 1 or args.workers > 16:  # hard ceiling; the owner's load rule grants 8 inside a slot
        ap.error("workers must be 1..16")
    problems = pin_problems(pins())  # the run's environment is part of its evidence: wrong pins never run
    if problems:
        ap.error("environment pins do not match the study's (use C:\\w\\m0env): " + "; ".join(problems))
    specs = manifest.cases(args.profile)
    if args.only:
        specs = [s for s in specs if any(o in s["id"] for o in args.only)]
    outdir = args.outdir.resolve()
    (outdir / "cases").mkdir(parents=True, exist_ok=True)
    (outdir / "run.json").unlink(missing_ok=True)  # an interrupted restart must not look like the finished old run
    started = time.perf_counter()
    lock = threading.Lock()
    done = [0]
    counts = {}

    def task(spec):
        rec = run_one(spec, outdir, args.python, args.no_routes)
        with lock:
            done[0] += 1
            key = rec["outcome"] if rec["outcome"] != "REFUSED" else f"REFUSED:{rec.get('gate')}"
            counts[key] = counts.get(key, 0) + 1
            print(f"[{done[0]}/{len(specs)}] {rec['id']} {key} {rec['timing_s'].get('process_wall', 0):.1f}s", flush=True)
        return rec["id"]

    # Longest-first ordering keeps the tail short: finer levels and route-history-prone cases first.
    order = sorted(specs, key=lambda s: (-manifest.LEVELS.index(s["level"]) if s["level"] in manifest.LEVELS else -9,
                                         s["id"]))
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(task, order))
    wall = time.perf_counter() - started
    run = {"profile": args.profile, "manifest": manifest.MANIFEST_VERSION, "cases": len(specs),
           "case_ids": [x["id"] for x in specs], "route_allowance_s": ROUTE_ALLOWANCE_S,
           "deadline_rule": "timeout_s + route_allowance_s when route history can run, else timeout_s",
           "workers": args.workers, "wall_s": wall, "counts": dict(sorted(counts.items())), "pins": pins(),
           "python": args.python, "routes": not args.no_routes, "only": list(args.only)}
    (outdir / "run.json").write_text(json.dumps(run, indent=1), encoding="utf-8")
    print(json.dumps({k: run[k] for k in ("profile", "cases", "wall_s", "counts")}))


if __name__ == "__main__":
    main()
