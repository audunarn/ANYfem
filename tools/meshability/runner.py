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

THREAD_ENV = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
              "NUMEXPR_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1", "PYTHONHASHSEED": "0"}


def _kill_tree(proc):
    """Kill this case's own process tree by PID."""

    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, check=False)
    else:
        import signal
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        pass


def run_one(spec, outdir, python, no_routes=False):
    cases = outdir / "cases"
    spec = dict(spec)
    if no_routes:
        spec["route_history"] = False
    spec_path = cases / f"{spec['id']}.spec.json"
    out_path = cases / f"{spec['id']}.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    env = dict(os.environ, **THREAD_ENV)
    kwargs = {}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    started = time.perf_counter()
    log_path = cases / f"{spec['id']}.log"
    with open(log_path, "w", encoding="utf-8") as log:
        if spec.get("h0") is None and spec["detail"].startswith("C"):  # confirmation cut model
            command = [python, str(HERE / "cut_builders.py"), spec["detail"], spec["level"], str(out_path)]
        else:
            command = [python, str(HERE / "run_case.py"), str(spec_path), str(out_path)]
        proc = subprocess.Popen(command,
                                stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(HERE), **kwargs)
        # Route history runs several extra meshes after a refusal; it shares the case's hard timeout.
        limit = spec["timeout_s"] * (1 if no_routes else 3)
        try:
            proc.wait(timeout=limit)
            outcome = None
        except subprocess.TimeoutExpired:
            _kill_tree(proc)
            outcome = "TIMEOUT"
    wall = time.perf_counter() - started
    if outcome is None and (proc.returncode != 0 or not out_path.exists()):
        outcome = "CRASHED"
    if outcome is not None:
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-8:]
        rec = {"schema": "anyfem.meshability.case-record-v1", "id": spec["id"], "spec": spec, "outcome": outcome,
               "gate": outcome.lower(), "returncode": proc.returncode, "log_tail": tail, "timing_s": {}}
        out_path.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    rec = json.loads(out_path.read_text(encoding="utf-8"))
    rec.setdefault("schema", "anyfem.meshability.case-record-v1")
    rec.setdefault("id", spec["id"])
    rec.setdefault("spec", spec)
    rec.setdefault("timing_s", {})["process_wall"] = wall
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
            sha = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
            dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
                                   capture_output=True, text=True).stdout.strip()
            out[repo] = {"sha": sha, "dirty_tracked": bool(dirty), "root": str(root)}
        except Exception as error:
            out[repo] = {"error": str(error)}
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
    if args.workers < 1 or args.workers > 16:
        ap.error("workers must be 1..16")
    specs = manifest.cases(args.profile)
    if args.only:
        specs = [s for s in specs if any(o in s["id"] for o in args.only)]
    outdir = args.outdir.resolve()
    (outdir / "cases").mkdir(parents=True, exist_ok=True)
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
           "workers": args.workers, "wall_s": wall, "counts": dict(sorted(counts.items())), "pins": pins(),
           "python": args.python, "routes": not args.no_routes, "only": list(args.only)}
    (outdir / "run.json").write_text(json.dumps(run, indent=1), encoding="utf-8")
    print(json.dumps({k: run[k] for k in ("profile", "cases", "wall_s", "counts")}))


if __name__ == "__main__":
    main()
