# Meshability study harness (M0)

Study and regression harness for the meshability programme (plan rev 2, 2026-11-30). It reads the product only:
no product code is changed or patched; every route is run through public API calls.

| file | what |
|---|---|
| `_kit.py` | `Detail` record and the `Sketch` geometry helper (explicit planar supports, deduplicated points/edges) |
| `builders.py`, `builders_a.py`, `builders_b.py` | the 14 small details D01-D14 (`BUILDERS`, `H0`, `EXPECTED`) |
| `cut_builders.py` | the confirmation cut models C1 (cut barge) and C2 (cut tripod) |
| `manifest.py` | the versioned case list: `full`, `smoke`, `confirm` |
| `run_case.py` | runs ONE case in-process and writes one JSON record (plan 2.4) |
| `runner.py` | runs a profile: one process per case, hard timeout, at most 16 workers (8 by default, the owner's slot rule) |
| `_proc.py` | the case process: Windows Job Object (created suspended, assigned, resumed; kill-on-close); POSIX is refused (a process group cannot verifiably contain a descendant that starts its own session); a timeout or any leftover descendant kills the case's own tree, never by image name |
| `compare.py` | the regression gate `compare BASE NEW` (plan 2.5) |
| `report.py` | Markdown report: outcomes per gate, success per axis, repair stop reasons, timings |
| `cause.py` | sliver cause reproduction (plan 2.6 step 2), diagnostic only (G1 set to warning) |

## Record contract (owner decision 2026-12-01)
Harness records are its own writer's files. Only records written by the harness's own case processes and runner are
in contract, as with the owner's rule (b) for ANYfem's own files. Foreign, hand-crafted or malformed record files are
out of contract: they are never admitted (v2 schema and id are checked, never stamped), but detection is not
guaranteed. Double-fault process starts (the job assignment AND the kill both fail) are in contract only to the
extent of "never report success": the start raises with the child's PID.

## Matrix
- Global density L0-L3: h0, h0/sqrt2, h0/2, h0/(2 sqrt2); h0 per detail in the builders' `H0`.
- Local refinement at the peak: none; t, t/2, t/4 within 4t of the peak point (`refine_at`); plus the
  non-commensurate set at L1: face overrides of x0.7071 and x0.5 of the level size on the peak faces.
- Methods: auto (the public default route), quad_first, native, each with automation on
  (`MeshAutomationOptions()`, as the workbench supplies). Diagnostic method `qf_t3warn` (quad_first with the T3
  angle action set to warning) runs only in the census sub-matrix and is excluded from success rates.
- Outcome: `OK`; `REFUSED` with a gate (G1 quad-first T3 publication, G2 S3 repair admission, G3 ANYfem build
  admission incl. its authority checks, preparation, mesh_other, solve, post, other); `TIMEOUT`; `CRASHED`
  (a dead process, or gate `harness`: a builder failure or an exception raised in harness code, never counted
  as a product refusal); `NOT_APPLICABLE` (the t-sized local zone is not finer than the level size, which the
  mesher rejects by contract); `NOT_RUN` (C2 cut accepted but no driven run). An automation result with status
  `inspection_only` is a refusal, never OK; missing or non-finite stress recovery is a `post` refusal.
  For a product refusal on a non-reserved detail each route is then run alone with `strict_method=True` and
  recorded (`routes`), within a separate 240 s allowance on top of the case timeout.
- Solve digest: ANYfem's own canonical solver and load fingerprints (`anyfem.submodel`), read only. Ids are part
  of the digest, so an equivalent renumbered model is held to the 1 % drift rule instead of 1e-9.
- Success rates use a fixed denominator from the run's manifest ids: product cases minus manifest-listed reserved
  refusals and NOT_APPLICABLE cases; a missing record counts as MISSING (non-OK). The gate refuses a run without
  `run.json` or with a record whose id does not match its file; timing needs at least 3 runs per side and fails
  on any missing or non-finite time.

## Use
```
set OPENBLAS_NUM_THREADS=1 (the runner sets the thread variables for every case process)
python tools/meshability/runner.py smoke OUT/smoke --workers 16
python tools/meshability/runner.py full OUT/full --workers 16
python tools/meshability/report.py OUT/full
python tools/meshability/compare.py OUT/base OUT/new [--accept accepted.json] [--time BASE_RUNS NEW_RUNS]
python tools/meshability/runner.py confirm OUT/confirm --workers 4
python tools/meshability/cause.py barge 0.5 as_is OUT/cause.json
```
Timing for the speed rules comes from interleaved base/new runs on the same machine, repeated three times, using
the median per case (`compare.py --time`).
