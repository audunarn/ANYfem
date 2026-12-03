# Known test failures

List: [`tests/known_failures.tsv`](../tests/known_failures.tsv). Gate:
[`tools/known_failures.py`](../tools/known_failures.py).

Rules: every entry has test id, reason, owner and date. The list may only
shrink. A new failure, or a listed id that passes, is skipped or does not run,
fails the gate. Nothing is deselected or retried.

## Environment (Windows 11, one workstation)

The list holds for this environment only; it is not a hosted-CI list.

- ANYfem tree `3bd1604cb9a9acceb60a0a8f802eae2700a3e229` (main `84fb5b0`)
- CPython 3.14.2, numpy 2.4.6, scipy 1.17.1, pytest 9.2.0, pytest-xdist 3.8.0,
  PySide6 6.10.3, h5py 3.16.0, shapely 2.2.0, ezdxf 1.4.5, scikit-fem 12.0.2,
  Pillow 12.3.0, wgpu 0.32.0, moderngl 5.13.0
- ANYgeometry `601baa99734ffe015813737100f857efaa2b06d6`
- ANYfeSolver and `packages/results` `52c6e3dc9ffe281323ef05069ca2f84b11fcd34f`
- ANYmesh `594e6ae5b4573a8ffa7d52bf3acb16fc4c93af4a`, native build (same tree as
  the pinned `7539043a502d9912b2cdc88e9dc4ae24f5fb5834`)
- ANYpost `9eb9713`, ANYmaterial `d8a233e`, ANYhydro `0575864`, ANYstability
  `eab0737`, ANYloads `0a671a3`, ANYfileIO `500b336`, ANY3dView `6fa628b`,
  ANYtk3D `2caa923`, ANYsection `940fe01`, ANYsolid `06f3276`, ANYfatigue
  `cbe4bb5`
- `OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1`
  `ANYFEM_QT_TEST_BACKEND=software ANYFEM_RUN_QT_TESTS=1`, `QT_QPA_PLATFORM`
  unset (native Windows platform), `PYTEST_ADDOPTS` unset

## Commands

Put the source trees above on `PYTHONPATH` (this repository's `src` and `tests`,
then the sibling `src` directories; the others installed at their pins). From the
repository root:

```powershell
python tools/known_failures_run.py C:\anyfem-run
```

The directory must be new. The script runs all `tests/**/test_*.py`, sorted, in
four chunks one after another, each `pytest -n 4` with a 2700 s limit, then runs
the gate against the list on `origin/main`. Add `--first-list` only while
`origin/main` has no list. Native Qt tests write `HKCU\Software\ANY\ANYfem-Qt`;
save and restore those settings if they matter.

This script is new: its chunking reproduces the chunks of the run below, but it
has not itself been used for a full run.

## What the gate does not check

Matching is by test id. A listed id that starts failing for a different reason
(a teardown error, another subtest, another import error) still passes.

## How the first list was built (2026-12-03)

1. A full run of this tree with the pins above (two such runs side by side, base
   and head, each `-n 4`): 6548 ids, 87 failed, 2 collection errors, 220 skipped.
2. The 63 failures not already known as parallel-only were run again, serially,
   one process per file, twice, with QSettings redirected to an ini file seeded from
   the registry (the full run did not redirect it). 60 failed both times and are listed, with the two
   collection errors: **62 entries**. Reasons quote the error seen in the serial
   run (the parallel run can stop at another assertion); where no
   cause was checked they say "unclassified".

The gate applied to the run in step 1 reports exactly the 27 ids below as new.

## Not listed: the gate fails on these until explained

- 24 ids that failed only in the parallel run and, per a separate
  investigation the same day, passed 3 of 3 serial runs (camera, edge and member picking, bulk edit, plate edge, sketch coordinates,
  sketch external references, workbench waits). Mechanism not established.
- `test_qt_fatigue_picking.py::test_actual_hover_shift_capture_and_reference_filter`
  and `test_qt_tree_locations.py::test_location_reprojects_arrow_with_device_pixel_ratio`:
  failed in the parallel run, passed both serial runs.
- `test_qt_geometry_cleaner.py::test_background_diagnosis_keeps_events_alive_and_exports_all_pages`:
  failed in the parallel run, passed once and failed once serially (timeout wait).

So a run of the commands above is expected to fail the gate on some of these
today. Work on Qt settings isolation (branch `claude/fast-test-suite-20261203`,
not merged) reports that 23 of the 24 pass with it; not verified here. Merging it
may change which Qt tests fail, and listed ids that start passing must then be
removed.
