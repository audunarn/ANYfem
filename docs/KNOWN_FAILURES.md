# Known test failures

List: [`tests/known_failures.tsv`](../tests/known_failures.tsv) (59 entries).
Gate: [`tools/known_failures.py`](../tools/known_failures.py), run through
[`tools/known_failures_run.py`](../tools/known_failures_run.py).

Rules: every entry has test id, reason, owner and date. The list may only
shrink. A new failure, or a listed id that passes, is skipped or does not run,
fails the gate. Nothing is deselected or retried.

## Environment (Windows 11, one workstation)

The list holds for this environment only; it is not a hosted-CI list.

- Measured commit `8b7cc2e1c15b794862fec59583b61dcc08cc5e00`
  (tree `6ab762655640297618831802189505f29156cf81`): main `850e11b` plus the gate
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
- The checkout was a git worktree with no sibling source checkouts beside it.
  The launcher preflight tests look for such siblings, so their results may
  differ in a checkout that has them.

## Commands

Put this repository's `src` and `tests` and the ANYgeometry, ANYfeSolver and
ANYmesh `src` directories on `PYTHONPATH` (the others installed at their pins),
fetch `origin`, and from the repository root:

```powershell
python tools/known_failures_run.py C:\anyfem-run
```

The directory must be new. Add `--first-list` only while `origin/main` has no
list; the script refuses it afterwards. It runs the parallel command of
[`test-scopes.md`](test-scopes.md):

```text
ANYFEM_RUN_QT_TESTS=1 ANYFEM_REQUIRE_SOLID_STACK=1 ANYMESHER_REQUIRE_NATIVE=1
QT_QPA_PLATFORM=offscreen ANYFEM_TEST_THREADS=1
python -m pytest tests -q -rfE -n 8 --dist loadfile --continue-on-collection-errors --maxfail=0 -p no:cacheprovider
```

with a 2700 s limit, then runs the gate against the list on `origin/main`.
`tests/conftest.py` gives each test its own Qt settings; subprocesses started by
a test are not covered.

A file that only skips at collection can be missing from the parallel report
(xdist reports one such skip per reason). The script runs each absent file
alone and accepts it only if it just skips; today that is
`tests/test_qt_geometry_schema6_consumer.py`.

## What the gate does not check

- Matching is by test id. A listed id that starts failing for a different reason
  (another assertion, subtest or import error) still passes. A crashed worker, a
  strict XPASS, or a failure mixed with a pass or skip of the same id does not.
- Offscreen Qt has no OpenGL context, so GPU-backed behaviour is not tested.
  The native Windows platform was not measured.
- The standalone checker trusts its `--base-list` argument; use the run script.

## How the list was built (2026-12-03)

1. One full run of the measured commit with the command above (without
   `--maxfail=0`, added afterwards; the repository sets no `maxfail`): 18 min,
   61 failed, 6295 passed, 219 skipped, 2 collection errors. The
   `HKCU\Software\ANY` registry keys were identical before and after.
2. The failing ids were run again, one process per file, twice. 59 failed both
   times and are listed. Reasons quote the error of the first serial run; where
   no cause was checked they say "unclassified".

The gate applied to the run in step 1 reports exactly the 4 ids below as new.
The run script's added steps (`--maxfail=0`, the absent-file check, the
`--first-list` refusal) have not been through a full run; the absent-file check
was applied to the step 1 report.

## Not listed: the gate fails on these until explained

`test_qt_pressure_highlight_scope.py::test_hover_only_previews_visible_group_yellow_before_and_after_pressure`,
all four cases: failed in the parallel run, passed both serial runs.
`test-scopes.md` records them as intermittent (fixed 160 ms hover wait). It
names further intermittent tests; any of them failing also fails the gate.
