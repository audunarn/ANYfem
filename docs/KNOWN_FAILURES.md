# Known test failures

List: [`tests/known_failures.tsv`](../tests/known_failures.tsv) (10 entries).
Gate: [`tools/known_failures.py`](../tools/known_failures.py), run through
[`tools/known_failures_run.py`](../tools/known_failures_run.py).

Rules: every entry has test id, reason, owner and date. The list may only
shrink. A new failure, or a listed id that passes, is skipped or does not run,
fails the gate. Nothing is deselected or retried.

A skip that is not recorded in [`tests/known_skips.txt`](../tests/known_skips.txt)
also fails the gate. That file holds the skips of the measured run (opt-in and
platform cases); adding a line to it is a reviewed change.

## Environment (Windows 11, one workstation)

The list holds for this environment only; it is not a hosted-CI list.

- Measured commit `9369db2`: main `850e11b` plus the gate and the two hover-wait
  test fixes
- CPython 3.14.2, numpy 2.4.6, scipy 1.17.1, pytest 9.2.0, pytest-xdist 3.8.0,
  PySide6 6.10.3, h5py 3.16.0, shapely 2.2.0, ezdxf 1.4.5, scikit-fem 12.0.2,
  Pillow 12.3.0, wgpu 0.32.0, moderngl 5.13.0
- ANYgeometry `601baa99734ffe015813737100f857efaa2b06d6`
- ANYfeSolver and `packages/results` `52c6e3dc9ffe281323ef05069ca2f84b11fcd34f`
  (historical measured revision; the current CI pin is `2a1016f56ab13a1fa98ec9743671de2fa5a9713e`)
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
    -p known_failures --known-failures-record=<out>/record.json   (tools on PYTHONPATH)
```

with a 2700 s limit, then runs the gate against the list on `origin/main`.
`tests/conftest.py` gives each test its own Qt settings; subprocesses started by
a test are not covered.

## How the gate reads a run

`tools/known_failures.py` is also a pytest plugin. It records every collected
test before any deselection, every setup, call and teardown report, and every
collection failure or skip. The gate refuses the record if pytest ended other
than "passed" or "failed", if a collected test did not run, if a test file does
not appear, or if a worker went down without a crashed test.

## What the gate does not check

- Matching is by test id. A listed id that starts failing for a different reason
  (another assertion, subtest or import error) still passes. A crashed worker, a
  strict XPASS, a failure combined with a skip or XPASS, or a test without all its
  phases does not. A non-strict XPASS alone counts as passed.
- Collection is what pytest collects: a change to collection settings
  (`python_functions`, `collect_ignore`) that hides tests inside a file which
  still appears is not detected.
- Offscreen Qt has no OpenGL context, so GPU-backed behaviour is not tested.
  The native Windows platform was not measured.
- The standalone checker trusts its `--base-list` argument; use the run script.

## How the list was built (2026-12-03)

1. A full run of main `850e11b` plus the first version of the gate with the
   command above (before the plugin), then the 63 failing ids again, one process
   per file, twice. 59 failed both times and are listed. Reasons give the error
   of the first serial run, the two collection errors in summary form; where no
   cause was checked they say "unclassified".
2. A full run of `1a97d9f` through the run script (16 min): all 59 listed ids
   failed, no other listed state, and two unlisted tests failed (below). The
   `HKCU\Software\ANY` registry keys were identical before and after.
3. A full run of `9369db2`, the final gate code, through the run script (16 min):
   gate exit 0; 59 listed ids failed, no new failure or new skip (6586 ids; 57
   failed, 2 collection errors, 6307 passed, 219 skipped). Registry keys
   unchanged.

The four pressure-highlight hover cases that failed in run 1 had a test cause: a
fixed 160 ms wait for hover that the viewer delivers from a 120 ms timer.
Delaying delivery reproduced their error; the tests now wait, at most 5 s, until
hover is delivered. All four passed in run 2.

## Not listed: the gate fails when these fail

Intermittent bounded waits, also recorded in `test-scopes.md`. This one failed in
run 2, passed three times when run alone, and passed in run 3:

- `test_native_meshing_cache_reuse.py::test_serial_and_concurrent_component_meshing_publish_identical_meshes`
  (5 s idle wait)

The 20 s export wait of
`test_qt_geometry_cleaner.py::test_background_diagnosis_keeps_events_alive_and_exports_all_pages`
failed in the same run. Cause, found 2026-12-08: an application defect, not slow
export. The export thread was connected to its retirement before the dialog's
`finished` handler, so it could be deleted before the dialog heard it finish (lost
in 8 of 40 runs of an isolated probe, 0 of 400 with retirement connected last).
Fixed, with a regression test in the same file.

`test_floating_passivity.py` was removed from the suite and from this list on
2026-12-08 by the owner's decision. It could not import: it needs
`anymesher.floating_quad_source` and ANYfem source (`floating_source.quad_manifest`,
the `source_profile` setting) that was never committed. It was the only record here of
what that code should do; recover it with
`git show 64974ac:tests/test_floating_passivity.py`. Restored on 2026-12-25 with the
code (see the end of this page).

`test_qt_section_library.py` was removed from the list on 2026-12-08: the lane now
pins ANYsection `fc76b02d`, which has `SectionChoice`. Use that revision, not the
measured `940fe01` above, to run the gate.

The four `test_hover_only_previews_visible_group_yellow_before_and_after_pressure`
cases failed once more on 2026-12-08 (one full run), after the hover wait fix, with
no preselected key. They are not listed: they pass alone and normally pass in a
full run. The viewer drops a hover without any error when its surface is not under
the mouse or a button is held. A held button, an open popup or an application modal
dialog left behind reproduces the exact error in all four, so state left by an
earlier test in the same worker is the likely cause; which test is not established.
A full run on 2026-12-08 that checked after every test found no such state and the
four passed. The failure message now reports the state.

32 entries were removed on 2026-12-24, when the hosted full lane was brought back to
green: each was fixed in the application or, where the test described older behaviour
or an older owner package, in the test. Measured at the owner revisions the lane pins,
one process per file.

`test_floating_direct_lid.py`, `test_floating_panel_source.py` and seven of the eight
tests in `test_floating_waterline_admission.py` (15 entries) were removed from the suite
and from this list on 2026-12-24 by the owner's decision. They describe floating lid,
panel source and waterline admission settings (`direct_lid_profile`, `source_profile`,
`_clearance_for_settings`, ANYloads `ADMITTED_INTERVAL_KEY`) whose code was never
committed. The passing test of the incident wave's waterline is kept. Recover the others
with `git show 0e97b39:tests/<file>`.

The code was found on 2026-12-25 in the records of the sessions that wrote it in October
2026, and the 15 tests are back with it, unchanged. `test_floating_passivity.py` is back
too, with one line corrected: its "ordinary settings" case must also omit
`direct_lid_profile`, which was added after that test was written. None of them is a
known failure. The code needs ANYfeSolver `2a1016f` (`floating_waterline`) and
ANYloads `1fad22f` (`ADMITTED_INTERVAL_KEY`).

`test-scopes.md` names further intermittent tests; any of them failing also fails
the gate.
