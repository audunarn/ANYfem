# Test scopes

The default `python tools/test_anyfem.py` runs `quick`: manager contracts,
software Qt, pressure preparation/mapping/apply/undo, cancellation and stale
callbacks, plus tiny real geometry/mesh/solve/project-reopen routes and shell/solid
submodel dispatch. Its owned process-tree deadline is 600 seconds, excluding setup.
`full` is the required ANYfem application suite on Ubuntu/Python 3.14. Hosted, it runs as
12 shards (`--profile full --shard 3/12`), each with its own 1200 seconds, because one
job cannot finish it. `tools/full_shards.py` gives every `tests/**/test_*.py` module to
exactly one shard; `tools/full_shard_weights.json` only balances them. The `full_coverage`
job collects the whole of `tests/` unsharded in the same environment and fails unless all
12 shard jobs succeeded with the assigned modules, their tests are exactly that collection
with none collected twice, every one has a result and the real software Qt smoke passed.
Every skipped test, subtest or whole module must be listed in
`tests/full_lane_expected_skips.tsv` (`ID<TAB>reason`, both exact; a module's ID is its
path); any other skip fails the check, which prints the line to add. A deselected test,
or a module that shows no test, skip or import error, also fails it. All shard evidence
must come from the current run attempt: after a failure use "Re-run all jobs". A test that
passes only after another module has run can behave differently when sharded. Without
`--shard` the profile still runs the whole of `tests/` in one process.
A test module that cannot import is reported as an error and fails the run, but no
longer stops the other modules from running (`--continue-on-collection-errors`).
Unknown ordinary tests remain in full. Manager/UI acceptance filenames confer no
exemption. `unit` (`fast`), `integration`, `focused` and `qt` remain available.
`compatibility` has 300 seconds across each of the three OS lanes on Python 3.14;
its installed-wheel isolated build/mesh/solve/reopen smoke executes within the same owned test tree.

Unmatched expensive scientific/refinement campaigns live in `diagnostics/`,
outside default pytest collection. `qualification` explicitly selects them;
selection does not grant campaign execution authority. Scientific assertions,
tolerances, historical failures and unsupported holds are retained. The expensive
plate-capacity reserve assertion remains a diagnostic; routine capacity checks use
a tiny real beam and assert the manager's owner delegation, arguments and summary.
No scientifically duplicated test has been deleted. `testing-inventory.json`
records all 433 baseline module dispositions and split old/new node identities,
owners, purpose, trigger, budget and unproven owner-coverage gaps.

Schema `anyfem-manager-tiers-v2` records static paths, selected/excluded reasons,
classification and hashes before imports. `suite-collected.json` binds actual
selected pytest node identities; JUnit retains failures/errors/skips. `run.json`
records the exact command, effective interpreter/environment, process-wall time,
deadline and terminal state under `anyfem-manager-run-v2`. Inherited pytest filters
and plugin lists are removed and recorded. Timeout is failure 124 with partial logs;
owned Windows Jobs/POSIX process groups retire descendants before completion.
Existing evidence directories are refused.

Push/PR runs one Ubuntu/Python 3.14 quick lane including software Qt. Release/manual
runs full once (its 12 shards and their union check), all 3 compatibility lanes, small Windows/Ubuntu Qt checks on 3.14,
one focused Linux GPU smoke and the separate exact caller lane. Licensing,
distribution checks, dependency resolution and isolated installed-wheel checks
remain required. Publishing retains its separate distribution gates.

`caller` selects exactly the existing four positives, each in a fresh interpreter,
with Windows CPython 3.14.2/numpy 2.4.6/scipy 1.17.1 and required native planning
preflight. Their original bodies, cancellation/retirement checks and completion
validators are unchanged. The exact four-case union is independent of full.
A pass does not establish a shared-host or scientific qualification claim.

Tag publication calls the application and Qt release workflows once and waits for
both plus distribution build. Standalone manual release checks remain available;
manual publish validation does not publish. Every full shard must pass within
1200 seconds and their union check must pass, and all supported-platform gates must pass before release. No local check here
is attributed to that matrix.

Release Qt additionally requires the two explicit real contained parallel mesh
completion and cancellation positives. The runner sets
`ANYFEM_RUN_PARALLEL_MESH_TESTS=1` for Qt and validates both original nodes
executed without skips; viewer-owner campaigns remain outside this route.

The routine curved pressure test uses offset, independently triangulated source
panels on the three target facets. Its original angular-remesh body remains in
`diagnostics/test_orcawave_pressure_angular_remesh.py` with an unallocated
300-second ceiling. Exact force/moment assertions and projection limits remain
unchanged; no owner-coverage equivalence is claimed.

Shared floating fixtures live in the non-test `tests/floating_pipeline_helpers.py`;
ordinary manager consumers import that helper without importing the retained
campaign module. The neutral spline sample constructor has an AST-equality guard
against the unchanged frozen held diagnostic source. `diagnostics` is a package,
so its split module names cannot shadow ordinary `tests/` modules. Explicit
qualification still sees the shared tests helpers through the configured tests
path; default collection remains restricted to `tests/`.

Manual dispatch also accepts `scope: quick` on a source branch. Existing scopes
and the default `full` are preserved. Native pytest may count passing subtests without emitting separate child JUnit
rows. Receipts preserve that native output and bind a unique actual event ledger
to the complete original parent-node union and aggregate tests/skipped counters.
Emitted child rows must have matching identities/outcomes; skipped events require
a reasoned child row. Missing events, parent rows or inconsistent counters fail.
The unchanged e8a54bf quick evidence demonstrated 383 parent rows, 24 passing
subtest events and an aggregate tests count of 407; no child rows are invented.

## During development and before merge (local)

Quick tier, while working (unchanged `quick` profile; 429 tests, 3 min 21 s
measured on a 16-core Windows PC):

    python tools/test_anyfem.py --out <folder-that-does-not-exist-yet>

Whole `tests/` folder in parallel (offscreen), before merge. Needs `pytest-xdist` (3.8 used) and, in
PowerShell, from the repository root:

    $env:ANYFEM_RUN_QT_TESTS="1"; $env:ANYFEM_REQUIRE_SOLID_STACK="1"; $env:ANYMESHER_REQUIRE_NATIVE="1"; $env:QT_QPA_PLATFORM="offscreen"
    $env:ANYFEM_TEST_THREADS="1"
    python -m pytest tests -q -n 8 --dist loadfile --continue-on-collection-errors --junitxml=full.xml

Measured 2026-12-03 on a 16-core Windows PC with other test runs active:

| Tree and pins | Workers | Wall time | Peak private memory, process tree |
|---|---|---|---|
| 84fb5b0 plus the Qt test isolation (commit 7a9294a) | 8 | 17 min 01 s | 13.0 GB |
| 84fb5b0 plus an earlier version (commit 3c2fc62) | 8 | 16 min 52 s | 12.9 GB |
| 893f114 plus its first version | 8 | 16 min 35 s | 12.4 GB |
| 893f114 plus its first version | 4 | 39 min 40 s | 9.8 GB |

Keep `--dist loadfile`: module fixtures and the
tests within a file stay in one process. `--continue-on-collection-errors` keeps
a module that cannot import from stopping the run; it is still reported as an
error. This command is not the `full` profile and writes no manager receipt.
Opt-in tests stay skipped: real Tk (`ANYFEM_RUN_GUI_TESTS`), real parallel
meshing (`ANYFEM_RUN_PARALLEL_MESH_TESTS`), WebGPU (`ANYFEM_TEST_WEBGPU`) and
the other explicitly gated cases. The hardware and release lanes are separate.

Offscreen Qt has no OpenGL context: GPU-backed cases skip or fail (one orbit
case in `test_qt_camera_responsiveness.py` fails).
The parallel command is not equivalent to a serial run. These cases are
intermittent. Each has failed in a parallel run, and a single failure is not
evidence of a regression; rerun alone, more than once, before attributing it to
a change:

- `test_qt_pressure_highlight_scope.py::test_hover_only_previews_visible_group_yellow_before_and_after_pressure` (all four; hover dropped with no preselection, see `KNOWN_FAILURES.md`)
- `test_qt_pressure_scope_acceptance.py::test_hover_preview_matches_the_whole_collapsed_plate_scope`
- `test_native_meshing_cache_reuse.py::test_serial_and_concurrent_component_meshing_publish_identical_meshes` (bounded wait)
- `test_qt_geometry_cleaner.py::test_changed_document_discards_background_result` (also fails when run alone, with or without the isolation)
- `test_drawing_thickness_side.py::test_command_line_takes_representation_and_repeatable_side_overrides` (Windows access denied on rename)

The native Windows Qt platform has not been measured with this command.

Whenever PySide6 can be imported, `tests/conftest.py` gives every test empty
settings files instead of the user's ANYfem registry keys, and destroys the main
windows the test created. A window from a module-scoped fixture is kept and may
keep the settings object it was built with. Subprocesses started by a test are
not covered.
