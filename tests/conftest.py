"""Shared test configuration.

Tk objects must be finalized on the main thread.  A destroyed window leaves
``tkinter.Variable`` instances alive until the garbage collector gets to them,
and if that happens to be during an allocation inside the solver's worker
thread, ``Variable.__del__`` calls into Tcl from the wrong thread:

    RuntimeError: main thread is not in main loop

which leaves the Tcl interpreter wedged, so subsequent solves never report
back.  Collecting on the main thread after every test keeps those finalizers
where they belong.  Do not remove this.
"""

from __future__ import annotations

import gc
import inspect
import importlib
import importlib.util
import os
from pathlib import Path
from uuid import uuid4

import pytest

import _qt_isolation

# Running locally, use the neighbouring ANYloads checkout when it is not
# installed, as the launcher does; an installed or hosted copy still wins.
if importlib.util.find_spec("anyloads") is None:
    _loads_source = Path(__file__).resolve().parents[2] / "ANYloads" / "src"
    if _loads_source.is_dir():
        import sys

        sys.path.insert(0, str(_loads_source))


_RUN_GUI_TESTS = os.environ.get("ANYFEM_RUN_GUI_TESTS", "").casefold() in {
    "1",
    "true",
    "yes",
}


# Not tied to ANYFEM_RUN_QT_TESTS: some tests build real windows without it, and
# closing one writes the layout to the settings store.
if importlib.util.find_spec("PySide6") is not None:
    try:
        _qt_isolation.install_settings_isolation()
    except ImportError:
        pass  # Qt libraries missing: no test can build a window either.


@pytest.fixture(autouse=True)
def _no_steps_of_other_runs(tmp_path_factory):
    """Intersection steps are kept in the user's cache folder: tests neither read nor write that."""
    with pytest.MonkeyPatch.context() as own:                # not the fixture, which a test may undo
        own.setenv("ANYFEM_CACHE_DIR", str(tmp_path_factory.getbasetemp() / "cache" / uuid4().hex))
        yield


def pytest_unconfigure(config):
    _qt_isolation.remove_settings_directory()


def pytest_configure(config):
    if getattr(config.option, "basetemp", None) is None:
        config.option.basetemp = str(
            Path(__file__).resolve().parents[1]
            / f".pytest_tmp_{uuid4().hex}"
        )
    config.addinivalue_line(
        "markers",
        "gui: opt-in test that creates a real Tk desktop window",
    )
    config.addinivalue_line(
        "markers", "native_v2: requires the real public ANYmesher native-v2 options API"
    )


@pytest.fixture(scope="session")
def mesher_native_v2_capability():
    """Never interpret a present-but-broken module as legacy capability absence."""
    name = "anymesher.native_v2"
    if importlib.util.find_spec(name) is None:
        available = False
    else:
        module = importlib.import_module(name)  # Broken imports must fail.
        options = getattr(module, "NativeMeshingOptions")
        assert callable(options), "native-v2 options API is present but unusable"
        available = True
    expected = os.environ.get("ANYFEM_EXPECT_NATIVE_V2")
    if expected not in {None, "0", "1"}:
        pytest.fail("ANYFEM_EXPECT_NATIVE_V2 must be 0 (legacy) or 1 (Alpha)")
    if expected is not None and available != (expected == "1"):
        pytest.fail(f"expected native-v2 capability {expected}, found {int(available)}")
    return available


@pytest.fixture(autouse=True)
def _require_marked_native_v2(request):
    if request.node.get_closest_marker("native_v2") is not None:
        if not request.getfixturevalue("mesher_native_v2_capability"):
            pytest.skip("explicit native_v2 test: API absent in legacy mesher lane")


@pytest.fixture(scope="session", autouse=True)
def _enforce_requested_mesher_lane(request):
    # Installed runners must enforce the lane even when selecting only tests
    # outside the GUI-controls module or deselecting every Alpha-marked node.
    if "ANYFEM_EXPECT_NATIVE_V2" in os.environ:
        request.getfixturevalue("mesher_native_v2_capability")


def pytest_collection_modifyitems(items):
    """Keep real Tk sessions out of ordinary regression runs.

    A number of older tests use shared ``root`` fixtures; a few construct a
    root inside the test body.  Detect both without skipping headless tests in
    the same module.
    """

    if _RUN_GUI_TESTS:
        return
    skip = pytest.mark.skip(
        reason="real Tk GUI test is opt-in; set ANYFEM_RUN_GUI_TESTS=1"
    )
    for item in items:
        try:
            source = inspect.getsource(item.obj)
        except (OSError, TypeError):
            source = ""
        real_tk = any(name.endswith("root") for name in item.fixturenames) or any(
            token in source for token in ("tk.Tk(", "tkinter.Tk(")
        )
        if real_tk:
            item.add_marker("gui")
            item.add_marker(skip)


# A developer test run must leave the workstation usable.  Numerical kernels
# and BLAS libraries otherwise each assume they own every logical CPU, and a
# mixed UI/solver suite can oversubscribe the machine badly enough to freeze
# mouse/desktop updates.  Explicit performance qualification opts into its own
# resource policy; ordinary functional tests use one numerical worker.
_TEST_THREADS = os.environ.get("ANYFEM_TEST_THREADS", "1")
# For the same reason a slow model in a parallel test run does not start planner threads beside the ordinary planner; the tests
# of the thread route select their mode themselves.  An explicit setting wins.
os.environ.setdefault("ANYFEM_THREAD_ROUTE", "0")
for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    # Deliberately override inherited machine-wide settings.  A workstation
    # configured with (for example) OPENBLAS_NUM_THREADS=32 must still get the
    # safe test default.  Developers can opt into more test workers through
    # the single, explicit ANYFEM_TEST_THREADS switch.
    os.environ[_name] = _TEST_THREADS


@pytest.fixture(scope="session", autouse=True)
def _bound_native_thread_pools():
    """Bound already-loaded BLAS runtimes as well as future imports."""

    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        yield
        return
    with threadpool_limits(limits=max(1, int(_TEST_THREADS))):
        yield


@pytest.fixture(autouse=True)
def _collect_tk_objects_on_the_main_thread():
    yield
    gc.collect()


@pytest.fixture(autouse=True)
def _no_calculation_ahead():
    """The window calculates intersections while nothing happens: a test that wants that starts the timer itself."""
    if os.environ.get("ANYFEM_RUN_QT_TESTS") != "1":
        yield
        return
    from anyfem.ui.qt.intersection_view import InternalIntersections
    with pytest.MonkeyPatch.context() as own:
        own.setattr(InternalIntersections, "WATCH_MS", 0)
        yield


@pytest.fixture(autouse=True)
def _isolate_qt_state(monkeypatch):
    """Defined after the collector so windows are destroyed before it runs.

    Requesting ``monkeypatch`` keeps a test's patches (recovery and settings
    locations) in force while its leftover windows are closed.
    """
    _qt_isolation.new_settings_store()
    # Windows owned by a wider-scoped fixture already exist here and are kept.
    existing = _qt_isolation.main_windows()
    yield
    _qt_isolation.release_modifiers()
    _qt_isolation.destroy_windows(
        [window for window in _qt_isolation.main_windows() if window not in existing]
    )


@pytest.fixture(scope="session", autouse=True)
def _ci_smoke_bundle_opt_in():
    """CI job T1 runs the route tests against a bundle built with an unpinned interpreter; only this test-side switch accepts it."""
    if os.environ.get("ANYFEM_TEST_ALLOW_CI_SMOKE_BUNDLE") == "1":
        from anyfem import thread_route
        thread_route.allow_ci_smoke_bundle(True)
    yield
