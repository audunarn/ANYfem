"""Shell-axes child jobs start with ANYfeSolver's light package import (item 2, 2026-12-01).

The light import loads only the solver's audited shell-axes modules and refuses
every other solver module with the typed LightImportRefusal (a BaseException;
fail closed); a refused child's shells are recovered serially by the fan-out.
"""

from __future__ import annotations

import pytest

import light_child_helpers as helpers
from anyfem import job_process
from anyfem.job_process import WorkerProcessError, run_in_worker_process


def _run(function, **options):
    return run_in_worker_process(
        function=function, kwargs={}, snapshot=None, project_override={}, progress=lambda value: None,
        token=None, **options,
    )


def test_opt_in_matches_the_pinned_solver():
    from anyfesolver import _light_import

    assert job_process.SOLVER_LIGHT_IMPORT_ENV == _light_import.LIGHT_IMPORT_ENV
    assert job_process.SOLVER_LIGHT_IMPORT_VALUE == _light_import.LIGHT_IMPORT_VALUE


class _Text(str):
    pass


@pytest.mark.parametrize("value", ["light", "LIGHT-AXES", "axes-child-v1", "", 1, _Text("light-axes")])
def test_unknown_solver_import_is_refused_before_any_worker(value, monkeypatch):
    def no_spawn(*_args, **_kwargs):
        raise AssertionError("a worker was started")

    monkeypatch.setattr(job_process.multiprocessing, "get_context", no_spawn)
    with pytest.raises(ValueError, match="solver_import"):
        _run(helpers.import_report, solver_import=value)


def test_default_worker_imports_the_whole_solver():
    report = _run(helpers.import_report)
    assert report["light"] is False and report["env"] is None
    assert report["modules"] > 200


@pytest.mark.parametrize("containment", [False, True])
def test_light_worker_imports_only_the_audited_solver_modules(containment):
    options = {"containment": True, "terminate_on_cancel": True} if containment else {}
    report = _run(helpers.import_report, solver_import="light-axes", **options)
    assert report["light"] is True and report["env"] == job_process.SOLVER_LIGHT_IMPORT_VALUE
    assert report["modules"] < 60


def test_light_worker_job_without_its_own_token_refuses():
    """anyfem.jobs falls back to a local token on ImportError; the solver's
    refusal is a BaseException, so a light worker that would take that
    fallback stops with the typed refusal instead."""

    with pytest.raises(WorkerProcessError) as info:
        _run(helpers.child_without_token, solver_import="light-axes")
    assert info.value.remote_type == "LightImportRefusal"


def test_light_worker_refuses_an_unaudited_module_with_a_typed_error():
    with pytest.raises(WorkerProcessError) as info:
        _run(helpers.import_unaudited, solver_import="light-axes")
    assert info.value.remote_type == "LightImportRefusal"
    assert "LIGHT_IMPORT_MODULE_NOT_AUDITED" in str(info.value)
    assert _run(helpers.import_unaudited) == "imported"  # the default worker imports it


def test_contained_worker_names_a_refusal_while_loading_the_job():
    """Codex r4 of 2026-12-01: the job spec is unpickled before the contained
    startup handshake; a refusal there was reported as ContainmentUnavailable."""

    from anyfesolver.prepared_static import prepare_static_evaluator

    with pytest.raises(WorkerProcessError) as info:
        _run(prepare_static_evaluator, solver_import="light-axes", containment=True, terminate_on_cancel=True)
    assert info.value.remote_type == "LightImportRefusal"
    assert "anyfesolver.prepared_static" in str(info.value)


def test_startup_refusal_frame_is_bounded():
    """Codex r5 of 2026-12-01: the type field of the startup refusal is capped too."""

    with pytest.raises(WorkerProcessError) as info:
        _run(helpers.UnloadableJob(), containment=True, terminate_on_cancel=True)
    assert info.value.remote_type == "X" * 200
    assert "refused while loading" in str(info.value)


def test_axes_children_ask_for_the_light_import(monkeypatch):
    from anyfem.post import shell_axes_parallel

    seen = []

    def capture(**kwargs):
        seen.append(kwargs)
        return []

    monkeypatch.setattr(job_process, "run_in_worker_process", capture)
    fan = shell_axes_parallel.ShellAxesFanOut.__new__(shell_axes_parallel.ShellAxesFanOut)
    fan._stop = shell_axes_parallel._StopToken(None)
    fan._results, fan._errors = [None], [None]
    shell_axes_parallel.ShellAxesFanOut._run_child(fan, 0, b"payload", [])
    assert fan._errors == [None], fan._errors
    assert seen and seen[0]["solver_import"] == "light-axes"
    assert seen[0]["containment"] is True


def test_queued_refusal_wins_when_job_assignment_fails(monkeypatch):
    """Codex r8 of 2026-12-01: a worker that refuses and exits before the parent
    assigns it to the job object (or whose assignment fails) must still report its typed refusal, not
    ContainmentUnavailable from the failed assignment."""

    import time

    if job_process.os.name != "nt":
        pytest.skip("job-object assignment is Windows-only")

    def late_assign(job, pid):
        time.sleep(8.0)  # the child has queued its refusal by now (it may still be winding down)
        raise OSError(5, "Access is denied (the worker already exited)")

    monkeypatch.setattr(job_process, "_assign_process_to_job", late_assign)
    with pytest.raises(WorkerProcessError) as info:
        _run(helpers.UnloadableJob(), containment=True, terminate_on_cancel=True)
    assert info.value.remote_type == "X" * 200, info.value.remote_type
