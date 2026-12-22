"""Acceptance coverage for immutable queued numerical jobs."""

from __future__ import annotations

from threading import Event
from types import SimpleNamespace
import pytest

from anyfem.document import DocumentSession
from anyfem.jobs import JobManager
from anyfem.model.project import Project
from anyfem.model.records import AnalysisDefinition, JobStatus


@pytest.mark.parametrize("legacy_token", [False, True])
@pytest.mark.parametrize("layout", ["single", "batch", "committed"])
@pytest.mark.parametrize("recovery_stage", ["local", "global", "patch"])
def test_cancellation_during_requested_stress_recovery_discards_result(monkeypatch, legacy_token, layout, recovery_stage):
    from anyfem.application.workflow import _execute_analysis_job
    import anyfem.solve.run as solve_run
    if legacy_token:
        import anyfesolver
        monkeypatch.delattr(anyfesolver, "CancellationToken")
    monkeypatch.setattr(solve_run, "preflight", lambda *args, **kwargs: SimpleNamespace(errors=(), warnings=()))
    project = Project("cancel requested recovery")
    manager = JobManager(project)
    started, release = Event(), Event()
    def recover(**kwargs):
        if recovery_stage=="global" and not kwargs.get("return_global"):
            return SimpleNamespace()
        if recovery_stage=="patch" and not kwargs.get("patch_config"):
            return SimpleNamespace()
        started.set()
        assert release.wait(5.0)
    solution = SimpleNamespace(stresses=recover)
    if layout=="batch":
        from anyfem.post.results import LinearBatchSolution
        solution = LinearBatchSolution(built=SimpleNamespace(),
            shapes=[solution, SimpleNamespace(stresses=lambda: pytest.fail("cancelled batch recovered another case"))],
            case_names=("dead", "live"))
    elif layout=="committed":
        from anyfem.post.results import NonlinearSolution
        first=solution
        solution=NonlinearSolution(displacements=(),built=SimpleNamespace())
        solution._increment_views=[first,SimpleNamespace(stresses=lambda:pytest.fail("cancelled path recovered another increment"))]
    record = manager.submit(AnalysisDefinition("Stress recovery"), DocumentSession(project).snapshot(),
        _execute_analysis_job, kwargs={"solver_function": lambda **kwargs: solution,
            "analysis_name": "Linear static", "options": {"built": SimpleNamespace()},
            "requested_stress": True, "requested_global_stress": recovery_stage=="global",
            "requested_patch_stress": recovery_stage=="patch"})
    assert started.wait(5.0)
    try:
        assert manager.cancel(record.id)
        assert record.status == JobStatus.CANCELLING
    finally:
        release.set()
    assert manager.wait(record.id, timeout=5.0).status == JobStatus.CANCELLED
    assert not any(event.kind == "completed" for event in manager.poll())


def test_jobs_queue_fifo_keep_both_results_and_stale_only_the_old_revision():
    project = Project("queued jobs")
    session = DocumentSession(project)
    manager = JobManager(project)
    analysis = AnalysisDefinition("Static")
    first_started = Event()
    release_first = Event()

    def solve(*, project, progress, cancellation_token, label):
        progress(f"running {label}")
        if label == "first":
            first_started.set()
            assert release_first.wait(5.0)
        return label, len(project.geometry.vertices)

    first = manager.submit(
        analysis,
        session.snapshot(),
        solve,
        kwargs={"label": "first"},
    )
    assert first_started.wait(5.0)

    # Editing stays enabled while the first immutable snapshot is running.
    with session.transaction("add point"):
        project.geometry.add_point(1.0, 2.0, 3.0)
    second = manager.submit(
        analysis,
        session.snapshot(),
        solve,
        kwargs={"label": "second"},
    )

    assert manager.active_job_id == first.id
    assert manager.queued == (second.id,)
    assert first.status == JobStatus.RUNNING
    assert second.status == JobStatus.QUEUED

    release_first.set()
    assert manager.wait(first.id, timeout=5.0).status == JobStatus.COMPLETED
    assert manager.wait(second.id, timeout=5.0).status == JobStatus.COMPLETED
    assert manager.result(first.id) == ("first", 0)
    assert manager.result(second.id) == ("second", 1)
    assert tuple(project.jobs) == (first.id, second.id)

    current_model_hash = session.revision.model_hash
    analysis_hash = second.analysis_hash
    assert first.stale_against(
        model_hash=current_model_hash,
        mesh_hash="",
        analysis_hash=analysis_hash,
    )
    assert not second.stale_against(
        model_hash=current_model_hash,
        mesh_hash="",
        analysis_hash=analysis_hash,
    )


def test_active_and_queued_jobs_are_cancelled_without_losing_history():
    project = Project("cancel jobs")
    session = DocumentSession(project)
    manager = JobManager(project)
    analysis = AnalysisDefinition("Static")
    started = Event()
    pause = Event()

    def cooperative_solve(*, project, progress, cancellation_token):
        del project
        progress("waiting at a cancellation-safe point")
        started.set()
        while not cancellation_token.is_cancelled:
            pause.wait(0.01)
        cancellation_token.raise_if_cancelled("acceptance test")

    active = manager.submit(analysis, session.snapshot(), cooperative_solve)
    assert started.wait(5.0)
    queued = manager.submit(analysis, session.snapshot(), cooperative_solve)

    assert manager.cancel(queued.id)
    assert manager.wait(queued.id, timeout=5.0).status == JobStatus.CANCELLED
    assert manager.cancel(active.id)
    assert active.status == JobStatus.CANCELLING
    assert manager.wait(active.id, timeout=5.0).status == JobStatus.CANCELLED

    assert tuple(project.jobs) == (active.id, queued.id)
    assert active.diagnostics
    assert not queued.diagnostics
    cancelled_ids = {
        event.job_id for event in manager.poll() if event.kind == "cancelled"
    }
    assert cancelled_ids == {active.id, queued.id}


def test_analysis_label_and_uuid_do_not_change_solver_affecting_hash():
    project = Project("analysis labels")
    session = DocumentSession(project)
    manager = JobManager(project)

    def solve(*, project, progress, cancellation_token):
        del project, progress, cancellation_token
        return "ok"

    first = manager.submit(
        AnalysisDefinition("Engineer label A", settings={"solver": "auto"}),
        session.snapshot(),
        solve,
    )
    assert manager.wait(first.id, timeout=5.0).status == JobStatus.COMPLETED
    second = manager.submit(
        AnalysisDefinition("Engineer label B", settings={"solver": "auto"}),
        session.snapshot(),
        solve,
    )
    assert manager.wait(second.id, timeout=5.0).status == JobStatus.COMPLETED
    assert first.analysis_hash == second.analysis_hash


def test_only_selected_loading_changes_the_analysis_hash():
    project = Project("selected loading hash")
    selected = project.load_case("selected")
    unused = project.load_case("unused")
    analysis = AnalysisDefinition(
        "Static", target_kind="load_case", target_id="selected"
    )
    session = DocumentSession(project)
    manager = JobManager(project)

    def solve(*, project, progress, cancellation_token):
        del project, progress, cancellation_token
        return "ok"

    first = manager.submit(analysis, session.snapshot(), solve)
    assert manager.wait(first.id, timeout=5.0).status == JobStatus.COMPLETED
    baseline_model = session.revision.model_hash

    with session.transaction("edit unused loading"):
        unused.set_acceleration(0.0, 0.0, -9.81)
    second = manager.submit(analysis, session.snapshot(), solve)
    assert manager.wait(second.id, timeout=5.0).status == JobStatus.COMPLETED
    assert session.revision.model_hash == baseline_model
    assert second.analysis_hash == first.analysis_hash

    with session.transaction("edit selected loading"):
        selected.set_acceleration(0.0, 0.0, -9.81)
    third = manager.submit(analysis, session.snapshot(), solve)
    assert manager.wait(third.id, timeout=5.0).status == JobStatus.COMPLETED
    assert session.revision.model_hash == baseline_model
    assert third.analysis_hash != first.analysis_hash


def test_discard_releases_a_finished_job_and_keeps_an_active_or_queued_one():
    session = DocumentSession(Project("discard"))
    manager = JobManager()
    started, release = Event(), Event()

    def solve(*, project, progress, cancellation_token):
        started.set()
        assert release.wait(5.0)
        return "result"

    first, second = (manager.submit(AnalysisDefinition("Static"), session.snapshot(), solve) for _ in range(2))
    assert started.wait(5.0)
    assert not manager.discard(first.id) and not manager.discard(second.id) and not manager.discard("unknown")
    release.set()
    manager.wait(first.id, timeout=5.0)
    manager.wait(second.id, timeout=5.0)
    assert manager.result(second.id) == "result"
    assert manager.discard(first.id) and not manager.discard(first.id)
    with pytest.raises(KeyError):
        manager.result(first.id)
    with pytest.raises(KeyError):
        manager.log(first.id)
    assert manager.result(second.id) == "result" and manager.log(second.id)


def test_discard_also_drops_the_queued_events_of_the_job():
    import gc
    import weakref

    class Result:
        pass

    session = DocumentSession(Project("discard"))
    manager = JobManager()

    def solve(*, project, progress, cancellation_token):
        progress("half way")
        return Result()

    first, second = (manager.submit(AnalysisDefinition("Static"), session.snapshot(), solve) for _ in range(2))
    manager.wait(first.id, timeout=5.0)
    manager.wait(second.id, timeout=5.0)
    held = weakref.ref(manager.result(first.id))
    assert manager.discard(first.id)
    gc.collect()
    assert held() is None
    events = manager.poll()
    assert {event.job_id for event in events} == {second.id}
    assert [event.kind for event in events if event.kind not in ("queued", "started")] == ["progress", "completed"]
