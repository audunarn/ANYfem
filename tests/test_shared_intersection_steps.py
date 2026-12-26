"""Helper processes for the first intersection calculation: the plan is the same, and none of them stays behind."""
import threading
import time
from dataclasses import replace

import anygeometry
import pytest
from anygeometry import IntersectionReuse
from anygeometry.plan_adoption import encode_intersection_plan

from anyfem import job_process, shared_steps
from anyfem.job_process import run_in_worker_process
from anyfem.mesh_jobs import _cancellation_token
from anyfem.plan_handover import PlanHandover, PlanShelf
from anyfem.presentation.intersections import geometry_intersections

from test_intersection_plan_reuse import add_plate, lines, project, stopped, view  # noqa: F401
from test_job_process_containment import _pid_alive

TEAM = shared_steps._Team
pytestmark = pytest.mark.skipif(not hasattr(anygeometry, "share_intersection_steps"), reason="needs a newer ANYgeometry")


def grid(count=4):
    """Plates across each other and beams through them."""
    model = anygeometry.GeometryModel()
    for at in range(count):
        for a, b in ((0, 1), (1, 2), (2, 0)):
            corner = [0., 0., 0.]
            corner[3 - a - b] = at + .5
            ring = []
            for u, v in ((0, 0), (count, 0), (count, count), (0, count)):
                point = list(corner)
                point[a], point[b] = float(u), float(v)
                ring.append(tuple(point))
            model.add_plate(model.add_points(ring))
        model.add_member([model.add_line(*model.add_points(((at + .25, .2, -1.), (at + .25, .3, count + 1.))))])
    return model


def operands(model):
    return [model.handle(kind, item) for kind, found in (("face", model.faces), ("member", model.members)) for item in sorted(found)]


def planned(model, store=None, **policy):
    policy = anygeometry.IntersectionBatchPolicy(anygeometry.ConnectionIntent.CONNECT, **policy)
    return encode_intersection_plan(anygeometry.plan_intersections(model, operands(model), policy=policy, reuse=store), job_id="test")


def filled(model, store, **policy):
    policy = anygeometry.IntersectionBatchPolicy(anygeometry.ConnectionIntent.CONNECT, **policy)
    return shared_steps.calculate_steps(model, operands(model), policy, store)


@pytest.fixture
def helped(monkeypatch):
    """This process may start two helpers for anything; gives the teams."""
    teams = []
    monkeypatch.setattr(job_process, "_CONTAINED_WORKER", True)
    monkeypatch.setattr(shared_steps, "WORTH_SECONDS", 0.)
    monkeypatch.setattr(shared_steps, "HELPERS", 2)
    monkeypatch.setattr(shared_steps.os, "cpu_count", lambda: 16)
    monkeypatch.setattr(shared_steps, "_Team", lambda *args: teams.append(TEAM(*args)) or teams[-1])
    yield teams
    for team in teams:
        assert not any(process.is_alive() for process in team._helpers.values())
        assert team._listener is None or not team._listener.is_alive()


def slowly(monkeypatch):
    """This process waits for the first steps that a helper takes, and takes its time, so that the helpers get their share."""
    merge, answer, taken = TEAM._merge, TEAM._answer, threading.Event()

    def answered(team, connection, question):
        found = answer(team, connection, question)
        if question[0] == "keys" and found:
            taken.set()
        return found

    def merged(team):
        assert taken.wait(60)
        time.sleep(.02)
        merge(team)
    monkeypatch.setattr(TEAM, "_answer", answered)
    monkeypatch.setattr(TEAM, "_merge", merged)


def received(monkeypatch):
    """The steps that came from helpers."""
    found, merge = [], IntersectionReuse.merge
    monkeypatch.setattr(IntersectionReuse, "merge",
                        lambda store, data: (found.append(len(IntersectionReuse.from_bytes(data))), merge(store, data))[1])
    return found


def test_the_plan_is_that_of_one_process(helped, monkeypatch):
    slowly(monkeypatch); came = received(monkeypatch)
    model, alone, store = grid(), IntersectionReuse(), IntersectionReuse()
    expected = planned(model, alone)
    count = filled(model, store)
    assert planned(model, store) == expected
    assert sum(came) > 5 and count >= sum(came)
    assert dict(store._entries) == dict(alone._entries)
    report = store.report
    assert report.axis_face.calculated == report.arrangement.calculated == 0


@pytest.mark.parametrize("moment", ["work", "keys", "done"])
def test_a_helper_that_ends_costs_only_time(helped, monkeypatch, moment):
    slowly(monkeypatch); answer, killed = TEAM._answer, []
    serve = TEAM._serve

    def kill(team, connection):
        if not killed:
            killed.append(team._helpers[connection])
            killed[0].kill()
            killed[0].join()

    def answered(team, connection, question):
        if question[0] == moment:
            kill(team, connection)
        return answer(team, connection, question)
    monkeypatch.setattr(TEAM, "_answer", answered)
    if moment == "work":
        monkeypatch.setattr(TEAM, "_serve",
                            lambda team, work, helpers: (kill(team, next(iter(helpers))), serve(team, work, helpers)))
    model, store = grid(), IntersectionReuse()
    filled(model, store)
    assert killed and planned(model, store) == planned(model)


def fails(_connection):
    raise ValueError("a helper that cannot do anything")


def is_silent(_connection):
    time.sleep(600)


def does_not_read(connection):
    connection.send(("work", 0, None))
    time.sleep(600)


def keeps_its_steps(connection):
    connection.send(("work", 0, None))
    connection.recv()
    connection.send(("keys", 0, None))
    connection.recv()
    time.sleep(600)


@pytest.mark.parametrize("helper", [fails, is_silent, does_not_read, keeps_its_steps])
def test_a_helper_that_hangs_holds_nothing_up(helped, monkeypatch, helper):
    monkeypatch.setattr(shared_steps, "_help", helper); monkeypatch.setattr(shared_steps, "PATIENCE", .5)
    if helper is keeps_its_steps:
        slowly(monkeypatch)
    model, store = grid(), IntersectionReuse()
    begin = time.monotonic(); filled(model, store)
    assert time.monotonic() - begin < 60 and planned(model, store) == planned(model)


def test_a_calculation_that_waits_for_a_helper_can_be_cancelled(helped, monkeypatch):
    monkeypatch.setattr(shared_steps, "_help", keeps_its_steps); slowly(monkeypatch); waiting = []

    def cancelled():
        team = helped[0] if helped else None
        if team and team._stage == 0 and not team._left and team._owing:
            waiting.append(1)
        return len(waiting) > 3
    begin = time.monotonic(); filled(grid(), IntersectionReuse(), cancellation_check=cancelled)
    assert waiting and time.monotonic() - begin < 60                    # PATIENCE is two minutes


def test_helpers_that_are_ended_while_they_start_leave_no_thread(helped, monkeypatch):
    start = TEAM._start

    def started(team, count):
        start(team, count)
        for process in team._helpers.values():
            process.kill()
    monkeypatch.setattr(TEAM, "_start", started)
    model, store = grid(2), IntersectionReuse()
    filled(model, store)
    assert planned(model, store) == planned(model)                      # the fixture looks at the threads


def test_no_process_can_be_started(helped, monkeypatch):
    def refused(*_args, **_options):
        raise OSError("no more processes")
    monkeypatch.setattr("multiprocessing.context.SpawnProcess.start", refused)
    model, store = grid(2), IntersectionReuse()
    assert filled(model, store) == 0 and planned(model, store) == planned(model)


def test_a_cancelled_calculation_ends_its_helpers(helped, monkeypatch):
    slowly(monkeypatch); asked = []
    answer = TEAM._answer
    monkeypatch.setattr(TEAM, "_answer", lambda *args: asked.append(1) or answer(*args))
    model, store = grid(), IntersectionReuse()
    filled(model, store, cancellation_check=lambda: bool(asked))
    assert asked and helped[0].started                                  # the fixture looks at the processes
    with pytest.raises(anygeometry.GeometryError, match="cancelled"):
        planned(model, store, cancellation_check=lambda: True)


def test_a_refused_model_is_refused_as_always(helped):
    model = grid(2)
    model.add_plate(model.add_points(((.1, .1, .5), (.4, .1, .5), (.4, .4, .5), (.1, .4, .5))))
    with pytest.raises(anygeometry.GeometryError) as alone:
        planned(model)
    store = IntersectionReuse()
    filled(model, store)
    with pytest.raises(anygeometry.GeometryError) as after:
        planned(model, store)
    assert str(after.value) == str(alone.value) and len(store) > 5


def test_how_many_helpers(monkeypatch):
    monkeypatch.setattr(shared_steps.os, "cpu_count", lambda: 16)
    assert [shared_steps.helpers_for({b"": seconds}) for seconds in (0., 4.9, 5., 999.)] == [0, 0, 3, 3]
    assert shared_steps.helpers_for({}) == 0
    for cores, most in ((None, 0), (2, 0), (4, 0), (8, 1), (12, 2), (64, 3)):
        monkeypatch.setattr(shared_steps.os, "cpu_count", lambda: cores)
        assert shared_steps.helpers_for({b"": 100.}) == most


def test_only_a_worker_that_owns_its_processes_starts_helpers(helped, monkeypatch):
    monkeypatch.setattr(job_process, "_CONTAINED_WORKER", False)
    assert filled(grid(2), IntersectionReuse()) == 0 and not helped


def test_helpers_are_for_calculations_without_finished_steps(helped, project, monkeypatch):
    shelf = PlanShelf(); expected = lines(geometry_intersections(project)); assert len(helped) == 1; helped.clear()
    found, outcome = view(project, shelf); assert found == expected and outcome == "calculated" and len(helped) == 1
    add_plate(project); view(project, shelf); assert len(helped) == 1                   # an edit
    view(project, PlanShelf()); assert len(helped) == 1                                 # opened again: the kept file
    request = replace(PlanShelf().request(project), kept=()); monkeypatch.setattr("anyfem.plan_handover.INTERIM_SECONDS", 0.)
    steps = stopped(project, request, 2)[-1]
    shelf = PlanShelf(); shelf.request(project); shelf._given.append(steps.working_id); shelf.interim(steps)
    teams = len(helped); request = replace(shelf.request(project), kept=()); assert not request.finished
    handover = PlanHandover(request); geometry_intersections(project, handover); assert len(helped) == teams + 1


def files(request):
    """The project's own file with finished steps, and the one with unfinished steps."""
    from pathlib import Path
    from anyfem.plan_handover import _part
    return Path(request.kept[0]), Path(_part(request.kept[0]))


def opened(request):
    """A job that starts from this request, and whether helpers may be of use to it."""
    handover = PlanHandover(request, send=lambda _packet: None); handover._kept_at = -1e6
    return handover, handover._open()


def test_unfinished_steps_have_a_file_of_their_own_until_a_calculation_finishes(project, monkeypatch):
    monkeypatch.setattr("anyfem.plan_handover.INTERIM_SECONDS", 0.); monkeypatch.setattr("anyfem.plan_handover.KEEP_SECONDS", 0.)
    request = PlanShelf().request(project); finished, part = files(request)
    stopped(project, request, 2); assert part.exists() and not finished.exists()
    handover, helped = opened(request); assert helped and len(handover._store)                 # used, and known as unfinished
    assert "steps reused" in view(project, PlanShelf())[1] and finished.exists() and not part.exists()
    assert opened(request)[1] is False


def test_steps_that_were_finished_stay_so(project):
    from anyfem.plan_handover import PlanPacket
    shelf = PlanShelf(); older = shelf.request(project); view(project, shelf); request = shelf.request(project); assert request.finished
    for steps in (request.steps, request.steps + b"more"):              # an older calculation reports late
        shelf.interim(PlanPacket(older.working_id, None, None, steps))
        assert shelf.request(project).finished and shelf.request(project).steps == steps


def test_all_steps_were_known_from_an_unfinished_file(project):
    shelf = PlanShelf(); view(project, shelf); finished, part = files(shelf.request(project)); finished.rename(part)
    view(project, PlanShelf()); assert finished.exists() and not part.exists()


@pytest.mark.parametrize("damaged", [False, True])
def test_a_calculation_that_writes_late_replaces_no_finished_file(project, damaged):
    shelf = PlanShelf(); request = shelf.request(project); older, helped = opened(request); assert helped
    view(project, shelf); steps = shelf.request(project).steps; finished, part = files(request)
    older._interim(steps); assert finished.read_bytes() == steps == part.read_bytes()         # in any order
    assert opened(request)[1] is False
    if damaged:                                                         # then the unfinished ones are what is left
        finished.write_bytes(b"damaged"); handover, helped = opened(request); assert helped and len(handover._store)
    later, _ = opened(replace(shelf.request(project))); later._interim(b"all and more")
    assert finished.read_bytes() == b"all and more"                     # it adds to the finished ones


def test_both_files_go_after_a_failed_proof(project):
    shelf = PlanShelf(); view(project, shelf); request = shelf.request(project); finished, part = files(request)
    part.write_bytes(finished.read_bytes()); PlanHandover(request).forget(); assert not finished.exists() and not part.exists()


def test_a_full_folder_drops_unfinished_files_too(tmp_path, monkeypatch):
    from anyfem import plan_handover
    monkeypatch.setattr(plan_handover, "FOLDER_LIMIT", 25); monkeypatch.setattr(plan_handover, "FREE_SPACE", 0)
    old, new = tmp_path / ("a" * 32 + ".part"), tmp_path / ("b" * 32 + ".part")
    old.write_bytes(b"x" * 20); plan_handover._keep(b"y" * 20, new); assert new.exists() and not old.exists()
    finished = new.with_suffix(".steps"); finished.write_bytes(b"z" * 20); new.unlink()
    plan_handover._keep(b"y" * 20, new, [finished]); assert finished.exists() and not new.exists()        # not at the cost of finished ones
    new.write_bytes(b"y" * 10); finished.unlink()
    plan_handover._keep(b"z" * 20, finished); assert finished.exists() and not new.exists()   # but the other way round


def test_late_steps_push_out_neither_file_of_an_example(project, monkeypatch):
    from anyfem import plan_handover
    shelf = PlanShelf(); shelf.clear(example="tripod"); request = shelf.request(project); older, _ = opened(request)
    view(project, shelf); kept = [files(replace(request, kept=(name,))) for name in request.kept]
    assert len(kept) == 2 and all(finished.exists() for finished, _part in kept)
    monkeypatch.setattr(plan_handover, "FOLDER_LIMIT", sum(finished.stat().st_size for finished, _part in kept))
    older._interim(b"x" * 9); assert all(finished.exists() and not part.exists() for finished, part in kept)


def test_files_that_cannot_be_looked_at_or_deleted_are_passed_over(tmp_path, monkeypatch):
    import os
    from pathlib import Path
    from anyfem import plan_handover
    stat, unlink = Path.stat, Path.unlink; gone, busy = tmp_path / ("a" * 32 + ".steps"), tmp_path / ("b" * 32 + "-x.tmp")
    for item in (gone, busy): item.write_bytes(b"x" * 10); os.utime(item, (1, 1))

    def looked(self, **options):
        if self == gone: raise PermissionError("no access")
        return stat(self, **options)

    def deleted(self, **options):
        if self == busy: raise PermissionError("in use")
        return unlink(self, **options)
    monkeypatch.setattr(Path, "stat", looked); monkeypatch.setattr(Path, "unlink", deleted)
    monkeypatch.setattr(plan_handover, "FOLDER_LIMIT", 20); monkeypatch.setattr(plan_handover, "FREE_SPACE", 0)
    new = tmp_path / ("c" * 32 + ".steps")
    assert not plan_handover._keep(b"y" * 11, new) and plan_handover._keep(b"y" * 10, new)              # the busy one counts


def test_nothing_is_dropped_for_a_file_that_is_not_written(tmp_path, monkeypatch):
    from anyfem import plan_handover
    path = [tmp_path / (letter * 32 + ".steps") for letter in "abc"]
    for item in path[:2]: item.write_bytes(b"x" * 10)
    monkeypatch.setattr(plan_handover, "FOLDER_LIMIT", 20); monkeypatch.setattr(plan_handover, "FREE_SPACE", 1 << 62)
    assert not plan_handover._keep(b"y" * 10, path[2]) and path[0].exists() and path[1].exists()          # the disk
    monkeypatch.setattr(plan_handover, "FREE_SPACE", 0)
    assert not plan_handover._keep(b"y" * 21, path[2]) and path[0].exists() and path[1].exists()          # the folder
    assert not plan_handover._keep(b"y" * 11, path[2], path[:1]) and path[0].exists() and path[1].exists()
    assert plan_handover._keep(b"y" * 10, path[2], path[:1]) and path[0].exists() and not path[1].exists()


def test_unfinished_steps_stay_when_the_finished_ones_cannot_be_written(project, monkeypatch):
    from anyfem import plan_handover
    shelf = PlanShelf(); view(project, shelf); request = shelf.request(project); finished, part = files(request); finished.rename(part)
    monkeypatch.setattr(plan_handover, "FREE_SPACE", 1 << 62)
    view(project, PlanShelf()); assert part.exists() and not finished.exists()


def shared_job(*, project, progress, cancellation_token=None):
    """In a worker process: the calculation with helpers, whose process numbers are told."""
    shared_steps.WORTH_SECONDS, shared_steps.HELPERS, shared_steps.os.cpu_count = 0., 2, lambda: 16
    start = TEAM._start

    def started(team, count):
        start(team, count)
        progress(" ".join(str(process.pid) for process in team._helpers.values()))
    TEAM._start = started
    model, store = grid(), IntersectionReuse()
    if project:                                 # to be stopped
        TEAM._merge = lambda team: time.sleep(60)
    filled(model, store)
    return planned(model, store) == planned(model) and store.report.axis_face.calculated == 0


@pytest.mark.parametrize("stop", [False, True])
def test_in_a_real_worker_the_helpers_end_with_it(stop):
    pids, token, trees = [], _cancellation_token(), []

    def progress(value):
        pids.extend(map(int, value.split()))
        if stop:
            token.cancel("test")
            threading.Thread(target=trees[0].terminate).start()
    call = dict(function=shared_job, kwargs={}, snapshot=None, project_override={"stop": 1} if stop else {}, progress=progress,
                token=token, containment=True, on_tree=lambda _process, tree: trees.append(tree), terminate_on_cancel=True)
    if stop:
        with pytest.raises(Exception):
            run_in_worker_process(**call)
    else:
        assert run_in_worker_process(**call) is True
    assert len(pids) == 2
    until = time.monotonic() + 10
    while any(map(_pid_alive, pids)) and time.monotonic() < until:
        time.sleep(.05)
    assert not any(map(_pid_alive, pids))
