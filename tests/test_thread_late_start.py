"""Late start of the threaded planner beside the ordinary one (the default mode of ``anyfem.thread_route``).

The ordinary planner is held back here by a stand-in that only calls the policy's cancellation callback, so every order of
events is forced instead of timed.  Child results are made in this process unless a test needs the real runtime.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

import anygeometry
from anygeometry import GeometryModel, to_dict
from anygeometry.errors import GeometryError
from anygeometry.plan_adoption import encode_intersection_plan
from anygeometry.serialization import from_dict

from anyfem import _batch_prepare, thread_route as tr
from anyfem.structural_preparation import StructuralPreparationError, prepare_structural_connectivity

RUNTIME_ROOT = Path(os.environ.get(
    "ANYGEOMETRY_THREAD_RUNTIME", r"C:\ANYworkspaceWork\anygeometry-r11-20261103\venv-314t"))
PYTHON = tr._runtime_python(RUNTIME_ROOT)
REAL_PLAN = anygeometry.plan_intersections
WAIT = 60.0


class Cancel(Exception):
    pass


def crossing() -> GeometryModel:
    model = GeometryModel(model_id="12345678-1234-5678-1234-567812345678")
    model.add_plate(model.add_points(((0, 0, 0), (4, 0, 0), (4, 4, 0), (0, 4, 0))))
    model.add_plate(model.add_points(((2, 0, -1), (2, 4, -1), (2, 4, 1), (2, 0, 1))))
    return model


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def result_of(model, report) -> str:
    return digest([to_dict(model), report.to_dict()])


def ordinary() -> str:
    tr.configure(enabled=False)
    model = crossing()
    text = result_of(model, prepare_structural_connectivity(model))
    tr.configure(reset=True)
    return text


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    for name in (tr.ENV_ENABLE, tr.ENV_RUNTIME, tr.ENV_THREADS, tr.ENV_MIN_FACES, tr.ENV_APP_DIR, tr.ENV_LATE_START):
        monkeypatch.delenv(name, raising=False)
    tr.configure(reset=True)
    monkeypatch.setattr(tr, "_INJECT", {})
    monkeypatch.setattr(tr, "last_adoption", {})
    monkeypatch.setattr(tr, "last_outcome", None)
    interval = sys.getswitchinterval()
    yield
    tr.configure(reset=True)
    assert not late_threads()
    assert sys.getswitchinterval() == interval  # whatever way the call ended


def late_threads():
    return [thread for thread in threading.enumerate() if thread.name == tr.LATE_THREAD_NAME]


@pytest.fixture
def host(monkeypatch):
    """A Windows host with a runtime and enough processors, whatever runs the tests."""
    monkeypatch.setattr(tr, "_late_host", lambda: True)
    monkeypatch.setattr(tr, "locate_runtime", lambda: Path("python-stand-in"))
    monkeypatch.setattr(os, "cpu_count", lambda: 32)


class Child:
    """Stand-in for health check + child: plans the document here, then waits for ``gate``."""

    def __init__(self, monkeypatch, status=tr.OK, change=None):
        self.gate, self.started, self.stopped, self.threads, self.kinds = threading.Event(), threading.Event(), [], None, []
        self.status, self.change = status, change
        monkeypatch.setattr(tr, "check_health", lambda python, **k: tr.ChildOutcome(status=tr.OK, body={}))
        monkeypatch.setattr(tr, "_check_runtime", lambda *a, **k: "")
        monkeypatch.setattr(tr, "run_child", self.run)

    def run(self, python, job, document, *, threads, timeout, cancellation_check=None, **kwargs):
        self.threads, self.kinds = threads, self.kinds + [job["kind"]]
        outcome = tr.ChildOutcome(status=self.status, reason="stand-in", job_id="late-job")
        if self.status == tr.OK:
            model = from_dict(json.loads(document))
            plan = REAL_PLAN(model, tuple(model.handle(*row) for row in job["operands"]), policy=_batch_prepare.make_policy())
            packet = encode_intersection_plan(plan, job_id="late-job")
            outcome.body = dict(packet=base64.b64encode(packet).decode(), packet_sha256=hashlib.sha256(packet).hexdigest())
            if self.change is not None:
                self.change(outcome.body)
        self.started.set()
        while not self.gate.is_set():
            try:
                cancellation_check("structural intersection batch")
            except BaseException as error:
                self.stopped.append(type(error).__name__)
                raise
            time.sleep(.001)
        return outcome


def held(monkeypatch, until, calls=None):
    """The ordinary planner calls back until ``until()``, then plans; it never ends by itself before that."""
    def plan(geometry, operands, *, policy):
        if calls is not None:
            calls.append("plan")
        deadline = time.monotonic() + WAIT
        while not until():
            policy.cancellation_check()
            assert time.monotonic() < deadline, "the ordinary planner was never relieved"
            time.sleep(.0005)
        return REAL_PLAN(geometry, operands, policy=policy)
    monkeypatch.setattr(anygeometry, "plan_intersections", plan)


def adoptions(monkeypatch) -> list:
    """The source checksum of every adoption tried; the call with an empty packet only asks whether the model is eligible."""
    from anygeometry import plan_adoption
    tried, adopt = [], plan_adoption.adopt_intersection_plan

    def recorded(geometry, packet, **kwargs):
        if packet:
            tried.append(kwargs["expected_source_checksum"])
        return adopt(geometry, packet, **kwargs)
    monkeypatch.setattr(plan_adoption, "adopt_intersection_plan", recorded)
    return tried


# ---------------------------------------------------------------------------------------------------- setting

def test_late_start_is_the_default_and_the_switch_still_turns_everything_off_or_on(monkeypatch):
    assert tr.route_mode() == "late" and tr.route_enabled() is False
    for value, mode in (("", "late"), ("late", "late"), ("1", "on"), ("on", "on"), ("0", "off"), ("off", "off"), ("2x", "off")):
        monkeypatch.setenv(tr.ENV_ENABLE, value)
        assert tr.route_mode() == mode, value
    monkeypatch.setenv(tr.ENV_ENABLE, "1")
    tr.configure(enabled=False)
    assert tr.route_mode() == "off"
    tr.configure(enabled=True)
    assert tr.route_mode() == "on"


def test_delay_setting(monkeypatch):
    assert tr.late_start_seconds() == 10.
    for value, seconds in (("3.5", 3.5), ("0", 0.), ("-1", 10.), ("nan", 10.), ("inf", 10.), ("x", 10.)):
        monkeypatch.setenv(tr.ENV_LATE_START, value)
        assert tr.late_start_seconds() == seconds, value
    tr.configure(late_start=7)
    assert tr.late_start_seconds() == 7.


def test_late_threads_are_at_most_four_and_never_a_single_automatic_one(monkeypatch):
    for cpus, count in ((64, 4), (16, 4), (12, 3), (8, 2), (7, 0), (4, 0), (None, 0)):
        monkeypatch.setattr(os, "cpu_count", lambda cpus=cpus: cpus)
        assert tr._late_threads() == count, cpus
    monkeypatch.setenv(tr.ENV_THREADS, "6")
    assert tr._late_threads() == 6


@pytest.mark.parametrize("case", ["off", "disabled", "no runtime", "one thread", "other host", "no adoption"])
def test_ineligible_calls_plan_exactly_as_before(monkeypatch, host, case, caplog):
    expected = ordinary()
    if case == "off":
        tr.configure(enabled=False)
    elif case == "disabled":
        monkeypatch.setitem(tr._session, "disabled", "earlier failure")
    elif case == "no runtime":
        monkeypatch.setattr(tr, "locate_runtime", lambda: None)
    elif case == "one thread":
        monkeypatch.setattr(os, "cpu_count", lambda: 4)
    elif case == "other host":
        monkeypatch.setattr(tr, "_late_host", lambda: False)
    else:
        monkeypatch.setattr(tr, "_adoption_api", lambda: None)
    monkeypatch.setattr(tr, "run_child", lambda *a, **k: pytest.fail("child started"))
    policies = []
    monkeypatch.setattr(anygeometry, "plan_intersections", lambda *a, **k: policies.append(k["policy"]) or REAL_PLAN(*a, **k))
    tr.configure(late_start=0)
    model = crossing()
    assert result_of(model, prepare_structural_connectivity(model)) == expected
    assert [policy.cancellation_check for policy in policies] == [None]  # not even the callback is added
    assert tr.last_outcome is None and not caplog.records


def test_plan_collector_keeps_the_late_start_out(monkeypatch, host):
    from anyfem import _preparation_context as context
    tr.configure(late_start=0)
    monkeypatch.setattr(tr, "_LateStart", lambda *a, **k: pytest.fail("a race was prepared"))
    with context._collect_preparation_evidence() as rows:
        prepare_structural_connectivity(crossing())
    assert rows and rows[0]["plan"] is not None


# ------------------------------------------------------------------------------------------------------- race

def test_a_quick_model_starts_neither_thread_nor_child(monkeypatch, host):
    expected = ordinary()
    monkeypatch.setattr(tr, "run_child", lambda *a, **k: pytest.fail("child started"))
    monkeypatch.setattr(threading.Thread, "start", lambda self: pytest.fail("thread started"))
    model = crossing()
    assert result_of(model, prepare_structural_connectivity(model)) == expected
    assert tr.last_outcome is None and tr.last_adoption == {}


def test_threaded_plan_relieves_a_long_ordinary_planner_with_the_same_result(monkeypatch, host):
    expected = ordinary()
    child, calls = Child(monkeypatch), []
    held(monkeypatch, lambda: False, calls)
    tr.configure(late_start=0)
    child.gate.set()
    model = crossing()
    assert result_of(model, prepare_structural_connectivity(model)) == expected
    assert calls == ["plan"] and child.threads == 4 and child.kinds == ["plan"]
    assert tr.last_adoption["adopted"] is True and tr.last_outcome.status == tr.OK


def test_a_threaded_plan_that_ends_a_planner_with_steps_keeps_its_finished_steps(monkeypatch, host):
    """The interruption passes through ANYgeometry's step store: the child's plan is used and recorded, and the steps
    that were finished here serve the next calculation."""
    from dataclasses import replace
    from anyfem.plan_handover import PlanHandover, PlanRequest
    expected, name = ordinary(), "12345678-1234-5678-1234-567812345679"
    child, polls, limit = Child(monkeypatch), [0], [None]

    def plan(geometry, operands, *, policy, reuse):
        def check():
            polls[0] += 1
            deadline = time.monotonic() + WAIT
            while limit[0] is not None and polls[0] >= limit[0]:
                policy.cancellation_check()                 # raises when the child's plan is ready
                assert time.monotonic() < deadline, "the ordinary planner was never relieved"
                time.sleep(.0005)
            return policy.cancellation_check()
        return REAL_PLAN(geometry, operands, policy=replace(policy, cancellation_check=check), reuse=reuse)
    monkeypatch.setattr(anygeometry, "plan_intersections", plan)

    def prepared(handover):
        model = crossing()
        return result_of(model, prepare_structural_connectivity(model, handover=handover))
    tr.configure(late_start=3600)
    full = PlanHandover(PlanRequest(name))
    assert prepared(full) == expected
    limit[0], polls[0] = polls[0], 0                         # now stop it at its last question, with steps finished
    tr.configure(late_start=0)
    child.gate.set()
    relieved = PlanHandover(PlanRequest(name))
    assert prepared(relieved) == expected
    assert tr.last_adoption["adopted"] is True and relieved.outcome == full.outcome == "calculated"
    assert relieved.produced.data == full.produced.data and relieved.produced.steps
    tr.configure(late_start=3600)
    limit[0] = None
    after = PlanHandover(PlanRequest(name, steps=relieved.produced.steps))
    assert prepared(after) == expected
    assert after.outcome.startswith("updated") and after.produced.data == full.produced.data


def test_background_work_is_not_starved_by_the_busy_planner(monkeypatch, host):
    """Measured before the shorter switch interval: reading and hashing the sources took 39 s beside a computing planner (0.08 s
    alone), because every file operation waits for the interpreter lock again; the child then came far too late."""
    child, took, intervals = Child(monkeypatch), [], []
    child.gate.set()

    def health(python, *, cancellation_check=None, **kwargs):
        monkeypatch.setattr(tr, "_digest_cache", {})
        started = time.perf_counter()
        intervals.append(sys.getswitchinterval())
        tr._parent_source_digest()
        took.append(time.perf_counter() - started)
        return tr.ChildOutcome(status=tr.OK, body={})
    monkeypatch.setattr(tr, "check_health", health)

    def plan(geometry, operands, *, policy):
        deadline = time.monotonic() + WAIT
        while time.monotonic() < deadline:
            policy.cancellation_check()
            sum(i * i for i in range(2000))  # computes all the time, as the real planner does
        pytest.fail("the ordinary planner was never relieved")
    monkeypatch.setattr(anygeometry, "plan_intersections", plan)
    tr.configure(late_start=0)
    prepare_structural_connectivity(crossing())
    assert tr.last_adoption["adopted"] is True and took[0] < 8.
    assert intervals == [pytest.approx(tr.LATE_SWITCH_SECONDS)]


@pytest.mark.parametrize("when", ["before", "after"])
def test_an_interrupt_while_the_thread_starts_leaves_nothing_behind(monkeypatch, host, when):
    child, real_start = Child(monkeypatch), threading.Thread.start
    child.gate.set()

    def start(self):
        if when == "after":
            real_start(self)
        raise KeyboardInterrupt
    monkeypatch.setattr(threading.Thread, "start", start)
    held(monkeypatch, lambda: False)
    tr.configure(late_start=0)
    with pytest.raises(KeyboardInterrupt):
        prepare_structural_connectivity(crossing())
    assert not late_threads() and not tr._switches["races"]  # the fixture compares the interval


def test_closing_twice_counts_once(monkeypatch, host):
    child = Child(monkeypatch)
    child.gate.set()
    tr.configure(late_start=0)
    model = crossing()
    race = tr._late_race(model, tuple(model.handle("face", face) for face in sorted(model.faces)), None, None)
    race.check("planning")
    assert tr._switches["races"] == {race}
    race.close()
    race.close()
    assert not tr._switches["races"]


def test_no_thread_to_be_had_leaves_the_ordinary_planner(monkeypatch, host):
    expected, tried = ordinary(), []

    def refuse(self):
        tried.append(1)
        raise RuntimeError("can't start new thread")
    monkeypatch.setattr(threading.Thread, "start", refuse)
    held(monkeypatch, lambda: bool(tried))
    tr.configure(late_start=0)
    model = crossing()
    assert result_of(model, prepare_structural_connectivity(model)) == expected
    assert tried == [1] and "cannot start the background thread" in tr.last_outcome.reason


def test_switch_interval_is_short_only_while_a_race_runs_and_shared_by_nested_races(monkeypatch):
    before = sys.getswitchinterval()
    tr._short_switches("never entered", False)
    for race in ("one", "two", "two"):
        tr._short_switches(race, True)
    assert sys.getswitchinterval() == pytest.approx(tr.LATE_SWITCH_SECONDS)
    tr._short_switches("two", False)
    tr._short_switches("two", False)  # leaving twice does not end the other race
    assert sys.getswitchinterval() == pytest.approx(tr.LATE_SWITCH_SECONDS)
    tr._short_switches("one", False)
    assert sys.getswitchinterval() == before
    sys.setswitchinterval(1e-4)  # already shorter: left alone
    try:
        tr._short_switches("one", True)
        assert sys.getswitchinterval() == pytest.approx(1e-4)
        tr._short_switches("one", False)
        assert sys.getswitchinterval() == pytest.approx(1e-4)
    finally:
        sys.setswitchinterval(before)


def test_child_waits_for_the_delay(monkeypatch, host):
    child, seen = Child(monkeypatch), []
    child.gate.set()
    clock = [100.]
    monkeypatch.setattr(tr, "_late_clock", lambda: clock[0])

    def plan(geometry, operands, *, policy):
        for now, running in ((100., False), (109.99, False), (110.01, True)):
            clock[0] = now
            policy.cancellation_check()
            seen.append(bool(late_threads()) or child.started.is_set() if running else not late_threads())
        held(monkeypatch, lambda: False)
        return anygeometry.plan_intersections(geometry, operands, policy=policy)
    monkeypatch.setattr(anygeometry, "plan_intersections", plan)
    prepare_structural_connectivity(crossing())
    assert seen == [True, True, True] and tr.last_adoption["adopted"] is True


def test_ordinary_planner_that_ends_first_stops_the_child(monkeypatch, host):
    expected = ordinary()
    child = Child(monkeypatch)
    held(monkeypatch, child.started.is_set)
    tr.configure(late_start=0)
    model = crossing()
    assert result_of(model, prepare_structural_connectivity(model)) == expected
    assert child.stopped == ["_LateStop"] and not late_threads()
    assert tr.last_adoption == {} and tr.last_outcome.status == tr.CANCELLED


def test_a_plan_that_arrives_after_the_ordinary_one_never_interrupts_the_apply(monkeypatch, host):
    """The race is closed when planning ends: a ready child must not raise out of the apply's cancellation callback."""
    expected = ordinary()
    child = Child(monkeypatch)
    seen, real_apply = [], anygeometry.apply_intersections

    def plan(geometry, operands, *, policy):
        policy.cancellation_check()  # starts the child
        assert child.started.wait(WAIT)
        made = REAL_PLAN(geometry, operands, policy=policy)
        child.gate.set()
        while late_threads():  # the child's plan is ready before this returns, and nobody has asked for it
            time.sleep(.001)
        return made

    def apply(geometry, plan, *, policy):
        seen.append(policy.cancellation_check())
        return real_apply(geometry, plan, policy=policy)
    monkeypatch.setattr(anygeometry, "plan_intersections", plan)
    monkeypatch.setattr(anygeometry, "apply_intersections", apply)
    tr.configure(late_start=0)
    model = crossing()
    assert result_of(model, prepare_structural_connectivity(model)) == expected
    assert seen == [False] and tr.last_adoption == {} and tr.last_outcome.status == tr.OK


def test_cancellation_while_both_plan_stops_the_child_and_leaves_the_model(monkeypatch, host):
    child = Child(monkeypatch)
    held(monkeypatch, lambda: False)
    tr.configure(late_start=0)

    def check(phase):
        if child.started.is_set():
            raise Cancel(phase)
    model = crossing()
    before = digest(to_dict(model))
    with pytest.raises(Cancel):
        prepare_structural_connectivity(model, cancellation_check=check)
    assert digest(to_dict(model)) == before and child.stopped == ["_LateStop"] and not late_threads()


def test_the_users_cancellation_wins_over_a_plan_that_is_ready(monkeypatch, host):
    child, adopted = Child(monkeypatch), adoptions(monkeypatch)
    child.gate.set()

    def plan(geometry, operands, *, policy):
        policy.cancellation_check()  # starts the child
        while not child.started.is_set() or late_threads():
            time.sleep(.001)
        ready.append(1)
        policy.cancellation_check()  # the plan is ready and the user cancels, in the same call
        pytest.fail("neither was raised")
    monkeypatch.setattr(anygeometry, "plan_intersections", plan)
    tr.configure(late_start=0)
    ready = []

    def check(phase):
        if ready:
            raise Cancel(phase)
    with pytest.raises(Cancel):
        prepare_structural_connectivity(crossing(), cancellation_check=check)
    assert ready == [1] and tr.last_outcome.status == tr.OK and adopted == []


def test_cancellation_during_the_apply_of_an_adopted_plan_propagates(monkeypatch, host):
    child, calls, real_apply, applying = Child(monkeypatch), [], anygeometry.apply_intersections, []
    child.gate.set()
    held(monkeypatch, lambda: False, calls)

    def apply(geometry, plan, *, policy):
        applying.append(1)
        return real_apply(geometry, plan, policy=policy)
    monkeypatch.setattr(anygeometry, "apply_intersections", apply)
    tr.configure(late_start=0)

    def check(phase):
        if applying:
            raise Cancel(phase)
    model = crossing()
    before = digest(to_dict(model))
    with pytest.raises(Cancel):
        prepare_structural_connectivity(model, cancellation_check=check)
    assert calls == ["plan"] and applying == [1] and digest(to_dict(model)) == before


def test_a_model_edited_meanwhile_is_planned_again_as_it_is_now(monkeypatch, host):
    """Outside the contract, but the wrong plan must still not be applied: the owner compares the source checksum."""
    def edit(model):
        model.add_plate(model.add_points(((0, 1, -1), (4, 1, -1), (4, 1, 1), (0, 1, 1))))
    tr.configure(enabled=False)
    model = crossing()
    operands = tuple(model.handle("face", face) for face in sorted(model.faces))
    edit(model)
    expected = to_dict_of_planned(model, operands)
    tr.configure(reset=True)
    child, calls, sources = Child(monkeypatch), [], adoptions(monkeypatch)
    child.gate.set()
    model = crossing()
    planned = to_dict(model)["checksum"]["value"]
    operands = tuple(model.handle("face", face) for face in sorted(model.faces))

    def plan(geometry, rows, *, policy):
        calls.append("plan")
        if len(calls) == 1:
            policy.cancellation_check()
            while not child.started.is_set() or late_threads():
                time.sleep(.001)
            edit(geometry)
            policy.cancellation_check()
            pytest.fail("the ready plan did not end the ordinary planner")
        return REAL_PLAN(geometry, rows, policy=policy)
    monkeypatch.setattr(anygeometry, "plan_intersections", plan)
    tr.configure(late_start=0)
    tr.late_prepare(model, operands)
    assert calls == ["plan", "plan"] and digest(to_dict(model)) == expected
    assert sources == [planned] and to_dict(model)["checksum"]["value"] != planned
    assert tr.last_adoption == {} and "plan adoption refused" in tr.last_outcome.reason


def to_dict_of_planned(model, operands) -> str:
    _batch_prepare.plan_apply_phase(model, operands)
    return digest(to_dict(model))


def test_a_background_step_that_hangs_does_not_hold_up_the_caller(monkeypatch, host, caplog):
    expected, release, entered, runs = ordinary(), threading.Event(), threading.Event(), []
    Child(monkeypatch)
    monkeypatch.setattr(tr, "run_child", lambda *a, **k: runs.append(1))

    def hang(python, *, cancellation_check=None, **kwargs):
        entered.set()
        assert release.wait(WAIT)
        cancellation_check("health")
        pytest.fail("the stop was not seen")
    monkeypatch.setattr(tr, "check_health", hang)
    monkeypatch.setattr(tr, "LATE_CLOSE_SECONDS", .05)
    held(monkeypatch, entered.is_set)
    tr.configure(late_start=0)
    model = crossing()
    try:
        assert result_of(model, prepare_structural_connectivity(model)) == expected
        assert "did not end within" in tr.last_outcome.reason and "did not end within" in caplog.text
    finally:
        release.set()
    for thread in late_threads():
        thread.join(WAIT)
    assert runs == [] and not late_threads()


@pytest.mark.parametrize("matches", [True, False])
def test_the_apply_check_setting_holds_for_a_late_plan_too(monkeypatch, host, matches):
    tr.configure(enabled=False)
    model = crossing()
    prepare_structural_connectivity(model)
    checksum = to_dict(model)["checksum"]["value"] if matches else "0" * 64
    tr.configure(reset=True)
    child = Child(monkeypatch, change=lambda body: body.update(apply_checksum=checksum))
    child.gate.set()
    held(monkeypatch, lambda: False)
    tr.configure(late_start=0, verify_apply=True)
    if matches:
        prepare_structural_connectivity(crossing())
        assert tr.last_adoption["adopted"] is True
    else:
        with pytest.raises(StructuralPreparationError, match="application checksum differs"):
            prepare_structural_connectivity(crossing())


@pytest.mark.parametrize("error", [OSError("disk"), ValueError("not finite")])
def test_an_error_while_the_race_is_prepared_leaves_the_ordinary_planner(monkeypatch, host, error):
    def broken(geometry):  # inside the same guard as writing the model, which the owner's planner does as well
        raise error
    expected = ordinary()
    monkeypatch.setattr(tr, "_planning_timeout", broken)
    monkeypatch.setattr(tr, "run_child", lambda *a, **k: pytest.fail("child started"))
    tr.configure(late_start=0)
    model = crossing()
    assert result_of(model, prepare_structural_connectivity(model)) == expected


def test_an_error_of_the_ordinary_planner_is_reported_and_stops_the_child(monkeypatch, host):
    child = Child(monkeypatch)
    tr.configure(late_start=0)

    def plan(geometry, operands, *, policy):
        while not child.started.is_set():
            policy.cancellation_check()
        raise GeometryError("ordinary refusal")
    monkeypatch.setattr(anygeometry, "plan_intersections", plan)
    with pytest.raises(StructuralPreparationError, match="ordinary refusal"):
        prepare_structural_connectivity(crossing())
    assert child.stopped == ["_LateStop"] and not late_threads()


@pytest.mark.parametrize("status", [tr.REFUSAL, tr.UNAVAILABLE])
def test_a_child_without_a_plan_leaves_the_decision_to_the_ordinary_planner(monkeypatch, host, status):
    expected = ordinary()
    child = Child(monkeypatch, status=status)
    child.gate.set()
    held(monkeypatch, lambda: child.started.is_set() and not late_threads())
    tr.configure(late_start=0)
    model = crossing()
    assert result_of(model, prepare_structural_connectivity(model)) == expected
    assert child.kinds == ["plan"] and tr.last_adoption == {}  # started once, not again
    assert (tr.last_outcome.status, tr.last_outcome.reason) == (status, "stand-in")  # the child's own word is kept


@pytest.mark.parametrize("where", ["check_health", "run_child", "_check_plan_body"])
def test_an_unexpected_error_in_the_background_never_reaches_the_caller(monkeypatch, host, where):
    expected = ordinary()
    child, failed = Child(monkeypatch), threading.Event()
    child.gate.set()

    def broken(*args, **kwargs):
        failed.set()
        raise RuntimeError("broken stand-in")
    monkeypatch.setattr(tr, where, broken)
    held(monkeypatch, lambda: failed.is_set() and not late_threads())
    tr.configure(late_start=0)
    model = crossing()
    assert result_of(model, prepare_structural_connectivity(model)) == expected
    assert tr.last_outcome.status == tr.UNAVAILABLE and "broken stand-in" in tr.last_outcome.reason


def test_a_corrupt_packet_is_refused_before_the_ordinary_planner_is_stopped(monkeypatch, host):
    expected = ordinary()
    child, calls = Child(monkeypatch, change=lambda body: body.update(packet_sha256="0" * 64)), []
    child.gate.set()
    held(monkeypatch, lambda: child.started.is_set() and not late_threads(), calls)
    tr.configure(late_start=0)
    model = crossing()
    assert result_of(model, prepare_structural_connectivity(model)) == expected
    assert calls == ["plan"] and "checksum mismatch" in tr.last_outcome.reason


def test_a_refused_adoption_plans_again_in_this_process(monkeypatch, host):
    from anygeometry import plan_adoption
    expected = ordinary()
    child, calls = Child(monkeypatch), []
    child.gate.set()
    real = plan_adoption.adopt_intersection_plan

    def adopt(model, packet, **kwargs):
        if kwargs["job_id"] != "probe":
            raise plan_adoption.PlanAdoptionRefused("model", "stand-in")
        return real(model, packet, **kwargs)
    monkeypatch.setattr(plan_adoption, "adopt_intersection_plan", adopt)
    held(monkeypatch, lambda: len(calls) > 1, calls)
    tr.configure(late_start=0)
    model = crossing()
    assert result_of(model, prepare_structural_connectivity(model)) == expected
    assert calls == ["plan", "plan"] and child.kinds == ["plan"]
    assert tr.last_outcome.status == tr.UNAVAILABLE and tr.last_adoption == {}


def test_missing_proof_after_an_adopted_plan_is_a_hard_failure(monkeypatch, host):
    child = Child(monkeypatch)
    child.gate.set()
    held(monkeypatch, lambda: False)
    monkeypatch.setattr(tr, "_genuine_proof", lambda geometry: "no proof")
    tr.configure(late_start=0)
    with pytest.raises(StructuralPreparationError, match="no proof"):
        prepare_structural_connectivity(crossing())
    assert tr._session["disabled"]


@pytest.mark.skipif(PYTHON is None or os.name != "nt", reason="no free-threaded runtime at %s" % RUNTIME_ROOT)
def test_real_child_relieves_the_ordinary_planner_and_is_stopped_when_it_does_not(monkeypatch, tmp_path):
    expected = ordinary()
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    monkeypatch.setattr(tr, "_INJECT", dict(temp_root=str(jobs)))
    tr.configure(late_start=0, runtime=str(RUNTIME_ROOT), threads=2)
    held(monkeypatch, lambda: False)
    model = crossing()
    assert result_of(model, prepare_structural_connectivity(model)) == expected
    assert tr.last_adoption["adopted"] is True and list(jobs.iterdir()) == []
    held(monkeypatch, lambda: any((folder / "job.json").exists() for folder in jobs.iterdir()))
    model = crossing()
    assert result_of(model, prepare_structural_connectivity(model)) == expected
    assert tr.last_outcome.status == tr.CANCELLED and list(jobs.iterdir()) == []
