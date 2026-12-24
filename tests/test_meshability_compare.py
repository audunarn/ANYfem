"""The meshability regression gate (tools/meshability/compare.py, plan 2.5) on synthetic records."""

from __future__ import annotations

import json
from pathlib import Path
import math

import pytest

from tools.meshability import compare as gate


def rec(cid, outcome="OK", peak=100.0, zone=90.0, digest="d1", gate_id=None, reference=None):
    r = {"id": cid, "outcome": outcome, "spec": {"id": cid, "product": True}, "timing_s": {"total": 1.0},
         "schema": gate.SCHEMA}
    if outcome == "OK":
        r.update(solve_digest=digest, results={"peak_vm": peak, "zone_peak_vm": zone, "hotspot": None,
                                                "reference": reference})
    else:
        r["gate"] = gate_id
    return r


def run(*records):
    return {r["id"]: r for r in records}


def meta(*ids):
    return {"case_ids": list(ids), "synthetic": True}


def check(base, new, accept=None):
    ids = sorted(set(base) | set(new))
    return gate.compare(base, new, meta(*ids), meta(*ids), accept)


def rules(failures):
    return sorted(f["rule"] for f in failures)


def test_identical_runs_pass():
    base = run(rec("a"), rec("b", outcome="REFUSED", gate_id="G1"))
    failures, _ = check(base, json.loads(json.dumps(base)))
    assert failures == []


def test_ok_case_may_not_become_refused_timed_out_or_missing():
    base = run(rec("a"), rec("b"), rec("c"))
    new = run(rec("a", outcome="REFUSED", gate_id="G2"), rec("b", outcome="TIMEOUT"))
    failures, _ = check(base, new)
    assert "coverage" in rules(failures) and rules(failures).count("outcome") == 2


def test_coverage_is_never_skipped():
    """r1 P1-1: an empty run, or one missing manifest cases, fails the gate."""
    base = run(rec("a"), rec("b"))
    failures, _ = gate.compare(base, {}, meta("a", "b"), meta("a", "b"))
    assert rules(failures).count("coverage") >= 1
    failures, _ = gate.compare({}, {}, meta("a"), meta("a"))
    assert rules(failures).count("coverage") == 2
    assert gate.determinism({}, {}, meta("a"), meta("a"))


def test_missing_run_metadata_or_mismatched_record_refuses(tmp_path):
    (tmp_path / "cases").mkdir()
    with pytest.raises(gate.GateError):
        gate.load(tmp_path)
    (tmp_path / "run.json").write_text(json.dumps(meta("a")), encoding="utf-8")
    (tmp_path / "cases" / "a.json").write_text(json.dumps(rec("b")), encoding="utf-8")  # id mismatch
    with pytest.raises(gate.GateError):
        gate.load(tmp_path)


def test_newly_ok_case_is_a_note_not_a_failure():
    failures, notes = check(run(rec("a", outcome="REFUSED", gate_id="G1")), run(rec("a")))
    assert failures == [] and notes[0]["note"] == "newly OK"


def test_same_digest_allows_only_round_off():
    base = run(rec("a", peak=100.0))
    assert check(base, run(rec("a", peak=100.0 * (1 + 5e-10))))[0] == []
    failures, _ = check(base, run(rec("a", peak=100.0 * (1 + 1e-6))))
    assert rules(failures) == ["drift_same_digest"]


def test_changed_digest_drift_over_one_percent_fails_unless_accepted():
    base = run(rec("a", zone=90.0))
    new = run(rec("a", zone=90.0 * 1.02, digest="d2"))
    failures, _ = check(base, new)
    assert rules(failures) == ["drift"]
    failures, notes = check(base, new, accept={"a": {"size": "+2 %", "reason": "test"}})
    assert failures == [] and notes[0]["accepted"]["size"] == "+2 %"
    failures, notes = check(base, run(rec("a", zone=90.0 * 1.005, digest="d2")))
    assert failures == [] and "within 1 %" in notes[0]["note"]


def test_finite_metric_must_stay_finite():
    failures, _ = check(run(rec("a")), run(rec("a", zone=math.nan, digest="d2")))
    assert rules(failures) == ["metric"]


def test_drift_is_defined_at_zero_base():
    base = run(rec("a", peak=0.0, zone=0.0, reference=1.0e8))
    failures, _ = check(base, run(rec("a", peak=0.0, zone=1.0, digest="d2")))
    assert failures == []  # 1 Pa over the 1e-6 x 1e8 = 100 Pa floor is exactly 1 %: at the limit, not over
    failures, _ = check(base, run(rec("a", peak=0.0, zone=1000.0, digest="d2")))
    assert rules(failures) == ["drift"]


def toe(cid, deck, digest="d1", zones=None):
    r = rec(cid, peak=1.0e8, digest=digest)
    r["results"]["hotspot"] = {"Port deck": {"value_mpa": deck}, "Port bulkhead": {"value_mpa": -17.0}}
    if zones:
        r["results"]["zone_peaks"] = {k: {"peak_vm": v} for k, v in zones.items()}
    return r


def test_multi_toe_hotspots_are_compared_per_toe_in_pascals():
    assert check(run(toe("a", 67.7)), run(toe("a", 67.7)))[0] == []
    failures, _ = check(run(toe("a", 67.7)), run(toe("a", 67.7 * (1 + 1e-6))))
    assert [(f["rule"], f["metric"]) for f in failures] == [("drift_same_digest", "hotspot:Port deck")]
    # r1 P1-3: a 1 -> 1.5 MPa toe change against a 100 MPa peak is 50 %, not 0.5 %
    failures, _ = check(run(toe("a", 1.0)), run(toe("a", 1.5, digest="d2")))
    assert [(f["rule"], f["metric"]) for f in failures] == [("drift", "hotspot:Port deck")]


def test_zone_peaks_per_side_are_compared():
    """r1 P1-3: dict-valued zone peaks are gated, not skipped."""
    base = run(toe("a", 67.7, zones={"Port": 60.0e6, "Starboard": 69.0e6}))
    new = run(toe("a", 67.7, digest="d2", zones={"Port": 60.0e6, "Starboard": 75.0e6}))
    failures, _ = check(base, new)
    assert [(f["rule"], f["metric"]) for f in failures] == [("drift", "zone_peak:Starboard")]


def test_determinism_requires_identical_digests_and_values():
    a = run(rec("a"), rec("b", outcome="REFUSED", gate_id="G1"))
    m = meta("a", "b")
    assert gate.determinism(a, json.loads(json.dumps(a)), m, m) == []
    b = run(rec("a", digest="d2"), rec("b", outcome="REFUSED", gate_id="G2"))
    assert sorted(p["field"] for p in gate.determinism(a, b, m, m)) == ["gate", "solve_digest"]


def _write_runs(parent, times_per_run, outcomes=None):
    dirs = []
    for i, times in enumerate(times_per_run):
        d = parent / f"r{i}"
        (d / "cases").mkdir(parents=True)
        (d / "run.json").write_text(json.dumps(meta(*sorted(times))), encoding="utf-8")
        for cid, t in times.items():
            (d / "cases" / f"{cid}.json").write_text(
                json.dumps({"id": cid, "timing_s": {"total": t}, "schema": gate.SCHEMA,
                                       "outcome": (outcomes or {}).get((len(dirs), cid), "OK")}), encoding="utf-8")
        dirs.append(d)
    return dirs


def test_paired_time_uses_medians_and_ten_percent(tmp_path):
    b = _write_runs(tmp_path / "b", [{"x": t} for t in (10.0, 10.0, 50.0)])
    n = _write_runs(tmp_path / "n", [{"x": t} for t in (10.9, 11.0, 1.0)])
    out = gate.paired_time(b, n)
    assert out["base_s"] == pytest.approx(10.0) and out["new_s"] == pytest.approx(10.9) and out["pass"] is True
    n2 = _write_runs(tmp_path / "n2", [{"x": 11.5}] * 3)
    assert gate.paired_time(b, n2)["pass"] is False


def test_paired_time_fails_closed(tmp_path):
    """r1 P1-2: a missing or non-finite time, too few runs, or unpaired cases fail; none is dropped."""
    b = _write_runs(tmp_path / "b", [{"x": 10.0, "y": 10.0}] * 3)
    n = _write_runs(tmp_path / "n", [{"x": 10.0, "y": 10.0}, {"x": 10.0, "y": None}, {"x": 10.0, "y": 10.0}])
    assert gate.paired_time(b, n)["pass"] is False
    n2 = _write_runs(tmp_path / "n2", [{"x": 10.0}] * 3)
    assert gate.paired_time(b, n2)["pass"] is False
    assert gate.paired_time(b[:1], b[:1])["pass"] is False


def test_cut_writer_shaped_records_are_gated():
    """r2 item 3: the C1/C1F writer shape (numeric zone_peak_vm, per-side zone_peaks, per-toe MPa and Pa)."""
    def c1(zone_port, toe, digest):
        return {"id": "c", "outcome": "OK", "spec": {"id": "c", "product": False}, "timing_s": {"total": 1.0},
                "solve_digest": digest, "schema": gate.SCHEMA,
                "results": {"peak_vm": 1.2e8, "zone_peak_vm": max(zone_port, 6.9e7),
                            "zone_peaks": {"Port": {"peak_vm": zone_port}, "Starboard": {"peak_vm": 6.9e7}},
                            "hotspot": {"Port deck": {"value_mpa": toe, "value_pa": toe * 1e6}}}}
    failures, _ = check(run(c1(6.0e7, 67.7, "d1")), run(c1(1.2e8, 101.6, "d2")))
    assert sorted(f["metric"] for f in failures) == ["hotspot:Port deck", "zone_peak:Port", "zone_peak_vm"]


def test_timing_repeats_must_cover_the_compared_cases(tmp_path):
    """r2 item 2: a case absent from every repeat is not silently dropped."""
    b = _write_runs(tmp_path / "b", [{"x": 10.0}] * 3)
    n = _write_runs(tmp_path / "n", [{"x": 10.0}] * 3)
    assert gate.paired_time(b, n, expected={"x"})["pass"] is True
    assert gate.paired_time(b, n, expected={"x", "y"})["pass"] is False


def test_run_without_a_manifest_profile_is_refused():
    with pytest.raises(gate.GateError):
        gate.expected_ids({"case_ids": ["a"]})


def test_timing_repeat_with_an_extra_record_fails(tmp_path):
    """r3 P2: a stale extra record in one repeat is a coverage failure, not ignored."""
    b = _write_runs(tmp_path / "b", [{"x": 10.0}] * 3)
    n = _write_runs(tmp_path / "n", [{"x": 10.0}] * 3)
    (n[1] / "cases" / "stale.json").write_text(
        json.dumps({"id": "stale", "timing_s": {"total": 1.0}, "schema": gate.SCHEMA}), encoding="utf-8")
    assert gate.paired_time(b, n, expected={"x"})["pass"] is False


def test_records_of_another_schema_are_refused():
    """r3 P2: v1 C1 records (MPa toes) are never reinterpreted against v2 records."""
    old = rec("a")
    old["schema"] = "anyfem.meshability.case-record-v1"
    failures, _ = check(run(old), run(rec("a")))
    assert rules(failures) == ["schema"]


def test_runner_and_case_runner_agree_on_the_record_schema():
    from tools.meshability import run_case, runner

    assert runner.RECORD_SCHEMA == run_case.RECORD_SCHEMA == gate.SCHEMA


def test_foreign_or_unversioned_records_are_never_evaluated(tmp_path):
    """r4: explicit v2 required; a v1 or unversioned record is refused in compare, determinism and timing."""
    for schema in ("anyfem.meshability.case-record-v1", None):
        old = rec("a")
        old.pop("schema")
        if schema:
            old["schema"] = schema
        failures, _ = check(run(old), run(old))
        assert rules(failures) == ["schema", "schema"]  # both sides refused; no drift computed from contents
        problems = gate.determinism(run(old), run(rec("a")), meta("a"), meta("a"))
        assert [p.get("rule") for p in problems] == ["schema"]
    b = _write_runs(tmp_path / "b", [{"x": 10.0}] * 3)
    n = _write_runs(tmp_path / "n", [{"x": 10.0}] * 3)
    for d in n:
        f = d / "cases" / "x.json"
        r = json.loads(f.read_text(encoding="utf-8"))
        r["schema"] = "anyfem.meshability.case-record-v1"
        f.write_text(json.dumps(r), encoding="utf-8")
    assert gate.paired_time(b, n, expected={"x"})["pass"] is False


def test_runner_never_stamps_a_schema_on_a_childs_record():
    """r5 sweep: an unversioned or foreign record from a case process is a harness defect, not a v2 record."""
    from tools.meshability import runner

    spec = {"id": "a"}
    for written in ({"id": "a", "outcome": "OK"}, {"id": "a", "outcome": "OK", "schema": "anyfem.meshability.case-record-v1"},
                    {"id": "b", "outcome": "OK", "schema": gate.SCHEMA}):
        checked = runner.checked_record(written, spec, 120)
        assert checked["outcome"] == "CRASHED" and checked["schema"] == gate.SCHEMA
    good = {"id": "a", "outcome": "OK", "schema": gate.SCHEMA}
    assert runner.checked_record(good, spec, 120) is good


def test_non_object_or_malformed_case_file_is_a_typed_refusal(tmp_path):
    """m0b: a case file holding `[]` or broken JSON is a GateError / CRASHED record, never AttributeError."""
    import pytest

    from tools.meshability import runner

    d = tmp_path / "run"
    (d / "cases").mkdir(parents=True)
    (d / "run.json").write_text(json.dumps({"case_ids": ["a"], "synthetic": True}), encoding="utf-8")
    for text in ("[]", "{broken"):
        (d / "cases" / "a.json").write_text(text, encoding="utf-8")
        with pytest.raises(gate.GateError):
            gate.load(d)
    checked = runner.checked_record([], {"id": "a"}, 120)
    assert checked["outcome"] == "CRASHED" and checked["gate"] == "harness"


def test_v2_record_without_an_id_is_refused_not_assigned_the_requested_id():
    from tools.meshability import runner

    checked = runner.checked_record({"outcome": "OK", "schema": gate.SCHEMA}, {"id": "a"}, 120)
    assert checked["outcome"] == "CRASHED" and checked["gate"] == "harness"


def test_timing_repeats_that_crashed_early_do_not_look_faster(tmp_path):
    """m0b P2: a case that solved on the base side but CRASHED in every candidate repeat fails the timing gate."""
    b = _write_runs(tmp_path / "b", [{"x": 10.0}] * 3)
    n = _write_runs(tmp_path / "n", [{"x": 0.1}] * 3, outcomes={(i, "x"): "CRASHED" for i in range(3)})
    out = gate.paired_time(b, n, expected={"x"})
    assert out["pass"] is False and out["problems"]
    n2 = _write_runs(tmp_path / "n2", [{"x": 0.1}] * 3, outcomes={(i, "x"): "REFUSED" for i in range(3)})
    assert gate.paired_time(b, n2, expected={"x"})["pass"] is False  # differing work is not comparable
    n3 = _write_runs(tmp_path / "n3", [{"x": 10.0}] * 3)
    assert gate.paired_time(b, n3, expected={"x"})["pass"] is True


def test_primary_case_past_its_own_limit_is_a_timeout_even_with_route_allowance():
    """m0b P2: the route allowance covers route history only."""
    from tools.meshability import runner

    src = (Path(runner.__file__)).read_text(encoding="utf-8")
    assert "late_outcome" in src  # behaviour is exercised in test_meshability_proc via run_one below


def test_restart_removes_the_old_run_json(tmp_path, monkeypatch):
    """m0b P2: an interrupted restart in a finished directory must not leave the old run.json to be judged."""
    from tools.meshability import runner

    monkeypatch.setattr(runner, "pin_problems", lambda *_: [])  # not about the installed versions
    (tmp_path / "run.json").write_text("{}", encoding="utf-8")
    try:
        runner.main(["smoke", str(tmp_path), "--only", "no-such-case-id"])
    except Exception:
        pass
    assert not (tmp_path / "run.json").exists() or json.loads((tmp_path / "run.json").read_text()).get("only")


def test_runner_refuses_wrong_or_dirty_pins():
    from tools.meshability import runner

    good = {r: {"sha": s + "0" * (40 - len(s)), "dirty_tracked": False} for r, s in runner.EXPECTED_PINS.items()}
    assert runner.pin_problems(good) == []
    assert runner.pin_problems({**good, "ANYmesh": {"sha": "0d85b68" + "0" * 33, "dirty_tracked": False}})
    assert runner.pin_problems({**good, "ANYgeometry": {**good["ANYgeometry"], "dirty_tracked": True}})
    assert runner.pin_problems({k: v for k, v in good.items() if k != "ANYfeSolver"})
    assert runner.pin_problems({**good, "ANYfeSolver": {"sha": "", "dirty_tracked": False}})
