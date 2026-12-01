"""The meshability regression gate (tools/meshability/compare.py, plan 2.5) on synthetic records."""

from __future__ import annotations

import json
import math

import pytest

from tools.meshability import compare as gate


def rec(cid, outcome="OK", peak=100.0, zone=90.0, digest="d1", gate_id=None, reference=None):
    r = {"id": cid, "outcome": outcome, "spec": {"id": cid, "product": True}, "timing_s": {"total": 1.0}}
    if outcome == "OK":
        r.update(solve_digest=digest, results={"peak_vm": peak, "zone_peak_vm": zone, "hotspot": None,
                                                "reference": reference})
    else:
        r["gate"] = gate_id
    return r


def run(*records):
    return {r["id"]: r for r in records}


def rules(failures):
    return sorted(f["rule"] for f in failures)


def test_identical_runs_pass():
    base = run(rec("a"), rec("b", outcome="REFUSED", gate_id="G1"))
    failures, _ = gate.compare(base, json.loads(json.dumps(base)))
    assert failures == []


def test_ok_case_may_not_become_refused_timed_out_or_missing():
    base = run(rec("a"), rec("b"), rec("c"))
    new = run(rec("a", outcome="REFUSED", gate_id="G2"), rec("b", outcome="TIMEOUT"))
    failures, _ = gate.compare(base, new)
    assert rules(failures) == ["coverage", "outcome", "outcome"]


def test_newly_ok_case_is_a_note_not_a_failure():
    failures, notes = gate.compare(run(rec("a", outcome="REFUSED", gate_id="G1")), run(rec("a")))
    assert failures == [] and notes[0]["note"] == "newly OK"


def test_same_digest_allows_only_round_off():
    base = run(rec("a", peak=100.0))
    assert gate.compare(base, run(rec("a", peak=100.0 * (1 + 5e-10))))[0] == []
    failures, _ = gate.compare(base, run(rec("a", peak=100.0 * (1 + 1e-6))))
    assert rules(failures) == ["drift_same_digest"]


def test_changed_digest_drift_over_one_percent_fails_unless_accepted():
    base = run(rec("a", zone=90.0))
    new = run(rec("a", zone=90.0 * 1.02, digest="d2"))
    failures, _ = gate.compare(base, new)
    assert rules(failures) == ["drift"]
    failures, notes = gate.compare(base, new, accept={"a": {"size": "+2 %", "reason": "test"}})
    assert failures == [] and notes[0]["accepted"]["size"] == "+2 %"
    failures, notes = gate.compare(base, run(rec("a", zone=90.0 * 1.005, digest="d2")))
    assert failures == [] and "within 1 %" in notes[0]["note"]


def test_finite_metric_must_stay_finite():
    failures, _ = gate.compare(run(rec("a")), run(rec("a", zone=math.nan, digest="d2")))
    assert rules(failures) == ["metric"]


def test_drift_is_defined_at_zero_base():
    base = run(rec("a", peak=0.0, zone=0.0, reference=1.0e8))
    failures, _ = gate.compare(base, run(rec("a", peak=0.0, zone=1.0, digest="d2")))
    assert failures == []  # 1 Pa over the 1e-6 x 1e8 = 100 Pa floor is exactly 1 %: at the limit, not over
    failures, _ = gate.compare(base, run(rec("a", peak=0.0, zone=1000.0, digest="d2")))
    assert rules(failures) == ["drift"]


def test_paired_time_uses_medians_and_ten_percent(tmp_path):
    def write(parent, name, times):
        d = parent / name / "cases"
        d.mkdir(parents=True)
        for cid, t in times.items():
            (d / f"{cid}.json").write_text(json.dumps({"id": cid, "timing_s": {"total": t}}), encoding="utf-8")
        return d.parent

    b = [write(tmp_path / "b", f"r{i}", {"x": t}) for i, t in enumerate((10.0, 10.0, 50.0))]
    n = [write(tmp_path / "n", f"r{i}", {"x": t}) for i, t in enumerate((10.9, 11.0, 1.0))]
    out = gate.paired_time(b, n)
    assert out["base_s"] == pytest.approx(10.0) and out["new_s"] == pytest.approx(10.9) and out["pass"] is True
    n2 = [write(tmp_path / "n2", f"r{i}", {"x": 11.5}) for i in range(3)]
    assert gate.paired_time(b, n2)["pass"] is False


def test_determinism_requires_identical_digests_and_values():
    a = run(rec("a"), rec("b", outcome="REFUSED", gate_id="G1"))
    assert gate.determinism(a, json.loads(json.dumps(a))) == []
    b = run(rec("a", digest="d2"), rec("b", outcome="REFUSED", gate_id="G2"))
    assert sorted(p["field"] for p in gate.determinism(a, b)) == ["gate", "solve_digest"]


def test_multi_toe_hotspots_are_compared_per_toe():
    def toe(cid, deck):
        r = rec(cid)
        r["results"]["hotspot"] = {"Port deck": {"value_mpa": deck}, "Port bulkhead": {"value_mpa": -17.0}}
        return r

    assert gate.compare(run(toe("a", 67.7)), run(toe("a", 67.7)))[0] == []
    failures, _ = gate.compare(run(toe("a", 67.7)), run(toe("a", 67.7 * (1 + 1e-6))))
    assert [(f["rule"], f["metric"]) for f in failures] == [("drift_same_digest", "hotspot:Port deck")]
