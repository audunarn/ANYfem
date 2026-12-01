"""Outcome typing in the meshability case runner (tools/meshability/run_case.py)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

pytest.importorskip("anymesher")

from tools.meshability import run_case  # noqa: E402


def _raised(error):
    try:
        raise error
    except Exception as caught:  # keep the traceback
        return caught


def test_quad_first_t3_rejection_is_g1():
    """r1 P1-6: the class lives in anymesher.quad.validate; a T3 publication refusal is G1."""
    from anymesher.quad.validate import QuadQualityRejected

    assert run_case.classify(QuadQualityRejected("T3 cell 7 'face 3': minimum angle 11.3 < 15"), "mesh") == "G1"


def test_build_authority_refusals_are_g3():
    from anyfem.model.project import ProjectError

    for text in ("qualified S3 mesh authority is missing structural preparation",
                 "qualified S3 mesh authority has a malformed preparation record",
                 "qualified S3 mesh admission failed: x"):
        assert run_case.classify(ProjectError(text), "solve") == "G3"
    assert run_case.classify(ProjectError("singular stiffness"), "solve") == "solve"


def test_harness_defects_are_not_product_refusals():
    """r1 P1-5: an exception raised in harness code is a harness defect."""
    try:  # a ValueError raised inside tools/meshability (unknown local refinement keyword)
        run_case.refinements_for({"local": "bogus", "size": 1.0}, SimpleNamespace(thickness=0.01))
    except ValueError as error:
        assert run_case.raised_in_harness(error)
    else:
        raise AssertionError("refinements_for accepted an unknown keyword")
    assert not run_case.raised_in_harness(_raised(KeyError("x")))  # raised here, in tests/, not in the harness
    assert not run_case.raised_in_harness(_raised(run_case.PostRefusal("recovery missing")))

    def product_like():
        import anymesher.errors
        raise anymesher.errors.MeshError("from the product")

    try:
        product_like()
    except Exception as error:
        # raised in this test module (not tools/meshability): not a harness defect
        assert not run_case.raised_in_harness(error)


class _Element:
    def __init__(self):
        self.thickness = 0.01
        self.node_ids = (1, 2, 3)


def _solution(stresses):
    def recover(**_):
        return SimpleNamespace(element_stresses=stresses)

    built = SimpleNamespace(fe_model=SimpleNamespace(mesh=SimpleNamespace(elements={1: _Element(), 2: _Element()})))
    return SimpleNamespace(stresses=recover), built


def _surfaces(value):
    return {f"global_{a}_{s}": [value] for a in ("xx", "yy", "zz", "xy", "yz", "xz") for s in ("top", "bot")}


def test_incomplete_or_nonfinite_recovery_is_a_post_refusal():
    """r1 P1-9: missing or NaN recovery never yields a finite peak."""
    solution, built = _solution({1: _surfaces(1.0)})
    with pytest.raises(run_case.PostRefusal):
        run_case.element_peaks(solution, built)
    solution, built = _solution({1: _surfaces(1.0), 2: _surfaces(math.nan)})
    with pytest.raises(run_case.PostRefusal):
        run_case.element_peaks(solution, built)
    solution, built = _solution({1: _surfaces(1.0), 2: _surfaces(2.0)})
    peaks = run_case.element_peaks(solution, built)
    assert peaks[2] > peaks[1] > 0.0
