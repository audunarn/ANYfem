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


def test_only_product_calls_become_refusals():
    """r2 item 5 and P2: a numpy error inside harness code is a harness defect; a typed product refusal at the
    cut stage stays a refusal."""
    import numpy as np

    with pytest.raises(ValueError) as numpy_error:
        np.histogram([1.0], bins=[2.0, 1.0])  # invalid bins raise inside NumPy, as a harness bug would
    assert run_case.outcome_of(numpy_error.value, "mesh")[:2] == ("CRASHED", "harness")
    from anyfem.submodel import SubmodelError

    def cut():
        raise SubmodelError("CUT_BEAMS_UNSUPPORTED", "beams cross the cut")

    with pytest.raises(run_case.ProductError) as caught:
        run_case.product("cut", cut)
    outcome, gate, error = run_case.outcome_of(caught.value, "cut")
    assert outcome == "REFUSED" and isinstance(error, SubmodelError)


def test_build_admission_refusals_are_g3_by_function():
    """r2 item 6: any refusal raised by ANYfem's qualified-S3 build admission is G3, whatever its text."""
    from anyfem.model.project import ProjectError

    namespace = {"ProjectError": ProjectError}
    code = compile("def _qualified_s3_owner_normals():\n    raise ProjectError('owner normal is not unit')\n",
                   "C:/x/anyfem/solve/build.py", "exec")
    exec(code, namespace)
    with pytest.raises(ProjectError) as raised:
        namespace["_qualified_s3_owner_normals"]()
    assert run_case.classify(raised.value, "solve") == "G3"


def test_partial_or_empty_recovery_is_a_post_refusal():
    """r2 item 9: one non-finite surface, a missing component or an empty array refuses."""
    good = _surfaces(1.0)
    bad_bottom = dict(good, **{f"global_{a}_bot": [math.nan] for a in ("xx", "yy", "zz", "xy", "yz", "xz")})
    missing = {k: v for k, v in good.items() if k != "global_xy_top"}
    empty = dict(good, global_xx_top=[])
    for second in (bad_bottom, missing, empty):
        solution, built = _solution({1: good, 2: second})
        with pytest.raises(run_case.PostRefusal):
            run_case.element_peaks(solution, built)


def test_mesh_request_errors_in_harness_code_crash():
    """r3 P2: building the mesh request is harness code; only generate_mesh itself is a product call."""
    with pytest.raises(KeyError) as missing:
        run_case.mesh_once(SimpleNamespace(generate_mesh=None), {}, [], strategy="auto", strict=True)
    assert run_case.outcome_of(missing.value, "mesh")[:2] == ("CRASHED", "harness")


def _raise_from(function, filename, message):
    from anyfem.model.project import ProjectError

    namespace = {"ProjectError": ProjectError}
    exec(compile(f"def {function}():\n    raise ProjectError({message!r})\n", filename, "exec"), namespace)
    with pytest.raises(ProjectError) as raised:
        namespace[function]()
    return raised.value


def test_g3_is_limited_to_the_qualified_s3_checks_and_covers_parent_solves():
    """r3 P2: a non-S3 shell assembly error is a solve refusal; an S3 authority refusal in a parent solve is G3."""
    build = "C:/x/anyfem/solve/build.py"
    assert run_case.classify(_raise_from("_add_shells", build, "face 3 has no plate section"), "solve") == "solve"
    s3 = _raise_from("_qualified_s3_owner_normals", build, "owner normal is not unit")
    assert run_case.classify(s3, "parent_solve") == "G3"


def test_mismatched_or_non_numeric_recovery_is_a_post_refusal():
    """r3 P2: all twelve components share one shape; non-numeric values refuse."""
    good = _surfaces(1.0)
    two_bottom = dict(good, **{f"global_{a}_bot": [1.0, 2.0] for a in ("xx", "yy", "zz", "xy", "yz", "xz")})
    text = dict(good, global_xx_top=["abc"])
    for second in (two_bottom, text):
        solution, built = _solution({1: good, 2: second})
        with pytest.raises(run_case.PostRefusal):
            run_case.element_peaks(solution, built)
