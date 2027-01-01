"""Warnings beside a result that passes (owner, 2026-12-28): close to the limit with one row of elements, and stress concentration."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from anyfem.panel_buckling import NEAR_LIMIT, UNCERTAIN, PanelFrame, PanelLoads, _result, _warnings, check_panels, combined, stress_breaks
from test_panel_buckling import bent_plate

NEAR, LINEAR, CONCENTRATION = "close to the limit with one element between stiffeners", "close to the limit with linear elements", "stress concentration"
MORE = "close to the limit with this mesh"


def side_by_side(seed, turned=False, thickness=(.01, .01), step=0., gap=0., shift=0.):
    """Two panels with a common long side, somewhere in space, under one linear stress field; ``step`` is added in the second panel to the
    stress across the side.  The field is given as force per width."""
    rng = np.random.default_rng(seed)
    one, two, up = np.linalg.qr(rng.normal(size=(3, 3)))[0].T
    up = np.cross(one, two)
    start, constant, gradient = rng.normal(size=3), rng.normal(size=(2, 2)), rng.normal(size=(2, 2, 2))
    constant, gradient = constant + constant.T, gradient + gradient.transpose(1, 0, 2)
    first = PanelFrame(start, one, two, up, 3., .7)
    corner = start + one * shift + two * (.7 + gap)
    second = PanelFrame(corner + one * 3, two, -one, up, .9, 3.) if turned else PanelFrame(corner + one * 3 + two * .9, -one, -two, up, 3., .9)
    stress, slopes = np.zeros((3, 2, 1)), np.zeros((4, 2, 2, 1))
    for number, (frame, thick) in enumerate(zip((first, second), thickness)):
        axes = np.array([[frame.along @ one, frame.along @ two], [frame.across @ one, frame.across @ two]])
        middle = frame.origin + frame.along * frame.length / 2 + frame.across * frame.width / 2 - start
        place = np.array([middle @ one, middle @ two])
        extra = np.array([[0, 0], [0, step * number * thick]])
        for at, target in ((constant + gradient @ place + extra, stress[:, number, 0]),
                           (gradient @ axes[0] * frame.length, slopes[:3, 0, number, 0]), (gradient @ axes[1] * frame.width, slopes[:3, 1, number, 0])):
            own = axes @ at @ axes.T / thick
            target[:] = own[0, 0], own[1, 1], own[0, 1]
    loads = PanelLoads(*stress, np.zeros((2, 1)), slopes, ((), ()))
    return SimpleNamespace(panels=tuple(SimpleNamespace(thickness=thick) for thick in thickness)), (first, second), loads


def own_stress(loads, number):
    one, two, shear = loads.along[number, 0], loads.across[number, 0], loads.shear[number, 0]
    return np.sqrt(one ** 2 - one * two + two ** 2 + 3 * shear ** 2)


@pytest.mark.parametrize("turned", [False, True])
@pytest.mark.parametrize("thickness", [(.01, .01), (.01, .016)])
@pytest.mark.parametrize("seed", range(4))
def test_a_stress_that_goes_on_has_no_break(seed, turned, thickness):
    assert stress_breaks(*side_by_side(seed, turned, thickness)) == pytest.approx(np.zeros((2, 1)), abs=1e-9)
    found, frames, loads = side_by_side(seed, turned, thickness, step=3.)
    second = 0. if turned else 3. / own_stress(loads, 1)                         # the side is an end of the panel that is turned
    assert stress_breaks(found, frames, loads)[:, 0] == pytest.approx([3. * thickness[1] / thickness[0] / own_stress(loads, 0), second])


@pytest.mark.parametrize("change", [dict(gap=.1), dict(shift=3.), dict(shift=-3.)])
def test_panels_that_do_not_share_a_side_do_not_count(change):
    assert not stress_breaks(*side_by_side(1, step=3., **change)).any()


def test_the_largest_break_along_the_side_counts():
    found, frames, loads = side_by_side(1)
    loads.along[:] = loads.shear[:] = loads.slopes[:] = 0
    loads.across[:] = 50
    loads.slopes[1, 0, :, 0] = 60, 60                       # the two frames run in opposite directions: 0 in the middle, 60 at the ends
    assert stress_breaks(found, frames, loads)[:, 0] == pytest.approx([1.2, 1.2])


def test_a_case_without_a_stress_does_not_hide_the_break_in_another_one():
    found, frames, loads = side_by_side(1)
    loads.along[:] = loads.shear[:] = loads.slopes[:] = 0
    loads.across[:, 0] = 50, 80
    two = combined(loads, [[1.], [2.]])
    two.along[1, 1] = np.nan
    breaks = stress_breaks(found, frames, two)
    assert breaks[:, 0] == pytest.approx(stress_breaks(found, frames, loads)[:, 0]) and breaks[0, 0] == pytest.approx(.6)
    assert np.isfinite(breaks).all()


def test_a_corner_that_touches_a_side_is_no_shared_side():
    found, (one, _two), loads = side_by_side(1)
    turned = PanelFrame(one.origin + 1.5 * one.along + .7 * one.across, (one.along + one.across) / np.sqrt(2), (one.across - one.along) / np.sqrt(2), one.normal, 2., .9)
    loads.slopes[:] = 0
    loads.across[:, 0], loads.along[1, 0] = (50, 100), 100
    assert not stress_breaks(found, (one, turned), loads).any()


def test_part_of_a_side_is_enough():
    assert (stress_breaks(*side_by_side(1, step=3., shift=1.)) > 0).all()


def test_a_neighbour_that_is_not_known_gives_no_break():
    found, frames, loads = side_by_side(1, step=3.)
    assert not stress_breaks(found, (frames[0], None), loads).any()
    loads.along[1] = np.nan
    assert not stress_breaks(found, frames, loads).any()


def test_a_panel_in_another_plane_is_no_neighbour():
    found, (one, two), loads = side_by_side(1, step=3.)
    up = two.normal
    assert not stress_breaks(found, (one, replace(two, origin=two.origin + .01 * up)), loads).any()


@pytest.mark.parametrize("use, one_row, linear, broken, expected", [
    (.949, True, True, 0., ()), (.95, True, True, 0., (NEAR,)), (1., True, True, 0., (NEAR,)), (1.001, True, True, 5., ()),
    (.899, True, False, 0., ()), (.9, True, False, 0., (NEAR,)), (.949, False, False, 0., ()), (.95, False, False, 0., (MORE,)), (1., False, False, 0., (MORE,)), (1.001, False, False, 0., ()), (.949, False, True, 0., ()), (.95, False, True, 0., (LINEAR,)),
    (.8, True, True, .24, ()), (.8, True, True, .26, (CONCENTRATION,)), (.8, False, False, .26, (CONCENTRATION,)), (.8, False, True, .26, (CONCENTRATION,)),
    (.98, True, False, .1, (NEAR, CONCENTRATION)), (0., True, True, 1e9, ()), (float("inf"), True, True, 1., ())])
def test_when_there_is_a_warning(use, one_row, linear, broken, expected):
    made = _warnings(use, one_row, linear, broken)
    assert len(made) == len(expected) and all(text.startswith(start) for text, start in zip(made, expected))


@pytest.mark.parametrize("use, expected", [(.1, (UNCERTAIN,)), (.96, (UNCERTAIN, NEAR)), (1.3, (UNCERTAIN,)), (float("inf"), (UNCERTAIN,))])
def test_one_row_of_3_node_triangles_always_has_its_warning(use, expected):
    """Whatever the usage factor (owner, 2026-12-30)."""
    made = _warnings(use, True, True, 0., True)
    assert len(made) == len(expected) and all(text.startswith(start) for text, start in zip(made, expected))
    assert "NOT RELIABLE" in UNCERTAIN and "6.48" in UNCERTAIN


@pytest.mark.parametrize("linear, first", [(True, .95), (False, .90)])
def test_a_warning_changes_nothing_in_the_result(linear, first, monkeypatch):
    project, found, frames, loads, number = bent_plate(1., width=.6)
    assert loads.one_row >= {number} and number not in loads.linear
    loads = replace(loads, linear=frozenset({number} if linear else ()))
    factors = np.linspace(.1, 3., 150)
    results = check_panels(project, found, frames, combined(loads, factors[:, None]))[number]
    monkeypatch.setattr("anyfem.panel_buckling.NEAR_LIMIT", dict.fromkeys(NEAR_LIMIT, 2.))
    monkeypatch.setattr("anyfem.panel_buckling.stress_breaks", lambda _found, _frames, given: np.zeros(given.along.shape))
    plain = check_panels(project, found, frames, combined(loads, factors[:, None]))[number]
    assert [replace(item, warnings=()) for item in results] == [replace(item, warnings=()) for item in plain]
    near = [any(text.startswith(NEAR) for text in item.warnings) for item in results]
    assert near == [first <= item.use <= 1 for item in results] and any(near) and not all(near)
    assert not any(item.warnings for item in plain)


@pytest.mark.parametrize("size, order, rows", [(.2, "linear", 3), (1., "linear", 1), (.2, "quadratic", 3), (1., "quadratic", 1)])
def test_linear_elements_with_more_rows_have_the_warning_and_no_addition(size, order, rows):
    project, found, frames, loads, number = bent_plate(size, width=.6, order=order)
    assert (number in loads.four_nodes) == (order == "linear") and (number in loads.one_row) == (rows == 1) and (number in loads.linear) == (order == "linear" and rows == 1)
    results = check_panels(project, found, frames, combined(loads, np.linspace(.1, 3., 150)[:, None]))[number]
    first, text = {("linear", 1): (.95, NEAR), ("linear", 3): (.95, LINEAR), ("quadratic", 1): (.90, NEAR), ("quadratic", 3): (.95, MORE)}[order, rows]
    warned = [any(item.startswith(text) for item in result.warnings) for result in results]
    assert warned == [first <= result.use <= 1 for result in results]
    assert any(warned) and all((result.before is None) == (number not in loads.linear) for result in results)


@pytest.mark.parametrize("linear", [False, True])
@pytest.mark.parametrize("use", [.8, .95, 1.2])
def test_a_warning_of_the_check_itself_goes_on(use, linear):
    """ANYbuckling warns when the pressure is close to the limit p0 of RP-C201 (7.8).  An older one has no warnings."""
    made = SimpleNamespace(status="calculated", uf=use, governing="x", checks={}, inputs={"stiffener": None}, refusals=(), notes=(), not_checked=(),
                           edition="", readings={}, clause="")
    names = {None: ""}
    old = _result(0, "case", made, names, linear=linear, one_row=linear)
    made.warnings = ("the pressure is close",)
    new = _result(0, "case", made, names, linear=linear, one_row=linear)
    text = "the pressure is close" + (" (before the 10% are added)" if linear else "")
    assert new.use == old.use
    if use * (1.1 if linear else 1) <= 1:
        assert new.warnings == old.warnings + (text,) and new.notes == old.notes
    else:
        assert new.notes == old.notes + (text,) and not new.warnings
