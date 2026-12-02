"""D2-2 slice B: shell result-axes transform core (``anyfem.post.result_axes``).

Oracles are built by hand in known frames: the side normal of a plate on a
sheet is its drawing normal (F10: the plane normal with its largest absolute
world component positive), so the expected frame a1 = unit(r - (r.n) n),
a2 = n x a1 is computed here without the module.  The record's tensors are
replaced by hand-built ones (the transform reads them as stored, A'').
"""

from __future__ import annotations

import copy
import dataclasses
import math

import numpy as np
import pytest

from anyfem import Project, pinned, solve_linear_static, steel
from anyfem.model.formulations import ShellFormulationPolicy
from anyfem.post import result_axes as ra
from anyfem.post.result_axes import (
    AxesOverride,
    AxesRule,
    ResultAxesDefinition,
    ResultAxesRefusal,
    evaluate_result_axes,
)
from anyfem.post.result_axes_binding import bind_shell_axes_record
from anyfem.post.shell_axes_record import recover_shell_axes_record

THICKNESS = 0.008
SQUARE = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)]
WARPED = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.15), (0.0, 1.0, 0.0)]
IDENTITY = {"model_hash": "model-a"}
SIN_BAND = math.sin(math.radians(10.0))


def _rotation(seed: int) -> np.ndarray:
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    return q if np.linalg.det(q) > 0 else -q


def _plate_project(points, *, sheet=True, policy=None, faces=1, second=None):
    project = Project(name="result axes")
    project.add_material(steel("S355", THICKNESS))
    project.add_plate_section("plate", thickness=THICKNESS, material="S355")
    geometry = project.geometry
    ids = geometry.add_points(list(points) + list(second or []))
    loop = geometry.add_polyline(ids[:4], close=True)
    face_ids = [geometry.add_face(loop)]
    if second is not None:  # a second plate sharing edge ids[1]-ids[2]
        tail = geometry.add_polyline([ids[2], ids[5], ids[4], ids[1]])
        face_ids.append(geometry.add_face([loop[1]] + tail))
    for k, face in enumerate(face_ids):
        if sheet:
            geometry.add_sheet((face,), name=f"plate {k}")
        project.assign_plate(face, "plate")
    for edge in (loop[0], loop[2], loop[3]):
        project.add_support(pinned(project.edge(edge)))
    for face in face_ids:
        project.load_case().add_pressure(project.face(face), 1.0e3)
    project.shell_formulation_policy = policy or ShellFormulationPolicy.current_default()
    return project, face_ids


def _bound(project, size=0.25, **mesh_options):
    mesh = project.generate_mesh(size, **mesh_options)
    solution = solve_linear_static(project, mesh=mesh)
    record = recover_shell_axes_record(solution.built.fe_model, np.asarray(solution.displacements, float))
    return bind_shell_axes_record(record, mesh, project.shell_formulation_policy,
                                  {int(face): THICKNESS for face in mesh.elements_of_face})


def _evaluate(bound, project, definition=None):
    return evaluate_result_axes(bound, project.geometry, definition or ResultAxesDefinition(),
                                result_identity=IDENTITY, current_model_hash=IDENTITY["model_hash"])


def _with(bound, **columns):
    record = copy.deepcopy(dict(bound.record))
    record.update(columns)
    return dataclasses.replace(bound, record=record)


def _drawing_normal(normal):
    normal = np.asarray(normal, float) / np.linalg.norm(normal)
    return normal if normal[np.argmax(np.abs(normal))] > 0 else -normal


@pytest.fixture(scope="module")
def flat():
    project, faces = _plate_project(SQUARE)
    return project, faces, _bound(project)


@pytest.fixture(scope="module")
def rotated():
    rotation = _rotation(7)
    points = [tuple(rotation @ np.asarray(p)) for p in SQUARE]
    project, faces = _plate_project(points)
    return project, faces, _bound(project), rotation


# ----------------------------------------------------------------- oracles
def _hand_built(bound, n_side, reference, seed=3):
    """Replace the record's tensors with hand-built ones in the expected frame;
    return the new bound and the expected components per station."""

    record = bound.record
    rng = np.random.default_rng(seed)
    d = np.asarray(record["membrane_basis_normals"], float)
    n_s = d.shape[0]
    s = np.sign(d @ n_side)
    assert np.all(s != 0)
    nu = s[:, None] * d / np.linalg.norm(d, axis=1)[:, None]
    a1 = reference - (nu @ reference)[:, None] * nu
    a1 /= np.linalg.norm(a1, axis=1)[:, None]
    a2 = np.cross(nu, a1)
    n_c, m_c, q_c = (rng.normal(scale=1e5, size=(n_s, 3)) for _ in range(3))
    residual = rng.normal(scale=1e2, size=n_s)

    def tensor(c):
        outer = lambda u, v: np.einsum("si,sj->sij", u, v)
        return (c[:, 0, None, None] * outer(a1, a1) + c[:, 1, None, None] * outer(a2, a2)
                + c[:, 2, None, None] * (outer(a1, a2) + outer(a2, a1)))

    membrane = tensor(n_c)
    bending = s[:, None, None] * tensor(m_c)        # stored in the element's own director convention
    shear = s[:, None] * (q_c[:, :1] * a1 + q_c[:, 1:2] * a2) + residual[:, None] * d
    new = _with(bound, membrane_tensors=membrane, bending_tensors=bending, shear_vectors=shear)
    return new, n_c, m_c, q_c[:, :2], residual, a1, a2, nu


def _close(actual, expected, scale):
    assert np.max(np.abs(actual - expected)) <= 1e-14 * scale, np.max(np.abs(actual - expected)) / scale


def test_hand_built_tensors_on_a_rotated_plate_are_recovered(rotated):
    project, _faces, bound, rotation = rotated
    n_side = _drawing_normal(rotation @ np.array([0.0, 0.0, 1.0]))
    reference = np.array([1.0, 0.0, 0.0])
    assert np.linalg.norm(np.cross(reference, n_side)) >= SIN_BAND  # rung 0 admissible
    new, n_c, m_c, q_c, residual, a1, a2, nu = _hand_built(bound, n_side, reference)
    ev = _evaluate(new, project)
    assert set(ev.refusal) == {""}
    assert set(ev.side_source) == {"drawing-plane"} and set(ev.rung) == {0}
    _close(ev.a1, a1, 1.0)
    _close(ev.a2, a2, 1.0)
    _close(ev.nu, nu, 1.0)
    _close(ev.membrane, n_c, 1e5)
    _close(ev.bending, m_c, 1e5)
    _close(ev.shear, q_c, 1e5)
    _close(ev.shear_residual, residual, 1e5)
    t = THICKNESS
    _close(ev.membrane_stress(), n_c / t, 1e5 / t)
    _close(ev.bending_stress(), 6.0 * m_c / t ** 2, 6e5 / t ** 2)
    _close(ev.shear_stress(), q_c / t, 1e5 / t)


def test_a_plate_normal_to_x_falls_back_to_y_for_the_whole_group():
    points = [(0.0, y, z) for (y, z, _x) in SQUARE]  # the plane x = 0
    project, _faces = _plate_project(points)
    bound = _bound(project)
    n_side = np.array([1.0, 0.0, 0.0])
    new, n_c, m_c, q_c, residual, a1, *_ = _hand_built(bound, n_side, np.array([0.0, 1.0, 0.0]))
    ev = _evaluate(new, project)
    assert set(ev.refusal) == {""} and set(ev.rung) == {1}
    assert ev.group_rung_sines[0][0] < SIN_BAND <= ev.group_rung_sines[0][1]
    _close(ev.a1, a1, 1.0)
    _close(ev.membrane, n_c, 1e5)
    _close(ev.bending, m_c, 1e5)
    _close(ev.shear, q_c, 1e5)


def test_director_reversal_with_the_elements_own_sign_gives_identical_output(rotated):
    project, _faces, bound, rotation = rotated
    n_side = _drawing_normal(rotation @ np.array([0.0, 0.0, 1.0]))
    bound = _hand_built(bound, n_side, np.array([1.0, 0.0, 0.0]))[0]  # a nonzero shear residual (Codex r1 #10)
    record = bound.record
    assert np.max(np.abs(_evaluate(bound, project).shear_residual)) > 1.0
    flipped ={f"{fam}_basis_normals": -np.asarray(record[f"{fam}_basis_normals"]) for fam in ra.FAMILIES}
    flipped["bending_tensors"] = -np.asarray(record["bending_tensors"])
    flipped["shear_vectors"] = -np.asarray(record["shear_vectors"])
    ev = _evaluate(bound, project)
    rev = _evaluate(_with(bound, **flipped), project)
    assert set(ev.refusal) == set(rev.refusal) == {""}
    assert np.array_equal(rev.side_sign, -ev.side_sign)
    for name in ("a1", "a2", "nu", "membrane", "bending", "shear", "shear_residual", "group", "rung", "min_sine"):
        a, b = getattr(ev, name), getattr(rev, name)
        scale = max(1.0, float(np.max(np.abs(a))))
        assert np.max(np.abs(a - b)) <= 1e-15 * scale, name


def test_values_on_a_real_solution_are_finite_and_frames_orthonormal(flat):
    project, _faces, bound = flat
    ev = _evaluate(bound, project)
    assert set(ev.refusal) == {""}
    for name in ("membrane", "bending", "shear", "shear_residual"):
        assert np.all(np.isfinite(getattr(ev, name)))
    frame = np.stack((ev.a1, ev.a2, ev.nu), axis=2)
    assert np.max(np.abs(np.einsum("sji,sjk->sik", frame, frame) - np.eye(3))) <= 1e-14
    # pressure on a flat plate: the in-plane residual of Q along nu is zero to rounding
    assert np.max(np.abs(ev.shear_residual)) <= 1e-9 * np.max(np.abs(ev.shear))


# ----------------------------------------------------------------- groups and rungs
def test_coplanar_plates_share_a_group_and_a_fold_splits_it():
    for second, expected in (([(2.0, 0.0, 0.0), (2.0, 1.0, 0.0)], 1), ([(1.0, 0.0, 1.0), (1.0, 1.0, 1.0)], 2)):
        project, faces = _plate_project(SQUARE, sheet=False, second=second)
        ev = _evaluate(_bound(project), project)
        assert set(ev.refusal) == {""}
        assert len(set(ev.group.tolist())) == expected
        for face in faces:  # a face never splits
            assert len(set(ev.group[ev.face == face].tolist())) == 1


def test_a_reversed_winding_does_not_split_a_group(flat):
    project, _faces, bound = flat
    record = bound.record
    offsets = np.asarray(record["station_offsets"])
    half = len(offsets) // 2
    flip = np.zeros(offsets[-1], dtype=bool)
    flip[offsets[half]:] = True  # the second half of the elements wound the other way
    columns = {}
    for fam in ra.FAMILIES:
        normals = np.asarray(record[f"{fam}_basis_normals"]).copy()
        normals[flip] *= -1
        columns[f"{fam}_basis_normals"] = normals
    ev = _evaluate(_with(bound, **columns), project)
    assert set(ev.refusal) == {""}
    assert len(set(ev.side_sign.tolist())) == 2 and set(ev.group.tolist()) == {0}


def test_warped_saddle_reference_parallel_to_a_centre_director_moves_the_whole_group():
    """Design section 6 counterexample: the reference is parallel to an element's
    centre director but not to its station directors.  Rung selection runs over
    every station normal of the group, so the whole group refuses rung 0 and
    takes rung 1, deterministically."""

    project, _faces = _plate_project(WARPED, sheet=False)
    bound = _bound(project)
    assert "e4pl-warped-unreferenced" in set(bound.rules)
    mesh = bound.mesh
    eid = int(bound.element_ids[0])
    corners = np.array([mesh.nodes[n] for n in mesh.quads[eid]], float)
    centre = np.cross(corners[2] - corners[0], corners[3] - corners[1])
    centre /= np.linalg.norm(centre)
    offsets = np.asarray(bound.record["station_offsets"])
    stations = np.asarray(bound.record["membrane_basis_normals"])[offsets[0]:offsets[1]]
    sines = np.linalg.norm(np.cross(centre, stations), axis=1)
    assert np.all(sines > 0)  # not parallel to any station director
    definition = ResultAxesDefinition(AxesRule(reference=tuple(centre), fallbacks=((1.0, 0.0, 0.0),)))
    ev = _evaluate(bound, project, definition)
    again = _evaluate(bound, project, definition)
    assert set(ev.refusal) == {""} and set(ev.group.tolist()) == {0}
    assert set(ev.rung.tolist()) == {1}
    assert ev.group_rung_sines[0][0] < 1e-12  # the centre director is a consumed normal
    for name in ("rung", "group", "a1", "membrane"):
        assert np.array_equal(getattr(ev, name), getattr(again, name), equal_nan=True)
    # Codex r1 #3: a band below every station's sine; the centre still moves the whole group
    narrow = math.degrees(math.asin(float(sines.min()))) / 2.0
    definition = ResultAxesDefinition(AxesRule(reference=tuple(centre), fallbacks=((1.0, 0.0, 0.0),),
                                               band_deg=narrow))
    ev = _evaluate(bound, project, definition)
    assert set(ev.refusal) == {""} and set(ev.rung.tolist()) == {1}


def _cylinder_panel():
    """A 2 m radius panel whose du x dv points inward (negative sweep, Codex r1 #1)."""

    from anygeometry import OrientedEdge
    from anygeometry.surfaces import Cylinder

    project = Project(name="cylinder panel")
    project.add_material(steel("S355", THICKNESS))
    project.add_plate_section("plate", thickness=THICKNESS, material="S355")
    g = project.geometry
    surface = Cylinder((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), 2.0, 1.0, sweep_angle=-math.pi / 3)
    a, b, c, d = [g.add_point(*surface.evaluate(u, v)) for u, v in ((0, 0), (1, 0), (1, 1), (0, 1))]
    bottom, top = [g.add_point(*surface.evaluate(0.5, v)) for v in (0, 1)]
    edges = (g.add_arc(a, bottom, b), g.add_line(b, c), g.add_arc(c, top, d), g.add_line(d, a))
    face = g.add_face_from_loop(tuple(OrientedEdge(e, True) for e in edges), corners=(0, 1, 2, 3), surface=surface)
    project.assign_plate(face, "plate")
    for edge in edges[1::2]:
        project.add_support(pinned(project.edge(edge)))
    project.load_case().add_pressure(project.face(face), 1.0e3)
    project.shell_formulation_policy = ShellFormulationPolicy.current_default()
    return project, face, surface


def test_a_cylindrical_sheet_uses_its_outward_drawing_normal():
    project, face, _surface = _cylinder_panel()
    du, dv = project.geometry.face_derivatives_many(face, np.array([[0.5, 0.5]]))
    bound = _bound(project, size=0.3)
    ev = _evaluate(bound, project)
    assert set(ev.refusal) == {""}
    assert set(ev.side_source) == {"drawing-cylinder"}
    positions = np.asarray(bound.record["station_positions"])
    outward = positions * np.array([1.0, 1.0, 0.0])
    outward /= np.linalg.norm(outward, axis=1)[:, None]
    assert np.all(np.einsum("ij,ij->i", ev.nu, outward) > 0.9)
    # the face's own du x dv points inward here: the drawing normal, not the face, decides the side
    centre = positions.mean(axis=0) * np.array([1.0, 1.0, 0.0])
    assert float(np.cross(du[0], dv[0]) @ centre) < 0.0


def test_a_record_with_no_stations_returns_its_refusals(flat):
    project, _faces, bound = flat
    n_e = len(bound.element_ids)
    empty3 = np.zeros((0, 3))
    columns = {"station_offsets": np.zeros(n_e + 1, dtype=np.int64),
               "element_refusal": ["AXES_GEOMETRY_CONDITIONING"] * n_e,
               "element_refusal_reason": ["far from the origin"] * n_e,
               "station_positions": empty3, "shear_normal_components": np.zeros(0),
               "membrane_tensors": np.zeros((0, 3, 3)), "bending_tensors": np.zeros((0, 3, 3)),
               "shear_vectors": empty3}
    for fam in ra.FAMILIES:
        columns[f"{fam}_basis_normals"] = empty3
        columns[f"{fam}_certified"] = np.zeros(n_e, dtype=bool)
    ev = _evaluate(_with(bound, **columns), project)
    assert set(ev.refusal) == {"AXES_FORMULATION_NOT_QUALIFIED"}
    assert ev.membrane.shape == (0, 3)
    empty = {key: (np.zeros(1, dtype=np.int64) if key == "station_offsets" else value[:0])
             for key, value in bound.record.items() if isinstance(value, (list, tuple, np.ndarray))}
    none = dataclasses.replace(_with(bound, **empty), element_ids=np.zeros(0, dtype=np.int64),
                               node_counts=np.zeros(0, dtype=np.int64), rules=(), row_refusals=())
    ev = _evaluate(none, project)
    assert ev.refusal.shape == (0,) and ev.group_rung_sines == {}


def test_a_crease_at_the_shared_edge_splits_even_when_the_mean_normals_agree():
    """Codex r1 #5: two elements whose mean normals are both +z but whose normals
    where they meet differ by 40 deg must not join (unit test of check 9)."""

    up = np.array([0.0, 0.0, 1.0])
    tilt = lambda deg: np.array([math.sin(math.radians(deg)), 0.0, math.cos(math.radians(deg))])
    corners = [(0, 1, 2, 3), (1, 4, 5, 2)]          # they share corner edge 1-2 (local edge 1 and 3)
    normals = np.full((2, 4, 3), np.nan)
    normals[0] = [up, tilt(20.0), up, tilt(-20.0)]  # mean +z, +20 deg at the shared edge
    normals[1] = [up, tilt(20.0), up, tilt(-20.0)]  # mean +z, -20 deg at the shared edge (its local edge 3)
    cos_fold = math.cos(math.radians(ra.FOLD_LIMIT_DEG))
    groups = ra._continuity_groups(2, np.array([0, 1]), corners, np.zeros(2, dtype=np.int64), normals, cos_fold)
    assert groups.tolist() == [0, 1]
    normals[1, 3] = tilt(10.0)
    groups = ra._continuity_groups(2, np.array([0, 1]), corners, np.zeros(2, dtype=np.int64), normals, cos_fold)
    assert groups.tolist() == [0, 0]


def test_the_on_axis_tolerance_is_the_elements_own_extent(flat, monkeypatch):
    """Codex r1 #7: the tolerance follows the element size, not world coordinates."""

    project, _faces, bound = flat
    extents = []
    original = type(project.geometry.tolerance).effective_length

    def spy(self, extent):
        extents.append(float(extent))
        return original(self, extent)

    monkeypatch.setattr(type(project.geometry.tolerance), "effective_length", spy)
    rule = AxesRule(kind="cylindrical", axis_point=(0.5, 0.5, 5.0), axis_direction=(1.0, 0.0, 0.0))
    _evaluate(bound, project, ResultAxesDefinition(rule))
    element = 0.25 * math.sqrt(2.0)  # the largest corner distance of a 0.25 m quad
    assert any(abs(e - element) <= 1e-12 for e in extents)
    assert max(extents) < 10.0  # never a world-coordinate extent


def test_a_large_finite_reference_normalizes():
    """Codex r1 #8: the norm of a large finite vector must not overflow to zero."""

    rule = AxesRule(reference=(1e200, 0.0, 0.0), fallbacks=((0.0, 1e300, 1e300),)).validated()
    assert rule.reference == (1.0, 0.0, 0.0)
    assert np.allclose(rule.fallbacks[0], (0.0, math.sqrt(0.5), math.sqrt(0.5)), rtol=0, atol=4e-16)


def test_the_side_sign_is_kept_for_a_group_refused_after_check_8(flat):
    project, _faces, bound = flat
    ev = _evaluate(bound, project, ResultAxesDefinition(AxesRule(reference=(0.05, 0.0, 1.0))))
    assert set(ev.refusal) == {"AXES_REFERENCE_NEAR_NORMAL"}
    assert np.all(np.abs(ev.side_sign) == 1)


# ----------------------------------------------------------------- check 0
@pytest.mark.parametrize("rule", [
    AxesRule(band_deg=0.0), AxesRule(band_deg=45.5), AxesRule(band_deg=float("nan")),
    AxesRule(reference=(0.0, 0.0, 0.0)), AxesRule(reference=(1.0, float("inf"), 0.0)),
    AxesRule(reference=(1.0, 0.0, 0.0), fallbacks=((-2.0, 0.0, 0.0),)), AxesRule(kind="polar"),
    AxesRule(kind="cylindrical", reference=(1.0, 0.0, 0.0), axis_point=(0, 0, 0), axis_direction=(1, 0, 0)),
    AxesRule(kind="cylindrical", axis_point=(0, 0, 0), axis_direction=(1, 0, 0), x="radial"),
    AxesRule(kind="cylindrical", axis_point=(0, 0, 0), axis_direction=(0, 0, 0)),
    AxesRule(kind="drawing", fallbacks=((0.0, 1.0, 0.0),)),
])
def test_an_invalid_rule_is_refused(flat, rule):
    project, _faces, bound = flat
    with pytest.raises(ResultAxesRefusal) as caught:
        _evaluate(bound, project, ResultAxesDefinition(rule))
    assert caught.value.code == "AXES_DEFINITION_INVALID"


def test_two_overrides_on_one_target_and_an_unbound_target_are_refused(flat):
    project, faces, bound = flat
    twice = ResultAxesDefinition(overrides=(AxesOverride(("face", faces[0]), AxesRule()),
                                            AxesOverride(("face", faces[0]), AxesRule())))
    with pytest.raises(ResultAxesRefusal) as caught:
        _evaluate(bound, project, twice)
    assert caught.value.code == "AXES_DEFINITION_INVALID"
    for target in (("face", 999), ("sheet", 999), ("sheet", "no such sheet")):
        with pytest.raises(ResultAxesRefusal) as caught:
            _evaluate(bound, project, ResultAxesDefinition(overrides=(AxesOverride(target, AxesRule()),)))
        assert caught.value.code == "AXES_OVERRIDE_UNBOUND", target


def test_a_sheet_name_that_is_not_unique_is_invalid(flat):
    project, _faces, bound = flat
    geometry = _plate_project(SQUARE)[0].geometry  # the same face ids, a geometry of its own
    sheet = next(iter(geometry.sheets.values()))
    geometry.add_sheet(tuple(geometry.face_uses[u].face_id for u in sheet.face_use_ids), name=sheet.name)
    with pytest.raises(ResultAxesRefusal) as caught:
        evaluate_result_axes(bound, geometry, ResultAxesDefinition(overrides=(
            AxesOverride(("sheet", sheet.name), AxesRule()),)), result_identity=IDENTITY,
            current_model_hash=IDENTITY["model_hash"])
    assert caught.value.code == "AXES_DEFINITION_INVALID"


@pytest.mark.parametrize("identity, current", [
    ({"model_hash": "a"}, "b"), ({}, "a"), ({"model_hash": "a"}, None), ({"model_hash": ""}, ""),
])
def test_a_stale_or_unidentified_result_is_refused(flat, identity, current):
    project, _faces, bound = flat
    with pytest.raises(ResultAxesRefusal) as caught:
        evaluate_result_axes(bound, project.geometry, ResultAxesDefinition(), result_identity=identity,
                             current_model_hash=current)
    assert caught.value.code == "AXES_DEFINITION_STALE"


def test_overrides_take_precedence_face_over_sheet_over_default(flat):
    project, faces, bound = flat
    sheet = next(iter(project.geometry.sheets))
    definition = ResultAxesDefinition(overrides=(
        AxesOverride(("sheet", sheet), AxesRule(reference=(0.0, 1.0, 0.0))),
        AxesOverride(("face", faces[0]), AxesRule(reference=(1.0, 1.0, 0.0))),
    ))
    ev = _evaluate(bound, project, definition)
    assert set(ev.rule.tolist()) == {2}
    assert np.allclose(ev.a1, np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0), atol=1e-15)
    ev = _evaluate(bound, project, ResultAxesDefinition(overrides=definition.overrides[:1]))
    assert set(ev.rule.tolist()) == {1}
    assert np.allclose(ev.a1, [0.0, 1.0, 0.0], atol=1e-15)


# ----------------------------------------------------------------- element refusals, one reproducer per code
def _one(ev, code):
    assert code in set(ev.refusal), (code, set(ev.refusal))
    refused = ev.refusal == code
    rows = np.repeat(refused, np.diff(ev.station_offsets))
    for name in ("membrane", "bending", "shear", "a1", "nu"):
        assert np.all(np.isnan(getattr(ev, name)[rows])), name
    assert np.all(ev.group[refused] == -1) and np.all(ev.rung[refused] == -1)
    return refused


def test_ambiguous_stations_are_refused(flat):
    project, _faces, bound = flat
    rows = list(bound.row_refusals)
    rows[0] = "AXES_STATIONS_AMBIGUOUS"
    refused = _one(_evaluate(dataclasses.replace(bound, row_refusals=tuple(rows)), project), "AXES_STATIONS_AMBIGUOUS")
    assert refused.sum() == 1 and refused[0]


@pytest.mark.parametrize("column, value", [
    ("element_refusal", "AXES_GEOMETRY_CONDITIONING"), ("branch", "qualified-s3"), ("bending_convention", "local"),
])
def test_an_element_without_an_adapter_is_refused(flat, column, value):
    project, _faces, bound = flat
    data = list(bound.record[column])
    data[1] = value
    extra = {"element_refusal_reason": ["x" if k == 1 else "" for k in range(len(data))]} \
        if column == "element_refusal" else {}
    refused = _one(_evaluate(_with(bound, **{column: data}, **extra), project), "AXES_FORMULATION_NOT_QUALIFIED")
    assert refused.sum() == 1 and refused[1]


def test_families_with_different_basis_normals_are_refused(flat):
    project, _faces, bound = flat
    normals = np.asarray(bound.record["shear_basis_normals"]).copy()
    normals[0] = -normals[0]
    _one(_evaluate(_with(bound, shear_basis_normals=normals), project), "AXES_FORMULATION_NOT_QUALIFIED")


def test_a_negative_polarity_with_director_signed_families_is_refused():
    project = Project(name="v2d axes")
    project.add_material(steel("S355", THICKNESS))
    project.add_plate_section("plate", thickness=THICKNESS, material="S355")
    from anyfem.native_meshing import NativeMeshSettings

    ids = project.geometry.add_points(SQUARE)
    edges = project.geometry.add_polyline(ids, close=True)
    face = project.geometry.add_face(edges)
    project.geometry.add_sheet((face,), name="plate")
    project.native_mesh_settings = NativeMeshSettings.create(0.4, backend="native", parameters={"recombine": False})
    project.assign_plate(face, "plate")
    for edge in edges:
        project.add_support(pinned(project.edge(edge)))
    project.load_case().add_pressure(project.face(face), 1.0e3)
    mesh = project.generate_mesh()
    solution = solve_linear_static(project, mesh=mesh)
    record = recover_shell_axes_record(solution.built.fe_model, np.asarray(solution.displacements, float))
    bound = bind_shell_axes_record(record, mesh, project.shell_formulation_policy, {int(face): THICKNESS})
    assert set(bound.record["branch"]) == {"v2d"}
    assert set(_evaluate(bound, project).refusal) == {""}
    polarity = np.asarray(bound.record["director_polarity"]).copy()
    polarity[0] = -1
    refused = _one(_evaluate(_with(bound, director_polarity=polarity), project), "AXES_POLARITY_NOT_QUALIFIED")
    assert refused.sum() == 1


def test_missing_tensors_refuse_the_family_or_the_element(flat):
    project, _faces, bound = flat
    n_e = len(bound.element_ids)
    off = np.ones(n_e, dtype=bool)
    off[0] = False
    reason = ["" if k else "unresolvable_family" for k in range(n_e)]
    ev = _evaluate(_with(bound, bending_certified=off, bending_refusal_reason=reason), project)
    assert set(ev.refusal) == {""}
    assert ev.family_refusal["bending"][0] == "AXES_MISSING_GLOBAL_TENSORS"
    assert "unresolvable_family" in ev.family_refusal_detail["bending"][0]
    first = slice(*np.asarray(ev.station_offsets)[:2])
    assert np.all(np.isnan(ev.bending[first])) and np.all(np.isfinite(ev.membrane[first]))
    none = {f"{fam}_certified": off for fam in ra.FAMILIES}
    refused = _one(_evaluate(_with(bound, **none), project), "AXES_MISSING_GLOBAL_TENSORS")
    assert refused.sum() == 1


def test_a_nonfinite_basis_normal_is_refused(flat):
    project, _faces, bound = flat
    columns = {}
    for fam in ra.FAMILIES:
        normals = np.asarray(bound.record[f"{fam}_basis_normals"]).copy()
        normals[0] = np.nan
        columns[f"{fam}_basis_normals"] = normals
    refused = _one(_evaluate(_with(bound, **columns), project), "AXES_MISSING_DIRECTORS")
    assert refused.sum() == 1


class _Faces:
    def __init__(self, mesh, elements_of_face):
        self._mesh, self.elements_of_face = mesh, elements_of_face

    def __getattr__(self, name):
        return getattr(self._mesh, name)


def test_face_association_refusals(flat):
    project, faces, bound = flat
    listed = {int(f): list(e) for f, e in bound.mesh.elements_of_face.items()}
    eid = int(bound.element_ids[0])
    two = dict(listed)
    two[99] = [eid]
    _one(_evaluate(dataclasses.replace(bound, mesh=_Faces(bound.mesh, two)), project), "AXES_FACE_AMBIGUOUS")
    none = {f: [e for e in elements if int(e) != eid] for f, elements in listed.items()}
    _one(_evaluate(dataclasses.replace(bound, mesh=_Faces(bound.mesh, none)), project), "AXES_NO_GEOMETRY_FACE")


def test_a_parallel_face_further_than_a_quarter_element_is_off_face(flat):
    project, _faces, bound = flat
    moved, _ = _plate_project([(x, y, z + 0.2) for (x, y, z) in SQUARE])
    ev = evaluate_result_axes(bound, moved.geometry, ResultAxesDefinition(), result_identity=IDENTITY,
                              current_model_hash=IDENTITY["model_hash"])
    assert set(ev.refusal) == {"AXES_OFF_FACE"}
    near, _ = _plate_project([(x, y, z + 0.01) for (x, y, z) in SQUARE])
    ev = evaluate_result_axes(bound, near.geometry, ResultAxesDefinition(), result_identity=IDENTITY,
                              current_model_hash=IDENTITY["model_hash"])
    assert set(ev.refusal) == {""}


def test_a_station_outside_the_trim_is_off_face(flat):
    """Codex r1 #2: a station outside the trim within 0.25 h of the boundary."""

    project, _faces, bound = flat
    shrunk, _ = _plate_project([(0.06 + 0.88 * x, 0.06 + 0.88 * y, z) for (x, y, z) in SQUARE])
    ev = evaluate_result_axes(bound, shrunk.geometry, ResultAxesDefinition(), result_identity=IDENTITY,
                              current_model_hash=IDENTITY["model_hash"])
    outside = ev.refusal == "AXES_OFF_FACE"
    assert outside.any() and (ev.refusal[~outside] == "").any()
    assert all("outside the face trim" in text for text in ev.refusal_detail[outside])
    positions = np.asarray(bound.record["station_positions"])
    rows = np.repeat(np.arange(len(ev.element_ids)), np.diff(ev.station_offsets))
    beyond = np.zeros(len(ev.element_ids), dtype=bool)
    np.logical_or.at(beyond, rows, np.any((positions[:, :2] < 0.06) | (positions[:, :2] > 0.94), axis=1))
    assert np.array_equal(outside, beyond)


class _StopsShort:
    """A geometry whose default projection stops 5 mm short of the closest
    point (as Codex r2 measured on an oblique cubic extrusion) and whose
    projection seeded with that uv converges."""

    def __init__(self, geometry):
        self._geometry = geometry

    def __getattr__(self, name):
        return getattr(self._geometry, name)

    def project_to_face_many(self, face, xyz, initial_uv=None):
        points, uvs, distances = self._geometry.project_to_face_many(face, xyz)
        if initial_uv is not None:
            return points, uvs, distances
        short = np.asarray(points, float) + np.array([0.005, 0.0, 0.0])
        uv = np.asarray(uvs, float) + np.array([0.005, 0.0])
        return short, uv, np.linalg.norm(np.asarray(xyz, float) - short, axis=1)


def test_a_projection_that_stops_short_is_refined_before_refusing(flat):
    project, _faces, bound = flat
    ev = evaluate_result_axes(bound, _StopsShort(project.geometry), ResultAxesDefinition(),
                              result_identity=IDENTITY, current_model_hash=IDENTITY["model_hash"])
    assert set(ev.refusal) == {""}


def test_the_axis_point_may_be_given_anywhere_along_the_axis(flat):
    """Codex r2 #1: the same line given by a distant point refuses the same elements."""

    project, _faces, bound = flat
    refusals = []
    for point in ((0.0, 0.0, 0.0), (5e6, 5e6, 0.0)):
        rule = AxesRule(kind="cylindrical", axis_point=point, axis_direction=(1.0, 1.0, 0.0))
        refusals.append(_evaluate(bound, project, ResultAxesDefinition(rule)).refusal)
    assert (refusals[0] == "AXES_CYLINDER_ON_AXIS").sum() > 0
    assert np.array_equal(refusals[0], refusals[1])
    # Codex r3: an axis point given off the origin line, far along it: a point known
    # only to about eps |p| never admits what the near point refuses (fail closed)
    near = AxesRule(kind="cylindrical", axis_point=(0.0, 0.25, 0.0), axis_direction=(1.0, 1.0, 0.0))
    far = AxesRule(kind="cylindrical", axis_point=(5e6, 5e6 + 0.25, 0.0), axis_direction=(1.0, 1.0, 0.0))
    refused_near = _evaluate(bound, project, ResultAxesDefinition(near)).refusal == "AXES_CYLINDER_ON_AXIS"
    refused_far = _evaluate(bound, project, ResultAxesDefinition(far)).refusal == "AXES_CYLINDER_ON_AXIS"
    assert refused_near.any() and np.all(refused_far[refused_near])


def test_a_huge_but_finite_axis_distance_does_not_overflow(flat):
    """Codex r4: a distance of 1e155 m inside a 3.6e165 m rounding band is refused,
    now typed at validation (definition domain, owner decision 2026-12-01)."""

    project, _faces, bound = flat
    rule = AxesRule(kind="cylindrical", axis_point=(1e180, 1e155, 0.0), axis_direction=(1.0, 0.0, 0.0))
    with pytest.raises(ResultAxesRefusal) as caught:
        _evaluate(bound, project, ResultAxesDefinition(rule))
    assert caught.value.code == "AXES_DEFINITION_INVALID"


_CYLINDER = dict(kind="cylindrical", axis_direction=(1.0, 0.0, 0.0))


@pytest.mark.parametrize("band, valid", [
    (0.1, True), (math.nextafter(0.1, 1.0), True), (math.nextafter(0.1, 0.0), False), (0.0999, False),
    (45.0, True), (math.nextafter(45.0, 0.0), True), (math.nextafter(45.0, 46.0), False), (45.0001, False),
    (1e-201, False), (5e-324, False),
])
def test_the_band_domain_is_0_1_to_45_degrees(flat, band, valid):
    """Owner decision 2026-12-01 (option A): band_deg in [0.1, 45], at, just inside
    and just outside each bound; the r5 extremes are refused typed."""

    project, _faces, bound = flat
    for rule in (AxesRule(band_deg=band), AxesRule(kind="drawing", band_deg=band),
                 AxesRule(axis_point=(0.5, 0.5, 5.0), band_deg=band, **_CYLINDER)):
        if valid:
            assert rule.validated().band_deg == band
            _evaluate(bound, project, ResultAxesDefinition(rule))
        else:
            with pytest.raises(ResultAxesRefusal) as caught:
                _evaluate(bound, project, ResultAxesDefinition(rule))
            assert caught.value.code == "AXES_DEFINITION_INVALID"


@pytest.mark.parametrize("coordinate, valid", [
    (1e7, True), (-1e7, True), (math.nextafter(1e7, 0.0), True), (math.nextafter(1e7, 2e7), False),
    (-math.nextafter(1e7, 2e7), False), (1.0000001e7, False), (1e12, False), (1e180, False),
    (1.7976931348623157e308, False), (1.5e308, False),
])
def test_the_axis_point_domain_is_1e7_m_per_coordinate(flat, coordinate, valid):
    """Owner decision 2026-12-01 (option A): |axis_point_i| <= 1e7 m in every
    coordinate, at, just inside and just outside the bound; the r3-r5 extreme
    points are refused typed."""

    project, _faces, bound = flat
    for index in range(3):
        point = [0.5, 0.5, 5.0]
        point[index] = coordinate
        rule = AxesRule(axis_point=tuple(point), **_CYLINDER)
        if valid:
            _evaluate(bound, project, ResultAxesDefinition(rule))
        else:
            with pytest.raises(ResultAxesRefusal) as caught:
                _evaluate(bound, project, ResultAxesDefinition(rule))
            assert caught.value.code == "AXES_DEFINITION_INVALID", point


def test_a_reference_just_outside_the_smallest_band_builds_an_orthonormal_frame(rotated):
    """Codex r6 (interrupted, reproduced): at the smallest admitted band the
    normalization of the projected reference amplifies rounding by 1/sine
    (about 573); a second projection pass keeps every frame within 1e-14."""

    project, _faces, bound, rotation = rotated
    n = rotation @ np.array([0.0, 0.0, 1.0])
    t = np.cross(n, [1.0, 0.0, 0.0])
    t /= np.linalg.norm(t)
    for k in range(50):
        angle = math.radians(0.1002 + 2e-4 * k)  # just inside the band (Codex r6: 0.1 exactly can round out)
        reference = math.cos(angle) * n + math.sin(angle) * np.cross(t, n)
        ev = _evaluate(bound, project, ResultAxesDefinition(
            AxesRule(reference=tuple(reference), fallbacks=(), band_deg=0.1)))
        assert set(ev.refusal) == {""}, (k, set(ev.refusal))
        frame = np.stack((ev.a1, ev.a2, ev.nu), axis=2)
        assert np.max(np.abs(np.einsum("sji,sjk->sik", frame, frame) - np.eye(3))) <= 1e-14


@pytest.mark.parametrize("rule", [
    AxesRule(band_deg=10 ** 400), AxesRule(reference=(10 ** 400, 0, 0)),
    AxesRule(kind="cylindrical", axis_point=(10 ** 400, 0, 0), axis_direction=(1.0, 0.0, 0.0)),
])
def test_an_unrepresentable_number_is_refused_typed(flat, rule):
    """Codex r6 P3: an int too large for a float is a typed refusal, not an OverflowError."""

    project, _faces, bound = flat
    with pytest.raises(ResultAxesRefusal) as caught:
        _evaluate(bound, project, ResultAxesDefinition(rule))
    assert caught.value.code == "AXES_DEFINITION_INVALID"


def test_the_r5_reference_underflow_case_is_refused_typed(flat):
    """Codex r5: reference (1e-200, 0, 1) with band 1e-201 deg picked a wrong rung;
    the band is now refused at validation, and with the smallest admitted band
    the same reference keeps its rung on the XY plate."""

    project, _faces, bound = flat
    with pytest.raises(ResultAxesRefusal) as caught:
        _evaluate(bound, project, ResultAxesDefinition(
            AxesRule(reference=(1e-200, 0.0, 1.0), fallbacks=((0.0, 1.0, 0.0),), band_deg=1e-201)))
    assert caught.value.code == "AXES_DEFINITION_INVALID"
    ev = _evaluate(bound, project, ResultAxesDefinition(
        AxesRule(reference=(1e-200, 0.0, 1.0), fallbacks=((0.0, 1.0, 0.0),), band_deg=0.1)))
    assert set(ev.refusal) == {""} and set(ev.rung.tolist()) == {1}


def test_a_station_exactly_on_the_axis_far_from_the_origin_is_refused(monkeypatch):
    """Codex r3: the plate 10 km along X with a 5e-13 m length tolerance (below
    the rounding of its coordinates); the axis passes exactly through a
    station, so the rounding of world coordinates must not admit it."""

    monkeypatch.setattr(ra, "_length_tolerances", lambda geometry, extents: np.full(np.shape(extents), 5e-13))
    project, _faces = _plate_project([(x + 1.0e4, y, z) for (x, y, z) in SQUARE])
    bound = _bound(project)
    positions = np.asarray(bound.record["station_positions"])
    rows = np.repeat(np.arange(len(bound.element_ids)), np.diff(np.asarray(bound.record["station_offsets"])))
    admitted = []
    for k in range(len(positions)):  # through every station in turn
        point = tuple(positions[k] - np.array([0.25, 0.25, 0.0]))
        ev = _evaluate(bound, project, ResultAxesDefinition(
            AxesRule(kind="cylindrical", axis_point=point, axis_direction=(1.0, 1.0, 0.0))))
        if ev.refusal[rows[k]] != "AXES_CYLINDER_ON_AXIS":
            admitted.append(k)
    assert admitted == []


def _tilted(bound, row, degrees):
    """Tilt every family's basis normal of ``row`` by ``degrees`` about global X."""

    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    tilt = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    lo, hi = np.asarray(bound.record["station_offsets"])[row:row + 2]
    columns = {}
    for fam in ra.FAMILIES:
        normals = np.asarray(bound.record[f"{fam}_basis_normals"]).copy()
        normals[lo:hi] = normals[lo:hi] @ tilt.T
        columns[f"{fam}_basis_normals"] = normals
    return _with(bound, **columns)


def test_a_normal_beyond_the_fold_limit_disagrees(flat):
    project, _faces, bound = flat
    refused = _one(_evaluate(_tilted(bound, 0, 31.0), project), "AXES_DIRECTOR_DISAGREES")
    assert refused.sum() == 1
    assert set(_evaluate(_tilted(bound, 0, 29.0), project).refusal) == {""}


def test_an_undecided_side_is_refused(flat, monkeypatch):
    """The drawing normal and the face normal agree on a real planar sheet, so
    a side normal 45 deg off the face is forced here (guard reproducer)."""

    project, _faces, bound = flat
    original = ra._Sheets._compute

    def tilted(self, sid):
        kind, (normal, u) = original(self, sid)
        return kind, (_drawing_normal(normal + np.array([0.0, 1.0, 0.0])), u)

    monkeypatch.setattr(ra._Sheets, "_compute", tilted)
    ev = _evaluate(_tilted(bound, 0, 20.0), project)  # 20 deg from the face, 65 deg from the side normal
    refused = _one(ev, "AXES_SIDE_UNDECIDED")
    assert refused[0]


def test_a_mixed_orientation_inside_one_element_is_refused(flat):
    project, _faces, bound = flat
    lo = int(np.asarray(bound.record["station_offsets"])[0])
    columns = {}
    for fam in ra.FAMILIES:
        normals = np.asarray(bound.record[f"{fam}_basis_normals"]).copy()
        normals[lo] = -normals[lo]  # one station of element 0 points the other way
        columns[f"{fam}_basis_normals"] = normals
    refused = _one(_evaluate(_with(bound, **columns), project), "AXES_ELEMENT_ORIENTATION_MIXED")
    assert refused.sum() == 1 and refused[0]


def test_a_drawing_rule_needs_a_planar_sheet(flat):
    project, _faces, bound = flat
    ev = _evaluate(bound, project, ResultAxesDefinition(AxesRule(kind="drawing")))
    assert set(ev.refusal) == {""} and set(ev.rung) == {0}
    assert np.allclose(ev.a1, [1.0, 0.0, 0.0], atol=1e-15)  # F11: projected global X on a horizontal plate
    warped, _ = _plate_project(WARPED, sheet=False)  # its sheet has no drawing plane
    ev = _evaluate(_bound(warped), warped, ResultAxesDefinition(AxesRule(kind="drawing")))
    assert set(ev.refusal) == {"AXES_DRAWING_NOT_PLANAR"}
    assert set(_evaluate(_bound(warped), warped).side_source) == {"face"}


def test_cylindrical_axes_and_a_station_on_the_axis(flat):
    project, _faces, bound = flat
    away = AxesRule(kind="cylindrical", axis_point=(0.5, 0.5, 5.0), axis_direction=(1.0, 0.0, 0.0))
    ev = _evaluate(bound, project, ResultAxesDefinition(away))
    assert set(ev.refusal) == {""}
    assert np.allclose(ev.a1, [1.0, 0.0, 0.0], atol=1e-15)
    hoop = dataclasses.replace(away, x="hoop")
    ev_h = _evaluate(bound, project, ResultAxesDefinition(hoop))
    assert np.allclose(ev_h.a2, -ev.a1, atol=1e-15) and np.allclose(ev_h.nu, ev.nu, atol=0)
    station = tuple(np.asarray(bound.record["station_positions"])[0])
    on = AxesRule(kind="cylindrical", axis_point=station, axis_direction=(1.0, 0.0, 0.0))
    refused = _one(_evaluate(bound, project, ResultAxesDefinition(on)), "AXES_CYLINDER_ON_AXIS")
    assert refused[0]


def test_a_reference_near_every_normal_refuses_the_group(flat):
    project, _faces, bound = flat
    ev = _evaluate(bound, project, ResultAxesDefinition(AxesRule(reference=(0.05, 0.0, 1.0))))
    refused = _one(ev, "AXES_REFERENCE_NEAR_NORMAL")
    assert refused.all()
    assert "rung 0" in ev.refusal_detail[0]


def test_a_frame_that_is_not_orthonormal_is_refused(flat, monkeypatch):
    """Guard reproducer: frames are orthonormal by construction to about
    1e-16, so the tolerance is forced below every frame's rounding."""

    project, _faces, bound = flat
    monkeypatch.setattr(ra, "ORTHONORMAL_TOLERANCE", -1.0)
    refused = _one(_evaluate(bound, project), "AXES_FRAME_NOT_ORTHONORMAL")
    assert refused.all()


# ----------------------------------------------------------------- staleness through the real writer
def test_staleness_follows_the_document_revision(tmp_path):
    from test_shell_axes_record import _run_job

    from anyfem.document import DocumentSession
    from anyfem.io.artifacts import ArtifactStore
    from anyfem.io.result_artifact import write_solution_artifact
    from anyfem.post.result_axes_binding import bind_artifact_shell_axes

    project, faces = _plate_project(SQUARE)
    flags = dict(requested_stress=True, requested_global_stress=True)
    solution = _run_job(project, "Linear static", solve_linear_static, True, target_size=0.25, job_flags=flags)
    model_hash = DocumentSession(project).revision.model_hash
    store = ArtifactStore(tmp_path / "axes.anyfem")
    identity = dict(mesh_id="mesh", document_id=project.document_id, model_hash=model_hash, mesh_hash="hash")
    mesh_ref = store.write_mesh(solution.built.mesh, **identity)
    dataset = store.open_result(write_solution_artifact(store, solution, job_id="axes", analysis_hash="a",
                                                        **identity))
    bound = bind_artifact_shell_axes(dataset, 0, store, mesh_ref)
    current = DocumentSession(project).revision.model_hash
    ev = evaluate_result_axes(bound, project.geometry, ResultAxesDefinition(), result_identity=dataset.identity,
                              current_model_hash=current)
    assert set(ev.refusal) == {""}
    project.geometry.add_points([(5.0, 5.0, 5.0)])  # any geometry edit is a new model revision
    edited = DocumentSession(project).revision.model_hash
    assert edited != current
    with pytest.raises(ResultAxesRefusal) as caught:
        evaluate_result_axes(bound, project.geometry, ResultAxesDefinition(), result_identity=dataset.identity,
                             current_model_hash=edited)
    assert caught.value.code == "AXES_DEFINITION_STALE"
