"""D2-2: a stored shell result-axes record is bound to the solved mesh before any use.

The D2-1 reader checks structure and the record's own invariants only; these
tests show the records it accepts that do not belong to the solved mesh or to
the solver's recovery rules, and that the binding refuses each, typed, as a
whole record.  Required by the D2-1 handover (coordinator 2026-11-27): a
shifted offset table [0,4,8] -> [0,3,8] with an unknown element id, and the
branch-metadata inconsistencies (V2D polarity 0 with a director, an admitted
Q4 without thickness, a certified family with a blank convention).
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

from anyfem import Project, pinned, solve_linear_static, steel
from anyfem.model.formulations import ShellFormulationPolicy
from anyfem.post.result_axes_binding import (
    AXES_RECORD_MISMATCH,
    ShellAxesBindingRefusal,
    bind_artifact_shell_axes,
    bind_shell_axes_record,
    station_rule,
)
from anyfem.post.shell_axes_record import _check_consistency, recover_shell_axes_record

THICKNESS = 0.008
SQUARE = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)]
TRIANGLE = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.3, 0.9, 0.0)]
WARPED = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.15), (0.0, 1.0, 0.0)]


def _project(points, policy, v2d=False):
    project = Project(name="axes binding")
    project.add_material(steel("S355", THICKNESS))
    project.add_plate_section("plate", thickness=THICKNESS, material="S355")
    ids = project.geometry.add_points(points)
    edges = project.geometry.add_polyline(ids, close=True)
    face = project.geometry.add_face(edges)
    if v2d:  # the production V2D path (test_e4_pl_default_routing): a sheet, native triangles
        from anyfem.native_meshing import NativeMeshSettings

        project.geometry.add_sheet((face,), name="plate")
        project.native_mesh_settings = NativeMeshSettings.create(0.4, backend="native",
                                                                 parameters={"recombine": False})
    project.assign_plate(face, "plate")
    project.shell_formulation_policy = policy
    return project, face, edges


def _loaded(points, policy, v2d=False):
    project, face, edges = _project(points, policy, v2d)
    for edge in edges:
        project.add_support(pinned(project.edge(edge)))
    project.load_case().add_pressure(project.face(face), 1.0e3)
    return project


def _solved(points, policy, v2d=False, **mesh_options):
    project = _loaded(points, policy, v2d)
    mesh = project.generate_mesh() if v2d else project.generate_mesh(0.25, **mesh_options)
    solution = solve_linear_static(project, mesh=mesh)
    record = recover_shell_axes_record(solution.built.fe_model, np.asarray(solution.displacements, float))
    return record, mesh, policy, solution


CASES = {
    "e4pl-planar": (SQUARE, ShellFormulationPolicy.current_default(), {}, {"e4pl-planar"}),
    "legacy-q4-t3": (TRIANGLE, ShellFormulationPolicy.legacy_compatible(), {}, {"legacy-q4", "legacy-t3"}),
    "legacy-q8-t6": (TRIANGLE, ShellFormulationPolicy.current_default(), {"order": "quadratic"},
                     {"legacy-q8", "legacy-t6"}),
    "e4pl-warped-unreferenced": (WARPED, ShellFormulationPolicy.current_default(), {},
                                 {"e4pl-warped-unreferenced"}),
}


@pytest.fixture(scope="module", params=sorted(CASES))
def solved(request):
    points, policy, options, rules = CASES[request.param]
    record, mesh, policy, solution = _solved(points, policy, **options)
    return record, mesh, policy, rules, solution


@pytest.fixture(scope="module")
def planar():
    points, policy, options, _rules = CASES["e4pl-planar"]
    return _solved(points, policy, **options)


@pytest.fixture(scope="module")
def v2d():
    record, mesh, policy, solution = _solved(SQUARE, ShellFormulationPolicy.current_default(), v2d=True)
    assert set(record["branch"]) == {"v2d"}, set(record["branch"])
    return record, mesh, policy, solution


def _refusal(record, mesh, policy) -> ShellAxesBindingRefusal:
    with pytest.raises(ShellAxesBindingRefusal) as caught:
        bind_shell_axes_record(record, mesh, policy)
    return caught.value


def _reader_accepts(record) -> None:
    """The D2-1 reader's record invariants (what the old code checks)."""

    _check_consistency(record, 0)


# ------------------------------------------------------------ real records bind
def test_real_records_of_every_ansfem_branch_bind(solved):
    record, mesh, policy, rules, _solution = solved
    bound = bind_shell_axes_record(record, mesh, policy)
    assert set(bound.rules) == rules
    assert bound.metadata_usable.all()
    assert sorted(bound.element_ids.tolist()) == sorted(list(mesh.quads) + list(mesh.tris))


def test_real_v2d_record_binds(v2d):
    record, mesh, policy, _solution = v2d
    bound = bind_shell_axes_record(record, mesh, policy)
    assert set(bound.rules) == {"v2d"} and bound.metadata_usable.all()


def test_station_tables_are_the_pinned_solver_rules(solved, v2d):
    """The copied tables equal the solver's natural points exactly, and the
    shape functions agree with the solver's to rounding."""

    from anyfesolver.e4_pl_element import _GAUSS
    from anyfesolver.e4_pl_s3_v2_element import HAMMER_POINTS

    for record, _mesh, _policy, *rest in (solved, v2d):
        solution = rest[-1]
        fe = solution.built.fe_model
        seen = set()
        for row, eid in enumerate(record["element_ids"]):
            element = fe.mesh.elements[int(eid)]
            branch = record["branch"][row]
            nodes = len(element.node_ids)
            if (branch, nodes) in seen:
                continue
            seen.add((branch, nodes))
            _name, points, matrix = station_rule(branch, nodes)
            if branch == "e4pl-planar":
                assert np.array_equal(points, np.asarray(_GAUSS, dtype=float))
            elif branch == "v2d":
                assert np.array_equal(points, np.asarray(HAMMER_POINTS, dtype=float)[:, :2])
            else:
                assert np.array_equal(points, np.asarray(element.gauss_points, dtype=float)), branch
            if branch != "v2d":  # V2D interpolates barycentrically: N = (1 - r - s, r, s)
                solver = np.array([np.asarray(element.compute_shape_functions(float(x), float(y))[0])
                                   for x, y in points])
                assert np.abs(solver - matrix).max() <= 4 * np.finfo(float).eps, branch


# ------------------------------------------------------- required regression 1
def test_shifted_offsets_with_the_total_kept_are_refused(planar):
    """[0,4,8] -> [0,3,8]: one station silently moves to the neighbour shell;
    the D2-1 reader accepts it, the binding refuses the whole record."""

    record, mesh, policy, _solution = planar
    damaged = copy.deepcopy(record)
    assert damaged["station_offsets"][:3].tolist() == [0, 4, 8]
    damaged["station_offsets"][1] = 3
    _reader_accepts(damaged)
    refusal = _refusal(damaged, mesh, policy)
    assert (refusal.code, refusal.reason) == (AXES_RECORD_MISMATCH, "station_count")
    assert refusal.element_id == int(record["element_ids"][0])


def test_unknown_element_id_is_refused(planar):
    record, mesh, policy, _solution = planar
    damaged = copy.deepcopy(record)
    damaged["element_ids"][1] = 10_000_000
    _reader_accepts(damaged)
    refusal = _refusal(damaged, mesh, policy)
    assert (refusal.code, refusal.reason, refusal.element_id) == (AXES_RECORD_MISMATCH, "unknown_element",
                                                                   10_000_000)


def test_shifted_offsets_together_with_an_unknown_id_are_refused(planar):
    record, mesh, policy, _solution = planar
    damaged = copy.deepcopy(record)
    damaged["station_offsets"][1] = 3
    damaged["element_ids"][1] = 10_000_000
    _reader_accepts(damaged)
    refusal = _refusal(damaged, mesh, policy)
    assert refusal.code == AXES_RECORD_MISMATCH
    assert refusal.reason in ("unknown_element", "station_count")


def test_swapped_element_ids_move_stations_to_the_wrong_shell(planar):
    """Same id set, same counts: only the positions show the mismatch."""

    record, mesh, policy, _solution = planar
    damaged = copy.deepcopy(record)
    damaged["element_ids"][[0, 1]] = damaged["element_ids"][[1, 0]]
    _reader_accepts(damaged)
    assert _refusal(damaged, mesh, policy).reason == "station_position"


def test_station_order_must_be_the_rule_order(planar):
    """Planar e4-pl stations are counter-clockwise; the legacy tensor order
    is a different physical point at the same index (D2-0 item 6)."""

    record, mesh, policy, _solution = planar
    damaged = copy.deepcopy(record)
    damaged["station_positions"][[2, 3]] = damaged["station_positions"][[3, 2]]
    _reader_accepts(damaged)
    assert _refusal(damaged, mesh, policy).reason == "station_position"


def test_a_small_station_shift_is_refused(planar):
    record, mesh, policy, _solution = planar
    damaged = copy.deepcopy(record)
    damaged["station_positions"][5, 2] += 1.0e-9  # 4e-9 h on a 0.25 m element
    assert _refusal(damaged, mesh, policy).reason == "station_position"


def test_missing_and_duplicate_elements_are_refused(planar):
    record, mesh, policy, _solution = planar
    fewer = copy.deepcopy(record)
    for key, value in list(fewer.items()):
        if key in ("schema", "provenance"):
            continue
        if key == "station_offsets":
            fewer[key] = value[:-1]
        elif key in ("station_positions", "shear_normal_components", "membrane_tensors", "bending_tensors",
                     "shear_vectors") or key.endswith("_basis_normals"):
            fewer[key] = value[:int(record["station_offsets"][-2])]
        else:
            fewer[key] = value[:-1]
    assert _refusal(fewer, mesh, policy).reason == "missing_element"
    twice = copy.deepcopy(record)
    twice["element_ids"][1] = twice["element_ids"][0]
    assert _refusal(twice, mesh, policy).reason == "duplicate_element"


def test_branch_must_be_built_by_the_policy(planar):
    record, mesh, _policy, _solution = planar
    refusal = _refusal(record, mesh, ShellFormulationPolicy.legacy_compatible())
    assert refusal.reason == "branch_formulation"


# ------------------------------------------------------- required regression 2
def test_v2d_polarity_zero_with_a_director_is_refused(v2d):
    record, mesh, policy, _solution = v2d
    damaged = copy.deepcopy(record)
    damaged["director_polarity"][0] = 0
    _reader_accepts(damaged)
    refusal = _refusal(damaged, mesh, policy)
    assert (refusal.code, refusal.reason) == (AXES_RECORD_MISMATCH, "branch_metadata")
    assert "director_polarity is missing" in refusal.detail


def test_v2d_director_must_be_polarity_times_the_basis_normal(v2d):
    record, mesh, policy, _solution = v2d
    damaged = copy.deepcopy(record)
    damaged["physical_reference_director"][0] *= -1.0  # polarity kept: the director is now reversed
    _reader_accepts(damaged)
    assert _refusal(damaged, mesh, policy).reason == "branch_metadata"


def test_v2d_without_offsets_is_refused(v2d):
    record, mesh, policy, _solution = v2d
    damaged = copy.deepcopy(record)
    damaged["reference_surface_offset"][0] = np.nan
    _reader_accepts(damaged)
    assert _refusal(damaged, mesh, policy).reason == "branch_metadata"


def test_an_admitted_q4_without_thickness_is_refused(planar):
    record, mesh, policy, _solution = planar
    damaged = copy.deepcopy(record)
    damaged["thickness"][0] = np.nan
    refusal = _refusal(damaged, mesh, policy)
    assert (refusal.reason, refusal.element_id) == ("branch_metadata", int(record["element_ids"][0]))
    assert "thickness" in refusal.detail


def test_a_certified_family_with_a_blank_or_foreign_convention_is_refused(planar):
    record, mesh, policy, _solution = planar
    for convention in ("", "physical_director"):
        damaged = copy.deepcopy(record)
        damaged["bending_convention"][0] = convention
        refusal = _refusal(damaged, mesh, policy)
        assert refusal.reason == "branch_metadata" and "convention" in refusal.detail


def test_a_director_on_a_branch_without_one_is_refused(planar):
    record, mesh, policy, _solution = planar
    damaged = copy.deepcopy(record)
    damaged["physical_reference_director"][0] = (0.0, 0.0, 1.0)
    _reader_accepts(damaged)
    # unreferenced planar e4-pl: a director turns the row into a referenced one, which needs a polarity
    assert _refusal(damaged, mesh, policy).reason == "branch_metadata"


# ------------------------------------------------------------- from an artifact
@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    """An artifact written by the real worker step and writer (planar e4-pl)."""

    from test_shell_axes_record import _run_job

    from anyfem.io.artifacts import ArtifactStore
    from anyfem.io.result_artifact import write_solution_artifact

    points, policy, _options, _rules = CASES["e4pl-planar"]
    project = _loaded(points, policy)
    solution = _run_job(project, "Linear static", solve_linear_static, True, target_size=0.25)
    store = ArtifactStore(tmp_path_factory.mktemp("axes") / "axes.anyfem")
    identity = dict(mesh_id="mesh", document_id=project.document_id, model_hash="model", mesh_hash="hash")
    mesh_ref = store.write_mesh(solution.built.mesh, **identity)
    dataset = store.open_result(write_solution_artifact(store, solution, job_id="axes", analysis_hash="a",
                                                        **identity))
    return store, dataset, mesh_ref


def test_an_artifact_record_binds_to_its_own_mesh(stored):
    store, dataset, mesh_ref = stored
    bound = bind_artifact_shell_axes(dataset, 0, store, mesh_ref)
    assert set(bound.rules) == {"e4pl-planar"}


def test_an_artifact_solved_on_moved_geometry_is_not_qualified(stored):
    store, dataset, mesh_ref = stored

    class Moved:
        def __init__(self, inner):
            self._inner = inner

        def metadata(self, name):
            value = self._inner.metadata(name)
            if name == "provenance":
                value = dict(value, reference_geometry={"kind": "solved_reference"})
            return value

        def __getattr__(self, name):
            return getattr(self._inner, name)

    with pytest.raises(ShellAxesBindingRefusal) as caught:
        bind_artifact_shell_axes(Moved(dataset), 0, store, mesh_ref)
    assert caught.value.code == "AXES_ANALYSIS_NOT_QUALIFIED"


def test_an_artifact_record_does_not_bind_to_another_mesh_artifact(stored, planar):
    """Codex A r1 #4: the mesh is read with the result's own identity; a mesh
    artifact published under another identity (same shells and coordinates)
    is refused."""

    store, dataset, _mesh_ref = stored
    other = store.write_mesh(planar[1], mesh_id="other", document_id="other", model_hash="other", mesh_hash="other")
    with pytest.raises(ShellAxesBindingRefusal) as caught:
        bind_artifact_shell_axes(dataset, 0, store, other)
    assert (caught.value.code, caught.value.reason) == (AXES_RECORD_MISMATCH, "mesh_identity")


def test_the_raw_binder_has_no_coordinate_override():
    """Codex A r1 #6: moved coordinates cannot be passed around the gate."""

    import inspect

    assert list(inspect.signature(bind_shell_axes_record).parameters) == ["record", "mesh", "policy"]


# ------------------------------------------------------------- Codex A round 1
def test_a_q4_row_cannot_claim_a_director(planar):
    """Codex A r1 #1: ANYfem builds no Q4 reference normal."""

    record, mesh, policy, _solution = planar
    damaged = copy.deepcopy(record)
    damaged["director_polarity"][0] = -1
    damaged["physical_reference_director"][0] = (0.0, 0.0, 1.0)
    for fam in ("bending", "shear"):
        damaged[f"{fam}_convention"][0] = "physical_director"
    _reader_accepts(damaged)
    assert _refusal(damaged, mesh, policy).reason == "branch_metadata"


def test_the_referenced_warped_branch_is_never_built():
    """Codex A r1 #1: e4pl-warped shares the warped station table; ANYfem
    never builds it."""

    points, policy, options, _rules = CASES["e4pl-warped-unreferenced"]
    record, mesh, policy, _solution = _solved(points, policy, **options)
    damaged = copy.deepcopy(record)
    damaged["branch"][0] = "e4pl-warped"
    _reader_accepts(damaged)
    assert _refusal(damaged, mesh, policy).reason == "branch_formulation"


def test_planar_and_warped_q4_are_told_apart_by_station_order(planar):
    record, mesh, policy, _solution = planar
    damaged = copy.deepcopy(record)
    damaged["branch"][0] = "e4pl-warped-unreferenced"
    assert _refusal(damaged, mesh, policy).reason == "station_position"


def test_v2d_reversed_polarity_and_director_are_refused(v2d):
    """Codex A r1 #2: the product is unchanged, the build is not."""

    record, mesh, policy, _solution = v2d
    damaged = copy.deepcopy(record)
    damaged["director_polarity"][0] = -1
    damaged["physical_reference_director"][0] *= -1.0
    _reader_accepts(damaged)
    assert _refusal(damaged, mesh, policy).reason == "branch_metadata"


def test_v2d_director_and_normals_reversed_together_are_refused(v2d):
    """Codex A r1 #2: the director must be the source-oriented facet normal."""

    record, mesh, policy, _solution = v2d
    damaged = copy.deepcopy(record)
    lo, hi = record["station_offsets"][0], record["station_offsets"][1]
    damaged["physical_reference_director"][0] *= -1.0
    for fam in ("membrane", "bending", "shear"):
        damaged[f"{fam}_basis_normals"][lo:hi] *= -1.0
    _reader_accepts(damaged)
    refusal = _refusal(damaged, mesh, policy)
    assert refusal.reason == "branch_metadata" and "facet" in refusal.detail


@pytest.mark.parametrize("key", ["reference_surface_offset", "section_origin_offset_from_reference",
                                 "physical_bottom_offset_from_reference", "physical_top_offset_from_reference"])
def test_v2d_offsets_follow_the_element_equations(v2d, key):
    """Codex A r1 #2: e.g. a top offset equal to the bottom one."""

    record, mesh, policy, _solution = v2d
    damaged = copy.deepcopy(record)
    damaged[key][0] = damaged["physical_bottom_offset_from_reference"][0] if key.endswith("top_offset_from_reference") \
        else damaged[key][0] + 1.0e-3
    _reader_accepts(damaged)
    assert _refusal(damaged, mesh, policy).reason == "branch_metadata"


def test_v2d_offsets_of_the_real_record_are_exact(v2d):
    record, *_rest = v2d
    t = record["thickness"]
    assert np.array_equal(record["physical_top_offset_from_reference"], 0.5 * t)
    assert np.array_equal(record["physical_bottom_offset_from_reference"], -0.5 * t)
    assert not record["reference_surface_offset"].any() and not record["section_origin_offset_from_reference"].any()


def test_a_far_from_origin_station_shift_is_refused():
    """Codex A r1 #3: at x = 1e4 m the rounding allowance is 8 eps max|x|
    (1.8e-11 m), below a 5e-11 m shift; real records still bind there."""

    far = [(1.0e4 + x, y, z) for x, y, z in SQUARE]
    record, mesh, policy, _solution = _solved(far, ShellFormulationPolicy.current_default())
    bind_shell_axes_record(record, mesh, policy)
    damaged = copy.deepcopy(record)
    damaged["station_positions"][1, 0] += 5.0e-11
    assert _refusal(damaged, mesh, policy).reason == "station_position"


def _v2d_metadata_refused(record, key):
    damaged = copy.deepcopy(record)
    damaged["metadata_refusal"][0] = f"nonfinite: {key} is not finite"
    return damaged


def test_a_genuine_v2d_metadata_refusal_binds_and_marks_the_row(v2d):
    record, mesh, policy, _solution = v2d
    damaged = _v2d_metadata_refused(record, "physical_reference_director")
    damaged["physical_reference_director"][0] = np.nan
    damaged["physical_top_offset_from_reference"][0] = np.nan  # a later key may be nonfinite too
    bound = bind_shell_axes_record(damaged, mesh, policy)
    assert not bound.metadata_usable[0] and bound.metadata_usable[1:].all()


def test_a_metadata_refusal_does_not_excuse_other_omissions(v2d, planar):
    """Codex A r1 #5."""

    record, mesh, policy, _solution = v2d
    # the refusal names the top offset, which is present; the director is missing
    damaged = _v2d_metadata_refused(record, "physical_top_offset_from_reference")
    damaged["physical_reference_director"][0] = np.nan
    assert _refusal(damaged, mesh, policy).reason == "branch_metadata"
    # the named key is missing, but a key before it is missing as well
    damaged = _v2d_metadata_refused(record, "physical_top_offset_from_reference")
    damaged["physical_top_offset_from_reference"][0] = np.nan
    damaged["physical_reference_director"][0] = np.nan
    assert _refusal(damaged, mesh, policy).reason == "branch_metadata"
    # a branch without metadata cannot carry a metadata refusal
    record, mesh, policy, _solution = planar
    damaged = copy.deepcopy(record)
    damaged["metadata_refusal"][0] = "nonfinite: physical_reference_director is not finite"
    assert _refusal(damaged, mesh, policy).reason == "branch_metadata"


def test_a_refused_family_keeps_its_branch_convention(planar):
    """Codex A r1 #5: conventions are emitted for every family of an admitted row."""

    record, mesh, policy, _solution = planar
    damaged = copy.deepcopy(record)
    lo, hi = record["station_offsets"][0], record["station_offsets"][1]
    damaged["shear_certified"][0] = False
    damaged["shear_refusal_reason"][0] = "residual"
    damaged["shear_vectors"][lo:hi] = np.nan
    damaged["shear_basis_normals"][lo:hi] = np.nan
    damaged["shear_normal_components"][lo:hi] = np.nan
    bind_shell_axes_record(damaged, mesh, policy)
    damaged["shear_convention"][0] = "physical_director"
    _reader_accepts(damaged)
    assert _refusal(damaged, mesh, policy).reason == "branch_metadata"
