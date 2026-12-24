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
    q4_warpage,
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


def _faces(mesh):
    """The solved plate thickness per face (every fixture is one plate)."""

    return {int(face): THICKNESS for face in mesh.elements_of_face}


def _refusal(record, mesh, policy) -> ShellAxesBindingRefusal:
    with pytest.raises(ShellAxesBindingRefusal) as caught:
        bind_shell_axes_record(record, mesh, policy, _faces(mesh))
    return caught.value


def _reader_accepts(record) -> None:
    """The D2-1 reader's record invariants (what the old code checks)."""

    _check_consistency(record, 0)


# ------------------------------------------------------------ real records bind
def test_real_records_of_every_ansfem_branch_bind(solved):
    record, mesh, policy, rules, _solution = solved
    bound = bind_shell_axes_record(record, mesh, policy, _faces(mesh))
    assert set(bound.rules) == rules
    assert set(bound.row_refusals) == {""}
    assert sorted(bound.element_ids.tolist()) == sorted(list(mesh.quads) + list(mesh.tris))


def test_real_v2d_record_binds(v2d):
    record, mesh, policy, _solution = v2d
    bound = bind_shell_axes_record(record, mesh, policy, _faces(mesh))
    assert set(bound.rules) == {"v2d"} and set(bound.row_refusals) == {""}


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
    assert _refusal(damaged, mesh, policy).reason in ("row_order", "station_position")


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
    assert "director_polarity missing" in refusal.detail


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
    flags = dict(requested_stress=True, requested_global_stress=True)  # what an axes request sets
    solution = _run_job(project, "Linear static", solve_linear_static, True, target_size=0.25, job_flags=flags)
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

    assert list(inspect.signature(bind_shell_axes_record).parameters) == ["record", "mesh", "policy", "face_thickness"]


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
    assert _refusal(damaged, mesh, policy).reason in ("basis_normal", "branch_metadata")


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
    bind_shell_axes_record(record, mesh, policy, _faces(mesh))
    damaged = copy.deepcopy(record)
    damaged["station_positions"][1, 0] += 5.0e-11
    assert _refusal(damaged, mesh, policy).reason == "station_position"


def _v2d_metadata_refused(record, key):
    damaged = copy.deepcopy(record)
    damaged["metadata_refusal"][0] = f"nonfinite: {key} is not finite"
    return damaged


def test_a_metadata_refusal_is_refused_for_anyfem_builds(v2d, planar):
    """Codex A r1 #5 / r2 #5: ANYfem builds only finite metadata (polarity +1,
    unit reference normal, reference offset 0, positive thickness), so a
    metadata refusal, however worded, cannot be its record."""

    record, mesh, policy, _solution = v2d
    damaged = _v2d_metadata_refused(record, "physical_top_offset_from_reference")
    damaged["physical_top_offset_from_reference"][0] = np.nan
    assert _refusal(damaged, mesh, policy).reason == "branch_metadata"
    damaged = _v2d_metadata_refused(record, "physical_reference_director")
    damaged["physical_reference_director"][0] = np.nan
    assert _refusal(damaged, mesh, policy).reason == "branch_metadata"
    record, mesh, policy, _solution = planar
    damaged = copy.deepcopy(record)
    damaged["metadata_refusal"][0] = "nonfinite: physical_reference_director is not finite"
    assert _refusal(damaged, mesh, policy).reason == "branch_metadata"


def test_missing_v2d_metadata_is_refused(v2d):
    record, mesh, policy, _solution = v2d
    for key in ("physical_reference_director", "physical_top_offset_from_reference"):
        damaged = copy.deepcopy(record)
        damaged[key][0] = np.nan
        _reader_accepts(damaged)
        assert _refusal(damaged, mesh, policy).reason == "branch_metadata"


# ------------------------------------------------------------- Codex A round 2
def test_q4_branch_and_station_order_swapped_together_are_refused(planar):
    """Codex A r2 #1: the warped and planar tables hold the same points; a
    relabelled row with its station columns permuted to match is refused by
    the solver's warpage rule on the solved nodes."""

    record, mesh, policy, _solution = planar
    damaged = copy.deepcopy(record)
    lo = int(record["station_offsets"][0])
    swap = [lo + 2, lo + 3]
    for key, value in damaged.items():
        if isinstance(value, np.ndarray) and value.shape[:1] == record["station_positions"].shape[:1]:
            value[swap] = value[swap[::-1]]
    damaged["branch"][0] = "e4pl-warped-unreferenced"
    _reader_accepts(damaged)
    assert _refusal(damaged, mesh, policy).reason == "branch_geometry"


def test_q4_warpage_is_the_solvers_bit_for_bit(planar):
    from anyfesolver.e4_pl_element import equation7_frame

    rng = np.random.default_rng(7)
    _record, mesh, _policy, _solution = planar
    facets = [np.array([mesh.nodes[n] for n in quad]) for quad in mesh.quads.values()]
    for _ in range(200):
        base = np.array(SQUARE) * rng.uniform(0.1, 10.0) + rng.uniform(-1e3, 1e3, 3)
        facets.append(base + rng.normal(scale=10.0 ** rng.uniform(-14, -1), size=(4, 3)))
    for coords in facets:
        assert q4_warpage(coords) == equation7_frame(coords)[2]
    # the vectorized screen agrees to rounding (the exact replica decides near the threshold)
    from anyfem.post.result_axes_binding import _q4_warpage_many

    batch = _q4_warpage_many(np.array(facets))
    exact = np.array([q4_warpage(coords) for coords in facets])
    assert np.all(np.abs(batch - exact) <= 1.0e-9 * exact + 1.0e-15)


def test_shape_function_derivatives_are_the_solvers(solved):
    from anyfem.post.result_axes_binding import _DERIVATIVES, _RULES

    record, _mesh, _policy, _rules, solution = solved
    fe = solution.built.fe_model
    for row, eid in enumerate(record["element_ids"]):
        element = fe.mesh.elements[int(eid)]
        rule = _RULES[(record["branch"][row], len(element.node_ids))]
        d_xi, d_eta = _DERIVATIVES[rule[2]](rule[1])
        for k, (x, y) in enumerate(rule[1]):
            _n, s_xi, s_eta = element.compute_shape_functions(float(x), float(y))
            assert np.abs(np.asarray(s_xi) - d_xi[k]).max() <= 8 * np.finfo(float).eps
            assert np.abs(np.asarray(s_eta) - d_eta[k]).max() <= 8 * np.finfo(float).eps
        break


def test_v2d_director_tilted_with_its_normals_is_refused(v2d):
    """Codex A r2 #2: the director must be the reference normal ANYfem built
    (the mesh's owner normal, or the facet normal when faceted)."""

    record, mesh, policy, _solution = v2d
    damaged = copy.deepcopy(record)
    lo, hi = record["station_offsets"][0], record["station_offsets"][1]
    director = damaged["physical_reference_director"][0]
    tilt = np.cross(director, [1.0, 0.0, 0.0])
    tilted = director + 5.0e-7 * tilt / np.linalg.norm(tilt)
    tilted /= np.linalg.norm(tilted)
    damaged["physical_reference_director"][0] = tilted
    for fam in ("membrane", "bending", "shear"):
        damaged[f"{fam}_basis_normals"][lo:hi] = tilted
    _reader_accepts(damaged)
    assert _refusal(damaged, mesh, policy).reason in ("basis_normal", "branch_metadata")


@pytest.mark.parametrize("case", sorted(CASES))
def test_reversed_numbered_basis_normals_are_refused(case):
    """Codex A r2 #4: the transform signs numbered bending and shear by the
    basis normal; every present normal must be the node-order geometric one."""

    points, policy, options, _rules = CASES[case]
    record, mesh, policy, _solution = _solved(points, policy, **options)
    offsets = record["station_offsets"]
    checked = 0
    for fam in ("membrane", "bending", "shear"):
        present = [row for row in range(len(record["element_ids"]))
                   if np.isfinite(record[f"{fam}_basis_normals"][offsets[row]:offsets[row + 1]]).all()]
        if not present:
            continue
        lo, hi = offsets[present[0]], offsets[present[0] + 1]
        checked += 1
        damaged = copy.deepcopy(record)
        damaged[f"{fam}_basis_normals"][lo:hi] *= -1.0
        _reader_accepts(damaged)
        assert _refusal(damaged, mesh, policy).reason == "basis_normal", fam
    assert checked >= 2


def test_thickness_is_the_solved_plate_thickness(planar):
    record, mesh, policy, _solution = planar
    damaged = copy.deepcopy(record)
    damaged["thickness"][0] *= 2.0
    _reader_accepts(damaged)
    refusal = _refusal(damaged, mesh, policy)
    assert refusal.reason == "branch_metadata" and "plate thickness" in refusal.detail


def _stacked(record, mesh):
    """The mesh with a second shell on the first shell's nodes (a duplicated
    face), and the record with that shell's row (a copy of the first)."""

    stacked = copy.copy(mesh)
    stacked.quads = dict(mesh.quads)
    stacked.elements_of_face = {face: list(elements) for face, elements in mesh.elements_of_face.items()}
    first = int(record["element_ids"][0])
    twin = max(stacked.quads) + 1
    stacked.quads[twin] = stacked.quads[first]
    face = next(f for f, elements in stacked.elements_of_face.items() if first in elements)
    stacked.elements_of_face[face] = list(stacked.elements_of_face[face]) + [twin]
    damaged = copy.deepcopy(record)
    n = record["station_offsets"][1] - record["station_offsets"][0]
    for key, value in list(damaged.items()):
        if key in ("schema", "provenance"):
            continue
        if key == "station_offsets":
            damaged[key] = np.append(value, value[-1] + n)
        elif isinstance(value, np.ndarray) and value.shape[:1] == record["station_positions"].shape[:1]:
            damaged[key] = np.concatenate([value, value[:n]])
        elif isinstance(value, np.ndarray):
            damaged[key] = np.concatenate([value, value[:1]])
        else:
            damaged[key] = list(value) + [value[0]]
    damaged["element_ids"][-1] = twin
    return stacked, damaged, first, twin


def test_coincident_stations_make_their_rows_unusable(planar):
    """Codex A r2 #3: stations within the position tolerance of each other
    cannot be tied to their natural points by position; the rows bind but are
    refused for use (AXES_STATIONS_AMBIGUOUS), here two shells stacked on the
    same nodes (a duplicated face)."""

    from anyfem.post.result_axes_binding import AXES_STATIONS_AMBIGUOUS

    record, mesh, policy, _solution = planar
    stacked, damaged, first, twin = _stacked(record, mesh)
    bound = bind_shell_axes_record(damaged, stacked, policy, _faces(stacked))
    refused = {int(e) for e, r in zip(bound.element_ids, bound.row_refusals) if r}
    assert refused == {first, twin}
    assert set(bound.row_refusals) == {"", AXES_STATIONS_AMBIGUOUS}


def test_a_refused_family_keeps_its_branch_convention(planar):
    """Codex A r1 #5: conventions are emitted for every family of an admitted row."""

    record, mesh, policy, _solution = planar
    damaged = copy.deepcopy(record)
    lo, hi = record["station_offsets"][0], record["station_offsets"][1]
    damaged["shear_certified"][0] = False
    damaged["shear_refusal_reason"][0] = "unresolvable_family"  # no evidence against the frame
    damaged["shear_vectors"][lo:hi] = np.nan
    damaged["shear_basis_normals"][lo:hi] = np.nan
    damaged["shear_normal_components"][lo:hi] = np.nan
    bind_shell_axes_record(damaged, mesh, policy, _faces(mesh))
    damaged["shear_convention"][0] = "physical_director"
    _reader_accepts(damaged)
    assert _refusal(damaged, mesh, policy).reason == "branch_metadata"


# ------------------------------------------------------------- Codex A round 3
CODEX_R3_FACET = np.array([
    [-0.43173808476823217, -1.2228967598581983, -1.8470334401268407],
    [0.3293711662595826, -0.8845093172010817, -2.4003928591772934],
    [0.2908484717337691, -0.9253121884033796, -2.3855457981865893],
    [-0.7618720251800596, -1.3921761077067731, -1.6195202053216828],
])


def test_the_warpage_decision_is_the_solvers_at_the_threshold():
    """Codex A r3 #1: a genuine warped facet (solver warpage 1.0000001e-10)
    that the vectorized screen alone put below the threshold.

    The solver's own rounding depends on the processor (0.9999993e-10 with
    OpenBLAS's Haswell kernels), so its side of the threshold is not asserted:
    the value must be the solver's to the last bit, which the screen's is not."""

    from anyfesolver.e4_pl_element import equation7_frame

    from anyfem.post.result_axes_binding import Q4_PLANAR_TOLERANCE, _q4_warpage_many, q4_warpage_many

    genuine = equation7_frame(CODEX_R3_FACET)[2]
    assert genuine == pytest.approx(Q4_PLANAR_TOLERANCE, rel=1e-5)
    assert _q4_warpage_many(CODEX_R3_FACET[None])[0] != genuine
    assert q4_warpage_many(CODEX_R3_FACET[None])[0] == genuine
    # facets around the threshold, near and far from the origin
    rng = np.random.default_rng(11)
    facets = []
    for _ in range(3000):
        base = np.array(SQUARE) * rng.uniform(0.05, 5.0) + rng.uniform(-1e4, 1e4, 3) * rng.choice([0.0, 1e-3, 1.0])
        lift = np.zeros((4, 3))
        lift[2, 2] = 4.0 * Q4_PLANAR_TOLERANCE * rng.uniform(0.7, 1.4) * np.linalg.norm(base[2] - base[0])
        rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        facets.append((base + lift) @ rotation.T)
    facets = np.array(facets)
    mine = q4_warpage_many(facets) > Q4_PLANAR_TOLERANCE
    solver = np.array([equation7_frame(f)[2] > Q4_PLANAR_TOLERANCE for f in facets])
    assert np.array_equal(mine, solver)
    assert 0 < solver.sum() < len(solver)


def test_the_frame_evidence_reasons_are_the_solvers():
    from anyfesolver import shell_axes_outputs

    from anyfem.post.result_axes_binding import _FRAME_EVIDENCE

    assert tuple(shell_axes_outputs._FRAME_EVIDENCE) == _FRAME_EVIDENCE


def test_stacked_stations_stay_ambiguous_when_stored_positions_are_nudged_apart(planar):
    """Codex A r3 #2: ambiguity is decided on the re-derived positions with
    the admitted neighbourhoods (sum of the tolerances), not on the stored
    positions."""

    from anyfem.post.result_axes_binding import AXES_STATIONS_AMBIGUOUS

    record, mesh, policy, _solution = planar
    stacked, damaged, first, twin = _stacked(record, mesh)
    n = int(record["station_offsets"][1] - record["station_offsets"][0])
    tolerance = 1.0e-12 * np.sqrt(2.0) * 0.25 + 8.0 * np.finfo(float).eps * 1.0
    damaged["station_positions"][:n, 0] += 0.75 * tolerance
    damaged["station_positions"][-n:, 0] -= 0.75 * tolerance
    bound = bind_shell_axes_record(damaged, stacked, policy, _faces(stacked))
    assert {int(e) for e, r in zip(bound.element_ids, bound.row_refusals) if r == AXES_STATIONS_AMBIGUOUS} \
        == {first, twin}


def test_an_empty_record_needs_no_thickness_table(tmp_path):
    """Codex A r3 #3: a beam-only axes job writes an empty record and no
    plate thickness table; it binds (nothing to bind)."""

    from test_analyses import strut_project
    from test_shell_axes_record import _run_job

    from anyfem.io.artifacts import ArtifactStore
    from anyfem.io.result_artifact import write_solution_artifact

    project, _section, _start, _end = strut_project()
    flags = dict(requested_stress=True, requested_global_stress=True)
    solution = _run_job(project, "Linear static", solve_linear_static, True, target_size=0.25, job_flags=flags)
    store = ArtifactStore(tmp_path / "beam.anyfem")
    identity = dict(mesh_id="mesh", document_id=project.document_id, model_hash="model", mesh_hash="hash")
    mesh_ref = store.write_mesh(solution.built.mesh, **identity)
    dataset = store.open_result(write_solution_artifact(store, solution, job_id="beam", analysis_hash="a",
                                                        **identity))
    assert "shell_face_thickness_m" not in dataset.table_keys
    bound = bind_artifact_shell_axes(dataset, 0, store, mesh_ref)
    assert bound.element_ids.size == 0


def test_basis_normals_must_be_unit_and_present_where_the_frame_is_certified(planar, v2d):
    """Codex A r3 #4."""

    record, mesh, policy, _solution = planar
    row = next(r for r in range(len(record["element_ids"]))
               if np.isfinite(record["bending_basis_normals"][record["station_offsets"][r]]).all())
    lo, hi = record["station_offsets"][row], record["station_offsets"][row + 1]
    damaged = copy.deepcopy(record)
    damaged["bending_basis_normals"][lo:hi] *= 1.000000001
    _reader_accepts(damaged)
    assert _refusal(damaged, mesh, policy).reason == "basis_normal"
    record, mesh, policy, _solution = v2d
    lo, hi = record["station_offsets"][0], record["station_offsets"][1]
    assert all(record[f"{fam}_certified"][0] for fam in ("membrane", "bending", "shear"))
    damaged = copy.deepcopy(record)
    for fam in ("membrane", "bending", "shear"):
        damaged[f"{fam}_basis_normals"][lo:hi] = np.nan
    damaged["shear_normal_components"][lo:hi] = np.nan
    _reader_accepts(damaged)
    assert _refusal(damaged, mesh, policy).reason == "basis_normal"


def test_the_shear_normal_diagnostic_is_the_stored_product(planar):
    """Codex A r3 #5."""

    record, mesh, policy, _solution = planar
    row = next(r for r in range(len(record["element_ids"]))
               if np.isfinite(record["shear_normal_components"][record["station_offsets"][r]]))
    lo = record["station_offsets"][row]
    damaged = copy.deepcopy(record)
    damaged["shear_normal_components"][lo] += 1.0
    _reader_accepts(damaged)
    assert _refusal(damaged, mesh, policy).reason == "shear_normal_components"


# ------------------------------------------------------------- Codex A round 4
def test_a_v2d_owner_normal_unit_only_to_rounding_binds(v2d):
    """Codex A r4 #1: the mesh admits owner normals unit to 1e-12; the solver
    normalizes them; the binder compares with the normalized vector."""

    record, mesh, policy, _solution = v2d
    stretched = copy.copy(mesh)
    preparation = copy.deepcopy(dict(mesh.structural_preparation))
    normals = preparation["qualified_s3"]["element_owner_normals"]
    for key, value in normals.items():
        normals[key] = [float(v) * (1.0 + 5.0e-13) for v in value]
    stretched.structural_preparation = preparation
    bind_shell_axes_record(record, stretched, policy, _faces(stretched))


def test_a_mesh_shell_on_no_face_is_not_expected(planar):
    """Codex A r4 #2: the build adds only face-associated shells."""

    record, mesh, policy, _solution = planar
    extra = copy.copy(mesh)
    extra.quads = dict(mesh.quads)
    extra.quads[max(mesh.quads) + 1] = mesh.quads[int(record["element_ids"][0])]
    bind_shell_axes_record(record, extra, policy, _faces(extra))


def test_one_family_normal_differing_from_the_station_frame_is_refused(planar):
    """Codex A r4 #3: the solver emits one station normal for every present family."""

    record, mesh, policy, _solution = planar
    row = next(r for r in range(len(record["element_ids"]))
               if np.isfinite(record["membrane_basis_normals"][record["station_offsets"][r]]).all())
    lo = record["station_offsets"][row]
    damaged = copy.deepcopy(record)
    damaged["membrane_basis_normals"][lo] += (5.0e-10, 0.0, 0.0)
    damaged["membrane_basis_normals"][lo] /= np.linalg.norm(damaged["membrane_basis_normals"][lo])
    _reader_accepts(damaged)
    assert _refusal(damaged, mesh, policy).reason == "basis_normal"


def test_batch_case_names_are_bound_to_the_artifact(tmp_path):
    """Codex A r4 #5: the reader leaves the case-name binding to D2-2."""

    from test_shell_axes_record import _run_job

    from anyfem import solve_linear_static_many
    from anyfem.io.artifacts import ArtifactStore
    from anyfem.io.result_artifact import write_solution_artifact
    from anyfem.post.shell_axes_record import encode_meta, read_shell_axes_meta

    points, policy, _options, _rules = CASES["e4pl-planar"]
    project = _loaded(points, policy)
    project.load_case("second").add_pressure(project.face(next(iter(project.face_sections))), -5.0e2)
    flags = dict(requested_stress=True, requested_global_stress=True)
    solution = _run_job(project, "Batch linear static", solve_linear_static_many, True, target_size=0.25,
                        load_cases=("default", "second"), job_flags=flags)
    store = ArtifactStore(tmp_path / "batch.anyfem")
    identity = dict(mesh_id="mesh", document_id=project.document_id, model_hash="model", mesh_hash="hash")
    mesh_ref = store.write_mesh(solution.built.mesh, **identity)
    dataset = store.open_result(write_solution_artifact(store, solution, job_id="b", analysis_hash="a", **identity))
    for case in (0, 1):
        bind_artifact_shell_axes(dataset, case, store, mesh_ref)

    class Renamed:
        def __init__(self, inner, which):
            self._inner = inner
            self._shell_axes_validated = None  # validate this view, not the inner one's cache
            meta = read_shell_axes_meta(inner)
            meta["cases"][which[0]][which[1]] = which[2]
            self._meta = encode_meta(meta)

        def table(self, name, rows=None):
            if name == "shell_axes_meta__bytes":
                return self._meta if rows is None else self._meta[rows]
            return self._inner.table(name, rows) if rows is not None else self._inner.table(name)

        def table_shape(self, name):
            return self._meta.shape if name == "shell_axes_meta__bytes" else self._inner.table_shape(name)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    for which in ((0, "case_name", "wrong-case"), (0, "case_label", "static: wrong"), (1, "case_name", "x"),
                  (1, "case_label", "static: x")):
        with pytest.raises(ShellAxesBindingRefusal) as caught:
            bind_artifact_shell_axes(Renamed(dataset, which), 0, store, mesh_ref)
        assert caught.value.reason == "case_identity", which

    # Codex A r6 #5: axes case and load_case_names changed together; the
    # displacement field still names its frame "second"
    def rename_second(meta):
        meta["cases"][1]["case_name"] = "other"
        meta["cases"][1]["case_label"] = "static: other"

    edited = _with_meta(dataset, rename_second)
    real_table = edited.table

    def table(name, rows=None):
        if name == "load_case_names":
            return ["default", "other"]
        return real_table(name, rows)

    edited.table = table
    with pytest.raises(ShellAxesBindingRefusal) as caught:
        bind_artifact_shell_axes(edited, 0, store, mesh_ref)
    assert caught.value.reason == "case_identity" and "displacement" in caught.value.detail


# ------------------------------------------------------------- Codex A round 5
def test_a_repeated_id_in_a_face_list_binds_like_the_build(planar):
    """Codex A r5 #1: the build adds a repeated id again in place."""

    record, mesh, policy, _solution = planar
    repeated = copy.copy(mesh)
    repeated.elements_of_face = {face: list(elements) + list(elements[:1])
                                 for face, elements in mesh.elements_of_face.items()}
    bind_shell_axes_record(record, repeated, policy, _faces(repeated))


@pytest.mark.parametrize("ambiguity", ["quad_and_tri", "shell_and_beam", "shell_and_coupling", "two_faces"])
def test_an_ambiguous_mesh_is_refused_mesh_ambiguous(planar, ambiguity):
    """Owner decision 2026-11-29 (option 1), the r5-r6 reconstruction cases:
    an id in two element tables or listed on two faces depends on build-time
    order the mesh store does not keep; refused typed, deliberately."""

    record, mesh, policy, _solution = planar
    first = int(record["element_ids"][0])
    changed = copy.copy(mesh)
    if ambiguity == "quad_and_tri":
        changed.tris = dict(mesh.tris)
        changed.tris[first] = tuple(mesh.quads[first][:3])
    elif ambiguity == "shell_and_coupling":  # Codex A r7: a coupling installed at a shell's id
        changed.couplings = dict(mesh.couplings)
        changed.couplings[first] = object()
    elif ambiguity == "shell_and_beam":
        changed.beams = dict(mesh.beams)
        changed.beams[first] = tuple(mesh.quads[first][:2])
    else:
        changed.elements_of_face = {face: list(elements) for face, elements in mesh.elements_of_face.items()}
        changed.elements_of_face[max(changed.elements_of_face) + 1] = [first]
    refusal = _refusal(record, changed, policy)
    assert (refusal.code, refusal.reason, refusal.element_id) == (AXES_RECORD_MISMATCH, "mesh_ambiguous", first)


def test_v2d_normals_are_the_director_exactly(v2d):
    """Codex A r5 #3: tilted normals (inside the geometric bound) are refused."""

    record, mesh, policy, _solution = v2d
    lo, hi = record["station_offsets"][0], record["station_offsets"][1]
    damaged = copy.deepcopy(record)
    for fam in ("membrane", "bending", "shear"):
        normals = damaged[f"{fam}_basis_normals"][lo:hi]
        normals += (5.0e-10, 0.0, 0.0)
        normals /= np.linalg.norm(normals, axis=1)[:, None]
    damaged["shear_normal_components"][lo:hi] = np.einsum(
        "ij,ij->i", damaged["shear_basis_normals"][lo:hi], damaged["shear_vectors"][lo:hi])
    _reader_accepts(damaged)
    assert _refusal(damaged, mesh, policy).reason in ("basis_normal", "branch_metadata")


def test_rows_out_of_the_build_order_are_refused(planar):
    """Codex A r5 #5: rows reversed together with their station spans."""

    record, mesh, policy, _solution = planar
    order = np.arange(len(record["element_ids"]))[::-1]
    offsets = record["station_offsets"]
    stations = np.concatenate([np.arange(offsets[r], offsets[r + 1]) for r in order])
    damaged = {}
    for key, value in record.items():
        if key in ("schema", "provenance"):
            damaged[key] = value
        elif key == "station_offsets":
            damaged[key] = np.concatenate([[0], np.cumsum(np.diff(offsets)[order])])
        elif isinstance(value, np.ndarray) and value.shape[:1] == record["station_positions"].shape[:1]:
            damaged[key] = value[stations]
        elif isinstance(value, np.ndarray):
            damaged[key] = value[order]
        else:
            damaged[key] = [value[r] for r in order]
    _reader_accepts(damaged)
    assert _refusal(damaged, mesh, policy).reason == "row_order"


def test_face_order_is_free_but_order_within_a_face_is_bound(tmp_path):
    """The mesh store sorts face keys (1, 10, 11, ..., 2): a genuine record of
    a many-face model bound to the codec's mesh keeps only the order within
    each face (found on the 60 m barge: a global order check falsely refused)."""

    project = Project(name="strip")
    project.add_material(steel("S355", THICKNESS))
    project.add_plate_section("plate", thickness=THICKNESS, material="S355")
    points = project.geometry.add_points([(float(x), y, 0.0) for y in (0.0, 1.0) for x in range(12)])
    faces = []
    for x in range(11):
        edges = project.geometry.add_polyline([points[x], points[x + 1], points[12 + x + 1], points[12 + x]],
                                              close=True)
        faces.append(project.geometry.add_face(edges))
        project.assign_plate(faces[-1], "plate")
        project.add_support(pinned(project.edge(edges[0])))
    project.load_case().add_pressure(project.face(faces[0]), 1.0e3)
    project.shell_formulation_policy = ShellFormulationPolicy.current_default()
    mesh = project.generate_mesh(0.5)
    solution = solve_linear_static(project, mesh=mesh)
    record = recover_shell_axes_record(solution.built.fe_model, np.asarray(solution.displacements, float))
    from anyfem.io.artifacts import ArtifactStore

    store = ArtifactStore(tmp_path / "strip.anyfem")
    reread = store.read_mesh(store.write_mesh(mesh, mesh_id="m", document_id="d", model_hash="h", mesh_hash="h"))
    assert list(reread.elements_of_face) != list(mesh.elements_of_face)  # the store's face order differs
    bind_shell_axes_record(record, reread, project.shell_formulation_policy, _faces(reread))


# ------------------------------------------------------------- Codex A round 6
def _with_meta(dataset, edit):
    from anyfem.post.shell_axes_record import encode_meta, read_shell_axes_meta

    class Edited:
        def __init__(self, inner):
            self._inner = inner
            self._shell_axes_validated = None
            meta = read_shell_axes_meta(inner)
            edit(meta)
            self._meta = encode_meta(meta)

        def table(self, name, rows=None):
            if name == "shell_axes_meta__bytes":
                return self._meta if rows is None else self._meta[rows]
            return self._inner.table(name, rows) if rows is not None else self._inner.table(name)

        def table_shape(self, name):
            return self._meta.shape if name == "shell_axes_meta__bytes" else self._inner.table_shape(name)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    return Edited(dataset)


def test_the_single_case_label_is_bound(stored):
    """Codex A r6 #4: linear static is labelled 'static' by solve/run.py."""

    store, dataset, mesh_ref = stored

    def relabel(meta):
        meta["cases"][0]["case_label"] = "anything"

    with pytest.raises(ShellAxesBindingRefusal) as caught:
        bind_artifact_shell_axes(_with_meta(dataset, relabel), 0, store, mesh_ref)
    assert caught.value.reason == "case_identity"


def test_rows_of_one_face_are_one_contiguous_block(planar):
    """Codex A r7 P3: the build emits each face as one block."""

    record, mesh, policy, _solution = planar
    face, elements = next(iter(mesh.elements_of_face.items()))
    two = copy.copy(mesh)
    half = len(elements) // 2
    two.elements_of_face = {face: list(elements[:half]), max(mesh.elements_of_face) + 1: list(elements[half:])}
    bind_shell_axes_record(record, two, policy, _faces(two))
    # interleave: the second face's first row moved between the first face's rows
    order = list(range(len(record["element_ids"])))
    order.insert(1, order.pop(half))
    offsets = record["station_offsets"]
    stations = np.concatenate([np.arange(offsets[r], offsets[r + 1]) for r in order])
    damaged = {}
    for key, value in record.items():
        if key in ("schema", "provenance"):
            damaged[key] = value
        elif key == "station_offsets":
            damaged[key] = np.concatenate([[0], np.cumsum(np.diff(offsets)[order])])
        elif isinstance(value, np.ndarray) and value.shape[:1] == record["station_positions"].shape[:1]:
            damaged[key] = value[stations]
        elif isinstance(value, np.ndarray):
            damaged[key] = value[order]
        else:
            damaged[key] = [value[r] for r in order]
    _reader_accepts(damaged)
    with pytest.raises(ShellAxesBindingRefusal) as caught:
        bind_shell_axes_record(damaged, two, policy, _faces(two))
    assert caught.value.reason == "row_order"
