"""Bind a stored shell result-axes record to the solved mesh (direction programme D2-2).

The D2-1 reader (``post.shell_axes_record.read_shell_axes_table``) checks a
stored record's structure and its own invariants only (owner decision
2026-11-27, option A).  Before any value of the record is used, D2-2 binds it
to the mesh the analysis solved and to the solver's recovery rules, and
refuses an unbound or mismatched record as a whole with a typed refusal
(``ShellAxesBindingRefusal``, code ``AXES_RECORD_MISMATCH``, or
``AXES_ANALYSIS_NOT_QUALIFIED`` for a result solved on moved geometry):

* the record's element ids are unique and are exactly the solved mesh's shell
  elements (no unknown id, no non-shell id, no shell left out);
* each element's branch is one the project's shell formulation policy builds
  for its node count;
* each element's station count is its branch's recovery rule;
* each station position is the shape-function interpolation of the element's
  solved nodes at the rule's natural point, in the rule's order, to
  ``1e-12 h + 64 eps max|x|`` (h: the element's bounding-box diagonal;
  the second term is the rounding of the interpolation itself);
* the branch metadata agrees with the branch: director polarity, physical
  reference director (present and unit exactly where the branch has one),
  offsets (V2D only), positive thickness, and each certified family's sign
  convention.  An element whose metadata the solver module refused keeps the
  refusal (a missing metadata entry is then allowed, a present one must still
  be consistent); D2-2's transform refuses its signed families.

A whole-record refusal (not per element) is deliberate: a shifted station
offset table keeps the total station count while moving a station to the
neighbouring shell, so one mismatch makes every row suspect.

The station rules are those of the pinned solver (ANYfeSolver 3bb126075):
``ShellElement.gauss_points`` (3: three interior points, 6: seven-point
Dunavant, 4: 2x2 in tensor order, 8: 3x3 with xi fastest; ANYfem never builds
reduced integration, so an 8-node shell has 9 stations), the qualified Q4
``_GAUSS`` table (counter-clockwise) for planar e4-pl, the legacy 2x2 table for
warped e4-pl (both with and without a reference normal) and the Hammer points
for V2D.  The tables are copied here (no solver import at evaluation time) and
pinned against the solver by tests.  Qualified S3 is never built by ANYfem and
is refused.

Trust boundary A'' (owner): in contract are records ANYfem's own worker and
writer produced and meshes ANYfem's own mesh store returned; crafted records
or meshes are never admitted, but detecting them is not guaranteed.

Pure numpy; no Qt, no solver import.  Vectorized per station rule.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "AXES_RECORD_MISMATCH",
    "BoundShellAxes",
    "ShellAxesBindingRefusal",
    "bind_artifact_shell_axes",
    "bind_shell_axes_record",
    "read_shell_axes_case",
    "station_rule",
]

AXES_RECORD_MISMATCH = "AXES_RECORD_MISMATCH"
AXES_ANALYSIS_NOT_QUALIFIED = "AXES_ANALYSIS_NOT_QUALIFIED"

FAMILIES = ("membrane", "bending", "shear")
OFFSET_KEYS = (
    "reference_surface_offset",
    "section_origin_offset_from_reference",
    "physical_bottom_offset_from_reference",
    "physical_top_offset_from_reference",
)

#: Relative station-position tolerance (times the element size), plus the
#: rounding allowance of the interpolation (times eps and the coordinate size).
POSITION_RELATIVE_TOLERANCE = 1.0e-12
POSITION_ROUNDING_ULPS = 64.0
#: |director| must be 1 to this (the solver stores polarity * unit normal).
DIRECTOR_UNIT_TOLERANCE = 1.0e-12


class ShellAxesBindingRefusal(ValueError):
    """The stored record does not bind to the solved mesh; nothing of it may be used."""

    def __init__(self, reason: str, detail: str, element_id: Optional[int] = None,
                 code: str = AXES_RECORD_MISMATCH) -> None:
        self.code = code
        self.reason = reason
        self.element_id = element_id
        self.detail = detail
        where = "" if element_id is None else f" (element {element_id})"
        super().__init__(f"[{code}] {reason}{where}: {detail}")


# ------------------------------------------------------------ station rules
_G = 1.0 / math.sqrt(3.0)
_LEGACY_2X2 = np.array([[-_G, -_G], [_G, -_G], [-_G, _G], [_G, _G]])
_E4PL_2X2 = np.array([[-_G, -_G], [_G, -_G], [_G, _G], [-_G, _G]])
_S6 = math.sqrt(0.6)
_LEGACY_3X3 = np.array([[x, y] for y in (-_S6, 0.0, _S6) for x in (-_S6, 0.0, _S6)])
_TRI3 = np.array([[1.0 / 6.0, 1.0 / 6.0], [2.0 / 3.0, 1.0 / 6.0], [1.0 / 6.0, 2.0 / 3.0]])
_A1, _B1 = 0.059715871789770, 0.470142064105115
_A2, _B2 = 0.797426985353087, 0.101286507323456
_TRI7 = np.array([[1.0 / 3.0, 1.0 / 3.0], [_B1, _B1], [_A1, _B1], [_B1, _A1],
                  [_B2, _B2], [_A2, _B2], [_B2, _A2]])
_HAMMER = _TRI3


def _shape_q4(points: np.ndarray) -> np.ndarray:
    xi, eta = points[:, 0:1], points[:, 1:2]
    corners = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    return 0.25 * (1.0 + xi * corners[:, 0]) * (1.0 + eta * corners[:, 1])


def _shape_q8(points: np.ndarray) -> np.ndarray:
    xi, eta = points[:, 0:1], points[:, 1:2]
    corners = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    xc, yc = corners[:, 0], corners[:, 1]
    n_corner = 0.25 * (1.0 + xi * xc) * (1.0 + eta * yc) * (xi * xc + eta * yc - 1.0)
    n4 = 0.5 * (1.0 - xi * xi) * (1.0 - eta)
    n5 = 0.5 * (1.0 + xi) * (1.0 - eta * eta)
    n6 = 0.5 * (1.0 - xi * xi) * (1.0 + eta)
    n7 = 0.5 * (1.0 - xi) * (1.0 - eta * eta)
    return np.hstack([n_corner, n4, n5, n6, n7])


def _shape_t3(points: np.ndarray) -> np.ndarray:
    r, s = points[:, 0:1], points[:, 1:2]
    return np.hstack([1.0 - r - s, r, s])


def _shape_t6(points: np.ndarray) -> np.ndarray:
    r, s = points[:, 0:1], points[:, 1:2]
    l1, l2, l3 = 1.0 - r - s, r, s
    return np.hstack([l1 * (2.0 * l1 - 1.0), l2 * (2.0 * l2 - 1.0), l3 * (2.0 * l3 - 1.0),
                      4.0 * l1 * l2, 4.0 * l2 * l3, 4.0 * l3 * l1])


#: (branch, node count) -> (rule name, natural points, shape functions)
_RULES: Dict[Tuple[str, int], Tuple[str, np.ndarray, Any]] = {
    ("legacy", 3): ("legacy-t3", _TRI3, _shape_t3),
    ("legacy", 6): ("legacy-t6", _TRI7, _shape_t6),
    ("legacy", 4): ("legacy-q4", _LEGACY_2X2, _shape_q4),
    ("legacy", 8): ("legacy-q8", _LEGACY_3X3, _shape_q8),
    ("e4pl-planar", 4): ("e4pl-planar", _E4PL_2X2, _shape_q4),
    ("e4pl-warped", 4): ("e4pl-warped", _LEGACY_2X2, _shape_q4),
    ("e4pl-warped-unreferenced", 4): ("e4pl-warped-unreferenced", _LEGACY_2X2, _shape_q4),
    ("v2d", 3): ("v2d", _HAMMER, _shape_t3),
}

#: Branches each policy formulation token builds (solve/build.py: the policy
#: picks the formulation by node count; e4-pl Q4 recovers on one of three
#: branches depending on warpage and reference normal).
_BRANCHES_OF_FORMULATION = {
    "legacy": ("legacy",),
    "legacy-s3": ("legacy",),
    "e4-pl": ("e4pl-planar", "e4pl-warped", "e4pl-warped-unreferenced"),
    "e4-pl-s3-v2d": ("v2d",),
}

_NUMBERED = {"membrane": "polarity_even", "bending": "numbered_normal", "shear": "numbered_normal"}
_DIRECTOR = {"membrane": "polarity_even", "bending": "physical_director", "shear": "physical_director"}


def station_rule(branch: str, node_count: int) -> Optional[Tuple[str, np.ndarray, np.ndarray]]:
    """(rule name, natural points, shape-function matrix (stations x nodes)) or None."""

    rule = _RULES.get((branch, node_count))
    if rule is None:
        return None
    name, points, shape = rule
    return name, points, shape(points)


# ------------------------------------------------------------------ binding
@dataclass(frozen=True)
class BoundShellAxes:
    """A record bound to its solved mesh: the record (unchanged), and per row
    the element's node count, station rule and whether its metadata is usable."""

    record: Mapping[str, Any]
    element_ids: np.ndarray
    node_counts: np.ndarray
    rules: Tuple[str, ...]
    metadata_usable: np.ndarray


def _policy_formulation(policy: Any, node_count: int) -> str:
    return str(policy.for_node_count(node_count))


def _shell_connectivity(mesh: Any) -> Dict[int, Tuple[int, ...]]:
    shells: Dict[int, Tuple[int, ...]] = {}
    for table in (mesh.quads, mesh.tris):
        for eid, nodes in table.items():
            shells[int(eid)] = tuple(int(n) for n in nodes)
    return shells


def bind_shell_axes_record(record: Mapping[str, Any], mesh: Any, policy: Any,
                           node_positions: Optional[Mapping[int, Any]] = None) -> BoundShellAxes:
    """Bind one case's ``record`` (D2-1 columns) to the solved ``mesh``
    (anymesher ``Mesh``: ``nodes``, ``quads``, ``tris``) under the shell
    formulation ``policy``; raise ``ShellAxesBindingRefusal`` on any mismatch.

    ``node_positions`` (optional) overrides the mesh node coordinates; the
    caller passes the solved reference coordinates when they differ from the
    mesh record (only the mesh record is qualified, see
    ``bind_artifact_shell_axes``).
    """

    ids = np.asarray(record["element_ids"])
    n_e = int(ids.size)
    offsets = np.asarray(record["station_offsets"])
    if offsets.shape != (n_e + 1,) or (n_e and int(offsets[0]) != 0):
        raise ShellAxesBindingRefusal("record_malformed", f"station offsets {offsets.shape} for {n_e} shells")
    counts = np.diff(offsets)
    if np.any(counts < 0):
        raise ShellAxesBindingRefusal("record_malformed", "station offsets decrease")
    if len(set(ids.tolist())) != n_e:
        raise ShellAxesBindingRefusal("duplicate_element", "element ids are not unique")

    shells = _shell_connectivity(mesh)
    for row in range(n_e):
        eid = int(ids[row])
        if eid not in shells:
            raise ShellAxesBindingRefusal("unknown_element", "not a shell element of the solved mesh", eid)
    if len(shells) != n_e:
        missing = sorted(set(shells) - set(int(e) for e in ids))
        raise ShellAxesBindingRefusal("missing_element", f"{len(missing)} solved shells have no record row, "
                                      f"e.g. {missing[:5]}")

    positions_of = mesh.nodes if node_positions is None else node_positions
    refusal = record["element_refusal"]
    branch = record["branch"]
    node_counts = np.array([len(shells[int(eid)]) for eid in ids], dtype=np.int64)
    rules = [""] * n_e
    metadata_usable = np.zeros(n_e, dtype=bool)
    # rows per (rule, node count), for one vectorized position check per rule
    groups: Dict[Tuple[str, int], list] = {}
    for row in range(n_e):
        eid = int(ids[row])
        nodes = node_counts[row]
        if refusal[row]:
            # a refused shell carries no stations and none of an admitted shell's data
            if counts[row] != 0 or branch[row]:
                raise ShellAxesBindingRefusal("refused_shell_with_data", "a refused shell carries stations", eid)
            continue
        formulation = _policy_formulation(policy, int(nodes))
        if branch[row] not in _BRANCHES_OF_FORMULATION.get(formulation, ()):
            raise ShellAxesBindingRefusal(
                "branch_formulation", f"branch {branch[row]!r} is not built by formulation {formulation!r} "
                f"for {nodes} nodes", eid)
        rule = _RULES.get((branch[row], int(nodes)))
        if rule is None:
            raise ShellAxesBindingRefusal("branch_formulation", f"no station rule for branch {branch[row]!r} "
                                          f"with {nodes} nodes", eid)
        if counts[row] != len(rule[1]):
            raise ShellAxesBindingRefusal("station_count", f"{int(counts[row])} stations, the "
                                          f"{rule[0]} rule has {len(rule[1])}", eid)
        rules[row] = rule[0]
        metadata_usable[row] = _check_metadata(record, row, eid, branch[row])
        groups.setdefault((branch[row], int(nodes)), []).append(row)

    stored = np.asarray(record["station_positions"], dtype=float)
    eps = np.finfo(float).eps
    for (name, nodes), rows in groups.items():
        _rule, _points, shape = _RULES[(name, nodes)]
        n_matrix = shape(_points)
        rows_a = np.asarray(rows)
        coords = np.empty((len(rows), nodes, 3))
        for k, row in enumerate(rows):
            for j, node in enumerate(shells[int(ids[row])]):
                coords[k, j] = positions_of[node]
        expected = np.einsum("sn,enk->esk", n_matrix, coords)
        starts = offsets[rows_a]
        index = starts[:, None] + np.arange(len(_points))[None, :]
        actual = stored[index]
        size = np.linalg.norm(coords.max(axis=1) - coords.min(axis=1), axis=1)
        magnitude = np.abs(coords).max(axis=(1, 2))
        tolerance = POSITION_RELATIVE_TOLERANCE * size + POSITION_ROUNDING_ULPS * eps * magnitude
        error = np.linalg.norm(actual - expected, axis=2).max(axis=1)
        bad = ~(error <= tolerance)  # NaN fails
        if np.any(bad):
            k = int(np.argmax(bad))
            raise ShellAxesBindingRefusal(
                "station_position", f"station off the {_rule} shape-function position by {error[k]:.3e} m "
                f"(tolerance {tolerance[k]:.3e} m)", int(ids[rows[k]]))
    return BoundShellAxes(record=record, element_ids=ids, node_counts=node_counts, rules=tuple(rules),
                          metadata_usable=metadata_usable)


def _check_metadata(record: Mapping[str, Any], row: int, eid: int, branch: str) -> bool:
    """Branch metadata of one admitted row; True when its metadata is usable
    (no solver metadata refusal)."""

    def refuse(detail: str) -> None:
        raise ShellAxesBindingRefusal("branch_metadata", f"{branch}: {detail}", eid)

    thickness = float(record["thickness"][row])
    if not (math.isfinite(thickness) and thickness > 0.0):
        refuse(f"admitted shell without a positive thickness ({thickness!r})")
    polarity = int(record["director_polarity"][row])
    director = np.asarray(record["physical_reference_director"][row], dtype=float)
    has_director = bool(np.all(np.isfinite(director)))
    if not has_director and not bool(np.all(np.isnan(director))):
        refuse("partial physical reference director")
    offsets = np.array([float(record[key][row]) for key in OFFSET_KEYS])
    has_offsets = np.isfinite(offsets)
    metadata_refused = bool(record["metadata_refusal"][row])

    referenced = polarity != 0 or has_director
    if branch in ("legacy", "e4pl-warped-unreferenced"):
        directed = False
    elif branch in ("e4pl-warped", "v2d"):
        directed = True
    elif branch == "e4pl-planar":
        directed = referenced
    else:
        refuse("branch has no qualified metadata rule")
        directed = False
    if directed:
        if polarity not in (-1, 1):
            refuse(f"director polarity {polarity}, expected +1 or -1")
        if has_director:
            if abs(float(np.linalg.norm(director)) - 1.0) > DIRECTOR_UNIT_TOLERANCE:
                refuse("physical reference director is not a unit vector")
        elif not metadata_refused:
            refuse("no physical reference director")
    else:
        if polarity != 0:
            refuse(f"director polarity {polarity} on a branch without a director")
        if has_director:
            refuse("physical reference director on a branch without a director")
    if branch == "v2d":
        if not has_offsets.all() and not metadata_refused:
            refuse("missing surface offsets")
        # the V2D basis normal is the owner normal; its director is polarity * owner normal
        if has_director:
            lo, hi = int(record["station_offsets"][row]), int(record["station_offsets"][row + 1])
            for fam in FAMILIES:
                normals = np.asarray(record[f"{fam}_basis_normals"][lo:hi], dtype=float)
                if np.all(np.isfinite(normals)) and normals.size:
                    if np.abs(normals - polarity * director[None, :]).max() > DIRECTOR_UNIT_TOLERANCE:
                        refuse(f"{fam} basis normal is not polarity times the physical reference director")
    elif has_offsets.any():
        refuse("surface offsets on a branch without them")
    conventions = _DIRECTOR if directed else _NUMBERED
    for fam in FAMILIES:
        if bool(record[f"{fam}_certified"][row]):
            convention = record[f"{fam}_convention"][row]
            if convention != conventions[fam]:
                refuse(f"certified {fam} has convention {convention!r}, the branch uses {conventions[fam]!r}")
    return not metadata_refused


# ------------------------------------------------------------ from artifacts
def read_shell_axes_case(dataset: Any, case: int) -> Dict[str, Any]:
    """Every record column of one case, read through the D2-1 reader."""

    from .shell_axes_record import _record_columns, read_shell_axes_table

    record: Dict[str, Any] = {}
    for key in _record_columns():
        record[key] = read_shell_axes_table(dataset, key, case)
    return record


def bind_artifact_shell_axes(dataset: Any, case: int, mesh: Any) -> BoundShellAxes:
    """Read one case of an opened result and bind it to ``mesh``.

    ``mesh`` is the mesh the caller read with the result's own identity
    (``ArtifactStore.read_mesh(..., mesh_id=identity["mesh_id"],
    mesh_hash=identity["mesh_hash"])``, which verifies the hash).  The shell
    formulation policy comes from the result's submission provenance; a
    result without it, or solved on coordinates other than the mesh record
    (imperfections), is refused.
    """

    from ..model.formulations import ShellFormulationPolicy

    provenance = dataset.metadata("provenance") or {}
    reference = (provenance.get("reference_geometry") or {}).get("kind", "mesh_record")
    if reference != "mesh_record":
        raise ShellAxesBindingRefusal(
            "solved_geometry", f"result solved on {reference!r} coordinates; result axes are qualified "
            "on the mesh record only (imperfect geometry: D2-6)", code=AXES_ANALYSIS_NOT_QUALIFIED)
    submission = provenance.get("submission") or {}
    policy_data = submission.get("shell_formulations") if isinstance(submission, Mapping) else None
    if not isinstance(policy_data, Mapping):
        raise ShellAxesBindingRefusal("no_formulation_policy", "the result names no shell formulation policy")
    try:
        policy = ShellFormulationPolicy.from_dict(policy_data)
    except (TypeError, ValueError, KeyError) as error:
        raise ShellAxesBindingRefusal("no_formulation_policy", f"shell formulation policy: {error}") from None
    return bind_shell_axes_record(read_shell_axes_case(dataset, case), mesh, policy)
