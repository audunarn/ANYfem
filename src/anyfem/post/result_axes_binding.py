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
* each element's branch is one ANYfem builds under the result's shell
  formulation policy for its node count (ANYfem never gives a Q4 a reference
  normal: e4-pl Q4 is planar or warped-unreferenced, never ``e4pl-warped``;
  qualified S3 is never built);
* each element's station count is its branch's recovery rule;
* each station position is the shape-function interpolation of the element's
  solved nodes at the rule's natural point, in the rule's order, to
  ``1e-12 h + 8 eps max|x|`` (h: the element's bounding-box diagonal;
  the second term is the rounding of the interpolation itself).  Stations
  closer together than that are indistinguishable by position;
* the branch metadata is what ANYfem builds and the solver module emits:
  positive thickness and every family's sign convention; no polarity,
  director or offsets on legacy and e4-pl rows; on V2D rows polarity +1, a
  unit director equal (within 1e-6 rad) to the node-order facet normal, which
  ANYfem admits only on the source side, basis normals equal to
  polarity x director, and offsets from the element's own equations with
  reference offset 0.  A solver metadata refusal names the first omitted
  key; only that key and the keys after it may be missing, every present
  value is still checked, and the row is marked (its signed families are
  refused by the transform).

A whole-record refusal (not per element) is deliberate: a shifted station
offset table keeps the total station count while moving a station to the
neighbouring shell, so one mismatch makes every row suspect.

The station rules are those of the pinned solver (ANYfeSolver 3bb126075):
``ShellElement.gauss_points`` (3: three interior points, 6: seven-point
Dunavant, 4: 2x2 in tensor order, 8: 3x3 with xi fastest; ANYfem never builds
reduced integration, so an 8-node shell has 9 stations), the qualified Q4
``_GAUSS`` table (counter-clockwise) for planar e4-pl, the legacy 2x2 table for
warped e4-pl and the Hammer points for V2D.  The tables are copied here (no
solver import at evaluation time) and pinned against the solver by tests.

``bind_artifact_shell_axes`` reads the mesh itself, from the store, with the
result's own ``mesh_id`` and ``mesh_hash`` (the store refuses a mesh artifact
whose recorded identity differs), and refuses a result solved on moved
coordinates (imperfections: D2-6).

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
#: rounding allowance of the interpolation (times eps and the coordinate
#: size; measured: at most about 1 eps max|x| on the checked branches).
#: Stations closer than this are indistinguishable by position (for example
#: the coincident Gauss points of a folded element, which the transform
#: refuses by its mixed-orientation check).
POSITION_RELATIVE_TOLERANCE = 1.0e-12
POSITION_ROUNDING_ULPS = 8.0
#: |director| must be 1 to this (the solver stores polarity * unit normal).
DIRECTOR_UNIT_TOLERANCE = 1.0e-12
#: Largest angle between a V2D director and its node-order facet normal: the
#: solver admits a reference normal only within |e . n| <= 1e-10 sqrt(edge
#: scale) of the facet (a source-normal V2D on a curved face differs by
#: that); the sign is what this check decides.
V2D_DIRECTOR_FACET_ANGLE = 1.0e-6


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

#: Branches each policy formulation token builds in ANYfem (solve/build.py:
#: the policy picks the formulation by node count; ANYfem never passes a Q4
#: reference normal, so e4-pl Q4 recovers unreferenced: planar or warped by
#: warpage.  The two use different station orders, so the position check
#: decides between them; the referenced ``e4pl-warped`` branch, which shares
#: the warped table, is never built and is refused).
_BRANCHES_OF_FORMULATION = {
    "legacy": ("legacy",),
    "legacy-s3": ("legacy",),
    "e4-pl": ("e4pl-planar", "e4pl-warped-unreferenced"),
    "e4-pl-s3-v2d": ("v2d",),
}

_NUMBERED = {"membrane": "polarity_even", "bending": "numbered_normal", "shear": "numbered_normal"}
_DIRECTOR = {"membrane": "polarity_even", "bending": "physical_director", "shear": "physical_director"}
#: The solver module's metadata keys of the V2D branch, in its emission order
#: (``_resolve_branch``: polarity, director, then ``_offsets``).
_V2D_METADATA = ("director_polarity", "physical_reference_director", *OFFSET_KEYS)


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
    """A record bound to its solved mesh: the record (unchanged), the mesh it
    is bound to, and per row the element's node count, station rule and
    whether its metadata is usable (no solver metadata refusal)."""

    record: Mapping[str, Any]
    mesh: Any
    element_ids: np.ndarray
    node_counts: np.ndarray
    rules: Tuple[str, ...]
    metadata_usable: np.ndarray


def _shell_connectivity(mesh: Any) -> Dict[int, Tuple[int, ...]]:
    shells: Dict[int, Tuple[int, ...]] = {}
    for table in (mesh.quads, mesh.tris):
        for eid, nodes in table.items():
            shells[int(eid)] = tuple(int(n) for n in nodes)
    return shells


def bind_shell_axes_record(record: Mapping[str, Any], mesh: Any, policy: Any) -> BoundShellAxes:
    """Bind one case's ``record`` (D2-1 columns) to the solved ``mesh``
    (anymesher ``Mesh``: ``nodes``, ``quads``, ``tris``; its node coordinates
    are the solved ones: results on moved geometry are refused by
    ``bind_artifact_shell_axes``) under the shell formulation ``policy``;
    raise ``ShellAxesBindingRefusal`` on any mismatch.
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

    refusal = record["element_refusal"]
    branch = record["branch"]
    node_counts = np.array([len(shells[int(eid)]) for eid in ids], dtype=np.int64)
    rules = [""] * n_e
    metadata_usable = np.zeros(n_e, dtype=bool)
    # rows per (branch, node count), for one vectorized position check per rule
    groups: Dict[Tuple[str, int], list] = {}
    for row in range(n_e):
        eid = int(ids[row])
        nodes = int(node_counts[row])
        if refusal[row]:
            # a refused shell carries no stations and none of an admitted shell's data
            if counts[row] != 0 or branch[row]:
                raise ShellAxesBindingRefusal("refused_shell_with_data", "a refused shell carries stations", eid)
            continue
        formulation = str(policy.for_node_count(nodes))
        if branch[row] not in _BRANCHES_OF_FORMULATION.get(formulation, ()):
            raise ShellAxesBindingRefusal(
                "branch_formulation", f"branch {branch[row]!r} is not built by formulation {formulation!r} "
                f"for {nodes} nodes", eid)
        rule = _RULES.get((branch[row], nodes))
        if rule is None:
            raise ShellAxesBindingRefusal("branch_formulation", f"no station rule for branch {branch[row]!r} "
                                          f"with {nodes} nodes", eid)
        if counts[row] != len(rule[1]):
            raise ShellAxesBindingRefusal("station_count", f"{int(counts[row])} stations, the "
                                          f"{rule[0]} rule has {len(rule[1])}", eid)
        rules[row] = rule[0]
        groups.setdefault((branch[row], nodes), []).append(row)

    stored = np.asarray(record["station_positions"], dtype=float)
    eps = np.finfo(float).eps
    coords_of: Dict[int, np.ndarray] = {}
    for (name, nodes), rows in groups.items():
        rule_name, points, shape = _RULES[(name, nodes)]
        n_matrix = shape(points)
        rows_a = np.asarray(rows)
        coords = np.array([[mesh.nodes[node] for node in shells[int(ids[row])]] for row in rows], dtype=float)
        expected = np.einsum("sn,enk->esk", n_matrix, coords)
        index = offsets[rows_a][:, None] + np.arange(len(points))[None, :]
        actual = stored[index]
        size = np.linalg.norm(coords.max(axis=1) - coords.min(axis=1), axis=1)
        magnitude = np.abs(coords).max(axis=(1, 2))
        tolerance = POSITION_RELATIVE_TOLERANCE * size + POSITION_ROUNDING_ULPS * eps * magnitude
        error = np.linalg.norm(actual - expected, axis=2).max(axis=1)
        bad = ~(error <= tolerance)  # NaN fails
        if np.any(bad):
            k = int(np.argmax(bad))
            raise ShellAxesBindingRefusal(
                "station_position", f"station off the {rule_name} shape-function position by {error[k]:.3e} m "
                f"(tolerance {tolerance[k]:.3e} m)", int(ids[rows[k]]))
        if name == "v2d":
            for k, row in enumerate(rows):
                coords_of[row] = coords[k]
    for row in range(n_e):
        if not refusal[row]:
            metadata_usable[row] = _check_metadata(record, row, int(ids[row]), branch[row], coords_of.get(row))
    return BoundShellAxes(record=record, mesh=mesh, element_ids=ids, node_counts=node_counts, rules=tuple(rules),
                          metadata_usable=metadata_usable)


def _check_metadata(record: Mapping[str, Any], row: int, eid: int, branch: str,
                    coords: Optional[np.ndarray]) -> bool:
    """Branch metadata of one admitted row, against what ANYfem builds and
    the solver module emits; True when the row has no metadata refusal."""

    def refuse(detail: str) -> None:
        raise ShellAxesBindingRefusal("branch_metadata", f"{branch}: {detail}", eid)

    thickness = float(record["thickness"][row])
    if not (math.isfinite(thickness) and thickness > 0.0):
        refuse(f"admitted shell without a positive thickness ({thickness!r})")
    polarity = int(record["director_polarity"][row])
    director = np.asarray(record["physical_reference_director"][row], dtype=float)
    present = {
        "director_polarity": polarity != 0,
        "physical_reference_director": bool(np.all(np.isfinite(director))),
        **{key: math.isfinite(float(record[key][row])) for key in OFFSET_KEYS},
    }
    if not present["physical_reference_director"] and not bool(np.all(np.isnan(director))):
        refuse("partial physical reference director")
    metadata_refusal = record["metadata_refusal"][row]
    directed = branch == "v2d"
    keys = _V2D_METADATA if directed else ()
    # every family's convention is emitted for an admitted row, certified or not
    conventions = _DIRECTOR if directed else _NUMBERED
    for fam in FAMILIES:
        convention = record[f"{fam}_convention"][row]
        if convention != conventions[fam]:
            refuse(f"{fam} has convention {convention!r}, the branch uses {conventions[fam]!r}")
    # the solver omits each nonfinite metadata key and names the first one
    if metadata_refusal:
        named = [key for key in keys if metadata_refusal == f"nonfinite: {key} is not finite"]
        if not named or named[0] == "director_polarity" or present[named[0]]:
            refuse(f"metadata refusal {metadata_refusal!r} does not name an omitted metadata key")
        first = keys.index(named[0])
        if not all(present[key] for key in keys[:first]):
            refuse("a metadata key before the refused one is missing")
        allowed_missing = set(keys[first:])
    else:
        allowed_missing = set()
    for key, there in present.items():
        if key in keys:
            if not there and key not in allowed_missing:
                refuse(f"{key} is missing")
        elif there:
            refuse(f"{key} on a branch without it")
    if not directed:
        return True
    # V2D as ANYfem builds it: polarity +1, reference offset 0, director the
    # node-order facet normal oriented to the source side (build.py admits
    # only source-oriented facets), offsets the element's own equations
    if polarity != 1:
        refuse(f"director polarity {polarity}; ANYfem builds V2D with +1")
    if present["physical_reference_director"]:
        if abs(float(np.linalg.norm(director)) - 1.0) > DIRECTOR_UNIT_TOLERANCE:
            refuse("physical reference director is not a unit vector")
        facet = np.cross(coords[1] - coords[0], coords[2] - coords[0])
        facet = facet / np.linalg.norm(facet)
        if not float(np.dot(director, facet)) >= math.cos(V2D_DIRECTOR_FACET_ANGLE):
            refuse("physical reference director is not the source-oriented facet normal")
        lo, hi = int(record["station_offsets"][row]), int(record["station_offsets"][row + 1])
        for fam in FAMILIES:
            normals = np.asarray(record[f"{fam}_basis_normals"][lo:hi], dtype=float)
            if normals.size and np.all(np.isfinite(normals)):
                if np.abs(normals - polarity * director[None, :]).max() > DIRECTOR_UNIT_TOLERANCE:
                    refuse(f"{fam} basis normal is not polarity times the physical reference director")
    expected = {
        "reference_surface_offset": 0.0,
        "section_origin_offset_from_reference": -0.0,
        "physical_bottom_offset_from_reference": 0.5 * thickness * -1.0 - 0.0,
        "physical_top_offset_from_reference": 0.5 * thickness * 1.0 - 0.0,
    }
    for key, value in expected.items():
        if present[key] and float(record[key][row]) != value:
            refuse(f"{key} {float(record[key][row])!r}, expected {value!r} (reference offset 0, "
                   f"thickness {thickness!r})")
    return not metadata_refusal


# ------------------------------------------------------------ from artifacts
def read_shell_axes_case(dataset: Any, case: int) -> Dict[str, Any]:
    """Every record column of one case, read through the D2-1 reader."""

    from .shell_axes_record import _record_columns, read_shell_axes_table

    record: Dict[str, Any] = {}
    for key in _record_columns():
        record[key] = read_shell_axes_table(dataset, key, case)
    return record


def bind_artifact_shell_axes(dataset: Any, case: int, store: Any, mesh_artifact: Any) -> BoundShellAxes:
    """Read one case of an opened result and bind it to the mesh it was solved on.

    The mesh is read here from ``store`` (``ArtifactStore``) through
    ``read_mesh(mesh_artifact, mesh_id=, mesh_hash=)`` with the result's own
    identity, which refuses a mesh artifact whose recorded identity differs.
    The shell formulation policy comes from the result's submission
    provenance; a result without it, or solved on coordinates other than the
    mesh record (imperfections), is refused.
    """

    from ..io.artifacts import ArtifactError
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
    identity = dataset.identity
    mesh_id, mesh_hash = str(identity.get("mesh_id") or ""), str(identity.get("mesh_hash") or "")
    if not mesh_id or not mesh_hash:
        raise ShellAxesBindingRefusal("mesh_identity", "the result names no mesh identity")
    try:
        mesh = store.read_mesh(mesh_artifact, mesh_id=mesh_id, mesh_hash=mesh_hash)
    except ArtifactError as error:
        raise ShellAxesBindingRefusal("mesh_identity", str(error)) from None
    return bind_shell_axes_record(read_shell_axes_case(dataset, case), mesh, policy)
