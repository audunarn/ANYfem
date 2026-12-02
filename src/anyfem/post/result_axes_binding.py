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
* each element's branch is the one ANYfem builds and the solver selects:
  the result's shell formulation policy for its node count (ANYfem never
  gives a Q4 a reference normal, so e4-pl Q4 is planar or warped-unreferenced,
  never ``e4pl-warped``; qualified S3 is never built), and for e4-pl Q4 the
  solver's own warpage rule (``equation7_frame``, copied operation for
  operation and pinned bit for bit) on the solved nodes;
* each element's station count is its branch's recovery rule;
* each station position is the shape-function interpolation of the element's
  solved nodes at the rule's natural point, in the rule's order, to
  ``1e-12 h + 8 eps max|x|`` (h: the element's bounding-box diagonal;
  the second term is the rounding of the interpolation itself);
* every present basis normal is the geometric normal its branch uses, with
  its sign, within 2e-9 rad (the solver certifies within 1e-9): the
  node-order tangent normal at the station (legacy, warped e4-pl), at the
  centre (planar e4-pl), or the V2D reference normal ANYfem built (the mesh's
  owner normal, or the source-side facet normal when ``faceted``);
* the branch metadata is exactly what ANYfem builds and the solver module
  emits: the solved plate thickness of the element's face, every family's
  sign convention, no polarity, director or offsets on legacy and e4-pl rows;
  on V2D rows polarity +1, the director equal to the reference normal, and
  offsets from the element's own equations with reference offset 0.  ANYfem
  builds only finite metadata, so a solver metadata refusal is a mismatch.

A whole-record refusal (not per element) is deliberate: a shifted station
offset table keeps the total station count while moving a station to the
neighbouring shell, so one mismatch makes every row suspect.  One case binds
but is not usable: stations within the position tolerance of each other (in
one element, e.g. a folded quadratic map, or in two stacked elements) cannot
be tied to their natural points by position; those rows carry the row
refusal ``AXES_STATIONS_AMBIGUOUS``, which the transform reports for them.

The build's element table (which shells exist, their connectivity, face and
order) is not stored with the record; the binder reconstructs it from the
reloaded mesh as ``_add_shells`` builds it.  The reconstruction cases found in
review (Codex r4-r6) and how each is handled:

1. an owner normal unit only to 1e-12 (the mesh admits it): normalized as the
   V2D constructor does, then compared;
2. a quad or tri on no face: not a built shell, not expected;
3. an id repeated within one face list: the same shell;
4. faces returned by the mesh store in sorted key order: only the order of
   rows within each face is bound, not the order of the faces;
5. an id in more than one element table (quad and tri, shell and beam, or
   shell and coupling):
   refused ``mesh_ambiguous``;
6. a shell listed on more than one face: refused ``mesh_ambiguous``.

Cases 5 and 6 depend on build-time order the mesh store does not keep: the
face (thickness), position and survival the build gave such an id.  A stored
format ``/1`` record (no build element map) is refused ``mesh_ambiguous`` there
(owner decision 2026-11-29).  A ``/2`` record carries the build element map
(``shell_axes_record.MAP_COLUMNS``, owner GO 2026-11-30), and binds to it:

* on a mesh without cases 5 and 6, the map must equal the reconstruction
  exactly (face and connectivity of every row), and everything else binds as
  above;
* on a mesh with them, the map decides face and survival, within what the
  mesh admits: every row is a face-listed quad or tri with the mesh table's
  connectivity (quads first, as the build), on a face that lists it, and not
  a beam id (every beam replaces a shell of its id); every face-listed shell
  without a row is a beam or coupling id (a later element took its id); and
  per face, the rows of the ids listed on that face only follow its element
  order; and no face listing a shared id is added after the map's face by the
  row order (the build adds face after face).  Thickness is then that of the
  map's face.  These are necessary conditions, not a full re-derivation:
  the build's face order is checked only where faces keep rows of their own
  (a face whose ids all survive elsewhere, or were first added by an earlier
  face, has no position the stored rows fix; Codex item-5 r2, P3), and which
  coupling records the build collapses (``_add_couplings``) is not
  re-derived, so survival next to a coupling id is taken from the map.  The
  map is written from the build's own record (``BuiltModel.shell_faces``);
  an altered map is out of contract (A'').

The station rules are those of the pinned solver (ANYfeSolver 3bb126075):
``ShellElement.gauss_points`` (3: three interior points, 6: seven-point
Dunavant, 4: 2x2 in tensor order, 8: 3x3 with xi fastest; ANYfem never builds
reduced integration, so an 8-node shell has 9 stations), the qualified Q4
``_GAUSS`` table (counter-clockwise) for planar e4-pl, the legacy 2x2 table for
warped e4-pl and the Hammer points for V2D.  The tables are copied here (no
solver import at evaluation time) and pinned against the solver by tests.

``bind_artifact_shell_axes`` reads the mesh itself, from the store, with the
result's own ``mesh_id`` and ``mesh_hash`` (the store refuses a mesh artifact
whose recorded identity differs), takes the plate thickness per face from
the result's ``shell_face_thickness_m`` table (written with the global
route, which every axes request sets), and refuses a result solved on moved
coordinates (imperfections: D2-6).

Trust boundary A'' (owner 2026-11-27, restated for D2-2 2026-11-29): in
contract are records ANYfem's own worker and writer produced, unaltered, and
meshes ANYfem's own mesh store returned.  A damaged or altered column (crafted
HDF5) is out of contract: where the binding can derive a column it is never
admitted; detection is not guaranteed.  Derived and compared here: element
ids, branch, station offsets and positions, basis normals (value, sign,
length, presence), the nu . Q diagnostic, conventions, thickness, polarity,
director, offsets, metadata refusal.  NOT derivable, and so not checked beyond
the D2-1 reader's invariants: the family tensor values, the element and family refusal codes, the certification
flags and the refusal reasons and details; their payload integrity is not
detected and is covered by A''.

Pure numpy; no Qt, no solver import.  Vectorized per station rule.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "AXES_RECORD_MISMATCH",
    "AXES_STATIONS_AMBIGUOUS",
    "BoundShellAxes",
    "ShellAxesBindingRefusal",
    "bind_artifact_shell_axes",
    "bind_shell_axes_record",
    "q4_warpage",
    "q4_warpage_many",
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
#: A V2D director must equal the reference normal ANYfem built to this
#: (measured: equal bit for bit; the solver stores polarity +1 times it).
DIRECTOR_TOLERANCE = 1.0e-15
#: Largest angle between a stored basis normal and the geometric normal of
#: its branch and station (the solver module certifies its normals against
#: the same tangents with no tilt above 1e-9 rad inside its geometry domain;
#: measured on real records: 3e-17).
NORMAL_ANGLE_TOLERANCE = 2.0e-9
#: Rounding allowance of the vectorized warpage screen, in eps times
#: (1 + max|x| / facet diameter); inside it the exact replica decides.
WARPAGE_SCREEN_ULPS = 256.0
#: The solver module's refusal reasons that are evidence against a frame
#: (``shell_axes_outputs._FRAME_EVIDENCE``, pinned by a test).
_FRAME_EVIDENCE = ("residual", "out_of_plane", "nonfinite", "normal_geometry")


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


_CORNERS = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])


def _derivatives_q4(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    xi, eta = points[:, 0:1], points[:, 1:2]
    xc, yc = _CORNERS[:, 0], _CORNERS[:, 1]
    return 0.25 * xc * (1.0 + eta * yc), 0.25 * (1.0 + xi * xc) * yc


def _derivatives_q8(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    xi, eta = points[:, 0:1], points[:, 1:2]
    xc, yc = _CORNERS[:, 0], _CORNERS[:, 1]
    d_xi = np.hstack([0.25 * xc * (1.0 + eta * yc) * (2.0 * xi * xc + eta * yc),
                      -xi * (1.0 - eta), 0.5 * (1.0 - eta * eta), -xi * (1.0 + eta), -0.5 * (1.0 - eta * eta)])
    d_eta = np.hstack([0.25 * yc * (1.0 + xi * xc) * (xi * xc + 2.0 * eta * yc),
                       -0.5 * (1.0 - xi * xi), -(1.0 + xi) * eta, 0.5 * (1.0 - xi * xi), -(1.0 - xi) * eta])
    return d_xi, d_eta


def _derivatives_t3(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = len(points)
    return np.tile([-1.0, 1.0, 0.0], (n, 1)), np.tile([-1.0, 0.0, 1.0], (n, 1))


def _derivatives_t6(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    r, s = points[:, 0:1], points[:, 1:2]
    l1, l2, l3 = 1.0 - r - s, r, s
    zero = np.zeros_like(r)
    d_r = np.hstack([-(4.0 * l1 - 1.0), 4.0 * l2 - 1.0, zero, 4.0 * (l1 - l2), 4.0 * l3, -4.0 * l3])
    d_s = np.hstack([-(4.0 * l1 - 1.0), zero, 4.0 * l3 - 1.0, -4.0 * l2, 4.0 * l2, 4.0 * (l1 - l3)])
    return d_r, d_s


_DERIVATIVES = {_shape_q4: _derivatives_q4, _shape_q8: _derivatives_q8, _shape_t3: _derivatives_t3,
                _shape_t6: _derivatives_t6}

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


#: Default ``planar_tolerance`` of the qualified Q4 (ANYfem passes none):
#: warpage above it recovers on the warped branch.
Q4_PLANAR_TOLERANCE = 1.0e-10


def q4_warpage(coordinates: np.ndarray) -> float:
    """The solver's ``equation7_frame`` warpage ratio, operation for
    operation (pinned bit-for-bit by a test); raises ValueError where the
    solver refuses the facet."""

    values = np.asarray(coordinates, dtype=float)
    diagonal_1 = values[2] - values[0]
    diagonal_2 = values[1] - values[3]
    length = max((float(np.linalg.norm(values[a] - values[b])) for a in range(4) for b in range(a)), default=0.0)
    if not math.isfinite(length) or length <= 0.0:
        raise ValueError("E4-PL nodes must have positive finite diameter")
    floor = 64.0 * np.finfo(float).eps
    if float(np.linalg.norm(diagonal_1)) <= floor * length or float(np.linalg.norm(diagonal_2)) <= floor * length:
        raise ValueError("degenerate diagonals")

    def unit(vector: np.ndarray) -> np.ndarray:
        scale = float(np.max(np.abs(vector)))
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError("cannot normalize")
        scaled = vector / scale
        norm = float(np.linalg.norm(scaled))
        if not math.isfinite(norm) or norm <= 0.0:
            raise ValueError("cannot normalize")
        return scaled / norm

    normalized_1, normalized_2 = unit(diagonal_1), unit(diagonal_2)
    source_1, source_2 = normalized_1 + normalized_2, normalized_1 - normalized_2
    if float(np.linalg.norm(source_1)) <= floor or float(np.linalg.norm(source_2)) <= floor:
        raise ValueError("no stable tangents")
    normal = unit(np.cross(unit(source_1), unit(source_2)))
    relative = values - np.mean(values, axis=0)
    return float(np.max(np.abs(relative @ normal)) / length)


def _q4_warpage_many(coordinates: np.ndarray) -> np.ndarray:
    """``q4_warpage`` for (n, 4, 3) facets, vectorized; equal to it up to
    rounding (the caller recomputes exactly where rounding could decide);
    NaN where a facet is degenerate."""

    values = np.asarray(coordinates, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        pairs = [(a, b) for a in range(4) for b in range(a)]
        length = np.max(np.stack([np.linalg.norm(values[:, a] - values[:, b], axis=1) for a, b in pairs]), axis=0)

        def unit(vector: np.ndarray) -> np.ndarray:
            scaled = vector / np.max(np.abs(vector), axis=1, keepdims=True)
            return scaled / np.linalg.norm(scaled, axis=1, keepdims=True)

        normalized_1 = unit(values[:, 2] - values[:, 0])
        normalized_2 = unit(values[:, 1] - values[:, 3])
        normal = unit(np.cross(unit(normalized_1 + normalized_2), unit(normalized_1 - normalized_2)))
        relative = values - values.mean(axis=1, keepdims=True)
        warpage = np.max(np.abs(np.einsum("nik,nk->ni", relative, normal)), axis=1) / length
        floor = 64.0 * np.finfo(float).eps
        degenerate = ((np.linalg.norm(values[:, 2] - values[:, 0], axis=1) <= floor * length)
                      | (np.linalg.norm(values[:, 1] - values[:, 3], axis=1) <= floor * length)
                      | (np.linalg.norm(normalized_1 + normalized_2, axis=1) <= floor)
                      | (np.linalg.norm(normalized_1 - normalized_2, axis=1) <= floor))
    return np.where(np.isfinite(warpage) & ~degenerate, warpage, np.nan)


class _FacetError(ValueError):
    def __init__(self, index: int, reason: str) -> None:
        super().__init__(reason)
        self.index, self.reason = index, reason


def q4_warpage_many(coordinates: np.ndarray) -> np.ndarray:
    """The solver's warpage ratio of (n, 4, 3) facets, decided exactly
    against ``Q4_PLANAR_TOLERANCE``: a vectorized screen, and the exact
    replica ``q4_warpage`` wherever the screen's rounding (absolute in the
    dimensionless ratio: a few eps per unit of coordinate size over the facet
    diameter, cancellation included) could reach the threshold, and where the
    screen cannot decide (degenerate or non-finite)."""

    values = np.asarray(coordinates, dtype=float)
    warpage = _q4_warpage_many(values)
    size = np.linalg.norm(values.max(axis=1) - values.min(axis=1), axis=1)
    magnitude = np.abs(values).max(axis=(1, 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        band = WARPAGE_SCREEN_ULPS * np.finfo(float).eps * (1.0 + magnitude / size)
    for k in np.flatnonzero(~(np.abs(warpage - Q4_PLANAR_TOLERANCE) > band)):
        try:
            warpage[k] = q4_warpage(values[k])
        except ValueError as error:
            raise _FacetError(int(k), str(error)) from None
    return warpage


def station_rule(branch: str, node_count: int) -> Optional[Tuple[str, np.ndarray, np.ndarray]]:
    """(rule name, natural points, shape-function matrix (stations x nodes)) or None."""

    rule = _RULES.get((branch, node_count))
    if rule is None:
        return None
    name, points, shape = rule
    return name, points, shape(points)


# ------------------------------------------------------------------ binding
#: Refusal of one row that binds but cannot be used: its stations are not
#: distinguishable by position (two stations of the record within the
#: position tolerance of each other, in one element or in two), so a
#: station payload cannot be tied to its natural point.  The transform
#: refuses the element with this code.
AXES_STATIONS_AMBIGUOUS = "AXES_STATIONS_AMBIGUOUS"


@dataclass(frozen=True)
class BoundShellAxes:
    """A record bound to its solved mesh: the record (unchanged), the mesh it
    is bound to, and per row the element's node count, station rule and row
    refusal ("" when the row may be used, else a typed code)."""

    record: Mapping[str, Any]
    mesh: Any
    element_ids: np.ndarray
    node_counts: np.ndarray
    rules: Tuple[str, ...]
    row_refusals: Tuple[str, ...]


def _built_shells(mesh: Any) -> Tuple[Dict[int, Tuple[int, ...]], Dict[int, int]]:
    """The shells the build adds (solve/build.py ``_add_shells``): for each
    face of ``elements_of_face``, each listed quad or tri (a repeated id within
    one face list is the same shell).  Returns (connectivity, face per element).

    Deliberate limit (owner decision 2026-11-29): a mesh where a face-listed
    shell id is listed on more than one face, or appears in more than one
    element table (quads, tris, beams, couplings), is refused ``mesh_ambiguous``: which
    face (thickness) and position the build gave it, and whether a later
    element replaced it, depend on build-time order that the mesh store does
    not keep.  A stored format /2 record binds through its build element map
    there instead (``_mapped_shells``).
    """

    shells: Dict[int, Tuple[int, ...]] = {}
    faces: Dict[int, int] = {}
    # every table whose ids the build inserts as elements (build.py: shells,
    # beams, couplings; connection springs take fresh ids above the maximum)
    tables = {"quads": mesh.quads, "tris": mesh.tris, "beams": getattr(mesh, "beams", {}) or {},
              "couplings": getattr(mesh, "couplings", {}) or {}}
    for face, elements in mesh.elements_of_face.items():
        for eid in dict.fromkeys(int(e) for e in elements):
            if eid in faces:
                raise ShellAxesBindingRefusal("mesh_ambiguous", f"listed on faces {faces[eid]} and {face}", eid)
            owners = [name for name, table in tables.items() if eid in table]
            if len(owners) > 1:
                raise ShellAxesBindingRefusal("mesh_ambiguous", f"id in element tables {owners}", eid)
            if owners and owners[0] in ("quads", "tris"):
                shells[eid] = tuple(int(n) for n in tables[owners[0]][eid])
                faces[eid] = int(face)
    return shells, faces


def _check_shells(ids: np.ndarray, shells: Mapping[int, Tuple[int, ...]], mesh: Any) -> None:
    """The record rows are exactly the reconstructed shells, in build order."""

    n_e = int(ids.size)
    for row in range(n_e):
        eid = int(ids[row])
        if eid not in shells:
            raise ShellAxesBindingRefusal("unknown_element", "not a shell element of the solved mesh", eid)
    if len(shells) != n_e:
        missing = sorted(set(shells) - set(int(e) for e in ids))
        raise ShellAxesBindingRefusal("missing_element", f"{len(missing)} solved shells have no record row, "
                                      f"e.g. {missing[:5]}")
    # the recovery emits rows in the model's element order, the build's: the
    # elements of one face in their face-list order (the order of the faces
    # themselves is not kept by the mesh codec, which sorts face keys)
    position = {int(e): k for k, e in enumerate(ids)}
    for face, elements in mesh.elements_of_face.items():
        rows = [position[e] for e in dict.fromkeys(int(e) for e in elements) if e in position]
        # each face is one contiguous block of rows in its element order
        bad = next((k for k in range(1, len(rows)) if rows[k] != rows[k - 1] + 1), None)
        if bad is not None:
            raise ShellAxesBindingRefusal("row_order", f"rows of face {face} are not in its element order",
                                          int(ids[rows[bad]]))


#: Shell node counts the build element map admits (``MAP_NODE_COUNTS``).
_MAP_NODE_COUNTS = (3, 4, 6, 8)


def _element_map(record: Mapping[str, Any], n_e: int) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """The record's build element map (faces, node counts, padded nodes), or
    None for a stored format /1 record; refused if partial or malformed."""

    keys = ("build_face", "build_node_count", "build_nodes")
    present = [key in record for key in keys]
    if not any(present):
        return None
    if not all(present):
        raise ShellAxesBindingRefusal("element_map", "the build element map is partial")
    faces = np.asarray(record["build_face"])
    counts = np.asarray(record["build_node_count"])
    nodes = np.asarray(record["build_nodes"])
    if faces.shape != (n_e,) or counts.shape != (n_e,) or nodes.ndim != 2 or nodes.shape[0] != n_e \
            or nodes.shape[1] < max(_MAP_NODE_COUNTS) or any(a.dtype.kind != "i" for a in (faces, counts, nodes)):
        raise ShellAxesBindingRefusal("element_map", "the build element map does not have one row per shell")
    width = np.arange(nodes.shape[1])[None, :]
    bad = ~np.isin(counts, _MAP_NODE_COUNTS) | np.any((width >= counts[:, None]) & (nodes != 0), axis=1)
    if np.any(bad):
        raise ShellAxesBindingRefusal("element_map", "malformed build element map row", None)
    return faces, counts, nodes


def _map_row(element_map: Tuple[np.ndarray, np.ndarray, np.ndarray], row: int) -> Tuple[int, Tuple[int, ...]]:
    faces, counts, nodes = element_map
    return int(faces[row]), tuple(int(n) for n in nodes[row, :int(counts[row])])


def _check_map_equals(ids: np.ndarray, element_map: Tuple[np.ndarray, np.ndarray, np.ndarray],
                      shells: Mapping[int, Tuple[int, ...]], faces: Mapping[int, int]) -> None:
    """On an unambiguous mesh the stored map is the reconstruction, exactly."""

    # whole columns to Python ints at once: per-row numpy scalar conversion
    # was a measurable part of the bind
    for eid, face, count, padded in zip(map(int, ids.tolist()), *(column.tolist() for column in element_map)):
        nodes = tuple(padded[:count])
        if face != faces[eid] or nodes != shells[eid]:
            raise ShellAxesBindingRefusal("element_map", f"build element map row (face {face}, nodes {nodes}) is "
                                          f"not the mesh's (face {faces[eid]}, nodes {shells[eid]})", eid)


def _mapped_shells(ids: np.ndarray, element_map: Tuple[np.ndarray, np.ndarray, np.ndarray],
                   mesh: Any) -> Tuple[Dict[int, Tuple[int, ...]], Dict[int, int]]:
    """Shells and faces of an ambiguous mesh from the stored build element
    map, within what the mesh admits (see the module docstring)."""

    beams = getattr(mesh, "beams", {}) or {}
    couplings = getattr(mesh, "couplings", {}) or {}
    listed: Dict[int, list] = {}
    for face, elements in mesh.elements_of_face.items():
        for eid in dict.fromkeys(int(e) for e in elements):
            if eid in mesh.quads or eid in mesh.tris:
                listed.setdefault(eid, []).append(int(face))
    shells: Dict[int, Tuple[int, ...]] = {}
    faces: Dict[int, int] = {}
    for row in range(int(ids.size)):
        eid = int(ids[row])
        if eid not in listed:
            raise ShellAxesBindingRefusal("unknown_element", "not a shell element of the solved mesh", eid)
        face, nodes = _map_row(element_map, row)
        table = mesh.quads if eid in mesh.quads else mesh.tris
        if nodes != tuple(int(n) for n in table[eid]):
            raise ShellAxesBindingRefusal("element_map", f"build element map nodes {nodes} are not the mesh's "
                                          f"{tuple(table[eid])}", eid)
        if face not in listed[eid]:
            raise ShellAxesBindingRefusal("element_map", f"build element map face {face} does not list the "
                                          f"element (faces {listed[eid]})", eid)
        if eid in beams:
            raise ShellAxesBindingRefusal("element_map", "a beam of this id replaces the shell in the build", eid)
        shells[eid], faces[eid] = nodes, face
    missing = sorted(eid for eid in listed if eid not in shells and eid not in beams and eid not in couplings)
    if missing:
        raise ShellAxesBindingRefusal("missing_element", f"{len(missing)} solved shells have no record row, "
                                      f"e.g. {missing[:5]}")
    position = {int(e): k for k, e in enumerate(ids)}
    for face, elements in mesh.elements_of_face.items():
        rows = [position[e] for e in dict.fromkeys(int(e) for e in elements)
                if e in position and listed[e] == [int(face)]]
        bad = next((k for k in range(1, len(rows)) if rows[k] <= rows[k - 1]), None)
        if bad is not None:
            raise ShellAxesBindingRefusal("row_order", f"rows of face {face} are not in its element order",
                                          int(ids[rows[bad]]))
    # The build adds face after face, each face's new ids as one block of
    # rows: a face whose own (single-face) rows come after those of the
    # map's face for a shared id was added later, so the map's face cannot
    # be the last one listing it (Codex item-5 r1 #1).
    first_row: Dict[int, int] = {}
    for eid, owners in listed.items():
        if len(owners) == 1 and eid in position:
            first_row[owners[0]] = min(first_row.get(owners[0], position[eid]), position[eid])
    for eid, face in faces.items():
        if len(listed[eid]) > 1 and face in first_row:
            later = [other for other in listed[eid] if other != face and first_row.get(other, -1) > first_row[face]]
            if later:
                raise ShellAxesBindingRefusal("element_map", f"build element map face {face} is not the last face "
                                              f"listing the element: the rows add face {later[0]} after it", eid)
    return shells, faces


def _unit_rows(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def bind_shell_axes_record(record: Mapping[str, Any], mesh: Any, policy: Any,
                           face_thickness: Mapping[int, float]) -> BoundShellAxes:
    """Bind one case's ``record`` (D2-1 columns) to the solved ``mesh``
    (anymesher ``Mesh``: ``nodes``, ``quads``, ``tris``, ``elements_of_face``,
    ``structural_preparation``; its node coordinates are the solved ones:
    results on moved geometry are refused by ``bind_artifact_shell_axes``)
    under the shell formulation ``policy`` and the solved plate thickness per
    face; raise ``ShellAxesBindingRefusal`` on any mismatch.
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

    element_map = _element_map(record, n_e)
    try:
        shells, faces = _built_shells(mesh)
    except ShellAxesBindingRefusal as refusal:
        if element_map is None or refusal.reason != "mesh_ambiguous":
            raise
        shells, faces = _mapped_shells(ids, element_map, mesh)
    else:
        _check_shells(ids, shells, mesh)
        if element_map is not None:
            _check_map_equals(ids, element_map, shells, faces)

    refusal = record["element_refusal"]
    branch = record["branch"]
    node_counts = np.array([len(shells[int(eid)]) for eid in ids], dtype=np.int64)
    rules = [""] * n_e
    # rows per (branch, node count), for one vectorized check per rule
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
    station_tolerance = np.zeros(int(offsets[-1]) if n_e else 0)
    derived = np.full((station_tolerance.size, 3), np.nan)
    owner_normals = None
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
        station_tolerance[index] = tolerance[:, None]
        derived[index] = expected
        # e4-pl Q4: the branch is the solver's own warpage rule on the solved nodes
        if name in ("e4pl-planar", "e4pl-warped-unreferenced"):
            try:
                warpage = q4_warpage_many(coords)
            except _FacetError as error:
                raise ShellAxesBindingRefusal("branch_geometry", f"e4-pl facet: {error.reason}",
                                              int(ids[rows[error.index]])) from None
            for k, row in enumerate(rows):
                warped = warpage[k] > Q4_PLANAR_TOLERANCE
                if warped != (name == "e4pl-warped-unreferenced"):
                    raise ShellAxesBindingRefusal(
                        "branch_geometry", f"branch {name!r} disagrees with the facet warpage rule", int(ids[row]))
        # the geometric normal each family's basis must equal (node-order sign)
        if name == "v2d":
            if owner_normals is None:
                owner_normals = _v2d_reference_normals(mesh, policy)
            geometric = np.empty((len(rows), len(points), 3))
            for k, row in enumerate(rows):
                geometric[k] = _v2d_reference(owner_normals, int(ids[row]), coords[k], policy)
        else:
            tangent_points = np.zeros((1, 2)) if name == "e4pl-planar" else points
            d_xi, d_eta = _DERIVATIVES[shape](tangent_points)
            normal = _unit_rows(np.cross(np.einsum("sn,enk->esk", d_xi, coords),
                                         np.einsum("sn,enk->esk", d_eta, coords)))
            geometric = np.broadcast_to(normal, (len(rows), len(points), 3))
        # the solver emits a certified family's normal exactly when its frame
        # is certified (every ANYfem branch uses one station frame for all
        # three families): some family certified and none refused for a
        # reason that is evidence against the frame
        certified = {fam: np.asarray(record[f"{fam}_certified"], dtype=bool)[rows_a] for fam in FAMILIES}
        evidence = np.array([any(record[f"{fam}_refusal_reason"][row] in _FRAME_EVIDENCE for fam in FAMILIES)
                             for row in rows])
        frame_ok = (certified["membrane"] | certified["bending"] | certified["shear"]) & ~evidence
        for fam in FAMILIES:
            normals = np.asarray(record[f"{fam}_basis_normals"], dtype=float)[index]
            present = np.isfinite(normals).all(axis=(1, 2))
            expected_present = certified[fam] & frame_ok
            if np.any(present != expected_present):
                k = int(np.argmax(present != expected_present))
                raise ShellAxesBindingRefusal(
                    "basis_normal", f"{fam} basis normal {'present' if present[k] else 'missing'} where the "
                    "solver's frame rule says otherwise", int(ids[rows[k]]))
            length = np.abs(np.linalg.norm(normals, axis=2) - 1.0).max(axis=1)
            if np.any(present & ~(length <= 64.0 * eps)):
                k = int(np.argmax(present & ~(length <= 64.0 * eps)))
                raise ShellAxesBindingRefusal("basis_normal", f"{fam} basis normal is not unit length",
                                              int(ids[rows[k]]))
            # unit vectors: the chord |n - g| is the angle to O(angle^3)
            chord = np.linalg.norm(normals - geometric, axis=2).max(axis=1)
            wrong = present & ~(chord <= NORMAL_ANGLE_TOLERANCE)
            if np.any(wrong):
                k = int(np.argmax(wrong))
                raise ShellAxesBindingRefusal(
                    "basis_normal", f"{fam} basis normal is {chord[k]:.3e} rad from the {rule_name} geometric "
                    "normal", int(ids[rows[k]]))
        # the solver emits one station-frame normal for every present family,
        # repeated at every station of a constant-frame branch (planar Q4, V2D)
        stack = [np.asarray(record[f"{fam}_basis_normals"], dtype=float)[index] for fam in FAMILIES]
        differs = np.zeros(len(rows), dtype=bool)
        for left in range(len(FAMILIES)):
            here = np.isfinite(stack[left]).all(axis=(1, 2))
            for right in range(left + 1, len(FAMILIES)):
                both = here & np.isfinite(stack[right]).all(axis=(1, 2))
                differs |= both & ~np.all(stack[left] == stack[right], axis=(1, 2))
            if name in ("e4pl-planar", "v2d"):
                differs |= here & ~np.all(stack[left] == stack[left][:, :1, :], axis=(1, 2))
        if np.any(differs):
            k = int(np.argmax(differs))
            raise ShellAxesBindingRefusal("basis_normal", "the families' basis normals are not the one station "
                                          "frame normal the solver emits", int(ids[rows[k]]))
        # nu . Q with the station normal: present exactly with a certified shear
        # on a certified frame, and equal to the product of the stored arrays
        shear = np.asarray(record["shear_vectors"], dtype=float)[index]
        # the station frame's normal (one frame for all families; the shear
        # normal is present exactly where the diagnostic is expected)
        station_normals = np.asarray(record["shear_basis_normals"], dtype=float)[index]
        components = np.asarray(record["shear_normal_components"], dtype=float)[index]
        have = np.isfinite(components).all(axis=1)
        expected_have = certified["shear"] & frame_ok
        product = np.einsum("esi,esi->es", station_normals, shear)
        scale = np.abs(shear).max(axis=2)
        mismatch = (have != expected_have) | (have & ~(np.abs(components - product) <= 4.0 * eps * scale).all(axis=1))
        if np.any(mismatch):
            k = int(np.argmax(mismatch))
            raise ShellAxesBindingRefusal("shear_normal_components", "nu . Q diagnostic is not the stored "
                                          "normal times the stored shear", int(ids[rows[k]]))
        for k, row in enumerate(rows):
            _check_metadata(record, row, int(ids[row]), name, geometric[k][0],
                            face_thickness.get(faces.get(int(ids[row]), -1)))

    row_refusals = [""] * n_e
    for row in _ambiguous_rows(derived, offsets, station_tolerance):
        row_refusals[row] = AXES_STATIONS_AMBIGUOUS
    return BoundShellAxes(record=record, mesh=mesh, element_ids=ids, node_counts=node_counts, rules=tuple(rules),
                          row_refusals=tuple(row_refusals))


def _ambiguous_rows(derived: np.ndarray, offsets: np.ndarray, tolerance: np.ndarray) -> set:
    """Rows with a station whose admitted position neighbourhood (the
    re-derived shape-function position +- its tolerance) overlaps another
    station's (of the same row or another one): a stored payload there
    cannot be tied to its natural point by position."""

    from scipy.spatial import cKDTree

    admitted = np.flatnonzero(np.isfinite(derived).all(axis=1))
    if admitted.size < 2:
        return set()
    points = derived[admitted]
    radius = float(np.nextafter(2.0 * float(tolerance[admitted].max()) * (1.0 + 1.0e-9), np.inf))
    if not radius > 0.0:
        return set()
    pairs = cKDTree(points).query_pairs(r=radius, output_type="ndarray")
    rows = np.searchsorted(offsets, admitted, side="right") - 1
    ambiguous = set()
    for a, b in pairs:
        if np.linalg.norm(points[a] - points[b]) <= tolerance[admitted[a]] + tolerance[admitted[b]]:
            ambiguous.update((int(rows[a]), int(rows[b])))
    return ambiguous


def _v2d_reference_normals(mesh: Any, policy: Any) -> Mapping[str, Any]:
    preparation = getattr(mesh, "structural_preparation", None)
    record = preparation.get("qualified_s3") if isinstance(preparation, Mapping) else None
    normals = record.get("element_owner_normals") if isinstance(record, Mapping) else None
    if not isinstance(normals, Mapping):
        raise ShellAxesBindingRefusal("v2d_owner_normals", "the mesh carries no qualified S3 owner normals")
    return normals


def _v2d_reference(owner_normals: Mapping[str, Any], eid: int, coords: np.ndarray, policy: Any) -> np.ndarray:
    """The reference normal ANYfem's build gives this V2D element (build.py):
    the mesh's owner normal, or with ``faceted`` the node-order facet normal
    (built only where it is on the owner side); one row per station."""

    raw = owner_normals.get(str(eid))
    try:
        owner = np.asarray(raw, dtype=float)
    except (TypeError, ValueError):
        owner = np.full(3, np.nan)
    if owner.shape != (3,) or not np.all(np.isfinite(owner)):
        raise ShellAxesBindingRefusal("v2d_owner_normals", "no finite owner normal", eid)
    reference = owner
    # build.py also uses the facet under the default ``source`` policy where the
    # solver would refuse the owner normal (a curved face); same decision, same code.
    from anyfem.solve.build import _source_normal_is_facet_normal

    if policy.s3_reference_surface == "faceted" or not _source_normal_is_facet_normal(
        [np.asarray(point, dtype=float) for point in coords], owner
    ):
        a, b, c = coords
        facet = np.cross(b - a, c - a)
        length = np.linalg.norm(facet)
        if not np.isfinite(length) or length <= 0 or np.dot(facet, owner) <= 0:
            raise ShellAxesBindingRefusal("v2d_owner_normals", "facet is not on the owner side", eid)
        reference = facet / length
    # the V2D constructor stores the reference normal as vector / |vector|
    # (``_immutable_vector``); the owner normal is unit only to 1e-12
    reference = np.ascontiguousarray(reference / float(np.linalg.norm(reference)), dtype=np.float64)
    return np.repeat(reference[None, :], len(_HAMMER), axis=0)


def _check_metadata(record: Mapping[str, Any], row: int, eid: int, branch: str,
                    reference: np.ndarray, face_thickness: Optional[float]) -> None:
    """Branch metadata of one admitted row is exactly what ANYfem builds and
    the solver module emits (ANYfem builds no metadata the module could
    refuse: a metadata refusal is a mismatch)."""

    def refuse(detail: str) -> None:
        raise ShellAxesBindingRefusal("branch_metadata", f"{branch}: {detail}", eid)

    thickness = float(record["thickness"][row])
    if not (math.isfinite(thickness) and thickness > 0.0):
        refuse(f"admitted shell without a positive thickness ({thickness!r})")
    if face_thickness is None or thickness != float(face_thickness):
        refuse(f"thickness {thickness!r} is not the solved plate thickness {face_thickness!r} of its face")
    if record["metadata_refusal"][row]:
        refuse(f"metadata refusal {record['metadata_refusal'][row]!r}; ANYfem builds only finite metadata")
    polarity = int(record["director_polarity"][row])
    director = np.asarray(record["physical_reference_director"][row], dtype=float)
    present = {
        "director_polarity": polarity != 0,
        "physical_reference_director": not bool(np.any(np.isnan(director))),
        **{key: not math.isnan(float(record[key][row])) for key in OFFSET_KEYS},
    }
    directed = branch == "v2d"
    keys = _V2D_METADATA if directed else ()
    conventions = _DIRECTOR if directed else _NUMBERED
    # every family's convention is emitted for an admitted row, certified or not
    for fam in FAMILIES:
        convention = record[f"{fam}_convention"][row]
        if convention != conventions[fam]:
            refuse(f"{fam} has convention {convention!r}, the branch uses {conventions[fam]!r}")
    for key, there in present.items():
        if there != (key in keys):
            refuse(f"{key} {'present' if there else 'missing'}")
    if not directed:
        return
    # V2D as ANYfem builds it: polarity +1 (the director is the reference
    # normal), reference offset 0, offsets from the element's own equations
    if polarity != 1:
        refuse(f"director polarity {polarity}; ANYfem builds V2D with +1")
    if np.abs(director - reference).max() > DIRECTOR_TOLERANCE:
        refuse("physical reference director is not the reference normal ANYfem built")
    lo, hi = int(record["station_offsets"][row]), int(record["station_offsets"][row + 1])
    for fam in FAMILIES:
        normals = np.asarray(record[f"{fam}_basis_normals"][lo:hi], dtype=float)
        if np.isfinite(normals).all() and not np.array_equal(normals, np.broadcast_to(director, normals.shape)):
            refuse(f"{fam} basis normal is not the physical reference director (polarity +1)")
    expected = {
        "reference_surface_offset": 0.0,
        "section_origin_offset_from_reference": -0.0,
        "physical_bottom_offset_from_reference": 0.5 * thickness * -1.0 - 0.0,
        "physical_top_offset_from_reference": 0.5 * thickness * 1.0 - 0.0,
    }
    for key, value in expected.items():
        if float(record[key][row]) != value:
            refuse(f"{key} {float(record[key][row])!r}, expected {value!r} (reference offset 0, "
                   f"thickness {thickness!r})")


# ------------------------------------------------------------ from artifacts
def read_shell_axes_case(dataset: Any, case: int) -> Dict[str, Any]:
    """Every record column of one case, read through the D2-1 reader (with
    the build element map for a stored format /2 artifact)."""

    from .shell_axes_record import _record_columns, read_shell_axes_schema, read_shell_axes_table

    record: Dict[str, Any] = {}
    for key in _record_columns(read_shell_axes_schema(dataset)):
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
    _check_case_identity(dataset, case)
    thickness = _face_thickness(dataset)
    return bind_shell_axes_record(read_shell_axes_case(dataset, case), mesh, policy, thickness)


def _check_case_identity(dataset: Any, case: int) -> None:
    """Every axes case names its own case: its index, and in a batch the
    artifact's load case name (the complete ordered list) and the label the
    batch solve gives it (solve/run.py ``static: {name}``); the D2-1 reader
    leaves this binding to D2-2."""

    from .shell_axes_record import _validated

    layout, _n_s = _validated(dataset)
    if type(case) is not int or not 0 <= case < layout.n_cases:
        raise ShellAxesBindingRefusal("case_identity", f"case {case!r} out of range 0..{layout.n_cases - 1}")
    for index, entry in enumerate(layout.cases):
        if entry.get("case_index") != index:
            raise ShellAxesBindingRefusal("case_identity",
                                          f"axes case {index} names case index {entry.get('case_index')!r}")
    provenance = dataset.metadata("provenance") or {}
    if "load_case_names" not in tuple(dataset.table_keys):
        # linear static (the reader requires one case and no name): the label
        # solve/run.py gives it
        label = "static (inertia relief)" if provenance.get("inertia_relief") is not None else "static"
        if layout.cases[0].get("case_label") != label:
            raise ShellAxesBindingRefusal("case_identity", f"axes case label {layout.cases[0].get('case_label')!r}, "
                                          f"the result's is {label!r}")
        return
    names = dataset.table("load_case_names")
    if isinstance(names, np.ndarray):
        names = names.tolist()
    if not isinstance(names, (list, tuple)) or len(names) != layout.n_cases \
            or not all(type(name) is str for name in names):
        raise ShellAxesBindingRefusal("case_identity", "load case names are not one name per axes case")
    try:
        field_names = dataset.field("displacement").descriptor.provenance.get("load_cases")
    except (KeyError, ValueError, AttributeError):
        field_names = None
    if field_names != list(names):
        raise ShellAxesBindingRefusal("case_identity", "the displacement field's load cases differ from the "
                                      "artifact's load case names")
    for index, (entry, name) in enumerate(zip(layout.cases, names)):
        if entry.get("case_name") != name or entry.get("case_label") != f"static: {name}":
            raise ShellAxesBindingRefusal("case_identity", f"axes case {index} names {entry.get('case_name')!r} / "
                                          f"{entry.get('case_label')!r}, the artifact's load case is {name!r}")


def _face_thickness(dataset: Any) -> Dict[int, float]:
    """The solved plate thickness per face (``shell_face_thickness_m``)."""

    if "shell_face_thickness_m" not in tuple(dataset.table_keys):
        return {}  # an admitted shell row then refuses (no solved thickness to bind to)
    table = dataset.table("shell_face_thickness_m")
    if not isinstance(table, Mapping):
        raise ShellAxesBindingRefusal("face_thickness", f"plate thickness table is a {type(table).__name__}")
    return {int(face): float(value) for face, value in table.items()}
