"""Shell result axes tied to the geometry: the transform core (direction programme D2-2, slice B).

Input: a stored shell axes record already bound to its solved mesh
(``post.result_axes_binding.BoundShellAxes``, slice A), the project geometry
(``project.geometry``) and an in-memory result-axes definition
(``ResultAxesDefinition``; persisting it is D2-3).  Output
(``ResultAxesEvaluation``): per station the result-axes frame and the membrane,
bending and shear resultant components in it (and their homogeneous stress
forms N/t, 6M/t^2, Q/t), and per element its face, sheet, continuity group,
side sign and side source, rung, minimum sine and typed refusal.  Surface stress
(``axes_top_*`` / ``axes_bottom_*``) is slice B2 (owner decision 2026-11-29);
until it merges, elements whose bending or shear family the solver module could
not resolve (legacy and warped Q4 homogeneous, ``unresolvable_family``) carry a
refusal for that family and no value.

Design: ``docs/direction-programme/D2-design.md`` (revision 4), sections 2-4.
The checks of section 3 run in order and the first failure is the element's
(or group's) refusal; a refused element carries no value (NaN) and its code.

Check 0, whole evaluation (``ResultAxesRefusal``):
  ``AXES_DEFINITION_INVALID`` (validation; a sheet name that is not unique; two
  overrides on one target; a face in two sheets with different overrides),
  ``AXES_OVERRIDE_UNBOUND`` (a target that does not exist),
  ``AXES_DEFINITION_STALE``: the caller passes the open document's current
  model hash (``DocumentSession(project).revision.model_hash``); it must equal
  the result identity's ``model_hash``.  A missing hash on either side is stale
  (fail closed; owner decision 2026-11-29, option a).  The mesh is bound by its
  hash in slice A (``bind_artifact_shell_axes``); the definition is in memory
  only until D2-3, so it cannot be stale.
Checks 1-3 are guaranteed upstream or mapped here:
  analysis, import and patch qualification and moved coordinates are refused by
  the slice A binding and the D2-1 writer (``AXES_ANALYSIS_NOT_QUALIFIED``;
  imperfections are D2-6); orthotropic shells are refused at build (O7 A).  Per
  element here: ``AXES_STATIONS_AMBIGUOUS`` (slice A row refusal),
  ``AXES_FORMULATION_NOT_QUALIFIED`` (an element the solver module refused, an
  unknown branch or convention, or certified families whose basis normals
  disagree; every ANYfem branch uses one station frame for all families),
  ``AXES_POLARITY_NOT_QUALIFIED`` (a ``physical_director`` family with polarity
  other than +1), ``AXES_MISSING_GLOBAL_TENSORS`` (no certified family; per
  family, an uncertified family keeps the solver's reason) and
  ``AXES_MISSING_DIRECTORS`` (no finite basis normal).
Check 4: ``AXES_NO_GEOMETRY_FACE`` / ``AXES_FACE_AMBIGUOUS`` from the mesh's
  ``elements_of_face`` (slice A refuses a shell listed on two faces, so the
  second is a guard).
Check 5: ``AXES_OFF_FACE`` when the element centroid (corner mean) or any
  station is further than 0.25 h (h: largest corner distance, as D1) from its
  face, or lies outside the face trim: ``project_to_face_many`` snaps an
  outside point to the trim, so the offset to its projection then has a
  tangential part, refused above the geometry's length tolerance for the
  element's extent (a station of a chord element on a concave trim is outside
  only when the element is longer than about 1.7 trim radii).  The
  imperfection part of check 5 is D2-6 (moved coordinates are refused).
Consumed normals d_p: every station basis normal (normalized) and the element's
  centre director (the node-order normal at the natural centre, oriented like
  its basis normals), so a reference parallel to the centre director never
  passes on its station directors alone (design section 6, warped saddle).
Checks 6-8 per consumed normal d_p:
  ``AXES_DIRECTOR_DISAGREES`` if abs(d_p . n_face(p)) < cos(fold) with n_face the
  face's du x dv at the projection of the station (centroid for the centre
  director), or no face normal there;
  ``AXES_SIDE_UNDECIDED`` if abs(d_p . n_side) < cos(fold);
  ``AXES_ELEMENT_ORIENTATION_MIXED`` if the signs s_p = sign(d_p . n_side) differ.
  n_side is evaluated once per element at its centroid (section 4): the sheet
  drawing normal (F10) of the element's only sheet when it has one (planar sheet:
  ``plate_profiles._planar_geometry``; all-cylinder sheet: the outward radial
  of ``curved_strips.curved_strip`` when its normals are consistent), else the
  face du x dv at the centroid's projection.
Definition applicability (before grouping): ``AXES_DRAWING_NOT_PLANAR`` (a
  ``drawing`` rule on an element whose sheet has no drawing plane) and
  ``AXES_CYLINDER_ON_AXIS`` (a ``cylindrical`` rule with a station within the
  geometry length tolerance for the element's extent of the axis, or within the
  rounding of its world coordinates and the axis point, 16 eps (|x| + |p|),
  whichever is larger: the decision fails closed when rounding could hide it).
Check 9: continuity groups over the survivors: same rule (and, for ``drawing``,
  the same sheet), same side source, connected across shared corner edges where
  both elements' geometry-oriented normals nu = s d at the edge's midpoint (the
  node-order normal there, oriented like the basis normals) differ by less
  than the fold limit, so the limit applies where the elements meet.
Check 10: per group the first rung whose minimum abs(sin(r, nu_p)) over every
  consumed normal of every member is at least sin(band); else the group is refused
  ``AXES_REFERENCE_NEAR_NORMAL`` with the minimum sine per rung.
Check 11: G_p = [a1, a2, nu_p] by projection and normalization;
  ``AXES_FRAME_NOT_ORTHONORMAL`` if max abs(G^T G - I) > 1e-14.

Values (section 4): membrane a_i . N a_j; bending s (a_i . M a_j); shear
s (a_i . Q) and the residual s (nu . Q) = d . Q.  Each is invariant to a
reversed director with the element's own M, Q sign (s and nu follow d).  The
stress forms divide by the element's bound plate thickness (every ANYfem shell
section is homogeneous).

Trust boundary A'' as in slice A: the record and the mesh are ANYfem's own; the
geometry and the current model hash are the caller's current document.

Pure numpy and scipy; no Qt; vectorized per face and per group.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "AxesRule",
    "AxesOverride",
    "ResultAxesDefinition",
    "ResultAxesEvaluation",
    "ResultAxesRefusal",
    "evaluate_result_axes",
    "FOLD_LIMIT_DEG",
    "ORTHONORMAL_TOLERANCE",
    "OFF_FACE_FRACTION",
]

FOLD_LIMIT_DEG = 30.0          # owner decision O4
DEFAULT_BAND_DEG = 10.0        # owner decision O4
#: Definition domain (owner decision 2026-12-01, option A): the band and the
#: cylinder axis point are bounded at validation, so no definition value can
#: drive a sine, a moment or a rounding band into underflow or overflow.
BAND_MIN_DEG = 0.1             # error amplification 1/sin(0.1 deg) = 573
BAND_MAX_DEG = 45.0
AXIS_POINT_MAX_M = 1.0e7       # per coordinate
OFF_FACE_FRACTION = 0.25       # of h, as D1
ORTHONORMAL_TOLERANCE = 1e-14
_DIRECTION_TOLERANCE = 1e-12   # norm of a direction vector (dimensionless after normalization)
_AXIS_ROUNDING_ULPS = 16.0     # cross products, their difference and the norm, with margin
_KINDS = ("projected", "cylindrical", "drawing")
_MEMBRANE_CONVENTIONS = ("polarity_even",)
_SIGNED_CONVENTIONS = ("numbered_normal", "physical_director")
_BRANCHES = ("legacy", "e4pl-planar", "e4pl-warped-unreferenced", "v2d")
FAMILIES = ("membrane", "bending", "shear")
_TENSOR_KEY = {"membrane": "membrane_tensors", "bending": "bending_tensors", "shear": "shear_vectors"}

# element refusal codes, in check order
STATIONS_AMBIGUOUS = "AXES_STATIONS_AMBIGUOUS"
FORMULATION_NOT_QUALIFIED = "AXES_FORMULATION_NOT_QUALIFIED"
POLARITY_NOT_QUALIFIED = "AXES_POLARITY_NOT_QUALIFIED"
MISSING_GLOBAL_TENSORS = "AXES_MISSING_GLOBAL_TENSORS"
MISSING_DIRECTORS = "AXES_MISSING_DIRECTORS"
NO_GEOMETRY_FACE = "AXES_NO_GEOMETRY_FACE"
FACE_AMBIGUOUS = "AXES_FACE_AMBIGUOUS"
OFF_FACE = "AXES_OFF_FACE"
DIRECTOR_DISAGREES = "AXES_DIRECTOR_DISAGREES"
SIDE_UNDECIDED = "AXES_SIDE_UNDECIDED"
ORIENTATION_MIXED = "AXES_ELEMENT_ORIENTATION_MIXED"
DRAWING_NOT_PLANAR = "AXES_DRAWING_NOT_PLANAR"
CYLINDER_ON_AXIS = "AXES_CYLINDER_ON_AXIS"
REFERENCE_NEAR_NORMAL = "AXES_REFERENCE_NEAR_NORMAL"
FRAME_NOT_ORTHONORMAL = "AXES_FRAME_NOT_ORTHONORMAL"
# whole-evaluation codes
DEFINITION_INVALID = "AXES_DEFINITION_INVALID"
OVERRIDE_UNBOUND = "AXES_OVERRIDE_UNBOUND"
DEFINITION_STALE = "AXES_DEFINITION_STALE"

SIDE_DRAWING_PLANE = "drawing-plane"
SIDE_DRAWING_CYLINDER = "drawing-cylinder"
SIDE_FACE = "face"


class ResultAxesRefusal(ValueError):
    """The whole evaluation is refused (check 0)."""

    def __init__(self, code: str, reason: str):
        super().__init__(f"{code}: {reason}")
        self.code = code
        self.reason = reason


# ------------------------------------------------------------------ definition
def _direction(value: Any, what: str) -> Tuple[float, float, float]:
    try:
        vector = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError):
        raise ResultAxesRefusal(DEFINITION_INVALID, f"{what} is not a vector") from None
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise ResultAxesRefusal(DEFINITION_INVALID, f"{what} must be three finite numbers")
    largest = float(np.max(np.abs(vector)))
    if not largest > 0.0:
        raise ResultAxesRefusal(DEFINITION_INVALID, f"{what} has no direction")
    scaled = vector / largest  # scale first: the norm of a large finite vector must not overflow
    norm = float(np.linalg.norm(scaled))
    if not (largest * norm > _DIRECTION_TOLERANCE):
        raise ResultAxesRefusal(DEFINITION_INVALID, f"{what} has no direction (norm {largest * norm:.3g})")
    return tuple(float(v) for v in scaled / norm)


@dataclass(frozen=True)
class AxesRule:
    """One result-axes rule (design section 2).  ``validated()`` returns the
    normalized rule or raises ``AXES_DEFINITION_INVALID``."""

    kind: str = "projected"
    #: None on a projected rule: the O3 default chain X -> Y -> Z (reference X;
    #: fallbacks Y, Z only when the reference is also left out)
    reference: Optional[Sequence[float]] = None
    fallbacks: Optional[Sequence[Sequence[float]]] = None
    band_deg: float = DEFAULT_BAND_DEG
    axis_point: Optional[Sequence[float]] = None
    axis_direction: Optional[Sequence[float]] = None
    x: str = "axial"

    def validated(self) -> "AxesRule":
        if self.kind not in _KINDS:
            raise ResultAxesRefusal(DEFINITION_INVALID, f"kind {self.kind!r} is not one of {_KINDS}")
        if isinstance(self.band_deg, bool):
            raise ResultAxesRefusal(DEFINITION_INVALID, "band_deg is not a number")
        try:
            band = float(self.band_deg)
        except (TypeError, ValueError, OverflowError):
            raise ResultAxesRefusal(DEFINITION_INVALID, "band_deg is not a number") from None
        if not (BAND_MIN_DEG <= band <= BAND_MAX_DEG):
            raise ResultAxesRefusal(DEFINITION_INVALID,
                                    f"band_deg {band!r} is outside [{BAND_MIN_DEG:g}, {BAND_MAX_DEG:g}]")
        if self.kind == "projected":
            if self.axis_point is not None or self.axis_direction is not None or self.x != "axial":
                raise ResultAxesRefusal(DEFINITION_INVALID, "a projected rule has no axis")
            if self.reference is None:
                reference = (1.0, 0.0, 0.0)
                raw = ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)) if self.fallbacks is None else self.fallbacks
            else:
                reference = _direction(self.reference, "reference")
                raw = () if self.fallbacks is None else self.fallbacks
            try:
                raw = tuple(raw)
            except TypeError:
                raise ResultAxesRefusal(DEFINITION_INVALID, "fallbacks is not a sequence") from None
            fallbacks = tuple(_direction(f, f"fallback {k}") for k, f in enumerate(raw))
            rungs = (reference, *fallbacks)
            for i in range(len(rungs)):
                for j in range(i):
                    if abs(float(np.dot(rungs[i], rungs[j]))) >= 1.0 - _DIRECTION_TOLERANCE:
                        raise ResultAxesRefusal(DEFINITION_INVALID, f"rung {i} repeats the direction of rung {j}")
            return AxesRule("projected", reference, fallbacks, band)
        if self.reference is not None or self.fallbacks:
            raise ResultAxesRefusal(DEFINITION_INVALID, f"a {self.kind} rule has no reference or fallbacks")
        if self.kind == "drawing":
            if self.axis_point is not None or self.axis_direction is not None or self.x != "axial":
                raise ResultAxesRefusal(DEFINITION_INVALID, "a drawing rule has no axis")
            return AxesRule("drawing", None, (), band)
        # cylindrical
        if self.x not in ("axial", "hoop"):
            raise ResultAxesRefusal(DEFINITION_INVALID, f"cylindrical x {self.x!r} is not 'axial' or 'hoop'")
        try:
            point = np.asarray(self.axis_point, dtype=float)
        except (TypeError, ValueError, OverflowError):
            raise ResultAxesRefusal(DEFINITION_INVALID, "axis_point is not a point") from None
        if point.shape != (3,) or not np.all(np.isfinite(point)):
            raise ResultAxesRefusal(DEFINITION_INVALID, "axis_point must be three finite numbers")
        if not np.all(np.abs(point) <= AXIS_POINT_MAX_M):
            raise ResultAxesRefusal(DEFINITION_INVALID, f"axis_point coordinates must be within "
                                    f"+-{AXIS_POINT_MAX_M:g} m")
        axis = _direction(self.axis_direction, "axis_direction")
        return AxesRule("cylindrical", None, (), band, tuple(float(v) for v in point), axis, self.x)

    def rungs(self) -> Tuple[Tuple[float, float, float], ...]:
        if self.kind == "projected":
            return (tuple(self.reference), *(tuple(f) for f in self.fallbacks))
        if self.kind == "cylindrical":
            return (tuple(self.axis_direction),)
        return ()  # drawing: the sheet's own drawing u axis, one rung


@dataclass(frozen=True)
class AxesOverride:
    """``target`` is ``("face", face_id)`` or ``("sheet", sheet_id_or_unique_name)``."""

    target: Tuple[str, Any]
    rule: AxesRule


@dataclass(frozen=True)
class ResultAxesDefinition:
    """In-memory result-axes definition (persistence is D2-3).  Precedence:
    face override > sheet override > default."""

    default: AxesRule = field(default_factory=AxesRule)
    overrides: Tuple[AxesOverride, ...] = ()

    def validated(self) -> "ResultAxesDefinition":
        if not isinstance(self.default, AxesRule):
            raise ResultAxesRefusal(DEFINITION_INVALID, "default is not an AxesRule")
        overrides = []
        for k, override in enumerate(self.overrides or ()):
            if not isinstance(override, AxesOverride) or not isinstance(override.rule, AxesRule):
                raise ResultAxesRefusal(DEFINITION_INVALID, f"override {k} is not an AxesOverride")
            target = override.target
            if not (isinstance(target, tuple) and len(target) == 2 and target[0] in ("face", "sheet")):
                raise ResultAxesRefusal(DEFINITION_INVALID, f"override {k} target {target!r} is not "
                                        "('face', id) or ('sheet', id or name)")
            kind, key = target
            if kind == "face" and not (isinstance(key, (int, np.integer)) and not isinstance(key, bool)):
                raise ResultAxesRefusal(DEFINITION_INVALID, f"override {k}: a face target is an integer id")
            if kind == "sheet" and not (isinstance(key, str) or
                                        (isinstance(key, (int, np.integer)) and not isinstance(key, bool))):
                raise ResultAxesRefusal(DEFINITION_INVALID, f"override {k}: a sheet target is an id or a name")
            overrides.append(AxesOverride((kind, key if isinstance(key, str) else int(key)), override.rule.validated()))
        return ResultAxesDefinition(self.default.validated(), tuple(overrides))


# ------------------------------------------------------------------ output
@dataclass
class ResultAxesEvaluation:
    """Result axes of one bound case.  Per element (n_e rows, record order) and
    per station (``station_offsets``).  A refused element has refusal != ''
    and NaN values; a family refused for an admitted element has its
    ``family_refusal`` code and NaN values in that family only."""

    element_ids: np.ndarray
    station_offsets: np.ndarray
    face: np.ndarray            # int64, -1 when not associated
    sheet: np.ndarray           # int64, -1 when the face has no single sheet
    rule: np.ndarray            # int64: 0 default, k+1 override k, -1 not decided
    group: np.ndarray           # int64, -1 when refused
    side_sign: np.ndarray       # int8: +1 / -1 once check 8 passed (kept if refused later), else 0
    side_source: np.ndarray     # str: drawing-plane | drawing-cylinder | face | ''
    rung: np.ndarray            # int64: index into the rule's rungs, -1 when none
    min_sine: np.ndarray        # float: the group's minimum sine at its rung, NaN when none
    refusal: np.ndarray         # str code, '' when admitted
    refusal_detail: np.ndarray  # str
    thickness: np.ndarray       # float, the bound plate thickness
    a1: np.ndarray              # (n_s, 3)
    a2: np.ndarray
    nu: np.ndarray
    membrane: np.ndarray        # (n_s, 3): xx, yy, xy  [N/m]
    bending: np.ndarray         # (n_s, 3): xx, yy, xy  [N m/m]
    shear: np.ndarray           # (n_s, 2): xz, yz      [N/m]
    shear_residual: np.ndarray  # (n_s,): s (nu . Q) = d . Q  [N/m]
    family_refusal: Dict[str, np.ndarray]
    family_refusal_detail: Dict[str, np.ndarray]
    group_rung_sines: Dict[int, Tuple[float, ...]]  # per group: minimum sine per rung tried

    def station_thickness(self) -> np.ndarray:
        return np.repeat(self.thickness, np.diff(self.station_offsets))

    def membrane_stress(self) -> np.ndarray:
        """N/t [Pa]."""
        return self.membrane / self.station_thickness()[:, None]

    def bending_stress(self) -> np.ndarray:
        """6 M / t^2 [Pa]."""
        t = self.station_thickness()[:, None]
        return 6.0 * self.bending / (t * t)

    def shear_stress(self) -> np.ndarray:
        """Q / t [Pa]."""
        return self.shear / self.station_thickness()[:, None]


# ------------------------------------------------------------------ helpers
def _unit_rows(vectors: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    norm = np.linalg.norm(vectors, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return vectors / norm[..., None], norm


def _strings(n: int) -> np.ndarray:
    return np.full(n, "", dtype=object)


def _face_sheets(geometry: Any) -> Dict[int, List[int]]:
    faces: Dict[int, List[int]] = {}
    for sid, sheet in geometry.sheets.items():
        for use in sheet.face_use_ids:
            faces.setdefault(int(geometry.face_uses[use].face_id), []).append(int(sid))
    return faces


def _bind_overrides(definition: ResultAxesDefinition, geometry: Any,
                    face_sheets: Mapping[int, List[int]]) -> Tuple[Dict[int, int], Dict[int, int]]:
    """Override index per face id and per sheet id (check 0)."""

    by_face: Dict[int, int] = {}
    by_sheet: Dict[int, int] = {}
    for k, override in enumerate(definition.overrides):
        kind, key = override.target
        if kind == "face":
            if key not in geometry.faces:
                raise ResultAxesRefusal(OVERRIDE_UNBOUND, f"override {k}: face {key} does not exist")
            target, table = int(key), by_face
        else:
            if isinstance(key, str):
                matches = [int(sid) for sid, sheet in geometry.sheets.items() if sheet.name == key]
                if not matches:
                    raise ResultAxesRefusal(OVERRIDE_UNBOUND, f"override {k}: no sheet is named {key!r}")
                if len(matches) > 1:
                    raise ResultAxesRefusal(DEFINITION_INVALID, f"override {k}: sheet name {key!r} is not unique")
                target = matches[0]
            else:
                if key not in geometry.sheets:
                    raise ResultAxesRefusal(OVERRIDE_UNBOUND, f"override {k}: sheet {key} does not exist")
                target = int(key)
            table = by_sheet
        if target in table:
            raise ResultAxesRefusal(DEFINITION_INVALID, f"overrides {table[target]} and {k} name one {kind} {target}")
        table[target] = k
    for face, sheets in face_sheets.items():
        named = {by_sheet[s] for s in sheets if s in by_sheet}
        if len(named) > 1 and face not in by_face:
            raise ResultAxesRefusal(DEFINITION_INVALID, f"face {face} is in sheets with different overrides "
                                    f"{sorted(named)}")
    return by_face, by_sheet


def _check_stale(result_identity: Mapping[str, Any], current_model_hash: Optional[str]) -> None:
    recorded = result_identity.get("model_hash") if isinstance(result_identity, Mapping) else None
    if not recorded or not isinstance(recorded, str):
        raise ResultAxesRefusal(DEFINITION_STALE, "the result records no model hash")
    if not current_model_hash or not isinstance(current_model_hash, str):
        raise ResultAxesRefusal(DEFINITION_STALE, "no current model hash was given")
    if recorded != current_model_hash:
        raise ResultAxesRefusal(DEFINITION_STALE, "the document changed since this result was solved "
                                "(model hash differs)")


class _Sheets:
    """Drawing normal (F10) and drawing u axis (F11) per sheet, computed once."""

    def __init__(self, geometry: Any):
        self.geometry = geometry
        self._cache: Dict[int, Tuple[str, Any]] = {}

    def drawing(self, sid: int) -> Tuple[str, Any]:
        if sid not in self._cache:
            self._cache[sid] = self._compute(sid)
        return self._cache[sid]

    def _compute(self, sid: int) -> Tuple[str, Any]:
        geometry = self.geometry
        sheet = geometry.sheets[sid]
        faces = [geometry.faces[geometry.face_uses[use].face_id] for use in sheet.face_use_ids]
        try:
            from anygeometry.surfaces import Cylinder
        except ImportError:  # pragma: no cover - anygeometry is a dependency
            Cylinder = ()
        if faces and Cylinder and all(isinstance(face.surface, Cylinder) for face in faces):
            try:
                from ..application.curved_strips import curved_strip
                strip = curved_strip(geometry, faces, sheet)
            except (ValueError, ImportError) as error:
                return "", f"no drawing surface ({error})"
            if not strip.consistent:
                return "", "outward normals disagree across the curved sheet"
            return SIDE_DRAWING_CYLINDER, strip
        try:
            from ..application.plate_profiles import _planar_geometry
            shape = _planar_geometry(geometry, faces, sheet)
        except (ValueError, ImportError) as error:
            return "", f"no drawing plane ({error})"
        normal = np.asarray(shape.normal, dtype=float)
        u = np.asarray(shape.axes, dtype=float)[:, 0]
        return SIDE_DRAWING_PLANE, (normal, u)


def _first(codes: np.ndarray, details: np.ndarray, mask: np.ndarray, code: str, detail: Any = "") -> None:
    """Record ``code`` for rows in ``mask`` that have no refusal yet."""

    rows = np.flatnonzero(mask & (codes == ""))
    codes[rows] = code
    if callable(detail):
        for row in rows:
            details[row] = detail(row)
    else:
        details[rows] = detail


def _outward_radial(strip: Any, face_id: int, point: np.ndarray) -> Optional[np.ndarray]:
    """F10 outward radial of a curved-strip sheet at ``point``: away from the
    patch's own axis (the patch centre lies on it), with no trim tolerance (a
    chord element's centroid lies inside the cylinder)."""

    for patch in strip.patches:
        if patch.face_id == face_id:
            axis = np.asarray(strip.axis, dtype=float)
            rel = np.asarray(point, dtype=float) - np.asarray(patch.centre, dtype=float)
            radial = rel - (rel @ axis) * axis
            norm = float(np.linalg.norm(radial))
            if norm > 0.0 and np.isfinite(norm):
                return radial / norm
    return None


def _length_tolerances(geometry: Any, extents: np.ndarray) -> np.ndarray:
    """The geometry's computational length tolerance for each element extent
    (``tolerance.effective_length``: max(length, relative_length * extent)),
    vectorized and checked against the owner's scalar call at both ends."""

    extents = np.asarray(extents, dtype=float)
    out = np.full(extents.shape, np.nan)
    finite = np.isfinite(extents) & (extents >= 0.0)
    tolerance = getattr(geometry, "tolerance", None)
    if tolerance is None or not finite.any():
        return out
    try:
        out[finite] = np.maximum(float(tolerance.length), float(tolerance.relative_length) * extents[finite])
        probe = extents[finite]
        for extent, value in ((probe.min(), out[finite].min()), (probe.max(), out[finite].max())):
            if float(tolerance.effective_length(float(extent))) != float(value):
                raise ValueError("tolerance formula changed")
    except (AttributeError, ValueError, TypeError):  # fall back to the owner's scalar call
        out[finite] = [float(tolerance.effective_length(float(e))) for e in extents[finite]]
    return out


def _natural_table():
    from .result_axes_binding import _derivatives_q4, _derivatives_q8, _derivatives_t3, _derivatives_t6

    quad_edges = np.array([[0.0, -1.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])  # corner edges 0-1, 1-2, 2-3, 3-0
    tri_edges = np.array([[0.5, 0.0], [0.5, 0.5], [0.0, 0.5]])                  # corner edges 0-1, 1-2, 2-0
    quad_centre = np.array([[0.0, 0.0]])
    tri_centre = np.array([[1.0 / 3.0, 1.0 / 3.0]])
    return {4: (_derivatives_q4, quad_centre, quad_edges), 8: (_derivatives_q8, quad_centre, quad_edges),
            3: (_derivatives_t3, tri_centre, tri_edges), 6: (_derivatives_t6, tri_centre, tri_edges)}


_NATURAL = _natural_table()


# ------------------------------------------------------------------ evaluation
def evaluate_result_axes(bound: Any, geometry: Any, definition: ResultAxesDefinition, *,
                         result_identity: Mapping[str, Any], current_model_hash: Optional[str]
                         ) -> ResultAxesEvaluation:
    """Evaluate the result axes of one bound case (design sections 2-4).

    ``bound``: ``BoundShellAxes`` of slice A.  ``geometry``: the current
    ``project.geometry``.  ``result_identity``: the result dataset's identity
    (``model_hash``).  ``current_model_hash``: the open document's
    ``DocumentSession(project).revision.model_hash``.  Raises
    ``ResultAxesRefusal`` for check 0; every later refusal is per element or
    per group in the returned evaluation.
    """

    # ---- check 0: definition, overrides, staleness (before any geometry is used)
    if not isinstance(definition, ResultAxesDefinition):
        raise ResultAxesRefusal(DEFINITION_INVALID, "the definition is not a ResultAxesDefinition")
    definition = definition.validated()
    _check_stale(result_identity, current_model_hash)
    face_sheets = _face_sheets(geometry)
    by_face, by_sheet = _bind_overrides(definition, geometry, face_sheets)
    rules = (definition.default, *(o.rule for o in definition.overrides))

    record = bound.record
    mesh = bound.mesh
    ids = np.asarray(bound.element_ids, dtype=np.int64)
    n_e = int(ids.size)
    offsets = np.asarray(record["station_offsets"], dtype=np.int64)
    counts = np.diff(offsets)
    n_s = int(offsets[-1]) if n_e else 0
    station_row = np.repeat(np.arange(n_e), counts)

    codes = _strings(n_e)
    details = _strings(n_e)
    face = np.full(n_e, -1, dtype=np.int64)
    sheet_of = np.full(n_e, -1, dtype=np.int64)
    rule_of = np.full(n_e, -1, dtype=np.int64)
    side_sign = np.zeros(n_e, dtype=np.int8)
    side_source = _strings(n_e)
    thickness = np.asarray(record["thickness"], dtype=float).copy()

    # ---- checks 1-2: record rows
    row_refusals = np.asarray(bound.row_refusals, dtype=object) if n_e else _strings(0)
    _first(codes, details, row_refusals == STATIONS_AMBIGUOUS, STATIONS_AMBIGUOUS,
           "stations within the position tolerance of each other (slice A)")
    element_refusal = np.asarray(record["element_refusal"], dtype=object)
    reasons = np.asarray(record["element_refusal_reason"], dtype=object)
    _first(codes, details, element_refusal != "", FORMULATION_NOT_QUALIFIED,
           lambda r: f"solver module: {element_refusal[r]}: {reasons[r]}")
    branch = np.asarray(record["branch"], dtype=object)
    _first(codes, details, ~np.isin(branch, _BRANCHES), FORMULATION_NOT_QUALIFIED,
           lambda r: f"branch {branch[r]!r} has no adapter")
    certified = {fam: np.asarray(record[f"{fam}_certified"], dtype=bool) for fam in FAMILIES}
    convention = {fam: np.asarray(record[f"{fam}_convention"], dtype=object) for fam in FAMILIES}
    bad_convention = certified["membrane"] & ~np.isin(convention["membrane"], _MEMBRANE_CONVENTIONS)
    for fam in ("bending", "shear"):
        bad_convention |= certified[fam] & ~np.isin(convention[fam], _SIGNED_CONVENTIONS)
    _first(codes, details, bad_convention, FORMULATION_NOT_QUALIFIED, "a family's sign convention has no adapter")
    polarity = np.asarray(record["director_polarity"], dtype=np.int64)
    director_signed = np.zeros(n_e, dtype=bool)
    for fam in ("bending", "shear"):
        director_signed |= certified[fam] & (convention[fam] == "physical_director")
    _first(codes, details, director_signed & (polarity != 1), POLARITY_NOT_QUALIFIED,
           lambda r: f"director polarity {int(polarity[r])} is not qualified")
    any_certified = certified["membrane"] | certified["bending"] | certified["shear"]
    _first(codes, details, ~any_certified, MISSING_GLOBAL_TENSORS, "no family is certified")

    # one station basis normal shared by every certified family
    d = np.full((n_s, 3), np.nan)
    disagree = np.zeros(n_s, dtype=bool)
    nonfinite = np.zeros(n_s, dtype=bool)
    for fam in FAMILIES:
        normals = np.asarray(record[f"{fam}_basis_normals"], dtype=float)
        use = certified[fam][station_row]
        nonfinite |= use & ~np.all(np.isfinite(normals), axis=1)
        fresh = use & np.isnan(d).any(axis=1)
        d[fresh] = normals[fresh]
        disagree |= use & ~fresh & np.any(normals != d, axis=1)
    d[nonfinite] = np.nan
    element_disagree = np.zeros(n_e, dtype=bool)
    np.logical_or.at(element_disagree, station_row, disagree)
    _first(codes, details, element_disagree, FORMULATION_NOT_QUALIFIED,
           "certified families have different basis normals")
    d, d_norm = _unit_rows(d)
    bad_normal = ~np.all(np.isfinite(d), axis=1) | ~(d_norm > 0.5)
    element_bad_normal = counts == 0
    np.logical_or.at(element_bad_normal, station_row, bad_normal)
    _first(codes, details, element_bad_normal, MISSING_DIRECTORS, "a station has no finite basis normal")

    # family values present
    family_refusal = {fam: _strings(n_e) for fam in FAMILIES}
    family_detail = {fam: _strings(n_e) for fam in FAMILIES}
    tensors = {fam: np.asarray(record[_TENSOR_KEY[fam]], dtype=float) for fam in FAMILIES}
    for fam in FAMILIES:
        missing = ~certified[fam]
        finite = np.isfinite(tensors[fam]).all(axis=tuple(range(1, tensors[fam].ndim)))
        element_nonfinite = np.zeros(n_e, dtype=bool)
        np.logical_or.at(element_nonfinite, station_row, ~finite)
        missing |= element_nonfinite
        reason = np.asarray(record[f"{fam}_refusal_reason"], dtype=object)
        family_refusal[fam][missing] = MISSING_GLOBAL_TENSORS
        for row in np.flatnonzero(missing):
            family_detail[fam][row] = f"solver module: {reason[row]}" if reason[row] else "no certified tensor"

    # ---- check 4: face association
    listed: Dict[int, List[int]] = {}
    for fid, elements in mesh.elements_of_face.items():
        for eid in dict.fromkeys(int(e) for e in elements):
            listed.setdefault(eid, []).append(int(fid))
    for row in range(n_e):
        faces_of = listed.get(int(ids[row]), [])
        if len(faces_of) == 1 and faces_of[0] in geometry.faces:
            face[row] = faces_of[0]
    face_lists = [listed.get(int(e), []) for e in ids]
    _first(codes, details, np.array([len(f) > 1 for f in face_lists], dtype=bool), FACE_AMBIGUOUS,
           lambda r: f"listed on faces {face_lists[r]}")
    _first(codes, details, face < 0, NO_GEOMETRY_FACE,
           lambda r: f"on no geometry face (mesh lists {face_lists[r]})")

    # effective rule and sheet
    for row in range(n_e):
        fid = int(face[row])
        if fid < 0:
            continue
        sheets = face_sheets.get(fid, [])
        if len(sheets) == 1:
            sheet_of[row] = sheets[0]
        if fid in by_face:
            rule_of[row] = by_face[fid] + 1
        else:
            named = sorted({by_sheet[s] for s in sheets if s in by_sheet})
            rule_of[row] = named[0] + 1 if named else 0

    # element nodes, centroid and size (as D1); node-order normals at the
    # natural centre and at the corner-edge midpoints (shape functions of slice A)
    centroid = np.full((n_e, 3), np.nan)
    size = np.full(n_e, np.nan)
    corner_ids = np.full((n_e, 4), -1, dtype=np.int64)
    n_corners = np.zeros(n_e, dtype=np.int64)
    centre_normal = np.full((n_e, 3), np.nan)
    edge_normal = np.full((n_e, 4, 3), np.nan)
    nodes = mesh.nodes
    connectivity_of: Dict[int, List[Tuple[int, Tuple[int, ...]]]] = {}
    for row in range(n_e):
        eid = int(ids[row])
        connectivity = mesh.quads.get(eid) if eid in mesh.quads else mesh.tris.get(eid)
        if connectivity is not None and len(connectivity) in _NATURAL:
            connectivity_of.setdefault(len(connectivity), []).append((row, tuple(connectivity)))
    node_index: Dict[int, int] = {}
    for entries in connectivity_of.values():
        for _row, connectivity in entries:
            for n in connectivity:
                node_index.setdefault(int(n), len(node_index))
    node_xyz = np.array([nodes[n] for n in node_index], dtype=float).reshape(-1, 3)
    for count, entries in connectivity_of.items():
        derivatives, centre_point, edge_points = _NATURAL[count]
        rows_a = np.array([row for row, _c in entries], dtype=np.int64)
        local = np.array([[node_index[int(n)] for n in c] for _r, c in entries], dtype=np.int64)
        xyz = node_xyz[local]                                   # (m, count, 3)
        n_corner = 4 if count in (4, 8) else 3
        corners = xyz[:, :n_corner]
        corner_ids[rows_a, :n_corner] = np.array([c[:n_corner] for _r, c in entries], dtype=np.int64)
        n_corners[rows_a] = n_corner
        centroid[rows_a] = corners.mean(axis=1)
        size[rows_a] = np.linalg.norm(corners[:, :, None, :] - corners[:, None, :, :], axis=3).max(axis=(1, 2))
        d_xi, d_eta = derivatives(np.vstack((centre_point, edge_points)))
        tangent_1 = np.einsum("pn,mnk->mpk", d_xi, xyz)
        tangent_2 = np.einsum("pn,mnk->mpk", d_eta, xyz)
        normal, _ = _unit_rows(np.cross(tangent_1, tangent_2))
        centre_normal[rows_a] = normal[:, 0]
        edge_normal[rows_a, :len(edge_points)] = normal[:, 1:]
    element_tolerance = _length_tolerances(geometry, size)
    # orient the geometric normals like the element's basis normals (the
    # stored basis normal may be the reverse of node order, e.g. V2D)
    mean_d = np.zeros((n_e, 3))
    np.add.at(mean_d, station_row, np.nan_to_num(d))
    orient = np.where(np.einsum("ij,ij->i", centre_normal, mean_d) < 0, -1.0, 1.0)
    d_centre = centre_normal * orient[:, None]

    # ---- checks 5-8, per face (one sort, no rescans)
    positions = np.asarray(record["station_positions"], dtype=float)
    n_side = np.full((n_e, 3), np.nan)
    sheets_cache = _Sheets(geometry)
    cos_fold = math.cos(math.radians(FOLD_LIMIT_DEG))
    off_face = np.zeros(n_e, dtype=bool)
    off_detail: Dict[int, str] = {}
    disagrees = np.zeros(n_e, dtype=bool)
    undecided = np.zeros(n_e, dtype=bool)
    mixed = np.zeros(n_e, dtype=bool)
    live_rows = np.flatnonzero(codes == "")
    by_face = live_rows[np.argsort(face[live_rows], kind="stable")]
    face_ids, face_starts = np.unique(face[by_face], return_index=True)
    for fid, rows in zip(face_ids.tolist(), np.split(by_face, face_starts[1:])):
        k = len(rows)
        st_local = np.repeat(np.arange(k), counts[rows])
        lengths = counts[rows]
        first_station = offsets[rows] - np.concatenate(([0], np.cumsum(lengths)[:-1]))
        st = np.repeat(first_station, lengths) + np.arange(int(lengths.sum()))
        st_row = rows[st_local]
        points = np.vstack((centroid[rows], positions[st]))
        try:
            projected, uvs, distances = (np.asarray(v, dtype=float) for v in
                                         geometry.project_to_face_many(int(fid), points))
            du, dv = (np.asarray(v, dtype=float) for v in geometry.face_derivatives_many(int(fid), uvs))
        except Exception as error:  # a geometry refusal: report, never assume
            off_face[rows] = True
            for r in rows:
                off_detail[int(r)] = f"face {int(fid)} projection failed: {type(error).__name__}: {error}"
            continue
        point_size = np.concatenate((size[rows], size[st_row]))
        limit = OFF_FACE_FRACTION * point_size
        trim_tolerance = element_tolerance[rows]
        point_tolerance = np.concatenate((trim_tolerance, trim_tolerance[st_local]))

        def assess():
            n_unit, n_len = _unit_rows(np.cross(du, dv))
            # outside the trim: the projection snaps an outside point to the trim,
            # so the offset then has a tangential part; inside, it is along the normal
            offset = points - projected
            tangent = np.linalg.norm(offset - np.einsum("ij,ij->i", offset, n_unit)[:, None] * n_unit, axis=1)
            out = ~(tangent <= point_tolerance)
            return n_unit, n_len, tangent, out, ~np.isfinite(distances) | ~(distances <= limit) | out

        n_face, n_norm, tangential, outside, far = assess()
        if far.any():
            # the default projection may stop short of the closest point on some
            # surfaces (e.g. an oblique extrusion); refine from its own uv before
            # deciding (the geometry owner's closest-point refinement)
            redo = np.flatnonzero(far)
            try:
                p2, uv2, dist2 = (np.asarray(v, dtype=float) for v in geometry.project_to_face_many(
                    int(fid), points[redo], initial_uv=uvs[redo]))
                du2, dv2 = (np.asarray(v, dtype=float) for v in geometry.face_derivatives_many(int(fid), uv2))
            except Exception:  # keep the first projection: its refusal stands
                pass
            else:
                better = np.isfinite(dist2) & ~(dist2 > distances[redo])
                take = redo[better]
                projected[take], uvs[take], distances[take] = p2[better], uv2[better], dist2[better]
                du[take], dv[take] = du2[better], dv2[better]
                n_face, n_norm, tangential, outside, far = assess()
        far_element = far[:k].copy()
        np.logical_or.at(far_element, st_local, far[k:])
        off_face[rows] |= far_element
        if far_element.any():
            owner = np.concatenate((np.arange(k), st_local))
            worst_tangent = np.zeros(k)
            np.maximum.at(worst_tangent, owner, np.nan_to_num(tangential, nan=np.inf))
            worst_distance = np.zeros(k)
            np.maximum.at(worst_distance, owner, np.nan_to_num(distances, nan=np.inf))
            any_outside = np.zeros(k, dtype=bool)
            np.logical_or.at(any_outside, owner, outside)
            for i in np.flatnonzero(far_element):
                if any_outside[i]:
                    off_detail[int(rows[i])] = (f"{worst_tangent[i]:.6g} m outside the face trim "
                                                f"(tolerance {trim_tolerance[i]:.3g} m)")
                else:
                    off_detail[int(rows[i])] = (f"{worst_distance[i]:.6g} m from the face, more than "
                                                f"0.25 h = {limit[i]:.6g} m")
        # check 6: every consumed normal (stations, centre) against the face normal at its projection
        dot_station = np.abs(np.einsum("ij,ij->i", d[st], n_face[k:]))
        np.logical_or.at(disagrees, st_row, ~(n_norm[k:] > 0) | ~(dot_station >= cos_fold))
        dot_centre = np.abs(np.einsum("ij,ij->i", d_centre[rows], n_face[:k]))
        disagrees[rows] |= ~(n_norm[:k] > 0) | ~(dot_centre >= cos_fold)
        # side normal at the centroid
        for i, r in enumerate(rows):
            sid = int(sheet_of[r])
            kind, data = sheets_cache.drawing(sid) if sid >= 0 else ("", None)
            source, normal = SIDE_FACE, n_face[i]
            if kind == SIDE_DRAWING_PLANE:
                source, normal = SIDE_DRAWING_PLANE, data[0]
            elif kind == SIDE_DRAWING_CYLINDER:
                radial = _outward_radial(data, int(fid), centroid[r])
                if radial is not None:
                    source, normal = SIDE_DRAWING_CYLINDER, radial
            n_side[r], side_source[r] = normal, source
        # checks 7, 8 over the stations and the centre
        side = np.einsum("ij,ij->i", d[st], n_side[st_row])
        side_c = np.einsum("ij,ij->i", d_centre[rows], n_side[rows])
        np.logical_or.at(undecided, st_row, ~(np.abs(side) >= cos_fold))
        undecided[rows] |= ~(np.abs(side_c) >= cos_fold)
        sign = np.where(side > 0, 1, -1).astype(np.int8)
        sign_c = np.where(side_c > 0, 1, -1).astype(np.int8)
        starts = np.concatenate(([0], np.cumsum(counts[rows])[:-1]))  # stations of a row are contiguous
        low = np.minimum(np.minimum.reduceat(sign, starts), sign_c)
        high = np.maximum(np.maximum.reduceat(sign, starts), sign_c)
        mixed[rows] = low != high
        side_sign[rows] = np.where(low == high, low, 0)
    _first(codes, details, off_face, OFF_FACE, lambda r: off_detail.get(int(r), "off the face"))
    _first(codes, details, disagrees, DIRECTOR_DISAGREES,
           f"a consumed normal differs from the face normal by more than {FOLD_LIMIT_DEG:g} deg")
    _first(codes, details, undecided, SIDE_UNDECIDED,
           f"a consumed normal is within {90 - FOLD_LIMIT_DEG:g} deg of the side plane")
    _first(codes, details, mixed, ORIENTATION_MIXED, "the side signs of the consumed normals differ")
    side_sign[codes != ""] = 0  # decided only for elements that passed checks 0-8; kept from here on

    # ---- definition applicability
    sign_station = side_sign[station_row].astype(float)
    nu = d * sign_station[:, None]
    nu_centre = d_centre * side_sign[:, None]
    drawing_u = np.full((n_e, 3), np.nan)
    not_planar = np.zeros(n_e, dtype=bool)
    on_axis = np.zeros(n_e, dtype=bool)
    alive = np.flatnonzero(codes == "")
    kind_of_rule = np.array([rule.kind for rule in rules], dtype=object)
    alive_kind = kind_of_rule[rule_of[alive]] if alive.size else np.zeros(0, dtype=object)
    for r in alive[alive_kind == "drawing"]:
        sid = int(sheet_of[r])
        kind, data = sheets_cache.drawing(sid) if sid >= 0 else ("", None)
        if kind == SIDE_DRAWING_PLANE:
            drawing_u[r] = data[1]
        else:
            not_planar[r] = True
    cylinder_rows = alive[alive_kind == "cylindrical"]
    if cylinder_rows.size:
        # the axis as a Pluecker line (direction a, moment m = p x a): the distance
        # |x x a - m| does not depend on where along the line the point p was given
        axis_of_rule = np.array([rule.axis_direction if rule.kind == "cylindrical" else (np.nan,) * 3
                                 for rule in rules], dtype=float)
        moment_of_rule = np.array([np.cross(rule.axis_point, rule.axis_direction) if rule.kind == "cylindrical"
                                   else (np.nan,) * 3 for rule in rules], dtype=float)
        is_cylinder = np.zeros(n_e, dtype=bool)
        is_cylinder[cylinder_rows] = True
        sel = np.flatnonzero(is_cylinder[station_row])
        owner = station_row[sel]
        axis = axis_of_rule[rule_of[owner]]
        # hypot: no overflow while squaring a large (finite) residual
        radial = np.hypot.reduce(np.cross(positions[sel], axis) - moment_of_rule[rule_of[owner]], axis=1)
        # band: the geometry tolerance for the element's own extent, widened by
        # the rounding of the world coordinates the distance is computed from
        # (a station and an axis point far from the origin are known only to
        # about eps |x|), so a station within rounding noise of the axis is
        # refused, never admitted (fail closed)
        point_scale = np.array([float(np.max(np.abs(rule.axis_point))) if rule.kind == "cylindrical" else 0.0
                                for rule in rules])
        rounding = _AXIS_ROUNDING_ULPS * np.finfo(float).eps * (
            np.max(np.abs(positions[sel]), axis=1) + point_scale[rule_of[owner]])
        np.logical_or.at(on_axis, owner, ~(radial > np.maximum(element_tolerance[owner], rounding)))
    _first(codes, details, not_planar, DRAWING_NOT_PLANAR, "a drawing rule needs a planar sheet")
    _first(codes, details, on_axis, CYLINDER_ON_AXIS, "a station lies on the cylinder axis")

    # ---- check 9: continuity groups over the survivors
    group = np.full(n_e, -1, dtype=np.int64)
    survivors = np.flatnonzero(codes == "")
    group_key = np.full(n_e, -1, dtype=np.int64)
    keys: Dict[Tuple[int, int, str], int] = {}
    for r in survivors:
        rule = rules[int(rule_of[r])]
        key = (int(rule_of[r]), int(sheet_of[r]) if rule.kind == "drawing" else -1, str(side_source[r]))
        group_key[r] = keys.setdefault(key, len(keys))
    if survivors.size:
        oriented = edge_normal * (orient * side_sign)[:, None, None]
        group[survivors] = _continuity_groups(n_e, survivors, corner_ids, group_key, oriented, cos_fold)

    # ---- check 10: rung per group, over every consumed normal (stations and centres)
    n_groups = int(group.max()) + 1 if survivors.size else 0
    rung = np.full(n_e, -1, dtype=np.int64)
    min_sine = np.full(n_e, np.nan)
    group_rung_sines: Dict[int, Tuple[float, ...]] = {}
    reference = np.full((n_e, 3), np.nan)  # the chosen rung direction per element
    if n_groups:
        leader = np.full(n_groups, -1, dtype=np.int64)
        for r in survivors[::-1]:
            leader[group[r]] = r
        group_rules = [rules[int(rule_of[leader[g]])] for g in range(n_groups)]
        tried = [1 if rule.kind == "drawing" else len(rule.rungs()) for rule in group_rules]
        n_rungs = max(tried)
        candidates = np.full((n_groups, n_rungs, 3), np.nan)
        for g, rule in enumerate(group_rules):
            if rule.kind == "drawing":
                candidates[g, 0] = drawing_u[leader[g]]
            else:
                candidates[g, :tried[g]] = np.asarray(rule.rungs())
        consumed_group = np.concatenate((group[station_row], group))
        consumed_nu = np.vstack((nu, nu_centre))
        keep = consumed_group >= 0
        consumed_group, consumed_nu = consumed_group[keep], consumed_nu[keep]
        sort = np.argsort(consumed_group, kind="stable")
        consumed_group, consumed_nu = consumed_group[sort], consumed_nu[sort]
        bucket = np.flatnonzero(np.r_[True, consumed_group[1:] != consumed_group[:-1]])
        sines = np.full((n_groups, n_rungs), np.nan)
        for k in range(n_rungs):
            sine = np.linalg.norm(np.cross(candidates[consumed_group, k], consumed_nu), axis=1)
            sines[consumed_group[bucket], k] = np.minimum.reduceat(sine, bucket)
        sin_band = np.array([math.sin(math.radians(rule.band_deg)) for rule in group_rules])
        with np.errstate(invalid="ignore"):
            passes = sines >= sin_band[:, None]  # NaN (no such rung) never passes
        group_members = np.split(np.flatnonzero(group >= 0)[np.argsort(group[group >= 0], kind="stable")],
                                 np.cumsum(np.bincount(group[group >= 0], minlength=n_groups))[:-1])
        for g, rule in enumerate(group_rules):
            members = group_members[g]
            ok = passes[g, :tried[g]]
            chosen = int(np.argmax(ok)) if ok.any() else -1
            group_rung_sines[g] = tuple(float(s) for s in sines[g, :(chosen + 1 if chosen >= 0 else tried[g])])
            if chosen < 0:
                text = ", ".join(f"rung {k}: {s:.6g}" for k, s in enumerate(group_rung_sines[g]))
                codes[members] = REFERENCE_NEAR_NORMAL
                details[members] = (f"minimum sine below sin({rule.band_deg:g} deg) = {sin_band[g]:.6g} "
                                    f"({text})")
                continue
            rung[members] = chosen
            min_sine[members] = sines[g, chosen]
            reference[members] = candidates[g, chosen]

    # ---- check 11: frames and values
    admitted = codes == ""
    st_ok = admitted[station_row]
    a1 = np.full((n_s, 3), np.nan)
    a2 = np.full((n_s, 3), np.nan)
    nu_out = np.full((n_s, 3), np.nan)
    if st_ok.any():
        n = nu[st_ok]
        r = reference[station_row[st_ok]]
        cyl_hoop = np.array([rules[int(rule_of[row])].kind == "cylindrical" and rules[int(rule_of[row])].x == "hoop"
                             for row in station_row[st_ok]], dtype=bool)
        first_axis, _ = _unit_rows(r - np.einsum("ij,ij->i", r, n)[:, None] * n)
        # a second projection pass: near the band (sine down to sin 0.1 deg) the
        # normalization amplifies the first pass's rounding by 1/sine; projecting
        # again restores orthogonality to rounding ("twice is enough")
        first_axis, _ = _unit_rows(first_axis - np.einsum("ij,ij->i", first_axis, n)[:, None] * n)
        if cyl_hoop.any():
            first_axis[cyl_hoop], _ = _unit_rows(np.cross(n[cyl_hoop], first_axis[cyl_hoop]))
        second_axis = np.cross(n, first_axis)
        frame = np.stack((first_axis, second_axis, n), axis=2)  # columns a1, a2, nu
        gram = np.einsum("sji,sjk->sik", frame, frame) - np.eye(3)[None, :, :]
        bad = ~(np.abs(gram).reshape(-1, 9).max(axis=1) <= ORTHONORMAL_TOLERANCE)
        bad_element = np.zeros(n_e, dtype=bool)
        np.logical_or.at(bad_element, station_row[st_ok], bad)
        _first(codes, details, bad_element, FRAME_NOT_ORTHONORMAL,
               f"max abs(G^T G - I) above {ORTHONORMAL_TOLERANCE:g}")
        a1[st_ok], a2[st_ok], nu_out[st_ok] = first_axis, second_axis, n
        admitted = codes == ""
        st_ok = admitted[station_row]
        a1[~st_ok] = a2[~st_ok] = nu_out[~st_ok] = np.nan
    group[~admitted] = -1
    rung[~admitted] = -1
    min_sine[~admitted] = np.nan

    membrane = np.full((n_s, 3), np.nan)
    bending = np.full((n_s, 3), np.nan)
    shear = np.full((n_s, 2), np.nan)
    residual = np.full(n_s, np.nan)
    s = sign_station
    for fam in FAMILIES:
        use = st_ok & (family_refusal[fam][station_row] == "")
        if not use.any():
            continue
        x1, x2, x3 = a1[use], a2[use], nu_out[use]
        t = tensors[fam][use]
        if fam == "shear":
            shear[use, 0] = s[use] * np.einsum("ij,ij->i", x1, t)
            shear[use, 1] = s[use] * np.einsum("ij,ij->i", x2, t)
            residual[use] = s[use] * np.einsum("ij,ij->i", x3, t)
            continue
        tx1 = np.einsum("ijk,ik->ij", t, x1)
        tx2 = np.einsum("ijk,ik->ij", t, x2)
        values = np.column_stack((np.einsum("ij,ij->i", x1, tx1), np.einsum("ij,ij->i", x2, tx2),
                                  np.einsum("ij,ij->i", x1, tx2)))
        if fam == "bending":
            values *= s[use][:, None]
        (membrane if fam == "membrane" else bending)[use] = values
    for fam in FAMILIES:  # a refused element reports its own code, not a family code
        family_refusal[fam][~admitted] = ""
        family_detail[fam][~admitted] = ""

    return ResultAxesEvaluation(
        element_ids=ids, station_offsets=offsets, face=face, sheet=sheet_of, rule=rule_of, group=group,
        side_sign=side_sign, side_source=side_source, rung=rung, min_sine=min_sine, refusal=codes,
        refusal_detail=details, thickness=thickness, a1=a1, a2=a2, nu=nu_out, membrane=membrane,
        bending=bending, shear=shear, shear_residual=residual, family_refusal=family_refusal,
        family_refusal_detail=family_detail, group_rung_sines=group_rung_sines)


def _continuity_groups(n_e: int, survivors: np.ndarray, corners_of: Any,
                       group_key: np.ndarray, oriented_edge_normals: np.ndarray, cos_fold: float) -> np.ndarray:
    """Check 9: group numbers of ``survivors`` (in their order).  ``corners_of``:
    per element row its corner node ids (an (n_e, 4) array padded with -1, or a
    sequence of tuples).  Two elements
    join when they share a corner edge, have the same group key and their
    geometry-oriented normals at that edge's midpoint (``oriented_edge_normals[row,
    local edge]``) differ by less than the fold limit."""

    corners = np.full((n_e, 4), -1, dtype=np.int64)
    n_corner = np.zeros(n_e, dtype=np.int64)
    for r in survivors if not isinstance(corners_of, np.ndarray) else ():
        c = tuple(corners_of[r])
        corners[r, :len(c)], n_corner[r] = c, len(c)
    if isinstance(corners_of, np.ndarray):
        corners = np.asarray(corners_of, dtype=np.int64)
        n_corner = (corners >= 0).sum(axis=1)
    parts = []
    for count in (3, 4):
        rows = survivors[n_corner[survivors] == count]
        for j in range(count):
            a, b = corners[rows, j], corners[rows, (j + 1) % count]
            parts.append((np.minimum(a, b), np.maximum(a, b), rows, np.full(rows.size, j, dtype=np.int64)))
    edge_a, edge_b, edge_row, edge_local = (np.concatenate([p[i] for p in parts]) if parts else
                                            np.zeros(0, dtype=np.int64) for i in range(4))
    order = np.lexsort((edge_row, edge_b, edge_a))
    edge_a, edge_b, edge_row, edge_local = (v[order] for v in (edge_a, edge_b, edge_row, edge_local))
    pair_i, pair_j, local_i, local_j = [], [], [], []
    for shift in range(1, len(edge_a)):
        same = (edge_a[shift:] == edge_a[:-shift]) & (edge_b[shift:] == edge_b[:-shift])
        if not same.any():
            break
        pair_i.append(edge_row[:-shift][same])
        pair_j.append(edge_row[shift:][same])
        local_i.append(edge_local[:-shift][same])
        local_j.append(edge_local[shift:][same])
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if pair_i:
        pi, pj = np.concatenate(pair_i), np.concatenate(pair_j)
        li, lj = np.concatenate(local_i), np.concatenate(local_j)
        # the fold limit applies where the elements meet: both elements'
        # geometry-oriented normals at the shared edge's midpoint
        meet = np.einsum("ij,ij->i", oriented_edge_normals[pi, li], oriented_edge_normals[pj, lj])
        joined = (group_key[pi] == group_key[pj]) & (meet > cos_fold) & (pi != pj)
        pi, pj = pi[joined], pj[joined]
    else:
        pi = pj = np.zeros(0, dtype=np.int64)
    graph = coo_matrix((np.ones(pi.size), (pi, pj)), shape=(n_e, n_e)).tocsr()
    _n, labels = connected_components(graph, directed=False)
    # deterministic numbering: by the first survivor row of each component
    first: Dict[int, int] = {}
    for r in survivors:
        first.setdefault(int(labels[r]), len(first))
    return np.array([first[int(labels[r])] for r in survivors], dtype=np.int64)
