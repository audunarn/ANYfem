"""The project: geometry plus everything attached to it.

This is the headless API.  A script can build a complete model -- geometry,
sections, supports, loads -- and solve it without a GUI ever being imported.
That property is deliberate: it is what makes the preprocessor testable, it
gives the application its scripting console, and it is the seam a parametric
front-end would later call into.
"""

from __future__ import annotations

from time import perf_counter

from collections.abc import Callable
from copy import copy, deepcopy
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Mapping, Sequence
from uuid import NAMESPACE_URL, uuid4, uuid5

import numpy as np
from anymaterial import MaterialSpec
from anygeometry.closure import extract_model_closure
from anygeometry.curves import Straight
from anygeometry.entities import EntityRef
from anygeometry.errors import GeometryError
from anygeometry.model import GeometryModel
from anygeometry.surfaces import Cone, CoonsSurface, RuledSurface

from ..mesh.mapped import ELEMENT_ORDERS, Mesh, generate_mesh as generate_mapped_mesh
from ..mesh_numbering import MeshNumbering
from anymesher.hybrid import generate_hybrid_mesh
from ..mesh_refusal_names import call_naming_source_faces, call_parallel_naming_source_faces, closed_cut_refusal, source_stage
from anymesher import check_mappable
if TYPE_CHECKING:
    from anymesher import MeshAutomationOptions
from ..mesh.refinement import Refinement
from ..mesh.seeding import Seeding
from ..native_meshing import NativeMeshSettings
from ..mesh_controls import MeshControls, StructuredMeshControls
from ..structural_preparation import (
    StructuralPreparationError,
    seam_policy_of,
    require_resolved_seam_policy,
    prepare_structural_connectivity,
    remap_mesh_to_source,
    source_work_mapping,
    source_edge_paths,
)
from .attributes import (
    Combination,
    LoadCase,
    Mass,
    PressureTable,
    Support,
    WetSurface,
)
from .imperfections import Imperfection
from .formulations import ShellFormulationPolicy
from .sections import BeamSection, PlateSection, SectionAssignment
from .coordinates import CoordinateSystem, GLOBAL_COORDINATES
from .records import (
    AnalysisDefinition,
    ArtifactRef,
    JobRecord,
    MeshRecord,
    OutputRequest,
)
from .regions import (
    GeometryGroupRef,
    ManualRegion,
    Region,
    RegionDomain,
    RegionRef,
    RegionRegistry,
)
from .units import UnitProfile, unit_profile
from .wind_turbine import WindTurbineLoad
from .ownership import (
    SheetJoinIntent,
    infer_sheet_join_intents,
    reapply_sheet_join_intents,
    sheet_join_intent_problems,
)

__all__ = ["FloatingTransientResultRef", "Project", "ProjectError"]


def _same_support(first: Any, second: Any) -> bool:
    """Whether two surface objects are the same support (also after reload)."""

    if first is None or second is None:
        return False
    if first is second:
        return True
    try:
        return bool(first == second)
    except (TypeError, ValueError):
        return False


def _middle_on_support(curve: Any, surface: Any) -> tuple[float, float] | None:
    """Local coordinates of a curve's middle on a surface that the curve is defined on; None for any other curve."""

    chart = getattr(curve, "chart", None)
    own = getattr(curve, "support", None) if hasattr(curve, "support") else getattr(curve, "surface", None)
    transform = getattr(curve, "transform", None)
    if (not callable(chart) or not _same_support(own, surface)
            or transform is not None and not np.array_equal(np.asarray(transform, dtype=float), np.eye(4))):
        return None
    u, v = chart(np.asarray([0.5]))[0]          # of the normalized edge parameter
    return float(u), float(v)


def _off_the_tip(surface: Any, uv: Sequence[float]) -> tuple[float, float]:
    """The same local coordinates, but just inside the plate for a place on the tip of a cone.

    There is no normal on the tip itself, and rounding decides whether the coordinates are on it or beside it. The normal of
    a cone is the same all along a line from its tip, so the one inside is the one beside the tip.
    """

    u, v = (float(value) for value in uv)
    if type(surface) is Cone:
        start, end = float(surface.radius_start), float(surface.radius_end)
        if abs((1.0 - v) * start + v * end) <= 1.0e-9 * max(start, end):
            return u, 2.0**-20 if start < end else 1.0 - 2.0**-20
    return u, v


def _oriented_normals() -> Any:
    """``anygeometry.oriented_normals``, which no release of ANYgeometry has yet; only the direction of beams on plates needs it."""

    try:
        import anygeometry.oriented_normals as oriented_normals
    except ImportError as error:
        raise ProjectError("the direction of a beam on a plate needs a newer ANYgeometry, with anygeometry.oriented_normals: "
                           "update ANYgeometry, or give the section a web direction") from error
    return oriented_normals


class ProjectError(ValueError):
    """Raised when a model is incomplete or inconsistent."""


class _StructuralMeshPreparationError(ProjectError):
    """Keep owner evidence through the public project/job exception boundary."""
    def __init__(self, cause, runtime):
        super().__init__(f"structural preparation failed: {cause}")
        self._preparation_diagnostic = cause.to_diagnostic()
        self._preparation_runtime = dict(runtime)

    def to_diagnostic(self):
        return {**self._preparation_diagnostic,
                'geometry_runtime': dict(self._preparation_runtime)}

    @classmethod
    def _from_payload(cls, message, diagnostic, runtime):
        result = cls.__new__(cls)
        ProjectError.__init__(result, message)
        result._preparation_diagnostic = dict(diagnostic)
        result._preparation_runtime = dict(runtime)
        return result

    def __reduce__(self):
        return (type(self)._from_payload,
                (str(self), self._preparation_diagnostic, self._preparation_runtime))


def source_publication_required(geometry: Any) -> bool:
    """Ask ANYmesher whether this source needs live cell transfer."""
    try:
        from anymesher.material_source_transfer import requires_material_source_transfer
        if not callable(requires_material_source_transfer):
            raise ImportError("source routing query unavailable")
        return bool(requires_material_source_transfer(geometry, None))
    except ImportError as error:
        raise ProjectError(
            "Shell source publication requires the ANYmesher "
            "source-transfer routing query, which is unavailable"
        ) from error


def has_curved_free_form_face(geometry: Any) -> bool:
    """Whether a face that is not flat is meshed on a free-form chart (a flat face with a spline edge is, too)."""
    from anygeometry import Plane
    from anymesher.material_source_transfer import face_requires_curvilinear
    return any(not isinstance(face.surface, Plane) and face_requires_curvilinear(geometry, key)
               for key, face in geometry.faces.items())


@contextmanager
def own_cancellation_error(check, cancellation_check):
    """Generation stopped by the signal ends with the caller's own cancellation error, not the mesher's.

    A spent time budget is no cancellation and keeps its error, whatever the signal says by then.
    """
    from anygeometry import is_cancellation_signal
    from anymesher.recovery import MeshRecoveryIncomplete
    try:
        yield
    except MeshRecoveryIncomplete:
        raise
    except Exception:
        if cancellation_check is not None and is_cancellation_signal(check) and check.cancelled:
            cancellation_check("mesh generation")
        raise


def source_publication_service(module: str, name: str) -> Callable[..., Any]:
    """Return an owner publication service or refuse the curved route."""

    from importlib import import_module

    try:
        service = getattr(import_module(module), name)
        if not callable(service):
            raise AttributeError(name)
        return service
    except (ImportError, AttributeError) as error:
        raise ProjectError(
            f"curved source publication requires {module}.{name}, which is "
            "unavailable; curved publication is refused"
        ) from error


def qualify_source_closure(source, closure, cancellation_check):
    """Bind the uncut extraction. Final remap still needs generation evidence."""
    qualify = source_publication_service("anymesher", "qualify_model_closure_source_publication")
    token = source_stage("uncut source qualification", qualify, source, closure,
                         cancellation_check=cancellation_check)
    if token is None:
        raise ProjectError("curved source publication returned no owner qualification")
    return token


def checked_approximation_error(value):
    """Normalize the public scalar before storing settings or preparing geometry."""
    from numbers import Real

    message = "geometry_approximation_error must be a finite positive real"
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ProjectError(message)
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ProjectError(message) from error
    if not np.isfinite(value) or value <= 0:
        raise ProjectError(message)
    return value


FLOATING_TRANSIENT_DEVELOPMENT_MARKER = "DEVELOPMENT - UNVERIFIED HYDRODYNAMICS"
_FT_ACCEPTED_STATUS = "complete"
_FT_UNVERIFIED_STATUS = "completed_unverified_hydrodynamics"


@dataclass(frozen=True)
class FloatingTransientResultRef:
    """Persistent project record of an applied floating TRANSIENT result: an artifact REFERENCE (path + content hash)
    plus its complete provenance; the large arrays stay in the hash-verified artifact, never in the project JSON.

    Accepted results (``status='complete'``, accepted hydrodynamics) may be consumed as quasistatic frame loads.
    Unverified (development) results are stored only when explicitly attached as development
    (``development_attached=True``) and always carry the development marker; they never become accepted loads."""

    name: str
    result_path: str
    result_hash: str
    status: str
    hydrodynamic_verification: str
    unpassed_gates: tuple = ()
    frame_indices: tuple = ()
    frame_times: tuple = ()
    input_hash: str = ""
    mass_digest: str = ""
    structural_digest: str = ""          # canonical assembled stiffness identity (stale on any E/section change)
    provenance: Mapping[str, Any] = field(default_factory=dict)
    development_attached: bool = False
    marker: str = ""
    stress_label: str = "quasistatic elastic stresses of the residual-relieved effective frame load"

    def __post_init__(self) -> None:
        if not self.name or not self.result_path or len(str(self.result_hash)) != 64:
            raise ProjectError("a floating transient result needs a name, an artifact path and its sha256 hash")
        if self.status == _FT_ACCEPTED_STATUS:
            if self.hydrodynamic_verification != "accepted" or self.unpassed_gates or self.development_attached:
                raise ProjectError("an accepted floating transient result cannot carry unpassed / development state")
        elif self.status == _FT_UNVERIFIED_STATUS:
            if self.hydrodynamic_verification != "unverified" or not self.unpassed_gates:
                raise ProjectError("an unverified floating transient result must list its unpassed gates")
            if not self.development_attached or self.marker != FLOATING_TRANSIENT_DEVELOPMENT_MARKER:
                raise ProjectError("unverified hydrodynamics may only be attached explicitly as development "
                                   "(development_attached + marker)")
        else:
            raise ProjectError(f"floating transient status {self.status!r} cannot be applied to a project")
        if len(self.frame_indices) != len(self.frame_times) or not self.frame_indices:
            raise ProjectError("frame indices and frame times must match and be non-empty")
        object.__setattr__(self, "unpassed_gates", tuple(str(g) for g in self.unpassed_gates))
        object.__setattr__(self, "frame_indices", tuple(int(i) for i in self.frame_indices))
        object.__setattr__(self, "frame_times", tuple(float(t) for t in self.frame_times))
        object.__setattr__(self, "provenance", deepcopy(dict(self.provenance)))

    @property
    def accepted(self) -> bool:
        return self.status == _FT_ACCEPTED_STATUS

    def to_dict(self) -> dict:
        return dict(name=self.name, result_path=self.result_path, result_hash=self.result_hash, status=self.status,
                    hydrodynamic_verification=self.hydrodynamic_verification, unpassed_gates=list(self.unpassed_gates),
                    frame_indices=list(self.frame_indices), frame_times=list(self.frame_times),
                    input_hash=self.input_hash, mass_digest=self.mass_digest,
                    structural_digest=self.structural_digest, provenance=deepcopy(dict(self.provenance)),
                    development_attached=bool(self.development_attached), marker=self.marker,
                    stress_label=self.stress_label)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FloatingTransientResultRef":
        allowed = set(cls.__dataclass_fields__)
        extra = set(data) - allowed
        if extra:
            raise ProjectError(f"unknown floating transient result fields {sorted(extra)}")
        return cls(**dict(data))


_NATIVE_TRIANGULATION_BACKENDS = ("auto", "python", "native")


@dataclass
class Project:
    """A complete finite element model, before meshing."""

    name: str = "model"
    geometry: GeometryModel = field(default_factory=GeometryModel)
    materials: Dict[str, MaterialSpec] = field(default_factory=dict)
    material_ids: Dict[str, str] = field(default_factory=dict)
    plate_sections: Dict[str, PlateSection] = field(default_factory=dict)
    beam_sections: Dict[str, BeamSection] = field(default_factory=dict)
    face_sections: Dict[int, str] = field(default_factory=dict)
    edge_sections: Dict[int, str] = field(default_factory=dict)
    face_assignment_ids: Dict[int, str] = field(default_factory=dict)
    edge_assignment_ids: Dict[int, str] = field(default_factory=dict)
    # Canonical bindings.  The four dictionaries above remain materialized
    # compatibility views for established headless callers.
    section_assignments: Dict[str, SectionAssignment] = field(default_factory=dict)
    # Feature-independent structural ownership intent.  Geometry feature
    # replay may rebuild face topology/owners from its baseline; these exact
    # anchors deterministically restore explicit multi-face Sheets afterwards.
    sheet_join_intents: Dict[str, SheetJoinIntent] = field(default_factory=dict)
    supports: List[Support] = field(default_factory=list)
    masses: List[Mass] = field(default_factory=list)
    # Plates wetted by fluid; the target of wet pressures in a load case.
    wet_surfaces: List[WetSurface] = field(default_factory=list)
    # Reference points that stand for a set of lines, points or plates; the
    # target of connection loads in a load case.
    connections: List[Connection] = field(default_factory=list)
    load_cases: Dict[str, LoadCase] = field(default_factory=dict)
    combinations: Dict[str, Combination] = field(default_factory=dict)
    imperfections: List[Imperfection] = field(default_factory=list)
    refinements: List[Refinement] = field(default_factory=list)
    mesh_size_properties: Dict[str, Any] = field(default_factory=dict)
    generator_properties: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    element_order: str = "linear"
    # Document-level registries.  They are additive to the established
    # headless fields above, so existing scripts remain source-compatible.
    document_id: str = field(default_factory=lambda: str(uuid4()))
    units: UnitProfile = field(default_factory=unit_profile)
    coordinate_systems: Dict[str, CoordinateSystem] = field(
        default_factory=lambda: {"global": GLOBAL_COORDINATES}
    )
    regions: RegionRegistry = field(default_factory=RegionRegistry)
    output_requests: Dict[str, OutputRequest] = field(default_factory=dict)
    analyses: Dict[str, AnalysisDefinition] = field(default_factory=dict)
    mesh_records: Dict[str, MeshRecord] = field(default_factory=dict)
    jobs: Dict[str, JobRecord] = field(default_factory=dict)
    artifacts: Dict[str, ArtifactRef] = field(default_factory=dict)
    # Submodel definitions and runs (``anyfem.model.submodels``).  Outside the
    # numerical model hash: adding or editing one stales no job of this model.
    presentation: Dict[str, Any] = field(default_factory=dict)
    submodels: Dict[str, Any] = field(default_factory=dict)
    submodel_runs: Dict[str, Any] = field(default_factory=dict)
    target_size: float | None = None
    seeding_overrides: Dict[int, int] = field(default_factory=dict)
    native_mesh_settings: NativeMeshSettings | None = None
    native_triangulation_backend: str = "auto"
    # Imported analyses can be mesh-native and therefore intentionally have
    # no fabricated geometry topology behind their group references.
    mesh_only: bool = False
    imported_format: str | None = None
    imported_semantics_artifact_id: str | None = None
    # Compatibility recovery is persisted document intent, not session state.
    # A v1--v6 file with the historic detached-feature corruption keeps its
    # exact topology as one checksummed frozen feature and archives the broken
    # records here for diagnostics.  Geometry editing may be disabled while
    # assignments and analyses remain usable; ``read_only_reason`` is reserved
    # for an unresolved/invalid recovery that must fail closed entirely.
    archived_feature_histories: List[Dict[str, Any]] = field(default_factory=list)
    compatibility_diagnostics: List[str] = field(default_factory=list)
    geometry_editing_disabled_reason: str | None = None
    read_only_reason: str | None = None
    # Appended so established positional Project arguments remain stable.
    shell_formulation_policy: ShellFormulationPolicy = field(
        default_factory=ShellFormulationPolicy.current_default
    )
    # Appended application binding for raw owner records without a region field.
    # Established positional arguments and owner record types stay unchanged.
    geometry_attachment_regions: Dict[EntityRef, RegionRef] = field(default_factory=dict)
    # Appended: applied floating TRANSIENT results (artifact references + provenance; see FloatingTransientResultRef).
    floating_transient_results: Dict[str, FloatingTransientResultRef] = field(default_factory=dict)
    # Appended: saved reusable wind turbine load definitions (immutable WindTurbineLoad records keyed by id).  Only a
    # floating TRANSIENT run consumes one (selected by name); standard static solves never read them.
    wind_turbine_loads: Dict[str, WindTurbineLoad] = field(default_factory=dict)
    mesh_numbering: MeshNumbering = field(default_factory=MeshNumbering)
    # Appended: drawing-only plate thickness side overrides, keyed by Sheet name
    # or Sheet ID, valued centre/front/back/auto.  Sheets without an entry use
    # the automatic interpretation (``application.thickness_side``).  Entries
    # naming no current Sheet are inert and are not saved.
    drawing_thickness_sides: Dict[Any, str] = field(default_factory=dict)
    # Method of the panel buckling check, of ``panel_buckling.METHODS``; no part of the model, its mesh or its results.
    panel_check_method: str = "rp-c201"
    _singleton_region_cache: Dict[object, str] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _singleton_region_cache_size: int = field(
        default=-1, init=False, repr=False, compare=False
    )
    _last_mesh_preparation: Dict[str, Any] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _mesh_preparation_cache: Any = field(
        default=None, init=False, repr=False, compare=False
    )

    _mesh_preparation_qualification: Any = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        self.document_id = str(self.document_id)
        if not isinstance(self.shell_formulation_policy, ShellFormulationPolicy):
            raise TypeError("shell_formulation_policy must be a ShellFormulationPolicy")
        self.set_native_triangulation_backend(self.native_triangulation_backend)
        self.coordinate_systems.setdefault("global", GLOBAL_COORDINATES)
        for name in self.materials:
            self.material_ids.setdefault(
                name, str(uuid5(NAMESPACE_URL, f"{self.document_id}:material:{name}"))
            )
        for case in self.load_cases.values():
            case._region_factory = self.singleton_region

    def infer_existing_sheet_join_intents(self) -> tuple[SheetJoinIntent, ...]:
        """Adopt losslessly replayable explicit multi-face owners only."""

        inferred = infer_sheet_join_intents(
            self.geometry, document_id=self.document_id
        )
        for identifier, intent in inferred.items():
            self.sheet_join_intents.setdefault(identifier, intent)
        return tuple(inferred.values())

    def add_sheet_join_intent(self, intent: SheetJoinIntent) -> SheetJoinIntent:
        """Register exact structural Sheet ownership intent by stable UUID."""

        if not isinstance(intent, SheetJoinIntent):
            raise TypeError("add_sheet_join_intent expects a SheetJoinIntent")
        if intent.id in self.sheet_join_intents:
            raise ProjectError(f"duplicate Sheet Join intent ID {intent.id!r}")
        self.sheet_join_intents[intent.id] = intent
        return intent

    def remove_sheet_join_intent(self, intent_id: str) -> SheetJoinIntent:
        try:
            return self.sheet_join_intents.pop(str(intent_id))
        except KeyError:
            raise ProjectError(
                f"no Sheet Join intent with ID {intent_id!r}"
            ) from None

    def reapply_sheet_join_intents(self) -> tuple[int, ...]:
        """Rebuild explicit multi-face ownership from exact persistent anchors."""

        return reapply_sheet_join_intents(
            self.geometry, self.sheet_join_intents.values()
        )

    def sheet_join_intent_problems(self) -> tuple[str, ...]:
        """Return read-only diagnostics for unsatisfied structural joins."""

        return sheet_join_intent_problems(
            self.geometry, self.sheet_join_intents.values()
        )

    def regenerate_geometry_features(self, registry=None):
        """Regenerate features and Sheet ownership as one atomic project edit."""
        from anygeometry.features import RegenerationReport
        from .feature_bindings import (
            _stage_feature_project, _rebind_feature_attachments,
            _attribute_snapshot, _restore_attributes,
        )
        working_project = _stage_feature_project(self)
        report = working_project._regenerate_geometry_features_detached(registry)
        if report.success:
            try:
                _rebind_feature_attachments(working_project, report.replacements, previous_geometry=self.geometry)
                after_attributes = _attribute_snapshot(working_project)
            except (GeometryError, ValueError, KeyError) as error:
                return RegenerationReport(False, report.features, (), diagnostic=str(error))
            self.geometry.restore_design(working_project.geometry.design_snapshot())
            _restore_attributes(self, after_attributes)
        return report

    def _regenerate_geometry_features_detached(self, registry=None, *, appended_feature_ids=()):
        """Regenerate an already-detached project without another clone.

        Command staging owns the surrounding project clone. Keeping that fact
        explicit avoids serializing large generated geometry twice while the
        public method above remains atomic for direct callers.
        """

        from anygeometry.features import RegenerationReport

        if registry is None:
            from ..geometry_features import anyfem_feature_registry

            registry = anyfem_feature_registry()
        # This project belongs to command staging; any failure discards it.
        # Only explicitly identified new additive features may consume its
        # topology directly. Existing edits keep ANYgeometry's atomic path.
        report = self.geometry.regenerate_features_detached(
            registry,appended_feature_ids=appended_feature_ids
        )
        if not report.success:
            return report
        try:
            from ..generator_properties import reapply_generator_properties
            reapply_generator_properties(self)
            reapply_sheet_join_intents(
                self.geometry, self.sheet_join_intents.values()
            )
        except (GeometryError, ValueError) as error:
            return RegenerationReport(
                False,
                report.features,
                (),
                diagnostic=(
                    "feature regeneration could not restore structural Sheet "
                    f"ownership: {error}"
                ),
            )
        return report

    def singleton_region(
        self,
        ref: EntityRef,
        *,
        _output_anchors: Mapping[EntityRef, object] | None = None,
    ) -> RegionRef:
        """Return the hidden persistent region backing a legacy direct ref."""

        anchor: object = (
            (_output_anchors or {}).get(ref, ref)
            if _output_anchors is not None
            else self._feature_output_anchors().get(ref, ref)
        )
        self._refresh_singleton_region_cache()
        cached = self._singleton_region_cache.get(anchor)
        if cached is not None and cached in self.regions:
            return RegionRef(cached)
        anchor_key = (
            f"feature:{anchor.feature_id}:{anchor.output_key}:{anchor.kind}"
            if all(hasattr(anchor, name) for name in ("feature_id", "output_key", "kind"))
            else f"entity:{ref.kind}:{ref.id}"
        )
        region = Region(
            id=str(
                uuid5(
                    NAMESPACE_URL,
                    f"{self.document_id}:singleton:{anchor_key}",
                )
            ),
            name=f"scope_{ref.kind}_{ref.id}",
            domain=RegionDomain.GEOMETRY,
            entity_kind=ref.kind,
            definition=ManualRegion((anchor,)),
            hidden=True,
        )
        self.regions.add(region)
        self._singleton_region_cache[anchor] = region.id
        self._singleton_region_cache_size = len(self.regions)
        return RegionRef(region.id)

    def adopt_geometry_attachment_regions(self) -> None:
        """Bind legacy raw records only through exact owner output provenance."""
        if self.mesh_only:
            return
        records = (*self.imperfections, *self.refinements)
        references = {item.ref for item in records if isinstance(getattr(item, "ref", None), EntityRef)}
        self.geometry_attachment_regions = {
            reference: region for reference, region in self.geometry_attachment_regions.items()
            if reference in references
        }
        anchors = self._feature_output_anchors()
        for item in records:
            reference = getattr(item, "ref", None)
            if not isinstance(reference, EntityRef) or reference in self.geometry_attachment_regions:
                continue
            current = self.geometry.resolve_ref(reference)
            if len(current) == 1 and current[0] in anchors:
                self.geometry_attachment_regions[reference] = self.singleton_region(current[0], _output_anchors=anchors)

    def raw_geometry_attachment_region(self, item) -> RegionRef | None:
        """Raw-record bindings never override another record sharing its cache."""
        if isinstance(item, (Imperfection, Refinement)):
            return self.geometry_attachment_regions.get(item.ref)
        return None

    def resolve_geometry_attachment(self, reference: EntityRef) -> tuple[EntityRef, ...]:
        """Resolve a raw authored cache through its durable scope or lineage."""
        if self.mesh_only:
            return (reference,)
        region = self.geometry_attachment_regions.get(reference)
        if region is None:
            return tuple(self.geometry.resolve_ref(reference))
        return tuple(self.regions.resolve(region.id, geometry=self.geometry,
            feature_resolver=lambda anchor: self.geometry.features.resolve(anchor, self.geometry)))

    def _feature_output_anchors(self) -> dict[EntityRef, object]:
        """Current topology-to-design map, built once by bulk assignments."""

        try:
            from anygeometry.features import FeatureOutputRef
        except ImportError:  # pragma: no cover - coordinated package floor
            return {}
        anchors: dict[EntityRef, object] = {}
        for feature in getattr(self.geometry.features, "records", ()):
            for key, output in feature.outputs.items():
                anchors[output] = FeatureOutputRef(
                    feature.feature_id, key, output.kind
                )
        return anchors

    def _refresh_singleton_region_cache(self) -> None:
        if self._singleton_region_cache_size == len(self.regions):
            return
        self._singleton_region_cache.clear()
        for region in self.regions:
            definition = region.definition
            if (
                region.hidden
                and isinstance(definition, ManualRegion)
                and len(definition.anchors) == 1
            ):
                self._singleton_region_cache.setdefault(
                    definition.anchors[0], region.id
                )
        self._singleton_region_cache_size = len(self.regions)

    def add_coordinate_system(self, system: CoordinateSystem) -> CoordinateSystem:
        if system.id in self.coordinate_systems:
            raise ProjectError(f"duplicate coordinate-system ID {system.id!r}")
        if any(item.name == system.name for item in self.coordinate_systems.values()):
            raise ProjectError(f"coordinate system {system.name!r} already exists")
        self.coordinate_systems[system.id] = system
        return system

    def add_analysis(self, analysis: AnalysisDefinition) -> AnalysisDefinition:
        if analysis.id in self.analyses:
            raise ProjectError(f"duplicate analysis ID {analysis.id!r}")
        missing = sorted(
            set(analysis.output_request_ids).difference(self.output_requests)
        )
        if missing:
            raise ProjectError(
                f"analysis {analysis.name!r} references missing output request(s) "
                f"{missing}"
            )
        self.analyses[analysis.id] = analysis
        return analysis

    def add_output_request(self, request: OutputRequest) -> OutputRequest:
        """Register one immutable, canonically region-scoped output request."""

        if request.id in self.output_requests:
            raise ProjectError(f"duplicate output-request ID {request.id!r}")
        if request.region.id not in self.regions:
            raise ProjectError(
                f"output request {request.label!r} references missing region "
                f"{request.region.id!r}"
            )
        self.output_requests[request.id] = request
        return request

    def update_output_request(self, request: OutputRequest) -> OutputRequest:
        """Replace one immutable request without changing its stable UUID."""

        if request.id not in self.output_requests:
            raise ProjectError(f"unknown output-request ID {request.id!r}")
        if request.region.id not in self.regions:
            raise ProjectError(
                f"output request {request.label!r} references missing region "
                f"{request.region.id!r}"
            )
        self.output_requests[request.id] = request
        return request

    def remove_output_request(
        self, request_id: str, *, cascade: bool = False
    ) -> OutputRequest:
        """Remove a request, rejecting or detaching dependent analyses."""

        identifier = str(request_id)
        try:
            request = self.output_requests[identifier]
        except KeyError:
            raise ProjectError(f"unknown output-request ID {identifier!r}") from None
        dependents = tuple(
            analysis
            for analysis in self.analyses.values()
            if identifier in analysis.output_request_ids
        )
        if dependents and not cascade:
            raise ProjectError(
                f"output request {request.label!r} is used by analysis/analyses "
                f"{[item.name for item in dependents]}; detach it first"
            )
        if cascade:
            for analysis in dependents:
                self.analyses[analysis.id] = replace(
                    analysis,
                    output_request_ids=tuple(
                        value
                        for value in analysis.output_request_ids
                        if value != identifier
                    ),
                )
        del self.output_requests[identifier]
        return request

    def output_request_provenance(self, analysis_id: str) -> tuple[dict, ...]:
        """Return requested metadata only; this never creates result fields."""

        try:
            analysis = self.analyses[str(analysis_id)]
        except KeyError:
            raise ProjectError(f"unknown analysis ID {analysis_id!r}") from None
        values: list[dict] = []
        for request_id in analysis.output_request_ids:
            try:
                request = self.output_requests[request_id]
            except KeyError:
                raise ProjectError(
                    f"analysis {analysis.name!r} references missing output request "
                    f"{request_id!r}"
                ) from None
            values.append(request.to_dict())
        return tuple(values)

    def add_mesh_record(self, mesh: MeshRecord) -> MeshRecord:
        if mesh.id in self.mesh_records:
            raise ProjectError(f"duplicate mesh record ID {mesh.id!r}")
        self.mesh_records[mesh.id] = mesh
        return mesh

    def add_job(self, job: JobRecord) -> JobRecord:
        if job.id in self.jobs:
            raise ProjectError(f"duplicate job ID {job.id!r}")
        self.jobs[job.id] = job
        return job

    def add_artifact(self, artifact: ArtifactRef) -> ArtifactRef:
        if artifact.id in self.artifacts:
            raise ProjectError(f"duplicate artifact ID {artifact.id!r}")
        self.artifacts[artifact.id] = artifact
        return artifact

    # ------------------------------------------------------------------
    # wind turbine load definitions (dynamic; consumed only by floating transients)
    # ------------------------------------------------------------------
    def add_wind_turbine_load(self, load: WindTurbineLoad) -> WindTurbineLoad:
        if not isinstance(load, WindTurbineLoad):
            raise TypeError("add_wind_turbine_load expects a WindTurbineLoad")
        if load.id in self.wind_turbine_loads:
            raise ProjectError(f"duplicate wind turbine load ID {load.id!r}")
        if any(item.name == load.name for item in self.wind_turbine_loads.values()):
            raise ProjectError(f"wind turbine load {load.name!r} already exists")
        self.wind_turbine_loads[load.id] = load
        return load

    def replace_wind_turbine_load(self, load: WindTurbineLoad) -> WindTurbineLoad:
        """Replace one immutable record without changing its stable ID."""
        if not isinstance(load, WindTurbineLoad):
            raise TypeError("replace_wind_turbine_load expects a WindTurbineLoad")
        if load.id not in self.wind_turbine_loads:
            raise ProjectError(f"unknown wind turbine load ID {load.id!r}")
        if any(item.name == load.name and item.id != load.id for item in self.wind_turbine_loads.values()):
            raise ProjectError(f"wind turbine load {load.name!r} already exists")
        self.wind_turbine_loads[load.id] = load
        return load

    def remove_wind_turbine_load(self, load_id: str) -> WindTurbineLoad:
        try:
            return self.wind_turbine_loads.pop(str(load_id))
        except KeyError:
            raise ProjectError(f"unknown wind turbine load ID {load_id!r}") from None

    def wind_turbine_load(self, key: str) -> WindTurbineLoad:
        """One saved turbine load by ID or by name."""
        if key in self.wind_turbine_loads:
            return self.wind_turbine_loads[key]
        for item in self.wind_turbine_loads.values():
            if item.name == key:
                return item
        raise ProjectError(f"no wind turbine load named or identified by {key!r}")

    # ------------------------------------------------------------------
    # materials and sections
    # ------------------------------------------------------------------
    def add_material(self, material: MaterialSpec) -> MaterialSpec:
        self.materials[material.name] = material
        self.material_ids.setdefault(material.name, str(uuid4()))
        return material

    def add_plate_section(
        self, name: str, thickness: float, material: str, *, id: str | None = None
    ) -> PlateSection:
        self._require_material(material)
        section = PlateSection(
            name=name,
            thickness=thickness,
            material=material,
            **({"id": id} if id is not None else {}),
        )
        self.plate_sections[name] = section
        return section

    def add_beam_section(self, section: BeamSection) -> BeamSection:
        self._require_material(section.material)
        self.beam_sections[section.name] = section
        return section

    # ------------------------------------------------------------------
    # assignment
    # ------------------------------------------------------------------
    def _ensure_plate_ownership(self, face_ids: Iterable[int]) -> tuple[int, ...]:
        """Give unowned assigned faces persistent Part/Sheet topology.

        Each independently authored plate starts as its own Sheet.  Sharing a
        B-rep edge establishes geometric adjacency, not a promise that both
        faces have a coherent structural orientation.  Engineers can join
        compatible faces explicitly; assignment must never guess and create
        an invalid multi-face Sheet.
        """

        geometry = self.geometry
        owned_faces = {
            face_use.face_id for face_use in geometry.face_uses.values()
        }
        pending = tuple(
            sorted(
                {
                    int(face_id)
                    for face_id in face_ids
                    if int(face_id) not in owned_faces
                }
            )
        )
        if not pending:
            return ()

        created: list[tuple[int, int]] = []
        try:
            for face_id in pending:
                sheet_id = geometry.add_sheet(
                    (face_id,),
                    name=f"assigned plate {face_id}",
                )
                created.append((sheet_id, geometry.sheets[sheet_id].part_id))
        except BaseException:
            for sheet_id, part_id in reversed(created):
                if sheet_id in geometry.sheets:
                    geometry.remove_sheet(sheet_id)
                if part_id in geometry.parts:
                    part = geometry.parts[part_id]
                    if not part.sheet_ids and not part.member_ids:
                        geometry.remove_part(part_id)
            raise
        return tuple(sheet_id for sheet_id, _part_id in created)

    def _ensure_beam_ownership(self, edge_ids: Iterable[int]) -> tuple[int, ...]:
        """Give each unowned section-bearing edge one persistent Member."""

        geometry = self.geometry
        owned_edges = {
            use.edge_id for use in geometry.member_edge_uses.values()
        }
        pending = tuple(
            sorted(
                {
                    int(edge_id)
                    for edge_id in edge_ids
                    if int(edge_id) not in owned_edges
                }
            )
        )
        created: list[tuple[int, int]] = []
        try:
            for edge_id in pending:
                member_id = geometry.add_member(
                    (edge_id,), name=f"assigned beam {edge_id}"
                )
                created.append((member_id, geometry.members[member_id].part_id))
        except BaseException:
            for member_id, part_id in reversed(created):
                if member_id in geometry.members:
                    geometry.remove_member(member_id)
                if part_id in geometry.parts:
                    part = geometry.parts[part_id]
                    if not part.sheet_ids and not part.member_ids:
                        geometry.remove_part(part_id)
            raise
        return tuple(member_id for member_id, _part_id in created)

    def assign_plate(self, face_id: int, section: str) -> None:
        """Give a plate its thickness and material.

        This established ID-based API now creates a hidden singleton region.
        The dictionaries remain immediately readable, while the region-backed
        record is the durable source of truth.
        """

        self._assign_many((face_id,), "plate", section)

    def assign_plates(self, face_ids: Iterable[int], section: str) -> None:
        self._assign_many(face_ids, "plate", section)

    def assign_plate_group(self, group: str, section: str) -> None:
        """Assign a plate section to every face in an ANYgeometry group."""

        self.geometry_group(group, kind="face")
        self.assign_plate_region(
            self._geometry_group_region(group, "face"),
            section,
            name=f"{section} on {group}",
        )

    def assign_beam(self, edge_id: int, section: str) -> None:
        """Turn a line into a beam member through a singleton region."""

        reference = self.geometry.entity_ref("edge", edge_id)
        self._assign_singleton(reference, "beam", section)

    def assign_beams(self, edge_ids: Iterable[int], section: str) -> None:
        self._assign_many(edge_ids, "beam", section)

    def assign_beam_group(self, group: str, section: str) -> None:
        """Assign a beam section to every edge in an ANYgeometry group."""

        self.geometry_group(group, kind="edge")
        self.assign_beam_region(
            self._geometry_group_region(group, "edge"),
            section,
            name=f"{section} on {group}",
        )

    def assign_plate_region(
        self,
        region: RegionRef,
        section: str,
        *,
        name: str | None = None,
        id: str | None = None,
    ) -> SectionAssignment:
        """Assign a plate section to a reusable geometry region."""

        return self._add_section_assignment(
            kind="plate", region=region, section=section, name=name, id=id
        )

    def assign_beam_region(
        self,
        region: RegionRef,
        section: str,
        *,
        name: str | None = None,
        id: str | None = None,
    ) -> SectionAssignment:
        """Assign a beam section to a reusable geometry region."""

        return self._add_section_assignment(
            kind="beam", region=region, section=section, name=name, id=id
        )

    def add_section_assignment(
        self, assignment: SectionAssignment
    ) -> SectionAssignment:
        """Add an already constructed canonical binding atomically."""

        # Preserve direct edits made through the historical dictionaries
        # before composing a new canonical record with them.
        self.resolve_section_assignments(strict=True)
        if assignment.id in self.section_assignments:
            raise ProjectError(f"duplicate section assignment ID {assignment.id!r}")
        self._require_section_id(assignment.kind, assignment.section_id)
        self._require_assignment_region(assignment)
        previous = self._section_compatibility_snapshot()
        self.section_assignments[assignment.id] = assignment
        try:
            self.resolve_section_assignments(strict=True, adopt_legacy=False)
        except BaseException:
            self.section_assignments.pop(assignment.id, None)
            self._restore_section_compatibility(previous)
            raise
        return assignment

    def remove_section_assignment(self, assignment_id: str) -> SectionAssignment:
        """Remove one binding and rebuild the compatibility maps."""

        try:
            assignment = self.section_assignments.pop(str(assignment_id))
        except KeyError:
            raise ProjectError(
                f"no section assignment with ID {assignment_id!r}"
            ) from None
        self.resolve_section_assignments(strict=False, adopt_legacy=False)
        return assignment

    def resolve_section_assignments(
        self, *, strict: bool = False, adopt_legacy: bool = True
    ) -> tuple[str, ...]:
        """Resolve canonical bindings and refresh legacy topology maps.

        Records are processed by stable UUID, so even an invalid overlapping
        document materializes the same diagnostic view on every machine.  An
        overlap never silently applies last-writer-wins: the lower UUID is
        retained only for inspection and the diagnostic blocks meshing/solve.
        """

        if self.mesh_only and not self.section_assignments:
            # Imported neutral meshes historically carry synthetic owner IDs
            # rather than ANYgeometry entities.  Keep that established map
            # until a mesh-aware canonical assignment is explicitly present.
            return ()
        if adopt_legacy:
            self._adopt_legacy_section_maps()

        face_sections: dict[int, str] = {}
        edge_sections: dict[int, str] = {}
        face_ids: dict[int, str] = {}
        edge_ids: dict[int, str] = {}
        owners: dict[tuple[str, int], SectionAssignment] = {}
        problems: list[str] = []
        stores = {
            "face": self.geometry.faces,
            "edge": self.geometry.edges,
        }
        candidate_cache = {
            kind: tuple(EntityRef(kind, identifier) for identifier in store)
            for kind, store in stores.items()
        }

        for assignment in sorted(
            self.section_assignments.values(), key=lambda item: item.id
        ):
            expected_kind = "face" if assignment.kind == "plate" else "edge"
            try:
                section_name = self._section_name(
                    assignment.kind, assignment.section_id
                )
                region = self.regions[assignment.region.id]
                if region.domain is not RegionDomain.GEOMETRY:
                    raise ProjectError(
                        "mesh-scoped section assignments require an active "
                        "immutable mesh"
                    )
                if region.entity_kind != expected_kind:
                    raise ProjectError(
                        f"{assignment.kind} assignment expects a {expected_kind} "
                        f"region, not {region.entity_kind!r}"
                    )
                store = stores[expected_kind]
                resolved = self.regions.resolve(
                    assignment.region.id,
                    geometry=self.geometry,
                    candidates=candidate_cache[expected_kind],
                    feature_resolver=lambda anchor: self.geometry.features.resolve(
                        anchor, self.geometry
                    ),
                )
                references = tuple(dict.fromkeys(resolved))
                if not references:
                    raise ProjectError(f"region {region.name!r} is empty")
                for reference in references:
                    if not isinstance(reference, EntityRef):
                        raise ProjectError(
                            f"region {region.name!r} resolved a non-geometry target"
                        )
                    if reference.kind != expected_kind or reference.id not in store:
                        raise ProjectError(
                            f"region {region.name!r} resolved invalid {reference}"
                        )
            except (KeyError, TypeError, ValueError) as error:
                problems.append(
                    f"section assignment {assignment.name!r} is unresolved: {error}"
                )
                continue

            for reference in sorted(references, key=lambda item: item.id):
                key = (expected_kind, int(reference.id))
                previous = owners.get(key)
                if previous is not None:
                    problems.append(
                        f"section assignments {previous.name!r} and "
                        f"{assignment.name!r} overlap on {expected_kind} "
                        f"{reference.id}"
                    )
                    continue
                owners[key] = assignment
                if expected_kind == "face":
                    face_sections[reference.id] = section_name
                    face_ids[reference.id] = assignment.id
                else:
                    edge_sections[reference.id] = section_name
                    edge_ids[reference.id] = assignment.id

        self.face_sections.clear()
        self.face_sections.update(face_sections)
        self.edge_sections.clear()
        self.edge_sections.update(edge_sections)
        self.face_assignment_ids.clear()
        self.face_assignment_ids.update(face_ids)
        self.edge_assignment_ids.clear()
        self.edge_assignment_ids.update(edge_ids)

        if not problems and not self.mesh_only:
            try:
                self._ensure_plate_ownership(face_sections)
                self._ensure_beam_ownership(edge_sections)
            except GeometryError as error:
                problems.append(f"structural ownership is invalid: {error}")

        result = tuple(problems)
        if strict and result:
            raise ProjectError("invalid section assignments:\n  - " + "\n  - ".join(result))
        return result

    def _add_section_assignment(
        self,
        *,
        kind: str,
        region: RegionRef,
        section: str,
        name: str | None,
        id: str | None,
    ) -> SectionAssignment:
        section_id = self._section_id(kind, section)
        assignment = SectionAssignment(
            kind=kind,  # type: ignore[arg-type]
            section_id=section_id,
            region=region,
            name=name or f"{self._section_name(kind, section_id)} assignment",
            **({"id": id} if id is not None else {}),
        )
        return self.add_section_assignment(assignment)

    def _assign_singleton(
        self,
        reference: EntityRef,
        kind: str,
        section: str,
        *,
        resolve_existing: bool = True,
        materialize: bool = True,
        output_anchors: Mapping[EntityRef, object] | None = None,
        legacy_by_region: dict[tuple[str, str], SectionAssignment] | None = None,
    ) -> SectionAssignment:
        if resolve_existing:
            self.resolve_section_assignments(strict=False)
        section_id = self._section_id(kind, section)
        materialized_ids = (
            self.face_assignment_ids
            if reference.kind == "face"
            else self.edge_assignment_ids
        )
        materialized = self.section_assignments.get(
            materialized_ids.get(reference.id, "")
        )
        if (
            materialized is not None
            and materialized.kind == kind
            and materialized.section_id == section_id
        ):
            # A prior singleton may have expanded through explicit geometry
            # replacement lineage.  Reapplying the same section to one of its
            # descendants is an idempotent legacy operation, not an overlap.
            return materialized
        # The materialized assignment is authoritative for reassignment.  A
        # feature executor may normalize a historical semantic output key on
        # reopen (for example ``face`` to ``face/0``); looking up a freshly
        # generated singleton region in that case would create a second scope
        # over the same topology and fail with an overlap instead of replacing
        # the section selected by the engineer.
        before_assignments = dict(self.section_assignments)
        if materialized is not None and materialized.legacy_singleton and self._divide_section_assignment(
                materialized, reference, materialized_ids, legacy_by_region):
            materialized = None
        materialized_singleton = (
            materialized
            if materialized is not None
            and materialized.legacy_singleton
            and materialized.kind == kind
            else None
        )
        region = (
            materialized_singleton.region
            if materialized_singleton is not None
            else self.singleton_region(reference, _output_anchors=output_anchors)
        )
        expected = "face" if kind == "plate" else "edge"
        if materialized_singleton is not None:
            existing = materialized_singleton
        elif legacy_by_region is not None:
            existing = legacy_by_region.get((kind, region.id))
        else:
            existing = next(
                (
                    item
                    for item in self.section_assignments.values()
                    if item.legacy_singleton
                    and item.kind == kind
                    and item.region == region
                ),
                None,
            )
        previous = self._section_compatibility_snapshot() if materialize else None
        old_record = existing
        if existing is None:
            assignment = SectionAssignment(
                kind=kind,  # type: ignore[arg-type]
                section_id=section_id,
                region=region,
                name=f"{section} on {expected} {reference.id}",
                legacy_singleton=True,
            )
        else:
            assignment = replace(
                existing,
                section_id=section_id,
                name=f"{section} on {expected} {reference.id}",
            )
        self.section_assignments[assignment.id] = assignment
        if legacy_by_region is not None:
            legacy_by_region[(kind, region.id)] = assignment
        if not materialize:
            return assignment
        try:
            self.resolve_section_assignments(strict=True, adopt_legacy=False)
        except BaseException:
            self.section_assignments.clear()
            self.section_assignments.update(before_assignments)
            assert previous is not None
            self._restore_section_compatibility(previous)
            raise
        return assignment

    def _divide_section_assignment(self, shared, reference, owners, by_region) -> bool:
        """Give each plate or edge part that an opening left its own assignment, when one of them gets another section.

        The parts of one plate have one assignment after the cut.  Changing that would change the section of all of them.
        """
        from .feature_bindings import left_by_opening

        parts = [identifier for identifier, owner in owners.items() if owner == shared.id]
        if len(parts) < 2 or not left_by_opening(self.geometry, reference.kind, parts):
            return False
        section = self._section_name(shared.kind, shared.section_id)
        del self.section_assignments[shared.id]
        if by_region is not None:
            by_region.pop((shared.kind, shared.region.id), None)
        for identifier in sorted(set(parts)-{reference.id}):
            region = self.singleton_region(EntityRef(reference.kind, identifier))
            own = SectionAssignment(kind=shared.kind, section_id=shared.section_id, region=region,
                                    name=f"{section} on {reference.kind} {identifier}", legacy_singleton=True)
            self.section_assignments[own.id] = own
            if by_region is not None:
                by_region[(shared.kind, region.id)] = own
        return True

    def _assign_many(
        self, identifiers: Iterable[int], kind: str, section: str
    ) -> None:
        entity_kind = "face" if kind == "plate" else "edge"
        references = tuple(
            dict.fromkeys(
                self.geometry.entity_ref(entity_kind, int(identifier))
                for identifier in identifiers
            )
        )
        if not references:
            return
        self._section_id(kind, section)
        self.resolve_section_assignments(strict=True)
        prior_assignments = dict(self.section_assignments)
        prior_regions = {region.id for region in self.regions}
        prior_maps = self._section_compatibility_snapshot()
        output_anchors = self._feature_output_anchors()
        legacy_by_region = {
            (item.kind, item.region.id): item
            for item in self.section_assignments.values()
            if item.legacy_singleton
        }
        try:
            for reference in references:
                self._assign_singleton(
                    reference,
                    kind,
                    section,
                    resolve_existing=False,
                    materialize=False,
                    output_anchors=output_anchors,
                    legacy_by_region=legacy_by_region,
                )
            self.resolve_section_assignments(strict=True, adopt_legacy=False)
            if kind == "plate":
                self._ensure_plate_ownership(reference.id for reference in references)
            else:
                self._ensure_beam_ownership(reference.id for reference in references)
        except BaseException:
            self.section_assignments.clear()
            self.section_assignments.update(prior_assignments)
            for region in tuple(self.regions):
                if region.id not in prior_regions:
                    self.regions.remove(region.id)
            self._singleton_region_cache_size = -1
            self._restore_section_compatibility(prior_maps)
            raise

    def _geometry_group_region(self, group: str, kind: str) -> RegionRef:
        anchor = GeometryGroupRef(group, kind)
        for region in self.regions:
            if (
                region.domain is RegionDomain.GEOMETRY
                and region.entity_kind == kind
                and isinstance(region.definition, ManualRegion)
                and region.definition.anchors == (anchor,)
            ):
                return RegionRef(region.id)
        region = Region(
            id=str(
                uuid5(
                    NAMESPACE_URL,
                    f"{self.document_id}:geometry-group:{kind}:{group}",
                )
            ),
            name=f"scope_{group}_{kind}",
            domain=RegionDomain.GEOMETRY,
            entity_kind=kind,
            definition=ManualRegion((anchor,)),
            hidden=True,
        )
        self.regions.add(region)
        return RegionRef(region.id)

    def _adopt_legacy_section_maps(self) -> None:
        """Fold direct compatibility-dictionary edits into singleton records."""

        for kind, entity_kind, values, identifiers in (
            (
                "plate",
                "face",
                self.face_sections,
                self.face_assignment_ids,
            ),
            (
                "beam",
                "edge",
                self.edge_sections,
                self.edge_assignment_ids,
            ),
        ):
            store = (
                self.geometry.faces if entity_kind == "face" else self.geometry.edges
            )
            keys_by_assignment: dict[str, list[int]] = {}
            for key, assignment_id in identifiers.items():
                keys_by_assignment.setdefault(assignment_id, []).append(key)
            # Commands written against the historical dictionaries remove the
            # value but cannot know about the new canonical registry.  A cached
            # assignment UUID whose value disappeared is an explicit deletion.
            for assignment in tuple(self.section_assignments.values()):
                if assignment.kind != kind or not assignment.legacy_singleton:
                    continue
                keys = keys_by_assignment.get(assignment.id, ())
                present = [values[key] for key in keys if key in values]
                if keys and not present:
                    try:
                        section_name = self._section_name(
                            assignment.kind, assignment.section_id
                        )
                        region = self.regions[assignment.region.id]
                        assignment_targets = self.regions.resolve(
                            assignment.region.id,
                            geometry=self.geometry,
                            candidates=tuple(
                                EntityRef(entity_kind, identifier)
                                for identifier in store
                            ),
                            feature_resolver=lambda anchor: (
                                self.geometry.features.resolve(
                                    anchor, self.geometry
                                )
                            ),
                        )
                        carried = tuple(
                            target.id
                            for target in assignment_targets
                            if isinstance(target, EntityRef)
                            and target.kind == entity_kind
                            and values.get(target.id) == section_name
                        )
                    except (KeyError, TypeError, ValueError):
                        carried = ()
                    if carried:
                        for key in keys:
                            identifiers.pop(key, None)
                        for key in carried:
                            identifiers[key] = assignment.id
                        continue
                    self.section_assignments.pop(assignment.id, None)
                    for key in keys:
                        identifiers.pop(key, None)
                    continue
                if present:
                    names = set(present)
                    if len(names) == 1:
                        try:
                            section_id = self._section_id(kind, present[0])
                        except ProjectError:
                            continue
                        if assignment.section_id != section_id:
                            self.section_assignments[assignment.id] = replace(
                                assignment, section_id=section_id
                            )

            for identifier, section_name in sorted(tuple(values.items())):
                assignment_id = identifiers.get(identifier)
                assignment = (
                    self.section_assignments.get(assignment_id)
                    if assignment_id is not None
                    else None
                )
                try:
                    requested_section_id = self._section_id(kind, section_name)
                except ProjectError:
                    if assignment is not None:
                        # A section label was edited while the compatibility
                        # cache still held its former label.  The UUID-backed
                        # canonical record is authoritative in that case.
                        continue
                    raise
                if assignment is not None:
                    try:
                        assigned_name = self._section_name(
                            assignment.kind, assignment.section_id
                        )
                    except ProjectError:
                        assigned_name = None
                    if assigned_name == section_name:
                        continue
                if identifier not in store:
                    # A feature-backed singleton may still be cached under its
                    # previous materialized ID.  Its assignment UUID above is
                    # enough to retain and rematerialize it at the new output.
                    if assignment is not None and assignment.legacy_singleton:
                        continue
                    continue
                reference = EntityRef(entity_kind, int(identifier))
                region = self.singleton_region(reference)
                candidate_id = assignment_id or str(
                    uuid5(
                        NAMESPACE_URL,
                        f"{self.document_id}:{entity_kind}-assignment:{identifier}",
                    )
                )
                if candidate_id in self.section_assignments:
                    candidate_id = str(uuid4())
                record = SectionAssignment(
                    id=candidate_id,
                    kind=kind,  # type: ignore[arg-type]
                    section_id=requested_section_id,
                    region=region,
                    name=f"{section_name} on {entity_kind} {identifier}",
                    legacy_singleton=True,
                )
                self.section_assignments[record.id] = record
                identifiers[int(identifier)] = record.id

    def _section_id(self, kind: str, value: str) -> str:
        sections = self.plate_sections if kind == "plate" else self.beam_sections
        if value in sections:
            return str(sections[value].id)
        for section in sections.values():
            if section.id == str(value):
                return str(section.id)
        label = "plate" if kind == "plate" else "beam"
        raise ProjectError(f"no {label} section named or identified by {value!r}")

    def _section_name(self, kind: str, section_id: str) -> str:
        sections = self.plate_sections if kind == "plate" else self.beam_sections
        for name, section in sections.items():
            if section.id == str(section_id):
                return name
        label = "plate" if kind == "plate" else "beam"
        raise ProjectError(
            f"{label} section UUID {section_id!r} does not exist"
        )

    def _require_section_id(self, kind: str, section_id: str) -> None:
        self._section_name(kind, section_id)

    def _require_assignment_region(self, assignment: SectionAssignment) -> Region:
        try:
            region = self.regions[assignment.region.id]
        except (KeyError, ValueError) as error:
            raise ProjectError(
                f"section assignment uses missing region {assignment.region.id!r}: "
                f"{error}"
            ) from None
        expected = "face" if assignment.kind == "plate" else "edge"
        if (
            region.domain is RegionDomain.GEOMETRY
            and region.entity_kind != expected
        ):
            raise ProjectError(
                f"{assignment.kind} assignment requires a {expected} region"
            )
        return region

    def _section_compatibility_snapshot(self) -> tuple[dict, dict, dict, dict]:
        return (
            dict(self.face_sections),
            dict(self.edge_sections),
            dict(self.face_assignment_ids),
            dict(self.edge_assignment_ids),
        )

    def _restore_section_compatibility(
        self, snapshot: tuple[dict, dict, dict, dict]
    ) -> None:
        for target, values in zip(
            (
                self.face_sections,
                self.edge_sections,
                self.face_assignment_ids,
                self.edge_assignment_ids,
            ),
            snapshot,
        ):
            target.clear()
            target.update(values)

    def geometry_group(
        self, name: str, *, kind: str | None = None
    ) -> tuple[EntityRef, ...]:
        """Resolve one semantic geometry group, optionally by entity kind."""

        if name not in self.geometry.groups:
            raise ProjectError(f"no geometry group named {name!r}")
        references = self.geometry.group(name)
        if kind is not None:
            references = tuple(item for item in references if item.kind == kind)
        if not references:
            detail = "entities" if kind is None else f"{kind} entities"
            raise ProjectError(f"geometry group {name!r} has no {detail}")
        return references

    @property
    def beam_edges(self) -> List[int]:
        return sorted(self.edge_sections)

    def _plate_tolerance(self, face_id: int) -> float:
        """Largest distance from a plate at which a point counts as on it."""

        import numpy as np

        bounds = self.geometry.conservative_face_bounds(face_id)
        extent = 1.0 if bounds is None else float(np.linalg.norm(np.asarray(bounds[3:]) - np.asarray(bounds[:3])))
        return self.geometry.tolerance.effective_surface_residual(extent)

    def _beam_attached_faces(
        self, edge_id: int, samples: Any, near: Any = None
    ) -> tuple[tuple[int, ...], Any]:
        """Faces that define a beam's section frame (first one wins), and where they were found if not at the middle of the line.

        Faces that use the line come first (sorted); a line that is not part
        of any face topology takes the faces its midpoint lies on within the
        geometry's surface tolerance. ``near`` may give the faces to look at
        for a point: all that can hold it, so that the answer, where the full
        search has one, is the same.

        For a curved line that is the middle of the straight line between its
        ends. The face found there stands if it holds any of the points tried
        along the curve; its ends and its exact middle are not among them,
        because a face often only crosses there. If it holds none, or no
        face was found, the curve takes the face that it follows farthest
        from its own middle outwards, counted in steps, on the better side
        (a joint between two faces may be there). A face that crosses or
        touches the curve there is as a rule lost at the first step. A face
        that cannot tell whether it holds the middle of the curve is left out
        there; for any other point, and in the first search, that is an
        error, as for a straight line. If there is none, the first answer
        stands. The point where a face was found is returned if the middle of
        the curve is not on it.
        """

        import numpy as np

        face_ids = tuple(sorted(self.geometry.faces_using_edge(int(edge_id))))
        if face_ids:
            return face_ids, None

        def held(point: Any, faces: Any) -> list[int]:
            attached: list[int] = []
            for face_id in sorted(faces):
                _point, _uv, distance = self.geometry.project_to_face(
                    face_id, point
                )
                if float(distance) <= self._plate_tolerance(face_id):
                    attached.append(int(face_id))
            return attached

        def nearby(point: Any) -> Any:
            return self.geometry.faces if near is None else near(point)

        midpoint = 0.5 * (samples[0] + samples[-1])
        found = tuple(held(midpoint, nearby(midpoint)))
        if type(self.geometry.edges[int(edge_id)].curve) is Straight:
            return found, None
        steps = (0.0004, 0.002, 0.01, 0.05, 0.2, 0.35, 0.45)
        middle, *points = np.asarray(self.geometry.sample_edge(int(edge_id), np.asarray(
            (0.5, *(0.5 - step for step in steps), *(0.5 + step for step in steps), 0.02, 0.08, 0.23, 0.39, 0.58, 0.74, 0.91, 0.98))), dtype=float)
        old = found, None if held(middle, found[:1]) else midpoint
        if found and any(held(point, found[:1]) for point in points):
            return old
        faces = []
        for face_id in nearby(middle):
            try:
                faces += held(middle, (face_id,))
            except (GeometryError, ArithmeticError, TypeError, ValueError):
                continue
        reach: dict[int, int] = {}
        for side in (points[:len(steps)], points[len(steps):2 * len(steps)]):
            follow = faces
            for count, point in enumerate(side, 1):
                follow = held(point, follow) if follow else follow
                reach.update((face_id, max(count, reach.get(face_id, 0))) for face_id in follow)
                if len(faces) == 1:          # nothing to choose between
                    break
        if reach:
            return tuple(sorted(reach, key=lambda face_id: (-reach[face_id], face_id))), None
        return old

    def _beam_middle(self, edge_id: int, samples: Any) -> Any:
        """The point in the middle of a beam line; ``samples`` starts and ends with its ends."""

        import numpy as np

        if type(self.geometry.edges[edge_id].curve) is Straight:
            return 0.5 * (samples[0] + samples[-1])
        return np.asarray(self.geometry.sample_edge(edge_id, np.asarray((0.5,))), dtype=float)[0]

    def _beam_plate_normal(self, face_id: int, edge_id: int, samples: Any, point: Any = None) -> Any:
        """Unit normal of a plate at the middle of a beam line on it, or at a point of the plate.

        Where it is that of the middle of the plate's surface, as on every flat plate, the answer is that one, to the last bit.
        The point is given for a beam whose own middle is not on the plate. If there is no normal at the place, as at the tip of a
        cone, a beam that is not an edge of the plate takes that of the middle of the surface.

        The tip of a cone is told by its distance from the axis: by rounding, its local coordinates can be beside it, and rounding
        would then choose the normal. No other surface is asked, as it can be smooth where it ends in a point.
        """

        import numpy as np

        geometry = self.geometry
        face = geometry.faces[face_id]
        surface = face.parameterization if face.parameterization is not None else face.surface
        normals = _oriented_normals()
        flat = normals.flat_face_normal(geometry, face_id)
        if flat is not None:
            return flat
        centre = np.asarray(geometry.face_normal(face_id, 0.5, 0.5), dtype=float)
        edge_of_plate = face_id in geometry.faces_using_edge(edge_id)
        cone = face.surface if type(face.surface) is Cone else surface
        if type(cone) is Cone:
            away = (self._beam_middle(edge_id, samples) if point is None else point) - cone.origin
            if float(np.linalg.norm(away - float(away @ cone.axis) * cone.axis)) <= self._plate_tolerance(face_id):
                if not edge_of_plate:
                    return centre
                raise ProjectError(f"beam line {edge_id}: plate face {face_id} has no single normal at the line, which is on the tip of its "
                                   "cone; give the section a web direction")
        folds = surface is None or isinstance(surface, (CoonsSurface, RuledSurface))
        try:
            if folds:           # the local normal turns over where the coordinates fold, as at an inward corner
                place = self._beam_middle(edge_id, samples) if point is None else point
                normal = normals.oriented_face_normal(geometry, face_id, *geometry.face_local_uv(face_id, place))
            elif point is None:
                normal = self._plate_normal_at_line(face_id, edge_id, None)
            else:
                uv = geometry.face_local_uv(face_id, point)
                normal = np.asarray(geometry.face_normal_many(face_id, [uv])[0], dtype=float)
                if not np.all(np.isfinite(normal)):
                    raise GeometryError("no finite normal")
        except (GeometryError, AttributeError, TypeError, ValueError) as reason:
            try:
                if folds:
                    raise reason
                # a surface without local coordinates of a point can still have a nearest one
                _point, uv, _distance = geometry.project_to_face(
                    face_id, self._beam_middle(edge_id, samples) if point is None else point)
                normal = np.asarray(geometry.face_normal(face_id, *uv), dtype=float)
            except (GeometryError, AttributeError, TypeError, ValueError) as error:
                if not edge_of_plate:
                    return centre
                raise ProjectError(
                    f"beam line {edge_id}: cannot evaluate the normal of plate face {face_id} at the line ({reason.__cause__ or reason}); "
                    "give the section a web direction"
                ) from error
        try:        # the centre has rounding of its own, so the two are compared as calculated in one way too
            same = np.asarray(geometry.face_normal_many(face_id, [(0.5, 0.5)])[0], dtype=float)
        except (GeometryError, AttributeError, TypeError, ValueError):
            same = centre
        return centre if min(float(np.max(np.abs(normal - middle))) for middle in (same, centre)) <= 1.0e-9 else normal

    def beam_direction_as_before(self, edge_id: int) -> bool:
        """Whether a web direction taken from a plate is that of the program before it was taken at the beam.

        That came from the normal in the middle of the first plate at the edge or, for any other line, at the middle of the straight
        line between its ends; for a line without a plate it did not change. The directions are compared square to the beam, as they
        are used: two normals can give one web. False also where it cannot be told.
        """

        import numpy as np

        try:
            samples = np.asarray(self.geometry.sample_edge(int(edge_id), np.asarray((0.0, 1.0))), dtype=float)
            faces, point = self._beam_attached_faces(int(edge_id), samples)
            if not faces:
                return True
            before = faces
            if not self.geometry.faces_using_edge(int(edge_id)):
                chord = 0.5 * (samples[0] + samples[-1])
                before = [face for face in sorted(self.geometry.faces)
                          if float(self.geometry.project_to_face(face, chord)[2]) <= self._plate_tolerance(face)]
            axis = (samples[-1] - samples[0]) / float(np.linalg.norm(samples[-1] - samples[0]))
            free = np.eye(3)[int(np.argmin(np.abs(axis)))]

            def web(normal: Any) -> Any:        # as in _beam_section_frame_parts
                for given in (normal, free):
                    across = given - float(given @ axis) * axis
                    if float(np.linalg.norm(across)) > 1.0e-12:
                        break
                return across / float(np.linalg.norm(across))

            old = np.asarray(self.geometry.face_normal(before[0], 0.5, 0.5), dtype=float) if before else free
            now = self._beam_plate_normal(faces[0], int(edge_id), samples, point)
            return float(np.max(np.abs(web(now) - web(old)))) <= 1.0e-9
        except (GeometryError, ArithmeticError, AttributeError, TypeError, ValueError):
            return False

    def beam_section_frame(self, edge_id: int, *, near: Any = None) -> tuple[Any, Any, Any]:
        """Return unit beam-axis, local-y and local-z vectors for one line.

        Local z is the web direction. By default it follows the first attached
        plate's normal at the middle of the line; Front/Back and the section's
        axial rotation are then applied deterministically. An explicit
        ``web_direction`` remains the advanced override for beam-only models.
        A line has one direction, also when it is curved.
        """

        axis, local_y, local_z, _side, _faces = self._beam_section_frame_parts(
            int(edge_id), near
        )
        return axis, local_y, local_z

    def _beam_section_frame_parts(
        self, edge_id: int, near: Any = None
    ) -> tuple[Any, Any, Any, Any, tuple[int, ...] | None]:
        """Frame plus the unrotated stiffener side and the attached faces.

        The side vector is local z after Front/Back but before the axial
        rotation. Attached faces are ``None`` when an explicit web direction
        made the face search unnecessary.
        """

        import numpy as np

        section = self.beam_section_of(int(edge_id))
        samples = np.asarray(
            self.geometry.sample_edge(int(edge_id), np.asarray((0.0, 1.0))),
            dtype=float,
        )
        axis = samples[-1] - samples[0]
        axis_length = float(np.linalg.norm(axis))
        if axis_length <= 0.0:
            raise ProjectError(f"beam line {edge_id} has zero length")
        axis /= axis_length

        face_ids: tuple[int, ...] | None = None
        if section.web_direction is not None:
            local_z = np.asarray(section.web_direction, dtype=float)
        else:
            face_ids, point = self._beam_attached_faces(int(edge_id), samples, near)
            if face_ids:
                local_z = self._beam_plate_normal(face_ids[0], int(edge_id), samples, point)
            else:
                # A free beam still needs a stable frame. Choose the global
                # direction least parallel to its axis.
                candidates = np.eye(3)
                local_z = candidates[
                    int(np.argmin(np.abs(candidates @ axis)))
                ]

        local_z = local_z - float(local_z @ axis) * axis
        length = float(np.linalg.norm(local_z))
        if length <= 1.0e-12 and section.web_direction is None:
            # A beam that pierces a shell can have its midpoint on that shell
            # while its axis is parallel to the shell normal.  The shell is a
            # connection target, not a usable section-frame reference.  Fall
            # back to the same deterministic global direction as a free beam;
            # an explicit, invalid web direction remains an actionable error.
            candidates = np.eye(3)
            local_z = candidates[int(np.argmin(np.abs(candidates @ axis)))]
            local_z = local_z - float(local_z @ axis) * axis
            length = float(np.linalg.norm(local_z))
        if length <= 1.0e-12:
            raise ProjectError(
                f"beam section {section.name!r} web direction is parallel to line {edge_id}"
            )
        local_z /= length
        if section.attachment_side == "back":
            local_z *= -1.0
        side = local_z.copy()
        angle = np.deg2rad(float(section.rotation_deg))
        if angle:
            local_z = (
                local_z * np.cos(angle)
                + np.cross(axis, local_z) * np.sin(angle)
            )
            local_z /= float(np.linalg.norm(local_z))
        local_y = np.cross(local_z, axis)
        local_y /= float(np.linalg.norm(local_y))
        return axis, local_y, local_z, side, face_ids

    def _beam_plate_face(self, edge_id: int) -> int | None:
        """The plate a beam stands on, for the automatic offset.

        Owner contract 2026-11-24: only topology or a declaration names the
        plate, never a geometric search.

        1. A face that uses the line as an edge (first in sorted order: the
           face that also defines the default web direction).
        2. Otherwise a declared plate: ``member_on_face`` attachments of the
           line's members with exact evidence, connect intent and the whole
           member range (lowest face ID if several).  Other declarations are
           ignored.  The declaration is trusted as stored; keeping it true
           after geometry edits is the geometry model's witness contract.

        ``None`` (no half thickness) for a free, undeclared line.
        """

        geometry = self.geometry
        face_ids = sorted(geometry.faces_using_edge(int(edge_id)))
        if face_ids:
            return int(face_ids[0])
        declared: set[int] = set()
        for member_id in geometry.members_using_edge(int(edge_id)):
            for attachment_id in geometry.attachments_for_member(member_id):
                attachment = geometry.attachments[attachment_id]
                span = attachment.member_range
                if (
                    str(attachment.kind) == "member_on_face"
                    and str(attachment.target_kind) == "face"
                    and int(attachment.target_id) in geometry.faces
                    and str(attachment.evidence) == "exact"
                    and str(attachment.connection_intent) == "connect"
                    and min(span.start, span.end) == 0.0
                    and max(span.start, span.end) == 1.0
                ):
                    declared.add(int(attachment.target_id))
        return min(declared) if declared else None

    def _plate_normal_at_line(
        self, face_id: int, edge_id: int, normals: Dict[int, Any] | None
    ) -> Any:
        """Analytic unit normal of a plate where a beam line stands on it.

        Planar faces: the constant normal (cached per call).  A NURBS edge
        that bounds the face on the face's own support: the edge's chart
        point at its middle.  Other surfaces: the closest local coordinates of
        the line's midpoint.  A surface that cannot be located there (for
        example a NURBS face reached by a section trim or a declared interior
        line, where ANYgeometry has no point inversion yet) raises
        :class:`ProjectError` instead of guessing a normal.
        """

        import numpy as np

        geometry = self.geometry
        if normals is not None and face_id in normals:
            return normals[face_id]
        face = geometry.faces[int(face_id)]
        evaluable = (
            face.parameterization if face.parameterization is not None else face.surface
        )
        planar = type(evaluable).__name__ == "Plane"
        try:
            if planar:
                uv = (0.5, 0.5)
            else:
                uv = None
                if face.parameterization is None and int(face_id) in geometry.faces_using_edge(int(edge_id)):
                    uv = _middle_on_support(geometry.edges[int(edge_id)].curve, face.surface)
                if uv is None:
                    midpoint = np.asarray(
                        geometry.sample_edge(int(edge_id), np.asarray((0.5,))),
                        dtype=float,
                    )[0]
                    uv = geometry.face_local_uv(int(face_id), midpoint)
                uv = _off_the_tip(evaluable, uv)
            normal = np.asarray(
                geometry.face_normal_many(int(face_id), [uv])[0], dtype=float
            )
        except (GeometryError, AttributeError, TypeError, ValueError) as error:
            raise ProjectError(
                f"automatic offset of beam line {edge_id}: cannot evaluate the "
                f"normal of plate face {face_id} at the line ({error}); "
                "use a manual or centerline offset, with a web direction"
            ) from error
        if not np.all(np.isfinite(normal)):
            raise ProjectError(
                f"automatic offset of beam line {edge_id}: plate face {face_id} "
                "has no finite normal at the line; use a manual or centerline offset, with a web direction"
            )
        if planar and normals is not None:
            normals[face_id] = normal
        return normal

    def _beam_plate(
        self, edge_id: int, normals: Dict[int, Any] | None = None
    ) -> tuple[float, Any] | None:
        """``(half thickness, unit normal at the line)`` of the named plate.

        ``None`` when no plate is named (see :meth:`_beam_plate_face`) or the
        plate has no section yet.  Evaluated before the section frame, so an
        unlocatable plate refuses with :class:`ProjectError` first.
        """

        face_id = self._beam_plate_face(int(edge_id))
        if face_id is None:
            return None
        name = self.face_sections.get(face_id)
        if name is None or name not in self.plate_sections:
            return None
        normal = self._plate_normal_at_line(face_id, int(edge_id), normals)
        return 0.5 * float(self.plate_sections[name].thickness), normal

    def _stiffener_side_half_thickness(
        self, edge_id: int, side: Any, plate: tuple[float, Any]
    ) -> Any:
        """Half thickness along the plate normal on the stiffener side.

        The plate normal is used as is (not projected on the beam chord).  The
        side follows the unrotated web direction; a web in the plate's plane
        takes Front (+normal) or Back (-normal).
        """

        half, normal = plate
        facing = float(normal @ side)
        if abs(facing) > 1.0e-9:
            if facing < 0.0:
                normal = -normal
        elif self.beam_section_of(int(edge_id)).attachment_side == "back":
            normal = -normal
        return half * normal

    def beam_offset_vector(self, edge_id: int) -> tuple[float, float, float]:
        """Neutral-axis offset from the line attached to the plate.

        ``automatic``: the profile foot stands on the attached plate's surface,
        so the offset is the profile centroid in the section frame plus half
        the plate thickness along the plate normal on the stiffener side
        (owner decision 2026-11-24). ``manual``: the explicit eccentricity
        along local z. ``centerline``: zero.
        """

        return self._beam_offset_vector(int(edge_id), None)

    def _beam_offset_vector(
        self, edge_id: int, normals: Dict[int, Any] | None
    ) -> tuple[float, float, float]:
        """``beam_offset_vector`` with an optional shared plate-normal cache."""

        import numpy as np

        section = self.beam_section_of(int(edge_id))
        if section.offset_mode == "centerline":
            return (0.0, 0.0, 0.0)
        if section.offset_mode == "automatic":
            plate = self._beam_plate(int(edge_id), normals)
            _axis, local_y, local_z, side, _faces = self._beam_section_frame_parts(
                int(edge_id)
            )
            y, z = section.centroid_from_attachment()
            vector = y * local_y + z * local_z
            if plate is not None:
                vector = vector + self._stiffener_side_half_thickness(
                    int(edge_id), side, plate
                )
        else:
            _axis, _local_y, local_z = self.beam_section_frame(int(edge_id))
            vector = float(section.eccentricity) * local_z
        return tuple(float(value) for value in np.asarray(vector, dtype=float))

    @property
    def beam_offsets(self) -> Dict[int, float | tuple[float, float, float]]:
        """Non-zero neutral-axis offsets for assigned beam lines.

        Historical unrotated manual offsets remain scalars. Automatic,
        back-side or rotated attachment uses ANYmesher's exact vector form.
        """

        offsets: Dict[int, float | tuple[float, float, float]] = {}
        # Plate normals at the face centre, shared by the beams of one call.
        normals: Dict[int, Any] = {}
        for edge_id, name in self.edge_sections.items():
            if name not in self.beam_sections:
                continue
            section = self.beam_sections[name]
            if (
                section.offset_mode == "manual"
                and section.attachment_side == "front"
                and float(section.rotation_deg) == 0.0
            ):
                if section.eccentricity:
                    offsets[int(edge_id)] = float(section.eccentricity)
                continue
            vector = self._beam_offset_vector(int(edge_id), normals)
            if any(value != 0.0 for value in vector):
                offsets[int(edge_id)] = vector
        return offsets

    # ------------------------------------------------------------------
    # supports and loads
    # ------------------------------------------------------------------
    def add_support(self, support: Support) -> Support:
        if not self.mesh_only:
            self._require_entity(support.ref)
        if support.region is None:
            support = replace(support, region=self.singleton_region(support.ref))
        self.supports.append(support)
        return support

    def add_symmetry(
        self,
        ref: EntityRef,
        normal: str | Sequence[float],
        *,
        antisymmetric: bool = False,
        tolerance: float = 1.0e-6,
    ) -> Support:
        """Restrain a point, line or plate as a symmetry plane.

        Checks that the entity actually *lies* in the plane before adding the
        support.  A symmetry condition on an edge that runs across the plane
        rather than along it restrains the wrong degrees of freedom everywhere
        it touches, and the model still solves and still looks reasonable, so
        the mistake would otherwise surface as a stiffness that is merely a bit
        wrong.

        ``antisymmetric`` swaps to the complementary set, for a load that is
        antisymmetric about the plane.
        """

        from .attributes import _AXES, _symmetry_axis, antisymmetry, symmetry

        self._require_entity(ref)
        axis = _symmetry_axis(normal)
        self._require_in_plane(ref, _AXES[axis], axis, tolerance)
        build = antisymmetry if antisymmetric else symmetry
        return self.add_support(build(ref, axis))

    def _require_in_plane(
        self, ref: EntityRef, index: int, axis: str, tolerance: float
    ) -> None:
        points = self._entity_points(ref)
        spread = float(points[:, index].max() - points[:, index].min())
        if spread > tolerance:
            raise ProjectError(
                f"{ref} does not lie in a plane normal to {axis}: its "
                f"{axis} coordinate varies by {spread:.6g} m (from "
                f"{points[:, index].min():.6g} to {points[:, index].max():.6g}). "
                "A symmetry condition applies to the entities lying *in* the "
                "plane, not to those crossing it."
            )

    def _entity_points(self, ref: EntityRef) -> "np.ndarray":
        """Points along an entity, enough to tell whether it is planar.

        Faces are sampled through ANYgeometry's authoritative surface.  Looking
        only at the boundary would miss a curved or ruled interior whose edge
        happens to lie in the requested symmetry plane.
        """

        import numpy as np

        geometry = self.geometry
        if ref.kind == "vertex":
            return np.asarray([geometry.vertex_position(ref.id)], dtype=float)
        if ref.kind == "edge":
            return np.asarray(
                geometry.sample_edge(ref.id, np.linspace(0.0, 1.0, 9)),
                dtype=float,
            )
        if ref.kind == "face":
            parameters = np.linspace(0.0, 1.0, 5)
            return np.asarray(
                [
                    geometry.face_point(ref.id, float(u), float(v))
                    for u in parameters
                    for v in parameters
                ],
                dtype=float,
            )
        raise ProjectError(f"cannot take points of a {ref.kind}")

    def add_mass(self, mass: Mass) -> Mass:
        if not self.mesh_only:
            self._require_entity(mass.ref)
        if mass.region is None:
            mass = replace(mass, region=self.singleton_region(mass.ref))
        self.masses.append(mass)
        return mass

    def add_wet_surface(self, surface: WetSurface) -> WetSurface:
        """Mark plates as wet so wet pressures act on them."""

        if not self.mesh_only:
            self._require_entity(surface.ref)
        if surface.region is None:
            surface = replace(surface, region=self.singleton_region(surface.ref))
        self.wet_surfaces.append(surface)
        return surface

    def add_connection(self, connection: Connection) -> Connection:
        """Tie the selected geometry to one reference point.

        A load applied at the reference point (``LoadCase.add_connection_load``)
        acts on everything the connection ties together.  Names are unique so
        a load can be addressed by the connection's name as well as its id.
        """

        if not self.mesh_only:
            self._require_entity(connection.ref)
        if any(item.name == connection.name for item in self.connections):
            raise ProjectError(
                f"a connection named {connection.name!r} already exists"
            )
        if connection.region is None:
            connection = replace(
                connection, region=self.singleton_region(connection.ref)
            )
        self.connections.append(connection)
        return connection

    def connection_for(self, key: str) -> Connection:
        """A connection by id or, failing that, by its (unique) name."""

        for item in self.connections:
            if item.id == key:
                return item
        for item in self.connections:
            if item.name == key:
                return item
        raise ProjectError(f"no connection with id or name {key!r}")

    def connection_targets(self, connection: Connection, *, among: Sequence[EntityRef] | None = None) -> tuple[EntityRef, ...]:
        """The geometry entities a connection ties, resolved through its region.

        With ``among`` at least those of them; a selection by a rule is then asked for no others, which saves time.
        """

        if self.mesh_only:
            return (connection.ref,)
        if connection.region is None:
            return tuple(self.geometry.resolve_ref(connection.ref))
        geometry = self.geometry
        region = self.regions[connection.region.id]
        stores = {
            "vertex": geometry.vertices,
            "edge": geometry.edges,
            "face": geometry.faces,
        }
        return tuple(
            dict.fromkeys(
                self.regions.resolve(
                    region.id,
                    geometry=geometry,
                    candidates=tuple(
                        EntityRef(region.entity_kind, identifier)
                        for identifier in stores.get(region.entity_kind, {})
                    ) if among is None else tuple(item for item in among if item.kind == region.entity_kind),
                    feature_resolver=lambda anchor: geometry.features.resolve(
                        anchor, geometry
                    ),
                )
            )
        )

    def connection_reference_point(self, connection: Connection) -> "np.ndarray":
        """Where a connection's reference point is, from the geometry alone.

        ``centroid`` is the length-weighted centre of the selected lines, the
        area-weighted centre of selected plates and the mean of selected
        points; ``bounding_box`` the centre of their bounding box. The point is
        independent of the mesh, so remeshing never moves it.
        """

        if connection.reference == "point":
            return np.asarray(connection.reference_point, dtype=float).copy()
        if self.mesh_only:
            raise ProjectError(
                "an imported mesh has no geometry to place a connection's "
                "reference point; give it an explicit point"
            )
        geometry = self.geometry
        targets = self.connection_targets(connection)
        if not targets:
            raise ProjectError(
                f"connection {connection.name!r} resolves to nothing"
            )
        if connection.reference == "bounding_box":
            points = np.vstack([self._entity_points(ref) for ref in targets])
            return 0.5 * (points.min(axis=0) + points.max(axis=0))
        total = 0.0
        moment = np.zeros(3)
        for ref in targets:
            if ref.kind == "vertex":
                weight, centre = 1.0, geometry.vertex_position(ref.id)
            elif ref.kind == "edge":
                weight = float(geometry.edge_length(ref.id))
                # Uniform parameter is uniform arc length on every edge type.
                samples = np.asarray(
                    geometry.sample_edge(ref.id, (np.arange(32) + 0.5) / 32.0),
                    dtype=float,
                )
                centre = samples.mean(axis=0)
            else:
                grid = np.linspace(0.0, 1.0, 17)
                points = np.asarray(
                    [
                        [geometry.face_point(ref.id, float(u), float(v)) for v in grid]
                        for u in grid
                    ],
                    dtype=float,
                )
                du = points[1:, :-1] - points[:-1, :-1]
                dv = points[:-1, 1:] - points[:-1, :-1]
                cells = np.linalg.norm(np.cross(du, dv), axis=-1)
                midpoints = 0.25 * (
                    points[1:, :-1] + points[:-1, :-1] + points[1:, 1:] + points[:-1, 1:]
                )
                weight = float(cells.sum())
                centre = (cells[..., None] * midpoints).sum(axis=(0, 1)) / max(
                    weight, 1.0e-300
                )
            total += weight
            moment += weight * np.asarray(centre, dtype=float)
        if total <= 0.0:
            raise ProjectError(
                f"connection {connection.name!r} selects nothing with a size"
            )
        return moment / total

    def add_load_case_series(
        self,
        name: str,
        times: Sequence[float],
        *,
        template: str | LoadCase | None = None,
        builder: Callable[[LoadCase, float, int], None] | None = None,
        parameters: Mapping[str, float] | None = None,
        digits: int | None = None,
    ) -> List[LoadCase]:
        """Create one load case per time step, for a quasi-static sequence.

        Each case is named ``"<name>_<step>"`` (zero-padded), carries its
        ``time`` and the shared ``parameters``, and is evaluated by its own
        equations -- so a pressure expression in ``t`` yields a different load
        at every step. The loads of each case come from ``template`` (an
        existing case, copied) and/or ``builder(case, time, step)``, called
        once per new case to add loads that depend on the step.

        Because stiffness does not change between steps, the cases can be
        solved together with one factorization
        (:func:`anyfem.solve.solve_linear_static_many`).
        """

        times = [float(t) for t in times]
        if not times:
            raise ProjectError("a load case series needs at least one time step")
        if not all(np.isfinite(times)):
            raise ProjectError("load case series times must be finite")
        if template is None and builder is None:
            raise ProjectError(
                "a load case series needs a template case or a builder"
            )
        source = None
        if template is not None:
            source = (
                template
                if isinstance(template, LoadCase)
                else self.load_cases.get(template)
            )
            if source is None:
                raise ProjectError(f"no load case named {template!r}")
        width = digits if digits is not None else len(str(len(times) - 1))
        names = [f"{name}_{index:0{width}d}" for index in range(len(times))]
        clashes = [item for item in names if item in self.load_cases]
        if clashes:
            raise ProjectError(
                f"load case(s) {clashes[:3]} already exist; remove them or "
                "choose another series name"
            )
        created: List[LoadCase] = []
        try:
            for index, (case_name, time) in enumerate(zip(names, times)):
                case = self.load_case(case_name)
                if source is not None:
                    case.point_loads[:] = list(source.point_loads)
                    case.pressures[:] = list(source.pressures)
                    case.line_loads[:] = list(source.line_loads)
                    case.surface_tractions[:] = list(source.surface_tractions)
                    case.wet_pressures[:] = list(source.wet_pressures)
                    case.connection_loads[:] = list(source.connection_loads)
                    case.gravity = (
                        None if source.gravity is None else np.array(source.gravity)
                    )
                    case.gravity_coordinate_system_id = (
                        source.gravity_coordinate_system_id
                    )
                    case.follower_pressure = source.follower_pressure
                    for key, value in source.parameters.items():
                        case.set_parameter(key, value)
                for key, value in (parameters or {}).items():
                    case.set_parameter(key, value)
                case.set_time(time)
                case.series = name
                case.step = index
                case.number = None  # a step is numbered by its step
                created.append(case)
                if builder is not None:
                    builder(case, time, index)
        except BaseException:
            for case in created:
                self.load_cases.pop(case.name, None)
            raise
        return created

    def load_case(self, name: str = "default") -> LoadCase:
        """Fetch a load case, creating it on first use."""

        if name not in self.load_cases:
            self.load_cases[name] = LoadCase(
                name=name,
                _region_factory=self.singleton_region,
                number=1
                + max(
                    (
                        item.number or 0
                        for item in self.load_cases.values()
                        if item.series is None
                    ),
                    default=0,
                ),
            )
        case = self.load_cases[name]
        case._region_factory = self.singleton_region
        return case

    # ------------------------------------------------------------------
    # load series: shared loads with envelopes, one derived step per time
    # ------------------------------------------------------------------
    @staticmethod
    def _series_times(times: Sequence[float]) -> tuple[float, ...]:
        try:
            values = tuple(float(item) for item in times)
        except (TypeError, ValueError):
            raise ProjectError("series times must be numbers") from None
        if not values:
            raise ProjectError("a load series needs at least one time step")
        if not all(np.isfinite(values)):
            raise ProjectError("series times must be finite")
        if any(b <= a for a, b in zip(values, values[1:])):
            raise ProjectError("series times must increase")
        return values

    @staticmethod
    def series_step_names(name: str, count: int) -> List[str]:
        """``name_000`` ... for ``count`` steps, zero-padded to a common width."""

        width = len(str(max(count - 1, 0)))
        return [f"{name}_{index:0{width}d}" for index in range(count)]

    def add_load_series(
        self,
        name: str,
        times: Sequence[float],
        *,
        parameters: Mapping[str, float] | None = None,
    ) -> LoadCase:
        """A load case that covers a whole time history, with one step per time.

        Loads added to the returned case (point, line, pressure, wet pressure,
        connection ...) are stored **once**.  Each load may carry an
        :class:`~anyloads.Envelope` saying from which case or time to which it
        acts and how its strength varies, so a load that spans all of a 600
        step record is one object, and a pulse between steps 20 and 300 is one
        object with a window.  The steps (``name_000`` ...) are derived cases
        that take the definition's loads evaluated at their own time; they are
        what is solved and are never edited.  The definition itself is not
        solvable.
        """

        times = self._series_times(times)
        if name in self.load_cases:
            raise ProjectError(f"a load case named {name!r} already exists")
        case = self.load_case(name)
        case.times = times
        try:
            for key, value in (parameters or {}).items():
                case.set_parameter(key, value)
            self.expand_load_series(name)
        except BaseException:
            self.remove_load_series(name)
            raise
        return case

    def series_children(self, name: str) -> List[LoadCase]:
        """The derived steps of a load series definition, in step order."""

        children = [
            case for case in self.load_cases.values() if case.parent == name
        ]
        return sorted(children, key=lambda case: case.step or 0)

    def expand_load_series(self, name: str) -> List[LoadCase]:
        """(Re)create the derived steps of a definition from its times."""

        parent = self.load_cases.get(name)
        if parent is None or parent.times is None:
            raise ProjectError(f"{name!r} is not a load series definition")
        for child in self.series_children(name):
            del self.load_cases[child.name]
        names = self.series_step_names(name, len(parent.times))
        clashes = [item for item in names if item in self.load_cases]
        if clashes:
            raise ProjectError(
                f"load case(s) {clashes[:3]} already exist; rename them or the series"
            )
        children = []
        for index, (step_name, time) in enumerate(zip(names, parent.times)):
            child = LoadCase(
                name=step_name,
                id=str(uuid5(NAMESPACE_URL, f"{parent.id}:step:{index}")),
                parent=name,
                series=name,
                step=index,
                time=time,
                number=index + 1,
                _region_factory=self.singleton_region,
            )
            self.load_cases[step_name] = child
            children.append(child)
        return children

    def remove_load_series(self, name: str) -> List[LoadCase]:
        """Remove a definition and its steps; returns everything removed."""

        removed = list(self.series_children(name))
        for child in removed:
            self.load_cases.pop(child.name, None)
        parent = self.load_cases.pop(name, None)
        return ([parent] if parent is not None else []) + removed

    def resolve_case(self, case: LoadCase) -> LoadCase:
        """The case to build from: a step becomes its definition's loads at its time.

        Any other case is returned as it is.  The result of resolving a step is
        a view: it shares the definition's load lists and must not be edited.
        """

        if case.parent is None:
            return case
        parent = self.load_cases.get(case.parent)
        if parent is None or parent.times is None:
            raise ProjectError(
                f"load case {case.name!r} belongs to the load series "
                f"{case.parent!r}, which no longer exists"
            )
        from copy import copy

        view = copy(parent)
        view.name = case.name
        view.id = case.id
        view.time = case.time
        view.step = case.step
        view.number = case.number
        view.series = parent.name
        view.parent = None
        view.times = None
        view._window_times = parent.times
        view.parameters = {**parent.parameters, **case.parameters}
        return view

    def add_combination(
        self, name: str, factors: Mapping[str, float]
    ) -> Combination:
        """Define a factored sum of load cases."""

        unknown = sorted(set(factors) - set(self.load_cases))
        if unknown:
            raise ProjectError(
                f"combination {name!r} references undefined load case(s) "
                f"{unknown}"
            )
        combination = Combination(name=name, factors=dict(factors))
        self.combinations[name] = combination
        return combination

    def add_imperfection(self, imperfection: Imperfection) -> Imperfection:
        self._require_entity(imperfection.ref)
        self.imperfections.append(imperfection)
        return imperfection

    # ------------------------------------------------------------------
    # meshing controls
    # ------------------------------------------------------------------
    def add_refinement(self, refinement: Refinement) -> Refinement:
        """Ask for smaller elements in one region."""

        if refinement.ref is not None:
            self._require_entity(refinement.ref)
        self.refinements.append(refinement)
        return refinement

    def set_element_order(self, order: str) -> str:
        """Choose Q4 and 2-node beams, or Q8 and 3-node beams."""

        if order not in ELEMENT_ORDERS:
            raise ProjectError(
                f"unknown element order {order!r}; expected one of "
                f"{', '.join(ELEMENT_ORDERS)}"
            )
        self.element_order = order
        return order

    def set_native_mesh_settings(
        self, settings: NativeMeshSettings | None
    ) -> NativeMeshSettings | None:
        """Persist native controls after enforcing model-bound handle identity."""

        if settings is not None:
            if "native_backend" in dict(settings.parameters):
                raise ProjectError(
                    "native_backend is a project-level setting; remove it from "
                    "NativeMeshSettings.parameters"
                )
            try:
                seam_policy_of(settings)
            except StructuralPreparationError as error:
                raise ProjectError(str(error)) from error
            for control in settings.controls:
                if "native_backend" in dict(control.parameters):
                    raise ProjectError(
                        "native_backend is a project-level setting; remove it from "
                        f"control {control.control_id!r} parameters"
                    )
            foreign = [
                handle
                for handle in settings.handles
                if handle.model_id != self.geometry.model_id
            ]
            if foreign:
                raise ProjectError(
                    "native mesh controls contain an entity handle from another "
                    f"geometry model: {foreign[0]}"
                )
        self.native_mesh_settings = settings
        return settings

    def set_native_triangulation_backend(self, backend: str) -> str:
        """Set the constrained-triangulation implementation selector."""

        if not isinstance(backend, str) or backend not in _NATIVE_TRIANGULATION_BACKENDS:
            expected = ", ".join(_NATIVE_TRIANGULATION_BACKENDS)
            raise ProjectError(
                f"native triangulation backend must be one of {expected}; got {backend!r}"
            )
        self.native_triangulation_backend = backend
        return backend

    # ------------------------------------------------------------------
    # meshing
    # ------------------------------------------------------------------
    def mesh_session(self, path=None):
        """Open a headless publication session, optionally at an existing project file."""
        from ..mesh_session import ProjectMeshSession
        return ProjectMeshSession(self, path)

    def automatic_source_mesh_candidate(self, strategy, order, *, updating=False):
        """Whether linear Automatic should preserve omitted shell controls for the owner."""
        if strategy != "auto" or order != "linear" or self.beam_edges:
            return False
        geometry = self.geometry
        if geometry.members or geometry.junctions or geometry.attachments:
            return False
        if updating:
            from ..mesh_general_update import SCHEMA
            parent = self.mesh_records.get(self.mesh_numbering.active_mesh_id)
            baseline = parent.summary.get("regional_baseline") if parent else None
            if baseline and baseline.get("schema") == SCHEMA:
                # Preserve omission of source-owner defaults during preview. The
                # planner still proves that the edited geometry can be updated.
                return True
        # A shared edge excludes independent regeneration, but can still
        # require full generation with live transfer for the entire fan.
        if geometry.faces and source_publication_required(geometry):
            return True
        try:
            import anymesher.regional_source_faces as source_faces
        except ModuleNotFoundError as error:
            if error.name != "anymesher.regional_source_faces":
                raise
            return False
        classify = getattr(source_faces, "independent_source_faces", None)
        staged_trim = getattr(source_faces, "active_source_trim", None)
        return ((staged_trim is not None and staged_trim(geometry))
                or (classify is not None and classify(geometry)))

    def mesh_members(self) -> set[int]:
        """Structural members with a beam section on at least one edge; the others are not meshed."""
        return {member_id for edge_id in self.beam_edges for member_id in self.geometry.members_using_edge(edge_id)}

    def extract_mesh_closure(self, **options):
        """The detached working model a mesh is prepared on: every plate and Sheet, and the beams."""
        geometry = self.geometry
        handles = [geometry.handle(kind, identifier) for kind, identifiers in (
            ("face", geometry.faces), ("edge", self.beam_edges), ("sheet", geometry.sheets),
            ("member", self.mesh_members())) for identifier in sorted(identifiers)]
        return extract_model_closure(geometry, handles, include_structural_closure=True, include_features=False, **options)

    def generate_mesh(self, target_size: float | None = None, **options) -> Mesh:
        """Mesh every plate, plus every line carrying a beam.

        For linear Automatic use strategy="auto", order="linear". Omit
        geometry_approximation_error to inherit the stored bound or let the
        owner resolve it. A finite positive bound is in model length units,
        independent of target_size. A source proof refusal stops generation.

        Takes the keyword options of :meth:`_generate_mesh_once` (documented there).  Automatic keeps its
        route unchanged; only when that route refuses with the exact global-seed element-limit refusal
        (``StructuredElementLimitExceeded``) on a linear model with a non-planar face does Automatic rerun
        the same request as ``strategy='quad_first'`` with the model's stored seam policy.  The fallback is
        recorded in ``mesh.hybrid_diagnostics['automatic_fallback']``; if it fails too, its error carries
        the original refusal as context and a note.

        "Non-planar" is ANYfem's support-class classification (:func:`classify_curved_support`): a face whose
        support is not a ``Plane``.  A geometrically flat face on a curved support class (for example a flat
        ``CoonsSurface``) therefore counts as curved and falls back too (owner decision 2026-11-24).  The rerun
        is not tried with ``MeshAutomationOptions(strict_method=True)``, and it gets only the automation time
        budget the refused pass left.

        Any pass with beams that the mesher refuses is tried once more without the helper edges at shared points, see
        :mod:`anyfem.seam_retry`; ``structural_preparation['seam_retry']`` of its record then says so.
        """

        import anymesher.errors

        from ..seam_retry import with_seam_retry

        # An ANYmesher without the typed refusal cannot report it, so Automatic stays exactly as it was.
        StructuredElementLimitExceeded = getattr(anymesher.errors, "StructuredElementLimitExceeded", None)
        if StructuredElementLimitExceeded is None or not self._automatic_fallback_applies(options):
            return with_seam_retry(self, self._generate_mesh_once, target_size, options)

        started = perf_counter()
        try:
            return with_seam_retry(self, self._generate_mesh_once, target_size, options)
        except StructuredElementLimitExceeded as refusal:
            from ..structural_preparation import seam_policy_of

            record = {
                "requested": "auto",
                "selected": "quad_first",
                "reason": str(refusal),
                "estimated": refusal.estimated,
                "maximum": refusal.maximum,
                "refusal_seconds": perf_counter() - started,
                "seam_policy": seam_policy_of(self.native_mesh_settings),
            }
            retry = dict(options, strategy="quad_first")
            # Automatic admits only layout_policy='existing', so it carries no choice for quad_first: the rerun
            # takes quad_first's own default (stored layout_policy, else adaptive), as an explicit request would.
            retry.pop("layout_policy", None)
            check = options.get("cancellation_check")
            if check is not None:
                check("automatic quad-first fallback")
            automation = options.get("automation")
            if getattr(automation, "max_seconds", None) is not None:
                # One request, one recovery budget: measured after the callback, the rerun gets only what is left.
                remaining = automation.max_seconds - (perf_counter() - started)
                if remaining <= 0.0:
                    refusal.add_note("Automatic did not fall back to quad_first: the automation time budget is spent")
                    raise
                retry["automation"] = replace(automation, max_seconds=remaining)
            try:
                mesh = with_seam_retry(self, self._generate_mesh_once, target_size, retry)
            except BaseException as error:
                error.add_note(f"Automatic fell back to quad_first after: {refusal}")
                raise
        diagnostics = getattr(mesh, "hybrid_diagnostics", None)
        if isinstance(diagnostics, dict):
            diagnostics["automatic_fallback"] = record
        self._last_mesh_execution["automatic_fallback"] = record
        return mesh

    def _automatic_fallback_applies(self, options) -> bool:
        """Whether this request is Automatic, linear, on a model with a non-planar face (owner decision A)."""

        settings = self.native_mesh_settings
        strategy = options.get("strategy")
        automation = options.get("automation")
        if getattr(automation, "strict_method", False) is True:  # invalid objects reach the mesh API's TypeError
            return False  # "use only the selected method": no other method is tried
        if not strategy:  # None or "": resolved from the stored settings, as in _generate_mesh_once
            backend = None if settings is None else getattr(settings.backend, "value", settings.backend)
            if backend not in (None, "automatic", "auto"):
                return False
        elif strategy != "auto":
            return False
        order = options.get("order") or (
            self.element_order if settings is None else settings.element_order)
        if order != "linear":
            return False
        from ..mesh_curved_update import classify_curved_support

        # Non-planar means a support other than Plane, ANYfem's existing curved-support classification.
        return bool(classify_curved_support(self))

    def _current_divisions(
        self, edge_id: int, divisions: int, pinned: Iterable[int] = ()
    ) -> tuple[int, tuple[int, ...]]:
        """A pinned number of divisions, and the edges it is for now.

        An opening over the edge of a plate divides the edge.  The parts that are left keep the spacing, so the number goes
        down by the length in the opening.  A part in ``pinned`` has a number of its own, which goes first.  An edge that is gone without a successor is still refused by name.
        """
        from ..opening_loads import in_opening
        from .feature_bindings import left_by_opening

        def parts_of(edge: int) -> set[int]:
            return {ref.id for ref in self.geometry.resolve_ref(EntityRef("edge", edge)) if ref.kind == "edge"}

        if edge_id in self.geometry.edges:
            return divisions, (edge_id,)
        parts = [ref for ref in self.geometry.resolve_ref(EntityRef("edge", edge_id)) if ref.kind == "edge"]
        if not parts or len(parts) > 1 and not left_by_opening(self.geometry, "edge", [ref.id for ref in parts]):
            return divisions, (edge_id,)
        whole_edge = {ref.id for ref in parts}
        own = {part for other in map(int, pinned) if other != edge_id
               if (its := parts_of(other)) < whole_edge or its == whole_edge and other > edge_id for part in its}
        left = [ref.id for ref in parts if not in_opening(self, ref) and ref.id not in own]
        whole = sum(self.geometry.edge_length(ref.id) for ref in parts)
        share = sum(map(self.geometry.edge_length, left)) / whole if whole > 0. else 1.
        return max(1, round(divisions * share)), tuple(left)

    def _generate_mesh_once(
        self,
        target_size: float | None = None,
        *,
        overrides: Mapping[int, int] | None = None,
        seeding: Seeding | None = None,
        refinements: Iterable[Refinement] | None = None,
        order: str | None = None,
        strategy: str | None = None,
        structure_preference: str | None = None,
        quality_policy: Mapping[str, float] | None = None,
        certification_mode: str | None = None,
        geometry_approximation_error: float | None = None,
        mesh_controls: MeshControls | None = None,
        structured_controls: StructuredMeshControls | None = None,
        quad_options: object | None = None,
        layout_policy: str | None = None,
        quad_t3_minimum_angle: float | None = None,
        quad_t3_angle_action: str | None = None,
        automation: MeshAutomationOptions | None = None,
        mesh_for_buckling: bool | None = None,
        change_set: object | None = None,
        cancellation_check: Callable[[str], None] | None = None,
        _source_cancellation=None,
        _plan_handover=None,
        _seam_attempt=None,
        execution_policy: object | None = None,
        pool_lease: object | None = None,
    ) -> Mesh:
        """One meshing pass (see :meth:`generate_mesh`, which adds the Automatic fallback).

        ``mesh_for_buckling`` (off unless given or stored with the mesh settings) gives every plate panel that the
        buckling check accepts at least two rows of elements each way (see :mod:`anyfem.buckling_mesh`).

        ``refinements`` and ``order`` default to the project's own, so a script
        that sets them once does not have to repeat them at every call, and a
        one-off comparison can still override them here.

        ``execution_policy`` is execution-only (see :mod:`anyfem.mesh_execution`):
        it selects component-parallel meshing through ANYmesh's public parallel
        API for the whole-project hybrid route, is never serialized into the
        project and never affects any mesh hash.  ``pool_lease`` may carry an
        ANYmesh ``ParallelPoolLease`` for scripts that keep a warm pool; it is
        used in-process only and never transported into the Qt workbench.
        """

        # ``_plan_handover`` comes from a mesh job; see anyfem.plan_handover.
        self._last_mesh_execution: dict[str, object] = {
            "route": "serial",
            "workers": None,
            "reason": "selected meshing path runs serially",
        }
        from ..mesh_execution import MeshExecutionPolicy

        if execution_policy is not None and not isinstance(
            execution_policy, MeshExecutionPolicy
        ):
            raise ProjectError(
                "execution_policy must be a MeshExecutionPolicy "
                "(see anyfem.mesh_execution)"
            )

        if self.read_only_reason is not None:
            raise ProjectError(
                "geometry cannot be meshed while compatibility recovery is "
                f"blocked: {self.read_only_reason}"
            )
        ownership_problems = self.sheet_join_intent_problems()
        if ownership_problems:
            raise ProjectError(
                "structural Sheet ownership intent is unresolved:\n  - "
                + "\n  - ".join(ownership_problems)
            )
        feature_problems = self._feature_materialization_problems()
        if feature_problems:
            raise ProjectError(
                "geometry cannot be meshed:\n  - " + "\n  - ".join(feature_problems)
            )
        # Beam membership is a meshing input, so resolve region-backed
        # assignments before asking the mesher for its owner list.  Existing
        # but unresolved or overlapping bindings are unsafe and fail closed;
        # a project with no assignments at all may still be meshed for setup.
        self.resolve_section_assignments(strict=True)
        if not self.geometry.faces and not self.edge_sections:
            raise ProjectError(
                "nothing to mesh: the model has no plates and no beams"
            )
        explicit_curvilinear_controls = (mesh_controls is not None
            or structured_controls is not None or quad_options is not None
            or layout_policy is not None or seeding is not None
            or quad_t3_minimum_angle is not None or quad_t3_angle_action is not None)
        settings = self.native_mesh_settings
        resolved_size = (
            float(target_size)
            if target_size is not None
            else (
                float(settings.target_size)
                if settings is not None
                else (None if self.target_size is None else float(self.target_size))
            )
        )
        if resolved_size is None:
            raise ProjectError(
                "mesh target size is not set; pass target_size or store native mesh settings"
            )
        settings_backend = (
            None if settings is None else getattr(settings.backend, "value", settings.backend)
        )
        resolved_strategy = strategy or {
            None: "auto",
            "automatic": "auto",
            "mapped": "mapped",
            "native": "native",
            "quad_first": "quad_first",
            "smart_mapped": "smart_mapped",
        }.get(settings_backend, str(settings_backend))
        resolved_order = order or (
            self.element_order if settings is None else settings.element_order
        )
        # SmartMapped is an explicit public strategy that shares the quad-first
        # pipeline (options, layout policy, angle rule, admission); the owner
        # receives strategy="smart_mapped" instead of the quad-first "native".
        requested_curvilinear_strategy = resolved_strategy
        quad_pipeline_selected = resolved_strategy in ("quad_first", "smart_mapped")
        smart_mapped_selected = resolved_strategy == "smart_mapped"
        if quad_pipeline_selected:
            from ..quad_first import effective_quad_options
            from anymesher.quad.public_integration import QuadPublicUnsupported
            from anygeometry.entities import Face
            from anygeometry.surfaces import Cylinder, Plane

            if quad_options is None and settings is not None:
                quad_options = settings.to_dict()["parameters"].get("quad_options")
            quad_options = effective_quad_options(quad_options)
            if layout_policy is None:
                layout_policy = (
                    settings.to_dict()["parameters"].get("layout_policy", "adaptive")
                    if settings is not None else "adaptive"
                )
            if layout_policy not in ("existing", "adaptive"):
                raise ProjectError("layout_policy must be 'existing' or 'adaptive'")
            boundary_beams = [
                int(edge_id) for edge_id in self.beam_edges
                if self.geometry.faces_using_edge(int(edge_id))
            ]
            # Source-boundary bars share canonical source-edge stations. Linear
            # cylinders use the same identity-based merge as planar boundaries;
            # curved quadratic ownership remains outside the qualified scope.
            if boundary_beams and any(
                type(face) is not Face
                or face.parameterization is not None
                or not (
                    type(face.surface) is Plane
                    or (resolved_order == "linear" and type(face.surface) is Cylinder)
                )
                for edge_id in boundary_beams
                for face_id in self.geometry.faces_using_edge(edge_id)
                for face in (self.geometry.faces[face_id],)
            ):
                raise QuadPublicUnsupported(
                    "quad-first source-boundary edge beam ownership is unsupported: "
                    + ", ".join(str(edge_id) for edge_id in sorted(boundary_beams))
                )
            resolved_strategy = "smart_mapped" if smart_mapped_selected else "native"
        elif quad_options is not None:
            raise ProjectError(
                "quad_options requires strategy='quad_first' or 'smart_mapped'"
            )
        elif layout_policy not in (None, "existing"):
            raise ProjectError(
                "adaptive layout requires strategy='quad_first' or 'smart_mapped'"
            )
        parameters = {} if settings is None else dict(settings.parameters)
        seam_retry = None if _seam_attempt is None else _seam_attempt.record
        seam_policy = seam_policy_of(settings) if seam_retry is None else seam_retry["policy"]
        resolved_t3_angle = (
            quad_t3_minimum_angle if quad_t3_minimum_angle is not None
            else parameters.get("quad_t3_minimum_angle", 15.0)
        )
        resolved_t3_action = (
            quad_t3_angle_action if quad_t3_angle_action is not None
            else parameters.get("quad_t3_angle_action", "error")
        )
        # Requested thresholds survive an Automatic -> SmartMapped selection
        # below; for every other non-quad route they are reset as before.
        automatic_t3 = (resolved_t3_angle, resolved_t3_action)
        if quad_options is None:
            if (quad_t3_minimum_angle is not None or
                    quad_t3_angle_action is not None):
                raise ProjectError(
                    "quad triangle angle controls require strategy='quad_first' or 'smart_mapped'"
                )
            resolved_t3_angle, resolved_t3_action = 15.0, "error"
        controls = mesh_controls or MeshControls.from_settings(settings)
        structured_controls = (
            structured_controls
            or StructuredMeshControls.from_settings(settings)
        )
        resolved_certification = certification_mode or controls.certification_mode
        supported_parameters = {
            key: value
            for key, value in parameters.items()
            if key in {"recombine", "overlap_policy"}
        }
        # This is geometric approximation authority, independent of target size.
        if geometry_approximation_error is None:
            geometry_approximation_error = parameters.get("geometry_approximation_error")
        if geometry_approximation_error is not None:
            geometry_approximation_error = checked_approximation_error(geometry_approximation_error)
        supported_parameters["recombine"] = controls.recombine
        # The bound reaches the mesher only on a qualified curved route (below).
        # Mapped-only runs must not activate the opt-in native path.
        if resolved_strategy != "mapped":
            native_options = controls.native_options()
            if native_options is not None:
                supported_parameters["native_options"] = native_options
        stored_quality = {
            key.removeprefix("mesh_quality_"): value
            for key, value in parameters.items()
            if key.startswith("mesh_quality_")
        }
        structure_options = structured_controls.owner_options(
            preference=(
                structure_preference
                if structure_preference is not None
                else parameters.get("structure_preference", "balanced")
            ),
            quality_policy=(
                quality_policy
                if quality_policy is not None
                else stored_quality
            ),
        )
        native_backend = self.set_native_triangulation_backend(
            self.native_triangulation_backend
        )
        if quad_options is not None:
            native_backend = "python"
        source_geometry = self.geometry
        auto_source = self.automatic_source_mesh_candidate(requested_curvilinear_strategy, resolved_order)
        source_check = cancellation_check
        if _source_cancellation is not None:
            from anygeometry import is_cancellation_signal
            if not is_cancellation_signal(_source_cancellation):
                raise ProjectError("source cancellation requires an owner-issued signal")
            if auto_source:
                source_check = _source_cancellation
        source_members = self.mesh_members()
        cache_key = (
            id(source_geometry), str(source_geometry.model_id),
            int(source_geometry.revision),
            tuple(sorted(int(face) for face in source_geometry.faces)),
            tuple(sorted(int(edge) for edge in self.beam_edges)),
            tuple(sorted(int(member) for member in source_members)),
            auto_source,
            geometry_approximation_error,
            # Per-model owner seam policy: a different policy prepares a different model.
            *(() if seam_policy is None else (seam_policy,)),
        )
        # Checked on every request, cache hit or not: a prepared-model cache never carries the planning context.
        require_resolved_seam_policy(seam_policy)
        cached = self._mesh_preparation_cache
        cache_hit = cached is not None and cached[0] == cache_key
        qualification = self._mesh_preparation_qualification if cache_hit else None
        if qualification is not None:
            # Only a qualified curved preparation carries the owner clone.
            clone_prepared_geometry = source_publication_service(
                "anygeometry", "clone_prepared_geometry")
        if cache_hit:
            if cancellation_check is not None:
                cancellation_check("cached structural preparation")
            closure = replace(
                cached[1],
                working_model=(
                    clone_prepared_geometry(
                        cached[1].working_model)
                    if qualification is not None else
                    cached[1].working_model.clone(preserve_identity=True)),
            )
            preparation = deepcopy(cached[2])
            if preparation.panels is not None:
                preparation.panels = preparation.panels.current(self)
            preparation_runtime = {}
        else:
            closure = self.extract_mesh_closure(**({} if _plan_handover is None else _plan_handover.closure_options))
        if not cache_hit:
            # Planar input keeps the scalar bound without source publication;
            # a curved route needs both owner services or is refused.
            if auto_source or (geometry_approximation_error is not None
                               and source_publication_required(source_geometry)):
                clone_prepared_geometry = source_publication_service(
                    "anygeometry", "clone_prepared_geometry")
                qualification = qualify_source_closure(source_geometry, closure, source_check)
        owner_tensor_layout = False
        if qualification is not None:
            # A curved bound is never dropped; planar input keeps it as metadata.
            if geometry_approximation_error is not None:
                supported_parameters['geometry_approximation_error'] = geometry_approximation_error
            if auto_source and mesh_controls is None and not any(key.startswith('native_') for key in parameters):
                # Automatic selects its source-chart point placement in the mesher.
                supported_parameters.pop('native_options', None)
            if (structured_controls == StructuredMeshControls()
                    and (structure_preference or parameters.get('structure_preference', 'balanced')) == 'balanced'):
                owner_tensor_layout = auto_source
                if resolved_strategy == 'mapped':
                    from anygeometry import source_tensor_chart
                    owner_tensor_layout = all(source_tensor_chart(source_geometry, fid) is not None
                                              for fid in source_geometry.faces)
        working = closure.working_model
        working_member_ids = tuple(
            sorted(
                closure.source_to_work[
                    source_geometry.handle("member", identifier)
                ].id
                for identifier in source_members
                if source_geometry.handle("member", identifier)
                in closure.source_to_work
            )
        )
        from .._meshing_runtime import collect_geometry_runtime, merge_geometry_runtime

        if not cache_hit:
            from ..panel_mesh import PanelListener
            preparation_runtime, panel_listener = {}, PanelListener(self, closure)
            try:
                with collect_geometry_runtime() as preparation_runtime:
                    preparation = prepare_structural_connectivity(
                        working,
                        source_model_id=str(closure.source_model_id),
                        source_revision=closure.source_revision,
                        member_ids=working_member_ids,
                        cancellation_check=cancellation_check,
                        seam_policy=seam_policy,
                        plan_listener=panel_listener,
                        **({} if _plan_handover is None else {"handover": _plan_handover}),
                    )
            except StructuralPreparationError as error:
                raise _StructuralMeshPreparationError(error, preparation_runtime) from error
            preparation.panels = panel_listener.prepared(working)
            preparation.source_edge_paths = source_edge_paths(closure)
            preparation.source_to_working = source_work_mapping(closure, edge_paths=preparation.source_edge_paths)
            held = closed_cut_refusal(working, preparation.source_to_working, source_geometry, closure.source_revision)
            if held is not None:            # a kept preparation has no such cut: it is kept after a mesh was made
                if cancellation_check is not None:
                    cancellation_check("mesh element generation")
                raise ProjectError(held)
            pending_mesh_preparation_cache = (
                cache_key,
                replace(closure, working_model=(
                    clone_prepared_geometry(working)
                    if qualification is not None else
                    working.clone(preserve_identity=True))),
                deepcopy(preparation),
            )
        preparation.source_to_working = source_work_mapping(closure, edge_paths=preparation.source_edge_paths)
        if _seam_attempt is not None:
            _seam_attempt.prepared(working, (source_geometry, closure.source_revision, settings))

        def descendants(kind: str, identifier: int) -> tuple[EntityRef, ...]:
            source = source_geometry.handle(kind, identifier)
            initial = closure.source_to_work.get(source)
            if initial is None:
                return ()
            resolved = tuple(
                working.resolve_ref(EntityRef(kind, initial.id))
            )
            if not resolved and initial.id in {
                "vertex": working.vertices,
                "edge": working.edges,
                "face": working.faces,
            }[kind]:
                resolved = (EntityRef(kind, initial.id),)
            return resolved

        working_beam_edges = tuple(
            sorted(
                {
                    item.id
                    for source_id in self.beam_edges
                    for item in descendants("edge", source_id)
                }
            )
        )
        # The source-edge offsets this pass hands the mesher, read once.  The
        # returned mesh carries them so a publication can prove it records
        # what that mesh was made with.
        source_offsets = self.beam_offsets
        working_offsets = {
            item.id: offset
            for source_id, offset in source_offsets.items()
            for item in descendants("edge", source_id)
        }
        source_overrides = (
            self.seeding_overrides if overrides is None else dict(overrides)
        )
        working_overrides: dict[int, int] = {}
        for source_id, divisions in source_overrides.items():
            divisions, parts = self._current_divisions(
                int(source_id), int(divisions), source_overrides)
            made = tuple(item for part in parts for item in descendants("edge", part))
            if not made:
                continue
            lengths = [working.edge_length(item.id) for item in made]
            total = sum(lengths)
            remaining = max(int(divisions), len(made))
            for index, (item, length) in enumerate(zip(made, lengths)):
                if index == len(made) - 1:
                    share = remaining
                else:
                    share = max(
                        1,
                        round(
                            int(divisions)
                            * (length / total if total > 0.0 else 1.0 / len(made))
                        ),
                    )
                    share = min(share, remaining - (len(made) - index - 1))
                working_overrides[item.id] = working_overrides.get(item.id, 0) + int(share)
                remaining -= int(share)

        source_refinements = (
            self.refinements if refinements is None else list(refinements)
        )
        def _override_intentionally_absent(item: Refinement) -> bool:
            """Only a suppressed generator's own size may have no entity."""

            parts = str(item.name).split(":")
            if len(parts) != 3 or parts[0] != "generator" or parts[2] != "mesh":
                return False
            try:
                identifier = int(parts[1])
            except ValueError:
                return False
            if identifier not in self.generator_properties:
                return False
            try:
                record = self.geometry.features.get(identifier)
            except LookupError:
                return False
            return bool(record.suppressed)

        working_refinements: list[Refinement] = []
        for refinement in source_refinements:
            if refinement.ref is None:
                working_refinements.append(refinement)
                continue
            made = tuple(dict.fromkeys(target for source in self.resolve_geometry_attachment(refinement.ref)
                                       for target in descendants(source.kind, source.id)))
            if (
                getattr(refinement, "mode", "refine") == "override"
                and not made
                and not _override_intentionally_absent(refinement)
            ):
                # An entity size names a plate or beam that must exist.  Unlike
                # a spatial zone it can never be dropped silently: the owner
                # would otherwise mesh the whole selection without it.
                raise ProjectError(
                    f"entity size override {refinement.name!r} refers to "
                    f"{refinement.ref.kind} {refinement.ref.id}, which does not "
                    "exist in the model"
                )
            if getattr(refinement, "mode", "refine") != "override":
                for item in made:
                    if item.kind == "face" and len(working.faces[item.id].corners) != 4:
                        raise ProjectError(
                            f"mesh size {refinement.name!r} is a zone round plate {item.id}, which has not four sides, for example "
                            "because an opening crosses its edge; the mesher cannot lay out the zone. Give the plate itself the size "
                            "(mode 'override'), or put the zone round its edges"
                        )
            working_refinements.extend(
                replace(refinement, ref=item) for item in made
            )

        # check_mappable deliberately permits holes (ok=True), so a face with
        # holes is never "already structured"; shared with the headless backend.
        from ..mesh_controls import faces_are_untrimmed_mappable

        if cancellation_check is not None:
            cancellation_check("mesh element generation")
        if _seam_attempt is not None:
            _seam_attempt.generating(working)
        generation_check = source_check
        if (_source_cancellation is not None and qualification is not None
                and has_curved_free_form_face(working)):
            # A curved face is meshed the same with the signal as without any check, but not with a
            # callback, which the mesher must assume runs code. The callback hears no stage between
            # the one above and the transfer to the source, so a caller cancels through its token.
            generation_check = _source_cancellation

        already_structured = faces_are_untrimmed_mappable(
            working, tuple(working.faces)
        )

        working_seeding = seeding
        if seeding is not None:
            if preparation.created_count:
                # Newly imprinted edges need a fresh globally compatible seed.
                working_seeding = None
                preparation.diagnostics.append(
                    "precomputed seeding was recomputed after structural imprint"
                )
            else:
                working_seeding = Seeding(
                    divisions=dict(seeding.divisions),
                    sweeps=int(seeding.sweeps),
                    classes=dict(seeding.classes),
                    size_field=None,
                )

        # Automatic admission to SmartMapped: one owner eligibility call on the
        # detached prepared geometry.  Skipped for explicit mapped/native/
        # quad-first/SmartMapped, explicit quad options and already-structured
        # (hole-free mappable) models; the mapped fast path / legacy route keep
        # their behaviour.  A recovery ``automation`` object does NOT block the
        # selection: the Qt task always supplies one, and the selected strategy
        # and quad options then travel through generate_automatic_mesh_result
        # with the recovery policy unchanged.  Eligibility is applicability,
        # not a success guarantee: the owner pipeline still raises its own
        # typed errors.
        from anymesher.recovery import select_curvilinear_recovery_policy
        recovery_explicit_controls = (explicit_curvilinear_controls
            or any(key.startswith('native_') for key in parameters)
            or (auto_source and any(key.startswith('structured_') for key in parameters))
            or 'quad_options' in parameters or 'layout_policy' in parameters
            or any(key.startswith('quad_t3_') for key in parameters))
        if (geometry_approximation_error is None and automation is None
                and not recovery_explicit_controls and resolved_order == 'linear'
                and str(getattr(resolved_certification, 'value', resolved_certification)) == 'interactive'
                and str(getattr(requested_curvilinear_strategy, 'value', requested_curvilinear_strategy))
                    in ('auto', 'automatic', 'quad_first')):
            from anymesher.approximation_policy import resolve_geometry_approximation
            resolution = source_stage("automatic approximation", resolve_geometry_approximation,
                working, tuple(sorted(working.faces)), cancellation_check=source_check)
            if resolution.mode != 'not_applicable':
                geometry_approximation_error = resolution.effective_error
                # Keep the live owner field tied to this detached source. The
                # mesher binds it to each recovery clone; it is never persisted.
                supported_parameters.update(
                    geometry_approximation_error=geometry_approximation_error,
                    geometry_approximation_resolution=resolution,
                    geometry_approximation_source=working)
        automation, curvilinear_recovery_selection = select_curvilinear_recovery_policy(
            working, requested_strategy=requested_curvilinear_strategy,
            order=resolved_order, certification_mode=resolved_certification,
            geometry_approximation_error=geometry_approximation_error,
            explicit_controls=recovery_explicit_controls,
            automation=automation, face_ids=tuple(sorted(working.faces)),
            cancellation_check=source_check)
        automatic_selection = None
        if (
            curvilinear_recovery_selection is None
            and resolved_strategy == "auto"
            and quad_options is None
            and not already_structured
        ):
            from ..mesh_controls import select_smart_mapped_for_automatic

            automatic_selection = select_smart_mapped_for_automatic(
                working,
                face_ids=tuple(sorted(working.faces)),
                target_size=resolved_size,
                order=resolved_order,
                refinements=working_refinements,
                overrides=working_overrides,
                beam_edges=working_beam_edges,
                member_ids=working_member_ids,
                seeding=working_seeding,
            )
            if automatic_selection.eligible:
                from ..quad_first import effective_quad_options

                resolved_strategy = "smart_mapped"
                smart_mapped_selected = True
                quad_options = effective_quad_options(None)
                layout_policy = "adaptive"
                resolved_t3_angle, resolved_t3_action = automatic_t3
                native_backend = "python"

        for_buckling = parameters.get("mesh_for_buckling", False) if mesh_for_buckling is None else mesh_for_buckling
        if type(for_buckling) is not bool:
            raise ProjectError("mesh_for_buckling must be True or False")
        buckling = None
        if for_buckling:
            from importlib.util import find_spec

            from ..buckling_mesh import buckling_divisions

            if find_spec("anybuckling") is None:
                raise ProjectError('the setting "mesh for buckling" needs ANYbuckling, which is not installed')
            buckling = buckling_divisions(self, working, preparation.panels, resolved_size, working_refinements, working_overrides,
                                          mapped=quad_options is None and resolved_strategy in ("mapped", "native"),
                                          growth=None if quad_options is not None or working_refinements or owner_tensor_layout or resolved_strategy == "native"
                                          else structure_options.max_element_growth)
            local = resolved_strategy != "smart_mapped"
            if buckling.edges:
                if not local:       # takes no numbers on edges: smaller elements everywhere
                    resolved_size = buckling.size
                else:
                    working_overrides.update(buckling.edges)
                    working_seeding = None      # made without them

        mapped_fast_path = (
            qualification is None
            and automation is None
            and resolved_strategy != "native"
            and quad_options is None
            and already_structured
            and len(working.faces) > 1
            and not working_beam_edges
            and preparation.created_count == 0
        )
        if mapped_fast_path:
            self._last_mesh_execution = {
                "route": "serial",
                "workers": None,
                "reason": "the mapped fast path has no parallel route",
            }
            if cancellation_check is not None:
                cancellation_check("mapped generation start")
            mesh = generate_mapped_mesh(
                working,
                target_size=resolved_size,
                overrides=working_overrides,
                face_ids=tuple(sorted(working.faces)),
                seeding=working_seeding,
                refinements=working_refinements,
                order=resolved_order,
            )
            for sheet_id, sheet in working.sheets.items():
                element_ids = {
                    int(element_id)
                    for face_use_id in sheet.face_use_ids
                    for element_id in mesh.elements_of_face.get(
                        working.face_uses[face_use_id].face_id, ()
                    )
                }
                if element_ids:
                    mesh.elements_of_sheet[int(sheet_id)] = sorted(element_ids)
            mesh.structural_preparation = {
                "schema": "anyfem.prepared-mapped-closure",
                "status": "already_structured",
            }
            mesh.hybrid_diagnostics = {
                "requested_target_size": resolved_size,
                "strategy_by_face": {
                    int(face_id): "mapped" for face_id in working.faces
                },
                "triangulation_backend_by_face": {},
                "geometry_model_id": str(working.model_id),
                "geometry_revision": int(working.revision),
                "certification_mode": str(resolved_certification),
                "certifiable": True,
                "preflight_count": 0,
                "structured_layout_status": "already_structured",
                "structured_plan_hash": None,
                "structured_quality": None,
                "structural_preparation_hash": None,
                "qualified_s3_preparation": None,
                "reused_prepared_working_copy": True,
                "phase_seconds": {},
                "completed_phases": ["mapped_generation"],
            }
            if cancellation_check is not None:
                cancellation_check("mapped generation complete")
            if quality_policy is not None or stored_quality:
                from anymesher.hybrid import validate_mesh_quality
                validate_mesh_quality(working, mesh, quality_options=structure_options,
                                      cancellation_check=source_check)
        else:
            meshing_parameters = dict(
                target_size=resolved_size,
                strategy=resolved_strategy,
                overrides=working_overrides,
                beam_edges=working_beam_edges,
                beam_offsets=working_offsets,
                member_ids=working_member_ids,
                face_ids=tuple(sorted(working.faces)),
                seeding=working_seeding,
                refinements=working_refinements,
                order=resolved_order,
                certification_mode=resolved_certification,
                change_set=change_set,
                cancellation_check=cancellation_check,
                native_backend=native_backend,
                quad_options=quad_options,
                layout_policy=layout_policy or "existing",
                quad_t3_minimum_angle=resolved_t3_angle,
                quad_t3_angle_action=resolved_t3_action,
                structural_preparation={
                    "automatic_face_connections": False,
                    "automatic_member_connections": False,
                    "automatic_member_sheet_connections": False,
                    "declare_missing_owners": True,
                },
                mutation_policy="working_copy",
                qualified_s3=(
                    self.shell_formulation_policy.s3 == "e4-pl-s3-v2d"
                    and resolved_order == "linear"
                ),
                structured_options=(
                    # ANYmesher's structured-layout seed solution is
                    # intentionally authoritative for its generated blocks.
                    # A local size zone is a stronger, explicit user request,
                    # so retain the existing topology and let refinement-aware
                    # global seeding solve it.
                    None
                    if resolved_strategy in ("native", "smart_mapped") or working_refinements or owner_tensor_layout
                    else structure_options
                ),
                **supported_parameters,
            )
            if quality_policy is not None or stored_quality:
                # Preserve the entire owner policy even when the selected route
                # does not use the structured layout generator.
                meshing_parameters["quality_options"] = structure_options
            if curvilinear_recovery_selection is not None:
                # Preserve the caller's exact quality settings on the existing
                # native recovery recipe; only the meshing method is selected.
                meshing_parameters['_native_surface_options'] = structure_options
            if automation is None:
                from ..mesh_execution import (
                    ParallelMeshUnsupported,
                    parallel_mesh_api,
                    resolve_policy,
                    resolve_route,
                    run_parallel_hybrid_mesh,
                )

                policy = resolve_policy(execution_policy)
                probed = parallel_mesh_api() if policy.requests_parallel else None
                route = resolve_route(
                    policy,
                    # SmartMapped runs the serial quad pipeline exactly like
                    # quad-first (quad_options always forces serial routing).
                    strategy=(
                        "native" if smart_mapped_selected else resolved_strategy
                    ),
                    change_set=change_set,
                    quad_options=quad_options,
                    automation=None,
                    strict=resolved_certification == "strict",
                    warm_pool=pool_lease is not None,
                    api_probe=lambda: probed,
                )
                self._last_mesh_execution = {
                    "route": route.route,
                    "workers": route.workers,
                    "reason": route.reason,
                }
                mesh = None
                if route.parallel:
                    try:
                        if "quality_options" in meshing_parameters:
                            raise ParallelMeshUnsupported(
                                "explicit quality policy requires validated serial admission")
                        mesh = call_parallel_naming_source_faces(
                            run_parallel_hybrid_mesh, preparation.source_to_working,
                            source_geometry, closure.source_revision,
                            working,
                            meshing_parameters,
                            route,
                            probed,
                            pool_lease=pool_lease,
                        )
                    except ParallelMeshUnsupported as error:
                        # Refused before anything was submitted: the ordinary
                        # serial hybrid mesher takes over and the reason is
                        # recorded.  A failure after submission is the
                        # mesher's own typed error and is never retried here.
                        self._last_mesh_execution = {
                            "route": "serial",
                            "workers": None,
                            "reason": f"parallel route refused before dispatch: {error}",
                        }
                        mesh = None
                if mesh is None:
                    meshing_parameters["cancellation_check"] = generation_check
                    with own_cancellation_error(generation_check, cancellation_check):
                        mesh = source_stage("generation", call_naming_source_faces,
                            generate_hybrid_mesh, preparation.source_to_working, source_geometry,
                            closure.source_revision, working, **meshing_parameters)
            else:
                self._last_mesh_execution = {
                    "route": "serial",
                    "workers": None,
                    "reason": "automatic mesh recovery runs serially",
                }
                try:
                    from anymesher import generate_automatic_mesh_result
                except ImportError as error:
                    raise ProjectError(
                        "automatic mesh recovery requires an ANYmesher installation "
                        "with the MeshAutomationOptions owner API"
                    ) from error
                meshing_parameters["cancellation_check"] = generation_check
                with own_cancellation_error(generation_check, cancellation_check):
                    mesh = source_stage("generation", call_naming_source_faces,
                        generate_automatic_mesh_result, preparation.source_to_working, source_geometry,
                        closure.source_revision,
                        working,
                        automation=automation if _seam_attempt is None else _seam_attempt.left_of(automation),
                        **({'curvilinear_recovery_selection': curvilinear_recovery_selection}
                           if curvilinear_recovery_selection is not None else {}),
                        fallback_structured_options=(
                            None if working_refinements or owner_tensor_layout else structure_options
                        ),
                        **meshing_parameters,
                    ).mesh
        if self.geometry is not source_geometry or source_geometry.revision != closure.source_revision:
            raise ProjectError("source geometry changed during mesh generation; stale result rejected")
        if _seam_attempt is not None:
            _seam_attempt.generated()
        panels = None
        owner_parallel = getattr(mesh, "hybrid_diagnostics", {}).get("parallel")
        self._last_mesh_execution["preparation_cache_hit"] = cache_hit
        if buckling is not None:
            self._last_mesh_execution["mesh_for_buckling"] = buckling.record(local)
        if _plan_handover is not None:
            self._last_mesh_execution["intersections"] = _plan_handover.outcome
        if isinstance(owner_parallel, Mapping) and "used" in owner_parallel:
            used = bool(owner_parallel["used"])
            runtime = owner_parallel.get("runtime", {})
            self._last_mesh_execution.update(
                route="parallel" if used else "serial",
                workers=runtime.get("workers") if used else None,
                reason=owner_parallel.get("reason", self._last_mesh_execution.get("reason", "")),
                parallel={key: value for key, value in owner_parallel.items() if key != "runtime"},
            )
        if all(
            hasattr(mesh, name)
            for name in (
                "elements_of_face",
                "elements_of_edge",
                "nodes_of_edge",
                "offset_nodes_of_edge",
                "node_of_vertex",
                "grid_of_face",
                "thickness_of_face",
            )
        ):
            mesh.automatic_intersections = sum(
                1
                for item in preparation.connections
                if item.first.startswith("face:")
                and item.second.startswith("face:")
                and not item.reused
            )
            mesh.automatic_beam_connections = max(
                int(getattr(mesh, "automatic_beam_connections", 0)),
                sum(
                    1
                    for item in preparation.connections
                    if (
                        item.first.startswith("member:")
                        or item.second.startswith("member:")
                    )
                    and not item.reused
                )
            )
            # The mesher lists the elements per prepared plate, which is one cell of the plan; the next step merges them.
            panels = None if preparation.panels is None else preparation.panels.on_mesh(mesh)
            source_stage("source transfer", remap_mesh_to_source, mesh, closure, edge_paths=preparation.source_edge_paths,
                source_geometry=self.geometry, cancellation_check=source_check,
                **({'qualification': qualification} if qualification is not None else {}))
        elif qualification is not None:
            raise ProjectError("curved source publication requires a mesh with live cell evidence")
        if automatic_selection is not None:
            # Recorded after the source remap so the provenance is the final
            # diagnostic.  A rejected probe stays execution-only (the legacy
            # mesh and its hash are unchanged); a selected route changes the
            # mesh semantics and is therefore part of the mesh diagnostics.
            selection_record = automatic_selection.to_dict()
            self._last_mesh_execution["automatic_selection"] = selection_record
            current_diagnostics = getattr(mesh, "hybrid_diagnostics", None)
            if automatic_selection.eligible and isinstance(current_diagnostics, Mapping):
                merged_diagnostics = dict(current_diagnostics)
                merged_diagnostics["automatic_selection"] = selection_record
                mesh.hybrid_diagnostics = merged_diagnostics
        mesh_preparation = getattr(mesh, "structural_preparation", {})
        preparation_payload = preparation.to_dict()
        if geometry_approximation_error is not None:
            preparation_payload['geometry_approximation_error'] = geometry_approximation_error
        if isinstance(mesh_preparation, Mapping) and "qualified_s3" in mesh_preparation:
            preparation_payload["qualified_s3"] = mesh_preparation["qualified_s3"]
        merge_geometry_runtime(mesh, preparation_runtime)
        hybrid_diagnostics = getattr(mesh, "hybrid_diagnostics", {})
        if isinstance(hybrid_diagnostics, Mapping):
            runtime = hybrid_diagnostics.get("runtime")
            if isinstance(runtime, Mapping):
                self._last_mesh_execution["meshing"] = deepcopy(dict(runtime))
            automation_record = hybrid_diagnostics.get("automation")
            if isinstance(automation_record, Mapping):
                preparation_payload["automation"] = dict(automation_record)
            structured_layout = hybrid_diagnostics.get("structured_layout")
            if isinstance(structured_layout, Mapping):
                # Keep the exact detached plan, source-to-working handle map,
                # acceptance decision and regularity metrics beside the
                # structural intersection preparation in the mesh artifact.
                preparation_payload["structured_layout"] = dict(
                    structured_layout
                )
        if seam_retry is not None:
            preparation_payload["seam_retry"] = dict(seam_retry)
        # A rejected/cancelled mesh must not replace the previous reusable
        # preparation or its source-publication receipt.
        if not cache_hit:
            self._mesh_preparation_cache = pending_mesh_preparation_cache
            self._mesh_preparation_qualification = qualification
        self._last_mesh_preparation = preparation_payload
        mesh._anyfem_mesher_beam_offsets = dict(source_offsets)
        mesh._anyfem_panels = panels
        return mesh

    def native_meshing_session(
        self,
        settings: NativeMeshSettings | None = None,
        *,
        max_background_jobs: int = 2,
    ):
        """Create an incremental, stale-safe native meshing session."""

        from ..native_meshing_backend import create_native_meshing_session

        return create_native_meshing_session(
            self,
            settings,
            max_background_jobs=max_background_jobs,
        )

    # ------------------------------------------------------------------
    # validation
    # ------------------------------------------------------------------
    def _feature_materialization_problems(self) -> list[str]:
        problems: list[str] = []
        for record in self.geometry.features.records:
            if record.suppressed:
                continue
            if record.state == "invalid":
                problems.append(
                    record.diagnostic
                    or f"feature {record.feature_id} materialization is invalid"
                )
            elif record.materialization_checksum is not None:
                # Validate every checksummed materialization, not only records
                # already labelled ``frozen``.  A live future-feature record
                # can retain an older state label, and direct output edits must
                # still fail before meshing rather than bypassing persistence.
                diagnostic = self.geometry.features.validate_materialization(
                    record, self.geometry
                )
                if diagnostic is not None:
                    problems.append(diagnostic)
        return problems

    def validate(
        self, *, require_loads: bool = True, require_supports: bool = True
    ) -> None:
        """Fail closed on an incomplete model, naming what is missing.

        Not every analysis needs the same things: a free-free modal analysis
        has no supports and no loads by design, so the caller says what this
        run actually requires.
        """

        problems: List[str] = self._feature_materialization_problems()
        problems.extend(self.sheet_join_intent_problems())
        if self.read_only_reason is not None:
            problems.append(
                "compatibility recovery is blocking solve submission: "
                f"{self.read_only_reason}"
            )
        problems.extend(self.resolve_section_assignments(strict=False))

        stores = {
            "vertex": self.geometry.vertices,
            "edge": self.geometry.edges,
            "face": self.geometry.faces,
        }

        def missing(ref: EntityRef) -> bool:
            store = stores.get(ref.kind)
            return store is None or ref.id not in store

        def scope_problem(item) -> str | None:
            region_ref = getattr(item, "region", None) or self.raw_geometry_attachment_region(item)
            if region_ref is None:
                return (
                    f"references missing {item.ref}" if missing(item.ref) and not self.geometry.resolve_ref(item.ref) else None
                )
            try:
                region = self.regions[region_ref.id]
                direct_ref = getattr(item, "ref", None)
                # Preserve the long-standing diagnostic for a legacy direct
                # reference.  Named, feature-output and query regions retain
                # the richer canonical unresolved-region wording below.
                if (
                    direct_ref is not None
                    and
                    region.hidden
                    and isinstance(region.definition, ManualRegion)
                    and region.definition.anchors == (direct_ref,)
                    and missing(direct_ref)
                    and not self.geometry.resolve_ref(direct_ref)
                ):
                    return f"references missing {direct_ref}"
                candidates = ()
                if region.domain is RegionDomain.GEOMETRY and not self.mesh_only:
                    store = stores.get(region.entity_kind, {})
                    candidates = tuple(
                        EntityRef(region.entity_kind, identifier)
                        for identifier in store
                    )
                resolved = self.regions.resolve(
                    region_ref.id,
                    geometry=None if self.mesh_only else self.geometry,
                    candidates=candidates,
                    feature_resolver=(
                        None
                        if self.mesh_only
                        else lambda anchor: self.geometry.features.resolve(
                            anchor, self.geometry
                        )
                    ),
                )
            except (KeyError, TypeError, ValueError) as error:
                return f"uses unresolved region {region_ref.id!r}: {error}"
            if not resolved:
                return f"uses unresolved or empty region {region.name!r}"
            return None

        def coordinate_problem(item) -> str | None:
            identifier = getattr(item, "coordinate_system_id", "global")
            if identifier not in self.coordinate_systems:
                return f"uses coordinate system {identifier!r}, which does not exist"
            return None

        for face_id, section in self.face_sections.items():
            if face_id not in self.geometry.faces:
                problems.append(
                    f"plate assignment references missing face {face_id}"
                )
            if section not in self.plate_sections:
                problems.append(
                    f"face {face_id} uses undefined plate section {section!r}"
                )
        for edge_id, section in self.edge_sections.items():
            if edge_id not in self.geometry.edges:
                problems.append(
                    f"beam assignment references missing edge {edge_id}"
                )
            if section not in self.beam_sections:
                problems.append(
                    f"edge {edge_id} uses undefined beam section {section!r}"
                )

        for label, items in (
            ("support", self.supports),
            ("mass", self.masses),
            ("wet surface", self.wet_surfaces),
            ("connection", self.connections),
            ("imperfection", self.imperfections),
        ):
            for item in items:
                scoped = scope_problem(item)
                if scoped is not None:
                    problems.append(f"{label} {item.name!r} {scoped}")
                coordinates = coordinate_problem(item)
                if coordinates is not None:
                    problems.append(f"{label} {item.name!r} {coordinates}")
        for refinement in self.refinements:
            if refinement.ref is not None:
                scoped = scope_problem(refinement)
                if scoped is not None:
                    problems.append(f"refinement {refinement.name!r} {scoped}")
        for case_name, case in self.load_cases.items():
            for label, loads in (
                ("point load", case.point_loads),
                ("pressure", case.pressures),
                ("line load", case.line_loads),
                ("surface traction", case.surface_tractions),
            ):
                for index, load in enumerate(loads):
                    scoped = scope_problem(load)
                    if scoped is not None:
                        problems.append(
                            f"load case {case_name!r} {label} {index} {scoped}"
                        )
                    coordinates = coordinate_problem(load)
                    if coordinates is not None:
                        problems.append(
                            f"load case {case_name!r} {label} {index} {coordinates}"
                        )
            problems.extend(self._wet_pressure_problems(case_name, case))
            problems.extend(self._envelope_problems(case_name, case))
            for load in case.connection_loads:
                if not any(item.id == load.connection for item in self.connections):
                    problems.append(
                        f"load case {case_name!r} connection load {load.name!r} "
                        f"names a connection that does not exist ({load.connection!r})"
                    )
            if (
                case.gravity is not None
                and case.gravity_coordinate_system_id not in self.coordinate_systems
            ):
                problems.append(
                    f"load case {case_name!r} uses missing gravity coordinate "
                    f"system {case.gravity_coordinate_system_id!r}"
                )
        for name, combination in self.combinations.items():
            unknown = sorted(set(combination.factors) - set(self.load_cases))
            if unknown:
                problems.append(
                    f"combination {name!r} references undefined load case(s) "
                    f"{unknown}"
                )

        for request in self.output_requests.values():
            scoped = scope_problem(request)
            if scoped is not None:
                problems.append(f"output request {request.label!r} {scoped}")
            if (
                request.basis
                not in ("global", "local", "element", "material", "cylindrical")
                and request.basis not in self.coordinate_systems
            ):
                problems.append(
                    f"output request {request.label!r} uses missing result basis "
                    f"{request.basis!r}"
                )

        for analysis in self.analyses.values():
            missing_requests = sorted(
                set(analysis.output_request_ids).difference(self.output_requests)
            )
            if missing_requests:
                problems.append(
                    f"analysis {analysis.name!r} references missing output "
                    f"request(s) {missing_requests}"
                )
            for request_id in analysis.output_request_ids:
                request = self.output_requests.get(request_id)
                if request is None:
                    continue
                for diagnostic in request.problems_for_analysis(analysis.type):
                    problems.append(
                        f"analysis {analysis.name!r} output request "
                        f"{request.label!r}: {diagnostic}"
                    )
            if analysis.output_requests:
                problems.append(
                    f"analysis {analysis.name!r} still contains legacy output "
                    "request data without a complete canonical region; edit it "
                    "into a typed output request before solving"
                )
        if self.element_order not in ELEMENT_ORDERS:
            problems.append(
                f"unknown element order {self.element_order!r}; expected one "
                f"of {', '.join(ELEMENT_ORDERS)}"
            )

        unsectioned = sorted(set(self.geometry.faces) - set(self.face_sections))
        if unsectioned:
            problems.append(
                f"plates without a section: {unsectioned}. Assign a plate "
                "section, or the solver has no thickness to use."
            )

        for name, section in self.plate_sections.items():
            if section.material not in self.materials:
                problems.append(
                    f"plate section {name!r} uses undefined material "
                    f"{section.material!r}"
                )
        for name, beam in self.beam_sections.items():
            if beam.material not in self.materials:
                problems.append(
                    f"beam section {name!r} uses undefined material "
                    f"{beam.material!r}"
                )

        if require_supports and not self.supports:
            problems.append(
                "the model has no supports; a linear static solve would be "
                "singular"
            )

        # A nonzero prescribed translation or rotation is an imposed action:
        # it produces reactions and internal forces through the affine
        # constraint RHS even when the assembled external load vector is zero.
        # Zero-valued supports remain restraints and must not make an unloaded
        # static model appear loaded.
        has_prescribed_motion = any(
            value != 0.0
            for item in self.supports
            for value in item.constraints.values()
        )
        if require_loads and not has_prescribed_motion and (
            not self.load_cases
            or all(case.is_empty() for case in self.load_cases.values())
        ):
            problems.append(
                "the model has no loads or nonzero prescribed displacement/rotation"
            )

        if problems:
            raise ProjectError(
                f"model {self.name!r} is not ready to solve:\n  - "
                + "\n  - ".join(problems)
            )

    def _envelope_problems(self, case_name: str, case: LoadCase) -> List[str]:
        """Static checks on the envelopes of a case's loads; geometry-free."""

        problems: List[str] = []
        if case.parent is not None:
            parent = self.load_cases.get(case.parent)
            if parent is None or parent.times is None:
                problems.append(
                    f"load case {case_name!r} belongs to the load series "
                    f"{case.parent!r}, which no longer exists"
                )
            return problems
        known = set(case.parameters)
        for collection in (
            "point_loads", "pressures", "line_loads", "surface_tractions",
            "wet_pressures", "connection_loads",
        ):
            for load in getattr(case, collection):
                envelope = getattr(load, "envelope", None)
                if envelope is None:
                    continue
                unknown = sorted(envelope.names() - known)
                if unknown:
                    problems.append(
                        f"load case {case_name!r} {getattr(load, 'name', collection)!r}: "
                        f"the envelope reads {unknown}; set them as parameters of the case"
                    )
                if envelope.uses_time and case.times is None and case.time is None:
                    problems.append(
                        f"load case {case_name!r} {getattr(load, 'name', collection)!r}: "
                        "the envelope varies with time but the case has none; make the "
                        "case a load series"
                    )
        return problems

    def _wet_pressure_problems(self, case_name: str, case: LoadCase) -> List[str]:
        """Static checks on a case's wet pressures; geometry-free."""

        # Names an equation reads (parameters, time) are checked when a case is
        # built, not here: a template case may legitimately lack the time and
        # parameters that only its generated series supplies.
        problems: List[str] = []
        if not case.wet_pressures:
            return problems
        for load in case.wet_pressures:
            if load.table is not None:
                problem = self._table_problem(load.table)
                if problem is not None:
                    problems.append(
                        f"load case {case_name!r} wet pressure {load.name!r}: "
                        f"{problem}"
                    )
        known = {surface.id for surface in self.wet_surfaces}
        if not known:
            problems.append(
                f"load case {case_name!r} has wet pressure but the model has "
                "no wet surfaces; mark the wetted plates first"
            )
        for load in case.wet_pressures:
            unknown = sorted(set(load.surfaces) - known)
            if unknown and known:
                problems.append(
                    f"load case {case_name!r} wet pressure {load.name!r} "
                    f"names unknown wet surface(s) {unknown}"
                )
        return problems

    @staticmethod
    def _table_problem(table: PressureTable) -> str | None:
        """Why a pressure table cannot be used, from the file alone."""

        from pathlib import Path

        from anyloads import PressureTableError, read_table

        path = Path(table.path).expanduser()
        if not path.is_file():
            return f"pressure table {table.path} does not exist"
        try:
            read_table(table)
        except PressureTableError as error:
            return str(error)
        return None

    def untrusted_code(self) -> List[tuple[str, str, str]]:
        """``(case, pressure name, code)`` for pressure code not yet trusted.

        Code that came from a project file is inert until the user approves
        it; callers that are about to run a solve ask first.
        """

        from anyloads import is_trusted

        found: List[tuple[str, str, str]] = []
        seen: set[str] = set()
        for case_name, case in self.load_cases.items():
            for load in case.wet_pressures:
                if load.code is not None and load.code not in seen and not is_trusted(load.code):
                    seen.add(load.code)
                    found.append((case_name, load.name, load.code))
        return found

    def add_load_cases_from_table(
        self,
        name: str,
        table: PressureTable,
        *,
        surfaces: Sequence[str] = (),
        scale: float = 1.0,
    ) -> List[LoadCase]:
        """One load case per case identifier in a pressure table.

        A time-keyed table gives cases at those times (the pressure follows
        each case's time, so ``interpolate_time`` tables also work at other
        times); a number- or name-keyed table pins each case to its own rows. A
        table without identifiers is one map and makes one case.
        """

        keys = table.keys()
        if table.key is None:
            keys = [None]
        if not keys:
            raise ProjectError("the pressure table has no rows")
        width = len(str(len(keys) - 1))
        names = [f"{name}_{index:0{width}d}" for index in range(len(keys))]
        clashes = [item for item in names if item in self.load_cases]
        if clashes:
            raise ProjectError(
                f"load case(s) {clashes[:3]} already exist; remove them or "
                "choose another name"
            )
        created: List[LoadCase] = []
        try:
            for index, (case_name, key) in enumerate(zip(names, keys)):
                case = self.load_case(case_name)
                created.append(case)
                case.series = name
                case.step = index
                case.number = None
                if table.key == "time":
                    case.set_time(key)
                    case.add_wet_pressure(
                        table=table, surfaces=surfaces, scale=scale,
                        name=f"{name} table",
                    )
                else:
                    case.add_wet_pressure(
                        table=table,
                        table_case=key,
                        surfaces=surfaces,
                        scale=scale,
                        name=f"{name} table",
                    )
        except BaseException:
            for case in created:
                self.load_cases.pop(case.name, None)
            raise
        return created

    # ------------------------------------------------------------------
    # lookup
    # ------------------------------------------------------------------
    def plate_section_of(self, face_id: int) -> PlateSection:
        try:
            return self.plate_sections[self.face_sections[int(face_id)]]
        except KeyError:
            raise ProjectError(f"face {face_id} has no plate section") from None

    def beam_section_of(self, edge_id: int) -> BeamSection:
        try:
            return self.beam_sections[self.edge_sections[int(edge_id)]]
        except KeyError:
            raise ProjectError(f"edge {edge_id} has no beam section") from None

    def _require_material(self, name: str) -> MaterialSpec:
        try:
            return self.materials[name]
        except KeyError:
            raise ProjectError(f"no material named {name!r}") from None

    def _require_entity(self, ref: EntityRef) -> None:
        self.geometry.entity_ref(ref.kind, ref.id)

    # ------------------------------------------------------------------
    # convenience references
    # ------------------------------------------------------------------
    def face(self, face_id: int) -> EntityRef:
        return self.geometry.entity_ref("face", face_id)

    def edge(self, edge_id: int) -> EntityRef:
        return self.geometry.entity_ref("edge", edge_id)

    def point(self, vertex_id: int) -> EntityRef:
        return self.geometry.entity_ref("vertex", vertex_id)
