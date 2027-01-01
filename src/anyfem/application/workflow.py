from collections.abc import Mapping
from contextlib import nullcontext
import json
import os
import traceback
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, fields, is_dataclass, replace
from ..presentation.retained_results import geometry_style_key
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, NamedTuple, Optional, Sequence

import numpy as np

from .controller import default_project
from .ports import StatusMessage, send_status
from ..commands import Command
from ..document import canonical_hash
from ..diagnostics import ErrorDiagnostic, build_diagnostic_report
from ..jobs import analysis_hash
from ..mesh_controls import MeshControls, StructuredMeshControls
from ..mesh_jobs import (
    clone_mesh_for_job,
    MeshJobResult,
    MeshSettings,
    mesh_semantic_hash,
)
from ..io.decks import export_calculix_deck
from ..io.intersection_lines import SavedLines
from ..io.project_file import load_project, project_from_dict, save_project
from ..io.recovery import (
    ProjectLock, discover_recoveries, load_recovery, write_autosave,
)
from ..io.results import import_calculix_results, import_sesam_results
from ..io.result_artifact import write_solution_artifact
from ..io.sesam import import_sesam
from ..solve.build import build_fe_model
from ..model.project import Project, ProjectError
from ..plan_handover import plan_shelf
from ..beam_end_gaps import beam_end_record, beam_end_summary, checked_beam_end_gaps
from ..structural_preparation import seam_policy_of
from ..model.records import AnalysisDefinition, MeshRecord
from ..selection import MeshEntityRef
from ..solve.run import (
    solve_arc_length,
    solve_buckling,
    solve_capacity,
    solve_impact,
    solve_linear_static,
    solve_linear_static_many,
    solve_modal,
    solve_nonlinear_static,
    solve_transient,
)

from ..presentation.scene import (Polyline, Scene, build_attribute_overlay, build_collision_overlay, build_geometry_scene, build_mesh_scene, build_persisted_result_scene, build_result_scene, display_ownership, geometry_display_resolution, trimmed_face_meshes)
from ..ui.scene import persisted_geometry_source
from .worker import JobWorkerFacade
from .mesh_publication import (
    PublicationTicket, check_ticket, commit_generated_mesh, publication_ticket, retained_mesh, unchanged_record,
    verify_published_content,
)
from ..mesh_numbering import number_full_mesh

ANALYSES = {
    "Linear static": solve_linear_static,
    "Batch linear static": solve_linear_static_many,
    "Modal": solve_modal,
    "Buckling": solve_buckling,
    "Nonlinear static": solve_nonlinear_static,
    "Arc length": solve_arc_length,
    "Transient": solve_transient,
    "Impact": solve_impact,
    "Capacity": solve_capacity,
}

# Explicit public strategies that share the quad-first pipeline (options,
# layout policy, triangle-angle rule); SmartMapped only changes the owner token.
_QUAD_PIPELINE_STRATEGIES = ("quad_first", "smart_mapped")


class _MeshSubmission(NamedTuple):
    ticket: PublicationTicket
    settings: MeshSettings
    reference_repairs: Any
    candidate_review: Callable | None
    handle: MeshRecord

    def bind_handle(self, project):
        """Keep the caller's job handle live after staged publication or rollback."""
        current = project.mesh_records[self.handle.id]
        if current is not self.handle:
            for field in fields(MeshRecord):
                setattr(self.handle, field.name, getattr(current, field.name))
            project.mesh_records[current.id] = self.handle
        return self.handle


def _metadata_channel(dataset) -> str:
    """One loader channel per dataset so distinct header reads never coalesce."""
    return f"metadata:{id(dataset)}"


def _quad_request(settings, options, layout, minimum_angle, angle_action):
    """Fill only omitted values from one snapshot of the saved parameters."""
    from ..quad_first import effective_quad_options

    saved = {} if settings is None else settings.to_dict()["parameters"]
    return (
        effective_quad_options(saved.get("quad_options") if options is None else options),
        saved.get("layout_policy", "adaptive") if layout is None else layout,
        saved.get("quad_t3_minimum_angle", 15.0) if minimum_angle is None else minimum_angle,
        saved.get("quad_t3_angle_action", "error") if angle_action is None else angle_action,
    )


def _mesh_control_request(project, strategy, native, structured, *, updating=False):
    # Preserve omission so the ordinary source owner can choose chart defaults.
    if project.automatic_source_mesh_candidate(strategy, project.element_order, updating=updating):
        return native, structured
    stored = project.native_mesh_settings
    return native or MeshControls.from_settings(stored), structured or StructuredMeshControls.from_settings(stored)


class _WorkbenchField:
    """Data descriptor keeping legacy ``app.field`` access controller-owned."""

    def __init__(self, field: str) -> None:
        self.field = field

    def __get__(self, instance, owner=None):
        if instance is None:
            return self
        workbench = instance.__dict__.get("workbench")
        if workbench is None:
            raise AttributeError(self.field)
        return getattr(workbench, self.field)

    def __set__(self, instance, value) -> None:
        workbench = instance.__dict__.get("workbench")
        if workbench is None:
            raise AttributeError(
                f"workbench is not initialized; cannot set {self.field!r}"
            )
        if self.field == "result_datasets":
            previous=getattr(workbench,"result_datasets",{})
            from queue import SimpleQueue
            retired=instance.__dict__.setdefault("_retired_result_datasets",SimpleQueue())
            instance.__dict__["_result_dataset_snapshot"]=tuple(value.values())
            loader=instance.__dict__.get("_result_loader")
            for dataset in previous.values():
                if not any(dataset is current for current in value.values()):
                    retired.put(dataset)
                    # Header reads are dataset-owned: only replacing that
                    # dataset (not display/source epochs) cancels them.
                    if loader is not None:loader.cancel_channel(_metadata_channel(dataset))
        if self.field in {"solution", "project", "mesh", "result_datasets", "active_model_hash", "shape_index", "active_job_id"}:
            invalidate = getattr(instance, "invalidate_result_requests", None)
            if invalidate is not None:
                previous=getattr(workbench,self.field,None)
                same=(self.field in {"active_model_hash","shape_index","active_job_id"} and previous==value)
                if self.field != "result_datasets" and not same:invalidate(source=self.field in {"solution","project","mesh","active_model_hash"},reads=self.field=="active_job_id")
        workbench.update(self.field, value)


#: Returned by a publication that asked for another drawing instead.
_DRAWN_LATER = object()


def _mesh_status(record: Any, text: str) -> str:
    """The text with the warning about beam ends right after whether the mesh can be solved: a narrow status line cuts off the end."""
    warning = record.summary.get("beam_end_warning")
    state = next(end for end in ("ready to solve", "admission is blocked") if end in text)
    return text.replace(state, f"{state}; warning: {warning}", 1) if warning else text


class WorkbenchWorkflow:
    """Shared workflow with presentation hooks supplied by the desktop adapter.

    Hooks format views and dialogs; document and engineering operations stay here.
    """
    JOB_EVENT_BATCH_LIMIT = None
    project = _WorkbenchField("project")
    selection = _WorkbenchField("selection")
    session = _WorkbenchField("session")
    commands = _WorkbenchField("commands")
    job_manager = _WorkbenchField("job_manager")
    mesh_task_manager = _WorkbenchField("mesh_task_manager")
    mesh = _WorkbenchField("mesh")
    _meshes = _WorkbenchField("meshes")
    mesh_record_id = _WorkbenchField("mesh_record_id")
    solution = _WorkbenchField("solution")
    solutions = _WorkbenchField("solutions")
    result_datasets = _WorkbenchField("result_datasets")
    submitted_input_reports = _WorkbenchField("submitted_input_reports")
    active_job_id = _WorkbenchField("active_job_id")
    analysis = _WorkbenchField("analysis")
    shape_index = _WorkbenchField("shape_index")
    imported = _WorkbenchField("imported")
    path = _WorkbenchField("path")
    seeding_overrides = _WorkbenchField("seeding_overrides")
    _view_mode = _WorkbenchField("view_mode")
    _geometry_selection_mode = _WorkbenchField("geometry_selection_mode")
    _active_model_hash = _WorkbenchField("active_model_hash")


    def initialize_workflow(self):
        self._artifact_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="anyfem-artifact"
        )
        self._recovery_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="anyfem-recovery"
        )
        self._artifact_futures: Dict[str, Future] = {}
        self._artifact_destinations: Dict[str, Path] = {}
        self._log_futures: Dict[str, Future] = {}
        self._log_destinations: Dict[str, Path] = {}
        self._active_mesh_task_id: Optional[str] = None
        self._mesh_submissions = {}
        self._mesh_details_record_id: Optional[str] = None
        self._mesh_layout_preview: tuple[Any, Any] | None = None
        self._inspection_mesh = None
        # (key, scene, interaction scene, trimmed face meshes of that geometry revision)
        self._geometry_scene_cache: tuple[object, Scene, Scene, object, object] | None = None
        self._closing = False
        self._refresh_suspended = 0
        self._project_lock: ProjectLock | None = None
        self._autosave_after = None
        self._autosave_hard_after = None
        self._recovery_future: Future | None = None
        self._recovery_future_epoch = 0
        self._recovery_pending: int | None = None
        self._recovery_epoch = 0
        self._recent_paths = self._load_recent_paths()
        self._error_diagnostics: list[ErrorDiagnostic] = []
        self._active_loading_hash = _loading_hash(self.project)


    @property
    def requested_viewer_backend(self) -> str:
        return self.viewport.requested_backend


    @property
    def active_viewer_backend(self) -> str:
        return self.viewport.active_backend


    @property
    def viewer_backend_diagnostics(self) -> tuple[str, ...]:
        return self.viewport.backend_diagnostics




    def run(self, command: Command) -> Any:
        """Run a command; the stack notifies everything that must refresh."""

        return self.workbench.execute(command)


    def run_many(self, commands: Iterable[Command]) -> list[Any]:
        """Run independent commands with one final expensive GUI refresh.

        In the desktop session the commands form one atomic undo item.  A
        lightweight legacy harness without a DocumentSession retains the old
        individual-stack behavior for API compatibility.
        """

        pending = list(commands)
        if not pending:
            return []
        if getattr(self, "workbench", None) is not None:
            return self.workbench.execute_many(pending, label="batch edit")
        self._refresh_suspended += 1
        try:
            return [self.commands.run(command) for command in pending]
        finally:
            self._refresh_suspended -= 1
            if self._refresh_suspended == 0:
                self.refresh_all()


    def undo(self) -> None:
        before = self._mesh_and_method()
        if self.session.undo():
            if not self._only_the_method_changed(before):
                self._restore_numbered_mesh()
            self.set_status("undone")


    def redo(self) -> None:
        before = self._mesh_and_method()
        if self.session.redo():
            if not self._only_the_method_changed(before):
                self._restore_numbered_mesh()
            self.set_status("redone")

    def _mesh_and_method(self):
        numbering = self.project.mesh_numbering
        return self.project.panel_check_method, (self.session.revision.model_hash, numbering.generation, numbering.active_mesh_id)

    def _only_the_method_changed(self, before):
        """The method of the panel buckling check belongs to no mesh and no result: both stay."""
        now = self._mesh_and_method()
        return now[0] != before[0] and now[1] == before[1]

    def _restore_numbered_mesh(self):
        numbering = self.project.mesh_numbering
        if not numbering.generation:
            return
        self.mesh_record_id = numbering.active_mesh_id
        record = self.project.mesh_records.get(self.mesh_record_id)
        self.mesh = (retained_mesh(self, record.id) if record is not None
                     and self.mesh_record_state(record) == "completed" else None)
        self.solution = None
        if self.mesh is not None:
            self.show_mesh()
        else:
            self.show_geometry()


    def _undo_shortcut(self, _event: object | None = None) -> str:
        self.guarded(self.undo)()
        return "break"


    def _redo_shortcut(self, _event: object | None = None) -> str:
        self.guarded(self.redo)()
        return "break"


    def _job_is_stale(self, job: object) -> bool:
        """Compare a retained job's immutable inputs with the active inputs."""

        if getattr(job, "model_hash", "") != self.session.revision.model_hash:
            return True

        mesh_hash = ""
        mesh_record = self.project.mesh_records.get(
            getattr(self, "mesh_record_id", "")
        )
        if mesh_record is not None:
            mesh_hash = mesh_record.mesh_hash
        submitted_mesh_hash = str(getattr(job, "mesh_hash", ""))
        if submitted_mesh_hash and mesh_hash != submitted_mesh_hash:
            return True

        definition = self.project.analyses.get(
            str(getattr(job, "analysis_id", ""))
        )
        if definition is not None:
            # Hashing needs a full serialized project snapshot (tens of
            # milliseconds), and the job table asks on every poll tick.  The
            # answer can only change with the document, so key it on the
            # committed revision and drop every entry when that moves.
            revision = self.session.revision
            revision_key = (revision.id, revision.document_hash)
            cache = getattr(self, "_job_stale_cache", None)
            if cache is None or cache[0] != revision_key:
                cache = (revision_key, {})
                self._job_stale_cache = cache
            submitted = str(getattr(job, "analysis_hash", ""))
            key = (str(getattr(job, "analysis_id", "")), submitted)
            stale = cache[1].get(key)
            if stale is None:
                stale = analysis_hash(
                    definition,
                    getattr(self.project, "output_requests", None),
                    document=self.session.snapshot().document,
                ) != submitted
                cache[1][key] = stale
            return stale
        return False


    def _on_revision_changed(self, revision) -> None:
        """Invalidate derived data and expose dirty/stale state immediately."""
        model_changed = revision.model_hash != self._active_model_hash
        self._active_model_hash = revision.model_hash
        saved_lines = getattr(self, "_saved_lines", None)
        if saved_lines is not None:
            saved_lines.follow(self.project, revision.model_hash)
        loading_hash = _loading_hash(self.project)
        loading_changed = loading_hash != getattr(self, "_active_loading_hash", loading_hash)
        self._active_loading_hash = loading_hash
        if model_changed or loading_changed:
            self.invalidate_result_requests(source=True)
            # Mesh-native documents have no editable generating geometry.
            # Attribute/region changes invalidate solves, not their source mesh.
            if model_changed:
                self.mesh = self.imported.mesh if self.imported is not None else None
                self._inspection_mesh = None
            self.solution = None
            self.shape_index = 0
            # Derived views belong to the previous immutable revision.  Move
            # back to editable geometry immediately instead of leaving a
            # result/mesh label around with no corresponding data.
            if hasattr(self, "viewport"):
                if self.imported is not None:self.show_mesh()
                else:
                    self._view_mode = "geometry"
                    self.show_geometry()
        if self.session.dirty:
            self._schedule_autosave()
        self._refresh_committed_views()

    def _refresh_committed_views(self):
        """Update badges for frontends that already refreshed on stack changes."""
        if hasattr(self, "job_status"):
            self.job_status.refresh()
        if hasattr(self, "tree"):
            self.tree.refresh_job_states()
            self.tree.refresh_mesh_states()
        self._update_window_title()


    def _invalidate_downstream(self) -> None:
        """A geometry change makes any existing mesh and result stale."""

        self.mesh = None
        self._inspection_mesh = None
        self.solution = None
        self.show_geometry()


    @staticmethod
    def _triangulation_backend_summary(mesh) -> dict[str, dict[str, Any]]:
        diagnostics = getattr(mesh, "hybrid_diagnostics", {})
        if not isinstance(diagnostics, Mapping):
            return {}
        by_face = diagnostics.get("triangulation_backend_by_face", {})
        if not isinstance(by_face, Mapping):
            return {}
        return {
            str(face_id): dict(values)
            for face_id, values in sorted(by_face.items(), key=lambda item: int(item[0]))
            if isinstance(values, Mapping)
        }


    @staticmethod
    def _meshing_strategy_summary(mesh) -> dict[str, str]:
        diagnostics = getattr(mesh, "hybrid_diagnostics", {})
        if not isinstance(diagnostics, Mapping):
            return {}
        by_face = diagnostics.get("strategy_by_face", {})
        if not isinstance(by_face, Mapping):
            return {}
        return {
            str(face_id): str(strategy)
            for face_id, strategy in sorted(
                by_face.items(), key=lambda item: int(item[0])
            )
        }


    @staticmethod
    def _mesh_quality_optimization_summary(mesh) -> dict[str, dict[str, Any]]:
        """Retain ANYmesher per-face optimization provenance."""

        diagnostics = getattr(mesh, "hybrid_diagnostics", {})
        if not isinstance(diagnostics, Mapping):
            return {}
        direct = diagnostics.get("quality_optimization_by_face", {})
        if isinstance(direct, Mapping) and direct:
            return {
                str(face_id): dict(values)
                for face_id, values in sorted(
                    direct.items(), key=lambda item: int(item[0])
                )
                if isinstance(values, Mapping)
            }
        by_face = diagnostics.get("triangulation_backend_by_face", {})
        if not isinstance(by_face, Mapping):
            return {}
        return {
            str(face_id): dict(values["quality_optimization"])
            for face_id, values in sorted(
                by_face.items(), key=lambda item: int(item[0])
            )
            if isinstance(values, Mapping)
            and isinstance(values.get("quality_optimization"), Mapping)
        }


    @staticmethod
    def _complex_geometry_summary(mesh) -> dict[str, Any]:
        """Retain ANYmesher's component strategy and alignment provenance."""

        diagnostics = getattr(mesh, "hybrid_diagnostics", {})
        if not isinstance(diagnostics, Mapping):
            return {}
        report = diagnostics.get("complex_geometry", {})
        result = dict(report) if isinstance(report, Mapping) else {}
        alignment_rejection = diagnostics.get("alignment_candidate_rejected")
        if isinstance(alignment_rejection, Mapping):
            result["alignment_candidate_rejected"] = dict(alignment_rejection)
        return result


    @staticmethod
    def _structured_layout_summary(mesh) -> dict[str, Any]:
        """Retain the reproducible ANYmesher structure-first plan/report."""

        diagnostics = getattr(mesh, "hybrid_diagnostics", {})
        if not isinstance(diagnostics, Mapping):
            return {}
        report = diagnostics.get("structured_layout", {})
        if isinstance(report, Mapping) and report:
            return dict(report)
        status = diagnostics.get("structured_layout_status")
        plan_hash = diagnostics.get("structured_plan_hash")
        quality = diagnostics.get("structured_quality")
        if status is None and plan_hash is None and not isinstance(quality, Mapping):
            return {}
        current: dict[str, Any] = {
            "status": status,
            "plan_hash": plan_hash,
        }
        if isinstance(quality, Mapping):
            current["quality"] = dict(quality)
        return current


    @staticmethod
    def _project_mesh_strategy(project: Project, requested: str | None) -> str:
        """Resolve the public hybrid strategy while preserving legacy auto."""

        from anymesher.hybrid import MeshingStrategy

        if requested is None:
            settings = project.native_mesh_settings
            backend = (
                "automatic"
                if settings is None
                else str(getattr(settings.backend, "value", settings.backend))
            )
            requested = "auto" if backend == "automatic" else backend
        token = str(requested).strip().lower()
        if token in _QUAD_PIPELINE_STRATEGIES:
            return token
        try:
            return MeshingStrategy(token).value
        except ValueError as error:
            choices = ", ".join(item.value for item in MeshingStrategy)
            raise ValueError(
                f"unknown meshing strategy {requested!r}; expected one of {choices}"
            ) from error


    @staticmethod
    def _project_structure_preference(
        project: Project, requested: str | None
    ) -> str:
        from anymesher.structured import StructurePreference

        if requested is None:
            settings = project.native_mesh_settings
            parameters = {} if settings is None else dict(settings.parameters)
            requested = str(parameters.get("structure_preference", "balanced"))
        try:
            return StructurePreference(str(requested).strip().lower()).value
        except ValueError as error:
            choices = ", ".join(item.value for item in StructurePreference)
            raise ValueError(
                f"unknown structure preference {requested!r}; expected one of {choices}"
            ) from error


    def _store_mesh_strategy(
        self,
        strategy: str,
        *,
        target_size: float,
        element_order: str,
        structure_preference: str = "balanced",
        quality_policy: Mapping[str, float] | None = None,
        mesh_controls: MeshControls | None = None,
        structured_controls: StructuredMeshControls | None = None,
        quad_options: object | None = None,
        layout_policy: str = "adaptive",
        quad_t3_minimum_angle: float | None = None,
        quad_t3_angle_action: str | None = None,
        geometry_approximation_error: float | None = None,
        regional_update: bool = False,
    ) -> None:
        """Persist a UI strategy through the existing native-settings schema."""

        from ..native_meshing import NativeMeshSettings

        current = self.project.native_mesh_settings
        if regional_update:
            # The request already carries the controls used by the preview.
            # Materializing defaults here changes the producer inputs of a
            # parent that was generated through a headless mesh session.
            if current is not None and current.target_size != target_size:
                self.project.set_native_mesh_settings(replace(current, target_size=target_size))
            return
        parameters = {} if current is None else current.to_dict()["parameters"]
        if geometry_approximation_error is not None:
            from ..model.project import checked_approximation_error
            parameters["geometry_approximation_error"] = checked_approximation_error(geometry_approximation_error)
        if strategy in _QUAD_PIPELINE_STRATEGIES:
            from ..quad_first import effective_quad_options

            parameters["quad_options"] = effective_quad_options(quad_options).to_dict()
            parameters["layout_policy"] = layout_policy
            if quad_t3_minimum_angle is not None:
                parameters["quad_t3_minimum_angle"] = float(quad_t3_minimum_angle)
            if quad_t3_angle_action is not None:
                parameters["quad_t3_angle_action"] = quad_t3_angle_action
        else:
            parameters.pop("quad_options", None)
            parameters.pop("layout_policy", None)
            parameters.pop("quad_t3_minimum_angle", None)
            parameters.pop("quad_t3_angle_action", None)
        parameters["structure_preference"] = structure_preference
        if mesh_controls is not None:
            parameters.update(mesh_controls.parameters())
        if structured_controls is not None:
            parameters.update(structured_controls.parameters())
        if quality_policy is not None:
            for key, value in quality_policy.items():
                parameters[f"mesh_quality_{key}"] = float(value)
        settings = NativeMeshSettings.create(
            target_size,
            element_order=element_order,
            backend="automatic" if strategy == "auto" else strategy,
            certification_mode=(
                mesh_controls.certification_mode if mesh_controls is not None
                else ("interactive" if current is None else current.certification_mode)
            ),
            controls=() if current is None else current.controls,
            parameters=parameters,
        )
        self.project.set_native_mesh_settings(settings)


    def generate_mesh(
        self,
        target_size: float,
        *,
        native_backend: str | None = None,
        strategy: str | None = None,
        structure_preference: str | None = None,
        quality_policy: Mapping[str, float] | None = None,
        mesh_controls: MeshControls | None = None,
        structured_controls: StructuredMeshControls | None = None,
        quad_options: object | None = None,
        layout_policy: str | None = None,
        quad_t3_minimum_angle: float | None = None,
        quad_t3_angle_action: str | None = None,
        geometry_approximation_error: float | None = None,
        automation: object | None = None,
        execution_policy: object | None = None,
        pool_lease: object | None = None,
        _regional_update: bool = False,
        _reference_repairs=None,
    ):
        """Generate a mesh synchronously for scripts and legacy integrations.

        The desktop Mesh task uses :meth:`generate_mesh_async`; keeping this
        method synchronous preserves the established headless/test contract.
        ``execution_policy``/``pool_lease`` are execution-only (see
        :mod:`anyfem.mesh_execution`); a warm pool lease stays in this process
        and is never transported into the Qt workbench.
        """

        resolved_strategy = self._project_mesh_strategy(self.project, strategy)
        if resolved_strategy in _QUAD_PIPELINE_STRATEGIES:
            quad_options, layout_policy, quad_t3_minimum_angle, quad_t3_angle_action = _quad_request(
                self.project.native_mesh_settings, quad_options, layout_policy,
                quad_t3_minimum_angle, quad_t3_angle_action,
            )
        if _regional_update and geometry_approximation_error is not None:
            raise ValueError("Changing geometric approximation requires full mesh generation")
        mesh_controls, structured_controls = _mesh_control_request(
            self.project, resolved_strategy, mesh_controls, structured_controls, updating=_regional_update)
        resolved_preference = self._project_structure_preference(
            self.project, structure_preference
        )
        with self.session.transaction("mesh settings"):
            self.project.target_size = float(target_size)
            self.project.seeding_overrides = dict(self.seeding_overrides)
            if native_backend is not None:
                self.project.set_native_triangulation_backend(native_backend)
            if resolved_strategy in _QUAD_PIPELINE_STRATEGIES:
                self.project.set_native_triangulation_backend("python")
            self._store_mesh_strategy(
                resolved_strategy,
                target_size=float(target_size),
                regional_update=_regional_update,
                geometry_approximation_error=geometry_approximation_error,
                element_order=self.project.element_order,
                structure_preference=resolved_preference,
                quality_policy=quality_policy,
                mesh_controls=mesh_controls,
                structured_controls=structured_controls,
                quad_options=quad_options,
                layout_policy=layout_policy or "existing",
                quad_t3_minimum_angle=quad_t3_minimum_angle,
                quad_t3_angle_action=quad_t3_angle_action,
            )
        requested_backend = self.project.native_triangulation_backend
        effective_native_backend = (
            None if resolved_strategy == "mapped" else requested_backend
        )
        if _regional_update:
            self._refuse_regional_parent()
        ticket = publication_ticket(self)
        settings = MeshSettings.create(
            target_size, element_order=self.project.element_order, overrides=self.seeding_overrides,
            strategy=resolved_strategy, structure_preference=resolved_preference,
            quality_policy=quality_policy, controls=mesh_controls, structured_controls=structured_controls,
            quad_options=quad_options, layout_policy=layout_policy,
            quad_t3_minimum_angle=15.0 if quad_t3_minimum_angle is None else quad_t3_minimum_angle,
            quad_t3_angle_action=quad_t3_angle_action or "error", automation=automation,
            execution_policy=execution_policy)
        from ..regional_dispatch import capture_regional_baseline, generate_regional_update
        update = None
        if _regional_update:
            parent, baseline = self._regional_parent(ticket)
            if unchanged_record(self, ticket, settings, baseline):
                self.set_status("mesh is up to date")
                return parent
            update = generate_regional_update(
                self.project, settings, baseline, parent,
                node_high_water=ticket.allocation.node_high_water,
                element_high_water=ticket.allocation.element_high_water)
            created_mesh = update.mesh
        else:
            created_mesh = self.project.generate_mesh(
                target_size,
                overrides=self.seeding_overrides,
                strategy=resolved_strategy,
                structure_preference=resolved_preference,
                quality_policy=quality_policy,
                mesh_controls=mesh_controls,
                structured_controls=structured_controls,
                quad_options=quad_options,
                layout_policy=layout_policy,
                quad_t3_minimum_angle=quad_t3_minimum_angle,
                quad_t3_angle_action=quad_t3_angle_action,
                automation=automation,
                execution_policy=execution_policy,
                pool_lease=pool_lease,
            )
        # Offsets the mesher was handed for this mesh (numbering returns a new object).
        mesher_offsets = None if update else getattr(created_mesh, "_anyfem_mesher_beam_offsets", None)
        automation_result = created_mesh.hybrid_diagnostics.get("automation", {})
        inspection_only = automation_result.get("status") == "inspection_only"
        if update is None and not inspection_only:
            created_mesh = number_full_mesh(created_mesh, ticket.allocation, source_geometry=self.project.geometry)
        from anymesher import verify_mesh_quality

        mesh_input_hash = canonical_hash(
            {
                "target_size": float(target_size),
                "overrides": dict(self.seeding_overrides),
                "element_order": self.project.element_order,
                "strategy": resolved_strategy,
                "quad_options": (
                    None if quad_options is None else quad_options.to_dict()
                ),
                "layout_policy": layout_policy if resolved_strategy in _QUAD_PIPELINE_STRATEGIES else None,
                **({"quad_t3_angle_rule": {
                    "minimum_angle": quad_t3_minimum_angle,
                    "action": quad_t3_angle_action,
                }} if resolved_strategy in _QUAD_PIPELINE_STRATEGIES and (
                    quad_t3_minimum_angle != 15.0 or quad_t3_angle_action != "error"
                ) else {}),
                "structure_preference": (
                    resolved_preference if resolved_strategy == "auto" else None
                ),
                "native_backend": effective_native_backend,
                # Only a model that selects a seam policy adds a key: every other hash is unchanged.
                **({} if seam_policy_of(self.project.native_mesh_settings) is None
                   else {"seam_policy": seam_policy_of(self.project.native_mesh_settings)}),
                "controls": (None if mesh_controls is None else mesh_controls.effective_dict(resolved_strategy)),
                "quality_policy": (
                    dict(quality_policy or {}) if resolved_strategy == "auto" else None
                ),
                "structured_controls": (
                    structured_controls.effective_dict()
                    if structured_controls is not None and resolved_strategy == "auto"
                    else None
                ),
                **({"automation": automation.to_dict()} if automation is not None else {}),
            }
        )
        preparation = dict(created_mesh.structural_preparation if update is not None
                           else self.project._last_mesh_preparation)
        mesh_hash = mesh_semantic_hash(
            created_mesh,
            model_hash=self.session.revision.model_hash,
            mesh_input_hash=mesh_input_hash,
            structural_preparation=preparation,
        )
        quality = verify_mesh_quality(created_mesh).as_dict()
        record = MeshRecord(
            name=f"Mesh {len(self.project.mesh_records) + 1}",
            source_model_hash=self.session.revision.model_hash,
            mesh_input_hash=mesh_input_hash,
            mesh_hash=mesh_hash,
            status="inspection_only" if inspection_only else "completed",
            structural_preparation=preparation,
            summary={
                "nodes": created_mesh.num_nodes,
                "elements": created_mesh.num_elements,
                "native_backend_requested": effective_native_backend,
                "strategy_requested": resolved_strategy,
                "quad_options_requested": (
                    None if quad_options is None else quad_options.to_dict()
                ),
                "layout_policy_requested": layout_policy if resolved_strategy in _QUAD_PIPELINE_STRATEGIES else None,
                "quad_t3_angle_rule_requested": (
                    {"minimum_angle": quad_t3_minimum_angle,
                     "action": quad_t3_angle_action}
                    if resolved_strategy in _QUAD_PIPELINE_STRATEGIES else None
                ),
                "quad_t3_angle_rule": created_mesh.hybrid_diagnostics.get("t3_angle_rule"),
                "mesh_quality_certifiable": _mesh_quality_certifiable(created_mesh.hybrid_diagnostics),
                "automation_requested": (
                    None if automation is None else automation.to_dict()
                ),
                "strict_high_order_status": created_mesh.hybrid_diagnostics.get(
                    "high_order_geometry", {}
                ).get("status"),
                "controls_requested": (None if mesh_controls is None else mesh_controls.effective_dict(resolved_strategy)),
                "structured_controls_requested": (
                    structured_controls.effective_dict()
                    if structured_controls is not None and resolved_strategy == "auto"
                    else None
                ),
                "strategy_by_face": self._meshing_strategy_summary(created_mesh),
                "structured_layout": self._structured_layout_summary(created_mesh),
                "complex_geometry": self._complex_geometry_summary(created_mesh),
                "quality_optimization_by_face": (
                    self._mesh_quality_optimization_summary(created_mesh)
                ),
                "triangulation_backend_by_face": (
                    self._triangulation_backend_summary(created_mesh)
                ),
                "automatic_intersections": int(
                    getattr(created_mesh, "automatic_intersections", 0)
                ),
                "automatic_beam_connections": int(
                    getattr(created_mesh, "automatic_beam_connections", 0)
                ),
                "automatic_shell_connections": int(
                    getattr(created_mesh, "automatic_shell_connections", 0)
                ),
                "quality": quality,
                "automation": dict(automation_result),
                "execution": dict(
                    getattr(self.project, "_last_mesh_execution", {}) or {}
                ),
                "automatic_selection": (
                    dict(selection)
                    if isinstance(
                        selection := (
                            getattr(self.project, "_last_mesh_execution", {}) or {}
                        ).get("automatic_selection"),
                        Mapping,
                    )
                    else None
                ),
                **beam_end_summary(checked_beam_end_gaps(self.project, mesh=created_mesh)),
                "solver_admission": "BLOCKED" if inspection_only else "ADMITTED",
            },
        )
        if inspection_only:
            with self.session.transaction("record inspection mesh", solver_affecting=False):
                self.project.mesh_records[record.id] = record
        else:
            baseline = (update.baseline if update is not None
                        else capture_regional_baseline(self.project, settings, created_mesh))
            commit_generated_mesh(self, ticket, record, created_mesh, baseline,
                                  retained_nodes=update.retained_nodes if update else (),
                                  retained_elements=update.retained_elements if update else (),
                                  repairs=_reference_repairs, settings_hash=settings.input_hash,
                                  mesher_offsets=mesher_offsets)
        self._mesh_details_record_id = record.id
        self._meshes[record.id] = created_mesh
        if inspection_only:
            self._inspection_mesh = created_mesh
            self.show_inspection_mesh()
            self.set_status(_mesh_status(record, "Mesh created â€” inspection only; solver admission is blocked"))
        else:
            self.mesh = created_mesh
            self._inspection_mesh = None
            self.solution = None
            self.mesh_record_id = record.id
            self.set_status(_mesh_status(record,
                f"Mesh created â€” ready to solve: {created_mesh.num_nodes} nodes, "
                f"{created_mesh.num_elements} elements; "
                f"{getattr(created_mesh, 'automatic_intersections', 0)} plate "
                "intersection(s) imprinted; "
                f"{getattr(created_mesh, 'automatic_beam_connections', 0)} beam "
                "connection(s) created; "
                f"{getattr(created_mesh, 'automatic_shell_connections', 0)} shell "
                "T-junction tie(s) created; "
                f"max aspect {quality['max_aspect_ratio']:.3g}, "
                f"warp {quality['max_warp']:.3g}"
            ))
            self.show_mesh()
        self.refresh_panels()
        return created_mesh

    def _refuse_regional_parent(self, parent_id=None):
        """Offset-rule and changed-offset refusals of the Update mesh parent.

        Called before the publication ticket, which reads retained meshes.
        """
        if parent_id is None:
            numbering = self.project.mesh_numbering
            parent_id = (numbering.active_mesh_id if numbering.generation
                         else getattr(self, "mesh_record_id", None))
        record = self.project.mesh_records.get(parent_id)
        from ..beam_offset_rule import REFUSAL, has_rule_stale_records, is_rule_stale
        if (record is None and has_rule_stale_records(self.project)) or (
                record is not None and is_rule_stale(record)):
            raise ValueError(REFUSAL)
        from .mesh_publication import require_regional_parent
        require_regional_parent(self.project, record)
        return record

    def _regional_parent(self, ticket):
        record = self._refuse_regional_parent(ticket.parent_id)
        baseline = record.summary.get("regional_baseline") if record else None
        if baseline is None:
            if record is not None and record.summary.get("regional_refusal"):
                raise ValueError(record.summary["regional_refusal"])
            raise ValueError("Update mesh requires a supported generated baseline. Use Generate mesh to rebuild.")
        return retained_mesh(self, record.id), baseline

    def update_mesh(self, target_size, *, reference_repairs=None, **settings):
        """Regenerate the affected part of the last published mesh synchronously."""
        return self.generate_mesh(target_size, _regional_update=True, _reference_repairs=reference_repairs, **settings)

    def update_mesh_async(self, target_size, *, reference_repairs=None, candidate_review=None, **settings):
        return self.generate_mesh_async(target_size, _regional_update=True, _reference_repairs=reference_repairs,
                                        _candidate_review=candidate_review, **settings)

    def preview_regional_update(self, target_size, *, include_impact=False, **settings):
        """Describe the update and optionally return its confirmed source owners."""
        return self.generate_mesh_async(target_size, _preview_update=True, _preview_impact=include_impact, **settings)


    def generate_mesh_async(
        self,
        target_size: float,
        *,
        native_backend: str | None = None,
        strategy: str | None = None,
        structure_preference: str | None = None,
        quality_policy: Mapping[str, float] | None = None,
        mesh_controls: MeshControls | None = None,
        structured_controls: StructuredMeshControls | None = None,
        quad_options: object | None = None,
        layout_policy: str | None = None,
        quad_t3_minimum_angle: float | None = None,
        quad_t3_angle_action: str | None = None,
        geometry_approximation_error: float | None = None,
        automation: object | None = None,
        execution_policy: object | None = None,
        _regional_update: bool = False,
        _preview_update: bool = False,
        _preview_impact: bool = False,
        _reference_repairs=None,
        _candidate_review=None,
    ) -> MeshRecord:
        """Submit meshing from an immutable snapshot and return immediately.

        ``execution_policy`` is execution-only and crosses to the worker as a
        plain picklable value; warm pool leases are deliberately not accepted
        here (they stay local to a script's own process).
        """

        if self.mesh_task_manager.busy:
            raise ValueError("a mesh is already being generated")
        resolved_strategy = self._project_mesh_strategy(self.project, strategy)
        if resolved_strategy in _QUAD_PIPELINE_STRATEGIES:
            quad_options, layout_policy, quad_t3_minimum_angle, quad_t3_angle_action = _quad_request(
                self.project.native_mesh_settings, quad_options, layout_policy,
                quad_t3_minimum_angle, quad_t3_angle_action,
            )
        if (_regional_update or _preview_update) and geometry_approximation_error is not None:
            raise ValueError("Changing geometric approximation requires full mesh generation")
        mesh_controls, structured_controls = _mesh_control_request(
            self.project, resolved_strategy, mesh_controls, structured_controls, updating=_regional_update or _preview_update)
        resolved_preference = self._project_structure_preference(
            self.project, structure_preference
        )
        settings = MeshSettings.create(
            target_size,
            element_order=self.project.element_order,
            overrides=self.seeding_overrides,
            strategy=resolved_strategy,
            structure_preference=resolved_preference,
            quality_policy=quality_policy,
            controls=mesh_controls,
            structured_controls=structured_controls,
            quad_options=quad_options,
            layout_policy=layout_policy or "existing",
            quad_t3_minimum_angle=(15.0 if quad_t3_minimum_angle is None
                                   else quad_t3_minimum_angle),
            quad_t3_angle_action=("error" if quad_t3_angle_action is None
                                  else quad_t3_angle_action),
            automation=automation,
            execution_policy=execution_policy,
        )
        if _preview_update:
            from ..regional_dispatch import plan_regional_update
            self._refuse_regional_parent()
            ticket = publication_ticket(self)
            parent_mesh, baseline = self._regional_parent(ticket)
            plan = plan_regional_update(self.project, settings, baseline)
            if _preview_impact:
                from ..mesh_preview import mesh_update_preview
                return mesh_update_preview(plan, baseline, parent_mesh, ticket.parent_id)
            return plan.description
        with self.session.transaction("mesh settings"):
            self.project.target_size = settings.target_size
            self.project.seeding_overrides = dict(settings.overrides)
            if native_backend is not None:
                self.project.set_native_triangulation_backend(native_backend)
            if resolved_strategy in _QUAD_PIPELINE_STRATEGIES:
                self.project.set_native_triangulation_backend("python")
            self._store_mesh_strategy(
                resolved_strategy,
                target_size=settings.target_size,
                regional_update=_regional_update,
                geometry_approximation_error=geometry_approximation_error,
                element_order=settings.element_order,
                structure_preference=resolved_preference,
                quality_policy=quality_policy,
                mesh_controls=mesh_controls,
                structured_controls=structured_controls,
                quad_options=quad_options,
                layout_policy=layout_policy or "existing",
                quad_t3_minimum_angle=quad_t3_minimum_angle,
                quad_t3_angle_action=quad_t3_angle_action,
            )
        requested_backend = self.project.native_triangulation_backend
        effective_native_backend = (
            None if settings.strategy == "mapped" else requested_backend
        )
        if _regional_update:
            self._refuse_regional_parent()
        ticket = publication_ticket(self)
        if _regional_update:
            from ..mesh_jobs import RegionalJobInput
            from anymesher.serialize import mesh_to_dict
            parent, baseline = self._regional_parent(ticket)
            unchanged = unchanged_record(self, ticket, settings, baseline)
            if unchanged:
                self.set_status("mesh is up to date")
                return unchanged
            regional = RegionalJobInput(baseline, mesh_to_dict(parent),
                                        ticket.allocation.node_high_water,
                                        ticket.allocation.element_high_water)
            settings = replace(settings, regional=regional)
        else:
            settings = replace(settings, publication_allocation=ticket.allocation)
        snapshot = self.session.snapshot()
        from .mesh_publication import require_snapshot_of_ticket
        require_snapshot_of_ticket(snapshot, ticket)
        if not _regional_update:
            settings = replace(settings, intersection_plan=plan_shelf(self).request(self.project))
        record = MeshRecord(
            name=f"Mesh {len(self.project.mesh_records) + 1}",
            source_model_hash=snapshot.revision.model_hash,
            mesh_input_hash=canonical_hash(
                {
                    "mesh_settings": settings.input_hash,
                    "native_backend": effective_native_backend,
                    **({} if seam_policy_of(self.project.native_mesh_settings) is None
                       else {"seam_policy": seam_policy_of(self.project.native_mesh_settings)}),
                }
            ),
            mesh_hash="",
            status="running",
            summary={
                "target_size": settings.target_size,
                "element_order": settings.element_order,
                "native_backend_requested": effective_native_backend,
                "strategy_requested": settings.strategy,
                "quad_options_requested": (
                    None if settings.quad_options is None else settings.quad_options.to_dict()
                ),
                "layout_policy_requested": settings.layout_policy if settings.strategy in _QUAD_PIPELINE_STRATEGIES else None,
                "quad_t3_angle_rule_requested": (
                    {"minimum_angle": settings.quad_t3_minimum_angle,
                     "action": settings.quad_t3_angle_action}
                    if settings.strategy in _QUAD_PIPELINE_STRATEGIES else None
                ),
                "automation_requested": (
                    None if settings.automation is None else settings.automation.to_dict()
                ),
                "controls_requested": (None if mesh_controls is None else mesh_controls.effective_dict(settings.strategy)),
                "structured_controls_requested": (
                    structured_controls.effective_dict()
                    if structured_controls is not None and settings.strategy == "auto"
                    else None
                ),
                "structure_preference": (
                    settings.structure_preference
                    if settings.strategy == "auto"
                    else None
                ),
                "execution": {
                    "requested": (
                        None
                        if settings.execution_policy is None
                        else settings.execution_policy.describe()
                    )
                },
                "status": "running",
            },
        )
        with self.session.transaction("queue mesh", solver_affecting=False):
            self.project.mesh_records[record.id] = record
        try:
            self.mesh_task_manager.submit(record.id, snapshot, settings)
        except BaseException:
            with self.session.transaction("remove failed mesh submission", solver_affecting=False):
                self.project.mesh_records.pop(record.id, None)
            raise
        self._active_mesh_task_id = record.id
        self.__dict__.setdefault("_mesh_submissions", {})[record.id] = _MeshSubmission(
            ticket, settings, _reference_repairs, _candidate_review, record)
        self._mesh_details_record_id = record.id
        self.set_status("meshing in background from immutable model snapshot")
        self.refresh_panels()
        return record


    @property
    def mesh_job_running(self) -> bool:
        return self.mesh_task_manager.busy


    def cancel_mesh(self) -> bool:
        """Request cancellation at the next safe meshing phase."""

        job_id = self.mesh_task_manager.active_job_id
        if job_id is None or not self.mesh_task_manager.cancel(job_id):
            return False
        record = self.project.mesh_records.get(job_id)
        if record is not None:
            with self.session.transaction("cancel mesh", solver_affecting=False):
                record.status = "cancelling"
                record.summary["status"] = "cancelling"
        self.set_status("cancelling mesh; waiting for the current safe phase")
        self.refresh_panels()
        return True


    def mesh_record_state(self, record: MeshRecord) -> str:
        """Return persisted state with revision-based staleness applied."""

        session = self.session
        # The project equals its committed revision outside a transaction and
        # while the revision is being published.  Inside an open transaction
        # the state is computed against the live model and nothing is cached.
        cacheable = (not getattr(session, "_transaction_depth", 0)
                     or getattr(session, "_publishing_revision", False))
        live = None
        if not cacheable and record.status in ("completed", "inspection_only", "stale"):
            from .mesh_publication import current_mesh_sources
            live = current_mesh_sources(self.project)
        reference = live[0] if live is not None else session.revision.model_hash
        if record.status in ("completed", "inspection_only", "stale") and (
            record.source_model_hash
            and record.source_model_hash != reference
        ):
            sources = record.summary.get("mesh_sources")
            if sources is not None:
                from copy import deepcopy
                from .mesh_publication import BEAM_OFFSETS_KEY, changed_mesh_sources, current_mesh_sources
                # Outside a transaction the current sources are computed once
                # per revision and each record's verdict is cached against
                # copies of its own inputs, so a tree refresh pays the
                # comparison once per edit, not per record per paint.
                revision = session.revision.model_hash
                offsets = record.summary.get(BEAM_OFFSETS_KEY)
                if cacheable:
                    memo = self.__dict__.get("_mesh_source_memo")
                    if memo is None or memo[0] != revision:
                        memo = self.__dict__["_mesh_source_memo"] = (revision, current_mesh_sources(self.project), {})
                    current, verdicts = memo[1], memo[2]
                    hit = verdicts.get(record.id)
                    if (hit is not None and hit[1] == record.source_model_hash and hit[4] == record.kind
                            and hit[2] == sources and hit[3] == offsets):
                        changed = hit[0]
                    else:
                        changed = bool(changed_mesh_sources(self.project, record, current))
                        verdicts[record.id] = (changed, record.source_model_hash,
                                               deepcopy(sources), deepcopy(offsets), record.kind)
                else:
                    changed = bool(changed_mesh_sources(self.project, record, live))
                if not changed:
                    return str(record.status)
            return "stale"
        return str(record.status)


    def _poll_mesh_jobs(self) -> None:
        for event in self.mesh_task_manager.poll():
            if event.kind in ("failed", "cancelled"):
                plan_shelf(self).job_failed(event.message if event.kind == "failed" else event.payload)
            record = self.project.mesh_records.get(event.job_id)
            if record is None:                  # deleted while it ran
                if event.kind not in ("started", "progress", "cancelling"):
                    self._mesh_submissions.pop(event.job_id, None)
                continue
            submission = self._mesh_submissions.get(record.id)
            review_pending = event.kind == "completed" and submission is not None and submission.candidate_review is not None
            if not review_pending:
                self._observe_run_event("mesh", event)
            if event.kind in ("started", "progress"):
                self.set_status(event.message)
                continue
            if event.kind == "cancelling":
                self.set_status(event.message)
                continue

            if event.kind == "completed":
                result = event.payload
                if not isinstance(result, MeshJobResult):
                    continue
                plan_shelf(self).offer(result.intersection_plan)
                current = record.source_model_hash == self.session.revision.model_hash
                submission = self._mesh_submissions.pop(record.id)
                ticket, settings = submission.ticket, submission.settings
                repairs, review = submission.reference_repairs, submission.candidate_review
                inspection_only = result.mesh.hybrid_diagnostics.get("automation", {}).get("status") == "inspection_only"
                if current:
                    try:
                        check_ticket(self, ticket)
                    except ValueError:
                        current = False
                if current and not inspection_only:
                    try:
                        baseline = result.regional_baseline
                        if settings.regional is not None:
                            if review is not None:
                                from ..mesh_preview import prepared_cell_preview
                                old = retained_mesh(self, ticket.parent_id)
                                verify_published_content(self.project.mesh_records.get(ticket.parent_id), old)
                                preview = prepared_cell_preview(ticket.parent_id, old, result.mesh,
                                                               result.retained_element_ids, (baseline or {}).get("last_update", {}))
                                try:
                                    accepted = review(preview=preview, old_mesh=old)
                                except Exception as error:
                                    raise RuntimeError(f"Prepared mesh review failed: {error}") from error
                                check_ticket(self, ticket)
                                if not accepted:
                                    with self.session.transaction("decline prepared mesh", solver_affecting=False):
                                        record = submission.bind_handle(self.project)
                                        record.status = "cancelled"
                                        record.summary["status"] = "cancelled"
                                    self._observe_run_event("mesh", replace(event, kind="cancelled",
                                                                            message="Prepared mesh update declined", payload=None))
                                    if self._active_mesh_task_id == event.job_id:
                                        self._active_mesh_task_id = None
                                    self.set_status("Prepared mesh update cancelled")
                                    self.refresh_all()
                                    continue
                        # Stage the public record separately from its running row.
                        record = replace(record, summary=dict(record.summary), status="completed",
                                         mesh_input_hash=result.mesh_input_hash or record.mesh_input_hash,
                                         structural_preparation=dict(result.structural_preparation))
                        commit_generated_mesh(self, ticket, record, result.mesh, baseline,
                                              retained_nodes=result.retained_node_ids,
                                              retained_elements=result.retained_element_ids, repairs=repairs,
                                              settings_hash=settings.input_hash)
                        result = replace(result, mesh_hash=record.mesh_hash,
                                         structural_preparation=record.structural_preparation)
                    except (ValueError, OverflowError, RuntimeError, OSError) as error:
                        if event.job_id not in self.project.mesh_records:
                            continue
                        with self.session.transaction("refused mesh publication", solver_affecting=False):
                            refused = submission.bind_handle(self.project)
                            refused.status = "failed"
                            refused.summary["status"] = "failed"
                            refused.diagnostics.append(str(error))
                        self.set_status(str(error), error=True)
                        if review_pending:
                            self._observe_run_event("mesh", replace(event, kind="failed", message=str(error), payload=None))
                        if self._active_mesh_task_id == event.job_id:
                            self._active_mesh_task_id = None
                        self.refresh_all()
                        continue
                if review_pending:
                    self._observe_run_event("mesh", event)
                if not current or inspection_only:
                    record.summary["provisional_numbers"] = True
                with self.session.transaction(
                    "record completed mesh", solver_affecting=False
                ):
                    record = submission.bind_handle(self.project)
                    record.mesh_hash = result.mesh_hash
                    record.structural_preparation = dict(
                        result.structural_preparation
                    )
                    automation_result = result.mesh.hybrid_diagnostics.get("automation", {})
                    inspection_only = (
                        isinstance(automation_result, Mapping)
                        and automation_result.get("status") == "inspection_only"
                    )
                    record.status = (
                        "stale" if not current else
                        "inspection_only" if inspection_only else "completed"
                    )
                    record.summary.update(
                        {
                            "status": record.status,
                            "nodes": result.mesh.num_nodes,
                            "elements": result.mesh.num_elements,
                            "strict_high_order_status": result.mesh.hybrid_diagnostics.get(
                                "high_order_geometry", {}
                            ).get("status"),
                            "quad_t3_angle_rule": result.mesh.hybrid_diagnostics.get("t3_angle_rule"),
                            "mesh_quality_certifiable": _mesh_quality_certifiable(result.mesh.hybrid_diagnostics),
                            "strategy_by_face": self._meshing_strategy_summary(
                                result.mesh
                            ),
                            "structured_layout": self._structured_layout_summary(
                                result.mesh
                            ),
                            "complex_geometry": self._complex_geometry_summary(
                                result.mesh
                            ),
                            "quality_optimization_by_face": (
                                self._mesh_quality_optimization_summary(
                                    result.mesh
                                )
                            ),
                            "triangulation_backend_by_face": (
                                self._triangulation_backend_summary(result.mesh)
                            ),
                            "automatic_intersections": int(
                                getattr(result.mesh, "automatic_intersections", 0)
                            ),
                            "automatic_beam_connections": int(
                                getattr(result.mesh, "automatic_beam_connections", 0)
                            ),
                            "automatic_shell_connections": int(
                                getattr(result.mesh, "automatic_shell_connections", 0)
                            ),
                            "quality": dict(result.quality),
                            "automation": dict(automation_result),
                            "execution": dict(result.execution),
                            "automatic_selection": (
                                dict(result.execution["automatic_selection"])
                                if isinstance(
                                    result.execution.get("automatic_selection"), Mapping
                                )
                                else None
                            ),
                            **beam_end_summary(result.beam_end_gaps),
                            "mesh_validity": "VALID",
                            "solver_admission": (
                                "BLOCKED" if inspection_only else "ADMITTED"
                            ),
                        }
                    )
                self._meshes[record.id] = result.mesh
                if current:
                    self._mesh_details_record_id = record.id
                    if inspection_only:
                        self._inspection_mesh = result.mesh
                        self.show_inspection_mesh()
                        self.set_status(_mesh_status(record,
                            "Mesh created â€” inspection only; solver admission is blocked"
                        ))
                    else:
                        self._inspection_mesh = None
                        self.mesh = result.mesh
                        self.mesh_record_id = record.id
                        self.solution = None
                        self.show_mesh()
                        quality = result.quality
                        used_method = automation_result.get("selected_method")
                        method_note = (
                            f"; method used: {used_method}"
                            if used_method is not None else ""
                        )
                        self.set_status(_mesh_status(record,
                            f"Mesh created â€” ready to solve: {result.mesh.num_nodes} nodes, "
                            f"{result.mesh.num_elements} elements{method_note}; "
                            f"{getattr(result.mesh, 'automatic_intersections', 0)} "
                            "plate intersection(s) imprinted; "
                            f"{getattr(result.mesh, 'automatic_beam_connections', 0)} "
                            "beam connection(s) created; "
                            f"{getattr(result.mesh, 'automatic_shell_connections', 0)} "
                            "shell T-junction tie(s) created; "
                            f"max aspect {float(quality['max_aspect_ratio']):.3g}, "
                            f"warp {float(quality['max_warp']):.3g}"
                        ))
                else:
                    self.set_status(
                        "mesh completed for an older model revision and was retained as stale"
                    )
            elif event.kind == "cancelled":
                with self.session.transaction(
                    "record cancelled mesh", solver_affecting=False
                ):
                    if submission is not None:
                        record = submission.bind_handle(self.project)
                    record.status = "cancelled"
                    record.summary["status"] = "cancelled"
                self.set_status("mesh generation cancelled")
            elif event.kind == "failed":
                incomplete = (
                    isinstance(event.payload, Mapping)
                    and event.payload.get("type") == "MeshRecoveryIncomplete"
                )
                with self.session.transaction("record failed mesh", solver_affecting=False):
                    if submission is not None:
                        record = submission.bind_handle(self.project)
                    record.status = "incomplete" if incomplete else "failed"
                    record.summary["status"] = record.status
                    if event.payload:
                        record.diagnostics.append(event.payload)
                self.set_status(
                    f"mesh generation {record.status}: {event.message}",
                    error=True,
                    diagnostic=event.payload,
                )
            self._active_mesh_task_id = None
            self._mesh_submissions.pop(record.id, None)
            self.refresh_all()


    def confirm_untrusted_code(self, items) -> bool:
        """Ask the user to approve pressure code that came from a file.

        ``items`` are ``(load case, pressure name, code)``. A frontend that can
        show the code overrides this; the default refuses, so headless use
        never runs code it was not told to trust.
        """

        return False

    def _require_trusted_pressure_code(self) -> None:
        pending = self.project.untrusted_code()
        if not pending:
            return
        if not self.confirm_untrusted_code(pending):
            names = ", ".join(f"{case}: {name}" for case, name, _code in pending)
            raise ValueError(
                "this project contains pressure code that has not been "
                f"approved on this machine ({names}). Review it and approve it "
                "(anyloads.trust_code), or remove it, before solving."
            )
        from anyloads import trust_code

        for _case, _name, code in pending:
            trust_code(code)

    def solve(
        self, analysis: str = "Linear static", *,
        output_request_ids: Iterable[str] = (), **options: Any,
    ) -> None:
        """Queue an analysis against an immutable document/mesh snapshot."""

        if self.mesh is None:
            if self._inspection_mesh is not None:
                raise ValueError("inspection-only mesh cannot be solved; generate an admitted mesh first")
            from ..beam_offset_rule import REFUSAL, is_rule_stale
            for shown in (self.project.mesh_numbering.active_mesh_id, getattr(self, "_mesh_details_record_id", None)):
                record = self.project.mesh_records.get(shown or "")
                if record is not None and is_rule_stale(record):
                    raise ValueError(REFUSAL)
            if self.project.mesh_numbering.active_mesh_id:
                raise ValueError("the published mesh is stale after a model edit; update or rebuild the mesh before solving")
            raise ValueError("generate a mesh first")
        if self.project.mesh_numbering.active_mesh_id:
            active = self.project.mesh_records.get(self.project.mesh_numbering.active_mesh_id)
            if (active is None or active.id != self.mesh_record_id
                    or self.mesh_record_state(active) != "completed"):
                raise ValueError("the selected mesh is stale; update or rebuild the mesh before solving")
        if getattr(self.mesh, "hybrid_diagnostics", {}).get("automation", {}).get("status") == "inspection_only":
            raise ValueError("inspection-only mesh cannot be solved")
        try:
            function = ANALYSES[analysis]
        except KeyError:
            raise ValueError(f"unknown analysis {analysis!r}") from None
        self._require_trusted_pressure_code()

        self.analysis = analysis
        if isinstance(output_request_ids, str):
            raise ValueError("output request IDs must be a sequence, not a string")
        submitted_options = dict(options)
        target_kind = "none" if analysis == "Modal" else "load_case"
        target_id = str(options.get("load_case", "default"))
        if options.get("combination") is not None:
            target_kind = "combination"
            target_id = str(options["combination"])
        if analysis == "Batch linear static":
            # A batch has no single case; it solves every case it is given.
            target_kind = "load_cases"
            target_id = "batch"
        definition = AnalysisDefinition(
            name=f"{analysis} {len(self.project.analyses) + 1}",
            type=analysis.lower().replace(" ", "_"),
            target_kind=target_kind,
            target_id=target_id,
            settings=_record_settings(options),
            output_request_ids=tuple(output_request_ids),
        )
        for request_id in definition.output_request_ids:
            request = self.project.output_requests.get(request_id)
            if request is None:
                raise ValueError(f"output request {request_id!r} is unavailable")
            problems = request.problems_for_analysis(definition.type)
            if problems:
                raise ValueError("; ".join(problems))
        from .output_requests import freeze_output_requests
        output_scopes = freeze_output_requests(
            self.project, definition.output_request_ids, self.mesh,
            mesh_id=str(getattr(self, "mesh_record_id", "")),
        )
        job_options = dict(options)
        if self.imported is not None:
            # An imported model is already built and has no geometry to mesh,
            # so it goes straight to the analysis.
            # Public codecs own immutable geometry/mesh state (including
            # mapping proxies); generic deepcopy is not a valid job boundary.
            submitted_project=self.session.snapshot().thaw()
            from ..io.sesam import import_sesam_bytes
            _,source_contents=self.imported.artifact_embedding()
            submitted_import=import_sesam_bytes(source_contents,source_name=self.imported.source.name if self.imported.source is not None else "embedded.FEM")
            case=submitted_project.load_cases.get(str(options.get("load_case",self.active_case())))
            if options.get("combination") is not None:
                from ..solve.build import _build_combination
                case=_build_combination(submitted_project,submitted_import.mesh,submitted_import.fe_model,str(options["combination"]))
            options = {
                key: value
                for key, value in options.items()
                if key not in ("load_case", "combination")
            }
            built = submitted_import.built(case, project=submitted_project)
            job_options = {
                key: value
                for key, value in job_options.items()
                if key not in ("load_case", "combination")
            }
            job_options["built"] = built
        else:
            # Use ANYmesher's public versioned codec as the immutable job
            # boundary.  Mesh provenance can contain ANYgeometry read-only
            # mapping views, which deliberately cannot be deep-copied.
            job_options["mesh"] = clone_mesh_for_job(self.mesh)

        # Do not leave an analysis definition behind when preparation of the
        # immutable job input fails (for example, an invalid mesh artifact).
        with self.session.transaction("create analysis", solver_affecting=False):
            self.project.analyses[definition.id] = definition

        mesh_hash = ""
        mesh_record = self.project.mesh_records.get(
            getattr(self, "mesh_record_id", "")
        )
        if mesh_record is not None:
            mesh_hash = mesh_record.mesh_hash
        request_flags = _requested_recovery(output_scopes)
        record = self.job_manager.submit(
            definition,
            self.session.snapshot(),
            _execute_analysis_job,
            mesh_hash=mesh_hash,
            kwargs={
                "solver_function": function,
                "analysis_name": analysis,
                "options": job_options,
                **request_flags,
            },
            name=definition.name,
            **_job_submit_options(request_flags),
        )
        self.active_job_id = record.id
        input_report = _submitted_input_report(
            self.project,
            definition,
            submitted_options,
            self.mesh,
            revision=self.session.revision.sequence,
            model_hash=self.session.revision.model_hash,
            mesh_hash=mesh_hash,
            output_scopes=output_scopes,
        )
        self.submitted_input_reports[record.id] = input_report
        solve_panel = self.panels.get("Solve")
        if solve_panel is not None:
            solve_panel.begin_job(
                definition.name,
                record.id,
                input_report,
            )
        self.set_status(f"queued {definition.name}")
        self.refresh_panels()
        self.job_status.refresh()


    def cancel_solve(self) -> None:
        self.worker.cancel()


    def _on_solved(
        self,
        solution,
        job_id: str | None = None,
        completion: str = "completed",
    ) -> None:
        if job_id is not None:
            job=self.project.jobs.get(job_id)
            if job is None:
                return  # Completion belongs to a replaced/removed document.
            self.solutions[job_id] = solution
            if self._job_is_stale(job):
                self.set_status(f"retained stale result for {job.name}; active model unchanged")
                self.panels["Solve"].append_progress(f"{completion}: retained stale result")
                self.refresh_panels()
                return
            self.active_job_id = job_id
        self.solution = solution
        shapes = getattr(solution, "shapes", None)
        # Nonlinear snapshots are a path to the submitted result; open on the
        # last converged state while retaining every real increment for the
        # navigator and playback controls.
        self.shape_index = (
            len(shapes) - 1 if shapes and hasattr(solution, "steps") else 0
        )
        self.set_status(solution.summary())
        panel = self.panels["Solve"]
        panel.append_progress(completion)
        panel.append_report(_solution_report(solution))
        panel.show_progress("")
        self.notebook.select(self.panels["Results"])
        self.refresh_panels()
        self.show_results()


    def _poll_jobs(self) -> None:
        if self._closing:
            return
        limit=self.JOB_EVENT_BATCH_LIMIT
        scheduled=getattr(self,"_job_poll",None)
        if limit is not None and scheduled is not None:
            self.scheduler.cancel_call(scheduled)
            self._job_poll=None
        manager=self.job_manager
        events=manager.poll() if limit is None else manager.poll(limit=limit)
        progress=[]
        def flush_progress():
            pending=tuple(progress)
            progress.clear()
            if pending and manager is self.job_manager and not self._closing:
                self._on_progress_batch(pending)
        for event in events:
            if manager is not self.job_manager or self._closing:
                break
            if limit is not None and event.job_id not in self.project.jobs:
                continue  # A removed run must not update the current document.
            if event.kind not in ("queued", "started", "progress", "status"):
                flush_progress()
            if event.job_id in self.project.jobs:
                self._observe_run_event("solve", event)
            if event.kind in ("queued", "started", "progress", "status"):
                if limit is None:self._on_progress(event.message,event.payload)
                else:progress.append(event)
            elif event.kind == "completed":
                try:
                    self._on_solved(event.payload, event.job_id)
                except Exception as error:
                    # A display/export adapter must never turn a successfully
                    # completed numerical job into an unhandled Tk callback.
                    self.set_status(
                        f"job completed, but opening Results failed: {error}",
                        error=True,
                    )
                    panel = self.panels.get("Solve")
                    if panel is not None:
                        panel.append_progress(f"Results display failed: {error}")
                    try:
                        self.refresh_panels()
                    except Exception as refresh_error:
                        if panel is not None:
                            panel.append_progress(
                                f"Results controls refresh failed: {refresh_error}"
                            )
                if self.path is not None:
                    self._schedule_result_artifact(event.job_id, self.path)
                    self._schedule_job_log_artifact(event.job_id, self.path)
                if self.session.dirty:
                    self._write_recovery()
            elif event.kind == "partial":
                try:
                    self._on_solved(
                        event.payload,
                        event.job_id,
                        completion=f"partial: {event.message}",
                    )
                except Exception as error:
                    self.set_status(
                        f"partial job retained, but opening Results failed: {error}",
                        error=True,
                    )
                if self.path is not None:
                    self._schedule_result_artifact(event.job_id, self.path)
                    self._schedule_job_log_artifact(event.job_id, self.path)
                if self.session.dirty:
                    self._write_recovery()
            elif event.kind == "cancelled":
                self.set_status(f"job {event.job_id[:8]} cancelled")
                if self.path is not None:
                    self._schedule_job_log_artifact(event.job_id, self.path)
                self.refresh_panels()
            elif event.kind == "failed":
                job_record = self.project.jobs.get(event.job_id)
                diagnostic = None
                if job_record is not None and job_record.diagnostics:
                    diagnostic = job_record.diagnostics[-1]
                elif isinstance(event.payload, BaseException):
                    diagnostic = {
                        "type": type(event.payload).__name__,
                        "message": str(event.payload),
                        "traceback": "".join(
                            traceback.format_exception(event.payload)
                        ),
                    }
                self.set_status(
                    f"job {event.job_id[:8]} failed: {event.message}",
                    error=True,
                    diagnostic=diagnostic,
                )
                panel = self.panels.get("Solve")
                if panel is not None:
                    panel.append_progress(f"failed: {event.message}")
                if self.path is not None:
                    self._schedule_job_log_artifact(event.job_id, self.path)
                self.refresh_panels()
        flush_progress()
        if self._closing:
            return
        if hasattr(self, "job_status"):
            self.job_status.refresh()
        self._poll_result_artifacts()
        self._poll_job_log_artifacts()
        self._poll_mesh_jobs()
        self._poll_recovery_write()
        self._job_poll = self.scheduler.call_later(
            0 if limit is not None and len(events)==limit else self.worker.POLL_MS,
            self._poll_jobs,
        )


    def _result_mesh_id(self, job) -> str:
        """Identify the submitted mesh even after the active model changes."""
        return next((record.id for record in reversed(tuple(self.project.mesh_records.values()))
                     if record.mesh_hash==job.mesh_hash),"active-mesh")

    def retained_result_mesh(self, job_id):
        """Resolve the submitted mesh without replacing the editable active mesh."""
        job = self.project.jobs.get(job_id)
        solution = self.solutions.get(job_id)
        built = getattr(solution, "built", None)
        dataset = self.result_datasets.get(job_id)
        if dataset is None and built is not None:
            return built.mesh
        identity = dataset.identity if dataset is not None else {}
        if identity.get("document_id") and identity["document_id"] != self.project.document_id:
            raise ValueError("The submitted result belongs to another document")
        job_hash = getattr(job, "mesh_hash", None)
        expected_hash = identity.get("mesh_hash") or job_hash
        if job_hash and expected_hash != job_hash:
            raise ValueError("The result mesh hash differs from its submitted job")
        explicit_id = identity.get("mesh_id")
        legacy_identity = not explicit_id or explicit_id == "active-mesh"
        mesh_id = self._result_mesh_id(job) if legacy_identity and job is not None else explicit_id
        record = self.project.mesh_records.get(mesh_id)
        if record is not None:
            if expected_hash and expected_hash != record.mesh_hash:
                raise ValueError("The result mesh hash differs from its publication")
            return retained_mesh(self, record.id)
        if (not legacy_identity and built is not None
                and getattr(built.mesh, "_anyfem_mesh_record_id", None) == mesh_id):
            return built.mesh
        if not legacy_identity and self.path is not None:
            # A deleted tree row may still have an immutable mesh and result sidecar.
            artifact = self.project.artifacts.get(mesh_id)
            if artifact is not None and artifact.kind == "mesh":
                from ..io.artifacts import ArtifactStore
                return ArtifactStore(self.path).read_mesh(
                    artifact, mesh_id=mesh_id, document_id=self.project.document_id, mesh_hash=expected_hash)
        current = self.project.mesh_records.get(self.mesh_record_id or "")
        if (legacy_identity and self.mesh is not None and current is not None
                and expected_hash and current.mesh_hash == expected_hash):
            return self.mesh
        raise ValueError("The submitted result mesh is unavailable; restore its mesh artifact")

    def _result_artifact_provenance(self, job_id: str) -> dict[str, Any]:
        submitted = self.submitted_input_reports.get(job_id)
        if not submitted:
            return {}
        try:
            return {"submitted_inputs": json.loads(submitted)}
        except json.JSONDecodeError:
            return {"submitted_inputs_text": submitted}

    def _result_artifact_fields(self, job_id: str, record) -> dict[str, Any]:
        """Capture the same job metadata before either a queued write or an explicit save."""
        return dict(
            job_id=record.id,
            document_id=self.project.document_id,
            mesh_id=self._result_mesh_id(record),
            model_hash=record.model_hash,
            mesh_hash=record.mesh_hash,
            analysis_hash=record.analysis_hash,
            provenance=self._result_artifact_provenance(job_id),
            summary=dict(record.summary),
            diagnostics=tuple(record.diagnostics),
            partial=bool(record.partial),
        )

    def _schedule_result_artifact(self, job_id: str, destination: Path) -> None:
        """Write a completed result off the Tk event thread."""

        if self.session.read_only or job_id in self._artifact_futures:
            return
        solution = self.solutions.get(job_id)
        record = self.project.jobs.get(job_id)
        if solution is None or record is None:
            return
        from ..io.artifacts import ArtifactStore

        fields = self._result_artifact_fields(job_id, record)
        future = self._artifact_executor.submit(
            write_solution_artifact, ArtifactStore(destination), solution, **fields
        )
        self._artifact_futures[job_id] = future
        self._artifact_destinations[job_id] = Path(destination)


    def _poll_result_artifacts(self) -> None:
        for job_id, future in tuple(self._artifact_futures.items()):
            if not future.done():
                continue
            self._artifact_futures.pop(job_id, None)
            destination = self._artifact_destinations.pop(job_id, None)
            try:
                artifact = future.result()
            except BaseException as error:  # persisted as a job diagnostic
                record = self.project.jobs.get(job_id)
                if record is not None:
                    record.diagnostics.append(
                        {"type": type(error).__name__, "message": str(error)}
                    )
                self.set_status(
                    f"result artifact for {job_id[:8]} failed: {error}", error=True
                )
                continue
            if job_id not in self.project.jobs or destination is None:
                continue
            self._record_result_artifact(job_id, artifact, destination)
            if self.session.dirty:
                self._write_recovery()


    def _record_result_artifact(self, job_id: str, artifact, destination: Path) -> None:
        from ..io.artifacts import ArtifactStore

        with self.session.transaction(
            "record result artifact", solver_affecting=False
        ):
            self.project.jobs[job_id].result_artifact_id = artifact.id
            self.project.artifacts[artifact.id] = artifact
        try:
            dataset = ArtifactStore(destination).open_result(
                artifact,defer=True
            )
            self.result_datasets=dict(self.result_datasets,**{job_id:dataset})
        except (OSError, ValueError):
            pass


    def _schedule_job_log_artifact(self, job_id: str, destination: Path) -> None:
        """Persist one terminal numerical-job log outside the Tk thread."""

        if self.session.read_only or job_id in self._log_futures:
            return
        record = self.project.jobs.get(job_id)
        if record is None:
            return
        try:
            entries = self.job_manager.log(job_id)
        except KeyError:
            return
        from ..io.artifacts import ArtifactStore

        store = ArtifactStore(destination)
        self._log_futures[job_id] = self._artifact_executor.submit(
            store.write_log, job_id, entries
        )
        self._log_destinations[job_id] = Path(destination)


    def _poll_job_log_artifacts(self) -> None:
        for job_id, future in tuple(self._log_futures.items()):
            if not future.done():
                continue
            self._log_futures.pop(job_id, None)
            self._log_destinations.pop(job_id, None)
            try:
                artifact = future.result()
            except BaseException as error:
                record = self.project.jobs.get(job_id)
                if record is not None:
                    with self.session.transaction(
                        "record job log failure", solver_affecting=False
                    ):
                        record.diagnostics.append(
                            {"type": type(error).__name__, "message": str(error)}
                        )
                self.set_status(
                    f"job log for {job_id[:8]} failed: {error}", error=True
                )
                continue
            if job_id not in self.project.jobs:
                continue
            self._record_job_log_artifact(job_id, artifact)
            if self.session.dirty:
                self._write_recovery()


    def _record_job_log_artifact(self, job_id: str, artifact) -> None:
        with self.session.transaction(
            "record job log artifact", solver_affecting=False
        ):
            self.project.jobs[job_id].log_artifact_id = artifact.id
            self.project.artifacts[artifact.id] = artifact


    def current_shape(self):
        """The displacement field currently being displayed.

        A static result is its own shape; a modal, buckling or transient
        result is browsed by index.  Everything downstream sees the same
        interface either way.
        """

        solution = self.solution
        if solution is None:
            return None
        shapes = getattr(solution, "shapes", None)
        if not shapes:
            return solution
        index = min(max(self.shape_index, 0), len(shapes) - 1)
        return shapes[index]


    def _select_plate_edges(self) -> None:
        from ..selection import SelectionFilter, plate_boundary_edge_ids

        edges = plate_boundary_edge_ids(self.project, self.tree.exploded_feature_ids)
        self.selection.set_filter(SelectionFilter(
            kinds=frozenset({"edge"}), flavor="plate_edge", eligible_ids=edges,
        ))

    def show_geometry(self, reset_view: bool = False) -> None:
        if self.selection.filter.flavor == "plate_edge":
            self._select_plate_edges()  # edits can change the eligible boundaries
        self._display_geometry(reset_view)

    def _display_geometry(self, reset_view: bool) -> None:
        """Draw using the current pick filter, including its resolved boundaries."""
        self._mesh_layout_preview = None
        self._view_mode = "geometry"
        geometry = self.project.geometry
        style = self.viewport.visualization
        exposed_features = frozenset(self.tree.exploded_feature_ids)
        scope = self.selection.filter
        plate_edges = scope.eligible_ids if scope.flavor == "plate_edge" else frozenset()
        cache_key = (
            id(geometry),
            int(geometry.revision),
            self.session.revision.model_hash,
            style.geometry_detail,
            bool(style.show_beam_sections),
            exposed_features,
            plate_edges,
        )
        cached = self._geometry_scene_cache
        if cached is None or cached[0] != cache_key:
            # Resolve topology and display detail once per geometry revision.
            resolution = geometry_display_resolution(geometry, style.geometry_detail)
            entity_owners = self.tree.generated_entity_owners()
            ownership = display_ownership(geometry, entity_owners)
            trimmed_faces = trimmed_face_meshes(geometry, ownership=ownership)
            common = dict(
                show_beam_sections=style.show_beam_sections,
                entity_owners=entity_owners,
                exposed_feature_ids=exposed_features,
                plate_edges=plate_edges,
                trimmed_faces=trimmed_faces,
                ownership=ownership,
            )
            scene = build_geometry_scene(
                self.project, divisions=resolution.divisions,
                curve_samples=resolution.curve_samples, **common,
            )
            interaction_scene = scene if getattr(scene, "_detail_independent", False) else build_geometry_scene(
                self.project, divisions=resolution.interaction_divisions,
                curve_samples=resolution.interaction_curve_samples, **common,
            )
            self._geometry_scene_cache = (cache_key, scene, interaction_scene, trimmed_faces, ownership)
        else:
            _key, scene, interaction_scene, _trimmed, _ownership = cached
        # Colouring returns independent draw lists. The same load case and
        # symbols apply at both detail levels, without changing either cache.
        display = self._colour_model_scene(scene)
        moving = display.copy() if interaction_scene is scene else self._colour_model_scene(interaction_scene)
        self._with_attributes(display, interaction_scene=moving)
        self.viewport.show(display, interaction_scene=moving, reset_view=reset_view)
        self._update_view_label()


    def preview_mesh_layout(
        self,
        target_size: float,
        *,
        structure_preference: str = "balanced",
        quality_policy: Mapping[str, float] | None = None,
        structured_controls: StructuredMeshControls | None = None,
    ) -> Any:
        """Plan and display exact mesh-only partitions without model mutation."""

        from anymesher import apply_structured_layout, plan_structured_layout

        structured_controls = (
            structured_controls
            or StructuredMeshControls.from_settings(
                self.project.native_mesh_settings
            )
        )
        plan = plan_structured_layout(
            self.project.geometry,
            target_size=float(target_size),
            options=structured_controls.owner_options(
                preference=structure_preference,
                quality_policy=dict(quality_policy or {}),
            ),
            overrides=self.seeding_overrides,
            explicit_seeding=bool(self.seeding_overrides),
        )
        working, report = apply_structured_layout(self.project.geometry, plan)
        overlay = Scene()
        highlighted_edges = {
            int(oriented.edge)
            for item in plan.faces
            if item.structured
            for oriented in self.project.geometry.faces[item.source_face_id].loop
        }
        highlighted_edges.update(
            int(edge_id)
            for edge_id in working.edges
            if edge_id not in self.project.geometry.edges
        )
        parameters = np.linspace(0.0, 1.0, 17)
        for edge_id in sorted(highlighted_edges):
            owner = working if edge_id in working.edges else self.project.geometry
            if edge_id not in owner.edges:
                continue
            overlay.lines.append(
                Polyline(
                    None,
                    np.asarray(owner.sample_edge(edge_id, parameters), dtype=float),
                    color="#00a6d6",
                    width=3,
                    draw_overlay=True,
                )
            )
        scene = build_geometry_scene(
            self.project,
            exposed_feature_ids=self.tree.exploded_feature_ids,
        )
        scene.merge(overlay)
        self._mesh_layout_preview = (plan, report)
        self._view_mode = "mesh-layout-preview"
        self.viewport.show(self._with_attributes(scene))
        self._update_view_label()
        self.set_status(
            f"mesh layout preview: {len(plan.blocks)} block/residual region(s), "
            f"{len(plan.interfaces)} shared interface(s), "
            f"estimated {plan.estimated_element_count} element(s); no model change"
        )
        return plan


    def commit_mesh_layout_preview(self) -> Any:
        """Commit the currently displayed whole plan as one undoable feature."""

        if self._mesh_layout_preview is None:
            raise ValueError("preview an Automatic mesh layout first")
        from ..commands import CommitStructuredLayout

        plan, _preview = self._mesh_layout_preview
        if not plan.is_current(self.project.geometry):
            self._mesh_layout_preview = None
            raise ValueError("mesh layout preview is stale; preview it again")
        report = self.run(CommitStructuredLayout(plan))
        self._mesh_layout_preview = None
        self.show_geometry()
        self.set_status(
            "committed the complete structured mesh partition plan as one "
            "checksummed frozen feature; undo restores the exact prior design"
        )
        return report


    def clear_mesh_layout_preview(self) -> None:
        self._mesh_layout_preview = None
        self.show_geometry()


    def _colour_model_scene(self, scene, *, mesh=None):
        from ..presentation.colour_modes import colour_scene
        mode = getattr(self, "_model_colour_mode", "default")
        found = (self._internal_intersections(mesh) if mode == "intersections" or (mode == "panels" and mesh is None)
                 else None)
        if found is None:
            return colour_scene(scene, self.project, mode, mesh=mesh)
        from ..selection import collapsed_plate_groups
        return colour_scene(scene, self.project, mode, mesh=mesh, intersections=found,
                            style=self.viewport.visualization,
                            parts=collapsed_plate_groups(self.project, self.tree.exploded_feature_ids))

    def _internal_intersections(self, mesh=None):
        """Lines for the Intersections view: mesh connectivity, else the authored geometry."""
        from ..presentation.intersections import mesh_intersections, topology_intersections
        if mesh is None:
            return topology_intersections(self.project)
        cached = getattr(self, "_mesh_intersection_cache", None)
        if cached is None or cached[0] is not mesh:
            cached = self._mesh_intersection_cache = (mesh, mesh_intersections(mesh))
        return cached[1]

    def set_model_colour_mode(self, mode):
        from ..presentation.colour_modes import MODES
        if mode not in MODES:raise ValueError("unknown model colour mode")
        self._model_colour_mode = mode
        current=getattr(self,"_view_mode",None)
        if current == "geometry":self.show_geometry()
        elif current == "mesh":self.show_mesh()

    def show_mesh(self) -> None:
        if self.mesh is None:
            if self._inspection_mesh is not None:self.show_inspection_mesh()
            else:self.show_geometry()
            return
        self._view_mode = "mesh"
        from ..presentation.shell_layout import shell_scene
        style = self.viewport.visualization
        scene = None
        density = getattr(self, "_model_colour_mode", "default") == "density"
        if style.show_mesh_nodes is False:
            scene, self._shell_layout = shell_scene(
                self.project, self.mesh, getattr(self, "_shell_layout", None), density=density
            )
        if scene is None:
            density = False
            scene = build_mesh_scene(
                self.project,
                self.mesh,
                show_beam_sections=style.show_beam_sections and not self.project.mesh_only,
                show_nodes=style.show_mesh_nodes,
            )
        if not density:
            scene = self._colour_model_scene(scene, mesh=self.mesh)
        self.viewport.show(self._with_attributes(scene))
        self._update_view_label()


    def show_inspection_mesh(self) -> None:
        """Display a valid candidate without making it available to solving."""

        if self._inspection_mesh is None:
            return
        self._view_mode = "inspection_mesh"
        scene = build_mesh_scene(
            self.project, self._inspection_mesh,
            show_beam_sections=self.viewport.visualization.show_beam_sections,
            show_nodes=self.viewport.visualization.show_mesh_nodes,
        )
        details = self._inspection_mesh.hybrid_diagnostics.get("automation", {})
        attempts = details.get("attempts", ())
        # A rejected attempt numbers the elements of its own mesh.  ANYmesher marks the
        # attempt that names elements of the mesh shown.  Records saved before that mark
        # mix the numbers of several meshes in every attempt, so all of them are shown.
        published = [attempt for attempt in attempts if attempt.get("numbering") == "published"]
        problem_ids = {
            int(element_id)
            for attempt in published or attempts
            for element_id in attempt.get("problem_element_ids", ())
        }
        for face in scene.faces:
            if face.polygon_owners is None or face.colors is None:
                continue
            face.colors = [
                "#e67459" if any(
                    getattr(owner, "kind", None) == "element"
                    and getattr(owner, "id", None) in problem_ids
                    for owner in owners
                ) else color
                for color, owners in zip(face.colors, face.polygon_owners)
            ]
        self.viewport.show(self._with_attributes(scene))
        self._update_view_label()


    def prepare_result_dataset(self,dataset,*,on_ready=None,on_cancel=None):
        if getattr(dataset,"metadata_ready",True):return False
        pending=self.__dict__.setdefault("_result_metadata_preparations",{})
        key=id(dataset)
        if key in pending:
            pending[key].append((on_ready,on_cancel))
            return True
        waiters=pending[key]=[(on_ready,on_cancel)]
        self.set_status("Preparing result metadata...")
        settled=set()
        def notify(index):
            failure=None
            for position,callbacks in enumerate(waiters):
                if position in settled:continue
                settled.add(position)
                callback=callbacks[index]
                if callback is not None:
                    try:callback()
                    except Exception as error:
                        if failure is None:failure=error
            if failure is not None:raise failure
        def cancelled():
            if pending.get(key) is waiters:pending.pop(key)
            notify(1)
        def load(cancel):
            from anypostfe import ResultsError
            try:return dataset.prepare_metadata(),None
            except (OSError,ValueError,ResultsError) as error:return None,error
        def prepared(value):
            if pending.get(key) is waiters:pending.pop(key)
            _metadata,error=value
            if error is not None:
                for job_id,current in tuple(self.result_datasets.items()):
                    if current is dataset:
                        job=self.project.jobs.get(job_id)
                        if job is not None:job.diagnostics.append({"type":type(error).__name__,"message":f"result artifact unavailable: {error}"})
                self.result_datasets={job_id:current for job_id,current in self.result_datasets.items() if current is not dataset}
                cancelled()
                self.set_status(f"Result artifact unavailable: {error}",error=True)
                self.refresh_panels()
                return
            self.refresh_panels()
            notify(0)
        # Header preparation belongs to its source, not to a display selection
        # that will necessarily change when those headers populate the controls.
        self._request_result(load,prepared,dataset=dataset,channel="metadata",on_cancel=cancelled)
        return True

    def show_persisted_result(
        self,
        field_key: str,
        *,
        frame: int = 0,
        component: str | None = None,
        scale: float = 1.0,
        limits=None,
        on_ready=None,
        on_cancel=None,
        _retry_of=None,
    ) -> None:
        # ``_retry_of`` holds the selection of a refused quick switch, whose
        # complete drawing this is: a choice queued since then stays queued.
        if self.active_job_id is None:
            raise ValueError("this persisted result has no available mesh")
        dataset = self.result_datasets.get(self.active_job_id)
        if dataset is None:
            raise ValueError("the result artifact is unavailable")
        job_id=self.active_job_id
        epoch=getattr(self,"_navigation_epoch",0)
        def metadata_ready():
            if (self.active_job_id!=job_id or self.result_datasets.get(job_id) is not dataset
                    or getattr(self,"_navigation_epoch",0)!=epoch):
                if on_cancel is not None:on_cancel()
                return
            self.show_persisted_result(field_key,frame=frame,scale=scale,component=component,
                limits=limits,on_ready=on_ready,on_cancel=on_cancel,_retry_of=_retry_of)
        if self.prepare_result_dataset(dataset,on_ready=metadata_ready,on_cancel=on_cancel):return
        job=self.project.jobs.get(self.active_job_id)
        stale=job is not None and self._job_is_stale(job)
        panel = self.panels["Results"]
        cancel_pending=getattr(panel,"cancel_pending_display",None)
        if callable(cancel_pending) and _retry_of is None:cancel_pending()
        options = dict(colormap=panel.colormap(), display_units=panel.display_units(),
                       show_nodes=panel.show_result_nodes(),
                       show_beam_sections=self.viewport.visualization.show_beam_sections and not stale)
        # A nonzero display scale does not make a stress-only artifact deform.
        # Keep the source revision/attributes gates, but do not key identical
        # reference geometry by an unrelated scalar-frame number.
        deforming=bool(scale and "displacement" in dataset.field_keys and "displacement_node_ids" in dataset.table_keys)
        from ..ui.scene import persisted_reference_key
        try:own_geometry,reference=persisted_geometry_source(dataset,field_key,frame),persisted_reference_key(dataset)
        except Exception:own_geometry=reference=(field_key,component,frame)  # the request itself reports it
        drawn_frame=frame if deforming else None
        geometry_of=lambda drawn:(getattr(self,"_result_source_epoch",0),getattr(getattr(self,"session",None),"revision",None),
                      id(dataset),self.active_job_id,own_geometry,reference,self.active_case() if self._show_attributes.get() else None,
                      drawn,
                      scale,geometry_style_key(self.viewport.visualization),self._show_attributes.get(),stale,
                      options["show_nodes"],panel.show_result_supports(),panel.show_result_loads(),
                      panel.show_result_masses(),panel.show_imperfect_reference())
        geometry_key=geometry_of(drawn_frame)
        # Playback, dialogs and refused uploads draw without this method: the
        # drawing is only recoloured while it is the one this key belongs to.
        # Meshes that look alike, as with other midside nodes, are not the same.
        def drawing():
            retained=getattr(self.viewport,'_retained_result',None)
            return None if retained is None else (retained[0],retained[3] if len(retained)>3 else None)
        drawn_identity=getattr(self,'_persisted_drawing',None)
        def still_drawn():
            now=drawing()
            return None not in (now,drawn_identity) and now[0]==drawn_identity[0] and now[1] is drawn_identity[1]
        warm=(geometry_key==getattr(self,"_persisted_geometry_key",None) and
              still_drawn() and
              getattr(self.viewport,'active_backend',None)=='gpu' and
              getattr(self.viewport,'_retained_result',None) is not None and
              not getattr(getattr(self.viewport,'visibility',None),'hidden',()))
        # Snapshot canonical display policy before dispatch; no Qt reads in worker.
        from ..presentation.frame_updates import snapshot,prepare_frame
        preparation_view=snapshot(self.viewport) if getattr(self.viewport,'active_backend',None)=='gpu' else None
        prior_layout=getattr(self,'_persisted_frame_layout',None)
        # Another frame of the displayed geometry moves the prepared scene.
        displayed_frame=getattr(self,'_persisted_frame_scene',None)
        frame_key=None if own_geometry is not None or drawn_frame is None else geometry_of('any frame')
        if (preparation_view is None or displayed_frame is None or displayed_frame.key!=frame_key
                or displayed_frame.view!=(preparation_view.visualization,preparation_view._commercial_selection)):displayed_frame=None
        mesh_verified=getattr(self,'_persisted_component',None)==(field_key,component)
        attribute_project=self.project
        attribute_enabled=bool(self._show_attributes.get() and not stale)
        attribute_case=self.active_case() if attribute_enabled else None
        attribute_options=dict(show_supports=panel.show_result_supports(),show_loads=panel.show_result_loads(),
            show_masses=panel.show_result_masses(),show_imperfections=panel.show_imperfect_reference())
        drawn_generation=getattr(self,'_persisted_generation',None)
        def load(cancel):
            # What was drawn from an earlier reader is not combined with this one's.
            generation=dataset.open_generation() if hasattr(dataset,'open_generation') else None
            current=generation==drawn_generation
            if warm and current:
                from ..ui.scene import read_persisted_display_field
                # The drawn mesh is reused only while the submitted one is available.
                if not mesh_verified:self.retained_result_mesh(job_id)
                field,descriptor=read_persisted_display_field(dataset,field_key,frame=frame,component=component)
                return field,descriptor
            result_mesh=self.retained_result_mesh(job_id);loaded={}
            prior_frame=displayed_frame if current else None
            if prior_frame is not None and frame_key is not None:
                scene=prior_frame.move(dataset,field_key,result_mesh,frame=frame,component=component,scale=scale,limits=limits,
                    colormap=options["colormap"],display_units=options["display_units"],cancel=cancel)
                if scene is not None:
                    scene._persisted_frame_scene=prior_frame
                    scene._result_attributes_prepared=True
                    scene._reader_generation=generation
                    return scene
                if prior_frame.loaded is not None:loaded['loaded'],prior_frame.loaded=prior_frame.loaded,None
            scene = build_persisted_result_scene(
                self.project,
                result_mesh,
                dataset,
                field_key,
                frame=frame,
                component=component,
                scale=scale,
                limits=limits,
                colormap=options["colormap"],
                display_units=options["display_units"],
                show_nodes=options["show_nodes"],
                show_beam_sections=options["show_beam_sections"],
                **loaded,
            )
            scene._reader_generation=generation
            if preparation_view is not None and not cancel.is_set():
                drawn=len(scene.faces),len(scene.lines),len(scene.points)
                if attribute_enabled:
                    scene.merge(build_attribute_overlay(attribute_project,case_name=attribute_case,mesh=result_mesh,**attribute_options))
                scene._result_attributes_prepared=True
                prepare_frame(preparation_view,scene,prior_layout if current else None)
                if prior_frame is not None and frame_key is not None and prior_frame.mesh is result_mesh:
                    # Not tried anew for every frame of a drawing it cannot move.
                    scene._persisted_frame_scene=prior_frame
                elif frame_key is not None and not drawn[2] and getattr(scene,'_retained_frame_layout',None) is not None:
                    from ..presentation.frame_template import FrameScene
                    scene._persisted_frame_scene=FrameScene(frame_key,(preparation_view.visualization,
                        preparation_view._commercial_selection),self.project,scene,drawn,
                        sections=options["show_beam_sections"])
            return scene
        selection_of=getattr(panel,"_display_selection",None)
        selection=_retry_of or (selection_of() if callable(selection_of) else None,)
        def apply(scene):
            panel = self.panels["Results"]
            access=getattr(self,"_live_result_access",None)
            warm=isinstance(scene,tuple)
            field=scene[0] if warm else scene.result_field
            scalar_bytes=0
            retained=getattr(self.viewport,"_retained_result",None)
            from ..presentation.retained_results import switched_scalar_bytes
            if warm and retained:scalar_bytes=switched_scalar_bytes(field,retained)
            from ..presentation.retained_results import prepared_publication_bytes,scalar_buffer_bytes
            from anypostfe.errors import WorkingSetError
            refused=warm and (getattr(field,"_warm_refused",False) or not still_drawn())
            reservation=None
            # A complete, already prepared GPU frame that needs no attribute merge, view change or
            # hidden-entity drawing is charged once, in full, before anything is shown.
            ready_batches=None
            if (not warm and access is not None and self._view_mode=="results" and getattr(self.viewport,"active_backend",None)=="gpu"
                    and (stale or getattr(scene,'_result_attributes_prepared',False))):
                ready_batches=getattr(scene,'_prepared_result_batches',None)
                # Only a frame with prepared batches needs to know what is hidden.
                effective=getattr(self.viewport,'effective_hidden',None) if ready_batches is not None else None
                if callable(effective) and effective():ready_batches=None
            if ready_batches is not None:
                from ..presentation.retained_results import drawn_scalar_bytes
                reservation=access.reserve_publication(field,prepared_publication_bytes(field,scene,drawn_scalar_bytes(self.viewport,scene,ready_batches)))
            elif access is not None and not refused:
                try:reservation=access.reserve_publication(field,prepared_publication_bytes(field,getattr(self.viewport,"_scene",None) if warm else scene,scalar_bytes))
                except WorkingSetError:
                    if not warm:raise
                    refused=True
            if warm:
                from ..ui.scene import persisted_display_metadata
                field,descriptor=scene
                accepted=False
                if not refused:
                    range_,palette,legend=persisted_display_metadata(field,descriptor,component,limits=limits,display_units=options["display_units"],colormap=options["colormap"])
                    # Too large to prepare for the drawn batches: draw anew.
                    try:accepted=self.viewport.update_result_field(field,scalar_range=range_,colormap=palette,legend=legend)
                    except WorkingSetError:pass
                if accepted:
                    if reservation is not None:access.commit_publication(reservation)
                    self._result_geometry_key=None
                    self._persisted_component=(field_key,component)
                    self._warn_persisted_status(dataset,stale)
                    self._update_view_label()
                    if on_ready is not None:on_ready()
                    return
                self._persisted_geometry_key=None
                if access is not None:access.discard_publication()
                self.show_persisted_result(field_key,frame=frame,component=component,scale=scale,limits=limits,on_ready=on_ready,on_cancel=on_cancel,_retry_of=selection)
                return _DRAWN_LATER
            result_mesh=scene.result_mesh
            scene = scene if stale or getattr(scene,'_result_attributes_prepared',False) else self._with_attributes(
                scene,
                mesh=result_mesh,
                show_supports=panel.show_result_supports(),
                show_loads=panel.show_result_loads(),
                show_masses=panel.show_result_masses(),
                show_imperfections=panel.show_imperfect_reference(),
            )
            if self._view_mode != "results":self._view_mode = "results"
            if ready_batches is None and access is not None and getattr(self.viewport,"active_backend",None)=="gpu":
                from ..presentation.retained_results import prepare,drawn_scalar_bytes
                prepared=getattr(scene,'_prepared_result_batches',None)
                if prepared is None:prepared=prepare(self.viewport,scene)
                if prepared is not None:
                    access.discard_publication()
                    reservation=access.reserve_publication(field,prepared_publication_bytes(field,scene,drawn_scalar_bytes(self.viewport,scene,prepared)))
                    scene._prepared_result_batches=prepared
            # A refused upload may leave part of this drawing: nothing is known
            # to be displayed, for another component to be shown on, until it is.
            self._persisted_geometry_key=self._persisted_component=self._result_geometry_key=None
            self._persisted_frame_layout=self._persisted_frame_scene=self._persisted_drawing=None
            self.viewport.show(scene)
            from ..presentation.retained_results import discard_prepared_field
            discard_prepared_field(field)
            if reservation is not None:access.commit_publication(reservation)
            self._result_geometry_key=None
            self._persisted_geometry_key=geometry_key
            self._persisted_drawing=drawing()
            self._persisted_generation=scene.__dict__.pop('_reader_generation',None)
            self._persisted_component=(field_key,component)
            self._persisted_frame_layout=getattr(scene,'_retained_frame_layout',None)
            self._persisted_frame_scene=scene.__dict__.pop('_persisted_frame_scene',None)
            if on_ready is not None:on_ready()
            self._update_view_label()
            if stale:self.set_status("Stale retained result on its submitted mesh; current sections and model attributes are omitted")
            self._warn_persisted_status(dataset,stale)
        def publish(scene):
            try:return apply(scene)
            except BaseException:
                access=getattr(self,"_live_result_access",None)
                if access is not None:access.discard_publication()
                raise
        return self._request_result(load, publish,dataset=dataset,on_cancel=on_cancel,display_options=dict(limits=limits,display_units=options["display_units"],colormap=options["colormap"]),
            **({} if _retry_of is None else dict(selection=_retry_of)))

    def _set_result_warning(self,text=None,*,error=False):
        previous=getattr(self,'_result_warning_stamp',None)
        current=WorkbenchWorkflow._result_status_stamp(self)
        if text:
            self.set_status(text,error=error);self._result_warning_text=text
            self._result_warning_stamp=WorkbenchWorkflow._result_status_stamp(self)
        elif previous and current==previous:
            self.set_status('Results ready');self._result_warning_text=None;self._result_warning_stamp=None

    def _result_status_stamp(self):
        return (getattr(self,'_status_revision',0),WorkbenchWorkflow._result_status_text(self))

    def _result_export_notice(self,message,request_status,*,error=False):
        outcomes=self.__dict__.setdefault('_result_export_outcomes',[])
        outcomes.append(message);del outcomes[:-10]
        if WorkbenchWorkflow._result_status_stamp(self)==request_status:
            self.set_status(message,error=error)
        else:
            log=getattr(self,'log',None)
            if hasattr(log,'appendPlainText'):log.appendPlainText(message)
            elif hasattr(log,'insert'):log.insert('end',message+'\n')
            else:
                solve=getattr(self,'panels',{}).get('Solve')
                if hasattr(solve,'append_report'):solve.append_report(message)
            if error:
                from ..diagnostics import ErrorDiagnostic
                diagnostics=self.__dict__.setdefault('_result_export_diagnostics',[])
                diagnostics.append(ErrorDiagnostic.capture(message));del diagnostics[:-10]

    def _result_status_text(self):
        status=getattr(self,'_status',None)
        if hasattr(status,'get'):return status.get()
        if hasattr(status,'cget'):return status.cget('text')
        return None

    def _warn_persisted_status(self,dataset,stale=False):
        warnings=[]
        if getattr(dataset,"identity",{}).get("partial",False):warnings.append("Partial analysis: explicit stored values; no completed-analysis or portable certification claim")
        if stale:warnings.append("Stale retained result shown on its submitted mesh")
        WorkbenchWorkflow._set_result_warning(self,"; ".join(warnings) if warnings else None,error=bool(warnings))



    def _cached_trim_display(self, project):
        """The geometry scene's trimmed meshes and ownership for ``project``'s overlay: ``{}`` when there are none.

        Both are used only while the geometry object and revision are unchanged (they check that themselves).
        """

        cached = self._geometry_scene_cache
        if cached is None or project is not self.project:
            return {}
        return {"trimmed_faces": cached[3], "ownership": cached[4]}

    def _with_attributes(
        self,
        scene,
        *,
        interaction_scene=None,
        show_supports: bool = True,
        show_loads: bool = True,
        show_masses: bool = True,
        show_imperfections: bool = True,
        project=None,
        mesh=None,
        case_name=None,
    ):
        """Overlay supports and the active case's loads, if asked for."""

        if not self._show_attributes.get():
            return scene
        mode = getattr(self, "_model_colour_mode", "default")
        if (mode == "intersections" and self._view_mode in ("geometry", "mesh")) or (mode, self._view_mode) == ("panels", "geometry"):
            return scene  # only the line types of the view, no load arrows or wet outlines
        project = self.project if project is None else project
        overlay = build_attribute_overlay(
            project,
            case_name=self.active_case() if case_name is None else case_name,
            mesh=self.mesh if mesh is None else mesh,
            show_supports=show_supports,
            show_loads=show_loads,
            show_masses=show_masses,
            show_imperfections=show_imperfections,
            **self._cached_trim_display(project),
        )
        if interaction_scene is not None:
            interaction_scene.merge(overlay)
        return scene.merge(overlay)


    def _result_case_name(self, shape) -> str:
        """The load case whose loads a result shape should display.

        A batch result has one case per shape, so the case selected in the
        Loads panel says nothing about which shape is on screen.
        """

        solved = getattr(getattr(shape.built, "load_case", None), "name", None)
        if solved is not None and str(solved) in self.project.load_cases:
            return str(solved)
        return self.active_case()

    def active_case(self) -> str:
        panel = self.panels.get("Loads & BC")
        name="default" if panel is None else panel.case_name()
        case=self.project.load_cases.get(name)
        if case is not None and case.is_template and any(load.history is not None for load in case.wet_pressures):
            children=self.project.series_children(name)
            if children:return children[0].name
        return name


    def show_pressure_preview(self, case_name=None, number=None):
        """Colour the active structural mesh by one selected step's pressure.

        Preview only: no solve, job, result or project change.  Raises
        ``ValueError`` with an actionable message when it cannot be shown.
        """

        from ..presentation.mesh_pressure_preview import build_mesh_pressure_scene
        if case_name is None:
            panel = self.panels.get("Loads & BC")
            case_name = "default" if panel is None else panel.case_name()
        scene, selection, info = build_mesh_pressure_scene(self.project, self.mesh, case_name, number)
        self._pressure_preview = (case_name, number)
        self._pressure_preview_info = dict(info, label=selection.label())
        self._view_mode = "mesh-pressure-preview"
        self.viewport.show(scene)
        self._update_view_label()
        self.set_status(
            f"mesh pressure preview (not a result): {selection.label()}; "
            f"{info['mapped']} element(s) coloured, {info['unmapped']} plain mesh colour = no returned pressure (unloaded or zero); no solve"
        )
        return selection


    def refresh_pressure_preview(self) -> None:
        """Re-evaluate the displayed selection on the current mesh and loads, or refuse clearly."""

        case_name, number = getattr(self, "_pressure_preview", (None, None))
        try:
            self.show_pressure_preview(case_name, number)
        except Exception as error:
            self._pressure_preview = None
            self._view_mode = "mesh"
            self.show_mesh()
            self.set_status(f"Mesh pressure preview closed: {error}", error=True)


    def show_panel_check(self, kept) -> None:
        """Colour the mesh of the active result by the usage factors of a panel buckling check (a ``KeptCheck``)."""

        from ..presentation.panel_check import panel_check_scene
        from .panel_check import why_out_of_date
        why = why_out_of_date(self, kept)
        if why:
            raise ValueError(f"the panel check is out of date: {'; '.join(why)}")
        run = kept.run
        scene = panel_check_scene(build_mesh_scene(self.project, self.mesh, show_nodes=False), run)
        scene.legend["check"] = kept        # goes with the picture, wherever it is kept, shown again or saved
        self._panel_check_shown = kept
        self._view_mode = "panel-check"
        self.viewport.show(scene)
        self._update_view_label()
        self.set_status(f"Panel buckling shown: {run.title}")


    def panel_check_legend(self):
        """The legend of the panel check that is drawn at this moment, or None if none is; an error if it is out of date."""

        legend = getattr(getattr(self.viewport, "_scene", None), "legend", None) or {}
        if legend.get("check") is None:
            return None
        from .panel_check import why_out_of_date
        why = why_out_of_date(self, legend["check"])
        if why:
            raise ValueError(f"the panel check is out of date: {'; '.join(why)}")
        return legend


    def leave_panel_check(self) -> None:
        """Take away the picture of a panel check: the mesh instead, or the view that was opened while a dialog kept the picture."""

        if self._view_mode == "panel-check":
            self.show_mesh()
        else:
            self.refresh_views()


    def close_stale_panel_check(self) -> None:
        """After every change, and when a kept picture is shown again: a panel check that is out of date gives way."""

        try:
            self.panel_check_legend()
        except ValueError:
            self.leave_panel_check()
            return
        if self._view_mode == "panel-check":
            from .panel_check import why_out_of_date
            if self.mesh is None or why_out_of_date(self, self._panel_check_shown):
                self.show_mesh()


    def refresh_views(self) -> None:
        """Redraw whichever view is showing."""

        if self._closing:
            return
        if self._view_mode == "panel-check":
            self.close_stale_panel_check()
            if self._view_mode == "panel-check":
                self.show_panel_check(self._panel_check_shown)
            return
        if self._view_mode == "mesh-pressure-preview":
            self.refresh_pressure_preview()
        elif self._view_mode == "results":
            self.show_results()
        elif self._view_mode == "mesh":
            self.show_mesh()
        elif self._view_mode == "inspection_mesh":
            self.show_inspection_mesh()
        else:
            self.show_geometry()


    def cancel_result_display(self):
        """An explicit Model/Mesh choice retires display work begun earlier.

        Only the 'display' channel is touched: queued or running display requests,
        a scheduled retry and header waits (which compare ``_navigation_epoch``)
        end as cancelled. Metadata, inspection, exports, source/read generations
        and the results themselves stay. A later Results choice starts afresh.
        """
        self._navigation_epoch = getattr(self, "_navigation_epoch", 0) + 1
        tokens = self.__dict__.get("_result_retry_tokens")
        if tokens is not None:
            tokens.pop("display", None)
        loader = getattr(self, "_result_loader", None)
        if loader is not None:
            loader.cancel_channel("display")

    def invalidate_result_requests(self, *, source=False, reads=False):
        self._result_revision = getattr(self, "_result_revision", 0) + 1
        if source:
            self._shell_layout = None
            self._result_source_epoch=getattr(self,'_result_source_epoch',0)+1
            self._persisted_frame_layout=self._persisted_frame_scene=self._persisted_drawing=None
        loader=getattr(self,"_result_loader",None)
        if loader is not None:
            loader.invalidate(source=source,reads=reads)

    def close_result_access(self):
        """Owner returns immediately; the SAME worker retires query resources."""
        self.invalidate_result_requests(source=True)
        loader=getattr(self,'_result_loader',None)
        self._result_loader=None
        access=getattr(self,'_live_result_access',None)
        datasets=tuple(getattr(self,'result_datasets',{}).values())+self._take_retired_result_datasets()
        def finalizer():
            current=getattr(self,'_live_result_access',None)
            self._live_result_access=None
            unique=[]
            for resource in (current,access)+datasets:
                if resource is None or any(resource is previous for previous in unique):continue
                unique.append(resource)
                try:resource.close()
                except BaseException as error:
                    import logging
                    logging.getLogger(__name__).exception('Result resource retirement failed')
                    errors=self.__dict__.setdefault('_result_retirement_errors',[])
                    errors.append(f'{type(error).__name__}: {error}')
                    del errors[:-10]
        if loader is not None:
            self._result_completed_exports=loader.outcomes
            self._result_failed_exports=loader.failures
            self._retired_result_loader=loader
            self._retiring_result_access=True
            try:self._result_retirement=loader.retire(finalizer,report_pending=not self._closing)
            finally:self._retiring_result_access=False
        elif getattr(self,'_retired_result_loader',None) is not None:
            self._result_retirement=self._retired_result_loader.retire(finalizer,report_pending=not self._closing)
        elif getattr(self,'_result_retirement',None) is None:
            # No worker means no source recovery can be using these readers.
            finalizer()
        retired=getattr(self,'_retired_result_loader',None)
        if retired is not None:
            pending_future=self._result_retirement
            def report_retired_exports():
                from queue import Empty
                finished=pending_future.done()
                while True:
                    try:callback=retired.retirement_reports.get_nowait()
                    except Empty:break
                    if not self._closing:
                        try:callback()
                        except Exception:
                            import logging
                            logging.getLogger(__name__).exception('Retired export report failed')
                if not self._closing and not finished:self.scheduler.call_later(5,report_retired_exports)
            report_retired_exports()
        from queue import Empty
        queue=getattr(self,'_result_queue',None)
        if queue is not None:
            while True:
                try:callback=queue.get_nowait()
                except Empty:break
                callback()  # already-settled delivery releases its payload only

    def _take_retired_result_datasets(self):
        from queue import Empty
        queue=self.__dict__.get("_retired_result_datasets")
        if queue is None:return ()
        datasets=[]
        while True:
            try:datasets.append(queue.get_nowait())
            except Empty:return tuple(datasets)

    def _request_result(self, load, publish, *, dataset=None, channel="display", ordered=False, on_cancel=None, display_options=None, selection=None, _retry_id=None, _status_stamp=None, _source_epoch=None):
        if channel == "display" and _retry_id is None:
            self._result_inventory_token = object()
        request_status=WorkbenchWorkflow._result_status_stamp(self) if _status_stamp is None else _status_stamp
        source_epoch=getattr(self,'_result_source_epoch',0) if _source_epoch is None else _source_epoch
        if getattr(self,'_retiring_result_access',False):
            if on_cancel is not None:on_cancel()
            return None
        # Metadata preparation belongs to its dataset, not to the display owner:
        # activating that dataset's job or loading its mesh must not cancel it.
        # Real activation writes active_job_id/solution/shape_index, which
        # invalidate reads and bump the source epoch even for None->None, so
        # only project identity and dataset membership own these requests.
        if channel=="metadata" and dataset is not None:channel=_metadata_channel(dataset)
        source_owned=dataset is not None and channel.startswith("metadata:")
        def source_current():
            return any(current is dataset for current in getattr(self,"result_datasets",{}).values())
        retirement=getattr(self,'_result_retirement',None)
        if retirement is not None:
            if not retirement.done():
                pending=self.__dict__.setdefault('_result_retry_tokens',{})
                token=object() if _retry_id is None else _retry_id
                if not ordered and _retry_id is None:pending[channel]=token
                owner=(self.solution,self.project,self.mesh,self.active_job_id)
                def retry():
                    current=(self.solution,self.project,self.mesh,self.active_job_id)
                    if source_owned:
                        valid=owner[1] is current[1] and source_current()
                    else:
                        valid=(all(a is b for a,b in zip(owner[:3],current[:3])) and
                               (ordered or owner[3]==current[3]) and source_epoch==getattr(self,'_result_source_epoch',0))
                    if self._closing or not valid or (not ordered and pending.get(channel) is not token):
                        if on_cancel is not None:on_cancel()
                        if ordered and channel=='export' and not valid and not self._closing:
                            WorkbenchWorkflow._result_export_notice(self,'Export cancelled before publication',request_status)
                        return
                    self._request_result(load,publish,dataset=dataset,channel=channel,ordered=ordered,on_cancel=on_cancel,display_options=display_options,selection=selection,_retry_id=token,_status_stamp=request_status,_source_epoch=source_epoch)
                if not self._closing:self.scheduler.call_later(5,retry)
                elif on_cancel is not None:on_cancel()
                return None
            self._result_retirement=None
            retired_loader=self.__dict__.pop('_retired_result_loader',None)
            if retired_loader is not None:retired_loader.shutdown()
            try:retirement.result()
            except BaseException as error:
                import logging
                logging.getLogger(__name__).exception('Result retirement failed: %s',error)
        from queue import SimpleQueue, Empty
        from .result_requests import ResultRequests
        if getattr(self, "_result_loader", None) is None:
            self._result_queue = SimpleQueue()
            self._result_loader = ResultRequests(self._result_queue.put)
            drain_loader=self._result_loader
            def drain():
                if self._closing or getattr(self,"_result_loader",None) is not drain_loader:
                    return
                try:
                    while True:
                        self._result_queue.get_nowait()()
                except Empty:
                    pass
                finally:
                    if not self._closing:self.scheduler.call_later(5, drain)
            self.scheduler.call_later(0, drain)
        revision = getattr(self, "_result_revision", 0)
        solution, project, mesh = self.solution, self.project, self.mesh
        display_scene=getattr(self.viewport,"_scene",None) if hasattr(self,"viewport") else None
        retained=getattr(self.viewport,"_retained_result",None) if hasattr(self,"viewport") else None
        panel=getattr(self,"panels",{}).get("Results")
        appearance_stamp=lambda:tuple(getattr(panel,name)() for name in ('colour_limits','display_units','colormap'))
        appearance_guard=(channel=='display' and panel is not None
                          and all(callable(getattr(panel,name,None)) for name in ('colour_limits','display_units','colormap')))
        requested_appearance=appearance_stamp() if appearance_guard else None
        requested_selection=selection[0] if selection is not None else panel._display_selection() if channel=='display' and callable(getattr(panel,'_display_selection',None)) else None
        if display_options is None and channel=="display" and retained is not None and display_scene is not None and panel is not None:
            display_options=dict(limits=panel.colour_limits(),display_units=panel.display_units(),colormap=panel.colormap())
        datasets=tuple(getattr(self,"result_datasets",{}).values())
        cleanup_settled=False
        def cancel_capture():
            nonlocal cleanup_settled
            if not cleanup_settled:
                cleanup_settled=True
                if on_cancel is not None:on_cancel()
        def completed(result):
            if result.pending:
                cancel_capture()
                return
            if result.committed:
                if not self._closing:
                    publish(result.value)
                    message=f"Export completed from {result.source}: {result.value}" if result.source else f"Export completed: {result.value}"
                    WorkbenchWorkflow._result_export_notice(self,message,request_status)
                else:
                    cancel_capture()
                    import logging
                    logging.getLogger(__name__).info('Export completed from %s: %s',result.source,result.value)
                return
            if ordered and result.error is not None and not result.cancelled:
                cancel_capture()
                if not self._closing:
                    WorkbenchWorkflow._result_export_notice(self,f'Export failed: {type(result.error).__name__}: {result.error}',request_status,error=True)
                return
            displaced=((self.project is not project or not source_current()) if source_owned else
                       (self.solution is not solution or self.project is not project or self.mesh is not mesh))
            if self._closing or result.cancelled or displaced:
                cancel_capture()
                if ordered and channel=='export' and not self._closing:
                    message='Export cancelled before publication'
                    WorkbenchWorkflow._result_export_notice(self,message,request_status)
                return
            if result.error is not None:
                cancel_capture()
                self.set_status(f"Result query failed: {result.error}",error=True)
                return
            try:
                if appearance_guard and appearance_stamp()!=requested_appearance:
                    # An in-flight request owns its captured palette/CPU
                    # colours. Replace it with the current controls rather
                    # than publishing mismatched colours or accepting its
                    # old selection as the newly displayed result.
                    cancel_capture();panel.show_results();return
                # The later drawing records its own selection once it is shown.
                if publish(result.value) is not _DRAWN_LATER and requested_selection is not None:panel._displayed_selection=requested_selection
            except Exception as error:
                access=getattr(self,"_live_result_access",None)
                if access is not None:access.discard_publication()
                cancel_capture()
                self.set_status(f"Result publication refused: {error}",error=True)
        def run(cancel):
            for other in datasets:
                if other is not dataset:
                    release=getattr(other,"release_reader",None) or other.close
                    release()
            for retired_dataset in self._take_retired_result_datasets():
                if not any(retired_dataset is current for current in getattr(self,"_result_dataset_snapshot",datasets)):
                    retired_dataset.close()
                    if source_owned and retired_dataset is dataset:cancel.set()
            if source_owned and cancel.is_set():return None  # replaced before the header read began
            from ..post.access import LiveResultAccess,result_access_scope
            access=getattr(self,"_live_result_access",None)
            accepted_bytes=getattr(access,"_publication_bytes",0)
            previous_access=access
            if dataset is not None and access is not None:
                access.close();access=None
            if access is None or getattr(self,"_live_access_revision",None)!=revision:
                if access is not None:access.close()
                limits={} if previous_access is None else dict(cache_bytes=previous_access.cache_bytes,working_bytes=previous_access.working_bytes)
                access=LiveResultAccess(analysis_status=getattr(solution,"status",None),**limits)
                if previous_access is not None:previous_access.migrate_publications_to(access)
                else:access.commit_publication(accepted_bytes)
                self._live_result_access=access
                self._live_access_revision=revision
            with result_access_scope(access):
                value=load(cancel)
                field=getattr(value,"field",value[0] if isinstance(value,tuple) and value else value)
                if display_options is not None and retained is not None and display_scene is not None and hasattr(field,"node_values") and not cancel.is_set() and getattr(field,"_live_scene",None) is None:
                    from ..presentation.retained_results import prepare_warm_field
                    from anypostfe.errors import WorkingSetError
                    try:prepare_warm_field(field,display_scene,retained,working_bytes=access.working_bytes,**display_options)
                    except WorkingSetError:
                        if dataset is None:raise
                        # A complete drawing has its own admission checks.
                        field._warm_refused=True
                return value
        return self._result_loader.request(run, completed,channel=channel,ordered=ordered,independent=source_owned)

    def _result_scale_text(self,panel):
        widget=getattr(panel,"scale",getattr(panel,"_scale",None))
        if widget is None:return None
        return widget.text() if hasattr(widget,"text") else widget.get()

    def show_results(self, *, on_ready=None, on_cancel=None) -> None:
        if self.solution is None:
            self.invalidate_result_requests()
            self.show_mesh()
            return
        panel = self.panels["Results"]
        cancel_pending=getattr(panel,'cancel_pending_display',None)
        if callable(cancel_pending):cancel_pending()
        panel.ensure_compatible_field()
        shape, solution, name = self.current_shape(), self.solution, panel.field_name()
        checkbox = getattr(panel, "envelope", getattr(panel, "_envelope", None))
        use_envelope = checkbox is not None and (checkbox.isChecked() if hasattr(checkbox, "isChecked") else checkbox.get())
        revision = getattr(self, "_result_revision", 0)
        scale_text=self._result_scale_text(panel)
        drawing=WorkbenchWorkflow._live_drawing_policy(self,panel,shape,name)
        def load(cancel):
            from ..post.access import LiveResultAccess
            access = getattr(self, "_live_result_access", None)
            scale_key=(revision,id(shape),scale_text)
            if scale_text is not None and getattr(self,"_prepared_result_scale",(None,))[0] != scale_key:
                from ..presentation.result_display import deformation_scale
                if str(scale_text).strip().lower() in {"","auto"}:
                    try:
                        magnitude=access.field(shape,"magnitude",cancel_event=cancel)
                        from types import SimpleNamespace
                        proxy=SimpleNamespace(built=shape.built,max_translation=magnitude.extreme)
                        value=deformation_scale(scale_text,self.project,proxy)
                    except KeyError:value=0.0
                else:value=deformation_scale(scale_text,self.project,shape)
                self._prepared_result_scale=(scale_key,value)
            if use_envelope:
                from ..post.access import evaluate_envelope
                value = evaluate_envelope(solution, name,cancel_event=cancel)
            else:
                value = access.field(shape, name, cancel_event=cancel)
            prepared_scale=getattr(self,"_prepared_result_scale",(None,None))
            if drawing is not None and not cancel.is_set() and prepared_scale[0]==(revision,id(shape),scale_text):
                field=getattr(value,"field",value)
                # A refusal here is met again, and reported, by publication.
                try:
                    ready=drawing(field,prepared_scale[1],cancel.is_set)
                    # No cycle: a request dropped here frees its scene at once.
                    if ready is not None:ready[1].result_field=None
                    field._live_scene=ready
                except Exception:pass
            return value
        def publish(field):
            coverage=field if hasattr(field,"admitted_case_ids") else None
            if coverage is not None:field=coverage.field
            accepted=self._publish_results_field(field)
            if accepted and coverage is not None:
                WorkbenchWorkflow._set_result_warning(self,f"Envelope coverage: {coverage.admitted_count}/{coverage.shape_count} admitted; {coverage.failed_count} failed {coverage.failed_case_ids}",error=bool(coverage.failed_count))
            if accepted is False:
                if self.solution is not None:self.show_results(on_ready=on_ready,on_cancel=on_cancel)
                return _DRAWN_LATER
            else:
                token = getattr(self, "_result_inventory_token", None)
                source_epoch = getattr(self, "_result_source_epoch", 0)
                if on_ready is not None:on_ready()
                if callable(getattr(panel, "refresh_quantities", None)):
                    WorkbenchWorkflow._schedule_result_inventory(
                        self, solution, panel, token, revision, source_epoch)
        return self._request_result(load,publish,on_cancel=on_cancel)

    def _live_drawing_policy(self, panel, shape, name):
        """Capture the controls so that a worker can build the next live scene.

        Returns ``build(field, scale, cancelled)`` giving ``(key, scene)``, or
        ``None`` where publication must build the scene itself. Publication compares the
        key with its own controls, so a scene of other settings is never shown.
        """
        viewport=getattr(self,"viewport",None)
        if getattr(viewport,"active_backend",None)!="gpu":return None
        from ..presentation.frame_updates import snapshot
        from ..presentation.retained_results import prepare
        view=snapshot(viewport)
        if view is None:return None
        geometry_of,appearance=WorkbenchWorkflow._live_scene_keys(self,panel,shape,name)
        shown=getattr(self,"_result_geometry_key",None)
        limits,display_units,colormap=appearance[1:4]
        show_nodes=panel.show_result_nodes()
        show_beam_sections=viewport.visualization.show_beam_sections
        overlay=None
        if self._show_attributes.get():
            project=getattr(shape.built,"project",self.project)
            overlay=(project,dict(case_name=self._result_case_name(shape),mesh=shape.built.mesh,
                show_supports=panel.show_result_supports(),show_loads=panel.show_result_loads(),
                show_masses=panel.show_result_masses(),show_imperfections=panel.show_imperfect_reference(),
                **self._cached_trim_display(project)))
        hidden=bool(getattr(getattr(viewport,"visibility",None),"hidden",()))
        solution,shape_index=self.solution,self.shape_index
        def build(field,scale,cancelled=lambda:False):
            key=geometry_of(scale)
            if key==shown and not hidden:return None
            scene=build_result_scene(shape,field=name,scale=scale,limits=limits,values=field,colormap=colormap,
                display_units=display_units,show_nodes=show_nodes,show_beam_sections=show_beam_sections)
            if overlay is not None:scene.merge(build_attribute_overlay(overlay[0],**overlay[1]))
            if getattr(solution,"sphere_positions",None) is not None:
                scene.merge(build_collision_overlay(solution,shape_index))
            if cancelled():return None  # a newer request waits for this worker
            # Identified as when drawn directly: an unchanged drawing stays.
            prepared=prepare(view,scene)
            if prepared is not None:scene._prepared_result_batches=prepared
            return (key,appearance),scene
        return build

    def _live_scene_keys(self, panel, shape, name):
        """``(geometry key of a scale, appearance key)`` of a live result scene."""
        fixed=(getattr(self,"_result_revision",0),id(shape))
        controls=(panel.show_result_nodes(),geometry_style_key(self.viewport.visualization),
                  panel.show_result_supports(),panel.show_result_loads(),
                  panel.show_result_masses(),panel.show_imperfect_reference(),
                  self._show_attributes.get(),self._result_case_name(shape))
        appearance=(name,panel.colour_limits(),panel.display_units(),panel.colormap(),self.viewport.visualization,
                    getattr(self.viewport,"_commercial_selection",None),getattr(self,"shape_index",None),
                    getattr(self.viewport,"active_backend",None))
        return lambda scale:(*fixed,scale,*controls),appearance

    def _schedule_result_inventory(self, solution, panel, token, revision, source_epoch):
        """Discover ancillary menus after publication, retaining canonical checks.

        The serial result worker still owns source access. Debouncing coalesces
        rapid component changes; an already-running canonical scan can finish
        but its inventory is discarded when a newer request takes ownership.
        """
        def current():
            return (not self._closing and self.solution is solution
                    and getattr(self, "_result_inventory_token", None) is token
                    and getattr(self, "_result_revision", 0) == revision
                    and getattr(self, "_result_source_epoch", 0) == source_epoch)
        def load(cancel):
            if cancel.is_set() or not current():return None
            from ..post.solver_data import solution_quantity_descriptors
            descriptors = solution_quantity_descriptors(solution)
            return descriptors if not cancel.is_set() and current() else None
        def publish(descriptors):
            if descriptors is None or not current():return
            panel.refresh_quantities(descriptors=descriptors)
            browser = getattr(self, "result_browser", None)
            if browser is not None:browser.refresh()
        def start():
            if current():self._request_result(load, publish, channel="inventory")
        self.scheduler.call_later(200, start)

    def _publish_results_field(self, result_field) -> bool:
        try:return WorkbenchWorkflow._apply_results_field(self,result_field)
        except BaseException:
            access=getattr(self,"_live_result_access",None)
            if access is not None:access.discard_publication()
            raise

    def _apply_results_field(self, result_field) -> bool:
        if self.solution is None:
            self.show_mesh()
            return False
        panel = self.panels["Results"]
        panel.ensure_compatible_field()
        shape = self.current_shape()
        if result_field.name not in {panel.field_name(),panel.field_name()+" envelope"}:
            raise ValueError("returned result field does not match the requested component")
        # Identical mode notifications queue a full workbench refresh.
        if self._view_mode != "results":
            self._view_mode = "results"
        from ..post.access import source_case_metadata
        status=source_case_metadata(shape,getattr(self.solution,"status",None))["status"]
        if not result_field.name.endswith(" envelope") and status not in {"ok","complete","completed","success","succeeded","converged"}:
            WorkbenchWorkflow._set_result_warning(self,f"Stored source snapshot from {status}; no accepted-state or portable certification claim",error=True)
        elif not result_field.name.endswith(" envelope"):WorkbenchWorkflow._set_result_warning(self,)
        scale_text=self._result_scale_text(panel)
        if scale_text is None:scale=panel.scale_value(shape)
        else:
            key=(getattr(self,"_result_revision",0),id(shape),scale_text)
            prepared=getattr(self,"_prepared_result_scale",(None,None))
            if prepared[0] != key:
                return False
            scale=prepared[1]
        geometry_of,appearance=WorkbenchWorkflow._live_scene_keys(self,panel,shape,panel.field_name())
        geometry_key=geometry_of(scale)
        ready=result_field.__dict__.pop("_live_scene",None) if hasattr(result_field,"__dict__") else None
        scene = ready[1] if ready is not None and ready[0]==(geometry_key,appearance) else None
        drawn = scene is not None
        # Settings changed since the worker drew: nothing is prepared to switch to
        # or to charge, so the new scene is drawn, and admitted, here.
        outdated = ready is not None and not drawn
        access=getattr(self,"_live_result_access",None)
        reservation=None
        from ..presentation.retained_results import scalar_buffer_bytes
        scalar_bytes=0
        if access is not None and not outdated:
            retained=getattr(self.viewport,"_retained_result",None)
            if drawn:scalar_bytes=sum(scalar_buffer_bytes(mesh) for mesh,options in (getattr(scene,'_prepared_result_batches',None) or (None,()))[1])
            elif retained and geometry_key == getattr(self,"_result_geometry_key",None):
                from ..presentation.retained_results import switched_scalar_bytes
                scalar_bytes=switched_scalar_bytes(result_field,retained)
            from ..presentation.retained_results import prepared_publication_bytes
            # A scene prepared for this field has its own colours to charge.
            candidate_scene=scene if drawn else getattr(self.viewport,"_scene",None)
            reservation=access.reserve_publication(result_field,scalar_bytes if candidate_scene is None else prepared_publication_bytes(result_field,candidate_scene,scalar_bytes))
        # A drawing the worker made is shown as it was charged, whatever changed since.
        if geometry_key == getattr(self,"_result_geometry_key",None) and not outdated and not drawn:
            from ..ui.scene import result_display_metadata
            range_,palette,legend=result_display_metadata(result_field,limits=panel.colour_limits(),
                                                          display_units=panel.display_units(),colormap=panel.colormap())
            if self.viewport.update_result_field(result_field,scalar_range=range_,colormap=palette,legend=legend):
                if reservation is not None:access.commit_publication(reservation)
                self._update_view_label()
                return True
        from ..presentation.retained_results import discard_prepared_field
        discard_prepared_field(result_field)
        if drawn:scene.result_field=result_field
        if not drawn:scene = build_result_scene(
            shape,
            field=panel.field_name(),
            scale=scale,
            limits=panel.colour_limits(),
            values=result_field,
            colormap=panel.colormap(),
            display_units=panel.display_units(),
            show_nodes=panel.show_result_nodes(),
            show_beam_sections=self.viewport.visualization.show_beam_sections,
        )
        if not drawn:scene = self._with_attributes(
            scene,
            project=getattr(shape.built,"project",self.project),
            mesh=shape.built.mesh,
            case_name=self._result_case_name(shape),
            show_supports=panel.show_result_supports(),
            show_loads=panel.show_result_loads(),
            show_masses=panel.show_result_masses(),
            show_imperfections=panel.show_imperfect_reference(),
        )
        if not drawn and getattr(self.solution, "sphere_positions", None) is not None:
            scene.merge(build_collision_overlay(self.solution, self.shape_index))
        if access is not None and getattr(self.viewport,"active_backend",None)=="gpu":
            from ..presentation.retained_results import prepare,drawn_scalar_bytes
            prepared=getattr(scene,'_prepared_result_batches',None) or prepare(self.viewport,scene)
            if prepared is not None:
                scalar_bytes=drawn_scalar_bytes(self.viewport,scene,prepared)
                access.discard_publication()
                reservation=access.reserve_publication(result_field,scalar_bytes+getattr(result_field,"_display_buffer_bytes",0))
                scene._prepared_result_batches=prepared
        from ..presentation.retained_results import prepared_publication_bytes,scalar_buffer_bytes,discard_prepared_field
        if access is not None and reservation is None:reservation=access.reserve_publication(result_field,prepared_publication_bytes(result_field,scene,0))
        if access is not None:
            access.discard_publication()
            reservation=access.reserve_publication(result_field,prepared_publication_bytes(result_field,scene,scalar_bytes))
        self._persisted_geometry_key=self._result_geometry_key=None  # as above, should this be refused
        self._persisted_frame_layout=self._persisted_frame_scene=self._persisted_drawing=None
        self.viewport.show(scene)
        discard_prepared_field(result_field)
        self._persisted_geometry_key=None
        self._result_geometry_key = geometry_key
        if reservation is not None:access.commit_publication(reservation)
        self._update_view_label()
        return True


    def _fit(self) -> None:
        self.viewport.fit()


    def _observe_run_event(self, kind: str, event: Any) -> None:
        """Optional UI-thread presentation hook; no worker or project mutation."""

    def _on_progress(self, text: str, payload: Any = None) -> None:
        line = _job_progress_text(text, payload)
        self.set_status(line)
        panel = self.panels.get("Solve")
        if panel is not None:
            panel.show_progress(line)
            panel.append_progress(line, payload=payload)

    def _on_progress_batch(self, events) -> None:
        """Legacy frontends retain their per-event presentation behavior."""
        for event in events:
            self._on_progress(event.message,event.payload)


    def _on_pick(self, ref) -> None:
        if ref is None:
            return
        self.set_status(f"selected {ref}")
        # Clicking something while results are showing reads it out: that is
        # what a probe is for, and asking for it twice would be tedious.
        if self._view_mode == "results" and self.solution is not None:
            panel = self.panels.get("Results")
            if panel is not None:
                panel.guarded(panel._probe)()


    def _selection_universe(self):
        """Stream pickable owners in model order, including all element families."""
        mode = self.selection.mode
        table = {"vertex": "vertices", "edge": "edges", "face": "faces"}.get(mode)
        if table:
            geometry = self.project.geometry
            for key in getattr(geometry, table):
                yield geometry.entity_ref(mode, key)
        elif self.mesh is not None:
            if mode == "node":
                for key in self.mesh.nodes:
                    yield MeshEntityRef(mode, key)
            elif mode == "element":
                for elements in (self.mesh.shells, self.mesh.beams, self.mesh.couplings):
                    for key in elements:
                        yield MeshEntityRef(mode, key)
            elif mode == "element_face":
                for key in self.mesh.shells:
                    yield MeshEntityRef(mode, (key, 0))


    def _select_all(self, _event=None):
        self.selection.select_all(self._selection_universe())
        return "break"


    def _delete_selection(self, _event=None):
        from ..commands import DeleteEntity

        geometry = [
            ref for ref in self.selection.items
            if getattr(ref, "kind", "") in ("vertex", "edge", "face")
            and not isinstance(ref, MeshEntityRef)
        ]
        if geometry:
            self.run_many(DeleteEntity(ref) for ref in geometry)
        else:
            self.set_status("mesh topology is immutable; delete its owning geometry or scope")
        return "break"


    def _tree_action(self, action: str, keys: tuple[str, ...]) -> None:
        if not keys:
            return
        if action == "delete":
            self._delete_tree_items(keys)
            return
        if action == "explode":
            if not all(key.startswith("feature:") for key in keys):
                self.set_status(
                    "Explode applies to geometry feature rows only",
                    error=True,
                )
                return
            try:
                exposed = self.tree.toggle_feature_topology(
                    int(key.split(":", 1)[1]) for key in keys
                )
            except ValueError as error:
                self.set_status(str(error), error=True)
                return
            self.show_geometry()
            self.set_status(
                f"{'exposed' if exposed else 'collapsed'} generated topology "
                f"for {len(keys)} feature(s); geometry was not changed"
            )
            return
        key = keys[0]
        prefix = key.split(":", 1)[0]
        page = {
            "feature": "Geometry",
            "material": "Sections",
            "plate_section": "Sections",
            "beam_section": "Sections",
            "imperfection": "Sections",
            "coordinate": "Definitions",
            "region": "Definitions",
            "unit": "Definitions",
            "mesh": "Mesh",
            "case": "Loads & BC",
            "load": "Loads & BC",
            "support": "Loads & BC",
            "mass": "Loads & BC",
            "analysis": "Solve",
            "job": "Solve",
            "result": "Results",
        }.get(prefix, "Geometry")
        if action == "edit":
            self.details.select(page)
            if prefix == "feature":
                geometry_panel = self.panels.get("Geometry")
                feature_id = int(key.split(":", 1)[1])
                edit_sketch = getattr(geometry_panel, "edit_sketch", None)
                if (
                    callable(edit_sketch)
                    and edit_sketch(feature_id)
                ):
                    self.details.set_hint(
                        f"Editing constrained sketch {self.tree.tree.item(key, 'text')}"
                    )
                    self.set_status("editable sketch loaded on its support plate")
                    return
            if prefix == "imperfection":
                section_panel = self.panels.get("Sections")
                identifier = key.split(":", 1)[1]
                if (
                    section_panel is not None
                    and section_panel.edit_imperfection(identifier)
                ):
                    self.details.set_hint(
                        f"Editing actual values of {self.tree.tree.item(key, 'text')}"
                    )
                    self.set_status("selected imperfection loaded into Details")
                    return
            if prefix in {"plate_section", "beam_section"}:
                section_panel = self.panels.get("Sections")
                if section_panel is not None and section_panel.edit_tree_item(key):
                    self.details.set_hint(
                        f"Editing {self.tree.tree.item(key, 'text')}"
                    )
                    self.set_status("selected section definition loaded into Details")
                    return
            if prefix in {"support", "mass", "load"}:
                load_panel = self.panels.get("Loads & BC")
                if load_panel is not None and load_panel.edit_tree_item(key):
                    self.details.set_hint(
                        f"Editing actual values of {self.tree.tree.item(key, 'text')}"
                    )
                    self.set_status("selected attribute loaded into Details")
                    return
            self.details.set_hint(f"Editing {self.tree.tree.item(key, 'text')}")
            return
        if action == "suppress" and prefix == "feature":
            feature_id = int(key.split(":", 1)[1])
            try:
                from ..commands import SuppressFeature
                record = self.project.geometry.features.get(feature_id)
                self.run(SuppressFeature(feature_id, not record.suppressed))
                record = self.project.geometry.features.get(feature_id)
            except ValueError as error:
                self.set_status(
                    f"feature {feature_id} unchanged: {error}",
                    error=True,
                    diagnostic={
                        "type": type(error).__name__,
                        "message": str(error),
                        "feature_id": feature_id,
                        "action": "suppress",
                    },
                )
                return
            self.set_status(
                f"feature {feature_id} "
                f"{'suppressed' if record.suppressed else 'resumed'}"
            )
            return
        if action == "rename" and prefix == "feature":
            feature_id = int(key.split(":", 1)[1])
            record = self.project.geometry.features.get(feature_id)
            name = self.dialogs.ask_text(
                "Rename feature", "Name", initial=record.name,
            )
            if name:
                from ..commands import RenameFeature
                self.workbench.execute(RenameFeature(feature_id, name), solver_affecting=False)
            return
        if action == "dependencies" and prefix == "feature":
            feature_id = int(key.split(":", 1)[1])
            dependencies = self.project.geometry.features.dependents(
                feature_id, transitive=True
            )
            self.set_status(
                f"feature {feature_id} dependents: "
                + (", ".join(map(str, dependencies)) or "none")
            )
            return
        if action == "isolate":
            isolate = getattr(self.viewport, "isolate", None)
            if callable(isolate):
                isolate(keys)
            else:
                self.set_status("isolate is available from the viewport display groups")
            return
        self.set_status(f"{action} is not available for this item")


    def _delete_tree_items(self, keys: tuple[str, ...]) -> None:
        """Delete every highlighted leaf as one dependency-audited undo item."""

        from ..commands import (
            DeleteAttribute,
            DeleteEntity,
            DeleteFeature,
            DeleteLoadCase,
            DeleteOutputRequest,
            DeleteProjectRecord,
        )
        from ..selection import parse_entity_tag

        selected = tuple(dict.fromkeys(str(key) for key in keys))
        categories: set[str] = set()
        commands = []
        mesh_ids: set[str] = set()
        job_ids: set[str] = set()
        result_ids: set[str] = set()
        cascaded_job_ids: set[str] = set()
        explicitly_selected_job_ids = {
            key.split(":", 1)[1]
            for key in selected
            if key.startswith("job:")
        }
        selected_analysis_ids = {
            key.split(":", 1)[1]
            for key in selected
            if key.startswith("analysis:")
        }
        analysis_dependent_job_ids = {
            job.id
            for job in self.project.jobs.values()
            if job.analysis_id in selected_analysis_ids
        }

        entity_refs = [parse_entity_tag(key) for key in selected]
        if any(ref is not None for ref in entity_refs):
            if not all(ref is not None for ref in entity_refs):
                self.set_status(
                    "Delete geometry separately from other tree item types",
                    error=True,
                )
                return
            categories.add("geometry")
            # Delete owners before their topology dependencies.  The whole
            # sequence remains one CompositeCommand and rolls back on failure.
            order = {"face": 0, "edge": 1, "vertex": 2}
            for ref in sorted(entity_refs, key=lambda item: order.get(item.kind, 9)):
                commands.append(DeleteEntity(ref))
        else:
            for key in selected:
                if ":" not in key:
                    self.set_status(
                        "Select individual tree items, not a branch heading",
                        error=True,
                    )
                    return
                prefix, identifier = key.split(":", 1)
                if prefix in {"support", "mass", "wet_surface", "connection", "imperfection", "load"}:
                    categories.add("attribute")
                    if key.endswith(":gravity"):
                        self.set_status(
                            "Gravity/acceleration is deleted by editing its load case",
                            error=True,
                        )
                        return
                    commands.append(DeleteAttribute(key.rsplit(":", 1)[1]))
                elif prefix == "feature":
                    categories.add("feature")
                    commands.append(DeleteFeature(int(identifier)))
                elif prefix == "case":
                    categories.add("case")
                    case = next(
                        (
                            (name, value)
                            for name, value in self.project.load_cases.items()
                            if str(getattr(value, "id", name)) == identifier
                        ),
                        None,
                    )
                    if case is None:
                        self.set_status(f"Load case {identifier!r} no longer exists", error=True)
                        return
                    commands.append(DeleteLoadCase(case[0]))
                elif prefix == "output_request":
                    categories.add("output request")
                    commands.append(DeleteOutputRequest(identifier))
                elif prefix in {"plate_section", "beam_section"}:
                    categories.add("section definition")
                    commands.append(DeleteProjectRecord(prefix, identifier))
                elif prefix in {
                    "mesh", "analysis", "job", "result", "material",
                    "coordinate", "region",
                }:
                    # A submitted analysis owns its retained job/result
                    # history.  Deleting only the definition would orphan
                    # those records, which the command layer correctly
                    # refuses.  At the tree/workflow level, explicit analysis
                    # deletion therefore removes finished dependants first in
                    # the same atomic, undoable edit.  Active jobs still fail
                    # closed in DeleteProjectRecord("job", ...).
                    if prefix == "analysis":
                        categories.add(prefix)
                        dependants = [
                            job
                            for job in self.project.jobs.values()
                            if job.analysis_id == identifier
                        ]
                        for job in dependants:
                            if job.id not in cascaded_job_ids:
                                commands.append(DeleteProjectRecord("job", job.id))
                                cascaded_job_ids.add(job.id)
                                job_ids.add(job.id)
                                if job.result_artifact_id is not None:
                                    result_ids.add(job.result_artifact_id)
                        commands.append(DeleteProjectRecord(prefix, identifier))
                        continue
                    if prefix == "job" and identifier in analysis_dependent_job_ids:
                        # The user selected both an analysis and its child job;
                        # the cascade already contains it exactly once.
                        continue
                    categories.add(prefix)
                    commands.append(DeleteProjectRecord(prefix, identifier))
                    if prefix == "mesh":
                        mesh_ids.add(identifier)
                    elif prefix == "job":
                        job_ids.add(identifier)
                    elif prefix == "result":
                        result_ids.add(identifier)
                else:
                    self.set_status(
                        f"Delete is not available for {prefix.replace('_', ' ')}",
                        error=True,
                    )
                    return

        # Homogeneous bulk edits are predictable.  Attributes and plate/beam
        # sections are intentionally normalized above so related sibling
        # types may be removed together.
        if len(categories) > 1:
            self.set_status(
                "Delete one kind of tree item at a time; nothing was changed",
                error=True,
            )
            return
        if not commands:
            return
        # Feature dependencies point from later monotonic IDs to earlier IDs.
        # Removing dependants first lets a multi-feature selection succeed
        # without implicit cascade deletion.
        if categories == {"feature"}:
            commands.sort(key=lambda command: int(command.feature_id), reverse=True)
        try:
            self.session.execute_many(
                commands,
                label=f"delete {len(commands)} tree item(s)",
                solver_affecting=categories not in ({"mesh"}, {"job"}, {"result"}),
            )
        except (ValueError, KeyError, ProjectError) as error:
            self.set_status(str(error), error=True)
            return

        if getattr(self, "mesh_record_id", None) in mesh_ids:
            self.mesh = None
            self.mesh_record_id = None
            self._mesh_details_record_id = None
            self.solution = None
            self.show_geometry()
        if self._inspection_mesh is not None and self._mesh_details_record_id in mesh_ids:
            self._inspection_mesh = None
        active_result_removed = self.active_job_id in job_ids
        if self.active_job_id is not None and result_ids:
            old_job = next(
                (
                    value for value in self.project.jobs.values()
                    if value.id == self.active_job_id
                ),
                None,
            )
            active_result_removed = active_result_removed or (
                old_job is not None and old_job.result_artifact_id is None
            )
        if active_result_removed:
            self.active_job_id = None
            self.solution = None
            self.shape_index = 0
            self.show_mesh()
        self.set_status(
            f"deleted {len(selected)} selected {next(iter(categories))} item(s)"
            + (
                f" and {len(cascaded_job_ids - explicitly_selected_job_ids)} "
                "dependent job(s)/result(s)"
                if cascaded_job_ids - explicitly_selected_job_ids
                else ""
            )
            + "; Undo restores all"
        )


    def _schedule_autosave(self) -> None:
        if self._autosave_after is not None:
            try:
                self.scheduler.cancel_call(self._autosave_after)
            except RuntimeError:
                pass
        self._autosave_after = self.scheduler.call_later(
            30_000, self._write_recovery
        )
        if self._autosave_hard_after is None:
            self._autosave_hard_after = self.scheduler.call_later(
                300_000, self._write_recovery
            )


    def _write_recovery(self) -> None:
        """Coalesce demand before UI-thread capture, then queue file I/O."""

        for attribute in ("_autosave_after", "_autosave_hard_after"):
            identifier = getattr(self, attribute, None)
            if identifier is not None:
                try:
                    self.scheduler.cancel_call(identifier)
                except RuntimeError:
                    pass
                setattr(self, attribute, None)
        if not getattr(self, "session", None) or not self.session.dirty:
            self._recovery_pending = None
            return
        if self._recovery_future is not None:
            # Keep only the document epoch, not an expensive snapshot that a
            # subsequent completion would replace before it could be written.
            self._recovery_pending = self._recovery_epoch
            self._autosave_hard_after = self.scheduler.call_later(
                300_000, self._write_recovery
            )
            return
        snapshot = self.session.snapshot()
        request = (
            self._recovery_epoch,
            dict(snapshot.document),
            {
                "document_id": self.project.document_id,
                "revision_id": snapshot.revision.id,
                "revision_sequence": snapshot.revision.sequence,
                "document_hash": snapshot.revision.document_hash,
                "model_hash": snapshot.revision.model_hash,
                "saved_document_hash": self.session.saved_document_hash,
                "source_path": self.path,
                # Materialize on the UI thread; generators over a live project
                # are not immutable worker inputs.
                "artifact_refs": tuple(
                    artifact.to_dict() for artifact in self.project.artifacts.values()
                ),
            },
        )
        self._start_recovery_write(request)
        self._recovery_pending = None
        if self.session.dirty:
            self._autosave_hard_after = self.scheduler.call_later(
                300_000, self._write_recovery
            )


    def _start_recovery_write(
        self, request: tuple[int, dict[str, Any], dict[str, Any]]
    ) -> None:
        epoch, document, keywords = request
        self._recovery_future_epoch = epoch
        self._recovery_future = self._recovery_executor.submit(
            write_autosave, document, **keywords
        )


    def _poll_recovery_write(self) -> None:
        future = self._recovery_future
        if future is None or not future.done():
            return
        epoch = self._recovery_future_epoch
        self._recovery_future = None
        try:
            future.result()
        except BaseException as error:  # noqa: BLE001 - surface worker failures
            if epoch == self._recovery_epoch:
                self.set_status(f"autosave failed: {error}", error=True)
        else:
            if epoch == self._recovery_epoch:
                self.set_status("autosaved recovery snapshot")

        pending = self._recovery_pending
        if pending is not None and pending == self._recovery_epoch:
            try:
                # Capture the latest revision AND any artifacts added while
                # the preceding write was active. Never read live state in
                # the I/O worker. Clear demand only after successful capture
                # and submission, so a failed capture remains retryable.
                self._write_recovery()
            except Exception as error:
                self.set_status(f"autosave snapshot failed: {error}", error=True)
                self._schedule_autosave()
        else:
            self._recovery_pending = None


    def recover_autosave(self) -> None:
        candidates = discover_recoveries(latest_only=True)
        if not candidates:
            raise ValueError("no recoverable ANYfem autosaves were found")
        candidate = candidates[0]
        if not self.dialogs.confirm(
            "Recover ANYfem autosave",
            f"Recover snapshot from {candidate.created_utc}?\n"
            f"Recommended action: {candidate.recommendation.replace('_', ' ')}",
        ):
            return
        project = project_from_dict(load_recovery(candidate))
        with WorkbenchWorkflow._transition_scope(self):
            self._set_project(project)
            self.session.dirty = True
            self.set_status("recovered autosave; use Save As to keep it")
            self.refresh_all()
            self.show_geometry(reset_view=True)


    @staticmethod
    def _transition_scope(app):
        """A frontend can combine document replacement and the first display."""
        scope = getattr(app, "_project_transition", None)
        return scope() if callable(scope) else nullcontext()


    def _load_recent_paths(self) -> list[str]:
        try:
            from platformdirs import user_config_path

            path = Path(user_config_path("ANYfem", appauthor=False)) / "recent.json"
            values = json.loads(path.read_text(encoding="utf-8"))
            return [str(value) for value in values if Path(value).suffix == ".anyfem"][:10]
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return []


    def _remember_recent(self, path: Path) -> None:
        if path == getattr(self, "_opening_example_path", None):
            return
        resolved = str(path.resolve())
        self._recent_paths = [
            resolved,
            *(item for item in self._recent_paths if item.casefold() != resolved.casefold()),
        ][:10]
        self._refresh_recent_menu()
        try:
            from platformdirs import user_config_path

            destination = Path(user_config_path("ANYfem", appauthor=False)) / "recent.json"
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
            temporary.write_text(
                json.dumps(self._recent_paths, indent=2) + "\n", encoding="utf-8"
            )
            os.replace(temporary, destination)
        except OSError:
            pass


    def _acquire_destination_lock(self, destination: Path) -> ProjectLock:
        current = self._project_lock
        if current is not None and current.project_path == destination.resolve(False):
            return current
        lock = ProjectLock(destination)
        decision = lock.acquire()
        if not decision.acquired:
            raise PermissionError(
                decision.reason or "project is locked by another ANYfem process"
            )
        return lock


    def guarded(self, action):
        """Show a short refusal and retain the traceback for diagnosis."""

        def wrapped() -> None:
            try:
                action()
            except Exception as error:
                send_status(self.set_status, StatusMessage.from_exception(error))

        return wrapped


    def new_project(self, *, confirm: bool = False) -> None:
        """Start a document.

        Direct callers keep the historical noninteractive API.  Commands
        reached through the File menu pass ``confirm=True`` and therefore
        protect unsaved work.
        """

        if confirm and not self._confirm_discard():
            return
        with WorkbenchWorkflow._transition_scope(self):
            self._set_project(default_project())
            release_example = getattr(self, "_release_fatigue_example", None)
            if release_example is not None:
                release_example()
            self.set_status("new model")
            self.refresh_all()
            self.show_geometry(reset_view=True)


    def open_project(
        self, path: Optional[str] = None, *, confirm: bool = False
    ) -> None:
        if confirm and not self._confirm_discard():
            return
        if path is None:
            path = self.dialogs.open_file(
                filetypes=[("ANYfem project", "*.anyfem"), ("All files", "*.*")]
            )
            if not path:
                return
        source = Path(path)
        current_lock = self._project_lock
        lock = (current_lock if current_lock is not None
                and current_lock.project_path == source.resolve(False)
                else ProjectLock(source))
        decision = lock.acquire()
        if decision.can_take_over:
            answer = self.dialogs.confirm_save(
                "Stale ANYfem project lock",
                "The previous ANYfem process no longer owns this project.\n\n"
                "Yes: take over the stale lock and edit the project.\n"
                "No: open the project read-only.\n"
                "Cancel: leave the current project open.",
            )
            if answer is None:
                return
            if answer:
                decision = lock.acquire(take_over_stale=True)
        held_lock = lock if decision.acquired else None
        try:
            loaded = load_project(source)
        except BaseException:
            if held_lock is not None and held_lock is not current_lock:
                held_lock.release()
            raise
        with WorkbenchWorkflow._transition_scope(self):
            WorkbenchWorkflow._open_loaded_project(self, loaded, source, path, held_lock, decision)

    def _open_loaded_project(self, loaded, source, path, held_lock, decision) -> None:
        """Replace the document by a loaded one and restore its meshes and results."""
        self._set_project(
            loaded,
            path=source,
            project_lock=held_lock,
            read_only=decision.read_only,
        )
        # Generated and imported meshes are optional artifacts; failure to
        # locate one never prevents the editable document from opening.
        mesh_restore_error = None
        try:
            from ..io.artifacts import ArtifactStore

            store = ArtifactStore(path)
            numbering = loaded.mesh_numbering
            if loaded.mesh_records and (numbering.active_mesh_id is not None or not numbering.generation):
                # UUID-sorted project registries do not preserve creation order.
                # Prefer the saved active record, then the imported semantics
                # association, then a usable legacy artifact by creation time.
                candidates=list(loaded.mesh_records.values())
                def priority(record):
                    artifact=loaded.artifacts.get(record.artifact_id or "")
                    return (bool(record.summary.get("active_mesh")),bool(record.artifact_id and record.artifact_id==loaded.imported_semantics_artifact_id),artifact is not None,artifact.created_utc if artifact is not None else "",record.id)
                latest = (loaded.mesh_records[numbering.active_mesh_id]
                          if numbering.active_mesh_id is not None else max(candidates, key=priority))
                self._mesh_details_record_id = latest.id
                artifact = loaded.artifacts.get(latest.artifact_id or "")
                if artifact is not None:
                    loaded_mesh = retained_mesh(self, latest.id)
                    if self.mesh_record_state(latest) == "inspection_only":
                        self._inspection_mesh = loaded_mesh
                    elif (latest.kind == "imported" or
                          (self.mesh_record_state(latest) == "completed" and
                           (not numbering.generation or numbering.active_mesh_id == latest.id))):
                        self.mesh_record_id = latest.id
                        self.mesh = loaded_mesh
                    if loaded.mesh_only and loaded.imported_format == "sesam_fem":
                        from ..io.sesam import import_sesam_artifact

                        self.imported = import_sesam_artifact(store, artifact)
                        # Use the verified sidecar association map so mesh
                        # regions and result IDs are byte-for-byte those saved.
                        self.imported.mesh = loaded_mesh
                if self._inspection_mesh is not None and not numbering.generation:
                    for prior in reversed(list(loaded.mesh_records.values())[:-1]):
                        if self.mesh_record_state(prior) != "completed":
                            continue
                        prior_artifact = loaded.artifacts.get(prior.artifact_id or "")
                        if prior_artifact is None:
                            continue
                        self.mesh = retained_mesh(self, prior.id)
                        self.mesh_record_id = prior.id
                        break
        except (OSError, ValueError) as error:
            self.mesh = None
            mesh_restore_error = str(error)
        try:
            from ..io.artifacts import ArtifactStore

            store = ArtifactStore(path)
            for job_id, record in loaded.jobs.items():
                artifact = loaded.artifacts.get(record.result_artifact_id or "")
                if artifact is None:
                    continue
                try:
                    self.result_datasets=dict(self.result_datasets,**{job_id:store.open_result(artifact,defer=True)})
                except (OSError, ValueError) as error:
                    record.diagnostics.append(
                        {
                            "type": type(error).__name__,
                            "message": f"result artifact unavailable: {error}",
                        }
                    )
            if self.result_datasets:
                self.active_job_id = next(reversed(self.result_datasets))
        except (OSError, ValueError):
            pass
        self._remember_recent(source)
        self.set_status(
            f"opened {self.path.name}"
            + (f" read-only: {decision.reason}" if decision.read_only else "")
            + (f"; mesh unavailable: {mesh_restore_error}" if mesh_restore_error else "")
        )
        self.refresh_all()
        if loaded.mesh_only and self.mesh is not None:
            self.show_mesh()
            self.viewport.fit()
        else:
            self.show_geometry(reset_view=True)


    def save_project(self, ask: bool = False, path: Optional[str] = None) -> None:
        example_copy = getattr(self, "_fatigue_example_copy", None)
        if example_copy is not None and self.path is not None and self.path.parent == Path(example_copy.name):
            ask = True
        if path is None:
            path = str(self.path) if self.path and not ask else ""
        if not path:
            path = self.dialogs.save_file(
                defaultextension=".anyfem",
                filetypes=[("ANYfem project", "*.anyfem"), ("All files", "*.*")],
                initialfile=f"{self.project.name}.anyfem",
            )
            if not path:
                return
        destination = Path(path)
        if not destination.suffix:
            destination = destination.with_suffix(".anyfem")
        if (
            self.session.read_only
            and self.path is not None
            and destination.resolve(False) == self.path.resolve(False)
        ):
            raise PermissionError("this project is locked; use Save As")
        destination_lock = self._acquire_destination_lock(destination)
        previous_lock = self._project_lock
        owns_new_lock = destination_lock is not previous_lock
        try:
            self._save_project_contents(destination)
            saved_path = save_project(self.project, destination)
        except BaseException:
            if owns_new_lock:
                destination_lock.release()
            raise
        if previous_lock is not None and previous_lock is not destination_lock:
            previous_lock.release()
        self._project_lock = destination_lock
        self.session.read_only = False
        self.path = saved_path
        self.session.mark_saved(self.path)
        self._save_intersection_lines(self.path)
        self._remember_recent(self.path)
        self._update_window_title()
        self.set_status(f"saved {self.path.name}")


    def _save_intersection_lines(self, path: Path) -> None:
        """Only for display after opening: the project is saved, whatever happens here."""
        view = getattr(self, "_intersection_view", None)
        if view is not None:
            try:
                view.save(path)
            except Exception:
                pass


    def _save_project_contents(self, destination: Path) -> None:
        """Commit sidecars before the project index JSON."""

        saved_mesh_ids: set[str] = set()
        if self.mesh is not None:
            from ..io.artifacts import ArtifactStore
            from anymesher.serialize import mesh_to_dict

            store = ArtifactStore(destination)
            mesh_record = self.project.mesh_records.get(
                getattr(self, "mesh_record_id", "")
            )
            if mesh_record is None:
                mesh_record = MeshRecord(
                    name="Imported mesh" if self.imported is not None else "Mesh",
                    kind="imported" if self.imported is not None else "generated",
                    source_model_hash=self.session.revision.model_hash,
                    mesh_input_hash="",
                    mesh_hash=canonical_hash(mesh_to_dict(self.mesh)),
                    summary={
                        "nodes": self.mesh.num_nodes,
                        "elements": self.mesh.num_elements,
                    },
                )
            imported_metadata = None
            embedded_source = None
            if self.imported is not None:
                imported_metadata, embedded_source = self.imported.artifact_embedding()
            artifact = self._existing_numbered_artifact(store, mesh_record)
            if artifact is None:
                verify_published_content(mesh_record, self.mesh)
                artifact = store.write_mesh(
                    self.mesh, mesh_id=mesh_record.id,
                    document_id=self.project.document_id, model_hash=mesh_record.source_model_hash,
                    mesh_hash=mesh_record.mesh_hash, structural_preparation=mesh_record.structural_preparation,
                    imported_model=imported_metadata, embedded_source=embedded_source)
            mesh_record.artifact_id = artifact.id
            with self.session.transaction("record saved mesh", solver_affecting=False):
                self.project.mesh_records[mesh_record.id] = mesh_record
                for candidate in self.project.mesh_records.values():
                    candidate.summary.pop("active_mesh",None)
                mesh_record.summary["active_mesh"]=True
                self.project.artifacts[artifact.id] = artifact
                if self.imported is not None:
                    self.project.imported_semantics_artifact_id = artifact.id
            self.mesh_record_id = mesh_record.id
            self._meshes[mesh_record.id] = self.mesh
            saved_mesh_ids.add(mesh_record.id)
        self._persist_cached_mesh_artifacts(destination, exclude=saved_mesh_ids)
        from ..io.artifacts import ArtifactStore
        target_store = ArtifactStore(destination)
        if self.path is not None:
            source_store = ArtifactStore(self.path)
            if source_store.root.resolve() != target_store.root.resolve():
                child_artifacts = {
                    run.child[key]["id"]
                    for run in self.project.submodel_runs.values()
                    for key in ("mesh_artifact", "result_artifact")
                }
                for artifact in self.project.artifacts.values():
                    if (artifact.kind == "mesh" or artifact.id in child_artifacts) and not target_store.verify(artifact):
                        target_store.copy_from(source_store, artifact)
        self._persist_result_artifacts(destination)

    def _existing_numbered_artifact(self, store, record):
        """Reuse the immutable artifact, including when saving the project under a new name."""
        from ..io.artifacts import ArtifactStore
        artifact = self.project.artifacts.get(record.artifact_id)
        if artifact is None or "mesh_sources" not in record.summary:
            return None
        if store.verify(artifact):
            return artifact
        if self.path and ArtifactStore(self.path).root.resolve() != store.root.resolve():
            return store.copy_from(ArtifactStore(self.path), artifact)
        return None


    def _persist_cached_mesh_artifacts(
        self, destination: Path, *, exclude: set[str]
    ) -> None:
        """Persist retained stale generated meshes so they remain inspectable."""

        if not self._meshes:
            return
        from ..io.artifacts import ArtifactStore

        store = ArtifactStore(destination)
        for mesh_id, mesh in tuple(self._meshes.items()):
            if mesh_id in exclude:
                continue
            record = self.project.mesh_records.get(mesh_id)
            if record is None or record.kind == "imported":
                continue
            if self._existing_numbered_artifact(store, record) is not None:
                continue
            verify_published_content(record, mesh)
            artifact = store.write_mesh(
                mesh,
                mesh_id=record.id,
                document_id=self.project.document_id,
                model_hash=record.source_model_hash,
                mesh_hash=record.mesh_hash,
                structural_preparation=record.structural_preparation,
            )
            with self.session.transaction(
                "record retained mesh artifact", solver_affecting=False
            ):
                record.artifact_id = artifact.id
                self.project.artifacts[artifact.id] = artifact


    def _persist_result_artifacts(self, destination: Path) -> None:
        """Write in-memory results and copy unopened sidecars for Save As."""

        from ..io.artifacts import ArtifactStore

        # Do not race an automatic post-job write with the explicit save.
        for job_id, future in tuple(self._artifact_futures.items()):
            try:
                artifact = future.result()
            except BaseException as error:
                record = self.project.jobs.get(job_id)
                if record is not None:
                    record.diagnostics.append(
                        {"type": type(error).__name__, "message": str(error)}
                    )
            else:
                source_destination = self._artifact_destinations.get(job_id)
                if job_id in self.project.jobs and source_destination is not None:
                    self._record_result_artifact(
                        job_id, artifact, source_destination
                    )
            self._artifact_futures.pop(job_id, None)
            self._artifact_destinations.pop(job_id, None)

        store = ArtifactStore(destination)
        written: set[str] = set()
        for job_id, solution in tuple(self.solutions.items()):
            record = self.project.jobs.get(job_id)
            if record is None:
                continue
            existing = self.project.artifacts.get(record.result_artifact_id)
            if existing is not None and existing.kind == "result" and store.verify(existing):
                # A completed job already owns this immutable file. The result
                # viewer can have it open, which also prevents replacement on Windows.
                written.add(existing.id)
                continue
            artifact = write_solution_artifact(
                store, solution, **self._result_artifact_fields(job_id, record)
            )
            self._record_result_artifact(job_id, artifact, destination)
            written.add(artifact.id)

        written.update(self._persist_job_log_artifacts(destination))

        if self.path is None or self.path.resolve(False) == destination.resolve(False):
            return
        source = ArtifactStore(self.path)
        for record in self.project.jobs.values():
            for artifact_id, label in (
                (record.result_artifact_id, "result"),
                (record.log_artifact_id, "job log"),
            ):
                if not artifact_id or artifact_id in written:
                    continue
                artifact = self.project.artifacts.get(artifact_id)
                if artifact is None:
                    continue
                try:
                    copied = store.copy_from(source, artifact)
                except (OSError, ValueError) as error:
                    record.diagnostics.append(
                        {
                            "type": type(error).__name__,
                            "message": f"{label} artifact unavailable during Save As: {error}",
                        }
                    )
                    continue
                self.project.artifacts[copied.id] = copied


    def _persist_job_log_artifacts(self, destination: Path) -> set[str]:
        """Finish automatic log writes and reproduce current logs on save."""

        from ..io.artifacts import ArtifactStore

        written: set[str] = set()
        for job_id, future in tuple(self._log_futures.items()):
            try:
                artifact = future.result()
            except BaseException as error:
                record = self.project.jobs.get(job_id)
                if record is not None:
                    record.diagnostics.append(
                        {"type": type(error).__name__, "message": str(error)}
                    )
            else:
                if job_id in self.project.jobs:
                    self._record_job_log_artifact(job_id, artifact)
                    written.add(artifact.id)
            self._log_futures.pop(job_id, None)
            self._log_destinations.pop(job_id, None)

        store = ArtifactStore(destination)
        terminal = {"completed", "cancelled", "failed", "partial", "interrupted"}
        for job_id, record in self.project.jobs.items():
            status = getattr(record.status, "value", str(record.status))
            if status not in terminal:
                continue
            try:
                entries = self.job_manager.log(job_id)
            except KeyError:
                continue
            artifact = store.write_log(job_id, entries)
            self._record_job_log_artifact(job_id, artifact)
            written.add(artifact.id)
        return written


    def import_sesam_model(self, path: Optional[str] = None) -> None:
        if path is None:
            path = self.dialogs.open_file(
                filetypes=[("SESAM FEM", "*.FEM *.fem"), ("All files", "*.*")]
            )
            if not path:
                return
        model = import_sesam(path)
        if not self._confirm_discard():
            return
        project = model.project()
        project.mesh_only = True
        project.imported_format = "sesam_fem"
        self._set_project(project, imported=model)
        self.mesh = model.mesh
        # Jobs submitted before the first save still need a stable mesh
        # identity, so their retained answers can resolve that mesh on reopen.
        from anymesher.serialize import mesh_to_dict
        record = MeshRecord(
            name="Imported mesh", kind="imported",
            source_model_hash=self.session.revision.model_hash,
            mesh_input_hash="",
            mesh_hash=canonical_hash(mesh_to_dict(model.mesh)),
            summary={"nodes": model.mesh.num_nodes,
                     "elements": model.mesh.num_elements, "active_mesh": True},
        )
        with self.session.transaction("record imported mesh", solver_affecting=False):
            self.project.mesh_records[record.id] = record
        self.mesh_record_id = record.id
        self._meshes[record.id] = model.mesh
        note = (
            ""
            if not model.diagnostics
            else f"; {len(model.diagnostics)} diagnostic(s)"
        )
        self.set_status(
            f"imported {model.summary()}{note}. Geometry editing is off: an "
            "imported file has a mesh, not plates and lines."
        )
        self.refresh_all()
        self.show_mesh()
        self.viewport.fit()


    def _set_project(
        self,
        project: Project,
        *,
        path: Path | None = None,
        imported=None,
        project_lock: ProjectLock | None = None,
        read_only: bool = False,
    ) -> None:
        # Finish old-document writers while its lock and session still belong
        # to us. Their completion must never be applied to a new document.
        try:
            self.flush_project_writes()
        except BaseException:
            if project_lock is not None and project_lock is not self._project_lock:
                project_lock.release()
            raise
        try:
            self.viewport.cancel_construction()
            self.worker.cancel()
            self.commands.remove_listener(self.refresh_all)
            self.session.remove_listener(self._on_revision_changed)
        except (AttributeError, ValueError):
            pass
        if self._project_lock is not None and self._project_lock is not project_lock:
            self._project_lock.release()
        self._project_lock = project_lock
        self._recovery_epoch += 1
        self._recovery_pending = None
        self.close_result_access()
        self.workbench.replace_project(
            project,
            path=path,
            imported=imported,
            read_only=read_only,
        )
        plan_shelf(self).clear()
        # The lines of the Intersections view, if there are any beside the project.
        self._saved_lines = None if path is None else SavedLines(path, self.session.revision.model_hash, project)
        self.__dict__.setdefault("_mesh_submissions", {}).clear()       # their manager is gone, no event comes for them
        self._active_loading_hash = _loading_hash(project)
        self._inspection_mesh = None
        self._geometry_scene_cache = None
        self._mesh_layout_preview = None
        cancel_construction=getattr(self.viewport,"cancel_construction",None)
        if callable(cancel_construction):cancel_construction()
        mesh_panel = self.panels.get("Mesh")
        if mesh_panel is not None:
            mesh_panel.reset_mesh_drafts()
        self.commands.add_listener(self.refresh_all)
        self.session.add_listener(self._on_revision_changed)
        self.worker = JobWorkerFacade(self.job_manager)
        self.tree.project = project
        self.tree.reset_feature_exposure()
        self._artifact_futures.clear()
        self._artifact_destinations.clear()
        self._log_futures.clear()
        self._log_destinations.clear()
        self._active_mesh_task_id = None
        self._mesh_details_record_id = None
        self.selection.clear()
        self._update_window_title()

    def flush_project_writes(self) -> None:
        """Drain owned sidecar/recovery writers before relinquishing a lock.

        These workers perform file I/O only and do not wait for UI callbacks.
        Record failures through the existing artifact diagnostic path.
        """
        for futures in (self._artifact_futures, self._log_futures):
            for future in tuple(futures.values()):
                try:
                    future.result()
                except Exception:
                    pass  # Pollers retain the failure on the owning job.
        self._poll_result_artifacts()
        self._poll_job_log_artifacts()
        while self._recovery_future is not None or self._recovery_pending is not None:
            if self._recovery_future is None:
                if self._recovery_pending != self._recovery_epoch:
                    self._recovery_pending = None
                    break
                # A failed deferred capture must not silently relinquish the
                # document lock on replacement/close. Retry here and let a
                # validation/submission failure reach the existing caller.
                self._write_recovery()
                if self._recovery_future is None:
                    break  # The document was saved while demand was pending.
            try:
                self._recovery_future.result()
            except Exception:
                pass  # Recovery poller reports the failure.
            self._poll_recovery_write()


    def _confirm_discard(self) -> bool:
        if not getattr(self, "session", None) or not self.session.dirty:
            return True
        answer = self.dialogs.confirm_save(
            "Unsaved ANYfem project",
            "Save the current project before continuing?",
        )
        if answer is None:
            return False
        if answer:
            self.save_project()
            return not self.session.dirty
        return True


    def import_calculix_result(self, path: Optional[str] = None) -> None:
        """Read a CalculiX FRD onto the current model."""

        if path is None:
            path = self.dialogs.open_file(
                filetypes=[
                    ("CalculiX results", "*.frd *.FRD *.dat *.DAT"),
                    ("All files", "*.*"),
                ]
            )
            if not path:
                return
        self._attach_results(import_calculix_results(path))


    def import_sesam_result(self, path: Optional[str] = None) -> None:
        """Read SESAM SIF shell stresses onto the current model."""

        if path is None:
            path = self.dialogs.open_file(
                filetypes=[("SESAM SIF", "*.SIF *.sif"), ("All files", "*.*")]
            )
            if not path:
                return
        self._attach_results(import_sesam_results(path))


    def _attach_results(self, results) -> None:
        """Bind imported results to whatever model is loaded.

        Matching is by node ID, so this needs a model that has been meshed or
        imported.  A mismatch is reported rather than partially attached.
        """

        built = self.built()
        if built is None:
            raise ValueError(
                "generate or import a mesh first: results are matched to a "
                "model by node ID, so there has to be one to match against"
            )
        solution = results.attach(built)
        # Imported answers own a separate retained result identity. Reusing a
        # previous solve's active job would mislabel its quantity and provenance.
        from ..model.records import JobRecord,JobStatus
        from datetime import datetime,timezone
        now=datetime.now(timezone.utc).isoformat()
        mesh_record=self.project.mesh_records.get(self.mesh_record_id or "")
        if mesh_record is None:
            from anymesher.serialize import mesh_to_dict
            mesh_record=MeshRecord(name="Imported mesh" if self.imported is not None else "Mesh",kind="imported" if self.imported is not None else "generated",source_model_hash=self.session.revision.model_hash,mesh_input_hash="",mesh_hash=canonical_hash(mesh_to_dict(self.mesh)),summary={"nodes":self.mesh.num_nodes,"elements":self.mesh.num_elements})
        source_hash=results.source_hash
        record=JobRecord(analysis_id="",name=f"Imported {results.format}: {Path(results.source).name}",model_hash=self.session.revision.model_hash,mesh_hash=mesh_record.mesh_hash,analysis_hash=canonical_hash({"format":results.format,"source_hash":source_hash}),input_hash=source_hash,status=JobStatus.COMPLETED,created_utc=now,started_utc=now,finished_utc=now,summary={"source":str(results.source),"source_hash":source_hash,"format":results.format})
        with self.session.transaction("attach imported results",solver_affecting=False):
            self.project.mesh_records[mesh_record.id]=mesh_record
            self.project.jobs[record.id]=record
        self.mesh_record_id=mesh_record.id;self._meshes[mesh_record.id]=self.mesh
        self.solutions[record.id]=solution;self.active_job_id=record.id
        self.solution=solution;self.shape_index=0
        self.set_status(results.summary())
        self.refresh_all()
        self.show_results()


    def built(self):
        """The built model behind the current mesh, if there is one."""

        if self.imported is not None:
            return self.imported.built(project=self.project)
        if self.mesh is None:
            return None
        from ..solve.build import build_fe_model

        return build_fe_model(
            self.project, self.mesh, load_case=_load_free_case(self.project),
            require_loads=False, require_supports=False,
        )


    def export_deck(self, path: Optional[str] = None) -> None:
        if self.mesh is None:
            raise ValueError("generate or import a mesh first")
        if path is None:
            path = self.dialogs.save_file(
                defaultextension=".inp",
                filetypes=[("CalculiX deck", "*.inp"), ("All files", "*.*")],
                initialfile=f"{self.project.name}.inp",
            )
            if not path:
                return
        built = self.build_current()
        written = export_calculix_deck(built, path)
        self.set_status(
            f"deck written to {Path(path).name}. A generated deck is a handoff, "
            "not evidence: it says nothing until it has been run and compared."
        )
        return written


    def build_current(self):
        """The built model for whatever is loaded, imported or modelled."""

        if self.imported is not None:
            case = self.project.load_cases.get(self.active_case())
            return self.imported.built(case, project=self.project)
        if self.mesh is None:
            raise ValueError("generate a mesh first")
        return build_fe_model(self.project, self.mesh)


    def mesh_diagnostic_report(self, *, draft=None) -> str:
        """Describe mesh submission evidence without consulting toolkit widgets.

        Draft fields are labelled separately: editing them does not change an
        already generated mesh. Failed/stale jobs never supply active counts.
        """
        import sys

        record_id = (getattr(self, "_active_mesh_task_id", None)
                     or getattr(self, "_mesh_details_record_id", None)
                     or getattr(self, "mesh_record_id", None))
        record = self.project.mesh_records.get(record_id or "")
        if record is None and self.project.mesh_records:
            record = next(reversed(self.project.mesh_records.values()))
        settings = self.project.native_mesh_settings
        mesh = self.mesh
        extension = sys.modules.get("anymesher._native")
        evidence = {
            "project": self.project.name,
            "draft_not_yet_submitted": draft,
            "project_target_size": self.project.target_size,
            "persisted_settings": None if settings is None else {
                "target_size": settings.target_size,
                "element_order": settings.element_order,
                "backend": settings.backend.value,
                "certification_mode": settings.certification_mode.value,
                "controls": settings.controls,
                "parameters": settings.parameters,
            },
            "seeding_pins": self.seeding_overrides,
            "triangulation_backend_requested": self.project.native_triangulation_backend,
            "runtime": {
                "scope": "reporting process; worker backend evidence is in selected_job.summary",
                "python_executable": sys.executable,
                "mesher_module": getattr(sys.modules.get("anymesher"), "__file__", None),
                "native_extension_loaded": extension is not None,
                "native_extension_path": getattr(extension, "__file__", None),
                "reference_seed_capability_loaded": (
                    None if extension is None
                    else callable(getattr(extension, "reference_delaunay", None))
                ),
            },
            "selected_job": None if record is None else {
                "id": record.id, "name": record.name, "status": record.status,
                "effective_state": self.mesh_record_state(record),
                "source_model_hash": record.source_model_hash,
                "mesh_input_hash": record.mesh_input_hash, "mesh_hash": record.mesh_hash,
                "summary": record.summary, "diagnostics": record.diagnostics,
                "structural_preparation": record.structural_preparation,
            },
            "active_mesh": None if mesh is None else {
                "record_id": getattr(self, "mesh_record_id", None),
                "nodes": mesh.num_nodes,
                "elements": mesh.num_elements,
                "shells": len(mesh.shells),
                "beams": len(mesh.beams),
                "diagnostics": getattr(mesh, "hybrid_diagnostics", {}),
            },
        }
        evidence = _bounded_mesh_diagnosis(evidence)
        shown = beam_end_record(self, record)
        ends = () if shown is None else tuple(shown.summary.get("beam_end_gaps", ()))
        return ("ANYfem mesh diagnosis\n\n"
                "Target size is nominal. Local controls, seeding pins, structural "
                "bay conformity and quality rules can limit size changes.\n"
                "Draft settings apply only when Generate mesh is submitted. "
                "Active mesh counts below describe the currently published mesh.\n"
                "The optional reference-seed capability accelerates quad-first "
                "seeding; its absence does not mean the native backend is unavailable.\n"
                "This is a bounded summary. Omission paths/counts are listed; "
                "full detail remains in mesh diagnostics, project settings and job records.\n\n"
                + "".join(f"Close to a plate: {end}\n" for end in ends) + "\n" * bool(ends)
                + json.dumps(evidence, indent=2, sort_keys=True,
                             ensure_ascii=False, default=str) + "\n")

    def diagnostic_report(self, *, recent_commands=()) -> str:
        """Fresh, bounded current metadata; no model build or artifact access."""
        from ..diagnostics import _capture
        from itertools import islice
        selection=self.selection
        def selection_snapshot():
            try:count=len(selection)
            except TypeError:count=len(selection.ordered_items)
            sample=tuple(repr(item) for item in islice(selection.ordered_items,20)) if count<=100 else ()
            return {'domain':selection.domain.value,'mode':selection.mode,'allowed_kinds':tuple(sorted(selection.allowed_kinds)),
                    'total':count,'included':len(sample),'truncated':count>len(sample),'items':sample}
        def dataset_snapshot():
            dataset=getattr(self,'result_datasets',{}).get(getattr(self,'active_job_id',None))
            return {'status':'not_registered'} if dataset is None else {'status':'registered','type':type(dataset).__name__,'metadata_ready':getattr(dataset,'metadata_ready',None),'contents':'not_opened_by_diagnosis'}
        def status_text():
            getter=getattr(self._status,'get',None)
            return getter() if callable(getter) else self._status.cget('text')
        context={
            'project_path':_capture(lambda:None if self.path is None else str(self.path)),
            'details_page':_capture(lambda:getattr(self.details,'_current',None)),
            'view_mode':_capture(lambda:self._view_mode),
            'renderer_requested':_capture(lambda:getattr(self.viewport,'requested_backend',None)),
            'renderer_active':_capture(lambda:getattr(self.viewport,'active_backend',None)),
            'status_text':_capture(status_text),
            'result_dataset':_capture(dataset_snapshot),
            'dirty':_capture(lambda:getattr(self.session,'dirty',None)),
            'read_only':_capture(lambda:getattr(self.session,'read_only',None)),
            'revision':_capture(lambda:{'sequence':self.session.revision.sequence,'document_hash':self.session.revision.document_hash,'model_hash':self.session.revision.model_hash}),
            'selection':_capture(selection_snapshot),
            'active_mesh_record':_capture(lambda:self.project.mesh_records.get(str(getattr(self,'mesh_record_id','')))),
            'submitted_solver_input_reports':_capture(lambda:{'total':len(getattr(self,'submitted_input_reports',{})),'status':'existing reports not expanded; no new solver input was compiled'}),
        }
        return build_diagnostic_report(self.project,errors=getattr(self,'_error_diagnostics',()),context=context,recent_commands=recent_commands,
            loaded_mesh=getattr(self,'mesh',None),solution=getattr(self,'solution',None))


def _bounded_mesh_diagnosis(evidence):
    """Breadth-first sampling: bounded work/storage, retaining nearby scalars.

    Never materialize a mapping/array or stringify arbitrary objects. Breadth
    first traversal gives every top-level section a share before table rows.
    Paths refer to the returned JSON tree; values in the source are untouched.
    """
    from collections import deque
    from itertools import islice

    queue = deque()
    omissions = []
    omission_count = 0
    remaining_nodes, remaining_text = 512, 8192

    def omit(path, reason, total=None, included=0):
        nonlocal omission_count
        omission_count += 1
        if len(omissions) < 64:
            omissions.append({"path": path[:160], "reason": reason,
                              "total": total, "included": included})

    def text(value, path, limit=256):
        nonlocal remaining_text
        count = min(len(value), limit, remaining_text)
        remaining_text -= count
        if count < len(value):
            omit(path, "string characters", len(value), count)
        return value[:count]

    def stage(value, path, depth):
        nonlocal remaining_nodes
        if remaining_nodes <= 0:
            omit(path, "node budget")
            return None
        remaining_nodes -= 1
        if value is None or type(value) in (bool, int, float):
            return value
        if isinstance(value, str):
            return text(value, path)
        if isinstance(value, np.generic):
            return stage(value.item(), path, depth)
        if isinstance(value, Mapping):
            result = {}
        elif isinstance(value, (tuple, list, np.ndarray)):
            result = []
        elif is_dataclass(value) and not isinstance(value, type):
            result = {}
        else:
            omit(path, "unsupported object; type only")
            return {"type": text(type(value).__name__, path)}
        queue.append((value, result, path, depth))
        return result

    result = stage(evidence, "$", 0)
    while queue:
        value, target, path, depth = queue.popleft()
        if is_dataclass(value) and not isinstance(value, type):
            from dataclasses import fields
            entries = [(field.name, getattr(value, field.name)) for field in fields(value)]
            total, limit = len(entries), 16
        elif isinstance(value, Mapping):
            total, limit = len(value), 16
            # Preserve status/quality/backend evidence even in large tables.
            priority = ("status", "reason", "actual_backend", "selected_backend",
                        "fallback_reason", "backend", "minimum", "maximum",
                        "count", "warning_count", "certifiable")
            keys = [key for key in priority if key in value]
            keys += [key for key in islice(value, 16) if key not in keys]
            entries = ((key, value[key]) for key in keys[:limit])
        else:
            total, limit = (int(value.size) if isinstance(value, np.ndarray) else len(value)), 4
            entries = ((index, value.flat[index] if isinstance(value, np.ndarray) else value[index])
                       for index in range(min(total, limit)))
        included = 0
        if depth < 6:
            for key, item in islice(entries, min(limit, remaining_nodes)):
                name = key if isinstance(key, str) else str(key) if type(key) is int else type(key).__name__
                name = text(name, path, 96)
                child_path = f"{path}.{name}"[:160]
                rendered = stage(item, child_path, depth + 1)
                if isinstance(target, dict):
                    if name in target:
                        name = f"{name[:80]}#{included}"
                    target[name] = rendered
                else:
                    target.append(rendered)
                included += 1
        if included < total:
            omit(path, "depth limit" if depth >= 6 else "bounded sample", total, included)
    result["report_limits"] = {"max_nodes": 512, "max_depth": 6,
        "mapping_sample": 16, "sequence_sample": 4, "string_characters": 256,
        "omission_count": omission_count, "omission_paths": omissions,
        "omission_paths_not_listed": omission_count - len(omissions),
        "full_details": "Original mesh.hybrid_diagnostics, project settings and mesh_records"}
    return result


def _solution_report(solution) -> str:
    """A text summary that suits whichever analysis produced the result."""

    mesh = solution.built.mesh
    lines = [
        solution.built.project.name,
        "",
        f"nodes                {mesh.num_nodes}",
        f"shell elements       {len(mesh.shells)}",
        f"beam elements        {len(mesh.beams)}",
        "",
        solution.summary(),
    ]

    shapes = getattr(solution, "shapes", None)
    if shapes:
        lines.append("")
        for shape in shapes[:12]:
            lines.append(f"  {shape.label:<16} {shape.value:.6g}")
        if len(shapes) > 12:
            lines.append(f"  ... {len(shapes) - 12} more")

    steps = getattr(solution, "steps", None)
    if steps:
        lines.append("")
        lines.append(f"steps                {len(steps)}")
        lines.append(f"status               {solution.status}")
    return "\n".join(lines)


def _mesh_quality_certifiable(diagnostics):
    """Whether every element angle was accepted without a warning.

    The mesher's own ``certifiable`` answers something else: a strict audit of the geometry.
    """
    angles = diagnostics.get("t3_angle_rule")
    if angles is None:
        return diagnostics.get("certifiable", True)
    return isinstance(angles, Mapping) and angles.get("warning_count") == 0


def _job_progress_text(message: str, payload: Any = None) -> str:
    """Format strings and ANYfeSolver ProgressEvents for the live transcript."""

    base = str(message or "").strip()
    if payload is None or isinstance(payload, str):
        return base or "working"

    def value(name: str, default=None):
        attribute = getattr(payload, name, None)
        if attribute is not None:
            return attribute
        getter = getattr(payload, "get", None)
        return getter(name, default) if callable(getter) else default

    stage = str(value("stage", "")).strip().replace("_", " ")
    detail = str(value("message", base) or base).strip()
    qualifiers = []
    completed = value("completed")
    total = value("total")
    fraction = value("fraction")
    iteration = value("iteration")
    if completed is not None and total not in (None, 0, 0.0):
        qualifiers.append(f"{float(completed):g}/{float(total):g}")
    elif fraction is not None:
        qualifiers.append(f"{100.0 * float(fraction):.0f}%")
    if iteration is not None:
        qualifiers.append(f"iteration {int(iteration)}")
    for key, label in (
        ("load_factor", "load"),
        ("time_s", "t"),
        ("residual_norm", "residual"),
    ):
        item = value(key)
        if item is not None:
            suffix = " s" if key == "time_s" else ""
            qualifiers.append(f"{label} {float(item):.5g}{suffix}")
    prefix = stage or "solver"
    line = f"{prefix}: {detail}" if detail and detail != stage else prefix
    return line + (f"  [{' | '.join(qualifiers)}]" if qualifiers else "")


def _loading_hash(project: Project) -> str:
    """Hash persisted load inputs without copying runtime change callbacks."""
    from ..io.project_file import _load_case_to_dict

    return canonical_hash({
        "load_cases": [_load_case_to_dict(case) for case in sorted(project.load_cases.values(), key=lambda case: case.name)],
        "combinations": [
            {"id": item.id, "name": item.name, "factors": dict(item.factors)}
            for item in sorted(project.combinations.values(), key=lambda item: item.name)
        ],
    })


def _record_settings(value: Any) -> Any:
    """Make analysis settings deterministic and JSON-safe for provenance."""

    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _record_settings(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_record_settings(item) for item in value]
    if hasattr(value, "tolist"):
        return _record_settings(value.tolist())
    if hasattr(value, "to_dict"):
        return _record_settings(value.to_dict())
    if is_dataclass(value):
        return _record_settings(asdict(value))
    return {"type": type(value).__name__, "repr": repr(value)}


def _submitted_input_report(
    project: Project,
    definition: AnalysisDefinition,
    options: Dict[str, Any],
    mesh: Any,
    *,
    revision: int,
    model_hash: str,
    mesh_hash: str,
    output_scopes: Sequence[Mapping[str, Any]] = (),
) -> str:
    """Readable, deterministic solver-input record without dumping mesh arrays."""

    load_cases = []
    for case in sorted(project.load_cases.values(), key=lambda item: item.name):
        load_cases.append(
            {
                "id": case.id,
                "name": case.name,
                "follower_pressure": case.follower_pressure,
                "gravity_or_acceleration_m_per_s2": _record_settings(case.gravity),
                "gravity_coordinate_system_id": case.gravity_coordinate_system_id,
                "point_loads": _record_settings(case.point_loads),
                "pressures": _record_settings(case.pressures),
                "line_loads": _record_settings(case.line_loads),
                "surface_tractions": _record_settings(case.surface_tractions),
                **(
                    {
                        "wet_pressures": _record_settings(case.wet_pressures),
                        "time": case.time,
                        "parameters": _record_settings(case.parameters),
                        "series": case.series,
                        "step": case.step,
                    }
                    if case.wet_pressures
                    or case.time is not None
                    or case.parameters
                    or case.series is not None
                    else {}
                ),
                **(
                    {"connection_loads": _record_settings(case.connection_loads)}
                    if case.connection_loads
                    else {}
                ),
                **({"times": list(case.times)} if case.times is not None else {}),
                **({"parent": case.parent} if case.parent is not None else {}),
            }
        )
    support_inputs = []
    for support in project.supports:
        engineering = {
            dof: {
                "value": 1000.0 * float(value),
                "unit": "mm" if dof.startswith("u") else "mrad",
            }
            for dof, value in support.constraints.items()
        }
        support_inputs.append(
            {
                "id": support.id,
                "name": support.name,
                "ref": _record_settings(support.ref),
                "region": _record_settings(support.region),
                "coordinate_system_id": support.coordinate_system_id,
                "constraints_SI": dict(support.constraints),
                "constraints_engineering": engineering,
            }
        )
    mesh_summary = {
        "uuid": getattr(mesh, "id", None),
        "nodes": getattr(mesh, "num_nodes", None),
        "elements": getattr(mesh, "num_elements", None),
        "shell_elements": len(getattr(mesh, "shells", {})) if mesh is not None else 0,
        "beam_elements": len(getattr(mesh, "beams", {})) if mesh is not None else 0,
        "mesh_hash": mesh_hash,
    }
    payload = {
        "record": {
            "project": project.name,
            "revision": int(revision),
            "model_hash": model_hash,
            "note": (
                "Numerical values are SI unless a key states another unit. "
                "Mesh connectivity is identified by mesh_hash and omitted from this UI view."
            ),
        },
        "analysis": definition.to_dict(),
        "output_requests": [
            project.output_requests[identifier].to_dict()
            for identifier in definition.output_request_ids
        ],
        "output_request_scopes": list(output_scopes),
        "submitted_options": _record_settings(options),
        "mesh": mesh_summary,
        "units": project.units.to_dict(),
        "coordinate_systems": [
            item.to_dict()
            for item in sorted(project.coordinate_systems.values(), key=lambda item: item.id)
        ],
        "materials": [
            item.to_dict()
            for item in sorted(project.materials.values(), key=lambda item: item.name)
        ],
        "plate_sections": _record_settings(
            sorted(project.plate_sections.values(), key=lambda item: item.name)
        ),
        "beam_sections": _record_settings(
            sorted(project.beam_sections.values(), key=lambda item: item.name)
        ),
        "section_assignments": [
            item.to_dict()
            for item in sorted(
                project.section_assignments.values(), key=lambda item: item.id
            )
        ],
        "supports": support_inputs,
        "masses": _record_settings(project.masses),
        **(
            {"wet_surfaces": _record_settings(project.wet_surfaces)}
            if project.wet_surfaces
            else {}
        ),
        **(
            {"connections": _record_settings(project.connections)}
            if project.connections
            else {}
        ),
        "load_cases": load_cases,
        "combinations": _record_settings(
            sorted(project.combinations.values(), key=lambda item: item.name)
        ),
        "imperfections": _record_settings(project.imperfections),
        "regions": project.regions.to_list(),
    }
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)


def _job_submit_options(request_flags):
    """Extra ``JobManager.submit`` options of an analysis job: a shell result-axes
    request runs the analysis worker contained, so it may start the axes step's
    contained child jobs (D2-1 PR 2); every other job is submitted as before."""

    return {"containment": True} if request_flags.get("requested_shell_axes") else {}


def _requested_recovery(output_scopes):
    """The ``requested_*`` keyword flags of :func:`_execute_analysis_job`
    implied by the frozen output requests.

    Only an ``axes_*`` request adds anything beyond the three stress flags:
    ``requested_shell_axes``, plus both ``requested_stress`` and
    ``requested_global_stress`` (design D2 rev 4, section 5: the global
    surface tensors stay available next to the station records).  Without
    one, the flags are exactly what they were before D2-1.
    """

    keys = [(scope, key) for scope in output_scopes for key in scope["request"]["quantity_keys"]]
    flags = {
        "requested_stress": any(key.startswith("stress") for _scope, key in keys),
        "requested_global_stress": any(
            scope["request"]["basis"] == "global" and scope["request"]["recovery"] != "patch" and
            any(key.startswith("stress") for key in scope["request"]["quantity_keys"])
            for scope in output_scopes
        ),
        "requested_patch_stress": any(
            scope["request"]["recovery"] == "patch" and
            any(key.startswith("stress") for key in scope["request"]["quantity_keys"])
            for scope in output_scopes
        ),
    }
    if any(key.strip().lower().startswith("axes") for _scope, key in keys):
        return {**flags, "requested_stress": True, "requested_global_stress": True, "requested_shell_axes": True}
    return flags


def _load_free_case(project: Project) -> Optional[str]:
    """The case a load-free build names: ``"default"`` as always, or none when that name is a load series.

    A series definition is not a load case and is refused by the builder, but a
    modal solve and the model behind imported results do not use its loads.
    """

    case = project.load_cases.get("default")
    return None if case is not None and case.times is not None else "default"


def _execute_analysis_job(
    *,
    project: Project,
    solver_function,
    analysis_name: str,
    options: Dict[str, Any],
    progress,
    cancellation_token=None,
    requested_stress=False,
    requested_global_stress=False,
    requested_patch_stress=False,
    requested_shell_axes=False,
):
    """Build, preflight and solve one immutable JobManager request."""

    from ..solve.run import preflight
    from ..solve.static_options import allows_free_static

    resolved = dict(options)
    if resolved.get("inertia_relief", False) and analysis_name not in ("Linear static", "Batch linear static"):
        raise ValueError("inertia relief is only available for linear static analyses")
    allow_free_static = (
        analysis_name in ("Linear static", "Batch linear static")
        and allows_free_static(resolved.get("constraint_mode", "auto" if resolved.get("inertia_relief", False) else "transformation"),
            inertia_relief=resolved.get("inertia_relief", False),
            allow_unbalanced_free_free=resolved.get("allow_unbalanced_free_free", False))
    )
    built = resolved.pop("built", None)
    mesh = resolved.pop("mesh", None)
    if built is None:
        build_options: Dict[str, Any] = {}
        if analysis_name == "Batch linear static":
            # The batch builds each requested case itself, so there is no
            # single "default" case to resolve here.
            build_options["load_case"] = None
        elif "combination" in resolved:
            build_options["combination"] = resolved["combination"]
        elif "load_case" in resolved:
            build_options["load_case"] = resolved["load_case"]
        if analysis_name == "Modal":
            build_options.setdefault("load_case", _load_free_case(project))
            build_options.update(require_loads=False, require_supports=False)
        elif allow_free_static:
            build_options["require_supports"] = False
        elif analysis_name == "Impact" and resolved.get("load_case") is None:
            build_options.update(require_loads=False, require_supports=True)
        progress("building immutable model snapshot")
        built = build_fe_model(project, mesh, **build_options)

    kinematics = str(resolved.get("kinematics", "von_karman"))
    report = preflight(
        built,
        analysis_type=analysis_name,
        kinematics=kinematics,
        corotational_tangent=str(resolved.get("corotational_tangent", "auto")),
        constraint_mode=resolved.get("constraint_mode", "auto")
        if analysis_name in ("Linear static", "Batch linear static") else "auto",
        inertia_relief=resolved.get("inertia_relief", False),
    )
    if report.errors:
        details = _format_preflight_errors(report.errors)
        if (
            any(issue.code == "CONSTRAINT003" for issue in report.errors)
            and int(getattr(built.mesh, "automatic_shell_connections", 0)) > 0
        ):
            details += (
                "\n[AUTOMESH001] The submitted mesh contains cyclic automatic "
                "shell-interface ties. Regenerate the mesh with the current "
                "mesher before rerunning; the supports do not need to be changed."
            )
        raise ValueError(f"preflight blocked {analysis_name}:\n{details}")
    for issue in report.warnings:
        progress(f"warning [{issue.code}]: {issue.message}")
    progress("preflight passed")

    resolved["built"] = built
    resolved["progress"] = progress
    # New wrappers advertise this argument explicitly.  Older coordinated
    # packages remain usable; cancellation then stays in the visible
    # 'cancelling' state until their library call returns.
    import inspect

    if cancellation_token is not None and "cancellation_token" in inspect.signature(solver_function).parameters:
        resolved["cancellation_token"] = cancellation_token
    solution = solver_function(**resolved)
    axes = None
    if requested_shell_axes:
        # Started before the ordinary recoveries (owner decisions 2026-11-27
        # D2-1 (b) and 2026-11-28 route A): admission, digests and the
        # transported copy are taken on the pre-recovery model; the child jobs
        # (or, where they are unavailable, the serial step, done here) run
        # while the worker does the ordinary recoveries below.
        axes = _start_shell_axes_records(solution, progress, cancellation_token)
    try:
        _ordinary_recoveries(solution, progress, cancellation_token, requested_stress,
                             requested_global_stress, requested_patch_stress)
    except BaseException:
        if axes is not None:
            axes.abort()
        raise
    if axes is not None:
        axes.finish()
    return solution


def _ordinary_recoveries(solution, progress, cancellation_token, requested_stress,
                         requested_global_stress, requested_patch_stress):
    """The requested ordinary stress recoveries of a solved analysis job."""

    if requested_stress:
        from ..post.results import LinearBatchSolution, NonlinearSolution, TransientSolution
        recovery_solutions = (solution,)
        if isinstance(solution, TransientSolution):
            recovery_solutions = solution.elastic_stress_frames() if requested_global_stress or requested_patch_stress else ()
        elif isinstance(solution, LinearBatchSolution):
            recovery_solutions = solution.shapes
        elif isinstance(solution, NonlinearSolution) and solution.shapes:
            recovery_solutions = solution.shapes
        for case_solution in recovery_solutions:
            recovery = getattr(case_solution, "stresses", None)
            if isinstance(solution, TransientSolution):
                from functools import partial
                from ..post.fields import recover
                recovery = partial(recover, case_solution)
            if not callable(recovery):
                continue
            if cancellation_token is not None:
                cancellation_token.raise_if_cancelled("requested stress recovery")
            progress(f"recovering requested stresses: {case_solution.label}" if hasattr(case_solution,"label")
                     else "recovering requested stresses")
            if not isinstance(solution, TransientSolution):
                recovery()
            if cancellation_token is not None:
                cancellation_token.raise_if_cancelled("requested stress recovery")
            if requested_global_stress:
                progress("recovering requested global stresses")
                case_solution._requested_global_stress = recovery(return_global=True)
                if cancellation_token is not None:
                    cancellation_token.raise_if_cancelled("requested global stress recovery")
            if requested_patch_stress:
                from anyfesolver import PatchRecoveryConfig
                if cancellation_token is not None:
                    cancellation_token.raise_if_cancelled("requested patch stress recovery")
                progress("recovering requested patch stresses")
                case_solution._requested_patch_stress = recovery(patch_config=PatchRecoveryConfig())
                if cancellation_token is not None:
                    cancellation_token.raise_if_cancelled("requested patch stress recovery")


def _start_shell_axes_records(solution, progress, cancellation_token=None):
    """Start the shell result-axes station records of a linear static run (D2-1).

    Only on an ``axes_*`` request, in the analysis worker.  Linear static and
    batch linear static are the qualified analyses (the request gate refuses
    the others before submission); any other result type is refused here too,
    so an ungated caller cannot attach records built from the wrong model.
    Returns the running fan-out (``finish`` after the ordinary recoveries,
    ``abort`` on failure) or None when the records are already attached.
    """

    from ..post.results import LinearBatchSolution, LinearSolution
    from ..post.shell_axes_parallel import ShellAxesFanOut

    if type(solution) is LinearBatchSolution:
        cases = tuple(solution.shapes)
        analysis = "batch_linear_static"
        if not all(type(case) is LinearSolution for case in cases):
            raise ValueError("[AXES_ANALYSIS_NOT_QUALIFIED] a batch case is not a linear static solution")
        names = tuple(str(name) for name in solution.case_names)
        if len(names) != len(cases):
            raise ValueError("linear batch case names do not match its shapes")
    elif type(solution) is LinearSolution:
        cases = (solution,)
        analysis = "linear_static"
        names = None
    else:
        raise ValueError(f"[AXES_ANALYSIS_NOT_QUALIFIED] shell result axes are qualified for linear "
                         f"static analyses only, not {type(solution).__name__}")
    provenances = []
    for index, case_solution in enumerate(cases):
        label = str(getattr(case_solution, "label", "") or "")
        provenances.append({"analysis": analysis, "case_index": index, "case_label": label,
                            **({} if names is None else {"case_name": names[index]})})
    return ShellAxesFanOut.start(cases, provenances, progress, cancellation_token, owner=solution)


def _format_preflight_errors(errors) -> str:
    """Format repeated entity diagnostics compactly without losing IDs."""

    grouped: dict[tuple, list[int]] = {}
    for issue in errors:
        key = (
            str(issue.code),
            str(issue.message),
            str(issue.suggestion),
            str(issue.entity_type),
            issue.measured,
            issue.limit,
        )
        identifiers = grouped.setdefault(key, [])
        if issue.entity_id is not None:
            identifiers.append(int(issue.entity_id))

    lines = []
    for key, identifiers in grouped.items():
        code, message, suggestion, entity_type, _measured, _limit = key
        line = f"[{code}] {message}"
        if identifiers:
            unique = list(dict.fromkeys(identifiers))
            shown = ", ".join(str(value) for value in unique[:16])
            if len(unique) > 16:
                shown += f", +{len(unique) - 16} more"
            label = entity_type or "entity"
            line += f" Affected {label} ID(s): {shown}."
        if suggestion:
            line += f" Suggestion: {suggestion}"
        lines.append(line)
    return "\n".join(lines)
