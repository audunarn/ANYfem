"""The ``fem`` domain for an MCP host: operations as plain data.

The host reads :func:`provider` through the ``anyxmcp.providers`` entry point.
Everything numerical is imported when a session opens.
"""

from __future__ import annotations

from typing import Any, Mapping


def _schema(properties: Mapping[str, Any] | None = None, *required: str) -> dict[str, Any]:
    return {"type": "object", "additionalProperties": False, "properties": dict(properties or {}), "required": list(required)}


def _text(description: str, **more: Any) -> dict[str, Any]:
    return {"type": "string", "description": description, **more}


def _number(description: str, **more: Any) -> dict[str, Any]:
    return {"type": "number", "description": description, **more}


_LIMIT = {"type": "integer", "minimum": 1, "maximum": 500, "description": "Most items to return; default 50"}
_OFFSET = {"type": "integer", "minimum": 0, "description": "Items to skip; default 0"}
_VEC3 = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
_WAIT = _number("Seconds to wait for the job before returning; default 10", minimum=0, maximum=20)
_DISCARD = {"type": "boolean", "description": "True: lose unsaved changes. Ask the user first"}
_JOB = _text("Job ID; default the latest finished solve")
_SHAPE = {"type": "integer", "minimum": 0, "description": "Index of the mode, for modal and buckling; default 0. Other analyses have one state: nonlinear_static the last converged step"}
_REFS = {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 100, "description": "Entities, e.g. ['vertex:3','face:1']"}

ANALYSES = ("linear_static", "modal", "buckling", "nonlinear_static")
RECORDS = ("materials", "plate_sections", "beam_sections", "supports", "masses", "wet_surfaces", "connections", "load_cases", "loads",
           "combinations", "coordinate_systems", "refinements", "features", "groups", "assignments", "geometry_sets", "wind_turbine_loads", "mesh_size_properties", "imperfections")

GUIDE = """Shell and beam finite elements. SI units: m, N, Pa, kg, s, rad.
Order: new_project or open_project; run_commands (points, plates, material, sections, assignments, supports, loads); check_model; mesh; solve; result_*.
describe_commands gives command names, then exact arguments for the names you ask for.
One run_commands call takes many commands and is all-or-nothing and one undo step. Name a command to use '$name' as an argument of a later one; '$name.0' is an item of a list, '$name.id' or '$name.name' a field of a record. dry_run changes nothing.
Entities are 'vertex:5', 'edge:3', 'face:1'. Find them with list_entities and a box.
Pressure acts along the plate normal; check normals with list_entities before loading.
Plates and beams connect where they share lines and points. Every plate needs a section.
mesh and solve are jobs: they return after a short wait; then poll job. Any change makes results current=false; any change but of loads needs a new mesh. A partial solve stopped before the final load.
Pressure loads defined by Python code are never run: solve refuses the project.
Thickness, material, supports and loads must come from the user. Compare results with a hand calculation and a finer mesh before relying on them.
Nothing is on disk until save_project. Results and meshes are not saved with it."""

OPERATIONS = (
    {"name": "summary", "summary": "State of the open model: counts, bounds, mesh, jobs, unsaved changes", "effect": "read", "input_schema": _schema()},
    {"name": "new_project", "summary": "Start an empty model", "effect": "edit",
     "input_schema": _schema({"name": _text("Model name", minLength=1), "discard_changes": _DISCARD}, "name")},
    {"name": "open_project", "summary": "Open an .anyfem project file", "effect": "edit",
     "input_schema": _schema({"path": _text("Project file"), "discard_changes": _DISCARD}, "path")},
    {"name": "describe_commands", "summary": "Search model commands by name or purpose, or give the arguments of named ones", "effect": "read",
     "input_schema": _schema({"names": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 20,
                                        "description": "Command names for details; omit for summaries"},
                                "query": _text("Filter by words in the command name or summary", minLength=1, maxLength=160)})},
    {"name": "run_commands", "summary": "Run model commands as one all-or-nothing, undoable step", "effect": "edit",
     "input_schema": _schema({
         "commands": {"type": "array", "minItems": 1, "maxItems": 500, "description": "Commands in order",
                      "items": _schema({"command": _text("Command name, e.g. AddPlate"), "arguments": {"type": "object"},
                                        "name": _text("Label for '$name' references", pattern="^[A-Za-z_][A-Za-z0-9_]{0,63}$")}, "command")},
         "dry_run": {"type": "boolean", "description": "Try on a copy and report; default false"},
         "expected_revision": _text("The revision last returned; refuse if the model is at another one")}, "commands")},
    {"name": "undo", "summary": "Undo the last step", "effect": "edit", "input_schema": _schema()},
    {"name": "redo", "summary": "Redo the last undone step", "effect": "edit", "input_schema": _schema()},
    {"name": "list_entities", "summary": "List points, lines or plates with position, size, normal and section", "effect": "read",
     "input_schema": _schema({"kind": {"enum": ["vertex", "edge", "face"]},
                              "box_min": {**_VEC3, "description": "Only entities whose bounding box is inside this box: low corner, m"},
                              "box_max": {**_VEC3, "description": "High corner, m"},
                              "tolerance": _number("Added around the box, m; default 1e-6", minimum=0), "limit": _LIMIT, "offset": _OFFSET}, "kind")},
    {"name": "list_records", "summary": "List materials, sections, supports, loads, cases and other records", "effect": "read",
     "input_schema": _schema({"kind": {"enum": list(RECORDS)}, "limit": _LIMIT, "offset": _OFFSET}, "kind")},
    {"name": "check_model", "summary": "Check that the model is complete enough to solve", "effect": "read",
     "input_schema": _schema({"analysis": {"enum": list(ANALYSES)}}, "analysis")},
    {"name": "mesh", "summary": "Start meshing with a target element size; the project itself is not changed", "effect": "compute",
     "input_schema": _schema({"target_size": _number("Element size, m", exclusiveMinimum=0),
                              "strategy": _text("Mesh method; leave out for the project's method, normally automatic"), "wait_s": _WAIT}, "target_size")},
    {"name": "solve", "summary": "Start an analysis on the current mesh", "effect": "compute",
     "input_schema": _schema({"analysis": {"enum": list(ANALYSES)},
                              "load_case": _text("Load case; needed unless modal or a combination is given"), "combination": _text("Load combination"),
                              "num_modes": {"type": "integer", "minimum": 1, "maximum": 200, "description": "Modes; needed for modal and buckling"},
                              "num_steps": {"type": "integer", "minimum": 1, "maximum": 1000, "description": "Load steps; needed for nonlinear_static"},
                              "max_load_factor": _number("Final load factor; needed for nonlinear_static", exclusiveMinimum=0),
                              "inertia_relief": {"type": "boolean", "description": "linear_static of a free body; default false"}, "wait_s": _WAIT}, "analysis")},
    {"name": "job", "summary": "State of a mesh or solve job; can wait for it", "effect": "read",
     "input_schema": _schema({"job_id": _text("Job ID; default the latest job"), "wait_s": _WAIT})},
    {"name": "cancel_job", "summary": "Cancel a running job", "effect": "compute", "input_schema": _schema({"job_id": _text("Job ID")}, "job_id")},
    {"name": "result_summary", "summary": "Maximum displacement, and frequencies or load factors of a solve", "effect": "read",
     "input_schema": _schema({"job_id": _JOB, "limit": _LIMIT, "offset": _OFFSET})},
    {"name": "result_extremes", "summary": "Lowest and highest value of a displacement or stress field, and where", "effect": "read",
     "input_schema": _schema({"field": _text("magnitude, ux..rz, von_mises, top_xx, axial_stress, ...; a wrong name lists all"),
                              "refs": {**_REFS, "description": "Only on these entities; default the whole model"},
                              "reduction": {"enum": ["max_abs", "mean"], "description": "How one stress value per element is taken"},
                              "shape": _SHAPE, "job_id": _JOB}, "field", "reduction")},
    {"name": "result_at", "summary": "Displacements and stresses at points, lines or plates", "effect": "read",
     "input_schema": _schema({"refs": _REFS, "shape": _SHAPE, "job_id": _JOB}, "refs")},
    {"name": "save_project", "summary": "Save the model to an .anyfem file", "effect": "write",
     "input_schema": _schema({"path": _text("File ending in .anyfem"), "overwrite": {"type": "boolean", "description": "Replace an existing file"}}, "path")},
    {"name": "save_report", "summary": "Write a Markdown report of a solve", "effect": "write",
     "input_schema": _schema({"path": _text("File ending in .md"), "job_id": _JOB, "overwrite": {"type": "boolean", "description": "Replace an existing file"}}, "path")},
)


class FemProvider:
    contract = 1
    domain = "fem"
    summary = "Build, mesh and solve shell and beam finite element models, and read results"
    guide = GUIDE
    operations = OPERATIONS

    @property
    def version(self) -> str:
        from importlib.metadata import PackageNotFoundError, version

        try:
            return version("ANYfem")
        except PackageNotFoundError:
            return "source"

    def open(self, context: Mapping[str, Any]) -> Any:
        from .session import FemSession

        return FemSession(context)


def provider() -> FemProvider:
    return FemProvider()
