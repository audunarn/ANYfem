"""One headless ANYfem document with background mesh and solve jobs."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import islice
import json
from pathlib import Path
import time
from typing import Any, Callable, Iterable, Mapping, Sequence
from uuid import uuid4
import zlib

import numpy as np

from anygeometry import EntityRef

from .. import commands as command_types
from ..beam_end_gaps import beam_end_summary
from ..commands import Command, CompositeCommand
from ..document import DocumentSession
from ..model.project import Project
from .catalogue import COMMANDS, NOT_OFFERED, VIRTUAL, Spec, argument_conflict, type_text

_MAX_JOBS = 20
_KEPT_SOLUTIONS = 5
_FINAL = ("completed", "partial", "cancelled", "failed")
#: The host refuses a reply above 60000 bytes, and an edit cannot be read again.
_REPLY_BYTES = 40_000
_STORES = {"vertex": "vertices", "edge": "edges", "face": "faces"}
_VALUE_UNITS = {"modal": "Hz", "buckling": "load factor", "nonlinear_static": "load factor"}
_ROTATIONS = ("rx", "ry", "rz")
_REFUSALS = (ValueError, LookupError, ArithmeticError, PermissionError, NotImplementedError)


class FemRefusal(ValueError):
    """A typed refusal for the caller."""

    def __init__(self, code: str, message: str, *, path: str | None = None, **details: Any) -> None:
        super().__init__(message)
        self.code, self.path, self.details = code, path, details


def _bad(path: str, message: str) -> FemRefusal:
    return FemRefusal("BAD_ARGUMENTS", f"{path}: {message}", path=path)


# -- arguments ----------------------------------------------------------
def parse_ref(value: Any, path: str, kinds: Sequence[str] = tuple(_STORES)) -> EntityRef:
    if isinstance(value, str):
        kind, separator, number = value.partition(":")
        if separator and kind in kinds and number.isascii() and number.isdigit() and int(number) > 0:
            return EntityRef(kind, int(number))
    raise _bad(path, f"expected {' or '.join(repr(kind + ':N') for kind in kinds)}, got {value!r}")


def _number(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise _bad(path, f"expected a finite number, got {value!r}")
    return float(value)


def _integer(value: Any, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise _bad(path, f"expected an integer, got {value!r}")
    return value


def _string(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _bad(path, f"expected text, got {value!r}")
    return value


def _global(value: Any, path: str) -> str:
    if value != "global":
        raise _bad(path, f"only 'global' is possible here, got {value!r}")
    return value


def _boolean(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise _bad(path, f"expected true or false, got {value!r}")
    return value


def _items(value: Any, path: str, convert: Callable[[Any, str], Any]) -> list[Any]:
    if not isinstance(value, (list, tuple)) or not value:
        raise _bad(path, f"expected a non-empty list, got {value!r}")
    return [convert(item, f"{path}[{index}]") for index, item in enumerate(value)]


def _vec3(value: Any, path: str) -> tuple[float, ...]:
    made = _items(value, path, _number)
    if len(made) != 3:
        raise _bad(path, "expected three numbers [x,y,z]")
    return tuple(made)


def _map(value: Any, path: str) -> dict[str, float]:
    if not isinstance(value, Mapping) or not value:
        raise _bad(path, f"expected a non-empty object of numbers, got {value!r}")
    return {_string(key, path): _number(item, f"{path}.{key}") for key, item in value.items()}


def _sketch(value: Any, path: str):
    from anygeometry import SketchDefinition

    if not isinstance(value, Mapping) or set(value) - {"points", "closed", "extrusion"}:
        raise _bad(path, "expected a sketch with points and optional closed and extrusion")

    def pair(item, where):
        xy = _items(item, where, _number)
        if len(xy) != 2:
            raise _bad(where, "expected [x,y]")
        return tuple(xy)

    points = _items(value.get("points"), f"{path}.points", pair)
    closed = _boolean(value.get("closed", True), f"{path}.closed")
    if closed and len(points) > 1 and points[0] == points[-1]:
        raise _bad(path, "omit the repeated closing point")
    named = {f"p{i}": xy for i, xy in enumerate(points)}
    return SketchDefinition(points=named, path=tuple(named), closed=closed,
                            extrusion=_number(value.get("extrusion", 0), f"{path}.extrusion"))


def _profile(value: Any, path: str):
    from ..model.units import unit_profile

    return unit_profile(_string(value, path))


_CONVERT: dict[str, Callable[[Any, str], Any]] = {
    "number": _number, "integer": _integer, "string": _string, "global": _global, "boolean": _boolean, "vec3": _vec3, "map": _map,
    "numbers": lambda value, path: _items(value, path, _number),
    "integers": lambda value, path: _items(value, path, _integer),
    "strings": lambda value, path: _items(value, path, _string),
    "ref": parse_ref, "sketch": _sketch, "unit_profile": _profile,
    "members": lambda value, path: [] if value == [] else _items(value, path, parse_ref),
    "refs": lambda value, path: _items(value, path, parse_ref),
}
for _kind, _store in _STORES.items():
    _CONVERT[_kind] = lambda value, path, kind=_kind: parse_ref(value, path, (kind,)).id
    _CONVERT[_store] = lambda value, path, kind=_kind: _items(
        value, path, lambda item, where: parse_ref(item, where, (kind,)).id)


def _follow(value: Any, results: Mapping[str, Any], path: str) -> Any:
    """Replace ``$name``, ``$name.0`` and ``$name.id`` by the result of an earlier command."""

    if isinstance(value, str) and value.startswith("$"):
        name, *steps = value[1:].split(".")
        if name not in results:
            raise _bad(path, f"{value!r} does not name an earlier command of this call")
        made = results[name]
        for step in steps:
            if isinstance(made, dict) and step in made:
                made = made[step]
            elif isinstance(made, list) and step.isdigit() and int(step) < len(made):
                made = made[int(step)]
            else:
                raise _bad(path, f"{value!r}: no {step!r} in {str(made)[:300]}")
        return made
    if isinstance(value, list):
        flat: list[Any] = []
        for index, item in enumerate(value):
            made = _follow(item, results, f"{path}[{index}]")
            # "$strips.0" may stand for several entities inside a list.
            flat.extend(made) if isinstance(made, list) and isinstance(item, str) else flat.append(made)
        return flat
    if isinstance(value, dict):
        return {key: _follow(item, results, f"{path}.{key}") for key, item in value.items()}
    return value


def _geometry_set(project: Project, name: str, references: Sequence[EntityRef]) -> Command:
    from ..model.regions import ManualRegion, Region

    name = name.strip()
    if any(region.name == name for region in project.regions):
        raise ValueError(f"a set or region named {name!r} already exists")
    geometry = project.geometry
    refs = dict.fromkeys(geometry.entity_ref(ref.kind, ref.id) for ref in references)
    kinds = {ref.kind for ref in refs}
    anchors = tuple(command_types._feature_anchor(geometry, ref) for ref in refs)
    region = Region(name, "geometry", next(iter(kinds)) if len(kinds) == 1 else "mixed", ManualRegion(anchors))
    return command_types.AddRegion(region)


def _mesh_size(name: str, size: float, radius: float = 0.0, growth: float = 1.5, property_id: str | None = None) -> Command:
    from ..mesh_sizes import MeshSizeProperty

    identity = {} if property_id is None else {"id": property_id}
    return command_types.SetMeshSizeProperty(MeshSizeProperty(name, size, radius, growth, **identity))


def _constructor(name: str) -> Callable[..., Command | Sequence[Command]]:
    """The command class, or a small adapter where it takes a record object."""

    def steel(**given: Any) -> Command:
        from ..model.materials import steel as make

        return command_types.AddMaterial(make(given.pop("grade"), given.pop("thickness"), **given))

    def material(**given: Any) -> Command:
        from ..model.materials import Material

        return command_types.AddMaterial(Material(**given))

    def plate_section(**given: Any) -> Command:
        from ..model.sections import PlateSection

        return command_types.AddPlateSection(PlateSection(**given))

    def beam_section(**given: Any) -> Command:
        from ..model.sections import BeamSection

        return command_types.AddBeamSection(BeamSection(**given))

    def support(ref: EntityRef, constraints: Mapping[str, float], name: str | None = None, **given: Any) -> Command:
        from ..model.attributes import Support

        return command_types.AddSupport(Support(name=name or f"support_{ref}", ref=ref, constraints=constraints, **given))

    def coordinate_system(**given: Any) -> Command:
        from ..model.coordinates import CoordinateSystem

        return command_types.AddCoordinateSystem(CoordinateSystem(**given))

    def imperfection(**given: Any) -> Command:
        from ..model.imperfections import Imperfection

        item = Imperfection(**given)
        if item.resolved_kind == "member_bow" and {"axes", "waves"} & given.keys():
            raise ValueError("axes and waves apply only to a plate mode")
        return command_types.AddImperfection(item)

    def refinement(**given: Any) -> Command:
        from ..mesh.refinement import Refinement

        return command_types.AddRefinement(Refinement(**given))

    return {"AddImperfection": imperfection, "SetMeshSizeProperty": _mesh_size,
            "AddSteel": steel, "AddMaterial": material, "AddPlateSection": plate_section, "AddBeamSection": beam_section,
            "AddSupport": support, "AddCoordinateSystem": coordinate_system,
            "AddRefinement": refinement}.get(name) or getattr(command_types, name)


def _record_type(name: str) -> Any:
    """What declares the defaults of a command's fields."""

    from ..mesh.refinement import Refinement
    from ..model.attributes import Support
    from ..model.coordinates import CoordinateSystem
    from ..model.materials import Material, steel
    from ..model.sections import BeamSection, PlateSection

    if name == "AddImperfection":
        from ..model.imperfections import Imperfection

        return Imperfection
    if name == "SetMeshSizeProperty":
        return _mesh_size
    if name == "AddRegion":
        from functools import partial

        return partial(_geometry_set, None)
    return {"AddSteel": steel, "AddMaterial": Material, "AddPlateSection": PlateSection, "AddBeamSection": BeamSection,
            "AddSupport": Support, "AddCoordinateSystem": CoordinateSystem, "AddRefinement": Refinement}.get(name) or getattr(command_types, name)


def describe_command(name: str) -> dict[str, Any]:
    import inspect

    spec = COMMANDS[name]
    parameters = inspect.signature(_record_type(name)).parameters
    required, optional = {}, {}
    for key, (kind, text) in spec.fields.items():
        line = f"{type_text(kind)}; {text}"
        if key.endswith("?"):
            default = parameters[key[:-1]].default if key[:-1] in parameters else None
            if isinstance(default, (str, int, float, tuple)) and default != ():
                line += f"; default {list(default) if isinstance(default, tuple) else default}"
            optional[key[:-1]] = line
        else:
            required[key] = line
    made: dict[str, Any] = {"summary": spec.summary, "arguments": required}
    if optional:
        made["optional"] = optional
    if spec.returns != "none":
        made["returns"] = spec.returns
    return made


# -- results of commands ------------------------------------------------
def _plain(value: Any, returns: str) -> Any:
    if returns == "none" or value is None:
        return None
    if returns in _STORES or returns in ("sheet", "member"):
        return f"{returns}:{int(value)}"
    singular = {store: kind for kind, store in _STORES.items()}
    if returns in singular:
        return [f"{singular[returns]}:{int(item)}" for item in value]
    if "+" in returns:
        return [_plain(item, part) for item, part in zip(value, returns.split("+"), strict=True)]
    if returns == "feature":
        return {"feature_id": int(getattr(value, "feature_id", value))}
    if returns == "refs":
        if isinstance(value, EntityRef):
            return [str(f"{value.kind}:{value.id}")]
        instances = getattr(value, "instances", None) or (value,)
        found: list[str] = []
        for instance in instances:
            entities: Iterable[EntityRef] = instance.outputs.values() if hasattr(instance, "outputs") else (
                (instance,) if isinstance(instance, EntityRef) else instance)
            found.extend(f"{item.kind}:{item.id}" for item in entities)
        return list(dict.fromkeys(found))
    if returns == "records":
        return [_plain(item, "record") for item in value]
    made = {key: getattr(value, key) for key in ("id", "name") if isinstance(getattr(value, key, None), str)}
    return made or None


def _packed(project: Project) -> bytes:
    from ..io.project_file import project_to_dict

    return zlib.compress(json.dumps(project_to_dict(project), allow_nan=False).encode("utf-8"), 1)


def _restore(project: Project, packed: bytes) -> None:
    """Put a saved state into the same project object, as a refused transaction does."""

    from ..io.project_file import project_from_dict

    restored = project_from_dict(json.loads(zlib.decompress(packed)))
    # What belongs to the file and its mesh numbers is not part of an edit.
    kept = {key: value for key, value in vars(project).items() if key in ("mesh_numbering", "_mesh_file_base", "_wave_source_recovery_error")}
    vars(project).clear()
    vars(project).update({**vars(restored), **kept})


def _broken(text: str) -> FemRefusal:
    return FemRefusal("BROKEN_REFERENCE", f"these commands would leave a record that names something missing: {_cut(text)}"
                      ". Correct, change or remove it in the same run_commands call", model_changed=False)


def _settle_references(project: Project, *, finished: bool) -> None:
    """Leave the records as ANYfem's reader would, by the reader's own rule.

    A geometry command can leave a record on a plate or line that it replaced,
    or without its region, until the project is read from a file.  What is
    saved, solved and put back by an undo is always the project as read.
    Until a batch is ``finished``, a later command may still mend a record.
    """

    from ..io.project_file import ProjectFileError, _existing_ref, _ref

    if project.mesh_only:
        return
    known = {kind: getattr(project.geometry, store) for kind, store in _STORES.items()}

    def settle(items: list[Any], what: str, *, scoped: bool = True) -> None:
        for index, item in enumerate(items):
            ref, region = item.ref, getattr(item, "region", None)
            if not isinstance(ref, EntityRef) or (ref.id in known[ref.kind] and (region is not None or not scoped)):
                continue
            if not scoped:
                project.adopt_geometry_attachment_regions()  # as the writer does
            elif region is None and len(project.geometry.resolve_ref(ref)) > 1:
                region = project.singleton_region(ref)  # before a part replaces it: it holds them all
            try:
                ref = _existing_ref(project, _ref(ref), what, region=None if region is None else region.id, raw_attachment=not scoped)
            except ProjectFileError:
                if not finished:
                    continue
                text = f"{what} {getattr(item, 'name', '')!r}" if getattr(item, "name", "") else what
                raise _broken(f"{text} names {ref.kind}:{ref.id}, which does not exist") from None
            items[index] = replace(item, ref=ref, **({"region": region or project.singleton_region(ref)} if scoped and getattr(item, "region", None) is None else {}))

    for store in ("supports", "masses", "wet_surfaces", "connections"):
        settle(getattr(project, store), "mass" if store == "masses" else store[:-1].replace("_", " "))
    for case in project.load_cases.values():
        for store in ("point_loads", "pressures", "line_loads", "surface_tractions"):
            settle(getattr(case, store), f"{store[:-1].replace('_', ' ')} in load case {case.name!r}")
    for store in ("imperfections", "refinements"):
        settle(getattr(project, store), store[:-1], scoped=False)


def _settle_order(project: Project) -> None:
    """The order the reader gives, so that an undo or a refused batch does not reorder lists."""

    def by_name(item: Any) -> Any:
        return item.name

    keys = {**dict.fromkeys(("materials", "plate_sections", "beam_sections", "combinations"), by_name),
            "coordinate_systems": lambda system: system.id,
            "load_cases": lambda case: (case.parent is not None, case.parent or case.name, case.step or 0)}
    for store, key in keys.items():
        setattr(project, store, {name: item for name, item in sorted(getattr(project, store).items(), key=lambda pair: key(pair[1]))})


def _feature_states(project: Project) -> dict[int, tuple[str, str | None]]:
    return {item.feature_id: (item.state, item.diagnostic) for item in project.geometry.features.records}


def _restore_feature_states(project: Project, states: Mapping[int, tuple[str, str | None]]) -> None:
    """A reading calls ANYfem's own feature kinds frozen, though ANYfem can still run them; keep what was said before."""

    history = project.geometry.features
    for feature_id, (state, diagnostic) in states.items():
        record = history._get_record(feature_id)  # noqa: SLF001 - the public ones are copies
        if record.state == "frozen" and state == "ok":
            record.state, record.diagnostic = state, diagnostic


def _broken_references(project: Project) -> list[str]:
    """Records that name another record which does not exist, for every field of the model that names one.

    Records on geometry are looked after by ``_settle_references``.
    """

    found = []

    def check(owner: str, what: str, wanted: Iterable[str], known: Iterable[str]) -> None:
        if missing := sorted(set(wanted).difference(known)):
            found.append(f"{owner} names the missing {what} {', '.join(map(repr, missing))}")

    surfaces, connections = {item.id for item in project.wet_surfaces}, {item.id for item in project.connections}
    systems = project.coordinate_systems
    for item in project.combinations.values():
        check(f"combination {item.name!r}", "load case", item.factors, project.load_cases)
    for support in project.supports:
        check(f"support {support.name!r}", "coordinate system", (support.coordinate_system_id,), systems)
    for case in project.load_cases.values():
        for kind, load in _loads_of(case):
            label = getattr(load, "name", None) or getattr(load, "ref", None) or load.id  # some have no ref, and a name may be empty
            owner = f"{kind.replace('_', ' ')} {str(label)!r} in load case {case.name!r}"
            check(owner, "coordinate system", (getattr(load, "coordinate_system_id", "global"),), systems)
            if kind == "wet_pressure":
                check(owner, "wet surface", load.surfaces, surfaces)
            elif kind == "connection":
                check(owner, "connection", (load.connection,), connections)
        if case.gravity is not None:
            check(f"the acceleration of load case {case.name!r}", "coordinate system", (case.gravity_coordinate_system_id,), systems)
        if case.parent is not None:
            check(f"load case {case.name!r}", "load series", (case.parent,), project.load_cases)
    sections = {"plate": project.plate_sections, "beam": project.beam_sections}
    for kind, known in sections.items():
        for section in known.values():
            check(f"{kind} section {section.name!r}", "material", (section.material,), project.materials)
    for kind, used in (("plate", project.face_sections), ("beam", project.edge_sections)):
        for entity, name in used.items():
            if name not in sections[kind]:
                check(f"{'face' if kind == 'plate' else 'edge'}:{entity}", "section", (name,), ())
    for item in project.section_assignments.values():
        check(f"assignment {item.name!r}", "section", (item.section_id,), {section.id for section in sections[item.kind].values()})
    for item in project.analyses.values():
        owner = f"analysis {item.name!r} (saved analyses are changed in ANYfem's window only)"
        if item.target_kind in ("load_case", "combination"):
            wanted = (item.target_id,)
        else:  # a batch names its cases in the settings, or takes them all
            wanted = map(str, item.settings.get("load_cases") or ()) if item.target_kind == "load_cases" else ()
        targets = project.combinations if item.target_kind == "combination" else project.load_cases
        check(owner, "combination" if item.target_kind == "combination" else "load case", wanted,
              {*targets, *(target.id for target in targets.values())})
        check(owner, "output request", item.output_request_ids, project.output_requests)
    return found


class _Batch(CompositeCommand):
    """Commands made one by one, so that a later one can use an earlier result.

    A refused batch is put back by the transaction of the document around it.

    Undo and redo put back the whole saved project.  The commands' own undo can
    leave load cases, regions or members behind that they made on first use,
    and fails on loads once a refused batch has rebuilt the project.
    """

    def __init__(self, entries: Sequence[tuple[str, Callable[[Project], list[Command]], Callable[[list[Any]], None]]], label: str) -> None:
        super().__init__((), label=label)
        self._entries = tuple(entries)
        self._before = self._after = b""
        self._states_before: dict[int, tuple[str, str | None]] = {}
        self._states_after: dict[int, tuple[str, str | None]] = {}

    def undo(self, project: Project) -> None:
        after, states = _packed(project), _feature_states(project)
        _restore(project, self._before)
        _restore_feature_states(project, self._states_before)
        self._after, self._states_after = after, states

    def redo(self, project: Project) -> list[Any]:
        _restore(project, self._after)
        _restore_feature_states(project, self._states_after)
        return []

    def do(self, project: Project) -> list[Any]:
        self._before, self._states_before = _packed(project), _feature_states(project)
        already_broken = _broken_references(project)
        results: list[Any] = []
        for path, build, publish in self._entries:
            made: list[Any] = []
            try:
                for command in build(project):
                    revision = project.geometry.revision
                    made.append(command.do(project))
                    if project.geometry.revision != revision:
                        _settle_references(project, finished=False)
                publish(made)
            except FemRefusal:
                raise
            except Exception as error:
                code = "COMMAND_REFUSED" if isinstance(error, _REFUSALS) else "COMMAND_FAILED"
                raise FemRefusal(code, f"{path}: {type(error).__name__}: {error}", path=path, model_changed=False) from error
            results.append(made)
        _settle_references(project, finished=True)
        if broken := [text for text in _broken_references(project) if text not in already_broken]:
            raise _broken("; ".join(broken))
        _settle_order(project)
        self._entries = ()
        return results


def _ranges(ids: Iterable[int]) -> str:
    """``1-4,7``: short even for thousands of entities."""

    made: list[list[int]] = []
    for item in sorted(ids):
        if made and item == made[-1][1] + 1:
            made[-1][1] = item
        else:
            made.append([item, item])
    return ",".join(str(low) if low == high else f"{low}-{high}" for low, high in made)


def _size(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False).encode("utf-8"))


def _cut(text: str, length: int = 2000) -> str:
    return text if len(text) <= length else f"{text[:length]}... ({len(text) - length} more characters)"


def _short(value: Any) -> Any:
    """One command result in about 1000 bytes: ends of a list, starts of texts."""

    if _size(value) <= 1000:
        return value
    if isinstance(value, dict):
        return {key: _cut(item, 80) if isinstance(item, str) else _short(item) for key, item in value.items()}
    if isinstance(value, list):
        ends = [item if _size(item) <= 60 else _cut(str(item), 60) for item in (*value[:3], *value[-3:])]
        return {"total": len(value), "first": ends[:3], "last": ends[3:]}
    return _cut(str(value), 200)


def _bounded_results(results: list[Any]) -> dict[str, Any]:
    """All results, or the first and last of them when there are too many bytes."""

    if _size(results) <= _REPLY_BYTES:
        return {"results": results}
    short = [_short(item) for item in results]
    if _size(short) <= _REPLY_BYTES:
        return {"results": short, "results_note": "Long results are shortened"}
    budget = _REPLY_BYTES // 2
    first: list[Any] = []
    last: list[Any] = []
    for front, back in zip(short, reversed(short)):
        budget -= max(_size(front), _size(back)) + 2
        if budget < 0:
            break
        first.append(front)
        last.insert(0, back)
    count = len(first)
    return {"results": first, "results_last": last, "results_total": len(results),
            "results_note": f"All commands were done. Results {count} to {len(results) - count - 1} are left out; use list_records and list_entities"}


def _floats(values: Iterable[Any]) -> list[float]:
    return [float(value) for value in values]


def _page(items: Sequence[Any], limit: int, offset: int, make: Callable[[Any], Any]) -> dict[str, Any]:
    return {"total": len(items), "offset": offset, "items": [make(item) for item in items[offset:offset + limit]]}


def _simple(value: Any, depth: int = 0) -> Any:
    """A record as plain data; unknown objects are named, not dumped."""

    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, EntityRef):
        return f"{value.kind}:{value.id}"
    if isinstance(value, np.ndarray):
        return _simple(value.tolist(), depth)
    if depth < 4 and isinstance(value, Mapping):
        return {str(key): _simple(item, depth + 1) for key, item in value.items()}
    if depth < 4 and isinstance(value, (list, tuple, set, frozenset)):
        return [_simple(item, depth + 1) for item in value]
    from enum import Enum

    return _simple(value.value, depth) if isinstance(value, Enum) else f"<{type(value).__name__}>"


def _fields(value: Any, *names: str) -> dict[str, Any]:
    made = {name: _simple(getattr(value, name)) for name in names if hasattr(value, name)}
    return {name: item for name, item in made.items() if item not in (None, [], {})}


@dataclass
class _Job:
    id: str
    kind: str
    fingerprint: str
    settings: dict[str, Any]
    started: float = field(default_factory=time.monotonic)
    status: str = "running"
    message: str = ""
    seconds: float | None = None
    outcome: Any = None
    mesh_hash: str = ""
    #: Size and quality of a mesh, kept when the mesh itself is released.
    facts: dict[str, Any] = field(default_factory=dict)
    #: How far a nonlinear solve that stopped early came.
    reached: float | None = None


class FemSession:
    """The state behind the ``fem`` operations.  Used by one caller at a time."""

    def __init__(self, context: Mapping[str, Any], *, executor: str = "process") -> None:
        self._read, self._write = context["resolve_read"], context["resolve_write"]
        self._executor = executor
        self._meshing: Any = None
        self._solving: Any = None
        self._opened = 0
        self._install(Project(name="model"))

    def _install(self, project: Project, path: Path | None = None) -> None:
        self._stop()
        self.document = DocumentSession(project, path=path)
        self._opened += 1
        self._jobs: dict[str, _Job] = {}
        self._mesh: _Job | None = None
        self._unloaded = ("", "")

    def _stop(self) -> None:
        for manager in (self._meshing, self._solving):
            if manager is not None:
                manager.shutdown()
        self._meshing = self._solving = None

    def close(self) -> None:
        self._stop()

    def call(self, name: str, arguments: Mapping[str, Any]) -> Any:
        from .provider import OPERATIONS

        if name not in {item["name"] for item in OPERATIONS}:
            raise FemRefusal("UNKNOWN_OPERATION", f"no operation {name!r}")
        self._poll()
        return getattr(self, "_do_" + name)(**arguments)

    @property
    def project(self) -> Project:
        return self.document.project

    # -- document -------------------------------------------------------
    def _counts(self) -> dict[str, int]:
        return {store: len(getattr(self.project.geometry, store)) for store in _STORES.values()}

    def _state(self) -> dict[str, Any]:
        return {"revision": self._revision(), "unsaved_changes": self._unsaved()}

    def _revision(self) -> str:
        """Differs between the projects of a session; each restarts its own sequence."""

        return f"{self._opened}:{self.document.revision.sequence}"

    def _unsaved(self) -> bool:
        return self.document.revision.document_hash != self.document.saved_document_hash

    def _do_summary(self) -> dict[str, Any]:
        project, geometry = self.project, self.project.geometry
        made: dict[str, Any] = {"name": project.name, "path": str(self.document.path) if self.document.path else None, **self._state(), **self._counts()}
        made["unit_profile"] = project.units.name
        if geometry.vertices:
            bounds = _floats(geometry.bounds())
            made["bounds_m"] = {"min": bounds[:3], "max": bounds[3:]}
        for name in ("materials", "plate_sections", "beam_sections", "load_cases", "combinations"):
            names, room = [], 5000
            for item in islice(getattr(project, name), 50):
                room -= _size(item) + 1
                if room < 0:
                    break
                names.append(item)
            made[name] = names
            if len(names) < len(getattr(project, name)):
                made[f"{name}_total"] = len(getattr(project, name))
        made |= {"supports": len(project.supports), "plates_without_section": len(set(geometry.faces) - set(project.face_sections)),
                 "element_order": project.element_order, "read_only": project.read_only_reason, "mesh": self._mesh_state(),
                 "jobs": [self._job_state(job, short=True) for job in self._jobs.values()]}
        return made

    def _may_discard(self, discard: bool) -> None:
        if self._unsaved() and not discard:
            raise FemRefusal("UNSAVED_CHANGES", "the open model has unsaved changes; save it, or ask the user and set discard_changes")

    def _do_new_project(self, name: str, discard_changes: bool = False) -> dict[str, Any]:
        self._may_discard(discard_changes)
        self._install(Project(name=name))
        return {"name": name, **self._state()}

    def _do_open_project(self, path: str, discard_changes: bool = False) -> dict[str, Any]:
        self._may_discard(discard_changes)
        from ..io import load_project

        source = self._read(path)
        self._check_companions(source)
        self._install(load_project(source), source)
        return self._do_summary()

    def _check_companions(self, project_file: Path, *, writing: bool = False) -> None:
        """Apply the folder limits to the files ANYfem uses beside a project file."""

        from ..io.artifacts import ArtifactStore

        def journal(path: Path) -> Path:
            return ArtifactStore(path).root / "mesh-numbering.json"

        checks: list[tuple[Path, Callable[[str], Any]]] = [(journal(project_file), self._read)]
        if writing:
            checks += [(project_file.with_name(project_file.name + end), lambda path: self._write(path, True)) for end in (".lock", ".bak")]
            origin = getattr(self.project, "_mesh_file_base", None)
            if origin is not None:
                checks.append((journal(origin[0]), self._read))
        else:
            checks.append((project_file.with_name("prepared-source.npz"), self._read))
        for companion, resolve in checks:
            try:
                resolve(str(companion))
            except Exception as error:
                code = getattr(error, "code", None)
                if isinstance(error, FileNotFoundError) or code == "NOT_FOUND":
                    continue
                raise FemRefusal(code if isinstance(code, str) else "BAD_PATH", f"{companion.name}, which belongs to the project: {error}") from error

    def _do_save_project(self, path: str, overwrite: bool = False) -> dict[str, Any]:
        from ..io import save_project
        from ..io.recovery import ProjectLock

        if not path.lower().endswith(".anyfem"):
            raise FemRefusal("BAD_PATH", "the file name must end in .anyfem")
        allowed = self._write(path, overwrite)
        # The file ANYfem really writes: behind an alias it can get another ending.
        lock = ProjectLock(allowed)
        destination = lock.project_path
        if destination != allowed:
            self._write(str(destination), overwrite)
        self._check_companions(destination, writing=True)
        if not lock.acquire().acquired:
            raise FemRefusal("LOCKED", "the project file is open in ANYfem or has a leftover lock; save under another name")
        try:
            saved = save_project(self.project, destination)
        finally:
            lock.release()
        self.document.mark_saved(saved)
        return {"saved": str(saved), **self._state()}

    # -- commands -------------------------------------------------------
    def _do_describe_commands(self, names: Sequence[str] | None = None, query: str = "") -> dict[str, Any]:
        from .catalogue import matches_command

        result = {}
        for name in COMMANDS if names is None else names:
            spec = self._spec(name, "names")
            if matches_command(name, spec.summary, query):
                result[name] = spec.summary if names is None else describe_command(name)
        return result

    @staticmethod
    def _spec(name: str, path: str) -> Spec:
        if name in COMMANDS:
            return COMMANDS[name]
        from difflib import get_close_matches

        reason = NOT_OFFERED.get(name)
        raise FemRefusal("UNKNOWN_COMMAND", f"{path}: no command {name!r}" + (f" here: {reason}" if reason else ""), path=path,
                         similar=get_close_matches(name, COMMANDS, n=5, cutoff=0.5))

    def _entry(self, index: int, raw: Mapping[str, Any], results: dict[str, Any], output: list[Any]):
        name, path = raw["command"], f"commands[{index}]"
        spec = self._spec(name, path)
        given = raw.get("arguments", {})
        known = {key.rstrip("?"): (key.endswith("?"), *value) for key, value in spec.fields.items()}
        unknown = sorted(set(given) - set(known))
        missing = sorted(key for key, (optional, *_rest) in known.items() if not optional and key not in given)
        if unknown or missing:
            raise FemRefusal("BAD_ARGUMENTS", f"{path} {name}: " + "; ".join(
                text for text in (unknown and f"unknown {unknown}", missing and f"missing {missing}") if text), path=path,
                arguments=describe_command(name))
        problem = argument_conflict(name, given)
        if problem:
            raise _bad(path, f"{name}: {problem}")
        label = f"{path} {name}"

        def build(project: Project) -> list[Command]:
            values, several = {}, None
            for key, value in given.items():
                _optional, kind, _text = known[key]
                where = f"{path}.{key}"
                value = _follow(value, results, where)
                if kind.startswith("each:"):
                    several = key
                    convert = _CONVERT[kind[5:]]
                    values[key] = _items(value if isinstance(value, list) else [value], where, convert)
                elif kind == "path":
                    values[key] = str(self._read(_string(value, where)))
                else:
                    values[key] = _CONVERT[kind](value, where)
                if key in ("case", "template"):
                    case = project.load_cases.get(values[key])
                    if case is not None and case.parent is not None:
                        raise _bad(where, f"{case.name!r} is a derived step of the load series {case.parent!r}; use {case.parent!r}, which holds the loads")
            if name == "AddRegion":
                return [_geometry_set(project, **values)]
            if name == "EditGeometrySet":
                from ..presentation.sets import is_geometry_set

                if not is_geometry_set(project.regions[values["region_id"]]):
                    raise _bad(path, "only visible manual geometry sets can be edited")
            if name == "SetMeshSizeProperty" and "property_id" in values and values["property_id"] not in project.mesh_size_properties:
                raise _bad(path, "unknown mesh size property ID")
            make = _constructor(name)
            made = [make(**values)] if several is None else [make(**{**values, several: item}) for item in values[several]]
            store = {"AddPlateSection": project.plate_sections, "AddBeamSection": project.beam_sections}.get(name, {})
            if (old := store.get(values.get("name"))) is not None:
                # A new definition of a section keeps the ID by which its plates or beams know it.
                made[0].section = replace(made[0].section, id=old.id)
            return made

        many = any(kind.startswith("each:") for _optional, kind, _text in known.values())

        def publish(made: list[Any]) -> None:
            plain = [_plain(item, spec.returns) for item in made]
            value = plain if many and len(plain) > 1 else plain[0]
            if "name" in raw:
                results[raw["name"]] = value
            output.append(value)

        return label, build, publish

    def _do_run_commands(self, commands: Sequence[Mapping[str, Any]], dry_run: bool = False, expected_revision: str | None = None) -> dict[str, Any]:
        from anygeometry.errors import GeometryError

        from ..io.project_file import ProjectFileError

        document = self.document
        if expected_revision is not None and expected_revision != self._revision():
            raise FemRefusal("STALE_REVISION", f"the model is at revision {self._revision()}", revision=self._revision())
        names = [raw["name"] for raw in commands if "name" in raw]
        if len(names) != len(set(names)):
            raise FemRefusal("BAD_ARGUMENTS", "two commands have the same name")
        reason = document.project.geometry_editing_disabled_reason
        geometric = (command_types.GeometryCommand, command_types.FeatureCommand, command_types.MovePoint, command_types.DeleteEntity)
        output: list[Any] = []
        results: dict[str, Any] = {}
        entries = [self._entry(index, raw, results, output) for index, raw in enumerate(commands)]
        # The command stack checks this on finished commands; these are made later.
        if reason and any(issubclass(getattr(command_types, VIRTUAL.get(raw["command"], raw["command"])), geometric) for raw in commands):
            raise FemRefusal("GEOMETRY_LOCKED", str(reason))
        if dry_run:
            document = DocumentSession(document.snapshot().thaw())
        before = {store: set(getattr(document.project.geometry, store)) for store in _STORES.values()}
        try:
            document.execute(_Batch(entries, f"{len(commands)} commands" if len(commands) > 1 else commands[0]["command"]))
        except (GeometryError, ProjectFileError) as error:  # from writing the changed project, which every edit ends with
            raise FemRefusal("COMMAND_REFUSED", f"the changed model could not be saved: {error}", model_changed=False) from error
        made: dict[str, Any] = _bounded_results(output)
        for text, difference in (("created", lambda old, new: new - old), ("removed", lambda old, new: old - new)):
            changes = {store: _cut(_ranges(ids)) for store, old in before.items() if (ids := difference(old, set(getattr(document.project.geometry, store))))}
            if changes:
                made[text] = changes
        return {**made, "dry_run": True} if dry_run else {**made, **self._state()}

    def _do_undo(self) -> dict[str, Any]:
        return {"undone": self.document.undo(), **self._state(), **self._counts()}

    def _do_redo(self) -> dict[str, Any]:
        return {"redone": self.document.redo(), **self._state(), **self._counts()}

    # -- reading the model ----------------------------------------------
    def _check(self, ref: EntityRef, path: str = "refs") -> EntityRef:
        if ref.id not in getattr(self.project.geometry, _STORES[ref.kind]):
            raise FemRefusal("UNKNOWN_ENTITY", f"{path}: {ref.kind}:{ref.id} does not exist", path=path)
        return ref

    def _do_list_entities(self, kind: str, box_min: Sequence[float] | None = None, box_max: Sequence[float] | None = None,
                          tolerance: float = 1e-6, limit: int = 50, offset: int = 0) -> dict[str, Any]:
        geometry, project = self.project.geometry, self.project
        ids = sorted(getattr(geometry, _STORES[kind]))
        if (box_min is None) != (box_max is None):
            raise FemRefusal("BAD_ARGUMENTS", "give both box_min and box_max")
        if box_min is not None:
            low, high = np.asarray(box_min, float) - tolerance, np.asarray(box_max, float) + tolerance
            if np.any(high < low):
                raise FemRefusal("BAD_ARGUMENTS", "box_min must not exceed box_max")
            bounds = geometry.entity_bounds_many([(kind, item) for item in ids])
            inside = [item for item, box in zip(ids, bounds) if np.all(np.asarray(box[:3]) >= low) and np.all(np.asarray(box[3:]) <= high)]
            ids = inside

        def make(item: int) -> dict[str, Any]:
            if kind == "vertex":
                return {"ref": f"vertex:{item}", "position_m": _floats(geometry.vertices[item].position)}
            if kind == "edge":
                edge = geometry.edges[item]
                record = {"ref": f"edge:{item}", "start": f"vertex:{edge.start}", "end": f"vertex:{edge.end}",
                          "length_m": float(geometry.edge_length(item)), "curve": type(edge.curve).__name__}
                section = project.edge_sections.get(item)
            else:
                face = geometry.faces[item]
                bounds = _floats(geometry.entity_bounds_many([("face", item)])[0])
                record = {"ref": f"face:{item}", "edges": [f"edge:{use.edge}" for use in face.loop],
                          "bounds_m": {"min": bounds[:3], "max": bounds[3:]}, "surface": type(face.surface).__name__}
                if type(face.surface).__name__ == "Plane":
                    normal = np.cross(face.surface.u_vector, face.surface.v_vector)
                    record["normal"] = _floats(normal / np.linalg.norm(normal))
                if face.holes:
                    record["holes"] = len(face.holes)
                section = project.face_sections.get(item)
            if section is not None:
                record["section"] = section
            return record

        return _page(ids, limit, offset, make)

    def _do_list_records(self, kind: str, limit: int = 50, offset: int = 0) -> dict[str, Any]:
        project = self.project
        from ..presentation.sets import is_geometry_set, set_geometry_references

        def geometry_set(item):
            result = _fields(item, "id", "name", "entity_kind")
            try:
                result["references"] = _simple(set_geometry_references(project, item.id))
            except ValueError as error:
                result["unresolved"] = str(error)
            return result

        makers: dict[str, tuple[Callable[[], Iterable[Any]], Callable[[Any], Any]]] = {
            "imperfections": (lambda: project.imperfections, lambda item: _fields(
                item, "id", "name", "ref", "kind", "resolved_kind", "amplitude", "direction", "waves", "axes")),
            "geometry_sets": (lambda: (region for region in project.regions if is_geometry_set(region)), geometry_set),
            "wind_turbine_loads": (project.wind_turbine_loads.values, lambda item: _fields(item, "id", "name", "wind_mode", "hub_node_id")),
            "materials": (project.materials.values, lambda item: _fields(item, "name", "symmetry", "constants", "density", "yield_stress", "hardening")),
            "plate_sections": (project.plate_sections.values, lambda item: _fields(item, "name", "thickness", "material")),
            "beam_sections": (project.beam_sections.values, lambda item: _fields(
                item, "name", "profile", "material", "web_height", "web_thickness", "flange_width", "flange_thickness", "web_direction",
                "offset_mode", "eccentricity", "attachment_side", "rotation_deg")),
            "supports": (lambda: project.supports, lambda item: _fields(item, "id", "name", "ref", "constraints", "coordinate_system_id")),
            "masses": (lambda: project.masses, lambda item: _fields(item, "id", "name", "ref", "value", "distribution_policy")),
            "wet_surfaces": (lambda: project.wet_surfaces, lambda item: _fields(item, "id", "name", "ref", "fluid_side", "interior_point")),
            "connections": (lambda: project.connections, lambda item: _fields(
                item, "id", "name", "ref", "kind", "dofs", "reference", "reference_point", "weighting", "stiffness", "tie")),
            "load_cases": (project.load_cases.values, lambda item: {**_fields(item, "name", "gravity", "time", "times", "series", "parameters"),
                                                                    "loads": sum(1 for _ in _loads_of(item))}),
            "loads": (lambda: [(case.name, *load) for case in project.load_cases.values() for load in _loads_of(case)],
                      lambda item: {"case": item[0], "type": item[1], **({"python_code": True} if getattr(item[2], "code", None) else {}), **_fields(
                          item[2], "id", "name", "ref", "connection", "force", "moment", "value", "force_per_length", "traction", "expression",
                          "surfaces", "scale", "coordinate_system_id", "distribution_policy")}),
            "combinations": (project.combinations.values, lambda item: _fields(item, "name", "factors")),
            "coordinate_systems": (project.coordinate_systems.values, lambda item: _fields(item, "id", "name", "kind", "origin", "axis", "reference")),
            "mesh_size_properties": (project.mesh_size_properties.values, lambda item: _fields(item, "id", "name", "size", "radius", "growth")),
            "refinements": (lambda: project.refinements, lambda item: _fields(item, "property_id", "name", "size", "radius", "ref", "center", "growth")),
            "features": (lambda: project.geometry.features.records,
                         # "ok" and "frozen" both mean usable here: ANYgeometry calls some of ANYfem's kinds frozen after every reading.
                         lambda item: _fields(item, "feature_id", "kind", "name", "parameters", "suppressed",
                                              *(() if item.state in ("ok", "active", "frozen") else ("state",)))),
            "groups": (project.geometry.groups.items, lambda item: {"name": item[0], **_grouped(item[1])}),
            "assignments": (lambda: [("plates", *item) for item in _by_section(project.face_sections)] +
                            [("beams", *item) for item in _by_section(project.edge_sections)],
                            lambda item: {"on": item[0], "section": item[1], "faces" if item[0] == "plates" else "edges": _ranges(item[2])}),
        }
        source, make = makers[kind]
        return _page(list(source()), limit, offset, make)

    def _requirements(self, analysis: str, inertia_relief: bool = False) -> dict[str, bool]:
        return {"require_loads": analysis != "modal", "require_supports": analysis != "modal" and not inertia_relief}

    def _do_check_model(self, analysis: str) -> dict[str, Any]:
        from ..model.project import ProjectError

        try:
            self._check_load_sources()
            self.project.validate(**self._requirements(analysis))
        except (ProjectError, FemRefusal) as error:
            return {"complete": False, "problems": _cut(str(error), 10_000)}
        return {"complete": True, "mesh": self._mesh_state(), "note": "The solve does further checks on the meshed model"}

    def _check_load_sources(self) -> None:
        """Refuse loads that would run code or read files outside the folders."""

        code, tables = [], {}
        for case in self.project.load_cases.values():
            for load in case.wet_pressures:
                if load.code is not None:
                    code.append(f"{load.name!r} in case {case.name!r}")
                if load.table is not None:
                    tables.setdefault(load.table.path, f"{load.name!r} in case {case.name!r}")
        if code:
            raise FemRefusal("PYTHON_PRESSURE_CODE", "the project has pressure loads defined by Python code, which is never run here, approved or not: "
                             + _cut(", ".join(code)) + ". Solve it in ANYfem, or replace them by an equation or a table", loads=len(code))
        for table, load in tables.items():
            try:
                self._read(str(Path(table).expanduser().absolute()))
            except Exception as error:
                found = getattr(error, "code", None)
                raise FemRefusal(found if isinstance(found, str) else "BAD_PATH", f"pressure table {table} of load {load}: {error}") from error

    # -- jobs -----------------------------------------------------------
    def _poll(self) -> None:
        if self._meshing is not None:
            for event in self._meshing.poll():
                self._event(event, event.payload)
        if self._solving is not None:
            for event in self._solving.poll():
                self._event(event, self._solving.result(event.job_id) if event.kind in ("completed", "partial") else None)
                if event.kind in _FINAL:
                    # The manager would keep the result, snapshot and mesh for ever.
                    self._solving.discard(event.job_id)

    def _event(self, event: Any, outcome: Any) -> None:
        job = self._jobs.get(event.job_id)
        if job is None:
            return
        job.message = str(event.message)[:2000]
        if event.kind not in _FINAL:
            return
        job.status, job.seconds, job.outcome = event.kind, time.monotonic() - job.started, outcome if event.kind in ("completed", "partial") else None
        if job.outcome is None:
            return
        if job.kind == "mesh":
            job.facts, job.mesh_hash = self._mesh_facts(outcome), outcome.mesh_hash
            if self._mesh is not None:
                self._mesh.outcome = None
            self._mesh = job
            return
        if event.kind == "partial":
            job.reached = float(outcome.load_factor) if hasattr(outcome, "load_factor") else None
        solved = [item for item in self._jobs.values() if item.kind == "solve" and item.outcome is not None]
        for old in solved[:-_KEPT_SOLUTIONS]:
            old.outcome = None

    def _start(self, job: _Job, submit: Callable[[], Any]) -> None:
        self._jobs[job.id] = job
        try:
            submit()
        except BaseException:
            del self._jobs[job.id]
            raise
        finished = [item.id for item in self._jobs.values() if item.status != "running" and item is not self._mesh]
        for old in finished[:max(0, len(self._jobs) - _MAX_JOBS)]:
            del self._jobs[old]

    def _wait(self, job: _Job, seconds: float) -> dict[str, Any]:
        deadline = time.monotonic() + seconds
        while job.status == "running" and time.monotonic() < deadline:
            time.sleep(0.05)
            self._poll()
        return self._job_state(job)

    def _busy(self) -> None:
        running = next((job for job in self._jobs.values() if job.status == "running"), None)
        if running is not None:
            raise FemRefusal("BUSY", f"{running.kind} job {running.id} is running; wait for it or cancel it", job_id=running.id)

    def _mesh_fingerprint(self) -> str:
        """The whole saved project without load cases and combinations, which the mesher does not read."""

        from ..document import _document_payload, canonical_hash
        from ..io.project_file import project_to_dict

        revision = self.document.revision
        if self._unloaded[0] != revision.id:
            document = _document_payload(project_to_dict(self.project))
            self._unloaded = (revision.id, canonical_hash({key: item for key, item in document.items() if key not in ("load_cases", "combinations")}))
        return self._unloaded[1]

    def _is_current(self, job: _Job) -> bool:
        if job.kind == "mesh":
            return job.fingerprint == self._mesh_fingerprint()
        # Any change of the saved project counts, and so does a new mesh.
        return job.fingerprint == self.document.revision.document_hash and self._mesh is not None and job.mesh_hash == self._mesh.mesh_hash

    def _job_state(self, job: _Job, short: bool = False) -> dict[str, Any]:
        made: dict[str, Any] = {"job_id": job.id, "kind": job.kind, "status": job.status, "seconds": round(job.seconds if job.seconds is not None else time.monotonic() - job.started, 2)}
        if job.kind == "solve":
            made["analysis"] = job.settings["analysis"]
        if job.status != "running":
            made["current"] = self._is_current(job)
        if short:
            return made
        made["settings"] = job.settings
        if job.status != "completed":
            made["message"] = job.message
        if job.status == "partial":
            made |= self._partial(job)
        if job.facts:
            made["mesh"] = job.facts
        elif job.outcome is not None:
            made["next"] = "result_summary"
        return made

    @staticmethod
    def _partial(job: _Job) -> dict[str, Any]:
        return {"reached_load_factor": job.reached, "note": "The solve stopped before the final load. Results are those of the last converged step"}

    def _job(self, job_id: str | None) -> _Job:
        if job_id is None:
            if not self._jobs:
                raise FemRefusal("NO_JOB", "no job has been started")
            return list(self._jobs.values())[-1]
        if job_id not in self._jobs:
            raise FemRefusal("NO_JOB", f"no job {job_id!r}", jobs=list(self._jobs))
        return self._jobs[job_id]

    def _do_job(self, job_id: str | None = None, wait_s: float = 10) -> dict[str, Any]:
        return self._wait(self._job(job_id), wait_s)

    def _do_cancel_job(self, job_id: str) -> dict[str, Any]:
        job = self._job(job_id)
        manager = self._meshing if job.kind == "mesh" else self._solving
        accepted = job.status == "running" and bool(manager.cancel(job.id))
        return {"cancel_accepted": accepted, **self._wait(job, 5 if accepted else 0)}

    @staticmethod
    def _mesh_facts(outcome: Any) -> dict[str, Any]:
        mesh = outcome.mesh
        made = {"nodes": int(mesh.num_nodes), "elements": int(mesh.num_elements), "quads": len(mesh.quads), "triangles": len(mesh.tris),
                "beams": len(mesh.beams), "order": mesh.order}
        quality = {f"{key}_deg" if key.endswith("angle") else key: _simple(value) for key, value in dict(outcome.quality).items()
                   if isinstance(value, (bool, int, float, str, np.number))}
        made.update(beam_end_summary(outcome.beam_end_gaps))
        return {**made, "quality": quality} if quality else made

    def _mesh_state(self) -> dict[str, Any] | None:
        return None if self._mesh is None else {"job_id": self._mesh.id, "current": self._is_current(self._mesh), **self._mesh.facts}

    def _do_mesh(self, target_size: float, strategy: str | None = None, wait_s: float = 10) -> dict[str, Any]:
        from ..application.workflow import WorkbenchWorkflow
        from ..mesh_jobs import MeshSettings, MeshTaskManager

        self._busy()
        if not self.project.geometry.faces and not self.project.edge_sections:
            raise FemRefusal("EMPTY_MODEL", "the model has no plate and no beam to mesh")
        settings = MeshSettings.create(
            target_size, element_order=self.project.element_order, overrides=self.project.seeding_overrides,
            strategy=WorkbenchWorkflow._project_mesh_strategy(self.project, strategy),
            structure_preference=WorkbenchWorkflow._project_structure_preference(self.project, None))
        if self._meshing is None:
            self._meshing = MeshTaskManager(executor=self._executor)
        snapshot = self.document.snapshot()
        job = _Job(str(uuid4()), "mesh", self._mesh_fingerprint(),
                   {"target_size_m": settings.target_size, "strategy": settings.strategy, "element_order": settings.element_order})
        self._start(job, lambda: self._meshing.submit(job.id, snapshot, settings))
        return self._wait(job, wait_s)

    def _do_solve(self, analysis: str, load_case: str | None = None, combination: str | None = None, num_modes: int | None = None,
                  num_steps: int | None = None, max_load_factor: float | None = None, inertia_relief: bool | None = None,
                  wait_s: float = 10) -> dict[str, Any]:
        from ..application.workflow import ANALYSES, _execute_analysis_job
        from ..jobs import JobManager
        from ..mesh_jobs import clone_mesh_for_job
        from ..model import AnalysisDefinition

        project = self.project
        self._busy()
        if self._mesh is None or not self._is_current(self._mesh):
            raise FemRefusal("NO_CURRENT_MESH", "the model has no mesh, or changed after meshing; run mesh first")
        self._check_load_sources()
        given = {"num_modes": num_modes, "num_steps": num_steps, "max_load_factor": max_load_factor, "inertia_relief": inertia_relief}
        wanted = {"linear_static": (), "modal": ("num_modes",), "buckling": ("num_modes",), "nonlinear_static": ("num_steps", "max_load_factor")}[analysis]
        optional = ("inertia_relief",) if analysis == "linear_static" else ()
        missing = [key for key in wanted if given[key] is None]
        extra = [key for key, value in given.items() if value is not None and key not in (*wanted, *optional)]
        if missing or extra:
            raise FemRefusal("BAD_ARGUMENTS", f"{analysis}: missing {missing}, not used here {extra}")
        options: dict[str, Any] = {key: value for key, value in given.items() if value is not None}
        if analysis == "modal":
            if load_case is not None or combination is not None:
                raise FemRefusal("BAD_ARGUMENTS", "a modal analysis takes no load case")
            kind, target = "none", ""
        else:
            if (load_case is None) == (combination is None):
                raise FemRefusal("BAD_ARGUMENTS", "give either load_case or combination")
            kind, target, known = ("load_case", load_case, project.load_cases) if combination is None else ("combination", combination, project.combinations)
            if target not in known:
                raise FemRefusal("UNKNOWN_CASE", f"no {kind.replace('_', ' ')} {target!r}", known=list(islice(known, 50)))
            options[kind] = target
        project.validate(**self._requirements(analysis, bool(inertia_relief)))
        definition = AnalysisDefinition(name=analysis, type=analysis, target_kind=kind, target_id=target, settings=dict(options))
        if self._solving is None:
            # Without a project the manager leaves no job records behind in it.
            self._solving = JobManager(executor=self._executor)
        title = analysis.replace("_", " ").capitalize()
        mesh = self._mesh.outcome
        record = self._solving.submit(
            definition, self.document.snapshot(), _execute_analysis_job, mesh_hash=mesh.mesh_hash,
            kwargs={"solver_function": ANALYSES[title], "analysis_name": title, "options": {**options, "mesh": clone_mesh_for_job(mesh.mesh)}})
        job = _Job(record.id, "solve", self.document.revision.document_hash, {"analysis": analysis, **options, "mesh_job_id": self._mesh.id}, mesh_hash=mesh.mesh_hash)
        self._start(job, lambda: None)
        return self._wait(job, wait_s)

    # -- results --------------------------------------------------------
    def _solution(self, job_id: str | None) -> _Job:
        if job_id is None:
            solved = [job for job in self._jobs.values() if job.kind == "solve" and job.outcome is not None]
            if not solved:
                raise FemRefusal("NO_RESULT", "no solve has finished")
            return solved[-1]
        job = self._job(job_id)
        if job.kind != "solve" or job.outcome is None:
            raise FemRefusal("NO_RESULT", f"job {job_id} has no result: {job.kind} {job.status}" + (
                f"; only the last {_KEPT_SOLUTIONS} are kept" if job.kind == "solve" and job.status in ("completed", "partial") else ""))
        return job

    def _shape(self, job: _Job, index: int) -> Any:
        from ..post.results import MultiShapeSolution

        solution = job.outcome
        count = len(solution) if isinstance(solution, MultiShapeSolution) else 1
        if index >= count:
            raise FemRefusal("BAD_ARGUMENTS", f"shape {index}: the result has {count}")
        return solution[index] if isinstance(solution, MultiShapeSolution) else solution

    def _heading(self, job: _Job, shape: Any = None) -> dict[str, Any]:
        made: dict[str, Any] = {"job_id": job.id, "analysis": job.settings["analysis"], "current": self._is_current(job)}
        if job.settings["analysis"] in ("modal", "buckling"):
            made["note"] = "Mode shapes have arbitrary scale; displacements and stresses are relative only"
        if job.status == "partial":
            made |= {"partial": True, **self._partial(job)}
        if shape is not None:
            made["shape"] = {"label": str(shape.label)}
            if unit := _VALUE_UNITS.get(job.settings["analysis"]):
                made["shape"] |= {"value": float(shape.value), "unit": unit}
        return made

    @staticmethod
    def _node(mesh: Any, node_id: int) -> dict[str, Any]:
        return {"node": int(node_id), "position_m": _floats(mesh.nodes[node_id])}

    def _do_result_summary(self, job_id: str | None = None, limit: int = 50, offset: int = 0) -> dict[str, Any]:
        from ..post.results import MultiShapeSolution

        job = self._solution(job_id)
        solution, made = job.outcome, self._heading(job)
        made["settings"] = job.settings
        for key in ("load_warning", "mesh_warning"):
            if (getattr(solution, "info", None) or {}).get(key):
                made[key] = solution.info[key]
        if isinstance(solution, MultiShapeSolution):
            made["value_unit"] = _VALUE_UNITS.get(job.settings["analysis"], "")
            made["shapes"] = _page(list(enumerate(zip(solution.labels, solution.values))), limit, offset,
                                   lambda item: {"shape": item[0], "label": str(item[1][0]), "value": float(item[1][1])})
            return made
        node, magnitude = solution.max_translation()
        made["max_translation"] = {"value_m": magnitude, **self._node(solution.built.mesh, node)}
        for name in ("load_factor", "status", "converged"):
            value = getattr(solution, name, None)
            if isinstance(value, (bool, int, float, str, np.number)):
                made[name] = _simple(value)
        if getattr(solution, "inertia_relief", None):
            made["inertia_relief"] = _simple(solution.inertia_relief)
        return made

    def _do_result_extremes(self, field: str, reduction: str, refs: Sequence[str] | None = None, shape: int = 0, job_id: str | None = None) -> dict[str, Any]:
        from ..post.fields import available_fields, evaluate_field

        if field not in available_fields():
            raise FemRefusal("UNKNOWN_FIELD", f"no field {field!r}", fields=available_fields())
        job = self._solution(job_id)
        view = self._shape(job, shape)
        mesh = view.built.mesh
        found = evaluate_field(view, field, reduction=reduction)
        on_nodes = bool(found.node_values)
        values = found.node_values if on_nodes else found.element_values
        if refs is not None:
            wanted: set[int] = set()
            for index, text in enumerate(refs):
                ref = parse_ref(text, f"refs[{index}]")
                members = mesh.nodes_on(ref) if on_nodes else mesh.elements_on(ref)
                if not members:
                    raise FemRefusal("NO_VALUES", f"refs[{index}]: {text} has no {'nodes' if on_nodes else 'elements'} in the solved mesh")
                wanted.update(members)
            values = {key: value for key, value in values.items() if key in wanted}
        finite = {key: float(value) for key, value in values.items() if np.isfinite(value)}
        made = {**self._heading(job, view), "field": field, "unit": "rad" if field in _ROTATIONS else found.unit, "values": len(finite)}
        if not on_nodes:
            made |= {"reduction": reduction, "elements_without_value": len(found.missing)}
        if len(finite) != len(values):
            made["not_finite"] = len(values) - len(finite)
        if not finite:
            raise FemRefusal("NO_VALUES", f"the result has no {field} values here")
        for name, key in (("min", min(finite, key=finite.__getitem__)), ("max", max(finite, key=finite.__getitem__))):
            made[name] = {"value": finite[key], **(self._node(mesh, key) if on_nodes else self._element(mesh, key))}
        return made

    @staticmethod
    def _element(mesh: Any, element_id: int) -> dict[str, Any]:
        made: dict[str, Any] = {"element": int(element_id)}
        for kind, table in (("face", mesh.elements_of_face), ("edge", mesh.elements_of_edge)):
            owner = next((key for key, members in table.items() if element_id in members), None) if isinstance(table, Mapping) else None
            if owner is not None:
                return {**made, "on": f"{kind}:{owner}"}
        return made

    def _do_result_at(self, refs: Sequence[str], shape: int = 0, job_id: str | None = None) -> dict[str, Any]:
        from ..post.extract import probe
        from ..post.fields import field_unit

        job = self._solution(job_id)
        view = self._shape(job, shape)
        items = []
        for index, text in enumerate(refs):
            ref = parse_ref(text, f"refs[{index}]")
            if not view.built.mesh.nodes_on(ref):
                raise FemRefusal("NO_VALUES", f"refs[{index}]: {text} has no nodes in the solved mesh")
            found = probe(view, ref, reduction="max_abs")
            items.append({"ref": text, "displacement": found.displacement, "stress": found.stresses})
        units = {"displacement": "m; rx, ry and rz in rad", "stress": field_unit("von_mises")}
        return {**self._heading(job, view), "units": units, "items": items,
                "meaning": "Point: displacement of its node, and the stress of largest size in the elements around it. "
                           "Line or plate: for each component, the value of largest size anywhere on it"}

    def _do_save_report(self, path: str, job_id: str | None = None, overwrite: bool = False) -> dict[str, Any]:
        from ..post.report import write_report

        if not path.lower().endswith(".md"):
            raise FemRefusal("BAD_PATH", "the file name must end in .md")
        job = self._solution(job_id)
        destination = self._write(path, overwrite)
        return {"saved": str(write_report(job.outcome, destination)), **self._heading(job)}


def _loads_of(case: Any) -> Iterable[tuple[str, Any]]:
    for name, kind in (("point_loads", "point"), ("line_loads", "line"), ("pressures", "pressure"), ("surface_tractions", "traction"),
                       ("wet_pressures", "wet_pressure"), ("connection_loads", "connection")):
        for load in getattr(case, name):
            yield kind, load


def _by_section(sections: Mapping[int, str]) -> list[tuple[str, list[int]]]:
    made: dict[str, list[int]] = {}
    for item, section in sections.items():
        made.setdefault(section, []).append(item)
    return sorted(made.items())


def _grouped(references: Iterable[EntityRef]) -> dict[str, str]:
    made: dict[str, list[int]] = {}
    for ref in references:
        made.setdefault(ref.kind, []).append(ref.id)
    return {kind: _ranges(ids) for kind, ids in sorted(made.items())}


__all__ = ["FemRefusal", "FemSession", "describe_command"]
