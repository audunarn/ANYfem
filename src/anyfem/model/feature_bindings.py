"""Staged feature regeneration and engineering-attachment projections."""
from __future__ import annotations
from collections.abc import Mapping
from copy import copy, deepcopy
from dataclasses import fields, is_dataclass, replace
from enum import Enum
from typing import Any, Dict, TYPE_CHECKING
import numpy as np
from anygeometry import EntityRef, GeometryError
from ..mesh.refinement import Refinement
from ..opening_loads import OPENING_TAG
from .attributes import LineLoad, Pressure, Support, SurfaceTraction
from .imperfections import Imperfection
from .regions import Region, RegionDomain
if TYPE_CHECKING:
    from .project import Project


def _stage_feature_project(project: Project) -> Project:
    working_project = copy(project)
    working_project.geometry = project.geometry.clone(include_features=True)
    # Projection rebuilding and canonical legacy adoption must remain on
    # independent containers until the complete edit is known valid.
    for name in ("face_sections", "edge_sections", "face_assignment_ids", "edge_assignment_ids",
                 "section_assignments", "sheet_join_intents", "geometry_attachment_regions"):
        setattr(working_project, name, dict(getattr(project, name)))
    working_project.plate_sections=dict(project.plate_sections)
    working_project.beam_sections=dict(project.beam_sections)
    working_project.generator_properties=deepcopy(project.generator_properties)
    working_project.mesh_size_properties=dict(project.mesh_size_properties)
    working_project.regions = deepcopy(project.regions)
    working_project._singleton_region_cache = {}
    working_project._singleton_region_cache_size = -1
    for name in ("supports", "masses", "wet_surfaces", "connections", "imperfections", "refinements"):
        setattr(working_project, name, list(getattr(project, name)))
    working_project.load_cases = {name: copy(case) for name, case in project.load_cases.items()}
    for case in working_project.load_cases.values():
        for name in ("point_loads", "pressures", "line_loads", "surface_tractions",
                     "wet_pressures", "connection_loads"):
            setattr(case, name, list(getattr(case, name)))
        case.parameters = dict(case.parameters)
        case._region_factory = working_project.singleton_region
    working_project.adopt_geometry_attachment_regions()
    return working_project


def _attribute_snapshot(project: Project) -> Dict[str, Any]:
    """Cheap snapshot of everything attached to geometry."""

    return {
        "plate_sections":dict(project.plate_sections),
        "beam_sections":dict(project.beam_sections),
        "generator_properties":deepcopy(project.generator_properties),
        "mesh_size_properties":dict(project.mesh_size_properties),
        "face_sections": dict(project.face_sections),
        "edge_sections": dict(project.edge_sections),
        "face_assignment_ids": dict(project.face_assignment_ids),
        "edge_assignment_ids": dict(project.edge_assignment_ids),
        "section_assignments": dict(project.section_assignments),
        "regions": deepcopy(project.regions),
        "geometry_attachment_regions": dict(project.geometry_attachment_regions),
        "sheet_join_intents": dict(project.sheet_join_intents),
        "supports": list(project.supports),
        "masses": list(project.masses),
        "wet_surfaces": list(project.wet_surfaces),
        "connections": list(project.connections),
        "imperfections": list(project.imperfections),
        "refinements": list(project.refinements),
        "element_order": project.element_order,
        "loads": {
            name: (
                list(case.point_loads),
                list(case.pressures),
                list(case.line_loads),
                list(case.surface_tractions),
                list(case.wet_pressures),
                list(case.connection_loads),
            )
            for name, case in project.load_cases.items()
        },
    }


def _restore_attributes(project: Project, snapshot: Dict[str, Any]) -> None:
    if not snapshot:
        return
    for key in ("plate_sections","beam_sections","generator_properties","mesh_size_properties"):
        if key in snapshot:setattr(project,key,deepcopy(snapshot[key]))
    project.face_sections.clear()
    project.face_sections.update(snapshot["face_sections"])
    project.edge_sections.clear()
    project.edge_sections.update(snapshot["edge_sections"])
    for name in ("face_assignment_ids", "edge_assignment_ids", "section_assignments"):
        if name in snapshot:
            getattr(project, name).clear()
            getattr(project, name).update(snapshot[name])
    if "regions" in snapshot:
        project.regions = deepcopy(snapshot["regions"])
        project._singleton_region_cache = {}
        project._singleton_region_cache_size = -1
    project.geometry_attachment_regions = dict(snapshot.get("geometry_attachment_regions", {}))
    project.sheet_join_intents.clear()
    project.sheet_join_intents.update(snapshot.get("sheet_join_intents", {}))
    project.supports[:] = list(snapshot["supports"])
    project.masses[:] = list(snapshot.get("masses", ()))
    project.wet_surfaces[:] = list(snapshot.get("wet_surfaces", ()))
    project.connections[:] = list(snapshot.get("connections", ()))
    project.imperfections[:] = list(snapshot.get("imperfections", ()))
    project.refinements[:] = list(snapshot.get("refinements", ()))
    project.element_order = snapshot.get("element_order", project.element_order)
    for name, loads in snapshot["loads"].items():
        points, pressures, lines, *optional = loads
        case = project.load_case(name)
        case.point_loads[:] = list(points)
        case.pressures[:] = list(pressures)
        case.line_loads[:] = list(lines)
        case.surface_tractions[:] = list(optional[0] if optional else ())
        case.wet_pressures[:] = list(optional[1] if len(optional) > 1 else ())
        case.connection_loads[:] = list(optional[2] if len(optional) > 2 else ())


def _inactive_feature_ids(project):
    """Explicit suppression and owner-blocked descendants only."""
    records = project.geometry.features.records
    inactive = {record.feature_id for record in records if record.suppressed}
    # Only explicit suppression and its owner-reported blocked descendants
    # allow latent intent. An unrelated failed/unknown output remains an error.
    while True:
        descendants = {record.feature_id for record in records
                       if record.state == "blocked" and (
                           any(dependency in inactive for dependency in record.dependencies)
                           or any(getattr(anchor, "feature_id", None) in inactive
                                  for anchors in record.inputs.values() for anchor in anchors))}
        if descendants.issubset(inactive):
            break
        inactive.update(descendants)
    return inactive


def _resolve_attachment_scope(project, region_id, *, inactive=None):
    """Validate all active anchors; retain inactive anchors as design markers."""
    inactive = _inactive_feature_ids(project) if inactive is None else inactive
    inactive_targets = set()
    def resolve_feature(anchor):
        if getattr(anchor, "feature_id", None) in inactive:
            # Exact persisted intent, never a fabricated geometry entity.
            inactive_targets.add(anchor)
            return (anchor,)
        return project.geometry.features.resolve(anchor, project.geometry)
    targets = project.regions.resolve(region_id, geometry=project.geometry,
                                     feature_resolver=resolve_feature)
    return targets, bool(inactive_targets)


#: What acts on all parts of a plate or edge that an opening divides.  Others need one plate, and are refused by name.
_DIVISIBLE = (Support, Pressure, LineLoad, SurfaceTraction, Refinement)
#: Where a project keeps what is attached to its geometry.
_ATTACHED = ("supports", "masses", "wet_surfaces", "connections", "imperfections", "refinements")
_LOADS = ("point_loads", "pressures", "line_loads", "surface_tractions")


def _cut_pieces(geometry):
    """The plates that sketch cuts have left."""
    return {reference for record in geometry.features.records if record.kind == "geometry.sketch.cut"
            for output in record.outputs.values() for reference in geometry.resolve_ref(output)}


def _cut_edges(geometry):
    """The parts of each edge that an opening has divided.  ANYgeometry marks the parts in the opening.

    A part in the opening can still bound the plate on the other side of the edge.
    """
    marked = {reference for reference, tags in geometry.tags.items() if OPENING_TAG in tags and reference.kind == "edge"}
    if not marked:
        return []
    made = {frozenset(geometry.resolve_ref(old)) for old in geometry.replacement_history() if old.kind == "edge"}
    return [parts for parts in made if len(parts) > 1 and parts & marked]


def left_by_opening(geometry, kind, identifiers):
    """An opening over the edge has divided one plate into these plates, or one edge into these edges."""
    wanted = {EntityRef(kind, identifier) for identifier in identifiers}
    if kind == "edge":
        return any(len(wanted & parts) > 1 for parts in _cut_edges(geometry))
    for record in geometry.features.records:
        if record.kind == "geometry.sketch.cut" and len(record.outputs) > 1:
            found = [wanted.intersection(geometry.resolve_ref(output)) for output in record.outputs.values()]
            if sum(map(bool, found)) > 1 and set().union(*found) == wanted:
                return True
    return False


def _imperfection_refusal(item, geometry, reference):
    """Which imperfection stops an edit, where it is as the user sees the model before the edit, and what to do."""
    kind = "plate" if reference.kind == "face" else "line"
    parts = sorted(part.id for part in geometry.resolve_ref(reference)) or [reference.id]
    where = (f"{kind} {parts[0]}" if len(parts) == 1 else
             f"{kind}s {', '.join(map(str, parts[:-1]))} and {parts[-1]} (divided from one {kind})")
    return (f"Imperfection {item.name!r} on {where} cannot follow this change. "
            "Remove the imperfection, make the change, then add it again.")


def _exact(value):
    """``value`` as plain data that compares bit for bit; anything not known here is refused."""
    if value is None or isinstance(value, (bool, str, bytes)):
        return value
    if isinstance(value, Enum):
        return type(value).__name__, _exact(value.value)
    if isinstance(value, np.generic):
        return _exact(value.item())
    if isinstance(value, float):
        return float.hex(value)
    if isinstance(value, int):
        return value
    if isinstance(value, np.ndarray) and not value.dtype.hasobject:
        return value.dtype.str, value.shape, value.tobytes()
    if isinstance(value, Mapping):
        return tuple(sorted(((_exact(key), _exact(item)) for key, item in value.items()), key=repr))
    if isinstance(value, (tuple, list)):
        return tuple(map(_exact, value))
    if is_dataclass(value) and not isinstance(value, type):
        return (type(value).__qualname__,
                tuple((field.name, _exact(getattr(value, field.name))) for field in fields(value) if field.compare))
    raise TypeError(f"no exact comparison for {type(value).__name__}")


def _part_definition(geometry, part):
    """Everything that says what one plate or line is, and what lies on it."""
    faces = (geometry.faces[part.id],) if part.kind == "face" else ()
    inside = set(geometry.interior_edges_for_face(part.id)) if faces else set()
    outline = {use.edge for face in faces for loop in (face.loop, *face.holes) for use in loop}
    edges = sorted(outline | inside) if faces else [part.id]
    records = [geometry.edges[edge] for edge in edges]
    vertices = set()                                    # the face record holds which of them are its corners
    for edge in records:
        vertices.update((edge.start, edge.end, *getattr(edge.curve, "control_vertices", ())))
        if hasattr(edge.curve, "via_vertex"):
            vertices.add(edge.curve.via_vertex)
    uses = [(use.sheet_id, use.orientation, use.metadata,
             [[(geometry.coedges[i].edge_id, geometry.coedges[i].orientation) for i in loop] for loop in use.loops])
            for _identifier, use in sorted(geometry.face_uses.items()) if faces and use.face_id == part.id]
    targets = {("edge", edge) for edge in edges} | {("vertex", vertex) for vertex in vertices}
    targets |= {("face", face.id) for face in faces}
    attached = {identifier: item for identifier, item in geometry.attachments.items()
                if (str(getattr(item.target_kind, "value", item.target_kind)), item.target_id) in targets}
    junctions = [item for _identifier, item in sorted(geometry.junctions.items())
                 if set(item.attachment_ids) & set(attached)]
    interior = [record for edge, record in sorted(geometry.interior_edges.items()) if edge in edges]
    return _exact((faces, records, [geometry.vertices[vertex] for vertex in sorted(vertices)], uses,
                   [attached[identifier] for identifier in sorted(attached)], junctions, interior))


def _parts_unchanged(project, previous, item, reference, targets):
    """The edit leaves every part of the divided plate or line that ``item`` acts on exactly as it was.

    Same parts, each with the same definition, compared without tolerance.  If that can not be
    established the answer is no.
    """
    if previous is None:
        return False
    try:
        before = _previous_scope(project, previous, item)
        now = tuple(project.geometry.resolve_ref(reference))
        if not (_all_parts(reference, now, targets) and before == set(now) == set(previous.resolve_ref(reference))):
            return False
        return all(_part_definition(previous, part) == _part_definition(project.geometry, part) for part in now)
    except (AttributeError, GeometryError, KeyError, TypeError, ValueError):
        return False


def _all_parts(reference, parts, targets):
    """``reference`` was divided into parts of its own kind, and they are what is attached to."""
    return len(parts) > 1 and set(parts) == set(targets) and all(part.kind == reference.kind for part in parts)


def _divided_by_opening(geometry, reference, targets):
    """The targets hold all the parts of the plate or plate edge ``reference`` that an opening over the edge has divided.

    A region can name more than this one; that is in the targets too.
    """
    parts = set(geometry.resolve_ref(reference))
    if len(parts) < 2 or not parts <= set(targets) or {t.kind for t in targets} != {reference.kind}:
        return False
    pieces = _cut_pieces(geometry)
    if reference.kind == "face":
        return parts <= pieces
    return reference.kind == "edge" and any(
        EntityRef("face", face) in pieces for part in parts for face in geometry.faces_using_edge(part.id))


def _join_equal_sections(project):
    """Parts of a plate or edge that had the same section by an assignment each, and are one again, keep one of the assignments."""
    kept = {}
    for item in sorted(project.section_assignments.values(), key=lambda item: item.id):
        scope = _region_scope(project, project.geometry, item.region.id) if item.legacy_singleton else set()
        if not scope:
            continue
        for other, whole in list(kept.items()):
            if project.section_assignments[other].section_id == item.section_id and scope & whole and (scope <= whole or whole <= scope):
                if scope <= whole:
                    del project.section_assignments[item.id]
                    break
                del project.section_assignments[other], kept[other]
        else:
            kept[item.id] = scope


def _previous_scope(project, previous, item):
    region = getattr(item, "region", None) or project.raw_geometry_attachment_region(item)
    return set(previous.resolve_ref(item.ref)) if region is None else _region_scope(project, previous, region.id)


def _region_scope(project, previous, identifier):
    try:
        return set(project.regions.resolve(identifier, geometry=previous,
                                           feature_resolver=lambda anchor: previous.features.resolve(anchor, previous)))
    except (KeyError, ValueError):                                  # reported below, for the new geometry
        return set()


def _refuse_partial_merges(project, previous, scopes):
    """An edited opening can join parts of a plate or edge again. What acted on some of them only would then act on all."""
    from ..opening_loads import in_opening

    geometry, together = project.geometry, {}
    pieces = _cut_pieces(previous)
    parts = [reference for reference in pieces if reference.id not in geometry.faces]
    parts += [EntityRef("edge", edge) for edge in sorted({use.edge for piece in pieces for loop in (
        previous.faces[piece.id].loop, *previous.faces[piece.id].holes) for use in loop}) if edge not in geometry.edges]
    # also the part of an edge that lay in the opening: a load on what was left would get longer
    parts += sorted((part for edge in _cut_edges(previous) for part in edge if part.id not in geometry.edges), key=lambda ref: ref.id)
    for old in dict.fromkeys(parts):
        for new in geometry.resolve_ref(old):
            if not in_opening(project, new):
                together.setdefault(new, set()).add(old)
    for item, before in scopes:
        what = (f"region {item.name!r}" if isinstance(item, Region) else item if isinstance(item, str) else type(item).__name__)
        for new, group in together.items():
            if len(group) > 1 and before & group and group - before:
                raise GeometryError(
                    f"the edited opening joins parts of a plate, and a {what} acts on some of them only ({new}); "
                    "remove it or give it to all parts first")


def _rebind_feature_attachments(project: Project, log, *, previous_geometry=None) -> None:
    """Preserve authored compatibility refs and validate canonical live scope."""
    replacements = dict(log)
    if previous_geometry is not None and _cut_pieces(previous_geometry):
        records = [*(item for name in _ATTACHED for item in getattr(project, name)),
                   *(item for case in project.load_cases.values() for name in _LOADS for item in getattr(case, name))]
        sections = {}
        for item in project.section_assignments.values():
            sections.setdefault(item.section_id, set()).update(_region_scope(project, previous_geometry, item.region.id))
        chosen = {item.region.id for item in project.output_requests.values()}
        _refuse_partial_merges(project, previous_geometry, [
            (item, _previous_scope(project, previous_geometry, item)) for item in records
            if isinstance(getattr(item, "ref", None), EntityRef)]
            + [(region, _region_scope(project, previous_geometry, region.id)) for region in project.regions
               if (not region.hidden or region.id in chosen) and region.domain is RegionDomain.GEOMETRY]
            + [("section", scope) for scope in sections.values()]
            + [("fixed number of divisions", set(previous_geometry.resolve_ref(EntityRef("edge", edge))))
               for edge in project.seeding_overrides])
    inactive = _inactive_feature_ids(project)
    inactive_refs = set()
    if previous_geometry is not None:
        for record in previous_geometry.features.records:
            if record.feature_id in inactive:
                for reference in record.outputs.values():
                    inactive_refs.add(reference)
                    inactive_refs.update(previous_geometry.resolve_ref(reference))

    def rebind(item):
        reference = getattr(item, "ref", None)
        if not isinstance(reference, EntityRef):
            return item
        raw_region = project.raw_geometry_attachment_region(item) if getattr(item, "region", None) is None else None
        region = getattr(item, "region", None) or raw_region
        if region is not None:
            try:
                targets, has_inactive = _resolve_attachment_scope(project, region.id, inactive=inactive)
            except (KeyError, ValueError) as error:
                raise GeometryError(f"feature edit cannot uniquely rebind {reference} for {type(item).__name__}: {error}") from error
            if has_inactive:
                return item
        else:
            targets = replacements.get(reference, project.geometry.resolve_ref(reference))
            if not targets and reference in inactive_refs:
                raise GeometryError(f"suppression would expire {type(item).__name__} attachment {reference}; a persisted output anchor is required")
        targets = tuple(dict.fromkeys(targets))
        if raw_region is not None and len(targets) == 1 and targets[0].kind == reference.kind:
            return item
        lineage = tuple(project.geometry.resolve_ref(reference))
        if len(lineage) == 1 and lineage[0].kind == reference.kind and lineage[0] in targets:
            # The authored scalar cache may name a predecessor. Canonical
            # regions own scope; consumers materialize their live targets.
            return item
        if region is None and isinstance(item, Refinement) and _all_parts(reference, lineage, targets):
            # A mesh size on a divided plate or line stays a size on all of it, as it was before this edit.
            return item
        if isinstance(item, Imperfection) and _parts_unchanged(project, previous_geometry, item, reference, targets):
            return item
        if isinstance(item, _DIVISIBLE) and _divided_by_opening(project.geometry, reference, targets):
            # Everything that reads one of these resolves its scope, so it acts on all parts.
            return item
        if reference in targets:
            target = reference
        elif len(targets) == 1 and targets[0].kind == reference.kind:
            target = targets[0]
        elif isinstance(item, Imperfection):
            raise GeometryError(_imperfection_refusal(item, previous_geometry or project.geometry, reference))
        else:
            raise GeometryError(f"feature edit cannot uniquely rebind {reference} for {type(item).__name__}")
        if target not in project.geometry.resolve_ref(target):
            raise GeometryError(f"feature edit resolved an unavailable attachment {target}")
        return item if target == reference else replace(item, ref=target)

    for name in _ATTACHED:
        getattr(project, name)[:] = [rebind(item) for item in getattr(project, name)]
    for case in project.load_cases.values():
        for name in _LOADS:
            getattr(case, name)[:] = [rebind(item) for item in getattr(case, name)]
    # Preserve inactive/unresolved section intent (e.g. feature suppression).
    # Its diagnostic continues to block mesh/solve through the project gate.
    if previous_geometry is not None and (len(_cut_pieces(previous_geometry)) > 1 or _cut_edges(previous_geometry)):
        _join_equal_sections(project)
    project.resolve_section_assignments()


