"""Redraw another frame of a displayed result without rebuilding its scene.

Between frames of one result only coordinates and values change. Element
order, pick owners, styles and overlays are those of the scene already
prepared, so the first complete scene is the template of the later ones.
Anything this module does not recognise returns ``None`` and is rebuilt by the
canonical route in :mod:`anyfem.ui.scene`.
"""
from copy import copy
from dataclasses import dataclass, fields, replace
from itertools import chain
import hashlib
import numpy as np

from anypostfe.errors import RequestCancelled

from ..ui import scene as scenes
from .frame_updates import FrameLayout, _structure
from .retained_results import (
    plain_arithmetic,_decoded_ramp, _digest_value, _has_native_mesh, _native_connectivity,
                               _prepare_native, _scene_elements, _NO_ELEMENT, scalar_values)


@dataclass
class FrameTemplate:
    scene: object
    layout: FrameLayout
    shells: list                   # (face index, polygon count, corners) of consecutive vertices
    shell_rows: np.ndarray         # node row of every shell vertex
    beam_rows: np.ndarray          # (beam, 2) node rows
    sections: list                 # (corners, reference z, beam indices, face indices)
    lines: int
    batch_rows: list               # vertex rows of every retained batch
    batches: list = None           # (mesh type, its arrays but coordinates and values, options)
    edges: list = None             # (mesh type, its arrays but coordinates)


def _unit(vectors):
    # A stacked product applies the same dot kernel per row as ``a @ b``.
    length = np.sqrt((vectors[:, None, :] @ vectors[:, :, None])[:, 0, 0])
    return length


def _section_vertices(points, corners, reference_z):
    """Batched form of ``_beam_section_polygons``; ``None`` for degenerate axes."""
    start, end = points[:, 0], points[:, 1]
    axis = end - start
    length = _unit(axis)
    if not (length > 0.0).all():
        return None
    axis /= length[:, None]
    local_z = reference_z - (reference_z[:, None, :] @ axis[:, :, None])[:, 0] * axis
    z_length = _unit(local_z)
    if not (z_length > 1.0e-12).all():
        return None
    local_z /= z_length[:, None]
    local_y = np.cross(local_z, axis)
    local_y /= _unit(local_y)[:, None]
    offsets = (corners[None, :, :, 0, None] * local_y[:, None, None, :]
               + corners[None, :, :, 1, None] * local_z[:, None, None, :])
    vertices = np.concatenate((start[:, None, None, :] + offsets, end[:, None, None, :] + offsets), axis=2)
    return vertices[:, :, scenes._BEAM_FACE_INDICES, :].reshape(len(points), -1, 4, 3)


def _section_corners(section):
    prepared = scenes._PreparedBeamSection(section)
    prepared.polygons(np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3))
    return prepared.corners


def capture(project, scene, layout, base, *, sections):
    """Describe ``scene`` for reuse; ``None`` when a part is not understood.

    ``base`` counts the faces, lines and points drawn from the result itself; whatever
    follows them is an overlay that does not depend on the frame. ``sections`` says whether
    beam sections are drawn: a beam too short to have one now may have one in another frame.
    """
    mesh = scene.result_mesh
    face_count, line_count, moving_points = base
    if (moving_points or layout is None or layout.source_mesh is not mesh or not _has_native_mesh(mesh)
            or _native_connectivity(mesh) is None):
        return None
    try:
        face_ids, line_ids = _scene_elements(scene)
    except OverflowError:  # IDs beyond 64 bits
        return None
    if any((ids == _NO_ELEMENT).any() for ids in face_ids[:face_count]) or (line_ids[:line_count] == _NO_ELEMENT).any():
        return None
    # Overlay primitives never belong to a retained batch.
    if any((ids != _NO_ELEMENT).all() and len(ids) for ids in face_ids[face_count:]):
        return None
    if any(eid != _NO_ELEMENT and not line.annotation
           for eid, line in zip(line_ids[line_count:].tolist(), scene.lines[line_count:])):
        return None
    row_of = dict(zip(sorted(mesh.nodes), range(len(mesh.nodes))))
    shells, corners, index = [], [], 0
    while index < face_count and scene.faces[index].polygon_node_ids is not None:
        patch = scene.faces[index]
        widths = {len(nodes) for nodes in patch.polygon_node_ids}
        if (len(patch.polygon_node_ids) != len(patch.polygons)
                or any(len(a) != len(b) for a, b in zip(patch.polygon_node_ids, patch.polygons))):
            return None
        shells.append((index, len(patch.polygons), widths.pop() if len(widths) == 1 else tuple(map(len, patch.polygons))))
        corners.extend(patch.polygon_node_ids)
        index += 1
    beam_nodes, grouped = [], {}
    line_index = 0
    for edge_id, element_ids in sorted(mesh.elements_of_edge.items()):
        frame = None
        for element_id in element_ids:
            if element_id not in mesh.beams:
                continue
            if line_index >= line_count:
                return None
            line = scene.lines[line_index]
            nodes = line.point_node_ids
            if (int(line_ids[line_index]) != int(element_id) or line.annotation or nodes is None or len(nodes) != 2
                    or tuple(map(int, mesh.beams[element_id])) != tuple(nodes)):
                return None
            beam_nodes.append(nodes)
            if line.width == 1:                 # a drawn section narrows its centre line
                if index >= face_count:
                    return None
                section = project.beam_section_of(edge_id)
                if not scenes._can_prepare_beam_section(section):
                    return None
                if frame is None:
                    frame = np.asarray(project.beam_section_frame(edge_id)[2], dtype=float)
                    shape = _section_corners(section)
                patch = scene.faces[index]
                if (frame.shape != (3,) or not len(shape) or len(patch.polygons) != 6 * len(shape)
                        or not (face_ids[index] == element_id).all()):
                    return None
                group = grouped.setdefault(shape.tobytes(), (shape, [], [], []))
                group[1].append(frame); group[2].append(line_index); group[3].append(index)
                index += 1
            elif sections and edge_id in project.edge_sections:
                return None
            line_index += 1
    if index != face_count or line_index != line_count:
        return None
    try:
        shell_rows = np.fromiter(map(row_of.__getitem__, chain.from_iterable(corners)), dtype=np.intp)
        beam_rows = np.fromiter(map(row_of.__getitem__, chain.from_iterable(beam_nodes)), dtype=np.intp).reshape(-1, 2)
    except KeyError:
        return None
    sections = [(shape, np.asarray(z), np.asarray(beams, dtype=np.intp), faces) for shape, z, beams, faces in grouped.values()]
    # Keep structure only: the displayed scene and its values stay the viewport's.
    kept = scene.copy()
    kept.result_field = None
    kept._element_index = scene._element_index
    template = FrameTemplate(kept, layout, shells, shell_rows, beam_rows, sections, line_count, [])
    if not _locate_batches(template, face_ids, line_ids):
        return None
    _drop_coordinates(template, face_count)
    return template


def _structure_of(mesh):
    return type(mesh), {item.name: getattr(mesh, item.name) for item in fields(mesh)
                        if item.name not in ("positions", "element_scalars", "node_scalars")}


def _drop_coordinates(template, face_count):
    """Release the first frame: every frame computes its own coordinates."""
    scene, layout, blanks = template.scene, template.layout, {}

    def blank_of(size):
        if size not in blanks:
            blanks[size] = np.broadcast_to(np.zeros(3), (size, 3))
        return blanks[size]

    def blank(points):
        return blank_of(len(points))

    def blanked(polygons):
        # Polygons of one width share one read-only view, as they did by size.
        sizes = set(map(len, polygons))
        if len(sizes) == 1:
            return [blank_of(sizes.pop())] * len(polygons)
        return list(map(blank, polygons))

    for index in range(face_count):
        patch = scene.faces[index]
        scene.faces[index] = replace(patch, polygons=blanked(patch.polygons))
    for index in range(template.lines):
        line = scene.lines[index]
        scene.lines[index] = replace(line, points=blank(line.points))
    template.batches = [(*_structure_of(mesh), options) for mesh, options in layout.batches]
    template.edges = [_structure_of(mesh) for mesh in layout.edges]
    template.layout = replace(layout, batches=None, edges=None)


def _primitives(template, positions):
    """Shell vertices, section vertices and beam points of one frame."""
    shells = positions[template.shell_rows]
    beams = positions[template.beam_rows]
    sections = []
    for corners, reference_z, members, _faces in template.sections:
        made = _section_vertices(beams[members], corners, reference_z)
        if made is None:
            return None
        sections.append(made)
    return shells, sections, beams


def _joined(shells, sections, beams):
    return np.concatenate([part.reshape(-1, 3) for part in (shells, *sections, beams)])


def _locate_batches(template, face_ids, line_ids):
    """Find each retained vertex among the frame's primitives, then prove it."""
    scene, layout = template.scene, template.layout
    spans = {}
    start = 0
    for index, count, width in template.shells:
        size = count * width if type(width) is int else sum(width)
        spans[index] = np.arange(start, start + size); start += size
    for corners, _z, members, faces in template.sections:
        size = len(corners) * 24
        for index in faces:
            spans[index] = np.arange(start, start + size); start += size
    lines = np.arange(start, start + 2 * template.lines).reshape(-1, 2)
    placed = layout.members
    if placed is None or len(placed) != len(layout.batches):
        return False
    for kind, members in placed:
        rows = [spans.get(i) if kind == 'face' else lines[i] if i < len(lines) else None for i in members]
        if not rows or any(row is None for row in rows):
            return False
        template.batch_rows.append(np.concatenate(rows))
    drawn = [np.concatenate([np.asarray(p, dtype=float).reshape(-1, 3) for p in scene.faces[i].polygons])
             for i, _count, _width in template.shells]
    drawn += [np.concatenate(scene.faces[i].polygons) for _c, _z, _m, faces in template.sections for i in faces]
    drawn += [np.asarray(line.points, dtype=float) for line in scene.lines[:template.lines]]
    if not drawn:
        return False
    vertices = np.concatenate(drawn)
    return len(vertices) == start + 2 * template.lines and all(
        np.array_equal(vertices[rows], mesh.positions)
        for rows, (mesh, _options) in zip(template.batch_rows, layout.batches))


def redraw(template, field, positions, *, metadata, colouring):
    """The canonical scene and retained batches of another frame, or ``None``."""
    old, layout = template.scene, template.layout
    mesh = old.result_mesh
    range_, palette, legend = metadata
    factor, low, high = colouring
    segments = _decoded_ramp(palette)
    connectivity = _native_connectivity(mesh)
    if segments is None or connectivity is None or not np.isfinite((*range_, *colouring)).all():
        return None
    retained = (None, None, tuple(arrays["element_ids"] for _kind, arrays, _options in template.batches), mesh)
    colours = _prepare_native(field, old, retained, low, high, segments, connectivity, False, factor)
    primitives = _primitives(template, positions)
    if colours is None or primitives is None:
        return None
    _none, (face_colours, line_colours) = colours
    shells, sections, beams = primitives
    vertices = _joined(shells, sections, beams)
    scene = _private_overlay(old, len(template.shells) + sum(len(faces) for *_rest, faces in template.sections), template.lines)
    colour_of = dict(face_colours)
    start = 0
    for index, count, width in template.shells:
        if type(width) is int:
            block = shells[start:start + count * width].reshape(count, width, 3)
            polygons = list(block); start += count * width
        else:
            polygons = []
            for size in width:
                polygons.append(shells[start:start + size]); start += size
        scene.faces[index] = replace(old.faces[index], polygons=polygons, colors=colour_of[index],
                                     **_own_records(old.faces[index]))
    for (_corners, _z, _members, faces), made in zip(template.sections, sections):
        for index, block in zip(faces, made):
            scene.faces[index] = replace(old.faces[index], polygons=list(block), colors=colour_of[index],
                                         **_own_records(old.faces[index]))
    for (index, colour), points in zip(line_colours, beams):
        scene.lines[index] = replace(old.lines[index], points=points, color=colour)
    scene.legend = legend
    scene.result_field = field
    scene.result_colormap = palette
    scene.result_scalar_range = range_
    # Owner records are shared with the template, so its element index holds.
    scene._element_index = old._element_index
    batches, edges, edge_index = [], [], 0
    for batch_index, ((kind, arrays, options), rows) in enumerate(zip(template.batches, template.batch_rows)):
        points = vertices[rows]
        node_ids = None if layout.node_maps is None else layout.node_maps[batch_index]
        by_node = not field.per_element and node_ids is not None
        batches.append((kind(
            **arrays, positions=points,
            element_scalars=None if by_node else scalar_values(field, mesh, arrays["element_ids"]),
            node_scalars=np.asarray([field.node_values.get(node, np.nan) for node in node_ids], dtype=np.float32) if by_node else None),
            dict(options, scalar_range=range_, colormap=palette)))
        if layout.members[batch_index][0] == 'face':
            edge_kind, edge_arrays = template.edges[edge_index]
            edges.append(edge_kind(**edge_arrays, positions=points)); edge_index += 1
    digest = hashlib.sha256(layout.topology)
    for batch, _options in batches:
        _digest_value(digest, batch.positions)
    remaining = _private_overlay(layout.remaining)
    remaining.legend = legend
    remaining.result_colormap, remaining.result_scalar_range = palette, range_
    scene._prepared_result_batches = (digest.digest(), batches, remaining, edges, layout.node_maps)
    scene._retained_topology_key = layout.topology
    # A layout for the canonical route holds the coordinates now displayed.
    scene._retained_frame_layout = replace(layout, batches=_structure(batches), edges=edges)
    return scene


def _own_records(patch):
    """Copies of the lists that a drawn patch would otherwise share with others."""
    return {name: list(value) for name in ("polygon_owners", "polygon_visibility_owners", "polygon_node_ids", "outline_groups")
            if (value := getattr(patch, name)) is not None}


def _private(item):
    """An overlay record that shares no list or array with the one given."""
    made = copy(item)
    for name, value in vars(item).items():
        if isinstance(value, np.ndarray):
            made.__dict__[name] = value.copy()
        elif isinstance(value, list):
            made.__dict__[name] = [part.copy() if isinstance(part, np.ndarray) else part for part in value]
    return made


def _private_overlay(scene, faces=0, lines=0):
    """A copy whose records after the first ``faces`` and ``lines`` are its own."""
    made = scene.copy()
    made.faces[faces:] = map(_private, made.faces[faces:])
    made.lines[lines:] = map(_private, made.lines[lines:])
    for name in ("points", "arrows", "spheres"):
        setattr(made, name, list(map(_private, getattr(made, name))))
    return made


def _connectivity(mesh):
    """What the template's vertex rows were derived from; the mesh may be edited."""
    native = _native_connectivity(mesh)
    return None if native is None else (
        *map(dict, native), list(mesh.nodes), *({key: tuple(ids) for key, ids in groups.items()}
                                               for groups in (mesh.elements_of_face, mesh.elements_of_edge)))


class FrameScene:
    """The prepared scene of one displayed result, captured when first moved."""

    def __init__(self, key, view, project, scene, base, *, sections):
        self.key, self.view, self.mesh = key, view, scene.result_mesh
        self.loaded = None  # values read for a frame that must be rebuilt
        # Its values are published, and charged, by the viewport alone.
        kept = _private_overlay(scene, *base[:2])
        kept.result_field = None
        for index in range(base[0]):
            patch = kept.faces[index]
            kept.faces[index] = replace(patch, colors=[scenes.COLOR_MESH_FILL] * len(patch.colors), **_own_records(patch))
        for index in range(base[1]):
            kept.lines[index] = replace(kept.lines[index], color=scenes.COLOR_BEAM)
        layout = scene._retained_frame_layout
        if layout.remaining is not None:
            layout = replace(layout, remaining=_private_overlay(layout.remaining))
        self._source = (project, kept, layout, base, sections)
        self._connectivity = _connectivity(scene.result_mesh)
        self._template = None

    def move(self, dataset, field_key, mesh, *, frame, component, scale, limits, colormap, display_units, cancel=None):
        def proceed():
            if cancel is not None and cancel.is_set():
                raise RequestCancelled("frame preparation cancelled")

        field, descriptor = scenes.read_persisted_display_field(dataset, field_key, frame=frame, component=component)
        proceed()  # a newer request waits for this worker
        if not plain_arithmetic():
            self.loaded = field, descriptor, None
            return None
        if self._source is not None:
            project, scene, layout, base, sections = self._source
            self._source = None
            self._template = capture(project, scene, layout, base, sections=sections)
        template = self._template
        if template is None or template.scene.result_mesh is not mesh or self._connectivity != _connectivity(mesh):
            self.loaded = field, descriptor, None
            return None
        positions = scenes.persisted_display_positions(dataset, mesh, field_key, descriptor, frame=frame, scale=scale)
        proceed()
        metadata = scenes.persisted_display_metadata(
            field, descriptor, component, limits=limits, display_units=display_units, colormap=colormap)
        scene = redraw(template, field, positions, metadata=metadata,
                       colouring=scenes.display_scaling(field, limits, display_units))
        if scene is None:
            self.loaded = field, descriptor, positions
        return scene
