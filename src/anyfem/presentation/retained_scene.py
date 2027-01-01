"""Conservative reuse of unchanged scene submissions through public viewer APIs.

Coordinates remain mutable at the scene boundary, so identity alone is unsafe.
Hash all displayed payloads rather than retaining another copy of their arrays.
An invisible, empty mesh handle witnesses the lifetime of the canvas contents:
the viewer removes it on clear, including clears performed outside this adapter.
"""
import hashlib
import io
import pickle
import struct
from dataclasses import dataclass, field, fields, replace
from operator import is_

import numpy as np

from anygeometry.entities import EntityRef
from ..selection import MeshEntityRef
from .scene import Arrow, FacePatch, PointMarker, Polyline, Sphere
from .visualization import VisualizationStyle


_IDENTITY_FIELDS = {
    cls: (cls.__module__ + "." + cls.__qualname__, tuple(field.name for field in fields(cls)))
    for cls in (EntityRef, MeshEntityRef, Arrow, FacePatch, PointMarker,
                Polyline, Sphere, VisualizationStyle)
}
_NUMPY_SCALARS = frozenset(np.sctypeDict.values())


def _polygon_identity(polygons):
    """Hash every polygon byte without serializing each tiny array separately.

    Blocks are transient and bounded to 8 MiB (a larger single polygon is
    hashed directly). Array subclasses stay on the conservative refusal path.
    This is content identity, never an identity-only cache of mutable arrays.
    """
    if type(polygons) not in (list, tuple):
        raise TypeError("unsupported polygon sequence")
    blocks = []
    start = 0
    while start < len(polygons):
        first = polygons[start]
        if type(first) is not np.ndarray or first.dtype.hasobject:
            raise TypeError("unsupported polygon array")
        dtype, shape = first.dtype, first.shape
        if (dtype.kind not in "biuf" or dtype.fields is not None
                or dtype.subdtype is not None or dtype.itemsize > 8):
            # Structured and extended-precision arrays may contain padding
            # that concatenation need not preserve. Keep the original
            # per-array reducer and its complete byte identity for this field.
            return polygons
        limit = max(1, min(4096, (8 * 1024 * 1024) // max(1, first.nbytes)))
        stop = start + 1
        while stop < min(len(polygons), start + limit):
            item = polygons[stop]
            if (type(item) is not np.ndarray or item.dtype != dtype
                    or item.shape != shape):
                break
            stop += 1
        if stop == start + 1 or not shape:
            # Scalar arrays cannot concatenate along axis zero.
            data = np.ascontiguousarray(first)
            stop = start + 1
        else:
            # Concatenate may otherwise preserve Fortran layout, which cannot
            # be exposed as one byte memoryview. Allocate the bounded block
            # explicitly in C order, avoiding a second normalization copy.
            data = np.empty((shape[0] * (stop - start), *shape[1:]), dtype=dtype)
            np.concatenate(polygons[start:stop], axis=0, out=data)
        raw = memoryview(data).cast("B") if data.size else b""
        blocks.append((dtype.descr, shape, stop - start,
                       hashlib.sha256(raw).digest()))
        start = stop
    return ("polygon-array-blocks", type(polygons).__name__, tuple(blocks))


class _IdentityPickler(pickle.Pickler):
    """Serialize known draw data, never trust an external object's reducer."""

    def reducer_override(self, value):
        cls = type(value)
        if cls is np.ndarray:
            if value.dtype.hasobject:
                raise TypeError("object arrays cannot identify retained scene contents")
            array = np.ascontiguousarray(value)
            return tuple, (("array", array.dtype.descr, array.shape,
                            pickle.PickleBuffer(array)),)
        identity = _IDENTITY_FIELDS.get(cls)
        if identity is not None:
            name, attributes = identity
            payload = tuple(
                _polygon_identity(value.polygons)
                if cls is FacePatch and field == "polygons"
                else getattr(value, field)
                for field in attributes
            )
            return tuple, ((name, payload),)
        if cls in _NUMPY_SCALARS and not value.dtype.hasobject:
            return tuple, (("scalar", value.dtype.descr, value.tobytes()),)
        if value is tuple:
            # The sole reconstruction callable emitted above; never executed.
            return NotImplemented
        raise TypeError(f"unsupported retained scene identity: {cls.__name__}")


@dataclass(frozen=True)
class ShellKey:
    """Separate the mutable surface appearance from the complete draw identity."""
    content: tuple[bytes, bytes, VisualizationStyle]
    colors: tuple[str, ...]
    opacity: float
    legend: bytes
    # Only frozen references, never a mesh, scene, mutable owner list or coordinates.
    owner_rows: tuple = field(default=(), compare=False, repr=False)


@dataclass(frozen=True)
class _ShellOwners:
    digest: bytes
    rows: tuple
    binding_types: tuple
    table: object


def _same_rows(patches, snapshot):
    return (len(snapshot) == len(patches)
            and all(patch.ref is ref and len(rows) == len(patch.polygon_owners)
                    and all(map(is_, rows, patch.polygon_owners))
                    for patch, (ref, rows) in zip(patches, snapshot)))


def _ownership_digest(patches):
    bindings = []
    for patch in patches:
        # The compact representation is lossless for canonical mesh owners.
        # In particular, a different mesh record with the same numeric IDs
        # must invalidate both rendering and picking.
        owners = []
        for row in patch.polygon_owners:
            if type(row) is not tuple or len(row) not in (2, 3):
                return None
            element, face = row[-2:]
            if (type(element) is not MeshEntityRef or element.kind != "element"
                    or type(face) is not MeshEntityRef or face.kind != "element_face"
                    or (element.mesh_id is not None and type(element.mesh_id) is not str)
                    or (face.mesh_id is not None and type(face.mesh_id) is not str)
                    or face.id != (element.id, 0) or face.mesh_id != element.mesh_id
                    or (len(row) == 3 and row[0] is not patch.ref)):
                return None
            owners.append((len(row), element.id, element.mesh_id))
        bindings.append((patch.ref, owners))
    return _digest(bindings)


def _shell_key(viewport, scene):
    # Only the flat, single-style shell batch has a fixed correspondence
    # between the submitted polygons and retained fan triangles.
    if (not scene.show_element_edges or not scene.faces or not viewport._commercial_selection
            or not callable(getattr(viewport.canvas, "add_recolorable_faces", None))
            or not callable(getattr(viewport.canvas, "set_mesh_opacity", None))):
        return None
    from .viewport import SceneViewport
    if (type(viewport.visualization) is not VisualizationStyle
            or getattr(viewport._face_style, "__func__", None) is not SceneViewport._face_style
            or getattr(viewport._pick_binding, "__func__", None) is not SceneViewport._pick_binding
            or getattr(viewport._face_pick_binding, "__func__", None) is not SceneViewport._face_pick_binding):
        return None
    surfaces, colors = [], []
    for patch in scene.faces:
        if (type(patch) is not FacePatch or patch.grouped_pick or patch.wireframe
                or (patch.ref is not None and type(patch.ref) is not EntityRef)
                or patch.filled or patch.owners or patch.outline_groups is not None
                or patch.polygon_visibility_owners is not None or patch.polygon_node_ids is not None
                or type(patch.polygon_owners) is not list or type(patch.polygons) is not list
                or not patch.polygons or type(patch.colors) is not list
                or len(patch.polygons) != len(patch.colors)
                or len(patch.polygons) != len(patch.polygon_owners)
                or any(type(c) is not str for c in patch.colors)
                or any(type(p) is not np.ndarray or p.shape not in ((3, 3), (4, 3))
                       or p.dtype.kind not in "biuf" for p in patch.polygons)):
            return None
        surfaces.append((patch.outline, _polygon_identity(patch.polygons)))
        colors.extend(patch.colors)
    style = replace(viewport.visualization, surface_opacity=1.)
    # Qt controls round-trip equal string values with different sharing.
    # Compare the frozen style by value, independent of pickle memoization.
    content = _digest((surfaces, scene.lines, scene.points, scene.arrows, scene.spheres))
    # Appearance-only redraws and the mesh layout builder preserve the
    # immutable owner tuples. Check every list entry, including its order.
    current = getattr(viewport, "_retained_scene", None)
    previous = current[1] if current is not None else None
    packed = getattr(viewport, "_shell_owners", None)
    if isinstance(previous, ShellKey) and _same_rows(scene.faces, previous.owner_rows):
        ownership, rows = previous.content[1], previous.owner_rows
    elif packed is not None and _same_rows(scene.faces, packed.rows):
        # Returning from a different view can reuse the same bounded mapping.
        ownership, rows = packed.digest, packed.rows
    else:
        ownership = _ownership_digest(scene.faces)
        rows = ()
        if (ownership is not None and len(colors) <= 65536
                and all(p.ref is None or (type(p.ref.kind) is str and type(p.ref.id) is int)
                        for p in scene.faces)):
            rows = tuple((p.ref, tuple(p.polygon_owners)) for p in scene.faces)
    legend = _digest(scene.legend)
    if content is None or ownership is None or legend is None:
        return None
    return ShellKey((content, ownership, style), tuple(colors), viewport._face_style(scene.faces[0])[1], legend, rows)


def submit_shells(viewport, scene, key):
    """Keep the viewer's polygon packing, outlines, bindings and pick order."""
    from any3dview import PackedOwnerTable
    outline, opacity, lit = viewport._face_style(scene.faces[0])
    polygons = [polygon.copy() for patch in scene.faces for polygon in patch.polygons]
    binding_types = (viewport._selection_api["PickBinding"], viewport._selection_api["PickOwner"])
    cached = getattr(viewport, "_shell_owners", None)
    if cached is not None and cached.digest == key.content[1] and cached.binding_types == binding_types:
        owners = cached.table
    else:
        owners = PackedOwnerTable.from_owners(triangles=[
            viewport._face_pick_binding(patch, index) for patch in scene.faces
            for index in range(len(patch.polygons))])
    handle = viewport.canvas.add_recolorable_faces(
        polygons, colors=key.colors, bindings=owners, outline=outline,
        width=viewport.visualization.edge_width, opacity=opacity, lit=lit,
        tags=scene.faces[0].tag if len(scene.faces) == 1 else "")
    # Keep at most one bounded CPU mapping between modes. No hidden GPU
    # meshes, coordinates, result arrays or document references are retained.
    viewport._shell_owners = (_ShellOwners(key.content[1], key.owner_rows, binding_types, owners)
                              if len(polygons) <= 65536 else None)
    return handle


def restyle_shells(viewport, scene, handle, previous, key):
    if previous.colors != key.colors:
        colors = iter(key.colors)
        triangles = []
        for patch in scene.faces:
            for polygon in patch.polygons:
                triangles.extend([next(colors)] * (len(polygon) - 2))
        handle.update_face_colors(triangles)
    if previous.opacity != key.opacity:
        viewport.canvas.set_mesh_opacity(handle, key.opacity)
    if previous.legend != key.legend:
        viewport._draw_legend(scene)


def scene_key(viewport, scene):
    # Construction callbacks and formatters may change independently of scene
    # data. Rebuild those overlays normally. GPU result fields have their own
    # retained scalar/appearance update contract and must not enter this cache.
    if (scene.result_field is not None or viewport.construction_active
            or getattr(viewport, "_plane_preview", None) is not None
            or getattr(viewport, "_reference_plane_ids", ())
            or getattr(viewport, "plate_draft", None) is not None
            or not hasattr(viewport.canvas, "preselected_key")
            or not callable(getattr(viewport.canvas, "add_mesh_arrays", None))):
        return None
    shell = _shell_key(viewport, scene)
    if shell is not None:
        return shell
    return _digest((scene.faces, scene.lines, scene.points, scene.arrows,
                    scene.spheres, scene.legend, scene.show_element_edges, viewport.visualization,
                    viewport._commercial_selection))


def _digest(payload):
    digest = hashlib.sha256()
    buffers = []
    try:
        # C serialization encodes container lengths, types, ownership and array
        # dtype/shape without a Python call for every scalar. Protocol 5 exposes
        # contiguous NumPy storage as buffers, avoiding a second geometry copy.
        # This is an in-memory identity only: never persist or unpickle it.
        stream = io.BytesIO()
        _IdentityPickler(stream, protocol=5, buffer_callback=buffers.append).dump(payload)
        metadata = stream.getbuffer()
    except (TypeError, AttributeError, pickle.PicklingError):
        # Third-party payloads remain drawable through the uncached route.
        return None
    digest.update(struct.pack("!Q", len(metadata)))
    digest.update(metadata)
    for buffer in buffers:
        data = buffer.raw()
        digest.update(struct.pack("!Q", data.nbytes))
        digest.update(data)
    return digest.digest()


def lifetime_guard(canvas):
    from any3dview import MeshArrays

    handle = canvas.add_mesh_arrays(
        MeshArrays(np.empty((0, 3)), np.empty((0, 3), dtype=np.uint32)),
        pickable=False,
    )
    if handle is None or not callable(getattr(handle, "set_visible", None)):
        return None
    handle.set_visible(False)
    return handle
