"""Bounded display connectivity for repeated views of a plain shell mesh.

Only immutable connectivity and pick records survive a call. Coordinates are
gathered from the current mesh even on a cache hit. Changed group membership,
mesh record ID or node ordering requires a new layout. Mesh adapters and custom
data continue through build_mesh_scene without speculative corner lookups.
"""
from dataclasses import dataclass
from operator import is_
from hashlib import sha256
import numpy as np

from anygeometry.model import GeometryModel
from anymesher.mesh import Mesh

from ..model.project import Project
from ..ui.scene import Scene, _mesh_face_ref, _mesh_shell_groups, _mesh_shell_patch, _shell_owners


_LIMIT = 65536
_CORNERS = Mesh.corners_of
_SHELLS = Mesh.shells


def _integers(values):
    return all(type(key) is int for key in values)


def _native_groups(project, mesh):
    """Snapshot the mutable group lists, including missing/ungrouped owners."""
    if (type(project) is not Project or type(project.geometry) is not GeometryModel
            or type(mesh) is not Mesh or 'corners_of' in vars(mesh)
            or Mesh.corners_of is not _CORNERS or Mesh.shells is not _SHELLS
            or type(mesh.beams) is not dict or mesh.beams
            or type(mesh.elements_of_edge) is not dict or mesh.elements_of_edge
            or any(type(items) is not dict for items in
                   (mesh.quads, mesh.tris, mesh.nodes, mesh.elements_of_face))
            or not 0 < len(mesh.quads) + len(mesh.tris) <= _LIMIT
            or not 0 < len(mesh.nodes) <= 4 * _LIMIT or len(mesh.elements_of_face) > _LIMIT):
        return None
    record = getattr(mesh, "_anyfem_mesh_record_id", None)
    if record is not None and type(record) is not str:
        return None
    if not all(map(_integers, (mesh.quads, mesh.tris, mesh.nodes, mesh.elements_of_face))):
        return None
    groups = []
    count = 0
    for face, elements in mesh.elements_of_face.items():
        if type(elements) not in (tuple, list):
            return None
        count += len(elements)
        if count > _LIMIT or not _integers(elements):
            return None
        groups.append((face, tuple(elements), face in project.geometry.faces))
    return record, groups


@dataclass
class ShellLayout:
    groups: tuple
    nodes: tuple
    connectivity: tuple
    patches: list
    density: tuple | None = None

    def matches(self, mesh, groups):
        # An equal value could be a mutable list or override integer conversion.
        # Reuse only the very same tuples of plain ints that capture inspected.
        return (groups == self.groups and self.nodes == tuple(mesh.nodes)
                and all(keys == tuple(source) and all(map(is_, rows, source.values()))
                        for (keys, rows), source in zip(self.connectivity, (mesh.quads, mesh.tris))))

    @classmethod
    def capture(cls, project, mesh, groups):
        for source in (mesh.quads, mesh.tris):
            if any(type(row) is not tuple or len(row) > 9 or not _integers(row)
                   for row in source.values()):
                return None
        nodes = tuple(mesh.nodes)
        row = dict(zip(nodes, range(len(nodes))))
        connectivity = tuple((tuple(source), tuple(source.values())) for source in (mesh.quads, mesh.tris))
        record, _ = groups
        patches = []
        total = 0
        for face_id, elements in _mesh_shell_groups(mesh):
            ref = _mesh_face_ref(project, face_id)
            total += len(elements)
            if total > _LIMIT:
                return None
            corners = [mesh.corners_of(element) for element in elements]
            width = len(corners[0])
            if width not in (3, 4) or any(len(ids) != width for ids in corners):
                return None
            indices = np.fromiter((row[node] for ids in corners for node in ids),
                                  dtype=np.intp, count=len(elements) * width)
            owners = tuple(_shell_owners(ref, element, record) for element in elements)
            patches.append((ref, indices.reshape(-1, width), owners))
        return cls(groups, nodes, connectivity, patches)

    def scene(self, positions):
        scene = Scene(show_element_edges=True)
        for ref, indices, owners in self.patches:
            # Fancy indexing owns new storage. Neither old frames nor consumers
            # of this frame can mutate the mesh or the next set of polygons.
            polygons = list(positions[indices])
            scene.faces.append(_mesh_shell_patch(ref, polygons, list(owners)))
        return scene

    def sizes(self, positions):
        """At most one set of sizes, bound to all coordinates of this layout."""
        from .colour_modes import _shell_sizes

        signature = sha256(positions).digest()
        if self.density is not None and self.density[0] == signature:
            return self.density[1]
        sizes = []
        # Never memoize exceptional arithmetic. Let the normal colour path
        # handle it under the caller's floating-point error policy.
        try:
            with np.errstate(all="raise"):
                for _, indices, _ in self.patches:
                    current = []
                    for start in range(0, len(indices), 4096):
                        current.extend(_shell_sizes(positions[indices[start:start + 4096]]))
                    if not np.isfinite(current).all():
                        return None
                    sizes.append(current)
        except FloatingPointError:
            return None
        self.density = signature, sizes
        return sizes


def shell_scene(project, mesh, previous, *, density=False):
    groups = _native_groups(project, mesh)
    if groups is None:
        return None, None
    values = list(mesh.nodes.values())
    if any(type(p) is not np.ndarray or p.shape != (3,) or p.dtype != np.float64
           or p.dtype.metadata is not None for p in values):
        return None, None
    if previous is None or not previous.matches(mesh, groups):
        previous = ShellLayout.capture(project, mesh, groups)
    if previous is None:
        return None, None
    positions = np.asarray(values)
    scene = previous.scene(positions)
    if density:
        from .colour_modes import colour_shell_sizes
        sizes = previous.sizes(positions)
        if sizes is None:
            return None, None
        scene = colour_shell_sizes(scene, project, mesh, sizes)
    return scene, previous
