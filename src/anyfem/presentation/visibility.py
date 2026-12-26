"""Transient display visibility; no project or solver inputs are modified."""
from dataclasses import replace


class SelectionVisibility:
    def __init__(self):
        self.hidden = set()

    @staticmethod
    def key(ref):
        return ref.kind, ref.id

    def is_hidden(self, ref):
        return ref is not None and self.key(ref) in self.hidden

    def set_hidden(self, refs, hidden=True):
        keys = {self.key(ref) for ref in refs}
        if hidden:
            self.hidden.update(keys)
        else:
            self.hidden.difference_update(keys)

    def filter_scene(self, scene):
        """Filter draw/pick payloads together, retaining cached source arrays."""
        result = scene.copy()
        if not self.hidden:
            return result
        result.faces = []
        for patch in scene.faces:
            groups = patch.polygon_visibility_owners
            if groups is None:
                groups = patch.polygon_owners
            if groups is None:
                # Every polygon has the same owners. As in Scene.copy, keep
                # the source record unless the primary tag needs replacing.
                if len(patch.polygons) == 0 or any(map(self.is_hidden, patch.owners_for_polygon(0))):
                    continue
                if self.is_hidden(patch.ref):
                    patch = replace(patch, ref=next(iter(patch.owners), None))
                result.faces.append(patch)
                continue
            keep = [i for i, group in enumerate(groups) if not any(map(self.is_hidden, group))]
            if not keep:
                continue
            owners = tuple(ref for ref in patch.owners if not self.is_hidden(ref))
            polygon_owners = None if patch.polygon_owners is None else [
                tuple(ref for ref in patch.polygon_owners[i] if not self.is_hidden(ref)) for i in keep]
            visibility_owners = None if patch.polygon_visibility_owners is None else [
                patch.polygon_visibility_owners[i] for i in keep]
            ref = patch.ref
            if self.is_hidden(ref):
                ref = next(iter(owners), None)
            result.faces.append(replace(patch, ref=ref, owners=owners,
                polygons=[patch.polygons[i] for i in keep],
                polygon_node_ids=None if patch.polygon_node_ids is None else [patch.polygon_node_ids[i] for i in keep],
                colors=[patch.colors[i] for i in keep], polygon_owners=polygon_owners,
                polygon_visibility_owners=visibility_owners,
                outline_groups=None if patch.outline_groups is None else [patch.outline_groups[i] for i in keep]))
        for name in ('lines', 'points'):
            setattr(result, name, [item for item in getattr(scene, name)
                if not self.is_hidden(item.ref) and not any(map(self.is_hidden, item.owners))
                and not (getattr(item, 'hidden_with', ()) and all(map(self.is_hidden, item.hidden_with)))])
        return result
