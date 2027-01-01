"""Worker-side retained frame preparation through canonical scene services."""
from dataclasses import dataclass,replace
from types import SimpleNamespace
import hashlib
import os
from operator import attrgetter, itemgetter
import numpy as np
from .retained_results import prepare, _collect_primitives, _digest_value, scalar_values


@dataclass
class FrameLayout:
    schema: object
    topology: bytes
    batches: object
    edges: object
    source_mesh: object
    node_maps: object = None
    members: object = None     # per batch: kind and the scene faces/lines it draws
    remaining: object = None


def snapshot(viewport):
    """Copy display policy only; worker never reads Qt widgets or mutable canvas."""
    from .viewport import SceneViewport
    if (getattr(getattr(viewport,'_face_style',None),'__func__',None) is not SceneViewport._face_style
            or getattr(getattr(viewport,'_pick_binding',None),'__func__',None) is not SceneViewport._pick_binding):return None
    from types import MethodType
    view=SimpleNamespace(_visualization=viewport.visualization,visualization=viewport.visualization,
        _commercial_selection=viewport._commercial_selection,_selection_api=dict(viewport._selection_api or {}))
    view._face_style=MethodType(SceneViewport._face_style,view)
    view._pick_binding=MethodType(SceneViewport._pick_binding,view)
    return view


_POINTS, _ELEMENT, _OWNERS, _NODES, _SHAPE = itemgetter(0), itemgetter(1), itemgetter(2), itemgetter(3), attrgetter('shape')


def _schema(view, scene, groups, remaining):
    saved = remaining.legend
    remaining.legend = None
    try:
        digest = hashlib.sha256()
        _digest_value(digest, remaining)
    finally:
        remaining.legend = saved
    # The same (element, owners, shape, nodes) rows, gathered in C per primitive.
    rows = tuple((key, tuple(zip(map(_ELEMENT, items), map(tuple, map(_OWNERS, items)),
                                 map(_SHAPE, map(_POINTS, items)), map(_NODES, items))))
                 for key, items in groups.items())
    return id(scene.result_mesh), view.visualization, view._commercial_selection, rows, digest.digest()


def _structure(batches):
    """The batches without one frame's values, which the viewport owns and charges."""
    return [(replace(mesh,element_scalars=None,node_scalars=None),options) for mesh,options in batches]


def _only_opacity_changed(before, after):
    """A new drawing may reuse the CPU layout, never the old display token."""
    source, style, selection, groups, overlay = before
    new_source, new_style, new_selection, new_groups, new_overlay = after
    if (source != new_source or selection != new_selection or overlay != new_overlay
            or len(groups) != len(new_groups) or style.surface_opacity == new_style.surface_opacity
            or replace(style, surface_opacity=new_style.surface_opacity) != new_style):
        return False
    for (key, members), (new_key, new_members) in zip(groups, new_groups):
        if members != new_members:
            return False
        if key != new_key and not (key[0] == new_key[0] == 'face'
                                   and key[1] == new_key[1] and key[3] == new_key[3]):
            return False
    return True


def prepare_frame(view,scene,previous=None):
    if scene.result_field is None or scene.result_mesh is None:return None
    collected = _collect_primitives(view, scene)
    groups, remaining, members = collected
    schema = _schema(view, scene, groups, remaining)
    same = previous is not None and schema == previous.schema
    if (previous is None or len(groups) != len(previous.batches)
            or not (same or _only_opacity_changed(previous.schema, schema))):
        prepared=prepare(view,scene,_collected=collected)
        if prepared is None:return None
        # Later frames recognise this layout by comparing ``schema``; the key
        # only has to differ from that of every other layout.
        layout=FrameLayout(schema,os.urandom(32),_structure(prepared[1]),prepared[3],scene.result_mesh,prepared[4] if len(prepared)>4 else None,
                           members,prepared[2])
    else:
        topology = previous.topology if same else os.urandom(32)
        batches=[];edges=[];edge_index=0
        for batch_index,((key,items),(old,options)) in enumerate(zip(groups.items(),previous.batches)):
            # One-point polylines have a style and owner but no segments.
            positions = (np.asarray(np.concatenate([item[0] for item in items]), dtype=np.float64)
                         if items else np.empty((0, 3), dtype=np.float64))
            node_ids=None if previous.node_maps is None else previous.node_maps[batch_index]
            node_values=None if scene.result_field.per_element or node_ids is None else np.asarray([scene.result_field.node_values.get(node,np.nan) for node in node_ids],dtype=np.float32)
            values=scalar_values(scene.result_field,scene.result_mesh,old.element_ids) if node_values is None else None
            mesh=replace(old,positions=positions,element_scalars=values,node_scalars=node_values)
            appearance=dict(options,scalar_range=scene.result_scalar_range,colormap=scene.result_colormap)
            batches.append((mesh,appearance))
            if key[0]=='face':
                appearance["opacity"]=key[2]
                edges.append(replace(previous.edges[edge_index],positions=positions));edge_index+=1
        digest=hashlib.sha256(topology)
        for mesh,options in batches:_digest_value(digest,mesh.positions)
        prepared=(digest.digest(),batches,remaining,edges,previous.node_maps)
        layout=FrameLayout(schema,topology,_structure(batches),edges,scene.result_mesh,previous.node_maps,members,remaining)
    scene._prepared_result_batches=prepared
    scene._retained_topology_key=layout.topology
    scene._retained_frame_layout=layout
    return prepared
