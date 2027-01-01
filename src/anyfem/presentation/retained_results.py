"""Retained display batches for the application's existing result scenes.

Nodal fields retain the historical, explicit element-mean display reduction.
The source Field remains unchanged for probes and export.
"""
import hashlib
import math
import struct
from dataclasses import fields, is_dataclass, replace
from itertools import islice, chain, repeat
from types import MappingProxyType
from uuid import UUID
import numpy as np
from ..ui.visualization import LINE_STYLE_FIELDS
from anygeometry.entities import EntityRef
from ..selection import MeshEntityRef
from ..ui.scene import _ramp_color as _REFERENCE_RAMP_COLOR, _blend as _REFERENCE_BLEND, FacePatch as _REFERENCE_PATCH

_REFERENCE_RAMP_CODE = _REFERENCE_RAMP_COLOR.__code__
_REFERENCE_BLEND_CODE = _REFERENCE_BLEND.__code__
_REFERENCE_ARRAY, _REFERENCE_CLIP = np.array, np.clip


def _digest_value(digest, value):
    """Exact scene geometry/style bytes; never NumPy's abbreviated repr."""
    if isinstance(value, np.ndarray):
        digest.update(b'array'+value.dtype.str.encode()+str(value.shape).encode())
        flat=np.ascontiguousarray(value).reshape(-1)
        # In slices: a copy of a large vertex buffer is not needed.
        for start in range(0,len(flat),131072):digest.update(flat[start:start+131072].tobytes())
    elif isinstance(value, UUID):digest.update(b'uuid:'+value.bytes)
    elif is_dataclass(value):
        digest.update(type(value).__qualname__.encode())
        for item in fields(value):
            if item.name in {'legend','result_field','result_mesh','result_colormap','result_scalar_range'}:continue
            digest.update(item.name.encode());_digest_value(digest,getattr(value,item.name))
    elif isinstance(value, dict):
        for key in sorted(value):_digest_value(digest,key);_digest_value(digest,value[key])
    elif isinstance(value, (tuple,list)):
        if type(value) in (tuple,list) and len(value)>8 and set(map(type,value)) in ({int},{str}):
            # Long key columns: one exact, self-delimiting text.
            digest.update(b"column:"+repr(list(value)).encode()+b";")
            return
        digest.update(b"sequence:"+str(len(value)).encode()+b"[")
        for item in value:_digest_value(digest,item)
        digest.update(b"]")
    elif isinstance(value,(float,np.floating)):digest.update(struct.pack('!d',float(value)))
    elif isinstance(value,(str,bytes,int,np.integer,bool,type(None))):digest.update(type(value).__name__.encode()+b":"+repr(value).encode()+b";")
    else:raise TypeError(f'unsupported retained scene identity: {type(value).__name__}')


def geometry_style_key(style):
    """Only controls that change result geometry belong in its workflow key."""
    return tuple((item.name, getattr(style,item.name)) for item in fields(style)
                 if item.name not in APPEARANCE_FIELDS)


APPEARANCE_FIELDS = frozenset({'background','render_mode','surface_opacity',
    'edge_color','edge_width','show_legend','legend_font_size','legend_width',
    'result_colormap','show_model_lines','antialiasing','lighting','background_gradient','feature_edges',
    'ambient_occlusion','ao_strength','ao_radius'}) | LINE_STYLE_FIELDS


def snapshot_appearance_field(field):
    """Freeze the displayed values, rather than cache a mutable field identity."""
    from types import MappingProxyType
    return replace(field, node_values=MappingProxyType(dict(field.node_values)),
                   element_values=MappingProxyType(dict(field.element_values)))


def element_id(owners):
    for owner in owners:
        if getattr(owner,"kind",None)=="element":return int(owner.id)
    return None


def _decoded_ramp(palette):
    """Call-local native RGB stops; unusual palettes retain scene conversion."""
    from ..ui import scene
    if (scene._ramp_color is not _REFERENCE_RAMP_COLOR or scene._blend is not _REFERENCE_BLEND
            or _REFERENCE_RAMP_COLOR.__code__ is not _REFERENCE_RAMP_CODE
            or _REFERENCE_BLEND.__code__ is not _REFERENCE_BLEND_CODE
            or scene.np is not np
            or np.array is not _REFERENCE_ARRAY or np.clip is not _REFERENCE_CLIP):return None
    if type(palette) is not tuple or not 2<=len(palette)<=32:return None
    stops=[]
    for stop in palette:
        if type(stop) is not tuple or len(stop)!=2:return None
        position,color=stop
        if type(position) is not float or not math.isfinite(position):return None
        if type(color) is not str or len(color)!=7 or color[0]!='#':return None
        if any(c not in '0123456789abcdefABCDEF' for c in color[1:]):return None
        if stops and position<=stops[-1][0]:return None
        stops.append((position,tuple(float(int(color[i:i+2],16)) for i in (1,3,5))))
    if stops[0][0]!=0. or stops[-1][0]!=1.:return None
    segments=[]
    for (low,start),(high,end) in zip(stops,stops[1:]):
        segments.append((low,high,high-low,start,tuple(b-a for a,b in zip(start,end))))
    return segments


def _decoded_color(position, segments):
    # Same float64 subtract/divide/multiply/add order as _ramp_color/_blend.
    value=min(max(float(position),0.),1.)
    for low,high,span,start,delta in segments:
        if value<=high:
            local=(value-low)/span
            channels=[int(min(max(a+d*local,0.),255.)) for a,d in zip(start,delta)]
            return '#{:02x}{:02x}{:02x}'.format(*channels)


def _native_connectivity(mesh):
    # Mesh.shells rebuilds {**quads, **tris} on every access. Its exact
    # native facade permits equivalent live dictionary lookups without a
    # copied map. Keep custom mesh/property behavior on the original path.
    from anymesher import Mesh
    if type(mesh) is Mesh and all(type(value) is dict for value in (mesh.tris,mesh.quads,mesh.beams)):
        return mesh.tris,mesh.quads,mesh.beams
    return None


_NO_ELEMENT = np.iinfo(np.int64).min
_CANONICAL_OWNERS = _REFERENCE_PATCH.owners_for_polygon


_PLAIN_OWNERS = (MeshEntityRef, EntityRef)


def _shared_owner(patch):
    """``(owners, element ID)`` shared by every polygon of ``patch``, else ``None``.

    Only an exact, non-empty FacePatch with the canonical owner method, no
    per-polygon owners, a built-in polygon list and a tuple of plain owner
    references qualifies: its owners cannot change while they are resolved.
    Every other patch is resolved polygon by polygon by the caller.
    """
    if (type(patch) is not _REFERENCE_PATCH or type(patch).owners_for_polygon is not _CANONICAL_OWNERS
            or 'owners_for_polygon' in vars(patch) or patch.polygon_owners is not None
            or type(patch.polygons) is not list or not patch.polygons):
        return None
    own, ref = patch.owners, patch.ref
    if (type(own) is not tuple or any(type(o) not in _PLAIN_OWNERS for o in own)
            or (ref is not None and type(ref) not in _PLAIN_OWNERS)):
        return None
    owners = patch.owners_for_polygon(0)
    return owners, element_id(owners)


def _scene_elements(scene):
    """Element IDs of every coloured primitive, kept with the scene.

    Resolving owners visits each polygon. The arrays are reused only while the
    very same owners and primitive counts are drawn; owner lists may be edited.
    """
    key=[(None if patch.polygon_owners is None else tuple(map(tuple,patch.polygon_owners)),tuple(patch.owners),patch.ref,len(patch.polygons))
         for patch in scene.faces]
    lines=[(tuple(line.owners),line.ref) for line in scene.lines]
    cached=scene.__dict__.get('_element_index')
    if cached is not None and cached[0]==key and cached[1]==lines:
        return cached[2],cached[3]
    faces=[]
    for patch in scene.faces:
        shared=_shared_owner(patch)
        if shared is not None:  # one owner tuple, resolved once
            eid=shared[1]
            faces.append(np.full(len(patch.polygons),_NO_ELEMENT if eid is None else eid,dtype=np.int64))
            continue
        ids=[element_id(patch.owners_for_polygon(i)) for i in range(len(patch.polygons))]  # every polygon is read
        faces.append(np.asarray([_NO_ELEMENT if eid is None else eid for eid in ids],dtype=np.int64))
    ids=[element_id(line.pick_owners) for line in scene.lines]
    line_ids=np.asarray([_NO_ELEMENT if eid is None else eid for eid in ids],dtype=np.int64)
    scene._element_index=(key,lines,faces,line_ids)
    return faces,line_ids


def _missing_color(mesh, eid):
    """A beam section without a value stays beam coloured, as when first drawn."""
    from ..ui.scene import COLOR_MESH_FILL, COLOR_BEAM
    native=_native_connectivity(mesh)
    if native is None:return COLOR_MESH_FILL
    tris,quads,beams=native
    return COLOR_BEAM if eid in beams and eid not in tris and eid not in quads else COLOR_MESH_FILL


_VALUE_BLOCK=65536
_SPECULATIVE=dict(all='ignore')  # the result is checked


def plain_arithmetic():
    """Whether the array routes may stand for the arithmetic of each element.

    They give the same values, but Python and numpy scalars, casts and arrays
    differ in which rounding they report. Where the caller asked numpy to do
    more than warn, or to report an underflow, the element routes are used.
    """
    settings=np.geterr()
    return settings['under']=='ignore' and set(settings.values())<={'ignore','warn'}


def _double_samples(field):
    """Whether every nodal mean is a float64 mean, whatever is averaged with it."""
    return field.per_element or set(map(type,field.node_values.values()))<={float,np.float64}


def _element_values(field, connectivity, ids):
    """Full-precision display value per element ID; NaN where unavailable.

    Infinite where the mean of finite samples overflowed, whatever came of it:
    such a field is left to the per-element route and its error settings.

    Same reductions as the per-element route: numpy means over each complete
    finite nodal set, computed in blocks of equal connectivity width.
    """
    if len(ids)>_VALUE_BLOCK:
        # Element by element the same values, with bounded working arrays.
        return np.concatenate([_element_values(field,connectivity,ids[start:start+_VALUE_BLOCK])
                               for start in range(0,len(ids),_VALUE_BLOCK)])
    keys=ids.tolist()
    if field.per_element:
        return np.fromiter(map(field.element_values.get,keys,repeat(np.nan)),dtype=np.float64,count=len(keys))
    tris,quads,beams=connectivity
    rows=[tris[eid] if eid in tris else quads[eid] if eid in quads else beams.get(eid,()) for eid in keys]
    widths=np.fromiter(map(len,rows),dtype=np.int64,count=len(rows))
    values=np.full(len(rows),np.nan)
    get=field.node_values.get
    for width in np.unique(widths).tolist():
        if not width:continue
        members=np.flatnonzero(widths==width)
        nodes=chain.from_iterable(rows[i] for i in members.tolist())
        samples=np.fromiter(map(get,nodes,repeat(np.nan)),dtype=np.float64,count=width*len(members)).reshape(-1,width)
        complete=np.isfinite(samples).all(axis=1)
        means=np.mean(samples[complete],axis=1)
        means[~np.isfinite(means)]=np.inf
        values[members[complete]]=means
    return values


def _ramp_strings(positions, segments):
    """Vector form of _decoded_color: identical float64 operations and order."""
    value=np.minimum(np.maximum(positions,0.),1.)
    channels=np.empty((len(value),3),dtype=np.uint8)
    low,high,span,start,delta=(np.asarray(column) for column in zip(*segments))
    # The first stop with value <= high owns the value.
    segment=np.searchsorted(high,value,side='left')
    local=(value-low[segment])/span[segment]
    for axis in range(3):
        channels[:,axis]=np.minimum(np.maximum(start[segment,axis]+delta[segment,axis]*local,0.),255.).astype(np.int64)
    text=channels.tobytes().hex()
    return ['#'+text[i:i+6] for i in range(0,len(text),6)]


def element_display_colors(field, mesh, palette, low, span, factor):
    """Colours of all elements with a value, as the per-element route draws them.

    ``None`` when the mesh, field or palette is not the plain native form.
    """
    connectivity=_native_connectivity(mesh)
    if (not plain_arithmetic() or connectivity is None or type(field.element_values) not in (dict,MappingProxyType)
            or type(field.node_values) not in (dict,MappingProxyType)
            or not all(type(x) in (float,np.float64) and math.isfinite(x) for x in (low,span,factor)) or not _double_samples(field)):return None
    segments=_decoded_ramp(palette)
    if segments is None:return None
    colors={};elements=chain(*connectivity)
    while True:
        try:ids=np.fromiter(islice(elements,_VALUE_BLOCK),dtype=np.int64)
        except OverflowError:return None  # IDs beyond 64 bits: element by element
        if not len(ids):return colors
        with np.errstate(**_SPECULATIVE):values=_element_values(field,connectivity,ids)
        # An overflowing mean saturates or is left out, by kind of element.
        if np.isinf(values).any():return None
        finite=np.isfinite(values)
        with np.errstate(**_SPECULATIVE):positions=(values[finite]*factor-low)/span
        if not np.isfinite(positions).all():return None
        colors.update(zip(ids[finite].tolist(),_ramp_strings(positions,segments)))


def _prepare_native(field, scene, retained, low, high, segments, connectivity, include_scalars, factor=1.):
    """Array route of prepare_warm_field for native meshes and decoded ramps.

    ``low``/``high`` are in units ``factor`` times those of the field.
    """
    from ..ui.scene import COLOR_BEAM
    if not plain_arithmetic() or not _double_samples(field) or not all(type(x) in (float,np.float64) for x in (low,high,factor)):return None
    try:face_ids,line_ids=_scene_elements(scene)
    except OverflowError:return None  # IDs beyond 64 bits: element by element
    batches=[np.asarray(ids,dtype=np.int64) for ids in retained[2]] if include_scalars else []
    parts=[*batches,*face_ids,line_ids]
    unique,inverse=np.unique(np.concatenate(parts),return_inverse=True)
    with np.errstate(**_SPECULATIVE):values=_element_values(field,connectivity,unique)
    if np.isinf(values).any():return None
    offsets=np.cumsum([0,*map(len,parts)])
    rows=[inverse[a:b] for a,b in zip(offsets,offsets[1:])]
    scalars=tuple(values[row].astype(np.float32) for row in rows[:len(batches)])
    finite=np.isfinite(values)&(unique!=_NO_ELEMENT)
    with np.errstate(**_SPECULATIVE):positions=(values[finite]*factor-low)/(high-low)
    if not np.isfinite(positions).all():return None
    strings=[None]*len(unique)
    for index,text in zip(np.flatnonzero(finite).tolist(),_ramp_strings(positions,segments)):
        strings[index]=text
    absent=~finite
    faces=[]
    for index,(patch,row) in enumerate(zip(scene.faces,rows[len(batches):-1])):
        # Of exact size, as in a complete drawing: its storage is charged.
        colors=[None]*len(row);colors[:]=map(strings.__getitem__,row.tolist())
        for i in np.flatnonzero(absent[row]).tolist():
            colors[i]=patch.colors[i] if face_ids[index][i]==_NO_ELEMENT else _missing_color(scene.result_mesh,int(face_ids[index][i]))
        faces.append((index,colors))
    lines=[(index,COLOR_BEAM if strings[row] is None else strings[row])
           for index,row in enumerate(rows[-1].tolist()) if line_ids[index]!=_NO_ELEMENT]
    return scalars,(faces,lines)


def drawn_scalar_bytes(viewport, scene, batches):
    """Scalars the viewport is about to upload for ``scene``.

    While entities are hidden it draws the remaining ones, whose batches can
    hold more than those of the complete scene. They are prepared here, once,
    and handed over with the scene. Show all draws the complete scene without
    asking again, so the larger of the two is charged.
    """
    size=lambda drawn:sum(scalar_buffer_bytes(mesh) for mesh,options in drawn[1])
    effective=getattr(viewport,'effective_hidden',None)
    hidden=effective() if callable(effective) else ()
    if hidden:
        from .visibility import SelectionVisibility
        visibility=SelectionVisibility();visibility.hidden=set(hidden)
        remaining=prepare(viewport,visibility.filter_scene(scene))
        if remaining is not None:
            scene._prepared_visible_batches=(set(hidden),remaining)
            return max(size(batches),size(remaining))
    return size(batches)


def _collect_primitives(viewport, scene):
    """Resolve owners once for layout comparison and retained submission.

    Keep membership at the source patch/line level for frame templates.
    Bindings are only built when the current layout cannot be reused.
    """
    groups, members = {}, {}
    remaining = scene.copy()
    remaining.result_field = remaining.result_mesh = None
    remaining.faces, remaining.lines = [], []
    for index, patch in enumerate(scene.faces):
        shared = _shared_owner(patch)
        if shared is not None:
            # One element and owner tuple for every polygon, resolved once.
            resolved = repeat((shared[1], shared[0]), len(patch.polygons))
            complete = shared[1] is not None
        else:
            resolved = []
            for row in range(len(patch.polygons)):
                owners = patch.owners_for_polygon(row)
                eid = element_id(owners)
                if eid is None:
                    break
                resolved.append((eid, owners))
            complete = bool(resolved) and len(resolved) == len(patch.polygons)
        if not complete:
            # A mixed patch stays entirely on the ordinary overlay path.
            remaining.faces.append(patch)
            continue
        key = ("face",) + viewport._face_style(patch)
        members.setdefault(key, []).append(index)
        group = groups.setdefault(key, [])
        for row, (eid, owners) in enumerate(resolved):
            nodes = None if patch.polygon_node_ids is None else patch.polygon_node_ids[row]
            group.append((np.asarray(patch.polygons[row]), eid, owners, nodes, patch))
    for index, line in enumerate(scene.lines):
        owners = line.pick_owners
        eid = element_id(owners)
        if eid is None or line.annotation:
            remaining.lines.append(line)
            continue
        key = ("line", int(line.width), bool(line.draw_overlay))
        members.setdefault(key, []).append(index)
        group = groups.setdefault(key, [])
        points = np.asarray(line.points)
        for row, (start, end) in enumerate(zip(points, points[1:])):
            nodes = None if line.point_node_ids is None else line.point_node_ids[row:row+2]
            group.append((np.asarray([start, end]), eid, owners, nodes, line))
    return groups, remaining, [(key[0], indices) for key, indices in members.items()]


def _bind_primitives(viewport, kind, rows):
    """Replace source references by pick bindings for this fresh submission."""
    previous = None
    for index, (points, eid, owners, nodes, source) in enumerate(rows):
        if source is not previous:
            tag = source.tag
        if kind == "face" or source is not previous:
            binding = viewport._pick_binding(owners, tag)
        rows[index] = (points, eid, binding, nodes)
        previous = source


def prepare(viewport, scene, *, _collected=None):
    from any3dview import MeshArrays, PackedOwnerTable
    field, source_mesh = scene.result_field, scene.result_mesh
    if field is None or source_mesh is None:
        return None
    native = None if field.per_element else _native_connectivity(source_mesh)
    def scalar(eid):
        if field.per_element:
            return field.element_values.get(eid,np.nan)
        if native is None:
            nodes = source_mesh.shells[eid] if eid in source_mesh.shells else source_mesh.beams.get(eid,())
        else:
            tris,quads,beams = native
            nodes = tris[eid] if eid in tris else quads[eid] if eid in quads else beams.get(eid,())
        values = [field.node_values.get(node,np.nan) for node in nodes]
        return float(np.mean(values)) if values and np.isfinite(values).all() else np.nan
    groups, remaining, _ = (_collect_primitives(viewport, scene)
                            if _collected is None else _collected)
    batches = []; edge_batches = []; node_maps=[]
    digest = hashlib.sha256()
    _digest_value(digest,viewport.visualization)
    for key, primitives in groups.items():
        _bind_primitives(viewport, key[0], primitives)
        # Preserve original geometry dtype/shape/bytes before mesh conversion.
        signatures = [(points.dtype.str, points.shape) for points, eid, binding, nodes in primitives]
        digest.update(repr((len(signatures), signatures if len(set(signatures)) > 1 else signatures[:1])).encode())
        for start in range(0,len(primitives),8192):
            digest.update(b''.join([item[0].tobytes() for item in primitives[start:start+8192]]))
        complete_nodes=all(nodes is not None and len(nodes)==len(points) for points,eid,binding,nodes in primitives)
        vertex_nodes=[node for points,eid,binding,nodes in primitives for node in nodes] if complete_nodes else []
        ids = tuple(dict.fromkeys(eid for points,eid,binding,nodes in primitives))
        dense = {eid:i for i,eid in enumerate(ids)}
        rows = np.asarray([dense[eid] for points,eid,binding,nodes in primitives],dtype=np.uint32)
        bindings = [binding for points,eid,binding,nodes in primitives]
        lengths = np.fromiter((len(points) for points,eid,binding,nodes in primitives),dtype=np.int64,count=len(primitives))
        # A line of one point has an owner and a style, but no segment.
        positions = np.concatenate([np.empty((0,3)),*(points.reshape(-1,3) for points,eid,binding,nodes in primitives)]).astype(np.float64)
        first = np.cumsum(lengths)-lengths
        edges = []
        if key[0]=="face":
            # Close every outline, then fan each polygon from its first vertex.
            following = np.arange(1,len(positions)+1)
            following[(first+lengths-1)[lengths>0]] = first[lengths>0]
            edges = np.column_stack((np.arange(len(positions)),following)).astype(np.uint32)
            fans = np.maximum(lengths-2,0)
            polygon = np.repeat(np.arange(len(primitives)),fans)
            corner = np.arange(len(polygon))-np.repeat(np.cumsum(fans)-fans,fans)+1
            indices = np.column_stack((first[polygon],first[polygon]+corner,first[polygon]+corner+1)).astype(np.uint32)
            mappings = rows[polygon]
            if len(polygon)!=len(primitives) or (fans!=1).any():
                bindings = [binding for binding,count in zip(bindings,fans.tolist()) for _ in range(count)]
        else:
            indices = np.column_stack((first,first+1)).astype(np.uint32);mappings = rows
        owners = PackedOwnerTable.from_owners(**{ "triangles" if key[0]=="face" else "lines":bindings})
        # Hash the complete deduplicated table, including document/key/priority
        # columns and every primitive mapping, rather than recursively hashing
        # the same binding once per triangulated primitive.
        _digest_value(digest,(key,ids,owners,positions,indices,mappings))
        # PickOwner.identity is application metadata outside the packed table.
        # Preserve its previous conservative identity when supplied by a custom
        # binding producer, including tuple/list owner sequences.
        if any(getattr(owner, 'identity', None) is not None
               for binding in bindings
               for owner in getattr(binding, 'owners',
                                    binding if isinstance(binding, (tuple, list)) else ())):
            # Custom identity metadata may differ even for equal packed owner
            # keys. Preserve every primitive/owner association in that case.
            _digest_value(digest, bindings)
        node_ids=tuple(vertex_nodes) if complete_nodes else None
        node_maps.append(node_ids)
        node_values=None if field.per_element or node_ids is None else np.asarray([field.node_values.get(node,np.nan) for node in node_ids],dtype=np.float32)
        _digest_value(digest,node_ids)
        # Element means are only drawn when node colouring is not possible.
        values=np.asarray([scalar(eid) for eid in ids],dtype=np.float32) if node_values is None else None
        options = dict(owners=owners,scalar_range=scene.result_scalar_range)
        options["colormap"] = scene.result_colormap
        if key[0]=="face":
            # Shells represent surfaces, not closed solids. Their selected
            # result field must remain visible from either viewing direction.
            options.update(outline=key[1],opacity=key[2],lit=key[3],width=viewport.visualization.edge_width,cull_backface=False)
            mesh = MeshArrays(positions,indices,triangle_to_element=mappings,element_ids=np.asarray(ids,dtype=np.uint64),element_scalars=values,node_scalars=node_values)
            edge_batches.append(MeshArrays(positions,np.empty((0,3),dtype=np.uint32),lines=edges))
        else:
            options.update(line_width=key[1],draw_overlay=key[2],layer=30)
            mesh = MeshArrays(positions,np.empty((0,3),dtype=np.uint32),lines=indices,line_to_element=mappings,element_ids=np.asarray(ids,dtype=np.uint64),element_scalars=values,node_scalars=node_values)
        batches.append((mesh,options))
    # Overlay/style changes require a redraw; component legends do not.
    saved_legend = remaining.legend;remaining.legend=None
    _digest_value(digest,remaining);remaining.legend=saved_legend
    return digest.digest(),batches,remaining,edge_batches,tuple(node_maps)


def scalar_values(field, source_mesh, ids):
    if field.per_element:
        return np.asarray([field.element_values.get(int(eid),np.nan) for eid in ids],dtype=np.float32)
    rows=[]
    shells,beams=source_mesh.shells,source_mesh.beams
    for eid in ids:
        eid=int(eid)
        nodes=shells[eid] if eid in shells else beams.get(eid,())
        values=[field.node_values.get(node,np.nan) for node in nodes]
        rows.append(float(np.mean(values)) if values and np.isfinite(values).all() else np.nan)
    return np.asarray(rows,dtype=np.float32)


def prepare_warm_field(field, scene, retained, *, limits=None, display_units='SI (m / Pa)', colormap=None, working_bytes=128*1024*1024, include_scalars=True, colouring=None):
    """Worker-side scalar conversion and software fallback colours."""
    import sys
    from anypostfe.errors import WorkingSetError
    from ..ui.scene import display_scaling, result_display_metadata, _ramp_color, COLOR_BEAM
    count=sum(len(patch.polygons) for patch in scene.faces)+len(scene.lines)
    # Scalar outputs, temporary mean rows and retained colour strings/lists.
    estimate=count*128+sum(len(ids)*32 for ids in retained[2])+16384
    if estimate>working_bytes:raise WorkingSetError('retained display conversion exceeds working cap')
    # Colour in display units, with the arithmetic of a complete drawing.
    factor,shade_low,shade_high=colouring or display_scaling(field,limits,display_units)
    field._display_colouring=(factor,shade_low,shade_high)
    # Share full-precision means across GPU batches and software primitives.
    # This is call-local: fields/connectivity may mutate between preparations.
    # Reserve conservative dict/key/value overhead within the existing estimate's
    # headroom. A tight cap keeps the original uncached conversion admissible.
    # Reserve decoded palette workspace before means/colors consume headroom.
    # At most 32 stops, including construction temporaries, fit this allowance.
    color_workspace=32768 if working_bytes-estimate>=32768 else 0
    cache_slots=max(0,(working_bytes-estimate-color_workspace-1024)//256)
    gpu_means={}
    cpu_means=gpu_means if retained[3] is scene.result_mesh else {}
    cpu_colors={}
    per_element=field.per_element
    gpu_connectivity=None if per_element else _native_connectivity(retained[3])
    cpu_connectivity=gpu_connectivity
    if retained[3] is not scene.result_mesh and not per_element:
        cpu_connectivity=_native_connectivity(scene.result_mesh)
    segments=None
    if (color_workspace and retained[3] is scene.result_mesh and type(field.element_values) in (dict,MappingProxyType)
            and type(field.node_values) in (dict,MappingProxyType)
            and (per_element or gpu_connectivity is not None) and _has_native_mesh(scene.result_mesh)
            and _native_estimate(scene,retained,field)<=working_bytes):
        range_,palette,legend=result_display_metadata(field,limits=limits,display_units=display_units,colormap=colormap)
        if (type(range_[0]) is float and type(range_[1]) is float and all(map(math.isfinite,(*range_,factor,shade_low,shade_high)))):
            segments=_decoded_ramp(palette)
    native=None if segments is None else _prepare_native(
        field,scene,retained,shade_low,shade_high,segments,gpu_connectivity,include_scalars,factor)
    if native is not None:
        _publish_buffers(field,retained,*native,include_scalars)
        return
    def element_mean(eid,mesh,means,native_connectivity):
        nonlocal cache_slots
        eid=int(eid)
        if eid in means:return means[eid]
        if native_connectivity is None:
            nodes=mesh.shells[eid] if eid in mesh.shells else mesh.beams.get(eid,())
        else:
            tris,quads,beams=native_connectivity
            nodes=tris[eid] if eid in tris else quads[eid] if eid in quads else beams.get(eid,())
        samples=[field.node_values.get(node,np.nan) for node in nodes]
        value=float(np.mean(samples)) if samples and np.isfinite(samples).all() else np.nan
        if cache_slots:
            means[eid]=value
            cache_slots-=1
        return value
    if not include_scalars:
        scalars=()
    elif per_element:
        scalars=tuple(scalar_values(field,retained[3],ids) for ids in retained[2])
    else:
        scalars=tuple(np.asarray([element_mean(eid,retained[3],gpu_means,gpu_connectivity) for eid in ids],dtype=np.float32) for ids in retained[2])
    range_,palette,legend=result_display_metadata(field,limits=limits,display_units=display_units,colormap=colormap)
    low,high=shade_low,shade_high
    decoded=None
    if color_workspace and type(low) is float and type(high) is float:
        decoded=_decoded_ramp(palette)
    def color(eid,fallback):
        nonlocal cache_slots
        if eid in cpu_colors:
            cached=cpu_colors[eid]
            return fallback if cached is None else cached
        value=field.element_values.get(eid,np.nan) if per_element else element_mean(eid,scene.result_mesh,cpu_means,cpu_connectivity)
        # Keep software colours at full precision, independently of the float32
        # GPU scalars. None preserves each primitive's distinct missing colour.
        if np.isfinite(value):
            position=(float(value)*factor-low)/(high-low)
            cached=(_decoded_color(position,decoded) if decoded is not None and math.isfinite(position)
                    else _ramp_color(position,palette))
        else:cached=None
        if cache_slots:
            cpu_colors[eid]=cached
            cache_slots-=1
        return fallback if cached is None else cached
    faces=[];lines=[]
    for patch in scene.faces:
        colors=list(patch.colors)
        for i in range(len(patch.polygons)):
            eid=element_id(patch.owners_for_polygon(i))
            if eid is not None:colors[i]=color(eid,None) or _missing_color(scene.result_mesh,eid)
        faces.append((len(faces),colors))
    for index,line in enumerate(scene.lines):
        eid=element_id(line.pick_owners)
        if eid is not None:lines.append((index,color(eid,COLOR_BEAM)))
    _publish_buffers(field,retained,scalars,(faces,lines),include_scalars)


def _has_native_mesh(mesh):
    return _native_connectivity(mesh) is not None


def _native_estimate(scene,retained,field):
    """Workspace of the array route: ID/value/colour arrays, rows and strings."""
    primitives=sum(len(patch.polygons) for patch in scene.faces)+len(scene.lines)+sum(map(len,retained[2]))
    # Every patch has its own arrays, colour list and record of its owners.
    return primitives*320+len(scene.faces)*1024+(0 if field.per_element else primitives*96)+65536


def _publish_buffers(field,retained,scalars,colors,include_scalars):
    import sys
    faces,lines=colors
    resident=sum(a.nbytes for a in scalars)+sum(sys.getsizeof(c)+sum(map(sys.getsizeof,c)) for p,c in faces)+sum(sys.getsizeof(c) for p,c in lines)
    node_maps=retained[4] if len(retained)>4 else (None,)*len(retained[1])
    if plain_arithmetic():
        single=lambda ids:np.fromiter(map(field.node_values.get,map(int,ids),repeat(np.nan)),dtype=np.float64,count=len(ids)).astype(np.float32)
    else:single=lambda ids:np.asarray([field.node_values.get(int(node),np.nan) for node in ids],dtype=np.float32)
    nodes=tuple(None if not include_scalars or field.per_element or ids is None else single(ids) for ids in node_maps)
    field._display_node_buffers=nodes
    resident+=sum(value.nbytes for value in nodes if value is not None)
    gpu_elements=tuple(None if nodes[index] is not None else values for index,values in enumerate(scalars))
    field._display_buffers=(retained[0],gpu_elements,colors)
    field._display_buffer_bytes=resident


def cpu_color_bytes(scene, updates=None):
    """Count storage once per object, including equal but distinct colours."""
    import sys
    faces, lines = updates if updates is not None else (
        enumerate(patch.colors for patch in scene.faces),
        enumerate(line.color for line in scene.lines))
    distinct = {}
    for _, colors in faces:
        distinct[id(colors)] = colors
        if type(colors) in (list, tuple):
            # Build the identity map in C on both initial and warm publication.
            distinct.update(zip(map(id, colors), colors))
        else:
            for color in colors:
                distinct[id(color)] = color
    for _, color in lines:
        distinct[id(color)] = color
    return sum(map(sys.getsizeof, distinct.values()))


def prepared_publication_bytes(field,scene,scalar_bytes):
    import sys
    prepared=getattr(field,'_display_buffers',None)
    # Frozen display maps share immutable scalar/key objects with the admitted
    # source Field, but own dictionary tables. Admit their resident storage
    # before viewport publication creates them, including small proxy overhead.
    snapshot_bytes=sum(sys.getsizeof(mapping) if type(mapping) is dict else 64+80*len(mapping)
                       for mapping in (field.node_values,field.element_values))+512
    return int(scalar_bytes)+cpu_color_bytes(scene,None if prepared is None else prepared[2])+snapshot_bytes


def discard_prepared_field(field):
    field.__dict__.pop('_display_buffers',None);field.__dict__.pop('_display_node_buffers',None);field.__dict__.pop('_display_buffer_bytes',None)


def switched_scalar_bytes(field,retained):
    """Scalar buffers of the drawn batches once they show ``field``."""
    maps=retained[4] if len(retained)>4 else (None,)*len(retained[2])
    return sum(4*len(ids if field.per_element or nodes is None else nodes) for ids,nodes in zip(retained[2],maps))


def scalar_buffer_bytes(mesh):
    return sum(array.nbytes for array in (getattr(mesh,'element_scalars',None),getattr(mesh,'node_scalars',None)) if array is not None)
