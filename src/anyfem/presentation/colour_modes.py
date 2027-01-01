"""Transient engineering colours for model scenes; no model or cache mutation."""
from __future__ import annotations
from dataclasses import replace
import colorsys
import hashlib
import numpy as np
from ..model.regions import EntityRef
from ..selection import MeshEntityRef

UNASSIGNED = '#9b9fa5'
UNKNOWN_CROSSINGS = '#ef8c00'
MODES = {'default', 'thickness', 'section', 'density', 'intersections', 'panels'}
PLAN_MODES = ('intersections', 'panels')         # they show the result of one background calculation


def _category_colour(key):
    hue = int(hashlib.sha256(str(key).encode('utf8')).hexdigest()[:8],16)/0xffffffff
    return '#%02x%02x%02x' % tuple(round(v*255) for v in colorsys.hsv_to_rgb(hue,.63,.83))


def _target_field(project):
    """Use the mesher's own size field and the project's attachment resolver."""
    from anymesher.refinement import SizeField
    settings = project.native_mesh_settings
    size = settings.get('target_size') if isinstance(settings,dict) else getattr(settings,'target_size',None)
    size = size if size is not None else project.target_size
    if size is None:
        return None, 'Global target is not set'
    try:
        zones=[]
        for zone in project.refinements:
            if zone.ref is None:zones.append(zone)
            else:
                references=tuple(project.resolve_geometry_attachment(zone.ref))
                if not references:raise ValueError(f"Refinement {zone.name!r} has no resolved geometry")
                zones.extend(replace(zone,ref=ref) for ref in references)
        return SizeField(project.geometry,float(size),zones), ''
    except Exception as error:
        # An invalid document is inspectable; never fabricate an alternate field.
        return None, 'Target unavailable: '+str(error)


def _intersection_scene(scene, found, style, parts):
    """Wireframe of plate edges and the plates and beams inside them.

    Plates are not drawn but stay selectable, and so do the plate edges that the
    ordinary view shows. The lines are drawn through everything in front of them.
    ``parts`` are the faces of each generated part shown as one: a seam where its
    surface merely continues is not drawn until the part is exploded.
    """
    from .intersections import crosses, dashed, scene_size, short_middles
    from ..ui.scene import PointMarker, Polyline
    from ..ui.visualization import LINE_TYPES, VisualizationStyle
    style = VisualizationStyle() if style is None else style
    look = {name: (getattr(style, name + '_color'), getattr(style, name + '_width')) for name, _label in LINE_TYPES}
    result = scene.copy()
    result.faces = [replace(patch, wireframe=True) for patch in scene.faces
                    if getattr(patch.ref, 'kind', 'face') != 'edge']            # not the bodies of beams
    result.lines, result.points = [], []
    entries = [(label, look[name][0]) for name, label in LINE_TYPES]
    if found is None:
        note = 'Not calculated'
    else:
        shown = {line.ref for line in scene.lines if line.ref is not None}

        def draw(name, lines, refs=None):
            colour, width = look[name]
            for index, points in enumerate(lines):
                ref = EntityRef('edge', refs[index]) if refs else None
                result.lines.append(Polyline(ref if ref in shown else None, points, color=colour, width=width,
                                             draw_overlay=True, annotation=True, role=name))

        part = {face: index for index, faces in enumerate(parts) for face in faces}
        kept = [index for index in range(len(found.plate_edges))
                if not (found.edge_seams and (seam := found.edge_seams[index])
                        and part.get(seam[0], -1) == part.get(seam[1], -2))]
        draw('plate_edge', [found.plate_edges[index] for index in kept],
             [found.edge_ids[index] for index in kept] if found.edge_ids else None)
        width = look['plate_edge'][1] + 2
        result.lines += [Polyline(None, points, color=UNKNOWN_CROSSINGS, width=width, draw_overlay=True, annotation=True,
                                  role='unknown') for points in found.unknown_edges]
        if found.unknown_edges:
            entries.append(('Plates not fully calculated', UNKNOWN_CROSSINGS))
        # Plates that share all their edges have joints only.
        size = scene_size((*(found.plate_edges or found.plate_lines), *found.approximate_plate_lines, *found.approximate_beam_lines))
        marked = {name: (lines, np.concatenate((points, short_middles(lines, size)))) for name, lines, points in (
            ('plate_intersection', found.approximate_plate_lines, found.approximate_plate_points),
            ('beam_intersection', found.approximate_beam_lines, found.approximate_points))}
        inside = [(name, [*lines, *dashed(marked[name][0], size), *crosses(marked[name][1], size)]) for name, lines in (
            ('plate_intersection', found.plate_lines), ('beam_intersection', found.beam_lines))]
        for name, lines in sorted(inside, key=lambda item: -look[item[0]][1]):  # thinner on top: both stay visible
            draw(name, lines)
        for name, points, label in (('beam_intersection', found.points, 'Beam ends or passes through (point)'),
                                    ('plate_intersection', found.plate_points, 'Plates touch only at a point')):
            result.points += [PointMarker(None, point, color=look[name][0]) for point in points]
            if len(points):
                entries.append((label, look[name][0]))
        for name, (lines, points) in marked.items():
            shapes = [text for text, there in (('dashed line', lines), ('cross', points)) if len(there)]
            if shapes:
                entries.append((f"Approximate ({' or '.join(shapes)})", look[name][0]))
        note = found.note or ('' if found.complete else 'Not complete')
        if not result.faces:
            note = 'No plates to show'
    result.legend = {'title': 'Internal intersections', 'entries': entries, 'note': note}
    return result


def _shell_sizes(polygons):
    vectors = np.sum(np.cross(polygons, np.roll(polygons, -1, axis=1)), axis=1)
    # Keep the original per-vector norm, including its reduction order.
    return [float(np.sqrt(.5 * np.linalg.norm(vector))) for vector in vectors]


def _mesh_display_sizes(mesh, elements):
    """Evaluate each visible FE owner once using its original corner nodes."""
    sizes = {}
    pending = {}

    def flush(rows):
        polygons = np.asarray(list(rows.values()), dtype=float)
        sizes.update(zip(rows, _shell_sizes(polygons)))
        rows.clear()

    for element in elements:
        if element is None:
            sizes[element] = None
        elif element in mesh.beams:
            nodes = mesh.beams[element]
            sizes[element] = float(np.linalg.norm(np.asarray(mesh.nodes[nodes[-1]]) - mesh.nodes[nodes[0]]))
        else:
            corners = mesh.corners_of(element)
            rows = pending.setdefault(len(corners), {})
            rows[element] = [mesh.nodes[node] for node in corners]
            if len(rows) == 4096:
                flush(rows)
    for rows in pending.values():
        if rows:
            flush(rows)
    return sizes


def colour_scene(scene, project, mode='default', *, mesh=None, intersections=None, style=None, parts=()):
    """Return independent coloured draw records, preserving every pick binding.

    Geometry target sizes are sampled at displayed face/line centres. FE sizes
    use corner polygons (sqrt area) and beam spans, never a display section face.
    """
    if mode not in MODES:raise ValueError('unknown model colour mode')
    result=scene.copy()
    if mode=='default' or scene.result_field is not None:return result
    if mode=='intersections':return _intersection_scene(scene, intersections, style, parts)
    if mode=='panels':
        from .panels import panel_scene
        return panel_scene(scene, intersections, mesh=mesh is not None)
    field,note=_target_field(project) if mode=='density' and mesh is None else (None,'')
    values={}
    element_faces={} if mesh is None or mode!='thickness' else {eid:fid for fid,ids in mesh.elements_of_face.items() for eid in ids}
    element_edges={} if mesh is None or mode!='section' else {eid:edge for edge,ids in mesh.elements_of_edge.items() for eid in ids}
    density_elements={}
    def register(key,label):
        values[key]=label
        return key
    def classify(owners,points):
        if mode=='density' and mesh is None:
            size=None if field is None else float(field.size_at(np.mean(points,axis=0))[0])
            return register(size,'Unassigned / unavailable' if size is None else '')
        element=next((x.id for x in owners if isinstance(x,MeshEntityRef) and x.kind=='element'),None)
        if mode=='density':
            # Collect in display order. Beam section faces share an element.
            density_elements[element]=None
            return element
        geom=next((x for x in owners if isinstance(x,EntityRef) and x.kind in ('face','edge')),None)
        face_id=geom.id if geom is not None and geom.kind=='face' else element_faces.get(element)
        edge_id=geom.id if geom is not None and geom.kind=='edge' else element_edges.get(element)
        if mode=='thickness':
            thickness=None
            if face_id is not None:
                key=project.face_sections.get(face_id);section=project.plate_sections.get(key)
                thickness=None if section is None else section.thickness
            if thickness is None and mesh is not None and element is not None:
                thickness=mesh.thickness_of_face.get(face_id)
            if thickness is None:return register(None,'Unassigned')
            key=float(thickness)
            if key not in values:register(key,project.units.format(thickness,'length'))
            return key
        if mode=='section':
            section=None
            if edge_id is not None:section=project.beam_sections.get(project.edge_sections.get(edge_id))
            return register(section.id,section.name) if section is not None else register(None,'Unassigned')
    face_keys=[]
    for patch in scene.faces:
        keys=[]
        for i,polygon in enumerate(patch.polygons):
            # Mesh owners remain essential alongside exact geometry owners.
            owners=(patch.polygon_visibility_owners[i] if mesh is None and patch.polygon_visibility_owners is not None
                    else patch.owners_for_polygon(i))
            keys.append(classify(owners,polygon))
        face_keys.append(keys)
    line_keys=[]
    for line in scene.lines:
        owners=line.owners or (() if line.ref is None else (line.ref,))
        # Keep annotations and topology outlines canonical in section/thickness views.
        applicable=not line.annotation and (mode=='density' or (mode=='section' and any(getattr(x,'kind',None)=='edge' or (isinstance(x,MeshEntityRef) and x.kind=='element' and mesh is not None and x.id in mesh.beams) for x in owners)))
        line_keys.append(classify(owners,line.points) if applicable else 'unchanged')
    if density_elements:
        sizes = _mesh_display_sizes(mesh, density_elements)
        face_keys = [[sizes[key] for key in keys] for keys in face_keys]
        line_keys = [sizes[key] if key != 'unchanged' else key for key in line_keys]
        # Only the short legend needs formatted labels.
        for size in sizes.values():
            register(size, 'Unassigned / unavailable' if size is None else '')
    return _paint(scene, result, project, mode, mesh, values, face_keys, line_keys, note)


def colour_shell_sizes(scene, project, mesh, face_keys):
    """Apply the ordinary mesh legend and units to freshly bound shell sizes."""
    values = {size: '' for keys in face_keys for size in keys}
    return _paint(scene, scene.copy(), project, 'density', mesh, values, face_keys, [], '')


def _paint(scene, result, project, mode, mesh, values, face_keys, line_keys, note):
    numeric=sorted(k for k in values if k is not None) if mode!='section' else []
    uniform_density=(mode=='density' and bool(numeric) and project.units.format(numeric[0],'length',precision=4)==project.units.format(numeric[-1],'length',precision=4))
    def make_color(key):
        if key is None:return UNASSIGNED
        if mode!='density':return _category_colour(key)
        lo,hi=(numeric[0],numeric[-1]) if numeric else (0,0)
        fraction=0.5 if hi==lo or uniform_density else (key-lo)/(hi-lo)
        return '#%02x%02x%02x' % tuple(round(v*255) for v in colorsys.hsv_to_rgb((1-fraction)*.65,.7,.86))
    colors={}
    def color(key):
        if key not in colors:colors[key]=make_color(key)
        return colors[key]
    result.faces=[replace(patch,colors=[color(key) for key in keys]) for patch,keys in zip(scene.faces,face_keys)]
    result.lines=[line if key=='unchanged' else replace(line,color=color(key)) for line,key in zip(scene.lines,line_keys)]
    keys=sorted(values,key=lambda k:(k is None,str(k))) if mode=='section' else numeric+([None] if None in values else [])
    if mode=='density' and len(numeric)>9:
        keys=list(np.linspace(numeric[0],numeric[-1],7))+([None] if None in values else [])
    if uniform_density:keys=[numeric[0]]+([None] if None in values else [])
    title={'thickness':'Plate thickness','section':'Beam section','density':'Actual element size' if mesh is not None else 'Target mesh size'}[mode]
    if mode=='density':
        explanation='Shell √area; beam length' if mesh is not None else 'Sampled at face/line centres'
        note=explanation+(' — '+note if note else '')
    entries=[(project.units.format(k,'length',precision=4) if mode=='density' and k is not None else values[k],color(k)) for k in keys]
    result.legend={'title':title,'entries':entries,'note':note}
    return result
