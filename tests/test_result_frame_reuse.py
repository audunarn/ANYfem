"""Canonical frame preparation retains topology without retaining stale geometry."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pytest
from any3dview.retained import MeshHandle
from any3dview.selection import PickOwner,PickBinding
from anyfem.post.fields import Field
from anyfem.presentation.frame_updates import snapshot,prepare_frame
from anyfem.presentation.retained_results import prepare
from anyfem.presentation.viewport import SceneViewport
from anyfem.presentation.visualization import VisualizationStyle
from anyfem.ui.scene import Scene,FacePatch,MeshEntityRef,Polyline
from test_retained_viewer_ownership import View


class Canvas:
    backend_name='gpu'
    def __init__(self):self.handles=[]
    def add_mesh_arrays(self,mesh,**options):
        handle=MeshHandle(mesh);self.handles.append(handle);return handle
    def clear(self,**options):
        for handle in self.handles:handle.remove()
    def redraw(self):pass
    def set_mesh_style(self,*args,**options):pass


def setup():
    view=View(Canvas());view._visualization=VisualizationStyle()
    view._commercial_selection=True;view._selection_api={'PickOwner':PickOwner,'PickBinding':PickBinding}
    mesh=SimpleNamespace(shells={1:(1,2,3,4)},beams={})
    return view,mesh


def scene(mesh,z=0,value=2):
    points=np.array([[0.,0.,z],[1.,0.,z],[1.,1.,z],[0.,1.,z]])
    return Scene(faces=[FacePatch(MeshEntityRef('element',1),[points],['red'])],
        result_field=Field('sx','Pa',element_values={1:value}),result_mesh=mesh,
        result_scalar_range=(0.,10.),result_colormap=((0.,'#0000ff'),(1.,'#ff0000')))


def test_exact_canonical_arrays_and_owner_tables_then_position_only_publication():
    view,mesh=setup();first=scene(mesh)
    canonical=prepare(view,first);prepare_frame(snapshot(view),first)
    for (actual,options),(reference,expected) in zip(first._prepared_result_batches[1],canonical[1]):
        np.testing.assert_array_equal(actual.positions,reference.positions)
        np.testing.assert_array_equal(actual.triangles,reference.triangles)
        for index in range(len(actual.triangles)):
            assert options['owners'].owners_for('triangle',index)==expected['owners'].owners_for('triangle',index)
    view._render_scene(first)
    handles=tuple(view._retained_result[1]);indices=[handle.mesh.triangles for handle in handles]
    second=scene(mesh,.25,7)
    with patch('anyfem.presentation.frame_updates.prepare',side_effect=AssertionError('topology rebuilt')):
        prepare_frame(snapshot(view),second,first._retained_frame_layout)
    view._render_scene(second)
    assert tuple(view._retained_result[1])==handles
    for handle,triangles in zip(handles,indices):
        assert handle.mesh.triangles is triangles
        np.testing.assert_array_equal(handle.mesh.positions[:,2],.25)
        np.testing.assert_array_equal(handle.mesh.element_scalars,[7])
    for handle in view._retained_styles[3]:np.testing.assert_array_equal(handle.mesh.positions[:,2],.25)
    assert view._retained_styles[0] is view._retained_result


def test_source_ownership_styles_topology_and_overlay_changes_refuse_reuse():
    for change in ('source','owner','shape','style','overlay'):
        view,mesh=setup();first=scene(mesh);prepare_frame(snapshot(view),first)
        second=scene(mesh,.1)
        if change=='source':second.result_mesh=SimpleNamespace(shells=mesh.shells,beams={})
        if change=='owner':second.faces[0]=replace(second.faces[0],ref=MeshEntityRef('element',2))
        if change=='shape':second.faces[0].polygons[0]=second.faces[0].polygons[0][:3]
        if change=='style':view._visualization=replace(view._visualization,surface_opacity=.5)
        if change=='overlay':second.lines.append(Polyline(None,np.array([(0,0,0),(1,1,1)]),color='red',annotation=True))
        prepare_frame(snapshot(view),second,first._retained_frame_layout)
        assert second._retained_topology_key!=first._retained_topology_key,change


def test_custom_preparation_methods_stay_on_conservative_path():
    view,mesh=setup();view._face_style=lambda value:('',1.,False)
    assert snapshot(view) is None


@pytest.mark.parametrize('when',['before','after'])
@pytest.mark.parametrize('upload',['accepted','refused'])
def test_refused_coordinates_are_drawn_as_a_new_model(when,upload):
    view,mesh=setup();first=scene(mesh);prepare_frame(snapshot(view),first);view.show(first)
    handles=(*view._retained_result[1],*view._retained_styles[3]);assert len(handles)>1
    second=scene(mesh,.25,7);prepare_frame(snapshot(view),second,first._retained_frame_layout)
    accept=MeshHandle.update_positions
    def update(handle,positions):
        if when=='after':accept(handle,positions)
        if handle is handles[-1]:raise ValueError('outside the coordinate range')
        if when=='before':accept(handle,positions)
    add=view.canvas.add_mesh_arrays
    def limited(mesh_,**options):
        if upload=='refused' and mesh_.positions[:,2].any():raise ValueError('no such model')
        return add(mesh_,**options)
    view.canvas.add_mesh_arrays=limited
    with patch.object(MeshHandle,'update_positions',update):
        if upload=='accepted':view.show(second)
        else:
            with pytest.raises(ValueError,match='no such model'):view.show(second)
    shown=(*view._retained_result[1],*view._retained_styles[3])
    assert len(shown)==len(handles) and all(handle.removed for handle in handles)
    assert view._scene is (second if upload=='accepted' else first)
    for handle in shown:np.testing.assert_array_equal(handle.mesh.positions[:,2],.25 if upload=='accepted' else 0.)


def test_values_refused_in_place_are_drawn_as_a_new_model():
    view,mesh=setup();first=scene(mesh);prepare_frame(snapshot(view),first);view.show(first)
    handles=tuple(view._retained_result[1])
    second=scene(mesh,.25,7);prepare_frame(snapshot(view),second,first._retained_frame_layout)
    def refuse(handle,**values):raise ValueError('outside the earlier range')
    with patch.object(MeshHandle,'update_scalar_fields',refuse):view.show(second)
    assert all(handle.removed for handle in handles)
    for handle in view._retained_result[1]:
        np.testing.assert_array_equal(handle.mesh.positions[:,2],.25)
        np.testing.assert_array_equal(handle.mesh.element_scalars,[7])


def test_component_refused_in_place_restores_the_contour_and_asks_for_a_drawing():
    view,mesh=setup();first=scene(mesh);prepare_frame(snapshot(view),first);view.show(first)
    handles=tuple(view._retained_result[1]);before=[(h.mesh.element_scalars.copy(),h.appearance) for h in handles]
    accept=MeshHandle.update_appearance;calls=[]
    def refuse(handle,**values):
        calls.append(handle)
        if len(calls)==len(handles):accept(handle,**values);raise ValueError('refused')
        accept(handle,**values)
    field=Field('sy','Pa',element_values={1:5.})
    with patch.object(MeshHandle,'update_appearance',refuse):
        assert view.update_result_field(field,scalar_range=(1.,9.),colormap=((0.,'#000000'),(1.,'#ffffff')),legend={}) is False
    for handle,(values,appearance) in zip(handles,before):
        np.testing.assert_array_equal(handle.mesh.element_scalars,values);assert handle.appearance==appearance
    assert view._scene is first


def test_a_contour_refused_twice_leaves_the_earlier_one_drawn():
    view,mesh=setup();first=scene(mesh);prepare_frame(snapshot(view),first);view.show(first)
    add=view.canvas.add_mesh_arrays
    def limited(mesh_,**options):
        values=mesh_.element_scalars
        if values is not None and np.nanmax(values)>100.:raise ValueError('outside the normalized domain')
        return add(mesh_,**options)
    view.canvas.add_mesh_arrays=limited
    change=MeshHandle.update_scalar_fields
    def refuse(handle,**values):
        if values['element_scalars'] is not None and np.nanmax(values['element_scalars'])>100.:raise ValueError('refused')
        change(handle,**values)
    second=scene(mesh,.25,1e20);prepare_frame(snapshot(view),second,first._retained_frame_layout)
    with patch.object(MeshHandle,'update_scalar_fields',refuse),pytest.raises(ValueError,match='normalized'):view.show(second)
    assert view._scene is first
    shown=view._retained_result[1]
    assert shown and not any(handle.removed for handle in shown)
    for handle in shown:
        np.testing.assert_array_equal(handle.mesh.positions[:,2],0.)
        np.testing.assert_array_equal(handle.mesh.element_scalars,[2])


def test_earlier_contour_is_restored_with_its_edges():
    view,mesh=setup();first=scene(mesh);view.show(first)
    drawn=len([h for h in view.canvas.handles if not h.removed]);assert drawn>1
    add=view.canvas.add_mesh_arrays;uploads=[]
    def limited(mesh_,**options):
        uploads.append(mesh_)
        if len(uploads)==2:raise ValueError('edges refused')
        return add(mesh_,**options)
    view.canvas.add_mesh_arrays=limited
    accept=MeshHandle.update_scalar_fields;refusals=[]
    def refuse(handle,**values):
        if not refusals:refusals.append(1);raise ValueError('refused')
        accept(handle,**values)
    second=scene(mesh,0,3)
    with patch.object(MeshHandle,'update_scalar_fields',refuse),pytest.raises(ValueError,match='edges'):view.show(second)
    assert view._scene is first
    assert len([h for h in view.canvas.handles if not h.removed])==drawn
    np.testing.assert_array_equal(view._retained_result[1][0].mesh.element_scalars,[2])


def test_large_arrays_are_identified_without_a_copy():
    import hashlib,tracemalloc
    from anyfem.presentation.retained_results import _digest_value
    for array in (np.arange(900_000.).reshape(-1,3),np.empty((0,3)),np.arange(12.).reshape(3,4).T,np.array(2.)):
        whole=hashlib.sha256(b'array'+array.dtype.str.encode()+str(array.shape).encode()+np.ascontiguousarray(array).tobytes())
        digest=hashlib.sha256();_digest_value(digest,array)
        assert digest.digest()==whole.digest()
    large=np.zeros((1_000_000,3))
    tracemalloc.start()
    try:_digest_value(hashlib.sha256(),large);assert tracemalloc.get_traced_memory()[1]<4_000_000
    finally:tracemalloc.stop()


def test_hover_is_cleared_when_the_drawing_moves_and_kept_when_it_does_not():
    view,mesh=setup();first=scene(mesh);prepare_frame(snapshot(view),first);view.show(first)
    view._clear_hover_state=lambda:SceneViewport._clear_hover_state(view)
    left=[];view._on_hover=left.append;view._hovered=view._hover_key='element:1'
    same=scene(mesh,0,5);prepare_frame(snapshot(view),same,first._retained_frame_layout);view.show(same)
    assert view._hovered=='element:1' and not left
    moved=scene(mesh,.25,7);prepare_frame(snapshot(view),moved,first._retained_frame_layout);view.show(moved)
    assert view._hovered is None and left==[None]


@pytest.mark.parametrize('cap',['colours of the new frame','too small','settings changed','shown again','software'])
def test_a_prepared_live_frame_is_charged_for_its_own_colours(cap):
    from anyfem.application.workflow import WorkbenchWorkflow
    from anypostfe.errors import WorkingSetError
    from anyfem.presentation.retained_results import prepared_publication_bytes
    view,mesh=setup()
    dense=scene(mesh);dense.faces=[replace(dense.faces[0],polygons=dense.faces[0].polygons*500,
        colors=['#%06x'%i for i in range(500)])]
    sparse=scene(mesh,.25,7);prepare_frame(snapshot(view),sparse)
    field=sparse.result_field;sparse.result_field=None
    class App(WorkbenchWorkflow):
        solution=project=None;_view_mode='results'
        def current_shape(self):return shape
        def _result_case_name(self,shape):return 'case'
        def _update_view_label(self):pass
        def set_status(self,*args,**kwargs):pass
    shape=SimpleNamespace(status='ok',built=SimpleNamespace(mesh=mesh))
    app=App();app.solution=shape;app._show_attributes=SimpleNamespace(get=lambda:False);shown=[];charged=[]
    app.viewport=SimpleNamespace(visualization=view._visualization,_commercial_selection=True,active_backend='gpu',
        _scene=dense,_retained_result=None,show=shown.append)
    app.panels={'Results':SimpleNamespace(ensure_compatible_field=lambda:None,field_name=lambda:'sx',scale_value=lambda shape:0,
        colour_limits=lambda:None,colormap=lambda:None,display_units=lambda:'SI (m / Pa)',
        show_result_nodes=lambda:False,show_result_supports=lambda:False,show_result_loads=lambda:False,
        show_result_masses=lambda:False,show_imperfect_reference=lambda:False)}
    limit=prepared_publication_bytes(field,sparse,0)+1000 if cap!='too small' else 1
    assert limit<prepared_publication_bytes(field,dense,0)
    def reserve(field_,size):
        charged.append(size)
        if size>limit:raise WorkingSetError('cap')
        return size
    app._live_result_access=SimpleNamespace(reserve_publication=reserve,commit_publication=lambda size:None,discard_publication=lambda:None)
    geometry_of,appearance=app._live_scene_keys(app.panels['Results'],shape,'sx')
    field._live_scene=((geometry_of(0),appearance),sparse)
    if cap=='software':
        import anyfem.application.workflow as workflow
        app.viewport.active_backend='software';built=scene(mesh,.25,7);limit=10**9
        app.project=None;app._with_attributes=lambda scene_,**kwargs:scene_
        with patch.object(workflow,'build_result_scene',lambda *args,**kwargs:built):
            assert app._publish_results_field(field) is True
        assert shown==[built] and set(charged)=={prepared_publication_bytes(field,built,0)}
        return
    if cap=='shown again':
        # Something was hidden when the worker drew, and is no longer.
        app._result_geometry_key=geometry_of(0);switched=[]
        app.viewport.update_result_field=lambda *args,**kwargs:switched.append(1) or True
        assert app._publish_results_field(field) is True and shown==[sparse] and not switched
        return
    if cap=='settings changed':
        # Neither switched in place nor charged for the colours of another contour.
        import anyfem.application.workflow as workflow
        app._result_geometry_key=geometry_of(0);limit=10**9;built=scene(mesh,.25,7)
        app.project=None;app._with_attributes=lambda scene_,**kwargs:scene_
        app.viewport._face_style=view._face_style;app.viewport._pick_binding=view._pick_binding
        app.viewport.visualization=app.viewport._visualization=replace(view._visualization,element_opacity=.5) if hasattr(
            view._visualization,'element_opacity') else replace(view._visualization,background='black')
        app.viewport.update_result_field=lambda *args,**kwargs:pytest.fail('switched without prepared values')
        with patch.object(workflow,'build_result_scene',lambda *args,**kwargs:built):
            assert app._publish_results_field(field) is True
        assert shown==[built] and max(charged)<prepared_publication_bytes(field,dense,0)
        return
    if cap=='too small':
        with pytest.raises(WorkingSetError):app._publish_results_field(field)
        assert not shown
    else:assert app._publish_results_field(field) is True and shown==[sparse] and sparse.result_field is field


def test_a_component_that_cannot_be_taken_back_is_replaced_by_the_earlier_contour():
    view,mesh=setup();mesh.beams={2:(1,2)};first=scene(mesh)
    first.lines=[Polyline(MeshEntityRef('element',2),np.array([[0.,0.,0.],[1.,0.,0.]]))]
    first.result_field=Field('sx','Pa',element_values={1:2.,2:3.})
    prepare_frame(snapshot(view),first);view.show(first)
    handles=tuple(view._retained_result[1]);assert len(handles)==2
    accept=MeshHandle.update_appearance;calls=[]
    def refuse(handle,**values):
        calls.append(handle)
        if len(calls)>1:raise ValueError('refused')
        accept(handle,**values)
    field=Field('sy','Pa',element_values={1:8.,2:9.})
    with patch.object(MeshHandle,'update_appearance',refuse):
        assert view.update_result_field(field,scalar_range=(1.,9.),colormap=((0.,'#000000'),(1.,'#ffffff')),legend={}) is False
    assert view._scene is first and all(handle.removed for handle in handles)
    assert [handle.mesh.element_scalars.tolist() for handle in view._retained_result[1]]==[[2.],[3.]]


def test_moving_the_drawing_also_resets_the_hover_of_the_viewer():
    view,mesh=setup();first=scene(mesh);prepare_frame(snapshot(view),first);view.show(first)
    calls=[];canvas=view.canvas;canvas.preselected_key='element:1'
    canvas.set_preselection=lambda key:calls.append(('preselection',key))
    canvas.set_hover_callback=lambda callback:calls.append(('hover',callback))
    canvas.update_selection_config=lambda **changes:calls.append(('clicks',tuple(changes)))
    moved=scene(mesh,.25,7);prepare_frame(snapshot(view),moved,first._retained_frame_layout);view.show(moved)
    assert calls==[('preselection',None),('hover',None),('clicks',())]


def test_the_viewer_reports_the_same_owner_again_after_the_reset():
    from any3dview.retained_viewer import RetainedViewer
    viewer=object.__new__(RetainedViewer)
    viewer._hover_key='element:1';viewer.set_hover_callback(None)
    assert viewer._hover_key is None


def test_a_line_without_a_segment_is_prepared():
    view,mesh=setup();drawn=scene(mesh);drawn.lines=[Polyline(MeshEntityRef('element',2),np.zeros((1,3)))]
    batches=prepare(view,drawn)[1]
    assert [len(batch.positions) for batch,_ in batches]==[4,0]


def test_annotations_are_drawn_again_when_the_canvas_was_cleared():
    view,mesh=setup();first=scene(mesh);view.show(first)
    count=view._drawing_count
    second=scene(mesh,0,1e20);add=view.canvas.add_mesh_arrays
    def limited(mesh_,**options):
        if np.nanmax(np.nan_to_num(mesh_.element_scalars) if mesh_.element_scalars is not None else 0.)>100.:raise ValueError('refused')
        return add(mesh_,**options)
    view.canvas.add_mesh_arrays=limited
    def refuse(handle,**values):raise ValueError('refused')
    with patch.object(MeshHandle,'update_scalar_fields',refuse),pytest.raises(ValueError):view.show(second)
    assert view._scene is first and view._drawing_count>count


@pytest.mark.parametrize('what',['marker','gesture','nothing'])
def test_only_a_quiet_view_is_moved_in_any_frontend(what):
    view,mesh=setup();canvas=view.canvas;canvas._entries={};canvas._world_text=[];canvas._selection_press=None
    add=canvas.add_mesh_arrays;clear=canvas.clear
    def added(mesh_,**options):
        handle=add(mesh_,**options);canvas._entries[len(canvas._entries)]=handle;return handle
    def cleared(**options):
        canvas._entries.clear();canvas._world_text.clear();canvas._selection_press=None;clear(**options)
    canvas.add_mesh_arrays=added;canvas.clear=cleared
    layout=None;frames=[]
    for z in (0.,1.,1.,2.):
        frame=scene(mesh,z);prepare_frame(snapshot(view),frame,layout);layout=frame._retained_frame_layout
        view.show(frame);frames.append(tuple(view._retained_result[1]))
        if len(frames)==2:
            # The next frame has the same coordinates and does not clear the canvas.
            if what=='marker':canvas._world_text.append({'at':1.})
            elif what=='gesture':canvas._selection_press=(12,34)
    assert frames[0]==frames[1]==frames[2]
    assert (frames[3]==frames[2])==(what=='nothing')
    assert not canvas._world_text and canvas._selection_press is None
