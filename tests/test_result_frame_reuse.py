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


def test_frame_preparation_resolves_each_polygon_once(monkeypatch):
    view, mesh = setup()
    first = scene(mesh)
    patch = first.faces[0]
    patch.polygons *= 3
    patch.colors *= 3
    first.lines = [
        Polyline(MeshEntityRef("element", 1), np.array([[0., 0., 0.], [0., 1., 0.], [1., 1., 0.]]),
                 color="red"),
        Polyline(None, np.array([[0., 0., 0.], [1., 1., 1.]]), color="blue", annotation=True),
    ]
    visits = []
    original = patch.owners_for_polygon

    def owners(index):
        visits.append(index)
        return original(index)

    monkeypatch.setattr(patch, "owners_for_polygon", owners)
    prepared = prepare_frame(snapshot(view), first)
    assert visits == [0, 1, 2]
    assert first._retained_frame_layout.members == [("face", [0]), ("line", [0])]
    assert len(prepared[1][1][0].lines) == 2
    assert prepared[2].lines == first.lines[1:]
    visits.clear()
    prepare_frame(snapshot(view), first, first._retained_frame_layout)
    assert visits == [0, 1, 2]


def test_resident_colour_accounting_uses_identity_in_all_publication_paths():
    import sys
    from anyfem.presentation.retained_results import cpu_color_bytes
    view, mesh = setup()
    first = scene(mesh)
    a, b = ("".join(chars) for chars in (["#ab", "cdef"], ["#a", "bcdef"]))
    assert a == b and a is not b
    colors = [a, b, a]
    first.faces[0].colors = colors
    first.faces.append(first.faces[0])
    first.lines = [Polyline(None, np.array([[0., 0., 0.], [1., 1., 1.]]), color=b)]
    expected = sum(map(sys.getsizeof, (colors, a, b)))
    assert cpu_color_bytes(first) == expected
    assert cpu_color_bytes(first, ([(0, colors), (1, colors)], [(0, b)])) == expected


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


def test_opacity_change_keeps_packed_owners_but_replaces_style_and_layout_token():
    view, mesh = setup()
    first = scene(mesh)
    prepare_frame(snapshot(view), first)
    layout = first._retained_frame_layout
    view._visualization = replace(view._visualization, surface_opacity=.45)
    second = scene(mesh, .5, 7)
    with patch("anyfem.presentation.frame_updates.prepare", side_effect=AssertionError("repacked owners")):
        prepared = prepare_frame(snapshot(view), second, layout)
    actual, options = prepared[1][0]
    expected, canonical = prepare(view, second)[1][0]
    np.testing.assert_array_equal(actual.positions, expected.positions)
    np.testing.assert_array_equal(actual.element_scalars, expected.element_scalars)
    assert options["owners"] is layout.batches[0][1]["owners"]
    assert options["opacity"] == canonical["opacity"] == .45
    assert layout.batches[0][1]["opacity"] == 1.
    assert second._retained_topology_key != first._retained_topology_key
    changed = scene(mesh)
    changed.faces[0].ref = MeshEntityRef("element", 2)
    fresh = prepare_frame(snapshot(view), changed, layout)
    assert fresh[1][0][1]["owners"] is not options["owners"]


def test_repeated_nodal_frames_never_compute_discarded_element_means():
    view, mesh = setup()
    first, second = scene(mesh), scene(mesh, .5)
    for frame in (first, second):
        frame.faces[0].polygon_node_ids = [(1, 2, 3, 4)]
        frame.result_field = Field("u", "m", node_values={1: .2, 2: .3, 3: .4})
    prepare_frame(snapshot(view), first)
    with patch("anyfem.presentation.frame_updates.scalar_values", side_effect=AssertionError("unused means")):
        prepared = prepare_frame(snapshot(view), second, first._retained_frame_layout)
    actual = prepared[1][0][0]
    assert actual.element_scalars is None
    np.testing.assert_array_equal(actual.node_scalars, np.array([.2, .3, .4, np.nan], dtype=np.float32))


@pytest.mark.parametrize('times',[1,9])
def test_component_refused_in_place_restores_the_contour_and_reports_it(times):
    view,mesh=setup();first=scene(mesh);prepare_frame(snapshot(view),first);view.show(first)
    handles=tuple(view._retained_result[1]);before=[(h.mesh.element_scalars.copy(),h.appearance) for h in handles]
    accept=MeshHandle.update_appearance;refusals=[]
    def refuse(handle,**values):
        accept(handle,**values)
        if handle is handles[-1] and values['scalar_range']==(1.,9.) and len(refusals)<times:
            refusals.append(1);raise ValueError('refused')
    field=Field('sy','Pa',element_values={1:5.})
    with patch.object(MeshHandle,'update_appearance',refuse),pytest.raises(ValueError,match='refused'):
        view.update_result_field(field,scalar_range=(1.,9.),colormap=((0.,'#000000'),(1.,'#ffffff')),legend={})
    for handle,(values,appearance) in zip(handles,before):
        np.testing.assert_array_equal(handle.mesh.element_scalars,values);assert handle.appearance==appearance
    assert view._scene is first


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


def test_a_component_that_cannot_be_taken_back_leaves_nothing_to_switch():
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
    with patch.object(MeshHandle,'update_appearance',refuse),pytest.raises(ValueError,match='refused'):
        view.update_result_field(field,scalar_range=(1.,9.),colormap=((0.,'#000000'),(1.,'#ffffff')),legend={})
    # Not part of two contours: nothing, until something is drawn anew.
    assert view._scene is first and all(handle.removed for handle in view.canvas.handles)
    assert view.update_result_field(field,scalar_range=(1.,9.),colormap=((0.,'#000000'),(1.,'#ffffff')),legend={}) is False
    view._render_scene(first)
    assert [handle.mesh.element_scalars.tolist() for handle in view._retained_result[1]]==[[2.],[3.]]


def test_a_line_without_a_segment_is_prepared():
    view,mesh=setup();drawn=scene(mesh);drawn.lines=[Polyline(MeshEntityRef('element',2),np.zeros((1,3)))]
    batches=prepare(view,drawn)[1]
    assert [len(batch.positions) for batch,_ in batches]==[4,0]
    prepare_frame(snapshot(view), drawn)
    reused = prepare_frame(snapshot(view), drawn, drawn._retained_frame_layout)
    assert [batch.positions.shape for batch, _ in reused[1]] == [(4, 3), (0, 3)]


def test_mixed_result_owners_keep_the_complete_patch_in_the_overlay():
    view, mesh = setup()
    drawn = scene(mesh)
    patch = drawn.faces[0]
    mixed = replace(patch, polygons=patch.polygons * 2, colors=patch.colors * 2,
                    polygon_owners=[(patch.ref,), ()])
    drawn.faces.append(mixed)
    prepared = prepare_frame(snapshot(view), drawn)
    assert prepared[2].faces == [mixed]
    assert drawn._retained_frame_layout.members == [("face", [0])]
    assert len(prepared[1][0][0].positions) == 4


def test_a_refused_frame_is_never_drawn_or_switched_later():
    view,mesh=setup();add_=view.canvas.add_mesh_arrays;view.show(scene(mesh));refusing=[]
    def limited(mesh_,**options):
        if refusing:refusing.pop();raise ValueError('refused')
        return add_(mesh_,**options)
    view.canvas.add_mesh_arrays=limited
    options=dict(scalar_range=(0.,10.),colormap=((0.,'#000000'),(1.,'#ffffff')),legend=None)
    for z in (1.,2.):
        # One upload is refused, the next would be accepted: nothing is drawn with it.
        refusing.append(1)
        with pytest.raises(ValueError,match='refused'):view.show(scene(mesh,z))
        assert all(handle.removed for handle in view.canvas.handles) and view._retained_result is None
        assert view.update_result_field(Field('sy','Pa',element_values={1:7.}),**options) is False


def test_an_unchanged_live_drawing_prepared_by_the_worker_stays():
    import anyfem.application.workflow as workflow
    from anyfem.application.workflow import WorkbenchWorkflow
    view,mesh=setup();view.show(scene(mesh))
    class App(WorkbenchWorkflow):
        solution=project=None;shape_index=0
        def _result_case_name(self,shape):return 'case'
    app=App();app.viewport=view;app.solution=SimpleNamespace();app._show_attributes=SimpleNamespace(get=lambda:False)
    panel=SimpleNamespace(colour_limits=lambda:None,colormap=lambda:None,display_units=lambda:'SI (m / Pa)',
        show_result_nodes=lambda:False,show_result_supports=lambda:False,show_result_loads=lambda:False,
        show_result_masses=lambda:False,show_imperfect_reference=lambda:False)
    shape=SimpleNamespace(built=SimpleNamespace(mesh=mesh));handles=tuple(view._retained_result[1])
    for value in (3.,4.,5.):
        built=scene(mesh,0,value)
        with patch.object(workflow,'build_result_scene',lambda *args,**kwargs:built):
            build=app._live_drawing_policy(panel,shape,'sx');_key,ready=build(built.result_field,0.)
            assert build(built.result_field,0.,lambda:True) is None
        assert '_retained_topology_key' not in ready.__dict__
        view.show(ready);app._live_frame_layout=ready.__dict__.get('_retained_frame_layout')
        assert tuple(view._retained_result[1])==handles and not any(handle.removed for handle in handles)
        np.testing.assert_array_equal(handles[0].mesh.element_scalars,[value])


def test_a_refused_live_drawing_is_not_switched_in_place():
    import anyfem.application.workflow as workflow
    from anyfem.application.workflow import WorkbenchWorkflow
    view,mesh=setup();built=scene(mesh,1.,7);scales=[0.];switched=[]
    class App(WorkbenchWorkflow):
        solution=project=None;_view_mode='results'
        def current_shape(self):return shape
        def _result_case_name(self,shape):return 'case'
        def _update_view_label(self):pass
        def set_status(self,*args,**kwargs):pass
        def _with_attributes(self,scene,**kwargs):return scene
    shape=SimpleNamespace(status='ok',built=SimpleNamespace(mesh=mesh))
    app=App();app.solution=shape;app._show_attributes=SimpleNamespace(get=lambda:False)
    def refuse(scene):raise ValueError('refused')
    app.viewport=SimpleNamespace(visualization=view._visualization,_commercial_selection=True,active_backend='software',
        _scene=None,_retained_result=None,show=lambda scene:None,update_result_field=lambda *a,**k:switched.append(1) or True)
    app.panels={'Results':SimpleNamespace(ensure_compatible_field=lambda:None,field_name=lambda:'sx',scale_value=lambda shape:scales[0],
        colour_limits=lambda:None,colormap=lambda:None,display_units=lambda:'SI (m / Pa)',
        show_result_nodes=lambda:False,show_result_supports=lambda:False,show_result_loads=lambda:False,
        show_result_masses=lambda:False,show_imperfect_reference=lambda:False)}
    with patch.object(workflow,'build_result_scene',lambda *args,**kwargs:built):
        app._persisted_drawing=app._persisted_frame_scene=app._persisted_frame_layout=object()
        app._publish_results_field(built.result_field)
        # Nothing of the saved result shown before is kept with its mesh.
        assert app._persisted_drawing is app._persisted_frame_scene is app._persisted_frame_layout is None
        scales[0]=1.;accept,app.viewport.show=app.viewport.show,refuse
        with pytest.raises(ValueError,match='refused'):app._publish_results_field(built.result_field)
        scales[0]=0.;app.viewport.show=accept
        assert app._publish_results_field(built.result_field) is True and not switched
        assert app._publish_results_field(built.result_field) is True and switched


def test_values_refused_with_the_earlier_range_are_accepted_with_their_own():
    from any3dview.webgpu.renderer import scalar_payload
    view,mesh=setup();first=scene(mesh,0,1e-21);first.result_scalar_range=(0.,1e-21);view.show(first)
    handle=view._retained_result[1][0]
    handle.update_appearance(scalar_range=(0.,1e-21),colormap=first.result_colormap)  # as the viewer adds it
    handle._validate_mesh=lambda candidate:scalar_payload(candidate,handle.appearance)
    switch=lambda name,value,high:view.update_result_field(Field(name,'Pa',element_values={1:value}),
        scalar_range=(0.,high),colormap=first.result_colormap,legend=None)
    # Inadmissible with its own range too: the contour that was drawn is kept.
    with pytest.raises(ValueError,match='scalar domain'):switch('sy',2e19,2e-21)
    assert handle.mesh.element_scalars.tolist()==[np.float32(1e-21)] and handle.appearance.scalar_range==(0.,1e-21)
    assert view._scene is first
    assert switch('sz',2e19,2e19) is True and view._scene.result_field.name=='sz'
    assert handle.mesh.element_scalars.tolist()==[np.float32(2e19)] and handle.appearance.scalar_range==(0.,2e19)
    with np.errstate(under='raise'):assert switch('sx',1e-30,1e-30) is True
    assert handle.mesh.element_scalars.tolist()==[np.float32(1e-30)] and handle.appearance.scalar_range==(0.,1e-30)


def test_the_camera_sample_follows_a_quick_switch():
    from anyfem.presentation.interaction_scene import camera_scene
    view,mesh=setup();first=scene(mesh);view.show(first,interaction_scene=camera_scene(first))
    options=dict(scalar_range=(0.,10.),colormap=((0.,'#000000'),(1.,'#ffffff')),legend=None)
    assert view.update_result_field(Field('sy','Pa',element_values={1:10.}),**options) is True
    assert view._interaction_scene.faces[0].colors==view._scene.faces[0].colors==['#ffffff']
    # A view that is drawn without one gets none.
    view.show(scene(mesh))
    assert view.update_result_field(Field('sy','Pa',element_values={1:10.}),**options) is True
    assert view._interaction_scene is None


def validating(view):
    """The value checks of the WebGPU backend, on upload and on every change."""
    from any3dview.webgpu.renderer import scalar_payload
    upload=view.canvas.add_mesh_arrays
    def add_mesh_arrays(mesh,**options):
        handle=upload(mesh,**options)
        handle.update_appearance(scalar_range=options.get('scalar_range'),colormap=options.get('colormap'))
        scalar_payload(mesh,handle.appearance)
        handle._validate_mesh=lambda candidate:scalar_payload(candidate,handle.appearance)
        return handle
    view.canvas.add_mesh_arrays=add_mesh_arrays


@pytest.mark.parametrize('before,after',[((1e-21,0.),(0.,2e19)),((2e19,0.),(0.,1e-30))])
def test_a_redraw_of_the_same_geometry_accepts_what_a_new_drawing_accepts(before,after):
    # As after another request reopened the saved result: no layout is passed on.
    view,mesh=setup();validating(view);mesh.beams={2:(1,2)}
    def drawing(values):
        made=scene(mesh);points=made.faces[0].polygons[0]
        made.lines.append(Polyline(MeshEntityRef('element',2),points[:2]+(0.,0.,1.),color='red'))
        made.result_field=Field('sx','Pa',element_values=dict(enumerate(values,1)));made.result_scalar_range=(0.,max(values))
        prepare_frame(snapshot(view),made);return made
    first,second=drawing(before),drawing(after)
    assert first._prepared_result_batches[0]==second._prepared_result_batches[0]
    assert len(first._prepared_result_batches[1])==2
    with np.errstate(under='raise'):view.show(first);view.show(second)
    handles=view._retained_result[1]
    assert {handle.appearance.scalar_range for handle in handles}=={(0.,max(after))}
    assert sorted(value for handle in handles for value in handle.mesh.element_scalars.tolist())==sorted(float(np.float32(value)) for value in after)
    assert view._scene is second and not any(handle.removed for handle in handles)


def test_a_redraw_that_fails_midway_leaves_no_mixed_contour():
    view,mesh=setup();first=scene(mesh);prepare_frame(snapshot(view),first);view.show(first);handles=list(view._retained_result[1])
    calls=[];clear,redraw=view.canvas.clear,view.canvas.redraw
    view.canvas.clear=lambda **options:(calls.append('clear'),clear(**options))
    view.canvas.redraw=lambda:(calls.append('redraw'),redraw())
    second=scene(mesh,value=9);prepare_frame(snapshot(view),second)
    with patch.object(MeshHandle,'update_appearance',side_effect=RuntimeError('lost')),pytest.raises(RuntimeError,match='lost'):view.show(second)
    assert view._retained_result is None and all(handle.removed for handle in handles)
    assert calls==['clear','redraw']  # or the host keeps showing the last picture
    view.show(second);assert view._retained_result[1][0].mesh.element_scalars.tolist()==[9.]
