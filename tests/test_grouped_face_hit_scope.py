from anygeometry import EntityRef
from anyfem.selection import Selection
from anyfem.ui.scene import Scene,FacePatch
from test_viewport_commercial_selection import _viewport,_event,_hit
from any3dview.selection import SelectionGesture,SelectionOperation
from types import SimpleNamespace
import numpy as np


def patch(grouped=True):
    faces=(EntityRef('face',1),EntityRef('face',2))
    square=np.asarray(((0,0,0),(1,0,0),(1,1,0),(0,1,0)))
    return FacePatch(faces[0],[square,square+(2,0,0)],['blue','blue'],owners=faces,
        polygon_owners=[(faces[0],),(faces[1],)],grouped_pick=grouped)


def test_grouped_native_hits_expand_once_but_programmatic_refs_stay_exact(monkeypatch):
    selection=Selection('face');viewport=_viewport(monkeypatch,selection)
    viewport.canvas.capabilities=SimpleNamespace(smooth_normals=True)
    viewport.show(Scene(faces=[patch()]))
    callback=viewport.canvas.selection_callback
    callback(_event(_hit(1)))
    assert selection.items==[EntityRef('face',1),EntityRef('face',2)]
    callback(_event(_hit(1),_hit(2),operation=SelectionOperation.TOGGLE,gesture=SelectionGesture.WINDOW))
    assert not selection.items
    selection.apply([EntityRef('face',2)])
    assert selection.items==[EntityRef('face',2)]
    options=viewport.canvas.face_calls[-1][1]
    assert 'smooth_angle' in options
    assert options['tags']==''
    assert [len([owner for owner in binding.owners if owner.kind=='geometry.face']) for binding in options['bindings']]==[1,1]
    assert all(any(owner.kind=='presentation.face_group' for owner in binding.owners) for binding in options['bindings'])


def test_exposed_native_hits_remain_individual(monkeypatch):
    selection=Selection('face');viewport=_viewport(monkeypatch,selection);viewport.show(Scene(faces=[patch(False)]))
    viewport.canvas.selection_callback(_event(_hit(2)))
    assert selection.items==[EntityRef('face',2)]


def test_window_expands_each_shared_group_once_in_hit_order(monkeypatch):
    selection = Selection("face")
    viewport = _viewport(monkeypatch, selection)
    first, second, other = (EntityRef("face", i) for i in (1, 2, 3))
    visits = []

    class Group(tuple):
        def __iter__(self):
            visits.append(1)
            return super().__iter__()

    group = Group((first, second))
    viewport._grouped_face_hits = {first: group, second: group}
    viewport.canvas.selection_callback(_event(
        _hit(3), _hit(2), _hit(1), _hit(2), gesture=SelectionGesture.WINDOW,
    ))
    assert selection.ordered_items == (other, first, second)
    assert len(visits) == 1

    # An unsupported owner must still reach the rejection path, never clear.
    viewport.canvas.selection_callback(SimpleNamespace(hits=(object(),)))
    assert selection.ordered_items == (other, first, second)
    assert "no supported" in selection.last_rejection


def test_legacy_tag_hits_keep_order_and_use_the_same_group_operations():
    from anyfem.presentation.viewport import SceneViewport

    first, second, third = (EntityRef("face", i) for i in (1, 2, 3))
    selection = SimpleNamespace(mode="face", items=[third])
    selection.restore = lambda refs: setattr(selection, "items", list(refs))
    viewport = SceneViewport()
    viewport.initialize_state(selection)
    group = (first, second)
    viewport._grouped_face_hits = dict.fromkeys(group, group)
    hits = [SimpleNamespace(owner=None, key=f"ent_{key}") for key in ("face2", "face1", "edge1")]
    for operation, expected in (("add", [third, first, second]), ("toggle", [third]),
                                ("replace", [first, second]), ("remove", [])):
        viewport._handle_selection_event(SimpleNamespace(hits=hits, operation=operation))
        assert selection.items == expected
