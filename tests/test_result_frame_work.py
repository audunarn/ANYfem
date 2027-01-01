"""Frame preparation resolves shared owners once and keeps the conservative path elsewhere."""
import numpy as np
import pytest
from anyfem.post.fields import Field
from anyfem.presentation import retained_results
from anyfem.presentation.frame_updates import snapshot, prepare_frame
from anyfem.presentation.retained_results import _scene_elements, _NO_ELEMENT, prepare
from anyfem.ui.scene import FacePatch, MeshEntityRef, Polyline, Scene
from test_result_frame_reuse import setup


def _square(z=0.):
    return np.array([[0., 0., z], [1., 0., z], [1., 1., z], [0., 1., z]])


def _many(mesh, count, z=0., shared=False):
    """``count`` quads, one element each, or all of element 1 when ``shared``."""
    mesh.shells = {i + 1: (1, 2, 3, 4) for i in range(count)}
    owners = None if shared else [(MeshEntityRef('element', i + 1),) for i in range(count)]
    return Scene(
        faces=[FacePatch(MeshEntityRef('element', 1), [_square(z) for _ in range(count)], ['red'] * count,
                         polygon_owners=owners)],
        result_field=Field('sx', 'Pa', element_values={i + 1: float(i) for i in range(count)}),
        result_mesh=mesh, result_scalar_range=(0., 10.), result_colormap=((0., '#0000ff'), (1., '#ff0000')))


def _counting(monkeypatch):
    calls = []
    original = retained_results.element_id

    def counted(owners):
        calls.append(owners)
        return original(owners)

    monkeypatch.setattr(retained_results, 'element_id', counted)
    return calls


def test_patch_without_polygon_owners_resolves_its_element_once(monkeypatch):
    view, mesh = setup()
    scene = _many(mesh, 50, shared=True)
    calls = _counting(monkeypatch)
    prepared = prepare_frame(snapshot(view), scene)
    assert len(calls) == 1          # the starting revision resolved all 50 polygons
    np.testing.assert_array_equal(prepared[1][0][0].element_ids, [1])
    assert len(prepared[1][0][0].triangles) == 100
    calls.clear()
    faces, _lines = _scene_elements(scene)
    assert len(calls) == 1
    np.testing.assert_array_equal(faces[0], [1] * 50)


def test_prepared_frame_equals_canonical_preparation_for_per_polygon_owners():
    view, mesh = setup()
    scene = _many(mesh, 7, .5)
    scene.lines = [Polyline(MeshEntityRef('element', 3), np.array([[0., 0., 0.], [1., 1., 1.]]), color='red')]
    expected = prepare(view, scene)
    actual = prepare_frame(snapshot(view), scene)
    assert len(actual[1]) == len(expected[1])
    for (mesh_a, _oa), (mesh_e, _oe) in zip(actual[1], expected[1]):
        np.testing.assert_array_equal(mesh_a.positions, mesh_e.positions)
        np.testing.assert_array_equal(mesh_a.element_ids, mesh_e.element_ids)
        np.testing.assert_array_equal(mesh_a.element_scalars, mesh_e.element_scalars)
    assert scene._retained_frame_layout.members == [('face', [0]), ('line', [0])]


def test_mutated_owners_are_resolved_again():
    view, mesh = setup()
    scene = _many(mesh, 4)
    first, _ = _scene_elements(scene)
    np.testing.assert_array_equal(first[0], [1, 2, 3, 4])
    scene.faces[0].polygon_owners[2] = (MeshEntityRef('element', 9),)
    second, _ = _scene_elements(scene)
    np.testing.assert_array_equal(second[0], [1, 2, 9, 4])
    prepared = prepare_frame(snapshot(view), scene)
    np.testing.assert_array_equal(sorted(prepared[1][0][0].element_ids), [1, 2, 4, 9])
    scene.faces[0].owners = (MeshEntityRef('element', 5),)
    scene.faces[0].polygon_owners = None
    third, _ = _scene_elements(scene)
    np.testing.assert_array_equal(third[0], [5] * 4)


def test_custom_and_malformed_patches_keep_the_polygon_by_polygon_path():
    class Hooked(FacePatch):
        def owners_for_polygon(self, index):
            return (MeshEntityRef('element', 10 + index),)

    patch = Hooked(MeshEntityRef('element', 1), [_square()] * 3, ['red'] * 3)
    faces, _ = _scene_elements(Scene(faces=[patch]))
    np.testing.assert_array_equal(faces[0], [10, 11, 12])
    short = FacePatch(MeshEntityRef('element', 1), [_square()] * 3, ['red'] * 3,
                      polygon_owners=[(MeshEntityRef('element', 1),)] * 3)
    short.polygon_owners.pop()
    with pytest.raises(IndexError):
        _scene_elements(Scene(faces=[short]))
    hooked = FacePatch(MeshEntityRef('element', 1), [_square()] * 2, ['red'] * 2)
    hooked.owners_for_polygon = lambda index: (MeshEntityRef('element', 7),)
    faces, _ = _scene_elements(Scene(faces=[hooked]))
    np.testing.assert_array_equal(faces[0], [7, 7])


def test_patch_with_a_polygon_without_element_stays_an_overlay():
    view, mesh = setup()
    scene = _many(mesh, 3)
    scene.faces[0].polygon_owners[1] = (MeshEntityRef('node', 1),)
    faces, _ = _scene_elements(scene)
    assert faces[0][1] == _NO_ELEMENT
    groups, remaining, members = retained_results._collect_primitives(snapshot(view), scene)
    assert not groups and len(remaining.faces) == 1 and remaining.faces[0] is scene.faces[0] and members == []


class _Unreadable:
    @property
    def kind(self):
        raise RuntimeError('a later owner was read')


def _later_owner_unreadable(mesh, cls=FacePatch):
    patch = cls(MeshEntityRef('element', 1), [_square()] * 2, ['red'] * 2,
                polygon_owners=[(MeshEntityRef('node', 1),), (_Unreadable(),)])
    return patch, Scene(faces=[patch], result_mesh=mesh)


def test_owners_after_the_first_without_element_are_not_read(monkeypatch):
    view, mesh = setup()
    patch, scene = _later_owner_unreadable(mesh)
    calls = _counting(monkeypatch)
    _groups, remaining, _members = retained_results._collect_primitives(snapshot(view), scene)
    assert len(calls) == 1 and len(remaining.faces) == 1 and remaining.faces[0] is patch
    # Reading every polygon, as the element index does, still reaches it.
    with pytest.raises(RuntimeError):
        _scene_elements(scene)


def test_inherited_and_instance_hooks_are_resolved_polygon_by_polygon():
    view, mesh = setup()

    class Inherits(FacePatch):
        pass

    patch, scene = _later_owner_unreadable(mesh, Inherits)
    _groups, remaining, _members = retained_results._collect_primitives(snapshot(view), scene)
    assert remaining.faces[0] is patch           # stopped at the first polygon, as before
    asked = []
    plain = FacePatch(MeshEntityRef('element', 1), [_square()] * 3, ['red'] * 3)
    plain.owners_for_polygon = lambda index: asked.append(index) or (MeshEntityRef('node', 1),)
    _groups, remaining, _members = retained_results._collect_primitives(
        snapshot(view), Scene(faces=[plain], result_mesh=mesh))
    assert asked == [0] and remaining.faces[0] is plain
    listed = FacePatch(MeshEntityRef('element', 1), [_square()], ['red'], owners=[MeshEntityRef('element', 1)])
    faces, _ = _scene_elements(Scene(faces=[listed]))
    np.testing.assert_array_equal(faces[0], [1])


def test_owners_replaced_by_the_style_after_resolution_are_not_reread():
    view, mesh = setup()
    scene = _many(mesh, 3)
    patch = scene.faces[0]
    resolved = list(patch.polygon_owners)
    view = snapshot(view)
    style = view._face_style

    def replacing(face):
        result = style(face)
        face.polygon_owners[:] = [(MeshEntityRef('element', 9),)]   # shorter, and different
        return result

    view._face_style = replacing
    groups, remaining, _members = retained_results._collect_primitives(view, scene)
    (items,) = groups.values()
    assert not remaining.faces
    assert [item[1] for item in items] == [1, 2, 3]
    assert [item[2] for item in items] == resolved


def test_shared_owner_patch_shortened_by_the_style_still_fails_as_before():
    view, mesh = setup()
    scene = _many(mesh, 3, shared=True)
    view = snapshot(view)
    style = view._face_style
    view._face_style = lambda face: (style(face), face.polygons.pop())[0]
    with pytest.raises(IndexError):
        retained_results._collect_primitives(view, scene)


def test_blanking_frames_still_validates_every_record():
    from anyfem.presentation.frame_template import _drop_coordinates
    from anyfem.presentation.frame_updates import FrameLayout
    patch = FacePatch(MeshEntityRef('element', 1), [_square()] * 2, ['red'] * 2,
                      outline_groups=[0, 1])
    patch.outline_groups = [0]      # broken after construction: replace must say so
    template = type('T', (), dict(scene=Scene(faces=[patch]), lines=0,
                                  layout=FrameLayout(None, b'', [], [], None)))
    with pytest.raises(ValueError):
        _drop_coordinates(template, 1)


def test_schema_rows_are_the_per_primitive_tuples():
    from anyfem.presentation.frame_updates import _schema
    view, mesh = setup()
    scene = _many(mesh, 5)
    groups, remaining, _members = retained_results._collect_primitives(snapshot(view), scene)
    rows = _schema(snapshot(view), scene, groups, remaining)[3]
    assert rows == tuple((key, tuple((eid, tuple(owners), points.shape, nodes)
                                     for points, eid, owners, nodes, _ in items))
                         for key, items in groups.items())
    assert len(rows[0][1]) == 5
