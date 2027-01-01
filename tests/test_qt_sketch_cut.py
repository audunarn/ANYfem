"""Preview and cancel must not mutate the accepted plate."""
import os
import numpy as np
import pytest
if os.environ.get("ANYFEM_RUN_QT_TESTS") != "1":
    pytest.skip("set ANYFEM_RUN_QT_TESTS=1", allow_module_level=True)
from anygeometry import EntityRef
from anyfem import commands
from anyfem.ui.qt.sketch_cut import SketchCutDialog
from test_qt_geometry_actions import qapp, window
from test_sketch_plate_cut import circle_definition


def test_the_preview_says_that_the_plate_is_divided(window, qapp):
    pytest.importorskip("anygeometry._opening_over_edge")
    from anygeometry import SketchDefinition
    vertices = [window.run(commands.AddPoint(*point)) for point in
                ((0, 0, 0), (8, 0, 0), (8, 6, 0), (0, 6, 0))]
    window.run(commands.AddPlate(vertices))
    across = SketchDefinition({"a": (3, -1), "b": (4, -1), "c": (4, 7), "d": (3, 7)}, tuple("abcd"))
    source = window.run(commands.AddPlaneSketch(across, (0, 0, 0), (0, 0, 1), (1, 0, 0)))
    dialog = SketchCutDialog(window, source.feature_id)
    dialog.preview()
    assert dialog.apply_button.isEnabled() and "divides the plate into 2" in dialog.status.text(), dialog.status.text()
    dialog.accept()
    window.run(dialog.command)
    assert len(window.project.geometry.faces) == 2
    dialog.deleteLater()


def test_the_user_sees_what_a_line_load_loses(window, qapp):
    pytest.importorskip("anygeometry._opening_over_edge")
    from anygeometry import SketchDefinition
    vertices = [window.run(commands.AddPoint(*point)) for point in
                ((0, 0, 0), (8, 0, 0), (8, 6, 0), (0, 6, 0))]
    window.run(commands.AddPlate(vertices))
    geometry = window.project.geometry
    low = next(i for i in geometry.edges if all(abs(geometry.sample_edge(i, [t])[0][1]) < 1e-9 for t in (0., 1.)))
    window.project.load_case().add_line_load(EntityRef("edge", low), (0., 0., -100.))
    notch = SketchDefinition({"a": (3, -1), "b": (5, -1), "c": (5, 1), "d": (3, 1)}, tuple("abcd"))
    source = window.run(commands.AddPlaneSketch(notch, (0, 0, 0), (0, 0, 1), (1, 0, 0)))
    dialog = SketchCutDialog(window, source.feature_id)
    dialog.preview()
    assert "200 N of 800 N is not applied" in dialog.status.text(), dialog.status.text()
    dialog.accept()
    window.run(dialog.command)
    window.refresh_all()
    assert "200 N of 800 N is not applied" in window._told_lost_loads[1]
    labels, items = [], [window.tree._model.invisibleRootItem()]
    while items:
        item = items.pop()
        labels.append(item.text())
        items += [item.child(i) for i in range(item.rowCount())]
    assert any("2 of 8 m in an opening, 200 N not applied" in label for label in labels), labels
    dialog.deleteLater()


def test_cut_preview_cancel_and_accept(window, qapp):
    vertices = [window.run(commands.AddPoint(*point)) for point in
                ((0, 0, 0), (8, 0, 0), (8, 6, 0), (0, 6, 0))]
    face = window.run(commands.AddPlate(vertices))
    source = window.run(commands.AddPlaneSketch(circle_definition(), (0, 0, 0), (0, 0, 1), (1, 0, 0)))
    window.selection.set_mode("face")
    window.selection.restore((EntityRef("face", face),))
    original = window.viewport._scene
    dialog = SketchCutDialog(window, source.feature_id)
    dialog.preview()
    assert dialog.apply_button.isEnabled(), dialog.status.text()
    assert not window.project.geometry.faces[face].holes
    assert window.viewport._scene is not original
    dialog.reject()
    restored = window.viewport._scene
    assert len(restored.faces) == len(original.faces)
    for before_face, after_face in zip(original.faces, restored.faces):
        assert len(before_face.polygons) == len(after_face.polygons)
        for before, after in zip(before_face.polygons, after_face.polygons):
            np.testing.assert_array_equal(before, after)
    assert not window.project.geometry.faces[face].holes
    window.run(dialog.command)
    assert len(window.project.geometry.faces[face].holes) == 1
    dialog.deleteLater()
