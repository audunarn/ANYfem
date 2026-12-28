"""Exercise example activation and unsaved-document protection in Qt."""
import os
import pytest

if os.environ.get("ANYFEM_RUN_QT_TESTS") != "1":
    pytest.skip("set ANYFEM_RUN_QT_TESTS=1", allow_module_level=True)
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QMessageBox
from anyfem.structural_preparation import seam_policy_of
from test_qt_geometry_actions import qapp, window


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings
    from anyfem.ui.qt import app
    monkeypatch.setattr(app, "QSettings", lambda *_: QSettings(str(tmp_path/"layout.ini"), QSettings.IniFormat))


def test_examples_menu_creates_section(window, qapp, monkeypatch, tmp_path):
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.Ok)
    monkeypatch.setattr(window, "_confirm_discard", lambda: True)
    from PySide6.QtWidgets import QMenu
    file = next(menu for menu in window.menuBar().findChildren(QMenu) if menu.title() == "File")
    examples = next(menu for menu in file.findChildren(QMenu) if menu.title() == "Examples")
    assert window._actions["Floating barge section…"] in examples.actions()
    action = window._actions["Floating barge section…"]
    assert action.toolTip()
    action.trigger(); qapp.processEvents()
    assert len(window.project.geometry.faces) == 5
    assert len(window.project.edge_sections) == 188
    assert len([point for point in window.viewport._scene.points
                if point.ref is not None and point.ref.kind == "vertex"]) == 8
    assert len(window.tree._rows["Points"]) == 8
    assert window.session.dirty and window.viewport._scene.faces
    path = tmp_path/"barge.anyfem"
    window.save_project(path=str(path))
    window.new_project(); window.open_project(str(path))
    assert len(window.project.geometry.faces) == 5
    assert len(window.project.edge_sections) == 188
    from anyfem import commands
    from anygeometry.entities import EntityRef
    identifier = next(iter(window.project.geometry.vertices))
    before = window.project.geometry.vertex_position(identifier).copy()
    window.run(commands.MoveEntities((EntityRef("vertex", identifier),), (0,0,.05)))
    window.undo()
    import numpy as np
    np.testing.assert_allclose(window.project.geometry.vertex_position(identifier), before)
    assert len(window.project.edge_sections) == 188


def test_example_cancel_and_discard_declined(window, monkeypatch):
    original = window.project
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.Cancel)
    window.open_barge_example()
    assert window.project is original
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.Ok)
    monkeypatch.setattr(window, "_confirm_discard", lambda: False)
    window.open_barge_example()
    assert window.project is original


def test_examples_menu_creates_large_barge_with_bulkhead_openings(window, qapp, monkeypatch, tmp_path):
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.Ok)
    monkeypatch.setattr(window, "_confirm_discard", lambda: True)
    action = window._actions["Floating barge section — 15 m with bulkhead openings…"]
    assert action.toolTip()
    action.trigger(); qapp.processEvents()
    assert len(window.project.geometry.faces) == 6
    assert sum(len(face.holes) for face in window.project.geometry.faces.values()) == 6
    assert len(window.project.edge_sections) == 436
    assert window.project.target_size == .25
    assert window.session.dirty and window.viewport._scene.faces
    path = tmp_path/"barge15.anyfem"
    window.save_project(path=str(path))
    window.new_project(); window.open_project(str(path))
    assert len(window.project.geometry.faces) == 6
    assert sum(len(face.holes) for face in window.project.geometry.faces.values()) == 6
    assert len(window.project.edge_sections) == 436


def test_examples_menu_creates_drawing_barge_without_source_documents(window, qapp, monkeypatch):
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.Ok)
    monkeypatch.setattr(window, "_confirm_discard", lambda: True)
    action = window._actions["Drawing barge — 60 m structural example…"]
    assert action.toolTip()
    action.trigger()
    qapp.processEvents()
    assert len(window.project.geometry.faces) == 18
    assert len(window.project.edge_sections) > 1000
    assert window.panels["Mesh"].order.currentText() == "quadratic"
    assert window.viewport._scene.faces
    assert window.session.dirty


def test_examples_menu_creates_floating_tripod(window, qapp, monkeypatch, tmp_path):
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.Ok)
    monkeypatch.setattr(window, "_confirm_discard", lambda: True)
    action = window._actions["Floating tripod — 12 m columns, 16 m draft…"]
    assert action.toolTip()
    action.trigger(); qapp.processEvents()
    assert len(window.project.geometry.faces) == 453
    assert len(window.project.wet_surfaces) == 6
    assert window.session.dirty and window.viewport._scene.faces
    solve = window.panels["Solve"]
    assert solve.analysis.currentText() == "Linear static"
    settings = solve.settings()
    assert (settings["inertia_relief"], settings["constraint_mode"]) == (True, "nullspace")
    mesh = window.panels["Mesh"]
    assert (mesh.strategy_token(), mesh.size.text(), mesh.order.currentText()) == ("quad_first", "0.5", "linear")
    from anyfem.plan_handover import plan_shelf
    own, example = plan_shelf(window).request(window.project).kept
    path = tmp_path/"tripod.anyfem"
    window.save_project(path=str(path))
    window.new_project(); assert len(plan_shelf(window).request(window.project).kept) == 1
    window.open_project(str(path))
    assert plan_shelf(window).request(window.project).kept == (own,)        # its crossings are found again there
    window.open_tripod_example()
    other, again = plan_shelf(window).request(window.project).kept; assert again == example and other != own
    window.open_project(str(path))
    assert len(window.project.geometry.faces) == 453
    assert len(window.project.face_sections) == 453
    assert seam_policy_of(window.project.native_mesh_settings) == "ring_split"
    assert window.panels["Mesh"].strategy_token() == "quad_first"


def test_examples_menu_creates_the_leg_section(window, qapp, monkeypatch, tmp_path):
    original = window.project
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.Cancel)
    action = window._actions["Tripod leg section — ring girders at 4 m…"]
    assert action.toolTip()
    action.trigger(); qapp.processEvents()
    assert window.project is original
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.Ok)
    monkeypatch.setattr(window, "_confirm_discard", lambda: True)
    solve = window.panels["Solve"]; solve.analysis.setCurrentText("Modal")
    assert solve.analysis.currentText() == "Modal"
    action.trigger(); qapp.processEvents()
    assert solve.analysis.currentText() == "Linear static"
    path = tmp_path/"leg.anyfem"
    for saved in (False, True):
        if saved:
            window.save_project(path=str(path))
            window.new_project(); window.open_project(str(path))
        assert (len(window.project.geometry.faces), len(window.project.edge_sections)) == (240, 528)
        assert window.viewport._scene.faces and window.session.dirty is not saved


def test_tripod_example_cancel_keeps_project(window, monkeypatch):
    original = window.project
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.Cancel)
    window.open_tripod_example()
    assert window.project is original


def test_opening_another_project_restores_default_solve_controls(window, qapp, monkeypatch):
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.Ok)
    monkeypatch.setattr(window, "_confirm_discard", lambda: True)
    window._actions["Floating tripod — 12 m columns, 16 m draft…"].trigger(); qapp.processEvents()
    solve = window.panels["Solve"]
    assert solve.settings()["inertia_relief"] is True
    from anyfem.model.project import Project
    window._set_project(Project()); qapp.processEvents()
    settings = solve.settings()
    assert settings["inertia_relief"] is False
    assert settings["constraint_mode"] == "transformation"


def test_failed_project_switch_keeps_the_solve_controls(window, qapp, monkeypatch):
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.Ok)
    monkeypatch.setattr(window, "_confirm_discard", lambda: True)
    window._actions["Floating tripod — 12 m columns, 16 m draft…"].trigger(); qapp.processEvents()
    solve = window.panels["Solve"]
    before = solve.settings()
    assert before["inertia_relief"] is True
    base = type(window).__mro__[1]

    def failing(self, *args, **kwargs):
        raise OSError("recovery write failed")
    monkeypatch.setattr(base, "_set_project", failing)
    from anyfem.model.project import Project
    with pytest.raises(OSError):
        window._set_project(Project())
    assert solve.settings() == before
