"""Measure shows the value with its unit, and says when it is approximate and why."""
import os
from types import SimpleNamespace

import pytest

from anygeometry import EntityRef, GeometryError

from anyfem import Project, commands
from anyfem.model.units import unit_profile

qt = pytest.mark.skipif(os.environ.get("ANYFEM_RUN_QT_TESTS") != "1", reason="real Qt test")


def model(units="SI-m-N-Pa"):
    """A 3 x 4 m plate, and a point 2 m off a cylinder of radius 1 m."""
    project = Project()
    project.units = unit_profile(units)
    corners = project.geometry.add_points(((0, 0, 0), (3, 0, 0), (3, 4, 0), (0, 4, 0)))
    plate = project.geometry.add_plate(corners)
    commands.CommandStack(project).run(commands.AddCylinder(radius=1.0, height=2.0, origin=(10, 0, 0)))
    off = project.geometry.add_points(((13, 0, 1),))[0]
    curved = max(face for face in project.geometry.faces if face != plate)
    return project, plate, corners, off, curved


def window(project):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from anyfem.ui.qt.app import QtFemWindow

    QApplication.instance() or QApplication([])
    main = QtFemWindow(project)
    panel = main.panels["Geometry"]
    panel.load_values("MeasureGeometry")
    return main, panel


def measure(panel, references, quantity="auto"):
    panel.fields["references"][0].setText(references)
    panel.fields["quantity"][0].setText(quantity)
    panel.execute()
    return panel.feedback.text()


@qt
@pytest.mark.parametrize("units,area,distance", [("SI-m-N-Pa", "12 m^2", "5 m"), ("SI-mm-N-MPa", "1.2e+07 mm^2", "5000 mm")])
def test_the_window_shows_the_value_in_the_project_units(units, area, distance):
    project, plate, corners, _off, _curved = model(units)
    main, panel = window(project)
    assert area in measure(panel, f"face:{plate}")
    text = measure(panel, f"vertex:{corners[0]}, vertex:{corners[2]}")
    assert distance in text and "approximate" not in text
    assert distance in main.statusBar().currentMessage()


@qt
def test_the_window_shows_a_position_and_an_angle():
    project, plate, corners, _off, _curved = model()
    _main, panel = window(project)
    assert "(3, 4, 0) m" in measure(panel, f"vertex:{corners[2]}")
    loop = project.geometry.faces[plate].loop
    assert "90 deg" in measure(panel, f"edge:{loop[0].edge}, edge:{loop[1].edge}", "angle")


@qt
def test_the_window_says_that_a_value_is_approximate_and_why():
    project, _plate, _corners, off, curved = model()
    _main, panel = window(project)
    result = commands.CommandStack(project).query(
        commands.MeasureGeometry((EntityRef("vertex", off), EntityRef("face", curved))))
    assert result.accuracy == "approximate" and result.note
    text = measure(panel, f"vertex:{off}, face:{curved}")
    assert "about" in text and "approximate" in text and result.note in text and " m" in text


@qt
def test_a_reference_that_cannot_be_read_leaves_no_earlier_value():
    project, plate, _corners, _off, _curved = model()
    _main, panel = window(project)
    assert "12 m^2" in measure(panel, f"face:{plate}")
    panel.fields["references"][0].setText("invalid-reference")
    panel.apply.click()
    assert "12 m^2" not in panel.feedback.text()


@qt
@pytest.mark.parametrize("change", ["selection", "model", "units", "operation", "fields", "check"])
def test_a_measurement_does_not_stay_when_something_changes(change):
    project, plate, corners, off, curved = model()
    main, panel = window(project)
    assert "2 m" in measure(panel, f"vertex:{off}, face:{curved}")
    assert "(approximate) (vertex" in main.statusBar().currentMessage()
    if change == "selection":
        main.selection.set_mode("vertex")
        main.selection.select(EntityRef("vertex", corners[0]))
    elif change == "model":
        main.run(commands.MovePoint(off, 14, 0, 1))
    elif change == "fields":
        panel.fields["quantity"][0].setText("distance")
    elif change == "check":
        main.selection.set_mode("face")
        panel._selection_signature = tuple(("face", face) for face in (1,))
        main.selection.select(EntityRef("face", 1))
        panel.check_mappable()
        assert "mappable" in panel.feedback.text().lower()
    elif change == "units":
        main.run(commands.SetUnitProfile(unit_profile("SI-mm-N-MPa")))
    else:
        panel.choice.setCurrentIndex(panel.choice.findData("AddPoint"))
    assert "approximate" not in panel.feedback.text() and not panel.feedback.toolTip()
    assert "approximate" not in main.statusBar().currentMessage()


@qt
def test_a_failed_measurement_leaves_no_earlier_value():
    project, plate, _corners, _off, _curved = model()
    _main, panel = window(project)
    assert "12 m^2" in measure(panel, f"face:{plate}")
    with pytest.raises(GeometryError):
        measure(panel, f"face:{plate}", "radius")
    assert "12 m^2" not in panel.feedback.text()


def tk_status(project, references, quantity="Auto"):
    from anyfem.ui.panels import StagePanel

    owner = next(cls for cls in __import__("anyfem.ui.panels", fromlist=["x"]).__dict__.values()
                 if isinstance(cls, type) and issubclass(cls, StagePanel) and "_measure" in cls.__dict__)
    said = []
    panel = SimpleNamespace(
        _geometry_selection=lambda: references,
        _measurement=SimpleNamespace(get=lambda: quantity),
        app=SimpleNamespace(commands=commands.CommandStack(project), set_status=said.append, project=project))
    owner._measure(panel)
    return said[-1]


def test_the_tk_window_marks_an_approximate_value():
    project, plate, corners, off, curved = model()
    loop = project.geometry.faces[plate].loop
    assert tk_status(project, (EntityRef("edge", loop[0].edge), EntityRef("edge", loop[1].edge)), "Angle") == (
        "angle: 1.570796 (90 deg) rad")
    assert tk_status(project, (EntityRef("face", plate),)) == "area: 12 m^2"
    assert tk_status(project, (EntityRef("vertex", corners[0]), EntityRef("vertex", corners[2]))) == "distance: 5 m"
    text = tk_status(project, (EntityRef("vertex", off), EntityRef("face", curved)))
    assert text.startswith("distance: about ") and "approximate" in text
    assert "(approximate): " in text and text.split("(approximate): ", 1)[1].strip()
