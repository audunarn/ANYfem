"""The Panels button: it shares the calculation, the switch and the button of the Intersections view."""
from dataclasses import replace
import os
from types import SimpleNamespace

import pytest

if os.environ.get("ANYFEM_RUN_QT_TESTS") != "1":
    pytest.skip("set ANYFEM_RUN_QT_TESTS=1", allow_module_level=True)

from test_qt_geometry_actions import qapp, window
from test_qt_internal_intersections import crossing, held, note, settle, wait
import numpy as np
from any3dview.clipping import SectionBox
from anygeometry.entities import EntityRef
from anyfem import commands as cmd, steel
from anyfem.model.sections import PlateSection
from anyfem.presentation.intersections import geometry_intersections
from anyfem.presentation.panels import NOT_CALCULATED, STATUSES, PanelView
from anyfem.ui.qt.intersection_view import InternalIntersections

COLOURS = {status: colour for status, _text, colour in STATUSES}


def shown(window):
    return {colour for patch in window.viewport._scene.faces for colour in patch.colors}


def deliver(window, worker, result=None):
    """What the held worker would have sent for the present model."""
    view = window._intersection_view
    view._started_sections = view._section_state()
    view._received(worker, geometry_intersections(window.project) if result is None else result)


def callout(window):
    found = window.viewport.location_callout
    return found.text if found.isVisible() else ""


def test_both_views_show_one_calculation_and_default_restores(window, qapp, monkeypatch):
    from anyfem.ui.qt import intersection_view as module
    started = []; launch = module.InternalIntersections._launch
    monkeypatch.setattr(module.InternalIntersections, "_prepare", lambda self: None)
    monkeypatch.setattr(module.InternalIntersections, "_launch", lambda self, worker: started.append(1) or launch(self, worker))
    crossing(window)
    before = [tuple(patch.colors) for patch in window.viewport._scene.faces]
    revision = window.project.geometry.revision
    window._model_colour_actions["panels"].trigger()
    assert shown(window) == {NOT_CALCULATED} and note(window) == "Calculating the panels"
    wait(qapp, lambda: window._intersection_view._settled())
    # The wall cuts the deck in two; it runs on past the deck, which only ends inside it.
    assert shown(window) == {COLOURS["refused"]} and "a free edge (3)" in note(window)
    assert "a plate that ends inside (1)" in note(window) and "Refused: 3" in window.viewport._colour_legend.text()
    assert window.project.geometry.revision == revision
    window._model_colour_actions["intersections"].trigger()
    assert not note(window) and window._intersection_view.worker is None
    window._model_colour_actions["panels"].trigger()
    assert shown(window) == {COLOURS["refused"]} and started == [1]
    window._model_colour_actions["default"].trigger()
    assert [tuple(patch.colors) for patch in window.viewport._scene.faces] == before


def test_no_panel_is_shown_from_an_unfinished_or_old_calculation(window, qapp, held):
    crossing(window); window.set_model_colour_mode("panels"); wait(qapp, lambda: held, 5)
    assert shown(window) == {NOT_CALCULATED} and window._intersection_view.panels is None
    deliver(window, held[0])
    assert shown(window) == {COLOURS["refused"]} and window._intersection_view.panels is not None
    window.run(cmd.AddPoint(9, 9, 9)); window.show_geometry()
    assert shown(window) == {NOT_CALCULATED} and "Calculating" in note(window) and window._intersection_view.panels is None
    wait(qapp, lambda: len(held) == 2, 5); old = geometry_intersections(window.project)
    window.project.geometry.add_point(8, 8, 8)                          # the worker of the model before is still the present one
    assert window._intersection_view.worker is held[1]
    deliver(window, held[1], old); window.show_geometry()
    assert shown(window) == {NOT_CALCULATED} and window._intersection_view.panels is None


def test_a_section_change_recalculates_the_panels_but_not_the_lines(window, qapp, held):
    crossing(window); faces = sorted(window.project.geometry.faces)
    window.run(cmd.AddMaterial(steel("S355", .012)))
    for name, thickness in (("P", .012), ("Q", .02)):
        window.run(cmd.AddPlateSection(PlateSection(name, thickness, "S355")))
    window.run(cmd.AssignPlate(faces[1], "P"))                          # the first section of a plate changes the geometry
    window.set_model_colour_mode("panels"); wait(qapp, lambda: held, 5); deliver(window, held[0])
    assert "a plate without a thickness (2)" in note(window)            # the two halves of the deck
    window.run(cmd.AddPlateSection(PlateSection("not in use", .03, "S355"))); window.show_geometry(); settle(qapp)
    count = len(held); assert count == 1
    window.set_model_colour_mode("intersections")
    window.project.face_sections[faces[0]] = "Q"
    window.show_geometry(); settle(qapp)
    assert len(held) == count
    window.set_model_colour_mode("panels")
    assert shown(window) == {NOT_CALCULATED}                            # not the panels with the old thickness
    wait(qapp, lambda: len(held) == count + 1, 5); deliver(window, held[-1])
    assert shown(window) == {COLOURS["refused"]} and "without a thickness" not in note(window)


def test_manual_calculation_follows_the_same_switch_and_button(window, qapp, held):
    crossing(window); panel = window.panels["Visualization"]; button = panel.calculate_intersections
    panel.live_intersections.click(); window._model_colour_actions["panels"].trigger(); settle(qapp)
    assert not held and "Press Calculate now" in note(window) and shown(window) == {NOT_CALCULATED}
    button.click(); wait(qapp, lambda: held, 5)
    assert window._model_colour_mode == "panels" and button.text() == "Stop"
    deliver(window, held[0])
    assert shown(window) == {COLOURS["refused"]} and button.text() == "Calculate now"
    window.set_model_colour_mode("intersections"); settle(qapp)
    assert len(held) == 1 and not note(window)                          # the lines came with the panels


def test_an_edit_undone_while_it_was_calculated_keeps_the_panels(window, qapp, held):
    crossing(window); faces = sorted(window.project.geometry.faces)
    window.set_model_colour_mode("panels"); wait(qapp, lambda: held, 5); deliver(window, held[0])
    view, before = window._intersection_view, window._intersection_view.panels
    for late in (geometry_intersections(window.project), "worker stopped"):
        window.project.face_sections[faces[0]] = "Q"; count = len(held)
        window.show_geometry(); wait(qapp, lambda: len(held) == count + 1, 5)
        view._started_sections = view._section_state()                      # what the worker was given
        del window.project.face_sections[faces[0]]; window.show_geometry()
        assert view.panels is before
        view._received(held[-1], late)
        assert view.panels is before and shown(window) == {COLOURS["refused"]} and view.worker is None


def test_the_button_calculates_the_panels_from_either_view(window, qapp, held):
    crossing(window); panel = window.panels["Visualization"]; button = panel.calculate_intersections
    panel.live_intersections.click(); window.set_model_colour_mode("panels"); button.click()
    wait(qapp, lambda: held, 5); deliver(window, held[0])
    window.set_model_colour_mode("intersections")
    window.project.face_sections[1] = "Q"; window.show_geometry(); settle(qapp); assert len(held) == 1 and not note(window)
    button.click(); wait(qapp, lambda: len(held) == 2, 5)
    assert window._model_colour_mode == "intersections" and button.text() == "Stop"
    deliver(window, held[1]); assert button.text() == "Calculate now"
    window.set_model_colour_mode("panels"); settle(qapp)
    assert len(held) == 2 and shown(window) == {COLOURS["refused"]}
    button.click(); settle(qapp); assert len(held) == 2                 # nothing has changed


@pytest.mark.parametrize("broken", [False, True])
def test_the_button_works_in_the_lines_view_with_automatic_calculation(window, qapp, monkeypatch, broken):
    started = []
    def launch(view, worker):
        if getattr(worker, "snapshot", None) is not None: started.append(worker)
        return worker
    monkeypatch.setattr(InternalIntersections, "_launch", launch); monkeypatch.setattr(InternalIntersections, "DELAY_MS", 0)
    monkeypatch.setattr(InternalIntersections, "_prepare", lambda view: None)
    crossing(window); window.set_model_colour_mode("intersections"); wait(qapp, lambda: started, 5)
    result = geometry_intersections(window.project)
    if broken: result = replace(result, panels=PanelView(error="no room"))
    view = window._intersection_view; view._received(started[0], result); settle(qapp); assert len(started) == 1
    if not broken: window.project.face_sections[1] = "Q"; window.show_geometry(); settle(qapp); assert len(started) == 1
    window.panels["Visualization"].calculate_intersections.click(); wait(qapp, lambda: len(started) == 2, 5)
    view._received(started[1], geometry_intersections(window.project)); settle(qapp)
    window.set_model_colour_mode("panels"); settle(qapp); assert len(started) == 2 and view.panels is not None


def test_the_button_tries_again_without_any_plan(window, qapp, held, monkeypatch):
    from anygeometry import GeometryError
    from anyfem.plan_handover import PlanHandover
    def fail(*_args): raise GeometryError("no plan")
    def broken(index):
        with monkeypatch.context() as patch:
            patch.setattr(PlanHandover, "plan", fail); patch.setattr(PlanHandover, "survey", lambda *_args: None)
            deliver(window, held[index])
        assert window._intersection_view.panels is None and shown(window) == {NOT_CALCULATED}
        settle(qapp); assert len(held) == index + 1
    crossing(window); panel = window.panels["Visualization"]; panel.live_intersections.click()
    window.set_model_colour_mode("panels"); panel.calculate_intersections.click(); wait(qapp, lambda: held, 5)
    broken(0)
    panel.calculate_intersections.click(); wait(qapp, lambda: len(held) == 2, 5); deliver(window, held[1])
    assert shown(window) == {COLOURS["refused"]}
    lines = window._intersection_view._current.plate_lines; assert len(lines)
    window.project.face_sections[1] = "Q"; window.show_geometry(); panel.calculate_intersections.click()
    wait(qapp, lambda: len(held) == 3, 5); broken(2)
    assert window._intersection_view._current.plate_lines is lines and "could not be found" in note(window)
    panel.calculate_intersections.click(); wait(qapp, lambda: len(held) == 4, 5)
    assert window._intersection_view._current.plate_lines is lines
    deliver(window, held[3]); assert shown(window) == {COLOURS["refused"]}


def test_plates_that_wait_are_filled_in_every_render_mode(window, qapp, held):
    crossing(window); window.set_model_colour_mode("panels"); settle(qapp)
    assert shown(window) == {NOT_CALCULATED} and all(patch.filled for patch in window.viewport._scene.faces)


@pytest.mark.parametrize("complete", [True, False])
def test_a_section_change_never_takes_known_lines_away(window, qapp, held, complete):
    crossing(window); window.set_model_colour_mode("panels"); wait(qapp, lambda: held, 5)
    full = geometry_intersections(window.project)
    less = replace(full, complete=False, plate_lines=(), note="Crossings not calculated: face 1 with face 2")
    deliver(window, held[0], full if complete else less); view = window._intersection_view
    window.project.face_sections[1] = "Q"; window.show_geometry(); wait(qapp, lambda: len(held) == 2, 5)
    error = PanelView(error="no room")
    deliver(window, held[1], replace(less if complete else full, panels=error))
    assert len(view._current.plate_lines) == len(full.plate_lines) > 0 and view._current.complete
    assert view._current.panels is error and "no room" in note(window)


def test_a_failure_is_stated_and_not_retried(window, qapp, held):
    crossing(window); window.set_model_colour_mode("panels"); wait(qapp, lambda: held, 5)
    deliver(window, held[0], "worker stopped")
    assert "worker stopped" in note(window) and shown(window) == {NOT_CALCULATED}
    window.show_geometry(); settle(qapp)
    assert len(held) == 1


def test_a_failure_after_a_section_change_keeps_the_lines(window, qapp, held):
    crossing(window); window.set_model_colour_mode("panels"); wait(qapp, lambda: held, 5); deliver(window, held[0])
    window.project.face_sections[1] = "changed"; window.show_geometry(); wait(qapp, lambda: len(held) == 2, 5)
    deliver(window, held[1], "worker stopped")
    assert "worker stopped" in note(window)
    window.set_model_colour_mode("intersections")
    assert not note(window) and window._intersection_view._current.plate_lines


def test_the_mesh_view_points_to_the_model(window, qapp, held):
    crossing(window); window.set_model_colour_mode("panels"); wait(qapp, lambda: held, 5)
    from anyfem.presentation.colour_modes import colour_scene
    scene = colour_scene(window.viewport._scene, window.project, "panels", mesh=object())
    assert scene.legend["note"] == "The panels are shown in Model" and len(scene.faces) == len(window.viewport._scene.faces)


def click(window, *place):
    x, y, _depth = window.viewport.project_point(place)
    window.show_clicked_panel(SimpleNamespace(hits=(), owners=(), end=(x, y)))


def test_a_click_tells_about_the_panel_under_it(window, qapp, held):
    crossing(window); window.set_model_colour_mode("panels"); wait(qapp, lambda: held, 5); deliver(window, held[0])
    window.viewport.set_view("top"); settle(qapp); revision = window.project.geometry.revision
    click(window, 1, 2, 0)
    assert window.project.geometry.revision == revision
    text = callout(window)
    assert "rectangle 4 m x 2 m" in text and "Refused: a free edge" in text and "another plate" in text
    window.viewport.visibility.set_hidden([EntityRef("face", 1)])
    click(window, 1, 2, 0); assert not callout(window)                  # nothing is shown there
    window.viewport.visibility.set_hidden([EntityRef("face", 1)], False)
    click(window, 1, 2, 0); assert callout(window)
    window.set_model_colour_mode("default"); assert not callout(window)
    click(window, 1, 2, 0); assert not callout(window)


HIDDEN_BY = {
    "hide": lambda window: (window.selection.set_mode("face"), window.selection.select(EntityRef("face", 1)), window.set_selection_hidden(True)),
    "tree": lambda window: (window.viewport.visibility.set_hidden([EntityRef("face", 1)]), window.viewport.refresh_visibility()),
    "plane": lambda window: window.viewport.set_section_plane((1, 0, 0), 1.5),
    "box": lambda window: window.viewport.canvas.set_section_box((3, 2, 0), (1, 5, 5))}


@pytest.mark.parametrize("way", HIDDEN_BY)
def test_the_text_of_a_panel_goes_when_its_place_is_no_longer_shown(window, qapp, held, way):
    crossing(window); window.set_model_colour_mode("panels"); wait(qapp, lambda: held, 5); deliver(window, held[0])
    window.viewport.set_view("top"); settle(qapp)
    click(window, 1, 2, 0); settle(qapp); assert "rectangle" in callout(window)
    HIDDEN_BY[way](window)
    wait(qapp, lambda: not callout(window), 5)
    click(window, 1, 2, 0); assert not callout(window)                  # nothing is shown there
    for reference in (EntityRef("face", 1), EntityRef("vertex", 1)):    # a location asked for by name stays; the point is at 0, 0, 0
        window.viewport.show_location(reference)
        settle(qapp); assert "x, y, z" in callout(window)


@pytest.mark.parametrize("backend, cuts", (("software", True), ("webgpu", True), ("gpu", False)))
def test_a_section_box_hides_a_panel_only_where_it_is_drawn(window, qapp, held, monkeypatch, backend, cuts):
    crossing(window); window.set_model_colour_mode("panels"); wait(qapp, lambda: held, 5); deliver(window, held[0])
    window.viewport.set_view("top"); window.viewport.canvas.set_section_box((3, 2, 0), (1, 5, 5)); settle(qapp)
    canvas = type(window.viewport.canvas)
    monkeypatch.setattr(canvas, "backend_name", property(lambda self: backend))                    # "gpu" is OpenGL
    monkeypatch.setattr(canvas, "capabilities", property(lambda self: SimpleNamespace(gpu=backend != "software")))
    assert window.viewport.active_backend == ("software" if backend == "software" else "gpu")      # it does not tell them apart
    click(window, 1, 2, 0); settle(qapp); assert ("rectangle" not in callout(window)) == cuts


def test_the_text_follows_the_canvas_that_is_drawn_now(window, qapp, held, monkeypatch):
    crossing(window); window.set_model_colour_mode("panels"); wait(qapp, lambda: held, 5); deliver(window, held[0])
    window.viewport.set_view("top"); old = window.viewport.canvas
    monkeypatch.setattr(type(old), "backend_name", property(lambda self: "gpu" if self is old else "software"))
    old.set_section_box((3, 2, 0), (1, 5, 5)); settle(qapp)
    click(window, 1, 2, 0); settle(qapp); assert "rectangle" in callout(window)
    window.viewport.switch_backend("software"); assert window.viewport.canvas is not old
    wait(qapp, lambda: not callout(window), 5)


@pytest.mark.parametrize("way", ("fitted box", "plane"))
def test_a_plate_that_a_rounded_cut_removes_keeps_no_text(window, qapp, held, way):
    """The viewer draws nothing of a plate whose corners are all outside, by however little."""
    rings = [[(x + at, y, z) for x, y in ((0, 0), (4, 0), (4, 4), (0, 4))] for at, z in ((0, .1), (5, 3.2))]
    for ring in rings: window.run(cmd.AddPlate([window.run(cmd.AddPoint(*point)) for point in ring]))
    window.show_geometry(); window.set_model_colour_mode("panels"); wait(qapp, lambda: held, 5); deliver(window, held[0])
    window.viewport.set_view("top"); window.viewport.fit(); settle(qapp)
    click(window, 1, 2, .1); assert "Plate 1," in callout(window)
    if way == "plane":
        window.viewport.set_section_plane((0, 0, 1), .1 + 5e-10)
    else:                                                               # what Fit Box gives: the low side is 0.10000000000000009
        low, high = np.array(rings)[0, 0], np.array(rings)[1, 2]
        window.viewport.canvas.set_section_box((low + high) / 2, (high - low) / 2)
        assert window.viewport.canvas.section_box.planes[4].offset > .1
    cut = window.viewport.canvas._effective_section
    assert not len(cut.clip_polygon(rings[0])) and len(cut.clip_polygon(rings[1]))
    wait(qapp, lambda: not callout(window), 5)
    click(window, 1, 2, .1); assert not callout(window)
    click(window, 6, 2, 3.2); assert "Plate 2," in callout(window)


@pytest.mark.parametrize("way", ("box", "plane"))
@pytest.mark.parametrize("rise", (8e-10, 1e-3, 1))
def test_the_text_goes_from_the_side_that_is_cut_away_however_shallow_the_cut(window, qapp, held, way, rise):
    ring = [(0, 0, 0), (4, 0, rise), (4, 4, rise), (0, 4, 0)]
    window.run(cmd.AddPlate([window.run(cmd.AddPoint(*point)) for point in ring]))
    window.show_geometry(); window.set_model_colour_mode("panels"); wait(qapp, lambda: held, 5); deliver(window, held[0])
    window.viewport.set_view("top"); window.viewport.fit(); settle(qapp)
    click(window, 1, 2, rise / 4); assert "Plate 1," in callout(window)
    if way == "plane": window.viewport.set_section_plane((0, 0, 1), rise / 2)
    else: window.viewport.canvas.set_section_box((2, 2, rise / 2 + 5), (9, 9, 5))
    drawn = np.array([tuple(p) if not hasattr(p, "to_tuple") else p.to_tuple()
                      for p in window.viewport.canvas._effective_section.clip_polygon(ring)])
    assert drawn[:, 0].min() == pytest.approx(2, abs=1e-5) and drawn[:, 0].max() == 4
    wait(qapp, lambda: not callout(window), 5)
    for x in (.3, 1, 1.9): click(window, x, 2, rise * x / 4); assert not callout(window)
    for x in (2.1, 3, 3.7): click(window, x, 2, rise * x / 4); settle(qapp); assert "Plate 1," in callout(window)


def test_a_section_box_without_usable_sides_shows_no_panel(window, qapp, held):
    crossing(window); window.set_model_colour_mode("panels"); wait(qapp, lambda: held, 5); deliver(window, held[0])
    window.viewport.set_view("top"); settle(qapp)
    click(window, 1, 2, 0); assert callout(window); canvas = window.viewport.canvas
    canvas._section_box = SectionBox((1e308, 0, 0), (1e308, 1, 1))      # finite numbers, but a side overflows; not drawn
    window.viewport.location_callout.refresh(); assert not callout(window)
    click(window, 1, 2, 0); assert not callout(window)
    canvas._section_box = None


def test_a_section_plane_along_a_plate_keeps_its_text(window, qapp, held):
    window.run(cmd.AddPlate([window.run(cmd.AddPoint(*point)) for point in ((0, 0, .1), (4, 0, .1), (4, 4, .1), (0, 4, .1))]))
    window.show_geometry(); window.set_model_colour_mode("panels"); wait(qapp, lambda: held, 5); deliver(window, held[0])
    window.viewport.set_view("iso"); window.viewport.fit(); settle(qapp)
    for side in (1, -1):                                                # the plate is drawn; the place clicked is rounded
        window.viewport.set_section_plane((0, 0, side), side * .1)
        for place in ((1, 1, .1), (1.3, 2.7, .1), (3.1, .7, .1)):
            click(window, *place); settle(qapp); assert "rectangle" in callout(window)


def test_a_location_shown_by_name_does_not_go_with_the_panel(window, qapp, held):
    crossing(window); window.set_model_colour_mode("panels"); wait(qapp, lambda: held, 5); deliver(window, held[0])
    window.viewport.set_view("top"); settle(qapp)
    click(window, 1, 2, 0); assert "rectangle" in callout(window)
    window.viewport.show_location(EntityRef("vertex", 1))
    window.viewport.set_section_plane((1, 0, 0), 1.5); settle(qapp)
    assert callout(window).startswith("Point 1")


def test_a_text_that_does_not_hold_is_never_shown(window, qapp):
    found = window.viewport.location_callout
    found.locate(EntityRef("face", 1), (1, 2, 0), "text", lambda: False)
    assert not callout(window) and not found._timer.isActive()


def test_the_text_of_a_panel_stays_when_something_else_is_hidden(window, qapp, held):
    crossing(window); window.set_model_colour_mode("panels"); wait(qapp, lambda: held, 5); deliver(window, held[0])
    window.viewport.set_view("top"); settle(qapp)
    click(window, 1, 2, 0); text = callout(window); assert text
    window.viewport.visibility.set_hidden([EntityRef("face", 2)]); window.viewport.refresh_visibility()
    window.viewport.set_section_plane((1, 0, 0), .5); window.viewport.canvas.set_section_box((1, 2, 0), (5, 5, 5))
    settle(qapp); assert callout(window) == text


def test_a_plate_without_panels_hides_those_behind_it(window, qapp, held):
    crossing(window)
    ring = [window.run(cmd.AddPoint(*q)) for q in ((.5, 1, 3), (1.5, 1, 4), (1.5, 3, 3), (.5, 3, 4))]      # warped
    g = window.project.geometry; face = g.add_face([g.add_line(ring[i - 1], ring[i]) for i in range(4)])
    window.set_model_colour_mode("panels"); wait(qapp, lambda: held, 5); deliver(window, held[0])
    assert window._intersection_view.panels.undivided == (face,)
    window.viewport.set_view("top"); settle(qapp)
    click(window, 1, 2, 3.5); assert callout(window) == f"Plate {face} could not be divided into panels"
    window.viewport.visibility.set_hidden([EntityRef("face", face)])
    click(window, 1, 2, 3.5); assert "rectangle" in callout(window)


def test_the_text_of_a_panel_goes_with_its_result(window, qapp, held):
    crossing(window); window.set_model_colour_mode("panels"); wait(qapp, lambda: held, 5); deliver(window, held[0])
    window.viewport.set_view("top"); settle(qapp)
    click(window, 1, 2, 0); assert "thickness not known" in callout(window)
    window.show_geometry(); assert callout(window)                      # the same result, drawn again
    window.run(cmd.AddMaterial(steel("S355", .012))); window.run(cmd.AddPlateSection(PlateSection("P", .012, "S355")))
    window.project.face_sections[1] = "P"; window.show_geometry()
    assert not callout(window)
    wait(qapp, lambda: len(held) == 2, 5); deliver(window, held[1]); assert not callout(window)
    window.viewport.location_callout.locate(EntityRef("face", 1), (1, 2, 0), "from the tree")
    window.set_model_colour_mode("default"); assert callout(window) == "from the tree"


def test_panels_that_could_not_be_found_can_be_asked_for_again(window, qapp, held):
    from dataclasses import replace
    from anyfem.presentation.panels import PanelView
    crossing(window); window.panels["Visualization"].live_intersections.click()
    button = window.panels["Visualization"].calculate_intersections
    window.set_model_colour_mode("panels"); button.click(); wait(qapp, lambda: held, 5)
    deliver(window, held[0], replace(geometry_intersections(window.project), panels=PanelView(error="ValueError: bad")))
    assert "ValueError: bad" in note(window) and shown(window) == {NOT_CALCULATED}
    click(window, 1, 2, 0); assert not callout(window)
    window.show_geometry(); settle(qapp); assert len(held) == 1         # not by itself
    window.set_model_colour_mode("intersections"); assert not note(window)
    window.set_model_colour_mode("panels"); button.click(); wait(qapp, lambda: len(held) == 2, 5)
    assert window._intersection_view._current.plate_lines               # the lines stay
    deliver(window, held[1], "worker stopped"); assert "worker stopped" in note(window)
    button.click(); wait(qapp, lambda: len(held) == 3, 5); deliver(window, held[2])
    assert shown(window) == {COLOURS["refused"]}


def test_lines_go_with_the_plates_they_belong_to(window, qapp, held):
    crossing(window); window.set_model_colour_mode("panels"); wait(qapp, lambda: held, 5); deliver(window, held[0])
    every = len(window.viewport._visibility_scene.lines)
    hidden = window.viewport.visibility
    count = lambda: len(hidden.filter_scene(window.viewport._visibility_scene).lines)
    hidden.set_hidden([EntityRef("face", 1)]); assert 0 < count() < every
    hidden.set_hidden([EntityRef("face", 2)]); assert count() == 0


def test_the_panels_have_their_own_icon_and_name(window, qapp):
    action = window._model_colour_actions["panels"]
    assert not action.icon().isNull() and action.toolTip()
