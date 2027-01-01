"""The panel buckling window with a real mesh, a real solve and real checks, each in a process of its own."""
import csv
import os

import pytest

if os.environ.get("ANYFEM_RUN_QT_TESTS") != "1":
    pytest.skip("set ANYFEM_RUN_QT_TESTS=1", allow_module_level=True)
pytest.importorskip("PySide6")
panels = pytest.importorskip("anybuckling.panels")
if not hasattr(panels, "SEMI_ANALYTICAL"):
    pytest.skip("this ANYbuckling has one method", allow_module_level=True)
from PySide6.QtCore import Qt

from anyfem import commands as cmd
from anyfem.panel_buckling import METHODS, RP_C201, SEMI_ANALYTICAL
from test_panel_check import solved
from test_qt_geometry_actions import qapp, window  # noqa: F401  (shared Qt fixtures)
from test_qt_process_jobs import solve, wait_until


@pytest.fixture
def dialog(window, qapp):
    """The open panel check of the plate, meshed and solved in the window."""
    from anyfem.io.project_file import project_from_dict, project_to_dict
    window._set_project(project_from_dict(project_to_dict(solved()[0])))
    window.generate_mesh_async(.25, strategy="auto")
    wait_until(qapp, lambda: window.mesh is not None)
    assert window.mesh._anyfem_panels.panels            # they came back from the process that made the mesh
    solve(window, qapp, "Batch linear static", {"load_tolerance": None}, "process")
    dialog = window.panels["Results"].open_panel_check()
    yield dialog
    if not dialog._closed:
        dialog.close()


def choose(dialog, method, loads=("default",)):
    dialog.method.setCurrentIndex(dialog.method.findData(method))
    dialog.method.activated.emit(dialog.method.currentIndex())
    for index, (name, _factors) in enumerate(dialog._choices):
        dialog.loads.item(index).setCheckState(Qt.Checked if name in loads else Qt.Unchecked)


def calculate(dialog, qapp):
    dialog.run_button.click()
    assert dialog.worker is not None and dialog.cancel_button.isEnabled() and not dialog.run_button.isEnabled()
    wait_until(qapp, lambda: dialog.worker is None, timeout=300)
    assert dialog.status.text().startswith("Calculated"), dialog.status.text()
    return dialog.current_run()


def cells(dialog, column):
    model = dialog.table.model()
    return [str(model.index(row, column).data()) for row in range(model.rowCount())]


def test_the_check_shows_the_chosen_method_only(dialog, window, qapp, tmp_path):
    assert dialog.method.currentData() == RP_C201 == window.project.panel_check_method       # selected at first
    assert [name for name, _factors in dialog._choices] == ["default", "water", "both (combination)"]
    choose(dialog, RP_C201)
    run, why = calculate(dialog, qapp)
    assert run.method == RP_C201 and not why
    assert METHODS[RP_C201] in dialog.title.text() and "OUT OF DATE" not in dialog.title.text()
    assert set(cells(dialog, 5)) == {f"{METHODS[RP_C201]}, October 2010"} and len(cells(dialog, 0)) == len(run.panels)
    dialog.write(tmp_path / "one.csv")
    assert {row["method"] for row in csv.DictReader(open(tmp_path / "one.csv", encoding="utf-8"))} == {METHODS[RP_C201]}
    dialog.draw()
    assert window._view_mode == "panel-check" and METHODS[RP_C201] in window.viewport._scene.legend["title"]
    dialog.table.selectRow(0)
    assert METHODS[RP_C201] in dialog.details.toPlainText() and panels.EDITION in dialog.details.toPlainText()

    choose(dialog, SEMI_ANALYTICAL)                     # nothing of the other method stays on show as if it were current
    assert window.project.panel_check_method == SEMI_ANALYTICAL and window.session.dirty
    old, why = dialog.current_run()
    assert old is run and "is chosen now" in why and "OUT OF DATE" in dialog.title.text() and METHODS[RP_C201] in dialog.title.text()
    assert not dialog.export_button.isEnabled() and not dialog.draw_button.isEnabled() and not dialog.table.isEnabled()
    assert window._view_mode == "mesh"
    with pytest.raises(ValueError, match="out of date"):
        dialog.write(tmp_path / "two.csv")
    assert not (tmp_path / "two.csv").exists()

    other, why = calculate(dialog, qapp)
    assert other.method == SEMI_ANALYTICAL and not why and set(cells(dialog, 5)) == {f"{METHODS[SEMI_ANALYTICAL]}, ultimate capacity"}
    dialog.write(tmp_path / "two.csv")
    assert {row["method"] for row in csv.DictReader(open(tmp_path / "two.csv", encoding="utf-8"))} == {METHODS[SEMI_ANALYTICAL]}
    window.session.undo(); dialog.sync()
    assert dialog.method.currentData() == RP_C201 and dialog.current_run() == (run, "")     # its own run is still right


def test_other_loads_factors_and_edits_make_it_out_of_date(dialog, window, qapp):
    choose(dialog, RP_C201, ("default", "both (combination)"))
    run, why = calculate(dialog, qapp)
    assert run.loads == ("default", "both (combination)") and not why
    dialog.draw()
    choose(dialog, RP_C201, ("default",))
    assert "loads or factors" in dialog.current_run()[1] and window._view_mode == "mesh"
    choose(dialog, RP_C201, ("default", "both (combination)"))
    assert not dialog.current_run()[1]
    with window.session.transaction("change a factor"):
        window.project.combinations["both"].factors["default"] = 1.5
    dialog.sync()
    assert "loads or factors" in dialog.current_run()[1]
    with window.session.transaction("change it back"):
        window.project.combinations["both"].factors["default"] = 1.2
    dialog.sync()
    assert not dialog.current_run()[1]
    window.run(cmd.AddPoint(9, 9, 9)); dialog.sync()
    assert "the model or the mesh was changed" in dialog.current_run()[1] and not dialog.export_button.isEnabled()


def test_nothing_out_of_date_is_drawn_or_exported_before_the_window_has_followed(dialog, window, qapp, tmp_path):
    """The window looks three times a second; a click can come before that."""
    from copy import copy
    dialog._watch.stop()
    choose(dialog, RP_C201, ("both (combination)",))
    calculate(dialog, qapp)
    job, solution, path = window.active_job_id, window.solution, tmp_path / "no.csv"

    def refused():
        with pytest.raises(ValueError, match="out of date"):
            dialog.write(path)
        dialog.draw()
        assert not path.exists() and window._view_mode != "panel-check"

    with window.session.transaction("change a factor"):
        window.project.combinations["both"].factors["default"] = 1.5
    refused()
    with window.session.transaction("change it back"):
        window.project.combinations["both"].factors["default"] = 1.2
    window.solutions[job] = window.solution = copy(solution)    # solved again
    refused()
    window.solutions[job] = window.solution = solution
    window.solutions["other"], window.active_job_id = copy(solution), "other"
    refused()
    window.active_job_id = job
    dialog.sync()
    dialog.write(path)
    assert path.exists()


def test_the_picture_is_that_of_the_shown_method_and_job(dialog, window, qapp):
    choose(dialog, SEMI_ANALYTICAL)
    calculate(dialog, qapp)
    choose(dialog, RP_C201)
    calculate(dialog, qapp)
    dialog.draw()
    assert window._view_mode == "panel-check" and "October 2010" in window.viewport._scene.legend["title"]
    assert window.viewport._scene.legend["note"] == "default"
    choose(dialog, SEMI_ANALYTICAL)                     # its own check is still there, and is not what was drawn
    assert not dialog.current_run()[1] and window._view_mode == "mesh"
    dialog.draw()
    assert METHODS[SEMI_ANALYTICAL] in window.viewport._scene.legend["title"]
    dialog.close()
    window.refresh_views()
    assert window._view_mode == "panel-check"
    job, window.active_job_id = window.active_job_id, "other"
    window.refresh_views()
    assert window._view_mode == "mesh"
    window.active_job_id = job
    dialog._closed = True                               # the picture follows undo without the window as well
    window.show_panel_check(window._panel_check_shown)
    window.undo()
    wait_until(qapp, lambda: window._view_mode == "mesh")
    assert window.project.panel_check_method == RP_C201
    with pytest.raises(ValueError, match="out of date"):
        window.show_panel_check(window._panel_check_shown)


def test_a_saved_picture_names_the_method_and_is_never_out_of_date(dialog, window, qapp, monkeypatch, tmp_path):
    from PIL import Image
    controls = window.panels["Visualization"].presentation_controls
    monkeypatch.setattr(type(window.viewport), "capture_image", lambda _self: Image.new("RGB", (400, 300), "white"))
    assert controls.capture_composite().size == (400, 300)                  # other pictures are as they were
    pictures = {}
    for method in (SEMI_ANALYTICAL, RP_C201):
        choose(dialog, method)
        calculate(dialog, qapp)
        dialog.draw()
        picture = pictures[method] = controls.capture_composite()
        assert picture.width == 400 and picture.height > 300
        assert picture.crop((0, 300, 400, picture.height)).getcolors() != [(400 * (picture.height - 300), (255, 255, 255))]
    assert pictures[RP_C201].tobytes() != pictures[SEMI_ANALYTICAL].tobytes()
    legend = window.viewport._scene.legend
    kept, legend["check"] = legend["check"], dialog._runs()[SEMI_ANALYTICAL]
    monkeypatch.setattr(window.dialogs, "save_file", lambda **_options: str(tmp_path / "no.png"))
    with pytest.raises(ValueError, match="out of date"):
        controls.capture()
    legend["check"] = kept
    monkeypatch.setattr(window.dialogs, "save_file", lambda **_options: (window.show_mesh(), str(tmp_path / "no.png"))[1])
    with pytest.raises(ValueError, match="view was changed"):               # while the file was chosen
        controls.capture()
    assert not (tmp_path / "no.png").exists()


def test_a_kept_picture_that_is_shown_again_is_still_of_the_active_result(dialog, window, qapp):
    """A dialog, such as the cut of a plate, keeps the scene and puts it back when it is closed."""
    from copy import copy
    from anyfem.ui.qt.sketch_cut import SketchCutDialog
    choose(dialog, RP_C201)
    calculate(dialog, qapp)
    dialog.draw()
    cut = SketchCutDialog(window)
    cut.restore_view()
    assert window.panel_check_legend()["check"] is dialog._runs()[RP_C201]      # still right
    job, solution = window.active_job_id, window.solution
    window.solutions["other"], window.active_job_id = copy(solution), "other"
    window.show_mesh()
    cut.done(0)
    assert (window.viewport._scene.legend or {}).get("check") is None and window.panel_check_legend() is None
    window.active_job_id = job


def test_a_small_window_shows_the_colours_before_a_long_list_of_loads(dialog, window, qapp):
    from dataclasses import replace
    from anyfem.presentation.panel_check import panel_check_scene
    choose(dialog, RP_C201)
    run, _why = calculate(dialog, qapp)
    kept = dialog._runs()[RP_C201]
    dialog._runs()[RP_C201] = dialog._runs()["last"] = replace(kept, run=replace(run, loads=("Wind <i>port</i> & sea",)))
    dialog.refresh()
    assert "Wind &lt;i&gt;port&lt;/i&gt; &amp; sea" in dialog.title.text()      # a name is text
    dialog._runs()[RP_C201] = dialog._runs()["last"] = kept
    dialog.refresh()
    dialog.draw()
    viewport, names = window.viewport, tuple(f"Operating condition CASE {number:02}" for number in range(8))
    label, data = viewport._colour_legend, viewport._colour_legend_data
    data.update(panel_check_scene(viewport._scene, replace(run, loads=names)).legend)
    data["entries"] = [("up to 1, but NOT RELIABLE: 3-node triangles: 24", "#8e44ad")]
    seen = set()
    for height in range(900, 100, -10):
        viewport.widget.height = lambda height=height: height
        viewport._position_colour_legend()
        text = label.text()
        note = "all" if names[7] in text else "short" if "Highest of 8 loads" in text else "none"
        seen.add(note)
        assert "NOT RELIABLE" in text or note == "none"
        if note == "none" and "NOT RELIABLE" in text:
            seen.add("colours only")
    assert seen == {"all", "short", "none", "colours only"}
    viewport.widget.height = lambda: 2000
    data["note"] = "Wind" + "W" * 120 + "Port"
    viewport._position_colour_legend()
    high, data["note"] = label.height(), "Wind"
    viewport._position_colour_legend()
    assert high > label.height() + 40                                       # a long word goes on in the next lines


def test_the_filter_finds_a_warning_of_any_load(dialog, window, qapp):
    from dataclasses import replace
    choose(dialog, RP_C201)
    run, _why = calculate(dialog, qapp)
    number = next(number for number in range(len(run.results)) if run.worst(number) is not None)
    worst = run.worst(number)
    light = replace(worst, use=worst.use / 2, warnings=("the pressure: can be too low",))
    results = tuple(tuple(replace(item, warnings=()) for item in own) for own in run.results)
    results = tuple((*own[:worst.case], *own[worst.case:], light) if at == number else own for at, own in enumerate(results))
    runs = dialog._runs()
    runs[RP_C201] = runs["last"] = replace(runs[RP_C201], run=replace(run, results=results))
    dialog.refresh()
    dialog.shown.setCurrentText("With warnings")
    assert len(cells(dialog, 0)) == 1 and "can be too low" in cells(dialog, 6)[0]


def test_a_pass_that_is_not_reliable_never_looks_like_one(dialog, window, qapp, tmp_path):
    from dataclasses import replace
    from anyfem.panel_buckling import UNCERTAIN
    choose(dialog, RP_C201)
    run, _why = calculate(dialog, qapp)
    runs = dialog._runs()
    results = tuple(tuple(replace(item, uncertain=True, warnings=(UNCERTAIN,)) if item.use is not None else item for item in own) for own in run.results)
    runs[RP_C201] = runs["last"] = replace(runs[RP_C201], run=replace(run, results=results))
    dialog.refresh()
    checked = sum(run.worst(number) is not None for number in range(len(run.results)))
    assert checked and sum("NOT RELIABLE" in text for text in cells(dialog, 2)) == checked and f"{checked} NOT RELIABLE" in dialog.title.text()
    dialog.shown.setCurrentText("Not reliable")
    assert len(cells(dialog, 0)) == checked
    dialog.table.selectRow(0)
    assert "NOT RELIABLE" in dialog.details.toPlainText()
    dialog.draw()
    assert any("NOT RELIABLE" in text for text, _colour in window.viewport._scene.legend["entries"])
    dialog.write(tmp_path / "one.csv")
    rows = list(csv.DictReader(open(tmp_path / "one.csv", encoding="utf-8")))
    assert sum(row["reliable"].startswith("NO") and UNCERTAIN in row["warnings"] for row in rows) == checked


def test_the_window_follows_a_change_at_once(dialog, window, qapp, tmp_path):
    dialog._watch.stop()
    choose(dialog, RP_C201, ("both (combination)",))
    run, _why = calculate(dialog, qapp)
    with window.session.transaction("change a factor"):
        window.project.combinations["both"].factors["default"] = 1.5
    dialog.table.selectRow(0)
    assert "OUT OF DATE" in dialog.title.text() and not dialog.table.isEnabled() and not dialog.details.toPlainText()
    dialog.close()
    with pytest.raises(ValueError, match="closed"):                          # the choice of a file was still open
        dialog.write(tmp_path / "no.csv", run)


def test_an_answer_for_another_job_says_nothing_about_this_one(dialog, window, qapp):
    from copy import copy
    dialog._watch.stop()
    choose(dialog, RP_C201)
    dialog.run_button.click()
    worker = dialog.worker
    job = window.active_job_id
    window.solutions["other"], window.active_job_id = copy(window.solution), "other"
    wait_until(qapp, lambda: worker.isFinished() and dialog.worker is None, timeout=300)
    assert not dialog.status.text().startswith("Calculated") and dialog.current_run() == (None, "")
    window.active_job_id = job


def test_undo_of_the_method_keeps_the_result(dialog, window, qapp):
    solution = window.solution
    choose(dialog, SEMI_ANALYTICAL)
    window.undo()
    assert window.project.panel_check_method == RP_C201 and window.solution is solution
    window.redo()
    assert window.project.panel_check_method == SEMI_ANALYTICAL and window.solution is solution


def test_cancel_ends_the_process_and_leaves_no_result(dialog, window, qapp):
    choose(dialog, SEMI_ANALYTICAL, ("default", "water", "both (combination)"))
    dialog.run_button.click()
    worker = dialog.worker
    wait_until(qapp, lambda: worker.process is not None and "panel 1 of" in dialog.status.text())
    assert dialog.bar.value() >= 100 and METHODS[SEMI_ANALYTICAL] in dialog.status.text()
    process = worker.process
    dialog.cancel_button.click()
    assert dialog.status.text() == "Cancelled" and dialog.worker is None and dialog.current_run() == (None, "")
    wait_until(qapp, lambda: worker not in __import__("anyfem.ui.qt.geometry_cleaner", fromlist=["_"])._active_workers, timeout=30)
    try:
        assert not process.is_alive()
    except ValueError:                                  # closed after its end
        pass
    qapp.processEvents()
    assert dialog.current_run() == (None, "") and dialog.run_button.isEnabled()


def test_a_new_project_closes_the_window_and_ends_its_process(dialog, window, qapp):
    from anyfem.model import Project
    results = window.panels["Results"]
    results.reset()                                     # another result: the window follows it
    assert results.panel_check_dialog is dialog and not dialog._closed
    choose(dialog, SEMI_ANALYTICAL)
    dialog.run_button.click()
    worker = dialog.worker
    window._set_project(Project())
    assert results.panel_check_dialog is None and dialog._closed and dialog.worker is None
    wait_until(qapp, worker.isFinished, timeout=60)


def test_a_result_that_was_opened_from_a_file_says_what_to_do(dialog, window, qapp):
    window.solutions.pop(window.active_job_id); dialog.sync()
    assert "solve it again" in dialog.source.text() and not dialog.run_button.isEnabled()


def test_one_row_of_elements_under_pressure_is_checked_in_the_program(window, qapp):
    """Mesh, solution and check each in a process of their own; where the pressure comes from is not lost on the way."""
    from anyfem.io.project_file import project_from_dict, project_to_dict
    from test_panel_one_row import floor, wet
    project, *_rest = floor()
    ground = project.ground
    project.load_cases["water"] = wet("2000 + 500*x")
    window._set_project(project_from_dict(project_to_dict(project)))
    window.generate_mesh_async(1., strategy="auto")
    wait_until(qapp, lambda: window.mesh is not None)
    solve(window, qapp, "Batch linear static", {"load_tolerance": None}, "process")
    dialog = window.panels["Results"].open_panel_check()
    try:
        choose(dialog, RP_C201, ("default", "water"))
        run, _why = calculate(dialog, qapp)
        number, = (number for number, panel in enumerate(run.panels) if panel["plate"] == ground)
        assert len(run.elements[number]) == 3                                   # one row
        case = run.loads.index("water")
        assert run.results[number][case].use is not None, run.results[number][case].reasons
    finally:
        dialog.close()


def test_curved_panels_keep_their_notes_warnings_and_information_in_the_program(window, qapp, tmp_path):
    """From the process that makes the mesh, through that of the solution and that of the check, to the table, the text and the file."""
    from anyfem.io.project_file import project_from_dict, project_to_dict
    from anyfem.model.attributes import LoadCase
    from test_panel_curved import F, P, Leg
    leg = Leg(order="linear", size=.27, webs=tuple(range(4)), sector=3)
    leg.project.load_cases = {"default": LoadCase("default", pressures=leg.outside(P), line_loads=leg.squeeze(F))}
    window._set_project(project_from_dict(project_to_dict(leg.project)))
    window.generate_mesh_async(.27, strategy="auto")
    wait_until(qapp, lambda: window.mesh is not None, timeout=120)
    solve(window, qapp, "Batch linear static", {"load_tolerance": None}, "process")
    dialog = window.panels["Results"].open_panel_check()
    try:
        choose(dialog, RP_C201)
        run, why = calculate(dialog, qapp)
        numbers = [number for number, panel in enumerate(run.panels) if run.results[number][0].use is not None]
        assert not why and len(numbers) == 3
        for number in numbers:
            result = run.results[number][0]
            assert run.panels[number]["length"] == pytest.approx(1.5) and result.use < 1
            assert any("too optimistic" in text for text in result.warnings) and any("does not go on" in text for text in result.warnings)
            assert list(result.information) == [panels.RP_C202_INFORMATION] and any("not checked: the shell as a whole" in text for text in result.notes)
            dialog.table.selectRow(dialog._numbers.index(number))
            text = dialog.details.toPlainText()
            for part in ("for information only, does not count: DNV-RP-C202", "too optimistic", "does not go on", "not checked: the shell as a whole"):
                assert part in text
            remarks = cells(dialog, 6)[dialog._numbers.index(number)]
            assert "for information only, does not count: DNV-RP-C202" in remarks and "too optimistic" in remarks
        dialog.write(tmp_path / "curved.csv")
        rows = list(csv.DictReader(open(tmp_path / "curved.csv", encoding="utf-8")))
        assert sum("DNV-RP-C202" in row["for information only"] and "too optimistic" in row["warnings"] for row in rows) == 3
    finally:
        dialog.close()
