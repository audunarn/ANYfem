"""The user's choice of the method of the panel check: calculation, saved setting, table and export, and the panels on their way to the check."""
from __future__ import annotations

import csv
import io
import pickle
import subprocess
import sys
from dataclasses import replace
from functools import lru_cache

import pytest

pytest.importorskip("anybuckling")
panels = pytest.importorskip("anybuckling.panels")
from anygeometry import EntityRef

from anyfem.application import panel_check
from anyfem.application.panel_check import SetPanelCheckMethod, calculate, load_choices, panel_rows, payload_of, rows_as_csv, shown_use
from anyfem.io import project_file
from anyfem.io.project_file import ProjectFileError, project_from_dict, project_to_dict
from anyfem.model.attributes import LoadCase, Pressure, Support
from anyfem.panel_buckling import METHODS, RP_C201, SEMI_ANALYTICAL, check_panels, panel_frames
from anyfem.solve.run import solve_linear_static, solve_linear_static_many
from test_panel_buckling import loads_of, strip

pytestmark = pytest.mark.skipif(not hasattr(panels, "SEMI_ANALYTICAL"), reason="this ANYbuckling has one method")
OTHER = {RP_C201: SEMI_ANALYTICAL, SEMI_ANALYTICAL: RP_C201}


def flat(project, method, **stresses):
    found = project.generate_mesh(target_size=.25)._anyfem_panels
    frames = panel_frames(project, found)
    results = check_panels(project, found, frames, loads_of(found, frames, **stresses), method=method)
    return [results[number][0] for number, frame in enumerate(frames) if frame is not None and abs(frame.normal[2]) > .5]


@lru_cache
def solved():
    """A plate held by its upright plates: a case that presses the end plates together, and one with water on the plate."""
    project = saved_strip(stiff=False)
    faces = {name: [face for face, item in project.geometry.faces.items() if abs(item.surface.normal[axis]) > .5] for axis, name in enumerate("xyz")}
    left, right = sorted(faces["x"], key=lambda face: min(point[0] for point in _points(project, face)))
    project.add_support(Support("held", EntityRef("face", left), {"ux": 0., "uy": 0., "uz": 0., "rx": 0., "ry": 0., "rz": 0.}))
    sign = float(project.geometry.faces[right].surface.normal[0])
    project.load_cases["default"] = LoadCase("default", pressures=[Pressure(EntityRef("face", right), -sign * 4.e5)])
    project.load_cases["water"] = LoadCase("water", pressures=[Pressure(EntityRef("face", face), 2.e3) for face in faces["z"]])
    project.add_combination("both", {"default": 1.2, "water": 1.})
    mesh = project.generate_mesh(target_size=.25)
    return project, solve_linear_static_many(project, mesh=mesh, load_cases=("default", "water"), load_tolerance=None)


def saved_strip(**options):
    """Without the section of a material that does not exist, which no file can have."""
    project = strip(**options)
    project.plate_sections.pop("lost", None)
    return project


def _points(project, face):
    geometry = project.geometry
    return [geometry.vertices[geometry.edges[use.edge].start].position for use in geometry.faces[face].loop]


# ---------------------------------------------------------------- the method
@pytest.mark.parametrize("stiff", [True, False])
def test_each_method_gives_its_own_result_and_says_so(stiff):
    loads = dict(along=60., across=5., shear=5., pressure=.005)
    before = flat(strip(stiff=stiff), RP_C201, **loads)
    other = flat(strip(stiff=stiff), SEMI_ANALYTICAL, **loads)
    assert len(before) == len(other) == (2 if stiff else 1)
    for one, two in zip(before, other):
        assert one.method == RP_C201 and one.edition == panels.EDITION
        assert two.method == SEMI_ANALYTICAL and two.edition == panels.SEMI_ANALYTICAL_EDITION and two.beta == ""
        assert one.use > 0 and two.use > 0 and one.use != two.use
        assert one.inputs["sigma_x1"] == two.inputs["sigma_x1"] == 60.


def test_the_standard_is_what_is_used_without_a_choice():
    project = strip()
    found = project.generate_mesh(target_size=.25)._anyfem_panels
    frames = panel_frames(project, found)
    loads = loads_of(found, frames, along=60., pressure=.005)
    assert check_panels(project, found, frames, loads) == check_panels(project, found, frames, loads, method=RP_C201)
    assert project.panel_check_method == RP_C201


def test_a_panel_that_the_method_refuses_stays_refused(monkeypatch):
    """Each method is asked for its own refusals, and the other one never steps in."""
    asked = []

    def check(_panel, _loads, **options):
        asked.append(options["method"])
        return [panels.PanelCheck("refused", refusals=(panels.Refusal("too-hard", "this method cannot do it"),),
                                  edition=panels.SEMI_ANALYTICAL_EDITION, method=options["method"]) for _load in _loads]
    monkeypatch.setattr(panels, "check_panel", check)
    for result in flat(strip(), SEMI_ANALYTICAL, along=60.):
        assert result.use is None and result.reasons == ("this method cannot do it",) and result.method == SEMI_ANALYTICAL
    assert asked and set(asked) == {panels.SEMI_ANALYTICAL}


def test_an_unknown_method_is_an_error():
    with pytest.raises(ValueError, match="unknown method"):
        flat(strip(), "both", along=60.)
    with pytest.raises(ValueError, match="unknown method"):
        SetPanelCheckMethod("both")


def test_an_older_anybuckling_cannot_do_the_semi_analytical_method(monkeypatch):
    monkeypatch.delattr(panels, "SEMI_ANALYTICAL")
    with pytest.raises(ValueError, match="newer ANYbuckling"):
        flat(strip(), SEMI_ANALYTICAL, along=60.)


# ---------------------------------------------------------------- the setting
def test_the_method_is_saved_with_the_project_and_only_then():
    project = saved_strip()
    plain = project_to_dict(project)
    assert "panel_check_method" not in plain and plain["anyfem"]["format"] < project_file.PANEL_CHECK_METHOD_FORMAT
    command = SetPanelCheckMethod(SEMI_ANALYTICAL)
    command.do(project)
    data = project_to_dict(project)
    assert data["panel_check_method"] == SEMI_ANALYTICAL
    assert data["anyfem"]["format"] == project_file.PANEL_CHECK_METHOD_FORMAT == project_file.MAX_READ_FORMAT
    assert project_from_dict(data).panel_check_method == SEMI_ANALYTICAL
    command.undo(project)
    assert project_to_dict(project) == plain and project_from_dict(plain).panel_check_method == RP_C201


def test_a_file_with_a_wrong_method_is_refused():
    project = strip()
    SetPanelCheckMethod(SEMI_ANALYTICAL).do(project)
    data = project_to_dict(project)
    for wrong in ("something", None, ["rp-c201"]):
        with pytest.raises(ProjectFileError, match="unknown method"):
            project_from_dict(dict(data, panel_check_method=wrong))
    with pytest.raises(ProjectFileError, match="format 23"):
        project_from_dict(dict(data, anyfem={**data["anyfem"], "format": 22}))
    project.panel_check_method = "something"
    with pytest.raises(ProjectFileError, match="unknown method"):
        project_to_dict(project)


def test_the_method_is_no_part_of_the_model():
    from anyfem.document import DocumentSession
    session = DocumentSession(strip())
    before = session.revision
    session.execute(SetPanelCheckMethod(SEMI_ANALYTICAL))
    assert session.revision.model_hash == before.model_hash and session.revision.document_hash != before.document_hash
    assert session.dirty and session.undo() and session.project.panel_check_method == RP_C201


# ---------------------------------------------------------------- the calculation of a solved result
@pytest.mark.parametrize("method", list(METHODS))
def test_a_solved_result_is_checked_as_in_a_worker(method):
    """Bytes in, a result that can be sent back out; equal to the direct call for the same loads."""
    project, solution = solved()
    choices = load_choices(solution)
    assert choices == (("default", (1., 0.)), ("water", (0., 1.)), ("both (combination)", (1.2, 1.)))
    seen = []
    run = calculate(payload=payload_of(solution), loads=choices[:1] + choices[2:], method=method, progress=seen.append)
    run = pickle.loads(pickle.dumps(run))
    assert run.method == method and run.loads == ("default", "both (combination)") and run.factors == ((1., 0.), (1.2, 1.))
    assert len(run.results) == len(run.panels) == len(run.elements) and all(len(own) == 2 for own in run.results)
    assert {result.method for own in run.results for result in own} == {method}
    assert [step.fraction for step in seen] == sorted(step.fraction for step in seen) and seen[-1].fraction == 1
    assert any(METHODS[method] in step.message for step in seen)
    values = [result.use for own in run.results for result in own if result.use is not None]
    assert values and max(values) > .05


def test_combinations_come_from_the_present_project():
    project, solution = solved()
    changed = strip()
    changed.load_cases.update(project.load_cases, unsolved=LoadCase("unsolved"))
    changed.add_combination("later", {"water": 2.})
    changed.add_combination("other", {"water": 1., "unsolved": 1.})
    assert load_choices(solution, changed)[2:] == (("later (combination)", (0., 2.)),)


def test_what_cannot_be_checked_says_why():
    project, solution = solved()
    with pytest.raises(panel_check.PanelCheckError, match="Linear static"):
        load_choices(object())
    with pytest.raises(panel_check.PanelCheckError, match="at least one load"):
        calculate(payload=payload_of(solution), loads=(), method=RP_C201)
    mesh = solution.shapes[0].built.mesh
    kept = mesh._anyfem_panels
    try:
        mesh._anyfem_panels = None
        with pytest.raises(panel_check.PanelCheckError, match="does not know its plate panels"):
            calculate(payload=payload_of(solution), loads=load_choices(solution)[:1], method=RP_C201)
    finally:
        mesh._anyfem_panels = kept


@pytest.mark.parametrize("method", list(METHODS))
def test_every_row_and_the_file_name_the_method(method):
    _project, solution = solved()
    run = calculate(payload=payload_of(solution), loads=load_choices(solution)[:1], method=method)
    rows = list(csv.DictReader(io.StringIO(rows_as_csv(panel_rows(run)))))
    assert len(rows) == len(run.panels)
    assert {row["method"] for row in rows} == {METHODS[method]} and METHODS[method] not in {METHODS[OTHER[method]]}
    edition = panels.EDITION if method == RP_C201 else panels.SEMI_ANALYTICAL_EDITION
    assert {row["edition"] for row in rows} == {edition}
    for row, results in zip(rows, run.results):
        assert (row["usage factor"] == "") == (results[0].use is None) == bool(row["refused"])


def test_a_factor_above_one_is_never_shown_as_one():
    assert shown_use(.62, True) == "0.620 NOT RELIABLE" and shown_use(None, True) == "refused"
    assert [shown_use(value) for value in (None, .99999, 1., 1.0000001, 1.2, float("inf"))] == [
        "refused", "1.000", "1.000", "1.001", "1.200", "no resistance"]


def test_the_process_of_a_check_starts_without_the_solver():
    """It must answer the window within seconds, also on a busy computer."""
    code = "import sys, anyfem.job_process, anyfem.panel_check_worker; print([name for name in ('anyfesolver', 'scipy', 'anybuckling') if name in sys.modules])"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "[]"


# ---------------------------------------------------------------- the panels travel with the mesh
def test_the_panels_go_with_the_copy_for_the_solver():
    from anyfem.mesh_jobs import clone_mesh_for_job
    mesh = strip().generate_mesh(target_size=.25)
    assert clone_mesh_for_job(mesh)._anyfem_panels == mesh._anyfem_panels
    mesh._anyfem_panels = None
    assert clone_mesh_for_job(mesh)._anyfem_panels is None


def test_the_panels_follow_new_element_numbers():
    from anyfem.mesh_numbering import number_full_mesh
    from types import SimpleNamespace
    project = strip()
    mesh = project.generate_mesh(target_size=.25)
    numbered = number_full_mesh(mesh, SimpleNamespace(node_high_water=5000, element_high_water=7000, generation=1),
                                source_geometry=project.geometry)
    assert min(numbered.quads) > 7000

    def middles(mesh):
        return [sorted(tuple(sum(mesh.nodes[node][axis] for node in mesh.quads[element][:4]) for axis in range(3)) for element in own)
                for own in mesh._anyfem_panels.elements]
    assert middles(numbered) == middles(mesh) and numbered._anyfem_panels.panels == mesh._anyfem_panels.panels


@pytest.mark.parametrize("uses, text", [((1.2, .4), "above 1"), ((1.2, None), "above 1, and refused in another load"), ((.4, None), "refused"),
                                        ((.4, .7), "0.5 to 0.8"), ((None, None), "refused")])
def test_the_picture_never_hides_a_refused_load(uses, text):
    from types import SimpleNamespace
    from anyfem.presentation.panel_check import panel_check_scene
    from anyfem.ui.scene import Scene
    results = (tuple(SimpleNamespace(use=use, case=case, uncertain=False, warnings=()) for case, use in enumerate(uses)),)
    run = panel_check.PanelCheckRun(RP_C201, ("a", "b"), ((1., 0.), (0., 1.)), ({},), ((7,),), results, edition=panels.EDITION)
    legend = panel_check_scene(Scene(), run).legend
    assert [entry for entry, _colour in legend["entries"]] == [f"{text}: 1"] and legend["title"].endswith("DNV-RP-C201, October 2010")


@pytest.mark.parametrize("method, title", [(RP_C201, "DNV-RP-C201, October 2010"), (SEMI_ANALYTICAL, "Semi-analytical (ANYbuckling S3/U3), ultimate capacity")])
def test_a_run_names_its_method_with_the_edition(method, title):
    _project, solution = solved()
    assert calculate(payload=payload_of(solution), loads=load_choices(solution)[:1], method=method).title == title


def test_the_panels_of_a_plate_that_was_meshed_anew_as_a_whole_have_its_new_elements():
    """Such an update of a part is a new mesh of the whole model, so that its panels are right; other updates have none."""
    from dataclasses import replace
    from test_mesh_whole_plate_update import plate
    session, settings, edges = plate()
    old = session.mesh._anyfem_panels
    new = session.update_mesh(replace(settings, overrides=((edges[0], 8),)))
    found = new._anyfem_panels
    assert len(old.panels) == len(found.panels) == 1 and not found.problem and not any(found.reasons)
    assert sorted(found.elements[0]) == sorted(new.quads) and not set(found.elements[0]) & set(old.elements[0])


@pytest.mark.parametrize("use, refused, text", [
    (.3, False, "up to 1, but NOT RELIABLE: 3-node triangles"), (1.3, False, "above 1, NOT RELIABLE: 3-node triangles"),
    (.3, True, "refused, and NOT RELIABLE in the other loads: 3-node triangles"), (1.3, True, "above 1, NOT RELIABLE: 3-node triangles, and refused in another load")])
def test_the_picture_marks_a_factor_that_is_not_reliable(use, refused, text):
    """Also one above 1, and one beside a load that is refused."""
    from types import SimpleNamespace
    from anyfem.presentation.panel_check import LOOKS, REFUSED, panel_check_scene
    from anyfem.ui.scene import Scene
    results = (SimpleNamespace(use=use, case=0, uncertain=True, warnings=()), *((SimpleNamespace(use=None, case=1, uncertain=False, reasons=("no",)),) * refused))
    run = panel_check.PanelCheckRun(RP_C201, ("a", "b"), ((1.,), (1.,)), ({},), ((7,),), (results,))
    (entry, colour), = panel_check_scene(Scene(), run).legend["entries"]
    assert entry == f"{text}: 1" and len({look[1] for look in LOOKS} | {REFUSED}) == len(LOOKS) + 1 and (text, colour) in LOOKS


def test_two_names_never_look_the_same_in_a_saved_picture():
    """A letter that the font of the picture does not have is written as its number."""
    from PIL import Image
    from anyfem.presentation.panel_check import with_legend
    made = [with_legend(Image.new("RGB", (900, 300)), {"title": "t", "entries": [], "note": note}).tobytes()
            for note in ("\u98a8\u8377\u91cd", "\u96ea\u8377\u91cd", "\\u{98a8}\\u{8377}\\u{91cd}", "b\u00f8lge", "blge", "\U0001f600", "\u1f600")]
    assert len(set(made)) == 7


@pytest.mark.parametrize("size", [(16, 300), (400, 300), (3840, 2160)])
def test_the_legend_of_a_saved_picture_has_room(size):
    """Every line fits, also below a picture that is narrower than the words."""
    from PIL import Image
    from anyfem.presentation.panel_check import with_legend
    title = "Panel buckling, usage factor: Semi-analytical (ANYbuckling S3/U3), ultimate capacity"
    made = with_legend(Image.new("RGB", size, "blue"), {"title": title, "entries": [("above 1: 3", "#c0392b")], "note": ", ".join(f"load {n}" for n in range(40))})
    assert made.width == max(size[0], 320) and made.crop((0, 0, *size)).getcolors(10 ** 7) == [(size[0] * size[1], (0, 0, 255))]
    text = made.crop((0, size[1], *made.size)).convert("L")
    dark = text.point(lambda value: 255 * (value < 100)).getbbox()
    assert dark[2] < made.width - 5 and dark[3] < text.height           # nothing is cut off at the right or below


def test_a_load_case_that_was_solved_twice_is_two_loads(monkeypatch):
    """One of them has its own solution only, not the sum of both."""
    from types import SimpleNamespace
    one = SimpleNamespace(built=SimpleNamespace(combination=None))
    monkeypatch.setattr(panel_check, "_shapes", lambda _solution: ((one,) * 3, ("Wind", "Wind", "Wind (1 of 2)")))
    names, factors = zip(*panel_check.load_choices(None, SimpleNamespace(load_cases={}, combinations={"wind": SimpleNamespace(factors={"Wind": 2.}), "design": SimpleNamespace(factors={"Wind (1 of 2)": 1.35})})))
    assert names[-1] == "design (combination)" and len(names) == 4 and factors[-1] == (0., 0., 1.35)          # "Wind" is not one solution
    names, factors = names[:-1], factors[:-1]
    assert len(set(names)) == 3 and all("Wind" in name for name in names) and factors == ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))


def test_a_long_name_of_one_load_leaves_room_for_the_colours():
    from types import SimpleNamespace
    from anyfem.presentation.panel_check import panel_check_scene
    from anyfem.ui.scene import Scene
    name = "Operating condition with a long name " * 9
    run = panel_check.PanelCheckRun(RP_C201, (name,), ((1.,),), ({},), ((7,),), ((SimpleNamespace(use=.3, case=0, uncertain=False, warnings=()),),))
    legend = panel_check_scene(Scene(), run).legend
    assert legend["note"] == name and legend["short note"] == name[:40] + "..."


def test_a_combination_is_never_taken_for_the_load_case_with_its_name():
    """The solved combination ``default`` is not the load case ``default`` in the combination ``check``."""
    from anyfem.job_process import loads as read
    from anyfem.result_transport import decode_result
    project, solution = solved.__wrapped__()                    # one of its own, because it is changed here
    mesh = solution.built.mesh
    del project.combinations["both"]
    project.add_combination("default", {"default": .1})
    project.add_combination("check", {"default": 1.})
    project.add_combination("other", {"water": 1.})
    run = lambda **options: solve_linear_static(project, mesh=mesh, **options)
    of_combination, of_case = run(combination="default"), run(load_case="default")
    for solution in (of_combination, decode_result(read(payload_of(of_combination)))):          # as it comes back from a job, too
        assert load_choices(solution) == (("default (combination)", (1.,)),)
    assert load_choices(of_case) == (("default", (1.,)), ("default (combination)", (.1,)), ("check (combination)", (1.,)))


def test_a_warning_in_a_load_that_does_not_govern_is_not_lost():
    from types import SimpleNamespace
    from anyfem.presentation.panel_check import panel_check_scene
    from anyfem.ui.scene import Scene
    item = lambda case, use, *warnings: SimpleNamespace(use=use, case=case, uncertain=False, warnings=warnings, reasons=())
    results = ((item(0, .9, "near: a"), item(1, .5, "near: b", "side: open"), item(2, .4, "side: open"), item(3, None)), (item(0, .3),))
    run = panel_check.PanelCheckRun(RP_C201, ("a", "b", "c", "d"), ((1.,),) * 4, ({}, {}), ((7,), (8,)), results)
    assert run.warnings(0) == ("near: a", "in b: near: b", "in b, c: side: open") and run.warnings(1) == ()
    legend = panel_check_scene(Scene(), run).legend
    assert legend["note"].endswith("; panels with warnings, see the table: 1") and legend["short note"].endswith(": 1")
    both = ((item(0, .9, "NOT RELIABLE: use a finer mesh"), item(1, .5, "NOT RELIABLE: use a finer mesh")),)
    assert replace(run, results=both).warnings(0) == ("NOT RELIABLE: use a finer mesh", "also in b: NOT RELIABLE")


def test_choices_that_differ_in_spaces_only_or_have_a_comma_are_told_apart(monkeypatch):
    from types import SimpleNamespace
    one = SimpleNamespace(built=SimpleNamespace(combination=None))
    project = SimpleNamespace(load_cases={}, combinations={"Wave": SimpleNamespace(factors={"b": 2.})})
    monkeypatch.setattr(panel_check, "_shapes", lambda _solution: ((one,) * 4, ("Wave   (combination)", "a  b", "a b", "b")))
    names = [name for name, _factors in load_choices(None, project)]
    assert names == ["Wave   (combination)", "a  b (1 of 2)", "a b (2 of 2)", "b", "Wave (combination) (combination)"]
    listed = lambda *loads: panel_check.PanelCheckRun(RP_C201, loads, (), (), (), ()).load_names
    assert listed("A, B", "C") == "'A, B', C" and len({listed("A, B", "C"), listed("A", "B, C"), listed("A", "B", "C"), listed("'A", "B', C")}) == 4


def one_row_solved(*cases, rows=1):
    """Four strips of plate side by side, each with one row of elements (or more), solved in these load cases."""
    from test_panel_one_row import strips
    project, mesh, _found, _frames, number, _make = strips(rows)
    project.load_cases = {case.name: case for case in cases}
    solution = solve_linear_static_many(project, mesh=mesh, load_cases=tuple(project.load_cases), load_tolerance=None)
    return project, mesh, mesh._anyfem_panels, number, solution


@pytest.mark.parametrize("way", ["whole", "encoded"])
def test_one_row_of_elements_gives_the_same_after_the_worker_process(way):
    """Where a pressure comes from is kept beside the load case: it is sent with the result, there and back."""
    from anyfem.job_process import dumps, loads as read
    from anyfem.model.attributes import WetPressure
    from anyfem.panel_buckling import OPEN_SIDE, MembraneOperator, combined, solution_loads
    from anyfem.panel_own_bending import without_own_bending
    from anyfem.panel_pressure import sources
    from anyfem.result_transport import decode_result
    from test_panel_one_row import strips
    project, mesh, *_rest = strips()
    values = {name: 0. if at % 2 else 1.5e4 for at, name in enumerate(mesh.elements_of_face[project.ground])}
    project, mesh, found, number, solution = one_row_solved(
        LoadCase("field", wet_pressures=[WetPressure(expression="10000 + 5000*y")]),
        LoadCase("each", wet_pressures=[WetPressure(mapping=values, mapping_key="element")]),
        LoadCase("plate", pressures=[Pressure(EntityRef("face", project.ground), 2e4)]))
    shapes = solution.shapes
    frames = panel_frames(project, found)
    operator = MembraneOperator(shapes[0].built, found, frames)
    loads = without_own_bending(operator, found, frames, shapes, solution_loads(operator, found, frames, shapes, mesh), mesh)
    direct = check_panels(project, found, frames, combined(loads, [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]), material_factor=panel_check.MATERIAL_FACTOR)
    assert all(item.use is not None for item in direct[number]) and OPEN_SIDE in direct[number][1].warnings
    back = read(dumps(solution)) if way == "whole" else decode_result(read(payload_of(solution)))        # from the solution's process to the window
    assert all(shape.built.load_case is not other.built.load_case and len(sources(shape.built.load_case)) == len(sources(other.built.load_case)) > 0
               for shape, other in zip(back.shapes, solution.shapes))
    run = calculate(payload=payload_of(back), loads=load_choices(back), method=RP_C201)         # and to that of the check
    assert repr(run.results) == repr(direct)


class _Unreadable:
    """A field of a class of its own that can be sent, but not made again in the other process."""

    def __getstate__(self):
        return {"some": 1}

    def __setstate__(self, state):
        raise RuntimeError("cannot be made again")


@pytest.mark.parametrize("way", ["whole", "encoded"])
@pytest.mark.parametrize("field", [lambda *_: None, _Unreadable()], ids=["cannot be sent", "cannot be read"])
def test_a_note_that_does_not_arrive_never_stops_the_result(field, way):
    """Its panels are refused, and no others."""
    from anyfem.job_process import dumps, loads as read
    from anyfem.model.attributes import WetPressure
    from anyfem.panel_pressure import _noted
    from anyfem.result_transport import decode_result
    _project, _mesh, _found, number, solution = one_row_solved(LoadCase("field", wet_pressures=[WetPressure(expression="10000 + 5000*y")]), LoadCase("none"))
    noted = _noted(solution.shapes[0].built.load_case)
    at = next(at for at, item in enumerate(noted) if hasattr(item, "field"))
    noted[at] = replace(noted[at], field=field)
    back = read(dumps(solution)) if way == "whole" else decode_result(read(payload_of(solution)))
    run = calculate(payload=payload_of(back), loads=load_choices(back), method=RP_C201)
    assert "cannot be evaluated again" in run.results[number][0].reasons[0] and run.results[number][1].use is not None


@pytest.mark.parametrize("way", ["whole", "encoded"])
@pytest.mark.parametrize("rows", [1, 2])
def test_forces_on_the_nodes_whose_note_does_not_arrive_refuse_their_panels(rows, way):
    """As the note itself does, also with more rows of elements: forces can cancel, and no element shows the pressure."""
    from anyfem.job_process import dumps, loads as read
    from anyfem.panel_pressure import _Forces, _noted, _Surface
    from anyfem.result_transport import decode_result
    from test_panel_one_row import cannot_be_made, strips
    project, *_rest = strips()
    beside = next(face for face in project.geometry.faces if face != project.ground)                # some load, on a wall below an edge
    project, _mesh, _found, number, solution = one_row_solved(*(LoadCase(name, pressures=[Pressure(EntityRef("face", beside), 1.)]) for name in ("forces", "none")), rows=rows)
    surfaces = _Surface((EntityRef("face", project.ground),), "positive_normal", None, "floor", "floor"),
    refused, noted = [], _noted(solution.shapes[0].built.load_case)
    given = list(noted)
    for kind in (_Forces, type("Unreadable", (_Forces,), {"__reduce__": lambda self: (cannot_be_made, ())}),
                 type("Unsendable", (_Forces,), {"__reduce__": lambda self: cannot_be_made()})):
        noted[:] = [*given, kind(surfaces)]
        back = read(dumps(solution)) if way == "whole" else decode_result(read(payload_of(solution)))
        run = calculate(payload=payload_of(back), loads=load_choices(back), method=RP_C201)
        refused.append([at for at, results in enumerate(run.results) if results[0].use is None])
        assert run.results[number][1].use is not None
    assert number in refused[0] and refused[1] == refused[2] == refused[0]


def test_a_given_movement_without_a_load_is_checked():
    from test_panel_one_row import floor
    project, mesh, found, _frames, number, _make = floor()
    upright = [face for face in project.geometry.faces if face != project.ground]
    ends = [face for face in upright if abs(project.geometry.faces[face].surface.normal[0]) > .5] or upright
    project.load_cases = {}
    project.wet_surfaces.clear()
    project.supports.clear()
    project.add_support(Support("one", EntityRef("face", ends[0]), dict.fromkeys(("ux", "uy", "uz", "rx", "ry", "rz"), 0.)))
    project.add_support(Support("other", EntityRef("face", ends[1]), {"ux": -1e-4}))
    solution = solve_linear_static(project, mesh=mesh)
    assert solution.built.load_case is None
    run = calculate(payload=payload_of(solution), loads=load_choices(solution), method=RP_C201)
    assert run.loads == ("load case",) and run.results[number][0].use is not None
