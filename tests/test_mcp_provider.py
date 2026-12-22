"""The operations offered to language models: catalogue, commands, jobs and results."""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from anyfem import commands as command_types
from anyfem.automation.catalogue import COMMANDS, NOT_OFFERED, VIRTUAL
from anyfem.automation.provider import OPERATIONS, provider
from anyfem.automation.session import FemRefusal, FemSession, _record_type, describe_command


@pytest.fixture
def fem(tmp_path):
    def resolve_write(path, overwrite=False):
        made = tmp_path / path
        if made.exists() and not overwrite:
            raise FileExistsError(path)
        return made

    session = FemSession({"resolve_read": lambda path: tmp_path / path, "resolve_write": resolve_write}, executor="thread")
    yield session
    session.close()


def refused(fem, name, /, **arguments):
    with pytest.raises(FemRefusal) as caught:
        fem.call(name, arguments)
    return caught.value


def command(name, label=None, /, **arguments):
    return {"command": name, "arguments": arguments, **({"name": label} if label else {})}


def plate(length=1.0, width=1.0, thickness=0.01):
    return [
        command("AddPoint", "a", x=0, y=0, z=0), command("AddPoint", "b", x=length, y=0, z=0),
        command("AddPoint", "c", x=length, y=width, z=0), command("AddPoint", "d", x=0, y=width, z=0),
        command("AddPlate", "p", vertex_ids=["$a", "$b", "$c", "$d"]),
        command("AddMaterial", name="steel", elastic_modulus=2.1e11, poisson_ratio=0.3, density=7850.0),
        command("AddPlateSection", name="deck", thickness=thickness, material="steel"),
        command("AssignPlate", face_id="$p", section="deck"),
    ]


def cantilever():
    return plate(2.0, 0.2) + [
        command("AddSupport", ref="edge:4", constraints={name: 0 for name in ("ux", "uy", "uz", "rx", "ry", "rz")}),
        command("AddLineLoad", ref="edge:2", force_per_length=[0, 0, -500.0], case="tip"),
    ]


# -- catalogue ----------------------------------------------------------
def test_every_public_command_is_offered_or_has_a_reason():
    public = {name for name, item in vars(command_types).items()
              if inspect.isclass(item) and issubclass(item, command_types.Command) and item.__module__ == command_types.__name__
              and not name.startswith("_")}
    public -= {"Command", "CompositeCommand", "FeatureCommand", "GeometryCommand"}
    assert public == (set(COMMANDS) - set(VIRTUAL)) | set(NOT_OFFERED)
    assert not set(COMMANDS) & set(NOT_OFFERED)


@pytest.mark.parametrize("name", COMMANDS)
def test_offered_fields_match_the_command(name):
    """A new, renamed or newly required command argument must be dealt with here."""

    spec = COMMANDS[name]
    fields = {key.rstrip("?") for key in spec.fields}
    renamed = {"AddSteel": set(), "AddMaterial": {"hardening", "symmetry", "constants", "hill"}}
    parameters = {key: item for key, item in inspect.signature(_record_type(name)).parameters.items() if key not in ("label", "id", "region")}
    assert set(parameters) - {"_previous"} == fields | set(spec.omitted) | renamed.get(name, set())
    for key, item in parameters.items():
        if item.default is item.empty and item.kind is not item.VAR_KEYWORD and key in fields:
            assert key in spec.fields or name in ("AddSupport",), f"{name}.{key} is required by ANYfem"
    described = describe_command(name)
    assert set(described["arguments"]) | set(described.get("optional", {})) == fields


def test_no_operation_or_command_takes_code():
    words = {"code", "code_vectorized", "script", "python", "callable"}
    assert not words & {key.rstrip("?") for spec in COMMANDS.values() for key in spec.fields}
    assert not words & {key for item in OPERATIONS for key in item["input_schema"]["properties"]}


def test_every_operation_has_a_method():
    assert {"_do_" + item["name"] for item in OPERATIONS} == {name for name in dir(FemSession) if name.startswith("_do_")}


def test_provider_conforms_to_the_host_contract():
    pytest.importorskip("anymcp")
    from anymcp.check import check_target

    assert check_target("fem", "anyfem.automation.provider:provider") == []
    assert provider().domain == "fem"


# -- commands -----------------------------------------------------------
def test_a_batch_uses_earlier_results_and_is_one_undo_step(fem):
    made = fem.call("run_commands", {"commands": plate()})
    assert made["results"][:5] == ["vertex:1", "vertex:2", "vertex:3", "vertex:4", "face:1"]
    assert made["created"] == {"vertices": "1-4", "edges": "1-4", "faces": "1"}
    assert fem.call("undo", {})["faces"] == 0 and not fem.project.materials
    assert fem.call("undo", {})["undone"] is False
    assert fem.call("redo", {})["faces"] == 1 and fem.project.face_sections == {1: "deck"}


def test_a_failed_batch_changes_nothing_and_names_the_command(fem):
    before = fem.document.revision
    error = refused(fem, "run_commands", commands=plate() + [command("AssignPlate", face_id="face:1", section="missing")])
    assert error.code == "COMMAND_REFUSED" and "commands[8] AssignPlate" in str(error) and error.details["model_changed"] is False
    assert fem.document.revision == before and not fem.project.geometry.vertices
    assert not fem.document.commands.can_undo


def test_dry_run_reports_without_changing(fem):
    made = fem.call("run_commands", {"commands": plate(), "dry_run": True})
    assert made["dry_run"] is True and made["created"]["faces"] == "1"
    assert not fem.project.geometry.vertices and fem.document.revision.sequence == 0


def test_lists_make_one_command_each_and_strips_can_be_used(fem):
    fem.call("run_commands", {"commands": plate() + [
        command("AddBeamSection", name="fb", profile="Flatbar", material="steel", flange_width=0.1, flange_thickness=0.01, offset_mode="automatic"),
        command("StripFace", "s", face_id="$p", axis=0, count=4), command("AssignBeam", edge_id="$s.1", section="fb"),
        command("AddPressure", "q", ref="$s.0", value=1000.0, case="sea")]})
    assert sorted(fem.project.edge_sections.values()) == ["fb"] * 3
    loads = fem.call("list_records", {"kind": "loads", "limit": 2})
    assert loads["total"] == 4 and len(loads["items"]) == 2 and loads["items"][0]["value"] == 1000.0
    assert fem.call("list_records", {"kind": "loads", "limit": 2, "offset": 3})["items"][0]["case"] == "sea"


def test_pattern_and_copy_return_the_new_entities(fem):
    made = fem.call("run_commands", {"commands": plate() + [
        command("CopyEntities", references=["$p"], translation=[0, 0, 1.0]),
        command("LinearPattern", references=["$p"], direction=[0, 0, -1.0], spacing=1.0, count=2)]})
    assert [item for item in made["results"][-2] if item.startswith("face")] == ["face:2"]
    assert len([item for item in made["results"][-1] if item.startswith("face")]) == 2
    assert made["created"]["faces"] == "1-4"


@pytest.mark.parametrize("bad, text", [
    (command("AddPoint", x=0, y=0), "missing ['z']"),
    (command("AddPoint", x=0, y=0, z=0, w=1), "unknown ['w']"),
    (command("AddPoint", x=True, y=0, z=0), "finite number"),
    (command("AddPoint", x="$nothing", y=0, z=0), "earlier command"),
    (command("AssignPlate", face_id="edge:1", section="deck"), "'face:N'"),
    (command("AssignPlate", face_id=1, section="deck"), "'face:N'"),
    (command("AddSupport", ref="edge:1", constraints={"ux": True}), "finite number"),
    (command("AddWetPressure", case="c", code="def pressure(x, y, z): return 0"), "unknown ['code']"),
    (command("AddRegion"), "regions are not covered"),
    (command("AddPlat"), "no command 'AddPlat'"),
])
def test_bad_commands_are_refused(fem, bad, text):
    error = refused(fem, "run_commands", commands=[bad])
    assert text in str(error) and fem.document.revision.sequence == 0


def test_a_stale_expected_revision_is_refused(fem):
    fem.call("run_commands", {"commands": plate(), "expected_revision": 0})
    assert refused(fem, "run_commands", commands=[command("ClearRefinements")], expected_revision=0).code == "STALE_REVISION"


def test_locked_geometry_is_refused_as_the_command_stack_does(fem):
    fem.project.geometry_editing_disabled_reason = "mesh-only model"
    assert refused(fem, "run_commands", commands=plate()).code == "GEOMETRY_LOCKED"


def test_entities_are_found_by_box(fem):
    fem.call("run_commands", {"commands": plate(2.0, 1.0)})
    found = fem.call("list_entities", {"kind": "edge", "box_min": [2, 0, 0], "box_max": [2, 1, 0]})
    assert [item["ref"] for item in found["items"]] == ["edge:2"] and found["items"][0]["length_m"] == 1.0
    face = fem.call("list_entities", {"kind": "face"})["items"][0]
    assert face["normal"] == [0.0, 0.0, 1.0] and face["section"] == "deck"


# -- mesh, solve and results --------------------------------------------
def run_cantilever(fem):
    fem.call("run_commands", {"commands": cantilever()})
    mesh = fem.call("mesh", {"target_size": 0.1, "wait_s": 20})
    while mesh["status"] == "running":
        mesh = fem.call("job", {"wait_s": 20})
    assert mesh["status"] == "completed", mesh
    return mesh


def solve(fem, **arguments):
    made = fem.call("solve", {"wait_s": 20, **arguments})
    while made["status"] == "running":
        made = fem.call("job", {"wait_s": 20})
    assert made["status"] == "completed", made
    return made


def test_cantilever_matches_a_direct_solve_and_beam_theory(fem):
    from anyfem.solve.run import solve_linear_static

    assert run_cantilever(fem)["mesh"]["elements"] == 40
    solve(fem, analysis="linear_static", load_case="tip")
    summary = fem.call("result_summary", {})
    direct = solve_linear_static(fem.document.snapshot().thaw(), target_size=0.1, load_case="tip")
    assert summary["max_translation"]["value_m"] == pytest.approx(direct.max_translation()[1], rel=1e-9)
    # P L^3 / (3 E I) for a 0.2 m wide, 10 mm thick strip with 100 N at the tip.
    theory = 100.0 * 2.0**3 / (3 * 2.1e11 * 0.2 * 0.01**3 / 12)
    assert summary["max_translation"]["value_m"] == pytest.approx(theory, rel=0.05)
    assert summary["max_translation"]["position_m"][0] == 2.0 and summary["current"] is True

    lowest = fem.call("result_extremes", {"field": "uz", "reduction": "max_abs"})
    assert lowest["min"]["value"] == pytest.approx(-summary["max_translation"]["value_m"], rel=1e-6) and lowest["unit"] == "m"
    stress = fem.call("result_extremes", {"field": "von_mises", "reduction": "max_abs", "refs": ["face:1"]})
    assert stress["unit"] == "Pa" and stress["max"]["on"] == "face:1"
    at = fem.call("result_at", {"refs": ["vertex:1", "vertex:2"]})
    assert at["items"][0]["displacement"]["uz"] == pytest.approx(0, abs=1e-12)
    assert at["items"][1]["displacement"]["uz"] == pytest.approx(lowest["min"]["value"], rel=0.05)


def test_modal_shapes_and_a_model_change_makes_results_old(fem):
    run_cantilever(fem)
    job = solve(fem, analysis="modal", num_modes=3)
    made = fem.call("result_summary", {"limit": 2})
    assert made["value_unit"] == "Hz" and made["shapes"]["total"] == 3 and len(made["shapes"]["items"]) == 2
    assert "arbitrary scale" in made["note"]
    assert refused(fem, "result_extremes", field="uz", reduction="mean", shape=3).code == "BAD_ARGUMENTS"
    fem.call("run_commands", {"commands": [command("AddPlateSection", name="deck", thickness=0.02, material="steel")]})
    assert fem.call("result_summary", {"job_id": job["job_id"]})["current"] is False
    assert refused(fem, "solve", analysis="modal", num_modes=1).code == "NO_CURRENT_MESH"


def test_solve_arguments_are_checked(fem):
    assert refused(fem, "mesh", target_size=0.1).code == "EMPTY_MODEL"
    assert refused(fem, "result_summary").code == "NO_RESULT"
    assert refused(fem, "job").code == "NO_JOB"
    assert refused(fem, "solve", analysis="modal", num_modes=1).code == "NO_CURRENT_MESH"
    run_cantilever(fem)
    for arguments in ({"analysis": "linear_static"}, {"analysis": "modal"}, {"analysis": "linear_static", "load_case": "tip", "num_modes": 2},
                      {"analysis": "nonlinear_static", "load_case": "tip"}, {"analysis": "modal", "num_modes": 1, "load_case": "tip"}):
        assert refused(fem, "solve", **arguments).code == "BAD_ARGUMENTS", arguments
    assert refused(fem, "solve", analysis="linear_static", load_case="none").details["known"] == ["tip"]


def test_unapproved_python_pressure_code_is_not_run(fem):
    run_cantilever(fem)
    fem.project.untrusted_code = lambda: [("tip", "sea", "code")]
    assert refused(fem, "solve", analysis="linear_static", load_case="tip").code == "UNTRUSTED_CODE"


def test_check_model_names_what_is_missing(fem):
    fem.call("run_commands", {"commands": plate()})
    made = fem.call("check_model", {"analysis": "linear_static"})
    assert made["complete"] is False and "support" in made["problems"]
    assert fem.call("check_model", {"analysis": "modal"})["complete"] is True


def test_jobs_run_in_worker_processes_and_can_be_cancelled(tmp_path):
    fem = FemSession({"resolve_read": Path, "resolve_write": Path})
    try:
        fem.call("run_commands", {"commands": cantilever()})
        first = fem.call("mesh", {"target_size": 0.1, "wait_s": 0})
        assert first["status"] == "running"
        assert refused(fem, "mesh", target_size=0.1).code == "BUSY"
        assert fem.call("cancel_job", {"job_id": first["job_id"]})["status"] in ("running", "cancelled", "completed")
        while fem.call("job", {"wait_s": 20})["status"] == "running":
            pass
        mesh = fem.call("mesh", {"target_size": 0.1, "wait_s": 20})
        while mesh["status"] == "running":
            mesh = fem.call("job", {"wait_s": 20})
        solve(fem, analysis="linear_static", load_case="tip")
        assert fem.call("result_summary", {})["max_translation"]["value_m"] > 0
    finally:
        fem.close()


# -- files --------------------------------------------------------------
def test_save_open_and_unsaved_changes(fem, tmp_path):
    fem.call("run_commands", {"commands": cantilever()})
    assert refused(fem, "new_project", name="other").code == "UNSAVED_CHANGES"
    saved = fem.call("save_project", {"path": "beam.anyfem"})
    assert saved["unsaved_changes"] is False and not list(tmp_path.glob("*.lock"))
    assert not fem.project.jobs and not fem.project.analyses
    fem.call("new_project", {"name": "other"})
    opened = fem.call("open_project", {"path": "beam.anyfem"})
    assert opened["faces"] == 1 and opened["load_cases"] == ["tip"] and opened["unsaved_changes"] is False
    with pytest.raises(FileExistsError):
        fem.call("save_project", {"path": "beam.anyfem"})
    assert refused(fem, "save_project", path="beam.txt").code == "BAD_PATH"


def test_a_project_open_in_anyfem_is_not_overwritten(fem, tmp_path):
    from anyfem.io.recovery import ProjectLock

    lock = ProjectLock(tmp_path / "beam.anyfem")
    assert lock.acquire().acquired
    try:
        assert refused(fem, "save_project", path="beam.anyfem", overwrite=True).code == "LOCKED"
        assert not (tmp_path / "beam.anyfem").exists()
    finally:
        lock.release()


def test_report_is_written(fem, tmp_path):
    run_cantilever(fem)
    solve(fem, analysis="linear_static", load_case="tip")
    fem.call("save_report", {"path": "beam.md"})
    assert "von_mises" in (tmp_path / "beam.md").read_text(encoding="utf-8")
