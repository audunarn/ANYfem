"""The operations offered to language models: catalogue, commands, jobs and results."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
import re

import pytest

from anyfem import commands as command_types
from anyfem.automation.catalogue import COMMANDS, NOT_OFFERED, VIRTUAL
from anyfem.automation.provider import OPERATIONS, RECORDS, provider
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
def test_command_search_filters_without_bypassing_the_catalogue(fem):
    found = fem.call("describe_commands", {"query": "POINT add"})
    assert "AddPoint" in found and "AddMaterial" not in found
    assert fem.call("describe_commands", {"query": "AddOutputRequest"}) == {}
    assert fem.call("describe_commands", {"names": ["AddPoint", "AddMaterial"], "query": "point"}) == {
        "AddPoint": describe_command("AddPoint")
    }
    assert refused(fem, "describe_commands", names=["Bogus"], query="point").code == "UNKNOWN_COMMAND"


def test_editor_and_mcp_catalogues_account_for_each_difference(fem):
    from anyfem.scripting import ScriptRunner

    with ScriptRunner(fem.document) as runner:
        python = set(runner.run("result = commands.describe()").return_value)
    mcp = set(fem.call("describe_commands", {}))
    assert python - mcp == set(NOT_OFFERED) | {"CompositeCommand"}
    assert mcp - python == set(VIRTUAL)


def test_every_public_command_is_offered_or_has_a_reason():
    public = {name for name, item in vars(command_types).items()
              if inspect.isclass(item) and issubclass(item, command_types.Command) and item.__module__ == command_types.__name__
              and not name.startswith("_")}
    public.update(name for name in command_types.__all__
                  if inspect.isclass(cls := getattr(command_types, name)) and issubclass(cls, command_types.Command))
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
    pytest.importorskip("anyxmcp")
    from anyxmcp.check import check_target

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
    (command("SetAcceleration", case="c", vector=[0, 0, -9.81], coordinate_system_id="tilted"), "only 'global' is possible"),
    (command("AddRegion"), "missing"),
    (command("AddRegion", name="x", references=["vertex:999"]), "999"),
    (command("SetUnitProfile", profile="invalid"), "invalid"),
    (command("EditGeometrySet", region_id="unknown"), "provide a new name"),
    (command("DeleteWindTurbineLoad", load_id="missing"), "unknown wind turbine"),
    (command("AddSketch", support_face="edge:1", definition={"points": [[0, 0], [1, 0], [0, 1]]}), "plate face"),
    (command("AddSketch", support_face="face:1", definition={"points": [], "code": "x"}), "expected a sketch"),
    (command("AddSketch", support_face="face:1", definition={"points": [[0, False]]}), "finite number"),
    (command("AddPlat"), "no command 'AddPlat'"),
])
def test_bad_commands_are_refused(fem, bad, text):
    error = refused(fem, "run_commands", commands=[bad])
    assert text in str(error) and fem.document.revision.sequence == 0


def test_a_stale_expected_revision_is_refused(fem):
    first = fem.call("summary", {})["revision"]
    second = fem.call("run_commands", {"commands": plate(), "expected_revision": first})["revision"]
    assert refused(fem, "run_commands", commands=[command("ClearRefinements")], expected_revision=first).code == "STALE_REVISION"
    fem.call("run_commands", {"commands": [command("AddPoint", x=0, y=0, z=1)], "expected_revision": second})


def test_a_revision_of_a_replaced_project_is_refused(fem):
    first = fem.call("new_project", {"name": "a"})["revision"]
    second = fem.call("new_project", {"name": "b"})["revision"]
    assert first != second
    error = refused(fem, "run_commands", commands=[command("AddPoint", x=0, y=0, z=0)], expected_revision=first)
    assert error.code == "STALE_REVISION" and error.details["revision"] == second and not fem.project.geometry.vertices


def test_locked_geometry_is_refused_as_the_command_stack_does(fem):
    fem.project.geometry_editing_disabled_reason = "mesh-only model"
    assert refused(fem, "run_commands", commands=plate()).code == "GEOMETRY_LOCKED"


def test_entities_are_found_by_box(fem):
    fem.call("run_commands", {"commands": plate(2.0, 1.0)})
    found = fem.call("list_entities", {"kind": "edge", "box_min": [2, 0, 0], "box_max": [2, 1, 0]})
    assert [item["ref"] for item in found["items"]] == ["edge:2"] and found["items"][0]["length_m"] == 1.0
    face = fem.call("list_entities", {"kind": "face"})["items"][0]
    assert face["normal"] == [0.0, 0.0, 1.0] and face["section"] == "deck"


# -- undo ---------------------------------------------------------------
def saved_state(fem, reread=False):
    """The project as it would be saved, without geometry bookkeeping such as revision counters."""

    from anyfem.document import _document_payload
    from anyfem.io.project_file import project_from_dict, project_to_dict

    project = project_from_dict(json.loads(json.dumps(project_to_dict(fem.project)))) if reread else fem.project
    return json.dumps(_document_payload(project_to_dict(project)), sort_keys=True)


def whole_state(fem):
    """Everything a save keeps, geometry bookkeeping and the hash included, and the records as they are in memory and as listed."""

    from anyfem.io.project_file import project_to_dict

    project = fem.project
    holders = [(store, getattr(project, store)) for store in ("supports", "masses", "wet_surfaces", "connections", "imperfections", "refinements")]
    holders += [(f"{case.name}.{store}", getattr(case, store)) for case in project.load_cases.values()
                for store in ("point_loads", "pressures", "line_loads", "surface_tractions")]
    named = [(store, getattr(item, "id", None), str(item.ref), str(getattr(item, "region", None))) for store, items in holders for item in items]
    listed = {kind: fem.call("list_records", {"kind": kind, "limit": 200}) for kind in RECORDS}
    return json.dumps(project_to_dict(project), sort_keys=True), named, listed, fem.document.revision.document_hash


def pressure_file(folder):
    rows = [f"{x},{y},0,{1000 + 100 * x},{time}" for time in (0, 1) for x in (0, 1, 2) for y in (0, 1)]
    (folder / "p.csv").write_text("\n".join(["x,y,z,pressure,time", *rows]), encoding="utf-8")


def workshop():
    """A model with something for every command to act on."""

    return plate(2.0, 1.0) + [
        command("AddBeamSection", name="fb", profile="Flatbar", material="steel", flange_width=0.1, flange_thickness=0.01, offset_mode="automatic"),
        command("AssignBeam", edge_id="edge:1", section="fb"),
        command("AddPoint", x=0, y=0, z=2), command("AddPoint", x=2, y=0, z=2), command("AddLine", start="vertex:5", end="vertex:6"),
        command("AddPoint", x=1, y=1, z=2), command("AddPoint", x=1, y=0, z=0.5),
        command("AddSupport", ref="edge:4", constraints={"ux": 0, "uy": 0, "uz": 0}),
        command("AddConnection", refs=["edge:2"], kind="rigid", name="grip"), command("AddWetSurface", ref="face:1", name="bottom"),
        command("AddPressure", ref="face:1", value=5.0, case="old"), command("AddLoadSeries", name="hist", times=[0, 1]),
        command("AddRefinement", size=0.1, radius=0.5, center=[0, 0, 0]),
    ]


def attached():
    """Records of every kind on the plate, line and point that the samples split, move, copy or remove."""

    return [
        command("AddCoordinateSystem", "tilted", name="tilted", kind="cartesian", origin=[0, 0, 0], axis=[0, 1, 0], reference=[1, 0, 0]),
        command("AddWetSurface", "hull", ref="face:1", name="hull", fluid_side="negative_normal"),
        command("AddSupport", ref="face:1", constraints={"uz": 0}), command("AddSupport", ref="vertex:1", constraints={"ux": 0}, coordinate_system_id="$tilted.id"),
        command("AddMass", ref="face:1", value=3), command("AddMass", ref="edge:1", value=3),
        command("AddConnection", refs=["edge:1"], kind="rigid", name="line grip"), command("AddConnection", refs=["vertex:1", "vertex:2"], kind="distributing", name="point grip"),
        command("AddConnectionLoad", connection="grip", force=[1, 0, 0], moment=[0, 0, 1], case="old"),
        command("AddConnectionLoad", connection="line grip", force=[1, 0, 0], moment=[0, 0, 1], case="hist"),
        command("AddPointLoad", ref="vertex:1", force=[1, 2, 3], case="old", coordinate_system_id="$tilted.id"),
        command("AddLineLoad", ref="edge:1", force_per_length=[1, 0, 0], case="old"), command("AddSurfaceTraction", ref="face:1", traction=[1, 0, 0], case="hist"),
        command("AddWetPressure", value=1, case="hist", surfaces=["$hull.id"], name="sea"), command("SetAcceleration", vector=[0, 0, -9.81], case="old"),
        command("AddLoadCaseSeries", name="copies", times=[0, 1], template="old"),
        command("AddRefinement", size=0.1, radius=0.2, ref="face:1"), command("AddRefinement", size=0.1, radius=0.2, ref="edge:1"),
        command("AddCombination", name="both", factors={"hist_1": 1.2, "copies_0": 1}),
    ]


TABLE = {"path": "p.csv", "key": "time"}
CORNERS = [command("AddPoint", x=x, y=y, z=9) for x, y in ((0, 0), (2, 0), (3, 1), (1, 2), (0, 2), (1, 0), (3, 0), (3, 2), (2, 2))]
PANEL = [command("AddStiffenedPanel", length=2, width=1, longitudinal_spacing=0.5, origin=[0, 9, 0])]
#: One use of every offered command; a pair also gives the commands it needs before it.
SKETCH = {"points": [[0.3, 0.2], [0.6, 0.2], [0.6, 0.4], [0.3, 0.4]]}
PLANE_SKETCH = dict(definition=SKETCH, origin=[0, 0, 0], normal=[0, 0, 1], x_axis=[1, 0, 0])


def add_turbine(fem):
    from anyfem.model.wind_turbine import WindTurbineLoad

    load = WindTurbineLoad.create("Rotor", thrust_speeds=[0, 10, 20], thrust_values=[0, 1000, 1500],
                                  hub_body=[0, 0, 10], hub_node_id=5, wind_mode="steady", reference_mean_world=[10, 0, 0])
    fem.document.execute(command_types.AddWindTurbineLoad(load))
    return load.id


SIZE = command("SetMeshSizeProperty", name="Local", size=0.01)
SAMPLES = {
    "AddImperfection": dict(ref="face:1", amplitude=0.001, direction=[0, 0, 1], waves=[2, 1], axes=[0, 1]),
    "SetMeshSizeProperty": SIZE["arguments"],
    "AssignMeshSize": ([SIZE], dict(references=["edge:1", "face:1"])),
    "DeleteMeshSizeProperty": ([SIZE], {}),
    "AddConstructionPlane": dict(name="Deck", origin=[0, 0, 2]),
    "AddSketch": dict(support_face="face:1", definition=SKETCH),
    "AddPlaneSketch": PLANE_SKETCH,
    "CutPlateWithSketch": ([command("AddPlaneSketch", **PLANE_SKETCH)], dict(target_face="face:1")),
    "AddRegion": dict(name="Deck", references=["face:1"]),
    "EditGeometrySet": ([command("AddRegion", name="Deck", references=["face:1"])], dict(name="Side", references=["edge:2"])),
    "SetUnitProfile": dict(profile="SI-mm-N-MPa"),
    "DeleteWindTurbineLoad": {},
    "AddPoint": dict(x=9, y=9, z=9), "AddLine": dict(start="vertex:1", end="vertex:5"),
    "AddArc": dict(start="vertex:5", via="vertex:8", end="vertex:6"), "AddPolyline": dict(vertex_ids=["vertex:1", "vertex:5", "vertex:7"]),
    "AddPlate": dict(vertex_ids=["vertex:1", "vertex:2", "vertex:6", "vertex:5"]),
    "AddFace": ([command("AddPolyline", vertex_ids=["vertex:9", "vertex:10", "vertex:13"], close=True)] , dict(edge_ids=["edge:6", "edge:7", "edge:8"])),
    "Extrude": dict(edge_ids=["edge:5"], vector=[0, 1, 0]), "Revolve": dict(edge_ids=["edge:5"], axis_point=[0, 0, 3], axis_direction=[1, 0, 0], angle=1.0),
    "Loft": dict(first_edges=["edge:1"], second_edges=["edge:5"]), "SplitEdge": dict(edge_id="edge:1", fraction=0.5),
    "SplitFace": dict(face_id="face:1", axis=0, fraction=0.5), "StripFace": dict(face_id="face:1", axis=0, count=3, section="fb"),
    "SetFaceCorners": ([command("AddPlate", vertex_ids=[f"vertex:{item}" for item in range(9, 14)])], dict(face_id="face:2", corners=[0, 1, 2, 4])),
    "TriangleToQuads": ([command("AddPolyline", vertex_ids=["vertex:9", "vertex:10", "vertex:13"], close=True)], dict(edge_ids=["edge:6", "edge:7", "edge:8"])),
    "NeutralTrimHole": dict(face_id="face:1", centre=[1, 0.5, 0], radius=0.2), "PunchHole": dict(face_id="face:1", centre=[1, 0.5, 0], radius=0.2),
    "FragmentPlateOverlaps": ([command("AddPlate", vertex_ids=["vertex:9", "vertex:10", "vertex:17", "vertex:13"]),
                               command("AddPlate", vertex_ids=["vertex:14", "vertex:15", "vertex:16", "vertex:12"])], dict(face_ids=["face:2", "face:3"])),
    "MoveEntities": dict(references=["edge:5"], translation=[0, 1, 0]), "CopyEntities": dict(references=["face:1"], translation=[0, 0, 5]),
    "MirrorEntities": dict(references=["face:1"], plane_point=[0, 0, 5], plane_normal=[0, 0, 1]),
    "LinearPattern": dict(references=["face:1"], direction=[0, 0, -1], spacing=1, count=2),
    "CircularPattern": dict(references=["face:1"], axis_point=[0, -3, 0], axis_direction=[1, 0, 0], angle_step=1.0, count=2),
    "ReverseEntity": dict(reference="face:1"),
    "JoinSheet": ([command("Extrude", edge_ids=["edge:2"], vector=[1, 0, 0]), command("AssignPlate", face_id="face:2", section="deck")],
                  dict(references=["face:1", "face:2"])),
    "MovePoint": dict(vertex_id="vertex:5", x=0, y=0, z=3), "DeleteEntity": dict(ref="last"),
    "AddStiffenedPanel": dict(length=2, width=1, longitudinal_spacing=0.5, origin=[0, 9, 0], beam_section="fb", plate_section="deck"),
    "AddCylinder": dict(radius=1, height=2, origin=[20, 0, 0]), "AddCone": dict(radius_start=1, radius_end=0.5, height=2, origin=[30, 0, 0]),
    "SuppressFeature": ([], dict(feature_id="last", suppressed=True)), "RenameFeature": (PANEL, dict(feature_id="last", name="n")),
    "DeleteFeature": (PANEL, dict(feature_id="last")), "AddSteel": dict(name="s", grade="S355", thickness=0.01),
    "AddMaterial": dict(name="steel", elastic_modulus=1e11, poisson_ratio=0.3, density=1), "AddPlateSection": dict(name="deck", thickness=0.02, material="steel"),
    "AddBeamSection": dict(name="fb", profile="Flatbar", material="steel", flange_width=0.2, flange_thickness=0.01, offset_mode="automatic"),
    "AssignPlate": ([command("AddPlateSection", name="thick", thickness=0.02, material="steel")], dict(face_id=["face:1"], section="thick")),
    "AssignBeam": dict(edge_id=["edge:1", "edge:5"], section="fb"), "AddBeamMember": dict(edge_ids=["edge:5"], section="fb"),
    "AddCoordinateSystem": dict(name="c", kind="cartesian", origin=[0, 0, 0], axis=[0, 0, 1], reference=[1, 0, 0]),
    "AddSupport": dict(ref=["vertex:1", "edge:2"], constraints={"ux": 0}), "AddMass": dict(ref="face:1", value=10),
    "AddConnection": dict(refs=["vertex:1", "vertex:2"], kind="rigid"), "AddLoadCase": dict(name="new"),
    "AddPointLoad": dict(ref="vertex:1", force=[1, 0, 0], case="new"), "AddLineLoad": dict(ref="edge:1", force_per_length=[1, 0, 0], case="new"),
    "AddPressure": dict(ref=["face:1"], value=1, case="new"), "AddSurfaceTraction": dict(ref="face:1", traction=[1, 0, 0], case="new"),
    "SetAcceleration": dict(vector=[0, 0, -9.81], case="new"), "SetFollowerPressure": dict(follower=True, case="new"),
    "AddWetSurface": dict(ref="face:1"), "AddWetPressure": dict(value=1, case="new"), "AddWetPressureTable": dict(**TABLE, case="new"),
    "AddLoadCasesFromTable": dict(name="tab", **TABLE), "AddLoadSeries": dict(name="new", times=[0, 1]),
    "SetLoadSeriesTimes": dict(name="hist", times=[0, 1, 2]), "AddLoadCaseSeries": dict(name="new", times=[0, 1], template="old"),
    "AddConnectionLoad": dict(connection="grip", force=[1, 0, 0], moment=[0, 0, 0], case="new"), "AddCombination": dict(name="uls", factors={"old": 1.3}),
    "DeleteLoadCase": dict(name="old"), "DeleteAttribute": dict(item_id="last"), "AddRefinement": dict(size=0.1, radius=0.2, ref="face:1"),
    "ClearRefinements": {}, "SetElementOrder": dict(order="quadratic"),
}


def sample(fem, tmp_path, name, attachments=()):
    pressure_file(tmp_path)
    before, arguments = SAMPLES[name] if isinstance(SAMPLES[name], tuple) else ([], SAMPLES[name])
    if name == "DeleteEntity":  # only for geometry that no feature made
        fem.project.geometry.add_point(0, 0, 0)
        fem.call("run_commands", {"commands": [command("AddPoint", x=1, y=0, z=0)] + (attachments and [
            command("AddSupport", ref="vertex:1", constraints={"uz": 0}), command("AddMass", ref="vertex:1", value=3),
            command("AddConnection", refs=["vertex:1"], kind="rigid", name="grip"), command("AddRefinement", size=0.1, radius=0.2, ref="vertex:1"),
            command("AddConnectionLoad", connection="grip", force=[1, 0, 0], moment=[0, 0, 1], case="old"),
            command("AddPointLoad", ref="vertex:1", force=[1, 2, 3], case="old"), command("AddCombination", name="uls", factors={"old": 1})])})
        return command(name, ref="vertex:1")
    fem.call("run_commands", {"commands": workshop() + CORNERS + before + list(attachments)})
    arguments = dict(arguments)
    if name in ("AssignMeshSize", "DeleteMeshSizeProperty"):
        arguments["property_id"] = fem.call("list_records", {"kind": "mesh_size_properties"})["items"][0]["id"]
    if name == "EditGeometrySet":
        arguments["region_id"] = fem.call("list_records", {"kind": "geometry_sets"})["items"][0]["id"]
    if name == "CutPlateWithSketch":
        arguments["sketch_feature_id"] = max(item.feature_id for item in fem.project.geometry.features.records)
    if name == "DeleteWindTurbineLoad":
        arguments["load_id"] = add_turbine(fem)
    if arguments.get("feature_id") == "last":
        arguments["feature_id"] = max(item.feature_id for item in fem.project.geometry.features.records)
    if arguments.get("item_id") == "last":
        arguments["item_id"] = fem.project.load_cases["old"].pressures[0].id
    return command(name, **arguments)


def test_member_bow_uses_explicit_geometry_and_rejects_plate_parameters(fem):
    bow = dict(ref="edge:1", direction=[0, 1, 0], amplitude=0.002)
    fem.call("run_commands", {"commands": plate() + [command("AddImperfection", **bow)]})
    item, = fem.call("list_records", {"kind": "imperfections"})["items"]
    assert item["resolved_kind"] == "member_bow" and item["amplitude"] == 0.002
    before = whole_state(fem)
    for patch in ({"waves": [1, 2]}, {"amplitude": -1}, {"direction": [0, 0, 0]}, {"kind": "plate_mode"}):
        refused(fem, "run_commands", commands=[command("AddImperfection", **(bow | patch))])
        assert whole_state(fem) == before


def test_named_mesh_size_replacement_and_refusal(fem):
    fem.call("run_commands", {"commands": plate() + [
        dict(SIZE, name="fine"), command("AssignMeshSize", property_id="$fine.id", references=["$p"]),
        command("SetMeshSizeProperty", property_id="$fine.id", name="Updated", size=0.005),
    ]})
    item, = fem.call("list_records", {"kind": "refinements"})["items"]
    assert item["name"] == "Updated" and item["size"] == 0.005
    before = whole_state(fem)
    for step in (command("DeleteMeshSizeProperty", property_id=item["property_id"]),
                 command("AssignMeshSize", property_id=item["property_id"], references=["vertex:1"]),
                 command("SetMeshSizeProperty", property_id="missing", name="Missing", size=0.1)):
        refused(fem, "run_commands", commands=[step])
        assert whole_state(fem) == before


def test_manual_sets_and_display_units_in_one_batch(fem):
    steps = plate() + [
        command("AddRegion", "deck", name="Deck", references=[]),
        command("EditGeometrySet", region_id="$deck.id", references=["$p", "$a", "$p"]),
        command("SetUnitProfile", profile="SI-mm-N-MPa"),
    ]
    before = whole_state(fem)
    fem.call("run_commands", {"commands": steps, "dry_run": True})
    assert whole_state(fem) == before
    fem.call("run_commands", {"commands": steps})
    assert fem.call("summary", {})["unit_profile"] == "SI-mm-N-MPa"
    assert fem.call("summary", {})["bounds_m"]["max"][0] == 1
    item, = fem.call("list_records", {"kind": "geometry_sets"})["items"]
    assert item["references"] == ["face:1", "vertex:1"]
    fem.call("run_commands", {"commands": [command("EditGeometrySet", region_id=item["id"], references=[])]})
    assert fem.call("list_records", {"kind": "geometry_sets"})["items"][0]["references"] == []


def test_hidden_set_is_protected_and_batch_rolled_back(fem):
    fem.call("run_commands", {"commands": workshop()})
    hidden = next(region.id for region in fem.project.regions if region.hidden)
    before = whole_state(fem)
    refused(fem, "run_commands", commands=[command("AddConstructionPlane"), command("EditGeometrySet", region_id=hidden, name="Bad")])
    assert whole_state(fem) == before


def test_every_command_has_a_sample():
    assert set(SAMPLES) == set(COMMANDS)


@pytest.mark.parametrize("attachments", [[], attached()], ids=["bare", "attached"])
@pytest.mark.parametrize("name", COMMANDS)
def test_undo_and_redo_restore_the_project_exactly(fem, tmp_path, name, attachments):
    if name in ("SetLoadSeriesTimes", "DeleteLoadCase"):  # these would leave the combination on a missing case
        attachments = attachments[:-1]
    step = sample(fem, tmp_path, name, attachments)
    before = whole_state(fem)
    fem.call("run_commands", {"commands": [step]})
    after = whole_state(fem)
    assert after != before
    assert saved_state(fem) == saved_state(fem, reread=True), "what is saved, read and solved is what the command left"
    for _ in range(2):
        fem.call("undo", {})
        assert whole_state(fem) == before
        fem.call("redo", {})
        assert whole_state(fem) == after


@pytest.mark.parametrize("name", ["SplitEdge", "SplitFace", "StripFace", "PunchHole", "NeutralTrimHole", "MirrorEntities", "JoinSheet", "DeleteFeature", "SuppressFeature"])
def test_undo_of_an_unrelated_edit_changes_nothing_else(fem, tmp_path, name):
    fem.call("run_commands", {"commands": [sample(fem, tmp_path, name, attached())]})
    before = whole_state(fem)
    for _ in range(2):
        fem.call("run_commands", {"commands": [command("AddPoint", x=50, y=0, z=0)]})
        fem.call("undo", {})
        assert whole_state(fem) == before
    refused(fem, "run_commands", commands=[command("AddPoint", x=0, y=0, z=7), command("AssignPlate", face_id="face:1", section="missing")])
    assert whole_state(fem) == before


def test_a_split_wet_plate_stays_solved_after_an_unrelated_undo(fem):
    fem.call("run_commands", {"commands": cantilever() + [command("AddWetSurface", ref="face:1", name="hull"), command("AddWetPressure", value=10.0, case="tip")]})
    fem.call("run_commands", {"commands": [command("SplitFace", face_id="face:1", axis=0, fraction=0.5)]})
    assert str(fem.project.wet_surfaces[0].ref.id) in _ids(fem, "face")
    mesh(fem, 0.1)
    solve(fem, analysis="linear_static", load_case="tip")
    for _ in range(2):
        fem.call("run_commands", {"commands": [command("AddPoint", x=9, y=9, z=9)]})
        assert fem.call("result_summary", {})["current"] is False
        fem.call("undo", {})
        assert fem.call("result_summary", {})["current"] is True and fem.call("summary", {})["mesh"]["current"] is True


def _ids(fem, kind):
    return [item["ref"].partition(":")[2] for item in fem.call("list_entities", {"kind": kind})["items"]]


def test_a_file_saved_by_anyfem_with_old_references_is_not_changed_by_an_undo(fem, tmp_path):
    from anyfem.document import DocumentSession
    from anyfem.io import save_project

    fem.call("run_commands", {"commands": plate() + [command("AddWetSurface", ref="face:1", name="hull")]})
    window = DocumentSession(fem.project)
    window.execute(command_types.SplitFace(1, 0, 0.5))
    assert window.project.wet_surfaces[0].ref.id == 1
    save_project(window.project, tmp_path / "window.anyfem")
    fem.call("open_project", {"path": "window.anyfem", "discard_changes": True})
    before = whole_state(fem)
    fem.call("run_commands", {"commands": [command("AddPoint", x=9, y=9, z=9)]})
    assert fem.call("undo", {})["unsaved_changes"] is False and whole_state(fem) == before


BROKEN = {
    "shorter series": (command("SetLoadSeriesTimes", name="hist", times=[0]), ["combination 'both'", "'hist_1'"]),
    "renumbered series": (command("SetLoadSeriesTimes", name="hist", times=list(range(11))), ["combination 'both'", "'hist_1'"]),
    "deleted series": (command("DeleteLoadCase", name="hist"), ["combination 'both'", "'hist_1'"]),
    "deleted wet surface": (command("DeleteAttribute", item_id="hull"), ["wet pressure 'sea'", "wet surface"]),
    "unknown wet surface": (command("AddWetPressure", value=1, case="new", surfaces=["nowhere"], name="spray"), ["wet pressure 'spray'", "'nowhere'"]),
    "load on a missing plate": (command("AddPressure", ref="face:99", value=1, case="new"), ["pressure in load case 'new'", "face:99"]),
    "unknown system of a support": (command("AddSupport", ref="vertex:2", constraints={"ux": 0}, coordinate_system_id="nowhere", name="leg"), ["support 'leg'", "'nowhere'"]),
    "unknown system of a load": (command("AddPointLoad", ref="vertex:2", force=[1, 0, 0], case="new", coordinate_system_id="nowhere"), ["load case 'new'", "'nowhere'"]),
}


@pytest.mark.parametrize("name", BROKEN)
def test_a_batch_that_leaves_a_broken_reference_is_refused(fem, name):
    step, words = BROKEN[name]
    fem.call("run_commands", {"commands": workshop() + attached()})
    fem.call("run_commands", {"commands": [command("AddPoint", x=9, y=9, z=9)]})
    if step["arguments"].get("item_id") == "hull":
        step = command("DeleteAttribute", item_id=next(item.id for item in fem.project.wet_surfaces if item.name == "hull"))
    before, revision = whole_state(fem), fem.document.revision
    error = refused(fem, "run_commands", commands=[command("AddPoint", x=0, y=0, z=7), step])
    assert error.code == "BROKEN_REFERENCE" and error.details["model_changed"] is False
    assert all(word in str(error) for word in words), str(error)
    assert whole_state(fem) == before and fem.document.revision == revision
    assert refused(fem, "run_commands", commands=[step], dry_run=True).code == "BROKEN_REFERENCE"
    fem.call("undo", {})
    fem.call("redo", {})
    assert whole_state(fem) == before


def opened(fem, root, change):
    """The workshop with something set that has no command, saved as ANYfem's window would and opened."""

    from anyfem.io.project_file import load_project, save_project

    fem.call("run_commands", {"commands": workshop() + attached()})
    fem.call("save_project", {"path": "made.anyfem"})
    project = load_project(root / "made.anyfem")
    change(project)
    save_project(project, root / "window.anyfem")
    fem.call("open_project", {"path": "window.anyfem", "discard_changes": True})


def analysis(**given):
    from anyfem.model.records import AnalysisDefinition

    def add(project):
        made = AnalysisDefinition(name="storm", **given)
        project.analyses[made.id] = made
    return add


@pytest.mark.parametrize("given, step", [
    ({"target_kind": "load_case", "target_id": "hist_1"}, command("SetLoadSeriesTimes", name="hist", times=[0])),
    ({"target_kind": "load_cases", "target_id": "batch", "settings": {"load_cases": ["old", "new"]}}, command("DeleteLoadCase", name="new")),
])
@pytest.mark.parametrize("by_id", [False, True])
def test_a_saved_analysis_keeps_its_load_cases(fem, tmp_path, given, step, by_id):
    def change(project):
        project.combinations.clear()
        project.load_case("new")
        made = json.loads(json.dumps(given))
        if by_id:
            named = lambda name: project.load_cases[name].id  # noqa: E731
            if "settings" in made:
                made["settings"]["load_cases"] = [named(name) for name in made["settings"]["load_cases"]]
            else:
                made["target_id"] = named(made["target_id"])
        analysis(**made)(project)

    opened(fem, tmp_path, change)
    before = whole_state(fem)
    fem.call("run_commands", {"commands": [command("AddPoint", x=9, y=9, z=9)]})  # an unrelated edit is accepted
    fem.call("undo", {})
    error = refused(fem, "run_commands", commands=[step])
    assert error.code == "BROKEN_REFERENCE" and "analysis 'storm'" in str(error) and "ANYfem's window" in str(error)
    assert whole_state(fem) == before


def test_a_batch_of_all_load_cases_and_a_modal_analysis_name_none(fem, tmp_path):
    def change(project):
        project.combinations.clear()
        analysis(target_kind="load_cases", target_id="batch")(project)
        analysis(target_kind="none", target_id="", type="modal")(project)

    opened(fem, tmp_path, change)
    fem.call("run_commands", {"commands": [command("SetLoadSeriesTimes", name="hist", times=[0])]})


def unnamed(project):
    project.load_case("old").add_wet_pressure(value=10, name="", surfaces=[item.id for item in project.wet_surfaces if item.name == "hull"])
    project.load_case("old").add_connection_load(project.connections[0].id, force=(1, 0, 0), name="")


def test_loads_without_a_name_do_not_block_edits(fem, tmp_path):
    opened(fem, tmp_path, unnamed)
    fem.call("run_commands", {"commands": [command("AddPoint", x=9, y=9, z=9)]})
    hull = next(item.id for item in fem.project.wet_surfaces if item.name == "hull")
    nameless = next(item for item in fem.project.load_cases["old"].wet_pressures if not item.name)
    assert nameless.surfaces == (hull,)
    error = refused(fem, "run_commands", commands=[command("DeleteAttribute", item_id=hull)])
    assert error.code == "BROKEN_REFERENCE" and f"wet pressure '{nameless.id}'" in str(error)
    sea = next(item.id for item in fem.project.load_cases["hist"].wet_pressures)
    fem.call("run_commands", {"commands": [command("DeleteAttribute", item_id=item) for item in (nameless.id, sea, hull)]})


def named_nowhere(project):
    """Every field of a record that names another record."""

    old = project.load_cases["old"]
    return {
        "coordinate system of gravity": lambda: setattr(old, "gravity_coordinate_system_id", "nowhere"),
        "load series": lambda: setattr(project.load_cases["hist_1"], "parent", "nowhere"),
        "material": lambda: object.__setattr__(project.plate_sections["deck"], "material", "nowhere"),
        "material of a beam": lambda: object.__setattr__(project.beam_sections["fb"], "material", "nowhere"),
        "section": lambda: project.face_sections.update({1: "nowhere"}),
        "section of a beam": lambda: project.edge_sections.update({1: "nowhere"}),
        "section of an assignment": lambda: object.__setattr__(next(iter(project.section_assignments.values())), "section_id", "nowhere"),
        "load case": lambda: analysis(target_id="nowhere")(project),
        "combination": lambda: analysis(target_kind="combination", target_id="nowhere")(project),
        "output request": lambda: analysis(target_id="old", output_request_ids=("nowhere",))(project),
    }


@pytest.mark.parametrize("what", named_nowhere(type("Any", (), {"load_cases": {"old": None}})))
def test_every_field_that_names_a_record_is_checked(fem, what):
    from anyfem.automation.session import _broken_references

    fem.call("run_commands", {"commands": workshop() + attached()})
    assert _broken_references(fem.project) == []
    named_nowhere(fem.project)[what]()
    found = _broken_references(fem.project)
    assert found and all("nowhere" in text for text in found) and what.split(" of ")[0] in found[0], found


def test_a_hole_is_the_same_after_undo_and_redo(fem):
    fem.call("run_commands", {"commands": plate(2.0, 1.0)})
    hole = command("PunchHole", face_id="face:1", centre=[1, 0.5, 0], radius=0.2)
    fem.call("run_commands", {"commands": [hole]})

    def said():
        return [(item.feature_id, item.state, item.diagnostic, dict(item.outputs)["boundary/0"] if item.kind.endswith("hole") else None)
                for item in fem.project.geometry.features.records]

    made = said()
    assert {item[1] for item in made} == {"ok"}
    fem.call("undo", {})
    fem.call("redo", {})
    assert said() == made
    fem.call("run_commands", {"commands": [command("AddPoint", x=9, y=9, z=9)]})
    fem.call("undo", {})
    assert said() == made
    # The feature can still be run.
    fem.call("run_commands", {"commands": [command("PunchHole", face_id="face:2", centre=[0.2, 0.5, 0], radius=0.05)]})


def test_an_acceleration_may_name_the_global_system_only(fem):
    ask = {"vector": [0, 0, -9.81], "case": "sea"}
    fem.call("run_commands", {"commands": [command("SetAcceleration", coordinate_system_id="global", **ask)]})
    assert fem.project.load_cases["sea"].gravity_coordinate_system_id == "global"
    fem.call("run_commands", {"commands": [command("AddCoordinateSystem", "t", name="t", kind="cartesian", origin=[0, 0, 0], axis=[0, 1, 0], reference=[1, 0, 0])]})
    system = next(key for key in fem.project.coordinate_systems if key != "global")
    error = refused(fem, "run_commands", commands=[command("SetAcceleration", coordinate_system_id=system, **ask)])
    assert "global" in str(error)


def test_a_batch_may_mend_the_reference_it_breaks(fem):
    fem.call("run_commands", {"commands": workshop() + attached()})
    before = whole_state(fem)
    fem.call("run_commands", {"commands": [command("SetLoadSeriesTimes", name="hist", times=[0]), command("AddCombination", name="both", factors={"hist_0": 1})]})
    fem.call("run_commands", {"commands": [command("AddPoint", x=9, y=9, z=9)]})
    after = whole_state(fem)
    fem.call("undo", {})
    fem.call("undo", {})
    assert whole_state(fem) == before
    fem.call("redo", {})
    fem.call("redo", {})
    assert whole_state(fem) == after


def test_a_reference_that_was_broken_in_the_opened_file_does_not_stop_other_edits(fem):
    fem.call("run_commands", {"commands": workshop() + attached()})
    fem.project.wet_surfaces.clear()
    fem.call("run_commands", {"commands": [command("AddPoint", x=9, y=9, z=9)]})
    assert "wet surface" in fem.call("check_model", {"analysis": "modal"})["problems"]


def test_an_edit_that_cannot_be_saved_is_refused(fem):
    fem.call("run_commands", {"commands": plate()})
    before = whole_state(fem)
    error = refused(fem, "run_commands", commands=[command("DeleteEntity", ref="face:1")])
    assert error.code == "COMMAND_REFUSED" and "face1" in str(error) and error.details["model_changed"] is False
    assert whole_state(fem) == before


def test_a_new_definition_of_a_section_keeps_its_plates_and_beams(fem):
    fem.call("run_commands", {"commands": workshop()})
    ids = fem.project.plate_sections["deck"].id, fem.project.beam_sections["fb"].id
    fem.call("run_commands", {"commands": [
        command("AddPlateSection", name="deck", thickness=0.02, material="steel"),
        command("AddBeamSection", name="fb", profile="Flatbar", material="steel", flange_width=0.2, flange_thickness=0.01, offset_mode="automatic"),
        command("CopyEntities", references=["face:1"], translation=[0, 0, 5])]})
    assert (fem.project.plate_sections["deck"].id, fem.project.beam_sections["fb"].id) == ids
    assert fem.project.plate_sections["deck"].thickness == 0.02 and fem.project.face_sections[1] == "deck" and fem.project.edge_sections[1] == "fb"
    assert saved_state(fem) == saved_state(fem, reread=True)


@pytest.mark.parametrize("name", ["AddPointLoad", "AddLineLoad", "AddSurfaceTraction", "AddConnectionLoad", "AddRefinement", "AddPressure", "AssignBeam", "Extrude"])
def test_undo_works_after_a_refused_batch(fem, tmp_path, name):
    step = sample(fem, tmp_path, name)
    before = saved_state(fem)
    fem.call("run_commands", {"commands": [step]})
    after = saved_state(fem)
    refused(fem, "run_commands", commands=[command("AddPoint", x=0, y=0, z=7), command("AssignPlate", face_id="face:1", section="missing")])
    assert saved_state(fem) == after
    assert fem.call("undo", {})["undone"] is True and saved_state(fem) == before


def test_undo_of_a_first_load_leaves_no_unsaved_change(fem):
    fem.call("run_commands", {"commands": cantilever()})
    fem.call("save_project", {"path": "beam.anyfem"})
    fem.call("run_commands", {"commands": [command("SetAcceleration", case="sea", vector=[0, 0, -9.81])]})
    assert fem.call("undo", {})["unsaved_changes"] is False and list(fem.project.load_cases) == ["tip"]


@pytest.mark.parametrize("name", [name for name, spec in COMMANDS.items() if {"case", "template"} & {key.rstrip("?") for key in spec.fields}])
def test_a_derived_step_of_a_load_series_is_not_edited(fem, tmp_path, name):
    step = sample(fem, tmp_path, name)
    before = saved_state(fem)
    key = "case" if "case" in step["arguments"] else "template"
    step["arguments"][key] = "hist_0"
    error = refused(fem, "run_commands", commands=[step])
    assert error.path == f"commands[0].{key}" and "load series 'hist'" in str(error) and saved_state(fem) == before


def test_records_can_be_used_by_later_commands(fem):
    made = fem.call("run_commands", {"commands": cantilever() + [
        command("AddLoadCase", "case", name="sea"), command("SetAcceleration", case="$case.name", vector=[0, 0, -9.81]),
        command("AddSupport", "held", ref=["vertex:2", "vertex:3"], constraints={"uz": 0}), command("DeleteAttribute", item_id="$held.1.id"),
        command("AddStiffenedPanel", "panel", length=2, width=1, longitudinal_spacing=0.5, origin=[0, 9, 0]),
        command("RenameFeature", feature_id="$panel.feature_id", name="side")]})
    assert list(made["results"][-2]) == ["feature_id"] and fem.project.load_cases["sea"].gravity is not None
    assert [str(item.ref.id) for item in fem.project.supports] == ["4", "2"]
    error = refused(fem, "run_commands", commands=[command("AddLoadCase", "case", name="x"), command("SetAcceleration", case="$case.nme", vector=[0, 0, 1])])
    assert "no 'nme' in" in str(error) and "'name': 'x'" in str(error)


@pytest.mark.parametrize("name, arguments, text", [
    ("AddLoadCaseSeries", dict(name="s", times=[0, 1]), "missing ['template']"),
    ("AddLoadSeries", dict(name="s", times=[0, 1], duration=11, step=2), "not both"),
    ("AddLoadSeries", dict(name="s", times=[0, 1], start=5), "not both"),
    ("AddLoadSeries", dict(name="s", duration=2), "both duration and step"),
    ("SetLoadSeriesTimes", dict(name="hist"), "both duration and step"),
    ("SetLoadSeriesTimes", dict(name="hist", times=[0, 2], step=1), "not both"),
    ("AddBeamSection", dict(name="b", profile="Flatbar", material="steel", flange_width=0.1, flange_thickness=0.01, offset_mode="automatic", eccentricity=0.1), "manual"),
    ("AddBeamSection", dict(name="b", profile="Flatbar", material="steel", flange_width=0.1, flange_thickness=0.01, offset_mode="manual"), "manual"),
    ("AddBeamSection", dict(name="b", profile="Flatbar", material="steel", flange_width=0.1, flange_thickness=0.01, web_height=0.2, offset_mode="automatic"), "web_height"),
    ("AddConnection", dict(refs=["edge:2"], kind="rigid", weighting="uniform"), "distributing"),
    ("AddWetPressureTable", dict(**TABLE, case="new", neighbours=7), "idw"),
])
def test_arguments_that_would_be_ignored_are_refused(fem, tmp_path, name, arguments, text):
    pressure_file(tmp_path)
    fem.call("run_commands", {"commands": workshop()})
    error = refused(fem, "run_commands", commands=[command(name, **arguments)])
    assert error.code == "BAD_ARGUMENTS" and text in str(error)


def size(reply):
    return len(json.dumps(reply, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def test_the_reply_of_a_large_batch_is_bounded(fem):
    long = [command("AddLoadCase", name=f"{index:03d}" + "ø" * 300) for index in range(230)]
    made = fem.call("run_commands", {"commands": long})
    assert size(made) < 60_000 and len(fem.project.load_cases) == 230
    names = [case.id for case in fem.project.load_cases.values()]
    assert made.get("results_total", 230) == 230 and made["results"][0]["id"] == names[0]
    assert made.get("results_last", made["results"])[-1]["id"] == names[-1]
    assert size(fem.call("summary", {})) < 60_000 and fem.call("summary", {})["load_cases_total"] == 230


@pytest.mark.parametrize("results", [
    [[f"vertex:{item}" for item in range(5000)] for _ in range(500)],
    [{"id": "x" * 36, "name": "ø" * 50_000} for _ in range(500)],
    [[{"id": "x" * 36, "name": "ø" * 5000} for _ in range(100)] for _ in range(500)],
    [[["face:1"] * 900, ["edge:1"] * 900] for _ in range(500)],
], ids=["entities", "names", "records", "nested"])
def test_every_kind_of_long_result_is_bounded(results):
    from anyfem.automation.session import _bounded_results

    made = _bounded_results(results)
    assert size(made) < 45_000 and made["results"] and made["results_last"] and made["results_total"] == 500
    few = _bounded_results(results[:1])
    assert size(few) < 45_000 and len(few["results"]) == 1
    assert _bounded_results([["vertex:1"] * 100]) == {"results": [["vertex:1"] * 100]}


@pytest.mark.parametrize("kind", RECORDS)
def test_every_kind_of_record_can_be_listed(fem, kind):
    if kind == "wind_turbine_loads":
        add_turbine(fem)
    fem.call("run_commands", {"commands": workshop() + PANEL + [
        command("AddMass", ref="face:1", value=3), command("AddCombination", name="uls", factors={"old": 1}),
        command("AddCoordinateSystem", name="c", kind="cartesian", origin=[0, 0, 0], axis=[0, 0, 1], reference=[1, 0, 0])]})
    if kind == "imperfections":
        fem.call("run_commands", {"commands": [command("AddImperfection", **SAMPLES["AddImperfection"])]})
    if kind == "mesh_size_properties":
        fem.call("run_commands", {"commands": [SIZE]})
    if kind == "geometry_sets":
        fem.call("run_commands", {"commands": [command("AddRegion", name="Deck", references=["face:1"])]})
    made = fem.call("list_records", {"kind": kind, "limit": 1})
    assert made["total"] > 0 and made["items"][0]


# -- mesh, solve and results --------------------------------------------
def run_cantilever(fem):
    fem.call("run_commands", {"commands": cantilever()})
    return mesh(fem, 0.1)


def mesh(fem, size):
    made = fem.call("mesh", {"target_size": size, "wait_s": 20})
    while made["status"] == "running":
        made = fem.call("job", {"wait_s": 20})
    assert made["status"] == "completed", made
    return made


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
    assert fem.call("result_extremes", {"field": "ry", "reduction": "max_abs"})["unit"] == "rad"
    assert fem.call("summary", {})["mesh"]["quality"]["min_angle_deg"] == pytest.approx(90)
    assert stress["unit"] == "Pa" and stress["max"]["on"] == "face:1"
    at = fem.call("result_at", {"refs": ["vertex:1", "vertex:2"]})
    assert at["items"][0]["displacement"]["uz"] == pytest.approx(0, abs=1e-12)
    assert at["items"][1]["displacement"]["uz"] == pytest.approx(lowest["min"]["value"], rel=0.05)


def test_modal_shapes_and_a_model_change_makes_results_old(fem):
    run_cantilever(fem)
    job = solve(fem, analysis="modal", num_modes=3)
    made = fem.call("result_summary", {"limit": 2})
    assert fem.call("result_at", {"refs": ["vertex:2"], "shape": 1})["shape"]["unit"] == "Hz"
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


@pytest.mark.parametrize("approved", [True, False])
def test_python_pressure_code_is_never_run(fem, tmp_path, monkeypatch, approved):
    """Also not when the user approved it in ANYfem, nor for another case of the project."""

    from anyloads import trust_code

    monkeypatch.setenv("ANYLOADS_TRUSTED_CODE_FILE", str(tmp_path / "trusted.json"))
    ran = tmp_path / "ran.txt"
    code = f"open({str(ran)!r}, 'a').write('x')\ndef pressure(x, y, z):\n    return 1000.0\n"
    fem.call("run_commands", {"commands": cantilever() + [
        command("AddWetSurface", ref="face:1"), command("AddLoadSeries", name="wave", times=[0, 1]),
        command("AddWetPressure", case="wave", value=1.0, name="slam")]})
    fem.call("save_project", {"path": "coded.anyfem"})
    data = json.loads((tmp_path / "coded.anyfem").read_text(encoding="utf-8"))
    load = next(case for case in data["load_cases"] if case["name"] == "wave")["wet_pressures"][0]
    del load["value"]
    load["code"] = code
    (tmp_path / "coded.anyfem").write_text(json.dumps(data), encoding="utf-8")
    if approved:
        trust_code(code)
    fem.call("open_project", {"path": "coded.anyfem"})
    mesh(fem, 0.2)
    for arguments in ({"analysis": "linear_static", "load_case": "wave_0"}, {"analysis": "linear_static", "load_case": "tip"},
                      {"analysis": "modal", "num_modes": 1}):
        error = refused(fem, "solve", **arguments)
        assert error.code == "PYTHON_PRESSURE_CODE" and "'slam' in case 'wave'" in str(error)
    made = fem.call("check_model", {"analysis": "linear_static"})
    assert made["complete"] is False and "'slam'" in made["problems"]
    assert not ran.exists()


def test_a_pressure_table_outside_the_folders_is_not_read(tmp_path):
    closed = set()
    fem = limited_session(tmp_path, closed)
    try:
        pressure_file(tmp_path)
        fem.call("run_commands", {"commands": cantilever() + [
            command("AddWetSurface", ref="face:1"), command("AddWetPressureTable", path="p.csv", key="time", case="sea", name="mapped")]})
        mesh(fem, 0.2)
        closed.add("p.csv")
        error = refused(fem, "solve", analysis="linear_static", load_case="sea")
        assert error.code == "OUTSIDE_ROOT" and "'mapped' in case 'sea'" in str(error)
        assert "outside" in fem.call("check_model", {"analysis": "linear_static"})["problems"]
    finally:
        fem.close()


def test_every_change_makes_results_old_and_undo_brings_them_back(fem):
    run_cantilever(fem)
    job = solve(fem, analysis="linear_static", load_case="tip")["job_id"]
    changes = [
        (command("AddLineLoad", ref="edge:2", force_per_length=[0, 0, -500.0], case="tip"), True),
        (command("SetAcceleration", case="tip", vector=[0, 0, -9.81]), True),
        (command("SetFollowerPressure", case="tip", follower=True), True),
        (command("AddLoadCase", name="other"), True),
        (command("AddCombination", name="uls", factors={"tip": 1.5}), True),
        (command("AddSupport", ref="vertex:2", constraints={"uz": 0}), False),
        (command("AddMass", ref="vertex:2", value=10.0), False),
        (command("AddRefinement", size=0.05, radius=0.1, ref="vertex:1"), False),
        (command("SetElementOrder", order="quadratic"), False),
    ]
    for change, mesh_kept in changes:
        assert fem.call("result_summary", {})["current"] is True
        fem.call("run_commands", {"commands": [change]})
        state = fem.call("summary", {})
        assert fem.call("result_summary", {})["current"] is False, change
        assert next(item for item in state["jobs"] if item["job_id"] == job)["current"] is False
        assert state["mesh"]["current"] is mesh_kept, change
        fem.call("undo", {})


def test_a_new_mesh_makes_results_old(fem):
    run_cantilever(fem)
    solve(fem, analysis="linear_static", load_case="tip")
    mesh(fem, 0.1)
    assert fem.call("result_summary", {})["current"] is True, "the same mesh again"
    mesh(fem, 0.2)
    assert fem.call("result_summary", {})["current"] is False


def test_meshing_does_not_change_the_project(fem):
    fem.call("run_commands", {"commands": cantilever()})
    before = fem.call("summary", {})["revision"], saved_state(fem)
    first = fem.call("mesh", {"target_size": 0.4, "wait_s": 0})
    fem.call("cancel_job", {"job_id": first["job_id"]})
    mesh(fem, 0.2)
    assert (fem.call("summary", {})["revision"], saved_state(fem)) == before and fem.project.target_size is None


def test_a_solve_that_stops_early_is_partial_and_ends_the_job(fem, tmp_path):
    fem.call("run_commands", {"commands": cantilever()})
    mesh(fem, 0.2)
    made = fem.call("solve", {"analysis": "nonlinear_static", "load_case": "tip", "num_steps": 20, "max_load_factor": 5000.0, "wait_s": 20})
    while made["status"] == "running" and made["seconds"] < 100:
        made = fem.call("job", {"wait_s": 20})
    assert made["status"] == "partial" and 0 < made["reached_load_factor"] < 5000 and "stopped" in made["note"]
    for reply in (fem.call("result_summary", {}), fem.call("result_at", {"refs": ["vertex:2"]}),
                  fem.call("result_extremes", {"field": "uz", "reduction": "max_abs"}), fem.call("save_report", {"path": "partial.md"})):
        assert reply["partial"] is True and reply["reached_load_factor"] == made["reached_load_factor"]
    mesh(fem, 0.2)


def test_every_event_kind_of_the_managers_is_known():
    import anyfem.jobs
    import anyfem.mesh_jobs
    from anyfem.automation.session import _FINAL

    found = set()
    for module in (anyfem.jobs, anyfem.mesh_jobs):
        for call in re.findall(r"\bJobEvent\((.*?)\)|MeshJobEvent\((.*?)\)", inspect.getsource(module).replace("\n", " ")):
            found |= {word for word in re.findall(r'"([a-z]+)"', "".join(call).split(", ", 1)[-1]) if word != "cancelled before start"}
    assert {"queued", "started", "progress", "heartbeat", *_FINAL} <= found
    ongoing = {"queued", "started", "progress", "heartbeat", "status", "cancelling", "running"}
    assert found - ongoing == set(_FINAL)


def test_old_results_and_meshes_are_released(fem):
    from anyfem.automation.session import _KEPT_SOLUTIONS

    fem.call("run_commands", {"commands": cantilever()})
    mesh(fem, 0.4)
    old = mesh(fem, 0.2)["job_id"]
    first = solve(fem, analysis="linear_static", load_case="tip")["job_id"]
    for _ in range(_KEPT_SOLUTIONS):
        solve(fem, analysis="linear_static", load_case="tip")
    assert "are kept" in str(refused(fem, "result_summary", job_id=first))
    manager = fem._solving
    assert not manager._requests and not manager._results and not manager._logs
    mesh(fem, 0.4)
    assert [job.outcome is not None for job in fem._jobs.values() if job.kind == "mesh"] == [False, False, True]
    assert fem.call("job", {"job_id": old})["mesh"]["elements"] == 10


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
class Outside(ValueError):
    code = "OUTSIDE_ROOT"


def limited_session(folder, closed):
    """The host's rules, with some file names lying outside the folders, as a link would."""

    def resolve(path):
        made = folder / path
        if closed & {part.name for part in (made, *made.parents)}:
            raise Outside("the path is outside the folders this server may use")
        return made

    def resolve_read(path):
        made = resolve(path)
        if not made.is_file():
            raise FileNotFoundError(path)
        return made

    return FemSession({"resolve_read": resolve_read, "resolve_write": lambda path, overwrite=False: resolve(path)}, executor="thread")


@pytest.mark.parametrize("name, reads", [("beam.anyfem.bak", False), ("beam.anyfem.lock", False), ("beam.anyfem-data", True), ("prepared-source.npz", True)])
def test_files_beside_the_project_stay_inside_the_folders(tmp_path, name, reads):
    closed = set()
    fem = limited_session(tmp_path, closed)
    try:
        fem.call("run_commands", {"commands": plate()})
        fem.call("save_project", {"path": "beam.anyfem"})
        before = {path.name: path.read_bytes() for path in tmp_path.iterdir() if path.is_file()}
        closed.add(name)
        if reads:
            assert refused(fem, "open_project", path="beam.anyfem").code == "OUTSIDE_ROOT"
        if name != "prepared-source.npz":
            error = refused(fem, "save_project", path="beam.anyfem", overwrite=True)
            assert error.code == "OUTSIDE_ROOT" and "belongs to the project" in str(error)
        assert {path.name: path.read_bytes() for path in tmp_path.iterdir() if path.is_file()} == before
        assert fem.project.geometry.faces
    finally:
        fem.close()


@pytest.mark.parametrize("closed_name", ["backing.anyfem.lock", "backing.anyfem.bak", "backing.anyfem", "backing.anyfem-data"])
def test_the_files_beside_the_real_target_of_an_alias_are_checked(tmp_path, closed_name):
    """ANYfem adds the ending to a real file name that has none, as behind a link."""

    closed = {closed_name}
    fem = limited_session(tmp_path, closed)
    resolve = fem._write
    fem._write = lambda path, overwrite=False: resolve("backing" if path == "alias.anyfem" else path, overwrite)
    try:
        fem.call("run_commands", {"commands": plate()})
        with pytest.raises(ValueError) as caught:
            fem.call("save_project", {"path": "alias.anyfem"})
        assert caught.value.code == "OUTSIDE_ROOT" and not list(tmp_path.iterdir())
        closed.clear()
        assert fem.call("save_project", {"path": "alias.anyfem"})["saved"].endswith("backing.anyfem")
        assert [path.name for path in tmp_path.iterdir()] == ["backing.anyfem"]
    finally:
        fem.close()


def test_an_alias_does_not_overwrite_a_file_unasked(fem, tmp_path):
    fem.call("run_commands", {"commands": plate()})
    (tmp_path / "backing.anyfem").write_text("keep", encoding="utf-8")
    resolve = fem._write
    fem._write = lambda path, overwrite=False: resolve("backing" if path == "alias.anyfem" else path, overwrite)
    with pytest.raises(FileExistsError):
        fem.call("save_project", {"path": "alias.anyfem"})
    assert (tmp_path / "backing.anyfem").read_text(encoding="utf-8") == "keep"


def test_the_data_folder_of_the_opened_file_is_checked_when_saving_elsewhere(tmp_path):
    closed = set()
    fem = limited_session(tmp_path, closed)
    try:
        fem.call("run_commands", {"commands": plate()})
        fem.call("save_project", {"path": "beam.anyfem"})
        closed.add("beam.anyfem-data")
        assert refused(fem, "save_project", path="copy.anyfem").code == "OUTSIDE_ROOT" and not (tmp_path / "copy.anyfem").exists()
    finally:
        fem.close()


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
