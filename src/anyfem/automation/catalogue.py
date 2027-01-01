"""The ANYfem commands a language model may use, as plain data.

A field is ``(type, text)``.  A name ending in ``?`` is optional; its default
comes from the command itself and is shown by ``describe_commands``.  Entities
are always written ``"vertex:5"``, ``"edge:3"`` or ``"face:1"``, so that an ID
of the wrong kind is refused.  A type starting with ``each:`` also takes a list
and then makes one command per entity.
"""

from __future__ import annotations

from typing import Any, Mapping, NamedTuple


class Spec(NamedTuple):
    summary: str
    returns: str
    fields: Mapping[str, tuple[str, str]]
    #: Constructor arguments deliberately not offered.
    omitted: tuple[str, ...] = ()


_CASE = ("string", "load case; created when it does not exist")
_NAME = ("string", "name")
_SYSTEM = ("string", "coordinate system ID")
_DIRECTION = "direction [x,y,z]"
_POINT = "point [x,y,z], m"
_GENERATOR = {
    "name?": _NAME,
    "beam_section?": ("string", "section for the stiffener lines"),
    "plate_section?": ("string", "section for the plates"),
}
_GENERATOR_OMITTED = ("plate_thickness", "material", "mesh_size")
_TABLE = {
    "path": ("path", "CSV or Excel file with x, y, z and pressure (Pa)"),
    "key?": ("string", "case identifier in the file"),
    "sheet?": ("string", "Excel sheet"),
    "length_scale?": ("number", "metres per length unit of the file"),
    "method?": ("string", "nearest or idw (inverse distance)"),
    "neighbours?": ("integer", "points used; only for method idw"),
    "max_distance?": ("number", "refuse points farther away than this, m"),
    "interpolate_time?": ("boolean", "interpolate between times in the file"),
    "scale?": ("number", "factor on the pressure"),
    "surfaces?": ("strings", "IDs of wet surfaces, e.g. $hull.id; all when left out"),
}
_TIMES = {
    "duration?": ("number", "s; a whole number of steps. Give duration and step, or times"),
    "step?": ("number", "s"),
    "start?": ("number", "s; only with duration and step"),
    "times?": ("numbers", "explicit times, s, instead of duration and step"),
}

_SKETCH = ("sketch", "points: ordered [[x,y], ...] in local metres, closed: optional boolean (default true), "
           "extrusion: optional distance in m (default 0). Do not repeat the start point.")

COMMANDS: dict[str, Spec] = {
    "AddConstructionPlane": Spec("Save a Cartesian sketch plane", "record", {
        "name?": _NAME, "origin?": ("vec3", _POINT), "normal?": ("vec3", "plane normal"), "x_direction?": ("vec3", "local X direction")}),
    "AddSketch": Spec("Draw a polyline on a plate", "feature", {
        "support_face": ("ref", "supporting face:N"), "definition": _SKETCH, "name?": _NAME}, ("references",)),
    "AddPlaneSketch": Spec("Draw a polyline in a local plane", "feature", {
        "definition": _SKETCH, "origin": ("vec3", _POINT), "normal": ("vec3", "plane normal"),
        "x_axis": ("vec3", "local X direction"), "name?": _NAME}, ("references",)),
    "CutPlateWithSketch": Spec("Cut a plate with closed sketch contours", "feature", {
        "target_face": ("ref", "plate face:N"), "sketch_feature_id": ("integer", "source sketch feature ID"),
        "wire_ids?": ("strings", "contour IDs, defaults to all closed contours"), "name?": _NAME}),
    "AddRegion": Spec("Create a named manual geometry set", "record", {
        "name": _NAME, "references": ("members", "geometry members, [] for an empty set")}),
    "EditGeometrySet": Spec("Rename or replace members of a manual geometry set", "record", {
        "region_id": ("string", "ID from list_records geometry_sets"), "name?": _NAME,
        "references?": ("members", "replacement members, [] to clear")}),
    "SetUnitProfile": Spec("Set GUI display and entry units. All MCP values stay SI", "record", {
        "profile": ("unit_profile", "SI-m-N-Pa, SI-mm-N-MPa or SI-m-kN-kPa")}),
    "DeleteWindTurbineLoad": Spec("Remove a saved turbine load by ID", "record", {
        "load_id": ("string", "ID from list_records wind_turbine_loads")}),
    # -- geometry ------------------------------------------------------
    "AddPoint": Spec("Add a point", "vertex", {"x": ("number", "m"), "y": ("number", "m"), "z": ("number", "m")}),
    "AddLine": Spec("Straight line between two points", "edge", {"start": ("vertex", "first point"), "end": ("vertex", "last point")}),
    "AddArc": Spec("Circular arc through three points", "edge",
                   {"start": ("vertex", "first point"), "via": ("vertex", "point on the arc"), "end": ("vertex", "last point")}),
    "AddPolyline": Spec("Lines through points in order", "edges",
                        {"vertex_ids": ("vertices", "points in order"), "close?": ("boolean", "add a line back to the first point")}),
    "AddPlate": Spec("Plate from its corner points in order; makes the missing lines", "face", {"vertex_ids": ("vertices", "3 or more points around the plate")}),
    "AddFace": Spec("Plate from boundary lines", "face",
                    {"edge_ids": ("edges", "lines around the plate"), "corners?": ("integers", "four boundary positions, counted from 0, where the sides start")}),
    "Extrude": Spec("Sweep lines along a vector into plates", "faces", {"edge_ids": ("edges", "lines"), "vector": ("vec3", "sweep [x,y,z], m")}),
    "Revolve": Spec("Sweep lines about an axis into curved plates", "faces",
                    {"edge_ids": ("edges", "lines"), "axis_point": ("vec3", _POINT), "axis_direction": ("vec3", _DIRECTION),
                     "angle": ("number", "rad"), "segments?": ("integer", "number of plates around")}),
    "Loft": Spec("Ruled plates between two ordered line chains", "faces",
                 {"first_edges": ("edges", "first chain"), "second_edges": ("edges", "second chain"),
                  "reverse_first?": ("boolean", "reverse the first chain"), "reverse_second?": ("boolean", "reverse the second chain"),
                  "first_start?": ("integer", "start index in a closed first chain"), "second_start?": ("integer", "start index in a closed second chain"),
                  "flip_normal?": ("boolean", "reverse the plate normals")}),
    "SplitEdge": Spec("Insert a point on a line", "vertex", {"edge_id": ("edge", "line"), "fraction": ("number", "position along the line, 0 to 1")}),
    "SplitFace": Spec("Cut a plate in two", "faces",
                      {"face_id": ("face", "plate"), "axis": ("integer", "0 or 1: parametric direction"), "fraction": ("number", "position, 0 to 1")}),
    "StripFace": Spec("Divide a plate into strips; the dividing lines can carry stiffeners", "faces+edges",
                      {"face_id": ("face", "plate"), "axis": ("integer", "0 or 1: direction to divide"), "count": ("integer", "number of strips"),
                       "section?": ("string", "beam section put on the dividing lines")}),
    "SetFaceCorners": Spec("Choose which boundary positions start the four mapped sides", "none",
                           {"face_id": ("face", "plate"), "corners": ("integers", "four boundary positions, counted from 0")}),
    "TriangleToQuads": Spec("Turn a three-sided region into three four-sided plates", "faces", {"edge_ids": ("edges", "three boundary lines")}),
    "NeutralTrimHole": Spec("Circular opening in a flat plate", "face+edges",
                            {"face_id": ("face", "plate"), "centre": ("vec3", _POINT), "radius": ("number", "m")}),
    "PunchHole": Spec("Circular opening with mapped plates around it", "faces+edges",
                      {"face_id": ("face", "plate"), "centre": ("vec3", _POINT), "radius": ("number", "m")}),
    "FragmentPlateOverlaps": Spec("Split overlapping plates in one plane into separate plates", "feature", {"face_ids": ("faces", "plates")}),
    "MoveEntities": Spec("Move entities; IDs are kept", "refs", {"references": ("refs", "entities"), "translation": ("vec3", "[x,y,z], m")}),
    "CopyEntities": Spec("Copy entities", "refs",
                         {"references": ("refs", "entities"), "translation": ("vec3", "[x,y,z], m")}, ("matrix",)),
    "MirrorEntities": Spec("Mirrored copy of entities", "refs",
                           {"references": ("refs", "entities"), "plane_point": ("vec3", _POINT), "plane_normal": ("vec3", _DIRECTION)}),
    "LinearPattern": Spec("Evenly spaced copies along a direction", "refs",
                          {"references": ("refs", "entities"), "direction": ("vec3", _DIRECTION), "spacing": ("number", "m"),
                           "count": ("integer", "copies to make, not counting the original")}),
    "CircularPattern": Spec("Evenly spaced copies about an axis", "refs",
                            {"references": ("refs", "entities"), "axis_point": ("vec3", _POINT), "axis_direction": ("vec3", _DIRECTION),
                             "angle_step": ("number", "rad"), "count": ("integer", "copies to make, not counting the original")}),
    "ReverseEntity": Spec("Reverse a line direction or a plate normal", "refs", {"reference": ("ref", "line or plate")}),
    "JoinSheet": Spec("Join connected plates into one sheet with one orientation", "sheet", {"references": ("refs", "plates"), "name?": _NAME}),
    "MovePoint": Spec("Move one point to a position", "none",
                      {"vertex_id": ("vertex", "point"), "x": ("number", "m"), "y": ("number", "m"), "z": ("number", "m")}),
    "DeleteEntity": Spec("Delete one entity and what is attached to it; for one made by a feature, as here, use DeleteFeature", "none", {"ref": ("each:ref", "entity")}),
    # -- generators ----------------------------------------------------
    "AddStiffenedPanel": Spec("Stiffened flat panel", "feature",
                              {"length": ("number", "m"), "width": ("number", "m"), "longitudinal_spacing": ("number", "m"),
                               "transverse_spacing?": ("number", "m; no frames when left out"), "origin?": ("vec3", _POINT),
                               "u_direction?": ("vec3", "length direction"), "v_direction?": ("vec3", "width direction"), **_GENERATOR},
                              ("semantic_group", *_GENERATOR_OMITTED)),
    "AddCylinder": Spec("Cylinder shell, with stiffener lines when spacings are given", "feature",
                        {"radius": ("number", "m"), "height": ("number", "m"), "circumferential_segments?": ("integer", "plates around"),
                         "longitudinal_spacing?": ("number", "m"), "ring_spacing?": ("number", "m"), "origin?": ("vec3", _POINT),
                         "axis?": ("vec3", _DIRECTION), "radial_direction?": ("vec3", _DIRECTION), **_GENERATOR}, ("legacy", *_GENERATOR_OMITTED)),
    "AddCone": Spec("Cone shell, with stiffener lines when spacings are given", "feature",
                    {"radius_start": ("number", "m"), "radius_end": ("number", "m"), "height": ("number", "m"),
                     "circumferential_segments?": ("integer", "plates around"), "longitudinal_spacing?": ("number", "m"),
                     "ring_spacing?": ("number", "m"), "origin?": ("vec3", _POINT), "axis?": ("vec3", _DIRECTION),
                     "radial_direction?": ("vec3", _DIRECTION), **_GENERATOR}, _GENERATOR_OMITTED),
    "SuppressFeature": Spec("Switch a geometry feature off or on", "none",
                            {"feature_id": ("integer", "feature"), "suppressed": ("boolean", "true switches it off")}),
    "RenameFeature": Spec("Rename a geometry feature", "none", {"feature_id": ("integer", "feature"), "name": _NAME}),
    "DeleteFeature": Spec("Delete a geometry feature", "none", {"feature_id": ("integer", "feature")}),
    # -- properties ----------------------------------------------------
    "AddSteel": Spec("Steel of a DNV grade; yield stress depends on thickness. Poisson ratio 0.3", "record",
                     {"name": _NAME, "grade": ("string", "e.g. S355"), "thickness": ("number", "product thickness, m"),
                      "nonlinear?": ("boolean", "include the DNV-RP-C208 hardening curve"), "density?": ("number", "kg/m3")}),
    "AddMaterial": Spec("Isotropic linear material; replaces one of the same name", "record",
                        {"name": _NAME, "elastic_modulus": ("number", "Pa"), "poisson_ratio": ("number", "-"),
                         "density": ("number", "kg/m3"), "yield_stress?": ("number", "Pa; 0 means not given")}),
    "AddPlateSection": Spec("Plate section; replaces one of the same name", "record",
                            {"name": _NAME, "thickness": ("number", "m"), "material": ("string", "material name")}),
    "AddBeamSection": Spec("Beam section; a Flatbar uses flange_width (bar width) and flange_thickness only", "record",
                           {"name": _NAME, "profile": ("string", "Flatbar, T-bar, Angle or L-bulb"), "material": ("string", "material name"),
                            "web_height?": ("number", "m; needed unless Flatbar"), "web_thickness?": ("number", "m; needed unless Flatbar"),
                            "flange_width?": ("number", "m; the bar width of a Flatbar"), "flange_thickness?": ("number", "m; the bar thickness of a Flatbar"), "web_direction?": ("vec3", _DIRECTION),
                            "offset_mode": ("string", "automatic (stiffener on a plate surface), centerline, or manual with eccentricity"),
                            "eccentricity?": ("number", "m, for offset_mode manual"), "attachment_side?": ("string", "front or back"),
                            "rotation_deg?": ("number", "deg")}),
    "AssignPlate": Spec("Give plates a section", "none", {"face_id": ("each:face", "plate or list of plates"), "section": ("string", "plate section")}),
    "AssignBeam": Spec("Put a beam or stiffener on lines", "none", {"edge_id": ("each:edge", "line or list of lines"), "section": ("string", "beam section")}),
    "AddBeamMember": Spec("Make a chain of lines one beam", "member", {"edge_ids": ("edges", "lines in one chain"), "section": ("string", "beam section"), "name?": _NAME}),
    "AddCoordinateSystem": Spec("Named coordinate system", "record",
                                {"name": _NAME, "kind": ("string", "cartesian or cylindrical"), "origin": ("vec3", _POINT),
                                 "axis": ("vec3", _DIRECTION), "reference": ("vec3", _DIRECTION)}),
    # -- supports, masses and connections ------------------------------
    "AddSupport": Spec("Prescribed displacements; 0 means fixed", "record",
                       {"ref": ("each:ref", "point, line or plate, or a list"),
                        "constraints": ("map", "e.g. {\"ux\":0,\"uz\":0}; ux uy uz in m, rx ry rz in rad"), "name?": _NAME, "coordinate_system_id?": _SYSTEM}),
    "AddMass": Spec("Mass on an entity", "record",
                    {"ref": ("ref", "entity"), "value": ("number", "kg"), "name?": _NAME, "distribution_policy?": ("string", "per_target or total_distributed")}),
    "AddConnection": Spec("Tie entities to one reference point", "record",
                          {"refs": ("refs", "points, lines or plates"), "kind": ("string", "rigid, distributing or spring"), "name?": _NAME,
                           "dofs?": ("strings", "full, translations, plane_section_x/y/z, or DOF names"),
                           "reference?": ("string", "centroid, bounding_box or point"), "reference_point?": ("vec3", _POINT),
                           "weighting?": ("string", "how a distributing connection weights nodes; only for distributing"),
                           "stiffness?": ("numbers", "spring: 6 values, N/m and N*m/rad, or 2"), "tie?": ("string", "spring: rigid or distributing")}),
    # -- loads ---------------------------------------------------------
    "AddLoadCase": Spec("Empty load case", "record", {"name": _NAME}),
    "AddPointLoad": Spec("Force and moment on an entity", "record",
                         {"ref": ("ref", "entity"), "force": ("vec3", "N"), "moment?": ("vec3", "N*m"), "case": _CASE, "coordinate_system_id?": _SYSTEM,
                          "distribution_policy?": ("string", "per_target or total_distributed: how several targets share the force")}, ("envelope",)),
    "AddLineLoad": Spec("Force per length on lines", "record",
                        {"ref": ("each:ref", "line or list of lines"), "force_per_length": ("vec3", "N/m"), "case": _CASE, "coordinate_system_id?": _SYSTEM}, ("envelope",)),
    "AddPressure": Spec("Uniform pressure on plates; positive along the plate normal", "record",
                        {"ref": ("each:ref", "plate or list of plates"), "value": ("number", "Pa"), "case": _CASE}, ("envelope",)),
    "AddSurfaceTraction": Spec("Force per area on plates", "record",
                               {"ref": ("each:ref", "plate or list of plates"), "traction": ("vec3", "Pa"), "case": _CASE, "coordinate_system_id?": _SYSTEM}, ("envelope",)),
    # ANYfem's reader puts an acceleration in another system back in the global one, also for a solve.
    "SetAcceleration": Spec("Gravity or other acceleration field of a case, in global axes", "none",
                            {"vector": ("vec3", "m/s2, e.g. [0,0,-9.81]"), "case": _CASE, "coordinate_system_id?": ("global", "only 'global'")}),
    "SetFollowerPressure": Spec("Let pressures of a case follow the deformed plate", "none", {"follower": ("boolean", "true to follow"), "case": _CASE}),
    "AddWetSurface": Spec("Mark plates as wetted", "record",
                          {"ref": ("each:ref", "plate or list of plates"), "name?": _NAME, "fluid_side?": ("string", "positive_normal, negative_normal or away_from_point"),
                           "interior_point?": ("vec3", "point inside the structure, m")}),
    "AddWetPressure": Spec("Fluid pressure on wet surfaces from a value or an equation", "record",
                           {"value?": ("number", "Pa"), "expression?": ("string", "equation in x, y, z (m) and case parameters, giving Pa"),
                            "surfaces?": ("strings", "IDs of wet surfaces, e.g. $hull.id; all when left out"), "scale?": ("number", "factor"), "name?": _NAME, "case": _CASE},
                           ("mapping", "mapping_key", "code", "code_vectorized", "envelope")),
    "AddWetPressureTable": Spec("Map pressures from a file onto wet surfaces", "record", {**_TABLE, "name?": _NAME, "case": _CASE}),
    "AddLoadCasesFromTable": Spec("One load case per case in a pressure file", "records", {"name": _NAME, **_TABLE}),
    "AddLoadSeries": Spec("Load case over a time history", "record", {"name": _NAME, **_TIMES, "parameters?": ("map", "parameters for expressions")}),
    "SetLoadSeriesTimes": Spec("Change the times of a load series", "none", {"name": _NAME, **_TIMES}),
    "AddLoadCaseSeries": Spec("One load case per time", "records",
                              {"name": _NAME, "times": ("numbers", "s"), "template": ("string", "load case to copy"), "parameters?": ("map", "parameters for expressions")}),
    "AddConnectionLoad": Spec("Force and moment at a connection's reference point", "record",
                              {"connection": ("string", "connection name"), "force": ("vec3", "N"), "moment": ("vec3", "N*m"), "case": _CASE, "name?": _NAME}, ("envelope",)),
    "AddCombination": Spec("Factored sum of load cases", "record", {"name": _NAME, "factors": ("map", "factor per load case")}),
    "DeleteLoadCase": Spec("Delete a load case", "none", {"name": _NAME}),
    "DeleteAttribute": Spec("Delete one support, load or mass", "none", {"item_id": ("string", "ID from list_records")}),
    # -- mesh requests -------------------------------------------------
    "AddImperfection": Spec("Define a stress-free plate mode or member bow", "record", {
        "ref": ("ref", "face:N for plate_mode or edge:N for member_bow"), "kind?": ("string", "auto, plate_mode or member_bow"),
        "amplitude": ("number", "specified amplitude, m"), "direction": ("vec3", "nonzero global direction"),
        "waves?": ("integers", "plate only: two positive wave counts"),
        "axes?": ("integers", "plate only: two distinct global axes (0, 1, 2)"), "name?": _NAME}),
    "AddRefinement": Spec("Smaller elements near an entity or point", "record",
                          {"size": ("number", "element size, m"), "radius": ("number", "m"), "ref?": ("ref", "entity"), "center?": ("vec3", _POINT),
                           "growth?": ("number", "size growth"), "name?": _NAME}, ("mode",)),
    "SetMeshSizeProperty": Spec("Create or replace a named mesh size. Give property_id only to replace", "record", {
        "name": _NAME, "size": ("number", "element size, m"), "radius?": ("number", "m"), "growth?": ("number", "size growth"),
        "property_id?": ("string", "existing mesh size ID; replacement resets omitted fields to defaults")}),
    "AssignMeshSize": Spec("Apply a named mesh size to lines and plates", "records", {
        "property_id": ("string", "mesh size ID"), "references": ("refs", "edge:N and face:N targets")}),
    "DeleteMeshSizeProperty": Spec("Delete an unassigned mesh size", "record", {"property_id": ("string", "mesh size ID")}),
    "ClearRefinements": Spec("Remove all refinements", "none", {}),
    "SetElementOrder": Spec("Element order for the next mesh", "none", {"order": ("string", "linear or quadratic")}),
}

#: Public commands that are not offered, and why.  A test keeps this complete.
NOT_OFFERED = {
    "AddWindTurbineLoad": "needs a prepared wind turbine load definition",
    "EditWindTurbineLoad": "needs a prepared wind turbine load definition",
    "AddFeature": "takes free-form feature data; the generators above cover it",
    "EditFeature": "takes free-form feature data",
    "CommitStructuredLayout": "takes a live mesh preview object",
    "EditAttribute": "takes a live attribute object; delete and add instead",
    "RefineForImpact": "takes a live collision object",
    "ButterflyHoleDecomposition": "same operation as PunchHole",
    "SetS3ReferenceSurface": "solver qualification choice for the engineer",
    "AddMeshRecord": "internal bookkeeping",
    "DeleteProjectRecord": "removes meshes, jobs and results; left to the engineer",
    "AddOutputRequest": "output requests are not covered yet",
    "EditOutputRequest": "output requests are not covered yet",
    "DeleteOutputRequest": "output requests are not covered yet",
}

#: Entries here that are not commands of the same name: material built by grade.
VIRTUAL = {"AddSteel": "AddMaterial"}


def matches_command(name: str, summary: str, query: str) -> bool:
    """Match all search words in any order."""
    text = f"{name} {summary}".casefold()
    return all(word in text for word in query.casefold().split())


def argument_conflict(name: str, given: Mapping[str, Any]) -> str | None:
    """What ANYfem would leave out without a word: arguments that do not go together."""

    def text(key: str, default: str) -> str:
        return str(given.get(key, default)).strip().lower()

    if name == "EditGeometrySet" and not {"references", "name"} & given.keys():
        return "provide a new name or references"
    if name in ("AddLoadSeries", "SetLoadSeriesTimes"):
        sampled = sorted({"duration", "step", "start"} & set(given))
        if "times" in given and sampled:
            return f"give times, or duration and step, not both; got times and {sampled}"
        if "times" not in given and not {"duration", "step"} <= set(given):
            return "give times, or both duration and step"
    if name == "AddBeamSection":
        if (text("offset_mode", "manual") == "manual") != ("eccentricity" in given):
            return "eccentricity goes with offset_mode manual, and only with it"
        unused = sorted({"web_height", "web_thickness"} & set(given))
        if text("profile", "") == "flatbar" and unused:
            return f"a Flatbar does not use {unused}; give flange_width and flange_thickness"
    if name == "AddConnection" and "weighting" in given and "distributing" not in (text("kind", "rigid"), text("tie", "rigid")):
        return "weighting is only used by a distributing connection"
    if name in ("AddWetPressureTable", "AddLoadCasesFromTable") and "neighbours" in given and text("method", "nearest") != "idw":
        return "neighbours is only used by method idw"
    return None


def type_text(kind: str) -> str:
    """How a field type is written for the reader."""

    names: dict[str, Any] = {
        "vec3": "[x,y,z]", "numbers": "list of numbers", "integers": "list of integers", "strings": "list of strings",
        "members": "list of 'kind:N'", "sketch": "object", "unit_profile": "string", "map": "object of numbers", "global": "string", "path": "file path", "ref": "'vertex:N', 'edge:N' or 'face:N'", "refs": "list of 'kind:N'",
        "vertex": "'vertex:N'", "edge": "'edge:N'", "face": "'face:N'",
        "vertices": "list of 'vertex:N'", "edges": "list of 'edge:N'", "faces": "list of 'face:N'",
    }
    if kind.startswith("each:"):
        return type_text(kind[5:]) + " or a list"
    return names.get(kind, kind)
