"""Cut confirmation models C1 (cut barge) and C2 (cut tripod) of the meshability study (plan 2.2).

usage: python cut_builders.py C1 s1 OUT.json

Study harness only: no product code is changed and nothing is patched. ``run_confirm`` does the
whole run in this process and returns a JSON-safe record (see the brief in m0work/cut-brief.md).

C1: the 5 m bracketed fatigue barge (``bracketed_barge_fatigue``) at its shipped mesh, solved for
the governing step of its signed bending record (t = 6.0 s, factor +0.85) with a job and result
artifact in a temporary store (as ``examples/build_barge_fatigue.py`` does), then cut with an
ANYgeometry ``BoxVolume`` through ``cut_submodel`` and solved as a driven submodel.  The cut does
not carry load series, so the governing step is written as an ordinary static case holding the
same end line loads multiplied by 0.85 (the series envelope value at 6.0 s); the analysis is a
plain linear static on that case (the admitted submodel source recipe).
"""

from __future__ import annotations

import dataclasses
import json
import sys
import tempfile
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import run_case  # noqa: E402

BUILDERS = {}  # the matrix does not use the cut models

GOVERNING_TIME = 6.0
GOVERNING_FACTOR = 0.85
GOVERNING_CASE = "Governing step t=6.0 s"
SIDES = ("Port", "Starboard")
LEGS = ("deck", "bulkhead")
# Boxes.  One box over both bracket bays cut at the bulkhead is refused by the volume cut
# (measured 2026-12-01, placeholder-job probes and full runs):
#   x 1.95..4.15 full section     VOLUME_RELATIONS_UNSUPPORTED (seam members with attachments, x 1.4..2.15)
#   x 2.225..4.15 full section    VOLUME_RELATIONS_UNSUPPORTED attachment 127 -> bottom face 18
#   ... z 0.35..2.6 / 1.05..2.6   VOLUME_RELATIONS_UNSUPPORTED (bulkhead faces 46 / 42)
#   Port, y -5.2..-4.4, z to 2.6  VOLUME_SOURCE_INTERSECTION (deck plate meets the chart faces)
# The transverse bulkhead (x = 2.5) and the deck faces over the bay carry vertex-on-face
# attachments (stiffener end points), so no box may reach the bulkhead or deck plating.  The
# accepted cut is therefore two boxes, one per knee, holding the knee, its face flat and the
# two T stiffeners it joins, cut through the bulkhead stiffener web at x = 2.55 (5 cm off the
# bulkhead), the deck stiffener web at z = 2.45 (5 cm under the deck), the deck T at x = 3.6
# and the bulkhead T at z = 1.05.
C1_BOXES = {
    "Port": ((2.55, -5.2, 1.05), (3.6, -4.4, 2.45)),
    "Starboard": ((2.55, 4.6, 1.05), (3.6, 5.4, 2.45)),
}

CONFIRM_CASES = {
    "C1": {
        "s1": {"scale": 1.0, "size": 0.7},
        "s0.7071": {"scale": 0.7071, "size": 0.7 * 0.7071},
        "s0.5": {"scale": 0.5, "size": 0.35},
    },
    "C2": {
        "s1": {"scale": 1.0, "size": None},
    },
    # Full-model confirmation (no cut): the governing step of the shipped fatigue barge on its own default
    # route, at the shipped sizes and at the refusing factors. Used while the cut route is refused.
    "C1F": {
        "s1": {"scale": 1.0, "size": 0.7},
        "s0.7071": {"scale": 0.7071, "size": 0.7 * 0.7071},
        "s0.5": {"scale": 0.5, "size": 0.35},
    },
}


# ----------------------------------------------------------------------------------- helpers
def _jsonable(value):
    return json.loads(json.dumps(value, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def _rel(a, b):
    if a is None or b is None or b == 0:
        return None
    return float(a) / float(b) - 1.0


def governing_barge():
    """The shipped fatigue barge with its governing step as a plain static case and analysis."""

    from anyfem import commands
    from anyfem.application.barge_fatigue import SERIES, bracketed_barge_fatigue
    from anyfem.model.records import AnalysisDefinition

    project = bracketed_barge_fatigue()
    series = project.load_cases[SERIES]
    envelope = {float(t): float(f) for t, f in series.line_loads[0].envelope.points}
    if envelope.get(GOVERNING_TIME) != GOVERNING_FACTOR:
        raise ValueError(f"the series factor at {GOVERNING_TIME} s is {envelope.get(GOVERNING_TIME)}, "
                         f"not {GOVERNING_FACTOR}")
    loads = [(load.ref, np.asarray(load.force_per_length, float), load.region, load.coordinate_system_id)
             for load in series.line_loads]
    commands.DeleteLoadCase(SERIES).do(project)
    for name in [c.name for c in project.load_cases.values() if c.parent == SERIES]:
        project.load_cases.pop(name, None)
    case = project.load_case(GOVERNING_CASE)
    for ref, force, region, csys in loads:
        case.add_line_load(ref, tuple(GOVERNING_FACTOR * force), region=region, coordinate_system_id=csys)
    project.analyses.clear()
    project.add_analysis(AnalysisDefinition("Governing step", target_id=GOVERNING_CASE,
                                            settings={"load_case": GOVERNING_CASE}))
    return project


def make_job(session, store, project, mesh, case):
    """A completed linear-static job with mesh and result artifacts (as tests/test_submodel_jobs.make_job)."""

    from anyfem.io.result_artifact import write_solution_artifact
    from anyfem.jobs import analysis_hash
    from anyfem.mesh_jobs import mesh_semantic_hash
    from anyfem.model.records import JobRecord, JobStatus, MeshRecord
    from anyfem.solve.run import solve_linear_static

    analysis, = project.analyses.values()
    model_hash = session.revision.model_hash
    preparation = dict(getattr(project, "_last_mesh_preparation", {}) or {})
    mesh_hash = mesh_semantic_hash(mesh, model_hash=model_hash, mesh_input_hash="sha256:confirm-mesh-input",
                                   structural_preparation=preparation)
    record = MeshRecord(name="Mesh", source_model_hash=model_hash, mesh_input_hash="sha256:confirm-mesh-input",
                        mesh_hash=mesh_hash, structural_preparation=preparation)
    mesh_ref = store.write_mesh(mesh, mesh_id=record.id, document_id=project.document_id,
                                model_hash=model_hash, mesh_hash=mesh_hash, structural_preparation=preparation)
    record.artifact_id = mesh_ref.id
    with session.transaction("mesh record", solver_affecting=False):
        project.mesh_records[record.id] = record
        project.artifacts[mesh_ref.id] = mesh_ref
    document = session.snapshot().document
    submitted = analysis_hash(analysis, project.output_requests, document=document)
    solution = solve_linear_static(project, mesh=mesh, load_case=case)
    job = JobRecord(analysis_id=analysis.id, name="governing step", model_hash=model_hash, mesh_hash=mesh_hash,
                    analysis_hash=submitted, input_hash="sha256:confirm-input", status=JobStatus.COMPLETED)
    result_ref = write_solution_artifact(store, solution, job_id=job.id, document_id=project.document_id,
                                         mesh_id=record.id, model_hash=model_hash, mesh_hash=mesh_hash,
                                         analysis_hash=submitted)
    job.result_artifact_id = result_ref.id
    with session.transaction("job", solver_affecting=False):
        project.jobs[job.id] = job
        project.artifacts[result_ref.id] = result_ref
    return job, record, solution


def zone_peaks(solution, zones):
    """Element max von Mises (run_case.element_peaks) over each zone's faces; plus the global peak."""

    peaks = run_case.element_peaks(solution, solution.built)
    mesh = solution.built.mesh
    fm = solution.built.fe_model.mesh
    out = {}
    for name, faces in zones.items():
        elements = {int(e) for f in faces for e in mesh.elements_of_face.get(int(f), ())}
        found = {e: peaks[e] for e in elements if e in peaks}
        if not found:
            raise ValueError(f"zone {name!r} has no solved shell elements")
        e = max(found, key=found.get)
        out[name] = {"peak_vm": found[e], "element": e, "elements": len(found),
                     "location": [float(v) for v in run_case.centroid(fm, e)]}
    g = max(peaks, key=peaks.get)
    return out, {"peak_vm": peaks[g], "element": g, "location": [float(v) for v in run_case.centroid(fm, g)]}


def hotspots(project, solution, targets):
    """Method-A hot-spots for ``{key: (face, edge, leg)}`` from one fatigue input."""

    from anyfem.application.fatigue import load_fatigue_input

    data = load_fatigue_input(solution=solution, mesh=solution.built.mesh, project=project)
    return {key: hotspot(project, solution, data, *args) for key, args in targets.items()}


def hotspot(project, solution, data, face, edge, leg):
    """Method-A hot-spot normal_to_weld stress at a terminal weld (as _assess_terminal_weld, one case)."""

    from anyfatigue.extract import extract
    from anyfatigue.measures import StressMeasure

    from anyfem.application.fatigue import prepare_fatigue_location

    mesh = solution.built.mesh
    chain = mesh.nodes_of_edge[edge]
    middle = chain[len(chain) // 2]
    elements = mesh.elements_of_face[face]
    element = next(eid for eid in elements if middle in mesh.shells[eid])
    thickness = data.thickness_mm_for((element,))
    toward_bracket = (0., 0., -1.) if leg == "deck" else (1., 0., 0.)
    rows = [data.source.mesh.element_row(eid) for eid in elements]
    facing = data.source.mesh.normals_for(rows) @ toward_bracket
    if np.allclose(facing, 1.):
        surface = "top"
    elif np.allclose(facing, -1.):
        surface = "bottom"
    else:
        raise ValueError(f"{leg} flange has inconsistent weld-side directors")
    direction = (1., 0., 0.) if leg == "deck" else (0., 0., -1.)
    detail = prepare_fatigue_location(data, (element,), target=project.edge(edge), thickness_mm=thickness,
                                      direction=direction, surface=surface)
    measure = StressMeasure.parse("normal_to_weld")
    signals = np.asarray([measure.signed_series(pt.tensors, pt.normal, pt.weld_direction)
                          for pt in extract(detail.source, detail.location)], float).reshape(-1)
    k = int(np.argmax(np.abs(signals)))
    return {"value_mpa": float(signals[k]), "stations": int(signals.size), "station": k,
            "min_mpa": float(signals.min()), "max_mpa": float(signals.max()),
            "element_id": int(element), "surface": surface, "thickness_mm": float(thickness)}


def _refused(rec, error, stage, mesh_like_stages=("mesh", "parent_mesh")):
    rec["outcome"] = "REFUSED"
    rec["stage"] = stage
    if stage in mesh_like_stages:
        gate_stage = "mesh"
    elif stage in ("solve", "parent_solve"):
        gate_stage = "solve"
    elif stage.endswith("post"):
        gate_stage = "post"
    else:
        gate_stage = "build"
    rec["gate"] = run_case.classify(error, gate_stage)
    if isinstance(error, run_case.InspectionOnly):
        rec["inspection_only"] = True
        rec["gate"] = run_case.gate_of_reason(error.reason)
    code = getattr(error, "code", None)
    if code is not None and gate_stage == "build":
        rec["gate"] = f"{rec['gate']}:{code}"
    rec["exception"] = f"{type(error).__module__}.{type(error).__qualname__}"
    rec["chain"] = [f"{type(e).__module__}.{type(e).__qualname__}" for e in run_case._chain(error)]
    rec["message"] = str(error)[:1500]
    rec["location"] = run_case._location(error)
    rec["traceback_tail"] = traceback.format_exc().splitlines()[-8:]


# ----------------------------------------------------------------------------------- C1
def _child_entity(lineage_inverse, kind, parent_id, what):
    children = lineage_inverse[kind].get(int(parent_id), [])
    if len(children) != 1:
        raise ValueError(f"{what}: parent {kind} {parent_id} maps to child {kind}s {children} (expected one)")
    return children[0]


def run_c1(scale=1.0, size=None, boxes=None, policy="drive_all"):
    """Parent once (shipped mesh, scale 1), then one cut, mesh and driven solve per knee box."""

    from anygeometry.volume_cut import BoxVolume

    from anyfem.application.barge_fatigue import barge_fatigue_detail
    from anyfem.document import DocumentSession
    from anyfem.io.artifacts import ArtifactStore
    from anyfem.model.submodels import SourceReference
    from anyfem.submodel import SubmodelLineage, SubmodelSettings, bind_source, solve_submodel
    from anyfem.submodel_attached_cut import check_cut_beam_connections
    from anyfem.submodel_cut import cut_submodel
    from anyfem.submodel_jobs import add_submodel, job_source, submodel_snapshot

    boxes = dict(C1_BOXES if boxes is None else boxes)
    rec = {"model": "C1", "args": {"scale": scale, "size": size, "policy": policy,
                                   "boxes": {s: [list(b[0]), list(b[1])] for s, b in boxes.items()}},
           "timing_s": {}, "cut": {}, "sides": {}}
    T = rec["timing_s"]
    t0 = time.perf_counter()
    stage = "build"
    full = None
    tmp = tempfile.TemporaryDirectory(prefix="m0-c1-")
    try:
        # ---------------- parent at the shipped mesh (scale 1 always: the reference)
        t = time.perf_counter()
        parent = governing_barge()
        T["parent_build"] = time.perf_counter() - t
        stage = "parent_mesh"
        t = time.perf_counter()
        parent_mesh = parent.generate_mesh(parent.target_size)
        if ((parent_mesh.hybrid_diagnostics or {}).get("automation") or {}).get("status") == "inspection_only":
            raise run_case.InspectionOnly("parent mesh is inspection only", parent_mesh)
        T["parent_mesh"] = time.perf_counter() - t
        stage = "parent_solve"
        t = time.perf_counter()
        session = DocumentSession(parent)
        store = ArtifactStore(Path(tmp.name) / "parent.anyfem")
        job, _record, parent_solution = make_job(session, store, parent, parent_mesh, GOVERNING_CASE)
        T["parent_solve"] = time.perf_counter() - t
        stage = "parent_post"
        t = time.perf_counter()
        regions = {r.name: r for r in parent.regions}
        zones = {side: [a.id for a in regions[f"{side} knee detail"].definition.anchors] for side in boxes}
        targets = {(side, leg): barge_fatigue_detail(parent, side, leg) for side in boxes for leg in LEGS}
        p_zone, p_global = zone_peaks(parent_solution, zones)
        T["parent_post_peaks"] = time.perf_counter() - t
        p_hot = hotspots(parent, parent_solution, {f"{s} {l}": (f, e, l) for (s, l), (f, e, _d) in targets.items()})
        full = {"peak_vm": p_global["peak_vm"], "zone_peak_vm": {s: p_zone[s]["peak_vm"] for s in boxes},
                "hotspot": {k: v["value_mpa"] for k, v in p_hot.items()},
                "zone_detail": p_zone, "hotspot_detail": p_hot, "global_peak": p_global,
                "mesh": {"nodes": len(parent_mesh.nodes), "quads": len(parent_mesh.quads),
                         "tris": len(parent_mesh.tris), "digest": run_case.mesh_digest(parent_mesh)}}
        T["parent_post"] = time.perf_counter() - t

        # ---------------- cuts (one definition per box)
        stage = "cut"
        t = time.perf_counter()
        source = SourceReference(job.id, GOVERNING_CASE)
        defs = {}
        for side, box in boxes.items():
            cut = cut_submodel(session.snapshot(), BoxVolume(tuple(box[0]), tuple(box[1])), source=source,
                               policy=policy, target_size=parent.target_size * scale, name=f"C1 {side} knee")
            definition, report = cut.definition, cut.report
            child = definition.child
            carried_refinements = len(child.refinements)
            if scale != 1.0:  # every size: the target (above) and the carried overrides
                child.refinements[:] = [dataclasses.replace(r, size=r.size * scale) for r in child.refinements]
                child.target_size = parent.target_size * scale
            rec["cut"][side] = {
                "carried": dict(report.carried), "dropped_outside": dict(report.dropped_outside),
                "skipped_cases": dict(report.skipped_cases), "cut_edges": dict(report.cut_edges),
                "original_boundary_edges": report.original_boundary_edges, "notes": list(report.notes),
                "child_faces": len(child.geometry.faces), "parent_faces": len(parent.geometry.faces),
                "child_refinements": carried_refinements, "parent_refinements": len(parent.refinements),
                "child_faces_without_override": sorted(set(child.geometry.faces) - {
                    r.ref.id for r in child.refinements if r.ref is not None and r.ref.kind == "face"})}
            with session.transaction(f"add {side} submodel", solver_affecting=False):
                add_submodel(parent, definition)
            defs[side] = (definition.id, report)
        T["cut"] = time.perf_counter() - t

        # ---------------- source admission (one job, revalidated once)
        stage = "source"
        t = time.perf_counter()
        snap = submodel_snapshot(session).snapshot
        thawed = snap.thaw()
        first = thawed.submodels[next(iter(defs.values()))[0]]
        src = job_source(thawed, first.source, store, document=snap.document, model_hash=snap.revision.model_hash)
        binding = bind_source(src.solution)
        T["source"] = time.perf_counter() - t

        res = {"zone_peak_vm": {}, "hotspot": {}, "zone_detail": {}, "hotspot_detail": {}, "global_peak": {},
               "full_model": full}
        meshes, digests = {}, {}
        for side, (definition_id, report) in defs.items():
            definition = thawed.submodels[definition_id]
            child = definition.child
            rec["cut"][side]["child_size_range_after_thaw"] = [
                min(r.size for r in child.refinements), max(r.size for r in child.refinements),
                float(definition.target_size)]
            stage = "mesh"
            t = time.perf_counter()
            child_mesh = child.generate_mesh(definition.target_size)
            diag = getattr(child_mesh, "hybrid_diagnostics", {}) or {}
            auto = diag.get("automation") if isinstance(diag.get("automation"), dict) else None
            if (auto or {}).get("status") == "inspection_only":
                reason = next((a.get("reason") for a in reversed(auto.get("attempts", ()))
                               if isinstance(a, dict) and a.get("status") == "inspection_only"), "") or ""
                raise run_case.InspectionOnly(reason, child_mesh)
            check_cut_beam_connections(definition, child_mesh)
            T[f"mesh {side}"] = time.perf_counter() - t
            meshes[side] = {"nodes": len(child_mesh.nodes), "quads": len(child_mesh.quads),
                            "tris": len(child_mesh.tris), "digest": run_case.mesh_digest(child_mesh),
                            "selected_method": (auto or {}).get("selected_method"),
                            "automation_status": (auto or {}).get("status")}
            rec["mesh_per_side"] = meshes  # kept when a later stage refuses
            stage = "solve"
            t = time.perf_counter()
            result = solve_submodel(
                src.solution, binding, child, child_mesh,
                SubmodelLineage(dict(definition.source_faces), dict(definition.cut_faces)),
                SubmodelSettings(policy=definition.policy, physical_tolerance=definition.tolerances["physical"],
                                 natural_tolerance=definition.tolerances["natural"],
                                 weight_tolerance=definition.tolerances["weight"]),
                load_case=definition.child_case)
            T[f"solve {side}"] = time.perf_counter() - t
            solution = result.solution
            digests[side] = run_case.solve_digest(solution.built)
            diagnostics = dict(result.diagnostics or {})
            rec["sides"][side] = {"submodel_diagnostics": _jsonable(
                {k: v for k, v in diagnostics.items()
                 if not isinstance(v, (list, tuple, dict)) or k in ("free_body", "whole_cut_resultant")}),
                "submodel_diagnostic_keys": sorted(diagnostics)}

            # ---------------- read-outs through the lineage
            stage = "post"
            t = time.perf_counter()
            inverse = {"face": {}, "edge": {}}
            for (kind, child_id), sources in report.cut.lineage.items():
                if kind in inverse:
                    for s in sources:
                        inverse[kind].setdefault(int(s), []).append(int(child_id))
            child_zone = sorted({int(cf) for cf, srcs in definition.source_faces.items()
                                 if set(map(int, srcs)) & set(zones[side])})
            rec["cut"][side]["zone_faces"] = [len(zones[side]), len(child_zone)]
            c_zone, c_global = zone_peaks(solution, {side: child_zone})
            res["zone_peak_vm"][side] = c_zone[side]["peak_vm"]
            res["zone_detail"][side] = c_zone[side]
            res["global_peak"][side] = c_global
            c_targets = {f"{side} {leg}": (_child_entity(inverse, "face", f, f"{side} {leg} toe receiver"),
                                           _child_entity(inverse, "edge", e, f"{side} {leg} terminal weld"), leg)
                         for (s, leg), (f, e, _d) in targets.items() if s == side}
            c_hot = hotspots(child, solution, c_targets)
            res["hotspot"].update({k: v["value_mpa"] for k, v in c_hot.items()})
            res["hotspot_detail"].update(c_hot)
            T[f"post {side}"] = time.perf_counter() - t

        rec["mesh"] = {"nodes": sum(m["nodes"] for m in meshes.values()),
                       "quads": sum(m["quads"] for m in meshes.values()),
                       "tris": sum(m["tris"] for m in meshes.values()),
                       "digest": run_case._h({s: m["digest"] for s, m in meshes.items()}), "per_side": meshes}
        rec["solve_digest"] = run_case._h(digests)
        rec["solve_digest_per_side"] = digests
        res["peak_vm"] = max(g["peak_vm"] for g in res["global_peak"].values())
        res["relative_difference"] = {
            **{f"zone_peak_vm {s}": _rel(res["zone_peak_vm"][s], full["zone_peak_vm"][s]) for s in boxes},
            **{f"hotspot {k}": _rel(res["hotspot"][k], full["hotspot"][k]) for k in res["hotspot"]},
            "peak_vm (child global, incl. cut boundary, vs parent global)": _rel(res["peak_vm"], full["peak_vm"]),
        }
        res["within_1pct"] = all(abs(v) <= 0.01 for k, v in res["relative_difference"].items()
                                 if v is not None and not k.startswith("peak_vm"))
        rec["results"] = res
        rec["outcome"] = "OK"
    except Exception as error:
        _refused(rec, error, stage)
        if full is not None:
            rec["results"] = {"full_model": full}
    finally:
        try:
            tmp.cleanup()
        except OSError:
            pass
    T["total"] = time.perf_counter() - t0
    return rec


# ----------------------------------------------------------------------------------- C2
# One full leg (arm 1: column, transition, crossbeam, heave plate) plus the central junction of
# the other two legs: the box spans the hub (its central planes reach x = -6.93 m) and cuts the
# crossbeams of arms 2 and 3 at x = -9 m (about 18 m along their axes); y and z hold the rest.
C2_BOX = ((-9.0, -30.0, -24.0), (60.0, 30.0, 24.0))
C2_STUB = 12.0  # reduced model: crossbeam stub length of arms 2 and 3 from the hub centre (2 R)


def reduced_tripod(stub=C2_STUB, d=None):
    """Arm 1 of ``floating_tripod`` in full plus crossbeam stubs of arms 2 and 3 at the hub.

    The construction is the example's own (``anyfem.application.tripod_example.floating_tripod``,
    copied here and reduced): same rings, webs, hub planes and seams, sections, wet column
    exteriors and mesh settings.  Arms 2 and 3 keep only their crossbeam, from a ring square to
    the axis at ``stub`` metres from the hub centre to the hub seams.
    Returns ``(project, stub_ring_edges, column_base_edges)``.
    """

    import math

    from anygeometry.entities import EntityRef
    from anygeometry.exact_curves import EllipticArc
    from anygeometry.surfaces import Cylinder, Plane

    from anyfem import commands
    from anyfem.application import tripod_example as te
    from anyfem.model.materials import steel
    from anyfem.model.project import Project
    from anyfem.model.sections import PlateSection
    from anyfem.native_meshing import NativeMeshSettings

    d = te.TRIPOD_DIMENSIONS if d is None else d
    R, N, h = float(d.column_radius), int(d.webs_per_turn), float(d.web_depth)
    zl = d.lower_mitre_inner_z + R * math.tan(math.pi / 8.)
    zc = float(d.crossbeam_axis_z)
    xc = float(d.column_centre_radius)
    xu = xc - (zc - zl)
    if not R / math.sin(math.pi / 3.) < stub < xu - R:
        raise ValueError("the stub must end clear of the hub and of the upper mitre")
    project = Project(name="Reduced tripod: arm 1 + hub stubs")
    stack = commands.CommandStack(project)
    thicknesses = {"Column": d.column_thickness, "Transition": d.transition_thickness,
                   "Crossbeam": d.crossbeam_thickness, "Heave plate": d.heave_plate_thickness,
                   "Longitudinal web": d.web_thickness}
    stack.run(commands.AddMaterial(steel(d.steel_grade, max(thicknesses.values()))))
    section = {kind: f"{kind} {t * 1000:g} mm" for kind, t in thicknesses.items()}
    for kind, t in thicknesses.items():
        stack.run(commands.AddPlateSection(PlateSection(section[kind], t, d.steel_grade)))
    g = project.geometry

    centres = [np.array(p, float) for p in ((xc, 0., -d.draft), (xc, 0., zl), (xu, 0., zc))]
    ends = centres + [np.array((0., 0., zc))]
    directions = [(b - a) / np.linalg.norm(b - a) for a, b in zip(ends, ends[1:])]
    tangent = np.array((0., 1., 0.))
    radials = [np.cross(tangent, a) for a in directions]
    ring_normals = [directions[0], directions[0] + directions[1], directions[1] + directions[2]]

    def ring_vectors(i, normal=None):
        a, r = directions[i], radials[i]
        n = ring_normals[i] if normal is None else normal
        return R * (r - (n @ r) / (n @ a) * a), R * tangent

    full_rings = [(centres[i],) + ring_vectors(i) for i in range(3)]
    stub_ring = (np.array((stub, 0., zc)),) + ring_vectors(2, directions[2])
    trig = []
    for j in range(N):
        m = min(j, N - j)
        c, s = (1., 0.) if m == 0 else (-1., 0.) if 2 * m == N else (
            (0., 1.) if 4 * m == N else (math.cos(2 * math.pi * m / N), math.sin(2 * math.pi * m / N)))
        trig.append((c, s if j <= N // 2 else -s))

    hub_centre = np.array((0., 0., zc))
    top, bottom = g.add_points([hub_centre + (0., 0., R), hub_centre - (0., 0., R)])
    stretch = R / math.sin(math.pi / 3.)

    def hub_direction(p):
        if p == 0:
            return np.array((.5, math.sqrt(3.) / 2., 0.))
        if p == 1:
            return np.array((-1., 0., 0.))
        return np.array((.5, -math.sqrt(3.) / 2., 0.))

    hub_seams = [g.add_curve(top, bottom, EllipticArc(tuple(hub_centre), (0., 0., R),
                                                       tuple(stretch * hub_direction(p)), 0., math.pi))
                 for p in range(3)]
    hub_points = {("axis", 0, False): top, ("axis", N // 2, False): bottom}

    def hub_point(p, j, inner):
        c, s = trig[j]
        scale = (R - h) / R if inner else 1.
        key = ("axis", j, inner) if s == 0. else (p, min(j, N - j), inner)
        if key not in hub_points:
            position = hub_centre + scale * (c * np.array((0., 0., R)) + abs(s) * stretch * hub_direction(p))
            hub_points[key] = g.add_point(*position)
        return hub_points[key]

    hub_lines = {}

    def hub_line(a, b):
        key = (min(a, b), max(a, b))
        if key not in hub_lines:
            hub_lines[key] = g.add_line(a, b)
        return hub_lines[key]

    groups = {}

    def group(name, faces):
        groups.setdefault(name, []).extend(faces)

    wet_faces, stub_edges, base_edges = [], [], []
    for k in range(3):
        at = te._arm_rotation(k)
        arm = f"Arm {k + 1}"
        plus_plane, minus_plane = k, (k + 2) % 3
        rings = full_rings if k == 0 else [stub_ring]
        segments = (0, 1, 2) if k == 0 else (2,)
        ring_vertex, ring_arc = [], []
        for centre, u, v in rings:
            a, b = g.add_points([at(centre + u), at(centre - u)])
            ring_vertex.append((a, b))
            ring_arc.append((
                g.add_curve(a, b, EllipticArc(tuple(at(centre)), tuple(at(u)), tuple(at(v)), 0., math.pi)),
                g.add_curve(b, a, EllipticArc(tuple(at(centre)), tuple(at(u)), tuple(at(v)), math.pi, math.pi))))
        (base_edges if k == 0 else stub_edges).extend(ring_arc[0])
        ring_web = []
        for i, (centre, u, v) in enumerate(rings):
            ends_ = []
            for j in range(N):
                c, s = trig[j]
                outer = ring_vertex[i][0 if c > 0 else 1] if s == 0. else g.add_point(*at(centre + c * u + s * v))
                inner = g.add_point(*at(centre + (R - h) / R * (c * u + s * v)))
                ends_.append((outer, inner, g.add_line(outer, inner)))
            ring_web.append(ends_)
        hub_web = []
        for j in range(N):
            c, s = trig[j]
            p = plus_plane if s > 0. else minus_plane
            outer, inner = hub_point(p, j, False), hub_point(p, j, True)
            hub_web.append((outer, inner, hub_line(outer, inner)))
        ends_by_station = ring_web + [hub_web]

        for station, segment in enumerate(segments):
            name = te._SEGMENTS[segment]
            a0, a1 = ends_by_station[station], ends_by_station[station + 1]
            seams = [g.add_line(a0[0][0], a1[0][0]), g.add_line(a0[N // 2][0], a1[N // 2][0])]
            axis = at(directions[segment])
            radial = at(radials[segment])
            start = rings[station][0]
            length = (float(np.linalg.norm(centres[segment + 1] - centres[segment])) if segment < 2
                      else float(start[0]))
            support = dict(origin=tuple(at(start - te._SUPPORT_OVERRUN * directions[segment])), axis=tuple(axis),
                           radial_direction=tuple(radial), radius=R, height=length + 2. * te._SUPPORT_OVERRUN,
                           sweep_angle=2. * math.pi)
            far = ring_arc[station + 1] if segment < 2 else (hub_seams[plus_plane], hub_seams[minus_plane])
            skins = []
            for half in (0, 1):
                loop = (ring_arc[station][half], seams[1 - half] if half == 0 else seams[0],
                        far[half], seams[0] if half == 0 else seams[1])
                surface = Cylinder(**{**support, "start_angle": half * math.pi - math.pi / N})
                skins.append(g.add_face(loop, corners=(0, 1, 2, 3), surface=surface))
            kind = ("Column", "Transition", "Crossbeam")[segment]
            group(f"{arm} - {name} skin", skins)
            group(f"_section {kind}", skins)
            if segment == 0:
                wet_faces.extend(skins)
            webs = []
            for j in range(N):
                o0, i0, e0 = a0[j]
                o1, i1, e1 = a1[j]
                root = seams[0] if j == 0 else seams[1] if j == N // 2 else g.add_line(o0, o1)
                origin = g.vertex_position(o0)
                plane = Plane(tuple(origin), tuple(g.vertex_position(i0) - origin),
                              tuple(g.vertex_position(o1) - origin))
                webs.append(g.add_face((e0, g.add_line(i0, i1), e1, root), corners=(0, 1, 2, 3), surface=plane))
            group(f"{arm} - {name} longitudinals", webs)
            group("_section Longitudinal web", webs)
        if k:
            continue
        Rh, rc = float(d.heave_plate_circumradius), float(d.heave_plate_corner_radius)
        base = np.array((xc, 0., -d.draft))
        corners = [base + Rh * np.array((math.cos(q * math.pi / 3.), math.sin(q * math.pi / 3.), 0.)) for q in range(6)]
        edges, first, previous = [], None, None
        for q in range(6):
            corner = corners[q]
            back = (corners[q - 1] - corner) / Rh
            ahead = (corners[(q + 1) % 6] - corner) / Rh
            run = rc / math.tan(math.pi / 3.)
            t_in, t_out = corner + run * back, corner + run * ahead
            bisector = back + ahead
            centre = corner + rc / math.sin(math.pi / 3.) * bisector / np.linalg.norm(bisector)
            a, b = g.add_points([at(t_in), at(t_out)])
            u = t_in - centre
            v = np.cross((0., 0., 1.), u)
            edges.append(g.add_curve(a, b, EllipticArc(tuple(at(centre)), tuple(at(u)), tuple(at(v)), 0., math.pi / 3.)))
            if previous is not None:
                edges.append(g.add_line(previous, a))
            first = a if first is None else first
            previous = b
        edges.append(g.add_line(previous, first))
        plate = g.add_face(edges, surface=Plane(tuple(at(base)), tuple(at((1., 0., 0.))), tuple(at((0., 1., 0.)))))
        group(f"{arm} - heave plate", [plate])
        group("_section Heave plate", [plate])

    for name, faces in groups.items():
        if not name.startswith("_section "):
            g.add_to_group(name, [EntityRef("face", f) for f in faces])
    for kind in thicknesses:
        if f"_section {kind}" in groups:
            project.assign_plates(groups[f"_section {kind}"], section[kind])
    project.target_size = te._MESH_SIZE
    project.set_element_order("linear")
    project.set_native_mesh_settings(NativeMeshSettings.create(
        te._MESH_SIZE, element_order="linear", backend="quad_first", parameters={"seam_policy": te._SEAM_POLICY}))
    for face in wet_faces:
        stack.run(commands.AddWetSurface(EntityRef("face", face), name="Column exterior; clipped at SWL z=0",
                                         fluid_side="positive_normal"))
    return project, stub_edges, base_edges


def _c2_cut_attempt(box):
    """``cut_submodel`` on the example tripod.  The example defines no supports or loads, so the
    cut is probed with a gravity case and a placeholder job record: ``cut_submodel`` only checks
    that the source job exists (it never reads it); a driven run would need a real parent job."""

    from anygeometry.volume_cut import BoxVolume

    from anyfem.application.tripod_example import floating_tripod
    from anyfem.document import DocumentSession
    from anyfem.model.records import JobRecord, JobStatus
    from anyfem.model.submodels import SourceReference
    from anyfem.submodel_cut import cut_submodel

    out = {"box": [list(box[0]), list(box[1])], "policy": "drive_all",
           "source_job": "placeholder record (cut probe only; the example has no supports or loads)"}
    t = time.perf_counter()
    stage = "build"
    try:
        project = floating_tripod()
        out["parent_faces"] = len(project.geometry.faces)
        case = project.load_case("default")
        case.gravity = np.array((0., 0., -9.81))
        job = JobRecord(analysis_id="placeholder", name="placeholder (cut probe)", model_hash="-", mesh_hash="-",
                        analysis_hash="-", status=JobStatus.COMPLETED)
        project.jobs[job.id] = job
        session = DocumentSession(project)
        stage = "cut"
        cut = cut_submodel(session.snapshot(), BoxVolume(tuple(box[0]), tuple(box[1])),
                           source=SourceReference(job.id, "default"), policy="drive_all",
                           target_size=project.target_size, name="C2 arm 1 + hub")
        out["outcome"] = "OK"
        out["cut"] = {"carried": dict(cut.report.carried), "dropped_outside": dict(cut.report.dropped_outside),
                      "cut_edges": dict(cut.report.cut_edges), "notes": list(cut.report.notes),
                      "child_faces": len(cut.definition.child.geometry.faces)}
    except Exception as error:
        _refused(out, error, stage)
    out["seconds"] = time.perf_counter() - t
    return out


def run_c2(scale=1.0, size=None, box=C2_BOX, stub=C2_STUB):
    from anyfem import solve_linear_static
    from anyfem.model import pinned

    rec = {"model": "C2", "args": {"scale": scale, "size": size, "box": [list(box[0]), list(box[1])], "stub": stub},
           "timing_s": {}}
    T = rec["timing_s"]
    t0 = time.perf_counter()
    cut = _c2_cut_attempt(box)
    rec["cut_attempt"] = cut
    T["cut_attempt"] = cut["seconds"]
    for key in ("outcome", "stage", "gate", "message", "exception"):
        if key in cut:
            rec[key] = cut[key]
    # Reduced model (the brief's fallback): built directly, NOT a cut with transferred displacements.
    red = {"kind": "reduced tripod built directly (arm 1 in full + crossbeam stubs of arms 2 and 3); "
                   "pinned at the arm-1 column base ring and the two stub rings; gravity; not a cut",
           "timing_s": {}}
    rec["reduced_model"] = red
    RT = red["timing_s"]
    stage = "build"
    t = time.perf_counter()
    try:
        project, stub_edges, base_edges = reduced_tripod(stub)
        if scale != 1.0:
            project.target_size *= scale
            project.refinements[:] = [dataclasses.replace(r, size=r.size * scale) for r in project.refinements]
        for e in stub_edges + base_edges:
            project.add_support(pinned(project.geometry.entity_ref("edge", e), name=f"pinned ring edge {e}"))
        case = project.load_case("default")
        case.gravity = np.array((0., 0., -9.81))
        red["faces"] = len(project.geometry.faces)
        RT["build"] = time.perf_counter() - t
        stage = "mesh"
        t = time.perf_counter()
        mesh = project.generate_mesh(project.target_size)
        diag = getattr(mesh, "hybrid_diagnostics", {}) or {}
        auto = diag.get("automation") if isinstance(diag.get("automation"), dict) else None
        if (auto or {}).get("status") == "inspection_only":
            reason = next((a.get("reason") for a in reversed(auto.get("attempts", ()))
                           if isinstance(a, dict) and a.get("status") == "inspection_only"), "") or ""
            raise run_case.InspectionOnly(reason, mesh)
        RT["mesh"] = time.perf_counter() - t
        red["mesh"] = {"nodes": len(mesh.nodes), "quads": len(mesh.quads), "tris": len(mesh.tris),
                       "digest": run_case.mesh_digest(mesh), "selected_method": (auto or {}).get("selected_method"),
                       "automation_status": (auto or {}).get("status")}
        stage = "solve"
        t = time.perf_counter()
        try:
            solution = solve_linear_static(project, mesh=mesh, load_case="default")
        except Exception as error:
            # The example's default policy (s3_reference_surface="source") refuses curved S3 cells
            # in the solver ("S3 V2D reference normal is not facet-normal").  Record that typed, then
            # re-solve the same mesh with the policy the fatigue barge example sets ("faceted").
            first = {}
            _refused(first, error, "solve")
            red["solve_first_attempt"] = {k: first.get(k) for k in ("gate", "exception", "message")}
            red["solve_first_attempt"]["policy"] = "s3_reference_surface=source (example default)"
            RT["solve_first_attempt"] = time.perf_counter() - t
            t = time.perf_counter()
            project.shell_formulation_policy = dataclasses.replace(project.shell_formulation_policy,
                                                                   s3_reference_surface="faceted")
            red["solve_policy"] = "s3_reference_surface=faceted (as bracketed_barge_fatigue)"
            solution = solve_linear_static(project, mesh=mesh, load_case="default")
        RT["solve"] = time.perf_counter() - t
        red["solve_digest"] = run_case.solve_digest(solution.built)
        stage = "post"
        t = time.perf_counter()
        peaks = run_case.element_peaks(solution, solution.built)
        fm = solution.built.fe_model.mesh
        hub = np.array((0., 0., 14.0))
        zone = {e: v for e, v in peaks.items() if np.linalg.norm(run_case.centroid(fm, e) - hub) <= 6.0}
        gmax = max(peaks, key=peaks.get)
        zmax = max(zone, key=zone.get) if zone else None
        red["results"] = {"peak_vm": peaks[gmax], "peak_location": [float(v) for v in run_case.centroid(fm, gmax)],
                          "zone": "hub, 6 m sphere about (0, 0, 14)", "zone_elements": len(zone),
                          "zone_peak_vm": zone[zmax] if zmax is not None else None,
                          "hotspot": None, "full_model": None, "relative_difference": {}}
        RT["post"] = time.perf_counter() - t
        red["outcome"] = "OK"
    except Exception as error:
        _refused(red, error, stage)
    RT["total"] = sum(RT.values())
    for key in ("mesh", "solve_digest"):
        if key in red:
            rec[key] = red[key]
    rec["results"] = dict(red.get("results") or {})
    rec["results"]["model"] = "reduced tripod (direct build, simple supports; not a cut)"
    T["reduced_model"] = RT["total"]
    T["total"] = time.perf_counter() - t0
    return rec


def run_c1_full(scale=1.0, size=None):
    """The full barge (governing step) meshed on its stored default route with every size x ``scale``."""

    from anymesher.recovery import MeshAutomationOptions

    from anyfem.application.barge_fatigue import barge_fatigue_detail

    rec = {"model": "full 5 m fatigue barge, governing step (no cut)", "scale": scale, "timing_s": {}}
    T = rec["timing_s"]
    t0 = time.perf_counter()
    stage = "build"
    try:
        project = governing_barge()
        if scale != 1.0:
            project.refinements[:] = [dataclasses.replace(r, size=r.size * scale) for r in project.refinements]
            project.target_size = project.target_size * scale
        T["build"] = time.perf_counter() - t0
        stage = "mesh"
        t = time.perf_counter()
        mesh = project.generate_mesh(project.target_size, automation=MeshAutomationOptions())
        T["mesh"] = time.perf_counter() - t
        auto = (mesh.hybrid_diagnostics or {}).get("automation") or {}
        if auto.get("status") == "inspection_only":
            reason = next((a.get("reason") for a in reversed(auto.get("attempts", ()))
                           if isinstance(a, dict) and a.get("status") == "inspection_only"), "") or ""
            raise run_case.InspectionOnly(reason, mesh)
        rec["mesh"] = {"nodes": len(mesh.nodes), "quads": len(mesh.quads), "tris": len(mesh.tris),
                       "digest": run_case.mesh_digest(mesh), "selected_method": auto.get("selected_method")}
        stage = "solve"
        t = time.perf_counter()
        from anyfem.solve.run import solve_linear_static
        solution = solve_linear_static(project, mesh=mesh, load_case=GOVERNING_CASE)
        T["solve"] = time.perf_counter() - t
        rec["solve_digest"] = run_case.solve_digest(solution.built)
        stage = "post"
        t = time.perf_counter()
        regions = {r.name: r for r in project.regions}
        zones = {side: [ref.id for ref in regions[f"{side} knee detail"].definition.anchors] for side in SIDES}
        zone, glob = zone_peaks(solution, zones)
        T["post_peaks"] = time.perf_counter() - t
        t = time.perf_counter()
        targets = {f"{side} {leg}": (*barge_fatigue_detail(project, side, leg)[:2], leg) for side in SIDES for leg in LEGS}
        hs = hotspots(project, solution, targets)
        T["post_hotspots"] = time.perf_counter() - t
        rec["results"] = {"zone_peaks": zone, "peak_vm": glob["peak_vm"], "global": glob, "hotspot": hs,
                          "zone_peak_vm": max(z["peak_vm"] for z in zone.values())}
        rec["outcome"] = "OK"
    except Exception as error:
        _refused(rec, error, stage)
    T["total"] = time.perf_counter() - t0
    return rec


def run_confirm(name, **args):
    if name == "C1F":
        rec = run_c1_full(**args)
    elif name == "C1":
        rec = run_c1(**args)
    elif name == "C2":
        rec = run_c2(**args)
    else:
        raise KeyError(name)
    rec["environment"] = run_case.environment()
    return _jsonable(rec)


def main():
    name, level, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    rec = run_confirm(name, **CONFIRM_CASES[name][level])
    rec["id"] = f"{name}-{level}"
    out.write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
    print(rec["id"], rec["outcome"], rec.get("gate", ""), round(rec["timing_s"]["total"], 1))


if __name__ == "__main__":
    main()
