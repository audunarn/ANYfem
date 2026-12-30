"""Buckling of the plate panels of an example model: mesh, solve, panel stresses, checks with the chosen method.  Prototype.

    python examples/panel_buckling.py large [--method semi-analytical] [--mean] [--out FOLDER]

Models: ``small`` (5 m section), ``large`` (15 m barge with openings), ``60m``, ``tripod``.  Each barge has its own bending
case; a second case has water outside to a draught and the same load on the deck, so that the pressure sides can be seen.
The results are a demonstration of the chain, not a design check: loads are characteristic, the 2010 edition of DNV-RP-C201 is used, and
girders are not checked.  The semi-analytical method can take hours for a whole barge.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

DRAUGHT = {"small": 1.8, "large": 1.8, "60m": 1.4}
COMBINATIONS = {"Bending": (1., 0.), "Bending reversed": (-1., 0.), "Water and deck load": (0., 1.),
                "Bending + water": (1., 1.), "Bending reversed + water": (-1., 1.)}


def model(name):
    """The project, and the load cases to solve."""
    from anyfem.application import examples, tripod_example
    if name == "tripod":
        return tripod_example.floating_tripod(), None
    project = {"small": examples.floating_barge_section, "large": examples.floating_barge_large, "60m": examples.drawing_barge_60m}[name]()
    from anygeometry import EntityRef
    from anyfem.model.attributes import LoadCase, Pressure
    depth = 1025. * 9.81 * DRAUGHT[name]
    faces = {project.geometry.sheets[sheet].name: [project.geometry.face_uses[use].face_id for use in project.geometry.sheets[sheet].face_use_ids]
             for sheet in project.geometry.sheets}
    case = LoadCase("Water and deck load")
    for plate, up in (("Bottom", 1.), ("Deck", -1.)):
        for face in faces[plate]:
            normal = float(project.geometry.faces[face].surface.normal[2])
            case.pressures.append(Pressure(EntityRef("face", face), up * normal * depth))
    project.load_cases[case.name] = case
    return project, (next(iter(project.load_cases)), case.name)


class Clock:
    def __init__(self):
        self.times, self._start = {}, time.process_time()

    def __call__(self, name):
        now = time.process_time()
        self.times[name], self._start = round(now - self._start, 3), now
        print(f"  {name:44s}{self.times[name]:9.2f} s", flush=True)


def run(name, *, method="rp-c201", variation=True, solve=True, for_buckling=False):
    from anyfem.panel_buckling import MembraneOperator, check_panels, combined, panel_frames, solution_loads
    from anyfem.panel_own_bending import without_own_bending
    from anyfem.solve.run import solve_linear_static_many
    clock = Clock()
    project, cases = model(name)
    clock("model")
    mesh = project.generate_mesh(mesh_for_buckling=for_buckling)
    clock("mesh, with panels")
    if for_buckling:
        print("  mesh for buckling:", project._last_mesh_execution["mesh_for_buckling"])
    found, frames = mesh._anyfem_panels, None
    if found is None or found.problem:
        raise SystemExit(f"no panels: {found and found.problem}")
    frames = panel_frames(project, found)
    made = dict(project=project, mesh=mesh, found=found, frames=frames, clock=clock)
    if not solve or cases is None:
        return made
    solution = solve_linear_static_many(project, mesh=mesh, load_cases=cases, load_tolerance=None)
    clock(f"solve, {len(cases)} load cases")
    operator = MembraneOperator(solution.built, found, frames)
    clock("membrane operator, once per solve")
    loads = solution_loads(operator, found, frames, solution.shapes, mesh)
    clock(f"panel stresses, {len(cases)} load cases")
    loads = without_own_bending(operator, found, frames, solution.shapes, loads, mesh)
    clock("the stiffeners' own bending taken out, one more solution")
    together = combined(loads, list(COMBINATIONS.values()))
    results = check_panels(project, found, frames, together, method=method, variation=variation)
    clock(f"checks, {len(COMBINATIONS)} combinations")
    return made | dict(solution=solution, operator=operator, loads=loads, combined=together, results=results, method=method)


def report(made, folder, name):
    from anyfem.application.panel_check import all_warnings
    from anyfem.panel_check_methods import METHODS
    project, found, names = made["project"], made["found"], list(COMBINATIONS)
    rows = []
    for number, (panel, results) in enumerate(zip(found.panels, made["results"])):
        checked = [item for item in results if item.use is not None]
        worst = max(checked, key=lambda item: item.use) if checked else None      # of the combinations that could be checked
        refused = next((item for item in results if item.use is None), None)
        plate = panel.cells[0]
        rows.append({"panel": number, "plate": plate[0], "cell": plate[1], "length m": panel.length, "width m": panel.width,
                     "thickness mm": None if panel.thickness is None else panel.thickness * 1e3, "elements": len(found.elements[number]),
                     "method": METHODS[made["method"]], "usage factor": None if worst is None else worst.use,
                     "reliable": "" if worst is None else "NO: see warnings" if worst.uncertain else "", "governing check": "" if worst is None else worst.governs,
                     "load": "" if worst is None else names[worst.case], **({} if worst is None else worst.inputs),
                     "refused": "" if refused is None else ("" if worst is None else f"{names[refused.case]}: ") + "; ".join(refused.reasons), "notes": "" if worst is None else "; ".join(worst.notes),
                     "warnings": "; ".join(all_warnings(results, names, worst)), "warned in other loads": sum(bool(item.warnings) for item in checked if item is not worst),
                     "edition": (worst or refused).edition, "beta": worst.beta if worst else ""})
    keys = list(dict.fromkeys(key for row in rows for key in row))
    named = name if made["method"] == "rp-c201" else f"{name}-{made['method']}"
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{named}-panels.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, keys)
        writer.writeheader()
        writer.writerows(rows)
    checked = [row for row in rows if row["usage factor"] is not None]
    print(rows[0]["method"], "-", rows[0]["edition"])
    print("beta of the twisting of stiffeners:", ", ".join(f"{beta} ({count})" for beta, count in Counter(row["beta"] for row in rows if row["beta"]).most_common()))
    print(f"{len(rows)} panels: {len(checked)} checked ({sum(bool(row['refused']) for row in checked)} not in every combination), "
          f"{len(rows) - len(checked)} refused")
    for reason, count in Counter(row["refused"] for row in rows if row["refused"]).most_common():
        print(f"  refused {count:4d}: {reason}")
    print(f"warnings: {sum(bool(row['warnings'] or row['warned in other loads']) for row in rows)} panels")
    for text, count in Counter(text.split(":")[0] for results in made["results"] for text in
                               {text.split(":")[0] for item in results for text in item.warnings}).most_common():
        print(f"  warned {count:4d}: {text}")
    from anyfem.panel_buckling import ESTIMATED
    estimated = sum(any(ESTIMATED in item.notes for item in results) for results in made["results"])
    if estimated:
        print(f"{ESTIMATED}: {estimated} panels")
    if checked:
        use = np.array([row["usage factor"] for row in checked])
        print(f"usage factor: highest {use.max():.3f}, median {np.median(use):.3f}, above 1: {(use > 1).sum()}")
        for row in sorted(checked, key=lambda row: -row["usage factor"])[:5]:
            print(f"  panel {row['panel']:4d} on plate {row['plate']}: {row['usage factor']:.3f}{' NOT RELIABLE' * (row['reliable'][:2] == 'NO')}  {row['governing check']}  ({row['load']})")
    (folder / f"{named}-times.json").write_text(json.dumps(made["clock"].times, indent=1), encoding="utf-8")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=("small", "large", "60m", "tripod"))
    parser.add_argument("--method", choices=("rp-c201", "semi-analytical"), default="rp-c201")
    parser.add_argument("--mean", action="store_true", help="use only the mean stress of each panel, for comparison")
    parser.add_argument("--mesh-for-buckling", action="store_true", help="two rows of elements each way in every panel that can be checked")
    parser.add_argument("--out", type=Path, default=Path("panel-buckling-results"))
    options = parser.parse_args()
    warnings.simplefilter("ignore")
    print(f"{options.model} (processor time)")
    made = run(options.model, method=options.method, variation=not options.mean, for_buckling=options.mesh_for_buckling)
    if "results" in made:
        report(made, options.out, options.model)
    else:
        reasons = Counter((panel.unclear + panel.refused or ("ready",))[0] for panel in made["found"].panels)
        print(f"{len(made['found'].panels)} panels:", *(f"\n  {count:4d}: {reason}" for reason, count in reasons.most_common()))
        print("elements not proved:", Counter(filter(None, made["found"].reasons)))


if __name__ == "__main__":
    main()
