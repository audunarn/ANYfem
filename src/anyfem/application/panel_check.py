"""The buckling check of the plate panels of a solved result: which loads, the calculation in a worker process, its table and export.

The method is a choice of the user (``Project.panel_check_method``).  Every run knows its method, and so does every row of its table: a run
of one method is never shown as the result of the other, and a panel that the chosen method refuses stays refused.
"""
from __future__ import annotations

import csv
import io
import math
import time
import weakref
from dataclasses import dataclass
from importlib.util import find_spec

from ..commands import Command
from ..panel_check_methods import METHODS

__all__ = ["METHODS", "MATERIAL_FACTOR", "KeptCheck", "PanelCheckError", "PanelCheckProgress", "PanelCheckRun", "SetPanelCheckMethod", "calculate", "information_lines", "load_choices", "panel_rows",
           "payload_of", "require_panel_check", "rows_as_csv", "shown_use", "why_out_of_date"]

MATERIAL_FACTOR = 1.15
NO_PANELS = ("the mesh of this result does not know its plate panels: make a new mesh of the whole model and solve again (a saved or an "
             "imported mesh, and one that was made anew in a part, have none)")


class PanelCheckError(ValueError):
    """Why no panel can be checked."""


class SetPanelCheckMethod(Command):
    """Choose the method of the panel check; meshes and results stay."""

    label = "method of the panel buckling check"

    def __init__(self, method):
        if method not in METHODS:
            raise ValueError(f"unknown method of the panel check: {method!r}")
        self.method, self._before = method, None

    def do(self, project):
        self._before = project.panel_check_method
        project.panel_check_method = self.method

    def undo(self, project):
        project.panel_check_method = self._before


def require_panel_check():
    """ANYbuckling is optional; say what to install."""
    if find_spec("anybuckling") is None:
        raise PanelCheckError("the panel buckling check needs ANYbuckling: install ANYfem[buckling]")
    if find_spec("anybuckling.panels") is None:
        raise PanelCheckError("the panel buckling check needs a newer ANYbuckling: install ANYfem[buckling]")


@dataclass(frozen=True)
class PanelCheckProgress:
    """How far a check is.  Only such a record travels from the worker process as it is."""
    message: str
    fraction: float


def _listed(names) -> str:
    """Names of loads in one line; one with a comma or a quote is quoted."""
    return ", ".join(repr(name) if set(name) & set(",'\"") else name for name in names)


def all_warnings(results, loads, worst) -> tuple[str, ...]:
    """The warnings of a panel's worst load, then those of its other loads with the names of the loads."""
    found, others = () if worst is None else tuple(worst.warnings), {}
    for item in results:
        for text in () if item is worst or item.use is None else item.warnings:
            others.setdefault(text, []).append(loads[item.case])
    return found + tuple(f"also in {_listed(names)}: {text.partition(':')[0]}" if text in found else f"in {_listed(names)}: {text}"
                         for text, names in others.items())


@dataclass(frozen=True)
class PanelCheckRun:
    """The results of one method, for one solution and a list of loads."""
    method: str                             # of METHODS
    loads: tuple[str, ...]
    factors: tuple[tuple[float, ...], ...]  # of every solved case, for each of the loads
    panels: tuple[dict, ...]                # plate, cell, length, width and thickness [m] of each panel
    elements: tuple[tuple[int, ...], ...]   # its elements in the mesh of the result
    results: tuple[tuple, ...]              # PanelResult per panel and load
    seconds: float = 0.
    edition: str = ""                       # as ANYbuckling names it

    @property
    def title(self) -> str:
        """The method and its edition: ``DNV-RP-C201, October 2010``."""
        return ", ".join(filter(None, (METHODS[self.method], self.edition.partition(", ")[2])))

    @property
    def load_names(self) -> str:
        """All loads in one line."""
        return _listed(self.loads)

    def worst(self, number):
        """The highest usage factor of a panel's calculated loads, or None."""
        return max((item for item in self.results[number] if item.use is not None), key=lambda item: item.use, default=None)

    def refused(self, number):
        """The first load that is refused for the panel, or None."""
        return next((item for item in self.results[number] if item.use is None), None)

    def warnings(self, number) -> tuple[str, ...]:
        return all_warnings(self.results[number], self.loads, self.worst(number))


@dataclass(frozen=True)
class KeptCheck:
    """A run and what it belongs to."""
    run: PanelCheckRun
    document: str
    job: str
    solution: object                        # weak reference

    @classmethod
    def of(cls, run, project, job, solution):
        return cls(run, str(project.document_id), str(job), weakref.ref(solution))


def why_out_of_date(app, kept) -> list[str]:
    """Why a check is not one of what is active in the program at this moment; empty if it is.

    Everything that shows, draws or exports a check asks this at the time that it does so.
    """
    project, run, why = app.project, kept.run, []
    if run.method != project.panel_check_method:
        why.append(f"calculated with {run.title}, and {METHODS[project.panel_check_method]} is chosen now")
    job, solution = project.jobs.get(kept.job), app.solutions.get(kept.job)
    if (str(project.document_id), str(app.active_job_id or "")) != (kept.document, kept.job):
        why.append("another result is active now")
    elif solution is None or solution is not kept.solution():
        why.append("the result was replaced or closed after the check")
    elif not set(zip(run.loads, run.factors)) <= set(load_choices(solution, project)):
        why.append("other loads or factors are chosen now")
    if job is None or app._job_is_stale(job):
        why.append("the model or the mesh was changed after the solution")
    return why


def _shapes(solution):
    from ..post.results import LinearBatchSolution, LinearSolution
    if type(solution) is LinearBatchSolution:
        return tuple(solution.shapes), tuple(solution.case_names)
    if type(solution) is LinearSolution:
        case = solution.built.load_case
        return (solution,), (str(getattr(case, "name", "") or "load case"),)
    raise PanelCheckError("the panel check needs a result of Linear static or Batch linear static")


COMBINATION = " (combination)"              # after the name of each


def load_choices(solution, project=None) -> tuple:
    """``(name, factor of every solved case)``: each solved case, and each combination that is made of them.

    A load case and a combination can have the same name, and a load case can be solved twice: each choice has a name of its own, the
    same everywhere, that differs from the others in more than spaces.  Only solved load cases are parts of a combination.

    The combinations are those of ``project``, so that one which was made or changed after the solution counts; else of the submitted model.
    """
    solved, names = _shapes(solution)
    project, plain = project or solved[0].built.project, lambda name: " ".join(name.split())
    combined = len(solved) == 1 and solved[0].built.combination is not None
    cases = [plain(name) for name in names]
    choices, taken = [], {name for name in cases if cases.count(name) == 1 and not combined}

    def choice(name, factors, mark=""):
        name += mark
        while mark and plain(name) in taken:
            name += mark
        taken.add(plain(name))
        choices.append((name, factors))
    for at, name in enumerate(names):
        many = cases.count(plain(name))
        choice(name, tuple(float(at == other) for other in range(len(names))),
               COMBINATION if combined else f" ({cases[:at].count(plain(name)) + 1} of {many})" if many > 1 else "")
    for name, combination in () if combined else project.combinations.items():
        factors = combination.factors
        if all(names.count(case) == 1 for case in factors):         # each of its cases is solved once
            choice(name, tuple(float(factors.get(case, 0.)) for case in names), COMBINATION)
    return tuple(choices)


def payload_of(solution) -> bytes:
    """The solution as bytes for the worker process."""
    from ..job_process import dumps
    from ..result_transport import encode_result
    _shapes(solution)
    return dumps(encode_result(solution, verify=False))


def calculate(*, payload, loads, method, project=None, progress=None, cancellation_token=None) -> PanelCheckRun:
    """Runs in the worker process.  ``loads`` are some of :func:`load_choices`; ``project`` is not used: the solution has the submitted one."""
    from ..job_process import _is_cancelled, loads as read
    from ..panel_buckling import MembraneOperator, _of_anybuckling, check_panels, combined, panel_frames, solution_loads
    from ..panel_own_bending import without_own_bending
    from ..result_transport import decode_result
    require_panel_check()

    def say(fraction, text):
        if _is_cancelled(cancellation_token):
            raise RuntimeError("the panel check was cancelled")
        if progress is not None:
            progress(PanelCheckProgress(text, float(fraction)))

    began = time.perf_counter()
    say(0., "Reading the result")
    solution = decode_result(read(payload))
    solved, _names = _shapes(solution)
    built = solved[0].built
    mesh, model = built.mesh, built.project
    found = getattr(mesh, "_anyfem_panels", None)
    if found is None:
        raise PanelCheckError(NO_PANELS)
    if found.problem:
        raise PanelCheckError(f"the mesh of this result has no plate panels: {found.problem}")
    if not loads:
        raise PanelCheckError("choose at least one load")
    frames = panel_frames(model, found)
    say(.02, "Stresses of the panels")
    operator = MembraneOperator(built, found, frames)
    stresses = solution_loads(operator, found, frames, solved, mesh)
    say(.06, "Bending of the stiffeners under pressure")
    stresses = without_own_bending(operator, found, frames, solved, stresses, mesh)
    stresses = combined(stresses, [factors for _name, factors in loads])
    say(.10, "Checking the panels")
    results = check_panels(model, found, frames, stresses, method=method, material_factor=MATERIAL_FACTOR,
                           progress=lambda done, count: say(.1 + .9 * done / count, f"{METHODS[method]}: panel {done + 1} of {count}"))
    say(1., "Done")
    panels = tuple({"plate": panel.cells[0][0], "cell": panel.cells[0][1], "length": panel.length, "width": panel.width,
                    "thickness": panel.thickness} for panel in found.panels)
    return PanelCheckRun(method, tuple(name for name, _factors in loads), tuple(tuple(factors) for _name, factors in loads), panels, tuple(tuple(own) for own in found.elements), results,
                         time.perf_counter() - began, _of_anybuckling(method)[1])


def panel_rows(run) -> list[dict]:
    """One row per panel: its worst load, or why it is refused.  Stresses in MPa, compression positive."""
    rows = []
    for number, (panel, results) in enumerate(zip(run.panels, run.results)):
        worst, refused = run.worst(number), run.refused(number)
        some = worst or refused
        rows.append({
            "panel": number, "plate": panel["plate"], "cell": panel["cell"], "length m": panel["length"], "width m": panel["width"],
            "thickness mm": None if panel["thickness"] is None else panel["thickness"] * 1e3, "elements": len(run.elements[number]),
            "method": METHODS[run.method], "usage factor": None if worst is None else worst.use,
            "reliable": "" if worst is None else "NO: see warnings" if worst.uncertain else "", "governing check": "" if worst is None else worst.governs,
            "load": "" if worst is None else run.loads[worst.case], **({} if worst is None else worst.inputs),
            "refused": "" if refused is None else ("" if worst is None else f"{run.loads[refused.case]}: ") + "; ".join(refused.reasons),
            "notes": "" if worst is None else "; ".join(worst.notes), "warnings": "; ".join(run.warnings(number)),
            "warned in other loads": sum(bool(item.warnings) for item in results if item.use is not None and item is not worst),
            "edition": "" if some is None else some.edition, "beta": "" if worst is None else worst.beta,
            **({} if worst is None or not worst.information else {"for information only": "; ".join(information_lines(worst))})})
    return rows


def information_lines(result) -> tuple[str, ...]:
    """Usage factors of other standards, which do not count, in words."""
    return tuple(f"{name}: {'no value' if use is None else shown_use(use)}" for name, use in result.information.items())


def rows_as_csv(rows) -> str:
    keys = list(dict.fromkeys(key for row in rows for key in row))
    made = io.StringIO()
    writer = csv.DictWriter(made, keys, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return made.getvalue()


def shown_use(use, uncertain=False) -> str:
    """A usage factor for the table; one above 1 is never shown as 1, and one that is not to be relied on says so."""
    if use is None:
        return "refused"
    if uncertain:
        return f"{shown_use(use)} NOT RELIABLE"
    if math.isinf(use):
        return "no resistance"
    return "1.001" if 1 < use < 1.0005 else f"{use:.3f}"
