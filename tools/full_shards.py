"""Split the full lane's test modules into shards, and check that the shards add up.

Every ``tests/**/test_*.py`` module is given to exactly one shard.  Recorded times only
balance the shards; a module without one is still assigned.  ``main`` reads the evidence
folders of all shards, and the unsharded collection recorded in the same environment, and
fails unless the shards together are one complete, passing run of that collection.
"""
import argparse
import ast
import json
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SKIPS = "tests/full_lane_expected_skips.tsv"
SMOKE = "tests/test_qt_workbench.py::test_real_qt_mesh_solve_save_reopen"
# One test may have several rows (subtests): any failure wins, then any pass.
_RANK = {"skipped": 0, "passed": 1, "failed": 2}


def modules(root):
    """The modules pytest collects from ``tests`` (``python_files = test_*.py``)."""
    root = Path(root)
    return sorted(path.relative_to(root).as_posix() for path in (root / "tests").rglob("test_*.py"))


def load_weights(root):
    data = json.loads((Path(root) / "tools/full_shard_weights.json").read_text(encoding="utf-8"))
    return data["seconds"], data["default_seconds"]


def partition(names, count, seconds, default):
    """Longest first onto the least loaded shard; each shard keeps path order."""
    loads = [0] * count
    parts = [[] for _ in range(count)]
    for name in sorted(names, key=lambda value: (-seconds.get(value, default), value)):
        target = loads.index(min(loads))
        loads[target] += seconds.get(name, default)
        parts[target].append(name)
    return [sorted(part) for part in parts]


def shard_files(root, index, count):
    """The modules of shard ``index`` (1-based) out of ``count``."""
    if count < 1 or not 1 <= index <= count:
        raise ValueError(f"no shard {index} of {count}")
    files = partition(modules(root), count, *load_weights(root))[index - 1]
    if not files:
        raise ValueError(f"shard {index}/{count} has no test modules")
    return files


def expected_skips(root):
    """``(ID, reason)`` pairs allowed in the hosted full lane; no file allows none.

    The ID is a test, ``test (subtest)`` or, for a module skipped as a whole, its path.
    """
    path = Path(root) / EXPECTED_SKIPS
    if not path.is_file():
        return set()
    return {tuple(line.split("\t", 1)) for line in path.read_text(encoding="utf-8").splitlines()
            if line and not line.startswith("#")}


def _module_skip(row):
    """``(path, reason)`` from a receipt's ``[classname, name, repr of (file, line, reason)]``."""
    name = ".".join(filter(None, row[:2]))
    try:
        reason = ast.literal_eval(row[2])[2]
    except (ValueError, SyntaxError, IndexError, TypeError):
        reason = row[2]
    return name.replace(".", "/") + ".py", " ".join(str(reason).split())


def _rows(path):
    """``(node or None, label, outcome, ordinary, reason)`` for every JUnit test case.

    A row is ordinary when it is the test itself rather than one of its subtests; a
    subtest is labelled with its parent ID followed by its description.
    """
    for case in ET.parse(path).getroot().iter("testcase"):
        node = next((prop.get("value") for prop in case.findall("properties/property")
                     if prop.get("name") == "anyfem_original_nodeid"), None)
        skip = case.find("skipped")
        outcome = ("failed" if case.find("failure") is not None or case.find("error") is not None
                   else "skipped" if skip is not None else "passed")
        name = case.get("name", "")
        label = node or "::".join(filter(None, (case.get("classname"), name)))
        ordinary = node is not None and node.endswith("::" + name)
        if node is not None and not ordinary:
            function = node[node.partition("[")[0].rfind("::") + 2:]  # keeps parameters
            if name.startswith(function + " "):
                label = node + name[len(function):]
        yield node, label, outcome, ordinary, "" if skip is None else " ".join((skip.get("message") or "").split())


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _skips(receipt):
    """Modules skipped as a whole, as ``(path, reason)``."""
    return {_module_skip(row) for row in receipt.get("collection_skips", [])}


def verify(folder, root, count, inventory, *, attempt=None):
    """``(summary, problems)`` over every shard evidence folder below ``folder``.

    ``inventory`` is the evidence folder of the unsharded ``--collect-only`` run.  With
    ``attempt`` (the workflow run attempt) every shard must have run in that attempt, so
    that evidence left by an earlier one is never counted.
    """
    found = {}
    problems = []
    for path in sorted(Path(folder).rglob("run.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        shard = report.get("shard") or {}
        if report.get("profile") != "full" or shard.get("count") != count:
            problems.append(f"not a shard of {count} full-lane evidence: {path}")
            continue
        found.setdefault(shard.get("index"), []).append((path.parent, report))
    for index in sorted(set(found) - set(range(1, count + 1)), key=repr):
        problems.append(f"unknown shard {index}")
    owners = {}
    outcomes = {}
    failed = []
    skipped_modules = set()
    skips = set()
    for index in range(1, count + 1):
        label = f"shard {index}"
        if len(found.get(index, ())) != 1:
            problems.append(f"{label}: " + (f"evidence found {len(found[index])} times" if index in found
                                            else "no evidence"))
            continue
        output, report = found[index][0]
        files = shard_files(root, index, count)
        if attempt is not None and report.get("run_attempt") != attempt:
            problems.append(f"{label}: evidence of run attempt {report.get('run_attempt')}, not {attempt}; "
                            "re-run all jobs")
        try:
            selectors = _load(output / "suite-plan.json")["command_selectors"]
        except (OSError, ValueError, KeyError):
            selectors = None
        if selectors != files:
            problems.append(f"{label}: ran other modules than this checkout assigns to it")
        if report.get("status") != "passed":
            problems.append(f"{label}: status {report.get('status')}")
        try:
            receipt = _load(output / "suite-collected.json")
            nodes = receipt["selected"]
        except (OSError, ValueError, KeyError):
            problems.append(f"{label}: no collection receipt")
            continue
        skipped_modules |= _skips(receipt)
        problems.extend(f"{label}: deselected {node}" for node in receipt.get("deselected", []))
        # A module must show up: with tests, as skipped, or as a collection error.
        shown = {node.split("::", 1)[0] for node in nodes} | {name for name, _ in _skips(receipt)}
        for node in nodes:
            if node.split("::", 1)[0] not in files:
                problems.append(f"{label}: collected {node} outside its modules")
            if node in owners:
                problems.append(f"{label}: {node} already collected by shard {owners[node]}")
            owners[node] = index
        if not (output / "pytest.xml").is_file():
            problems.append(f"{label}: no pytest.xml (deadline or crash)")
            continue
        seen = set()
        collected = set(nodes)
        for node, name, outcome, ordinary, reason in _rows(output / "pytest.xml"):
            if outcome == "failed":
                failed.append(name)
                if node is None:
                    shown.add(name.rsplit("::", 1)[-1].replace(".", "/") + ".py")
            if node is None:
                continue
            if node not in collected:
                problems.append(f"{label}: {node} reported but not collected")
                continue
            if ordinary:
                if node in seen:
                    problems.append(f"{label}: {node} reported twice")
                seen.add(node)
            if outcome == "skipped":
                skips.add((name, reason))
            if _RANK[outcome] >= _RANK[outcomes.get(node, "skipped")]:
                outcomes[node] = outcome
        problems.extend(f"{label}: {node} collected but not reported" for node in nodes if node not in seen)
        problems.extend(f"{label}: {name} contributed no test and was not skipped"
                        for name in files if name not in shown)
    problems.extend(f"failed: {name}" for name in sorted(set(failed)))
    # A skip is coverage not run; each one must be written down.
    problems.extend(f"skipped but not in {EXPECTED_SKIPS}: {name}\t{reason}"
                    for name, reason in sorted((skips | skipped_modules) - expected_skips(root)))
    try:
        report = _load(Path(inventory) / "run.json")
        receipt = _load(Path(inventory) / "suite-collected.json")
        expected = set(receipt["selected"])
        selectors = _load(Path(inventory) / "suite-plan.json")["command_selectors"]
    except (OSError, ValueError, KeyError):
        expected = None
        problems.append("inventory: no unsharded collection evidence")
    if expected is not None:
        problems.extend(f"inventory: deselected {node}" for node in receipt.get("deselected", []))
        if report.get("collect_only") is not True or selectors != ["tests"]:
            problems.append("inventory: not an unsharded collection of tests")
        if report.get("status") != "passed" or not expected:
            problems.append(f"inventory: status {report.get('status')}, {len(expected)} tests")
        problems.extend(f"in the unsharded collection but in no shard: {node}"
                        for node in sorted(expected - set(owners)))
        problems.extend(f"in a shard but not in the unsharded collection: {node}"
                        for node in sorted(set(owners) - expected))
        for name, reason in sorted(skipped_modules ^ _skips(receipt)):
            problems.append("module skipped in only one of the shards and the unsharded collection: "
                            f"{name} ({reason})")
    if outcomes.get(SMOKE) != "passed":
        problems.append(f"required real software Qt smoke did not pass: {SMOKE}")
    summary = {"shards": len(found), "modules": len(modules(root)), "collected": len(owners),
               "unsharded": None if expected is None else len(expected),
               **{key: sum(value == key for value in outcomes.values()) for key in _RANK},
               "failed_or_error_rows": len(set(failed))}
    return summary, problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="folder holding every shard's uploaded reports")
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--inventory", type=Path, required=True,
                        help="evidence folder of the unsharded --collect-only run")
    parser.add_argument("--root", type=Path, default=ROOT)
    options = parser.parse_args(argv)
    summary, problems = verify(options.folder, options.root, options.count, options.inventory,
                               attempt=os.environ.get("GITHUB_RUN_ATTEMPT"))
    print(json.dumps(summary))
    for problem in problems:
        print(problem)
    print("full lane union: " + ("FAILED" if problems else "complete and passing"))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
