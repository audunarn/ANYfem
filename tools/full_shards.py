"""Split the full lane's test modules into shards, and check that the shards add up.

Every ``tests/**/test_*.py`` module is given to exactly one shard.  Recorded times only
balance the shards; a module without one is still assigned.  ``main`` reads the evidence
folders of all shards and fails unless together they are one complete, passing full run.
It uses only the standard library, so the checking job installs nothing.
"""
import argparse
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
SMOKE = "tests/test_qt_workbench.py::test_real_qt_mesh_solve_save_reopen"
_RANK = {"passed": 0, "skipped": 1, "failed": 2}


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


def _rows(path):
    """``(node or None, label, outcome)`` for every JUnit test case."""
    for case in ET.parse(path).getroot().iter("testcase"):
        node = next((prop.get("value") for prop in case.findall("properties/property")
                     if prop.get("name") == "anyfem_original_nodeid"), None)
        outcome = ("failed" if case.find("failure") is not None or case.find("error") is not None
                   else "skipped" if case.find("skipped") is not None else "passed")
        yield node, node or "::".join(filter(None, (case.get("classname"), case.get("name")))), outcome


def verify(folder, root, count):
    """``(summary, problems)`` over every shard evidence folder below ``folder``."""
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
    for index in range(1, count + 1):
        label = f"shard {index}"
        if len(found.get(index, ())) != 1:
            problems.append(f"{label}: " + (f"evidence found {len(found[index])} times" if index in found
                                            else "no evidence"))
            continue
        output, report = found[index][0]
        files = shard_files(root, index, count)
        if report.get("command_selectors") != files:
            problems.append(f"{label}: ran other modules than this checkout assigns to it")
        if report.get("status") != "passed":
            problems.append(f"{label}: status {report.get('status')}")
        try:
            nodes = json.loads((output / "suite-collected.json").read_text(encoding="utf-8"))["selected"]
        except (OSError, ValueError, KeyError):
            problems.append(f"{label}: no collection receipt")
            continue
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
        for node, name, outcome in _rows(output / "pytest.xml"):
            if outcome == "failed":
                failed.append(name)
            if node is None:
                continue
            seen.add(node)
            if _RANK[outcome] >= _RANK[outcomes.get(node, "passed")]:
                outcomes[node] = outcome
        problems.extend(f"{label}: {node} collected but not reported" for node in nodes if node not in seen)
    problems.extend(f"failed: {name}" for name in sorted(set(failed)))
    if outcomes.get(SMOKE) != "passed":
        problems.append(f"required real software Qt smoke did not pass: {SMOKE}")
    summary = {"shards": len(found), "modules": len(modules(root)), "collected": len(owners),
               **{key: sum(value == key for value in outcomes.values()) for key in _RANK},
               "failed_or_error_rows": len(set(failed))}
    return summary, problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="folder holding every shard's uploaded reports")
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    options = parser.parse_args(argv)
    summary, problems = verify(options.folder, options.root, options.count)
    print(json.dumps(summary))
    for problem in problems:
        print(problem)
    print("full lane union: " + ("FAILED" if problems else "complete and passing"))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
