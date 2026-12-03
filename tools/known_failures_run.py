"""Run the whole suite as recorded in docs/KNOWN_FAILURES.md, then apply the gate.

Usage: ``python tools/known_failures_run.py <new directory> [--first-list]``.
The directory must not exist, so no earlier result can be read. A run that
ends other than "tests passed" or "tests failed" (interrupted, timed out,
killed, nothing collected) stops the run with exit 2 and no verdict.
"""
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import known_failures as gate

ROOT = Path(__file__).resolve().parents[1]
LIST = "tests/known_failures.tsv"


def run_tree(command, environment, limit=2700):
    """Exit code, or None after the limit, with the whole process tree killed."""
    process = subprocess.Popen(command, cwd=ROOT, env=environment)
    try:
        return process.wait(timeout=limit)
    except subprocess.TimeoutExpired:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], check=False)
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            process.kill()
        return None


def base_arguments(first, out):
    """The list on origin/main; --first-list only while origin/main has none."""
    subprocess.check_call(["git", "rev-parse", "--quiet", "--verify", "origin/main"], cwd=ROOT,
                          stdout=subprocess.DEVNULL)
    present = subprocess.run(["git", "cat-file", "-e", f"origin/main:{LIST}"], cwd=ROOT,
                             stderr=subprocess.DEVNULL).returncode == 0
    if first:
        if present:
            raise SystemExit("REFUSED: origin/main already has the list; --first-list is not allowed")
        return ["--first-list"]
    (out / "base.tsv").write_bytes(subprocess.check_output(["git", "show", f"origin/main:{LIST}"], cwd=ROOT))
    return ["--base-list", str(out / "base.tsv")]


def skipped_whole(module, out, environment):
    """True when the file alone only skips at collection (xdist reports one such skip per reason)."""
    report = out / (Path(module).stem + "-alone.xml")
    code = run_tree([sys.executable, "-m", "pytest", module, "-q", "-p", "no:cacheprovider",
                     f"--junitxml={report}"], environment, limit=600)
    if code != 5 or not report.is_file():
        return False
    cases = list(ET.parse(report).getroot().iter("testcase"))
    return bool(cases) and all(case.find("skipped") is not None and not case.get("classname") for case in cases)


def main(argv):
    out = Path(argv[0]).resolve()
    out.mkdir(parents=True)
    files = sorted(path.relative_to(ROOT).as_posix() for path in (ROOT / "tests").rglob("test_*.py"))
    base = base_arguments("--first-list" in argv, out)
    environment = dict(os.environ, ANYFEM_RUN_QT_TESTS="1", ANYFEM_REQUIRE_SOLID_STACK="1",
                       ANYMESHER_REQUIRE_NATIVE="1", QT_QPA_PLATFORM="offscreen", ANYFEM_TEST_THREADS="1")
    for name in ("PYTEST_ADDOPTS", "ANYFEM_QT_TEST_BACKEND"):
        environment.pop(name, None)
    report = out / "full.xml"
    code = run_tree(
        [sys.executable, "-m", "pytest", "tests", "-q", "-rfE", "-n", "8", "--dist", "loadfile",
         "--continue-on-collection-errors", "--maxfail=0", "-p", "no:cacheprovider", f"--basetemp={out / 'bt'}",
         f"--junitxml={report}"], environment)
    if code not in (0, 1) or not report.is_file():
        print(f"REFUSED: pytest ended with exit {code}")
        return 2
    reported = {node.split("::", 1)[0] for node in gate.outcomes([report], ROOT)}
    for module in sorted(set(files) - reported):
        if skipped_whole(module, out, environment):
            print(f"skipped at collection: {module}")
            files.remove(module)
    (out / "modules.txt").write_text("\n".join(files) + "\n", encoding="utf-8")
    return subprocess.run(
        [sys.executable, str(ROOT / "tools/known_failures.py"), "--list", str(ROOT / LIST),
         "--modules", str(out / "modules.txt"), *base, str(report)], cwd=ROOT).returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
