"""Run the whole suite as recorded in docs/KNOWN_FAILURES.md, then apply the gate.

Usage: ``python tools/known_failures_run.py <new directory> [--first-list]``.
The directory must not exist, so no earlier record can be read. The gate refuses
a run that was interrupted or left a collected test unrun.
"""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
LIST = "tests/known_failures.tsv"


def run_tree(command, environment, limit=2700):
    """Exit code, or None after the limit, with the process tree killed."""
    process = subprocess.Popen(command, cwd=ROOT, env=environment)
    try:
        return process.wait(timeout=limit)
    except subprocess.TimeoutExpired:
        try:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], check=False, timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            print("taskkill failed; test processes may survive")
        process.kill()
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            print("pytest did not exit after kill")
        return None


def base_arguments(first, out):
    """The list on origin/main; --first-list only while origin/main has none.

    Any git error raises: only a successful, empty listing means "no list".
    """
    present = subprocess.check_output(["git", "ls-tree", "origin/main", "--", LIST], cwd=ROOT).strip()
    if first:
        if present:
            raise SystemExit("REFUSED: origin/main already has the list; --first-list is not allowed")
        return ["--first-list"]
    (out / "base.tsv").write_bytes(subprocess.check_output(["git", "show", f"origin/main:{LIST}"], cwd=ROOT))
    return ["--base-list", str(out / "base.tsv")]


def main(argv):
    out = Path(argv[0]).resolve()
    out.mkdir(parents=True)
    files = sorted(path.relative_to(ROOT).as_posix() for path in (ROOT / "tests").rglob("test_*.py"))
    (out / "modules.txt").write_text("\n".join(files) + "\n", encoding="utf-8")
    base = base_arguments("--first-list" in argv, out)
    environment = dict(os.environ, ANYFEM_RUN_QT_TESTS="1", ANYFEM_REQUIRE_SOLID_STACK="1",
                       ANYMESHER_REQUIRE_NATIVE="1", QT_QPA_PLATFORM="offscreen", ANYFEM_TEST_THREADS="1")
    for name in ("PYTEST_ADDOPTS", "ANYFEM_QT_TEST_BACKEND"):
        environment.pop(name, None)
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(ROOT / "tools"), environment.get("PYTHONPATH")]))
    record = out / "record.json"
    code = run_tree(
        [sys.executable, "-m", "pytest", "tests", "-q", "-rfE", "-n", "8", "--dist", "loadfile",
         "--continue-on-collection-errors", "--maxfail=0", "-p", "no:cacheprovider",
         "-p", "known_failures", f"--known-failures-record={record}",
         f"--basetemp={out / 'bt'}", f"--junitxml={out / 'full.xml'}"], environment)
    if code not in (0, 1) or not record.is_file():
        print(f"REFUSED: pytest ended with exit {code}")
        return 2
    return subprocess.run(
        [sys.executable, str(ROOT / "tools/known_failures.py"), "--list", str(ROOT / LIST),
         "--skips", str(ROOT / "tests/known_skips.txt"), "--modules", str(out / "modules.txt"), *base, str(record)], cwd=ROOT).returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
