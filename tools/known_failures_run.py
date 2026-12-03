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

ROOT = Path(__file__).resolve().parents[1]
LIST = "tests/known_failures.tsv"


def run_tree(command, environment, limit=2700):
    """Exit code, or None after the limit, with the whole process tree killed."""
    process = subprocess.Popen(command, cwd=ROOT, env=environment)
    try:
        return process.wait(timeout=limit)
    except subprocess.TimeoutExpired:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], check=False)
        process.wait()
        return None


def main(argv):
    out = Path(argv[0]).resolve()
    out.mkdir(parents=True)
    files = sorted(path.relative_to(ROOT).as_posix() for path in (ROOT / "tests").rglob("test_*.py"))
    (out / "modules.txt").write_text("\n".join(files) + "\n", encoding="utf-8")
    if "--first-list" in argv:
        base = ["--first-list"]
    else:
        text = subprocess.check_output(["git", "show", f"origin/main:{LIST}"], cwd=ROOT)
        (out / "base.tsv").write_bytes(text)
        base = ["--base-list", str(out / "base.tsv")]
    environment = dict(os.environ, ANYFEM_RUN_QT_TESTS="1", ANYFEM_REQUIRE_SOLID_STACK="1",
                       ANYMESHER_REQUIRE_NATIVE="1", QT_QPA_PLATFORM="offscreen", ANYFEM_TEST_THREADS="1")
    for name in ("PYTEST_ADDOPTS", "ANYFEM_QT_TEST_BACKEND"):
        environment.pop(name, None)
    report = out / "full.xml"
    code = run_tree(
        [sys.executable, "-m", "pytest", "tests", "-q", "-rfE", "-n", "8", "--dist", "loadfile",
         "--continue-on-collection-errors", "-p", "no:cacheprovider", f"--basetemp={out / 'bt'}",
         f"--junitxml={report}"], environment)
    if code not in (0, 1) or not report.is_file():
        print(f"REFUSED: pytest ended with exit {code}")
        return 2
    return subprocess.run(
        [sys.executable, str(ROOT / "tools/known_failures.py"), "--list", str(ROOT / LIST),
         "--modules", str(out / "modules.txt"), *base, str(report)], cwd=ROOT).returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
