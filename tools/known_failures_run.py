"""Run the whole suite as recorded in docs/KNOWN_FAILURES.md, then apply the gate.

Usage: ``python tools/known_failures_run.py <new directory> [--first-list]``.
The directory must not exist, so no earlier result can be read. A chunk that
ends other than "tests passed" or "tests failed" (interrupted, timed out,
killed, nothing collected) stops the run with exit 2 and no verdict.
"""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
LIST = "tests/known_failures.tsv"


def chunks(files, count=4):
    """Consecutive files in roughly equal name bytes (GNU ``split -n l/4``)."""
    size = sum(len(name) + 1 for name in files) // count
    result, position = [[] for _ in range(count)], 0
    for name in files:
        result[min(position // size, count - 1)].append(name)
        position += len(name) + 1
    return result


def run_chunk(command, environment, limit=2700):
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
    environment = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
                       ANYFEM_QT_TEST_BACKEND="software", ANYFEM_RUN_QT_TESTS="1")
    environment.pop("PYTEST_ADDOPTS", None)
    environment.pop("QT_QPA_PLATFORM", None)
    reports = []
    for index, chunk in enumerate(chunks(files)):
        report = out / f"chunk-{index:02d}.xml"
        code = run_chunk(
            [sys.executable, "-m", "pytest", *chunk, "-n", "4", "-q", "-rfE", "-p", "no:cacheprovider",
             "--continue-on-collection-errors", f"--basetemp={out / f'bt-{index:02d}'}",
             f"--junitxml={report}"], environment)
        if code not in (0, 1) or not report.is_file():
            print(f"REFUSED: chunk {index} ended with exit {code}")
            return 2
        reports.append(str(report))
    return subprocess.run(
        [sys.executable, str(ROOT / "tools/known_failures.py"), "--list", str(ROOT / LIST),
         "--modules", str(out / "modules.txt"), *base, *reports], cwd=ROOT).returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
