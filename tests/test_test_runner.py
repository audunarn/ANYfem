"""Execution boundaries and evidence integrity for the development runner."""
import ast
import importlib.util
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("test_anyfem_runner", ROOT / "tools/test_anyfem.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)

def _completed_receipt(log, environment):
    import xml.etree.ElementTree as ET
    from tools.test_suite_plan import manifest
    if 'ANYFEM_SUITE_PROFILE' not in environment:return
    profile=environment['ANYFEM_SUITE_PROFILE']
    existing=(ET.parse(log.with_name('pytest.xml')).find('testsuite')
              if log.with_name('pytest.xml').exists() else ET.Element('testsuite',tests='1'))
    count=int(existing.get('tests','1'));skipped=int(existing.get('skipped','0'))
    node=('tests/test_qt_workbench.py::test_real_qt_mesh_solve_save_reopen' if profile in {'quick','full','qt'} else 'tests/test_license_policy.py::test_synthetic')
    data=manifest([node] if count else [],'full')
    data.update(profile=profile,suite_root=str(ROOT.resolve()),collection_owner_pid=os.getpid(),collection_errors=0,collection_skips=[])
    log.with_name('suite-collected.json').write_text(json.dumps(data))
    root=ET.Element('testsuites');suite=ET.SubElement(root,'testsuite',tests=str(count),failures='0',errors='0',skipped=str(skipped))
    path,name=node.split('::');case=ET.SubElement(suite,'testcase',classname=path[:-3].replace('/','.'),name=name)
    props=ET.SubElement(case,'properties');ET.SubElement(props,'property',name='anyfem_original_nodeid',value=node)
    if skipped:ET.SubElement(case,'skipped')
    ET.ElementTree(root).write(log.with_name('pytest.xml'))




def test_deadline_retires_real_owned_tree_and_preserves_partial_output(tmp_path):
    log = tmp_path / 'pytest.log'
    command = [sys.executable, '-c',
               "import subprocess,sys,time;print('partial-before-timeout',flush=True);"
               "subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)']);time.sleep(60)"]
    start = time.monotonic()
    with pytest.raises(TimeoutError, match='deadline'):
        runner.execute(command, log, dict(os.environ, ANYFEM_TEST_TIMEOUT_SECONDS='1'))
    assert time.monotonic() - start < 15
    assert 'partial-before-timeout' in log.read_text()


@pytest.mark.skipif(os.name == 'nt', reason='POSIX inherited pipe regression')
def test_exited_posix_parent_retires_descendant_holding_output(tmp_path):
    start = time.monotonic()
    command = [sys.executable, '-c',
               "import subprocess,sys;print('parent-exited',flush=True);"
               "subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'])"]
    assert runner.execute(command, tmp_path/'pytest.log', dict(os.environ, ANYFEM_TEST_TIMEOUT_SECONDS='10')) == 0
    assert time.monotonic()-start < 5


@pytest.mark.parametrize('damage', ['missing','hash','union','duplicate','qt_skip'])
def test_passing_exit_cannot_hide_incomplete_receipt_or_qt(tmp_path, damage):
    log=tmp_path/'pytest.log';_completed_receipt(log, {'ANYFEM_SUITE_PROFILE':'quick'})
    assert runner.validate_run_receipt(tmp_path,'quick')['executed']==1
    receipt=tmp_path/'suite-collected.json'
    if damage=='missing':receipt.unlink()
    elif damage=='hash':
        data=json.loads(receipt.read_text());data['inventory_sha256']='bad';receipt.write_text(json.dumps(data))
    else:
        import xml.etree.ElementTree as ET
        tree=ET.parse(tmp_path/'pytest.xml');case=next(tree.iter('testcase'))
        if damage=='union':case.find('properties/property').set('value','tests/test_unknown.py::test_other')
        elif damage=='duplicate':
            import copy
            tree.find('testsuite').append(copy.deepcopy(case))
        else:ET.SubElement(case,'skipped')
        tree.write(tmp_path/'pytest.xml')
    with pytest.raises((RuntimeError,OSError)):
        runner.validate_run_receipt(tmp_path,'quick')


def test_associated_subtest_rows_preserve_original_union_and_reject_replays(tmp_path):
    import copy
    import xml.etree.ElementTree as ET
    _completed_receipt(tmp_path/'pytest.log',{'ANYFEM_SUITE_PROFILE':'unit'})
    tree=ET.parse(tmp_path/'pytest.xml');case=next(tree.iter('testcase'))
    child=copy.deepcopy(case);child.set('name',case.get('name')+' (x=1)');tree.find('testsuite').append(child)
    tree.find('testsuite').set('tests','2')
    tree.write(tmp_path/'pytest.xml')
    node=case.find('properties/property').get('value')
    (tmp_path/'suite-subtests.json').write_text(json.dumps([dict(nodeid=node,description='(x=1)',ordinal=0,outcome='passed')]))
    assert runner.validate_run_receipt(tmp_path,'unit')['selected']==1
    tree.find('testsuite').append(copy.deepcopy(child));tree.write(tmp_path/'pytest.xml')
    with pytest.raises(RuntimeError,match='duplicate associated subtest'):
        runner.validate_run_receipt(tmp_path,'unit')


@pytest.mark.parametrize('damage',[None,'event','counter','parent'])
def test_native_passing_subtest_omission_binds_ledger_parent_and_counters(tmp_path,damage):
    import xml.etree.ElementTree as ET
    _completed_receipt(tmp_path/'pytest.log',{'ANYFEM_SUITE_PROFILE':'unit'})
    tree=ET.parse(tmp_path/'pytest.xml');parent=next(tree.iter('testcase'))
    node=parent.find('properties/property').get('value')
    events=[dict(nodeid=node,description='(x=1)',ordinal=0,outcome='passed')]
    tree.find('testsuite').set('tests','2')
    if damage=='event':events=[]
    elif damage=='counter':tree.find('testsuite').set('tests','1')
    elif damage=='parent':tree.find('testsuite').remove(parent)
    tree.write(tmp_path/'pytest.xml')
    (tmp_path/'suite-subtests.json').write_text(json.dumps(events))
    if damage is None:
        assert runner.validate_run_receipt(tmp_path,'unit')['selected']==1
    else:
        with pytest.raises(RuntimeError):runner.validate_run_receipt(tmp_path,'unit')


def test_skipped_subtest_requires_its_row_and_reason(tmp_path):
    import copy
    import xml.etree.ElementTree as ET
    _completed_receipt(tmp_path/'pytest.log',{'ANYFEM_SUITE_PROFILE':'unit'})
    tree=ET.parse(tmp_path/'pytest.xml');parent=next(tree.iter('testcase'))
    node=parent.find('properties/property').get('value')
    events=[dict(nodeid=node,description='(x=1)',ordinal=0,outcome='skipped')]
    tree.find('testsuite').set('tests','2');tree.find('testsuite').set('skipped','1')
    tree.write(tmp_path/'pytest.xml');(tmp_path/'suite-subtests.json').write_text(json.dumps(events))
    with pytest.raises(RuntimeError,match='incomplete associated skipped'):
        runner.validate_run_receipt(tmp_path,'unit')
    child=copy.deepcopy(parent);child.set('name',parent.get('name')+' (x=1)')
    ET.SubElement(child,'skipped',message='native subtest skip')
    tree.find('testsuite').append(child);tree.write(tmp_path/'pytest.xml')
    assert runner.validate_run_receipt(tmp_path,'unit')['selected']==1


def test_owned_windows_spawn_waits_for_assignment_before_go(monkeypatch, tmp_path):
    from tools import _owned_test_process as owned
    calls = []
    class Process:
        _handle = 123
        pid = 456
        stdout = None
        def kill(self): calls.append("kill")
        def wait(self, timeout=None): return 0
    monkeypatch.setattr(owned, "_create_kill_on_close_job", lambda: "job")
    def assign(job, process):
        assert not list(tmp_path.rglob("GO"))
        calls.append((job, process._handle))
    monkeypatch.setattr(owned, "_assign_owned_process", assign)
    monkeypatch.setattr(owned.subprocess, "Popen", lambda argv, **kw: calls.append(argv) or Process())
    replace = owned.os.replace
    def publish(pending, gate):
        # The actual bootstrap argv pins this fixture's one GO destination.
        if not calls or Path(gate) != Path(calls[0][5]):
            return replace(pending, gate)
        assert pending.name == "GO.pending" and pending.read_text() == "GO"
        assert not gate.exists(), "GO must not be visible before its complete contents"
        calls.append("publish complete GO")
        replace(pending, gate)
    monkeypatch.setattr(owned.os, "replace", publish)
    process = owned.start_windows_process([sys.executable, "-c", "pass"],
                                         cwd=ROOT, env=os.environ.copy(), gate_root=tmp_path)
    assert calls[0][1:3] == ["-I", "-S"]
    assert calls[1] == ("job", 123)
    assert calls[2] == "publish complete GO"
    assert process._gate.exists()
    # This unit uses no native Job; disposal is covered by real-child controls.
    process._directory.cleanup()


def test_owned_windows_assignment_failure_never_releases_go(monkeypatch, tmp_path):
    from tools import _owned_test_process as owned
    calls = []
    class Process:
        _handle = 123
        pid = 456
        def kill(self): calls.append("kill")
        def wait(self, timeout=None): calls.append(("wait", timeout)); return 1
    monkeypatch.setattr(owned, "_create_kill_on_close_job", lambda: "job")
    def refuse(*args): raise OSError("assignment refused")
    monkeypatch.setattr(owned, "_assign_owned_process", refuse)
    monkeypatch.setattr(owned, "_retire_job", lambda job: calls.append(("retire", job)))
    monkeypatch.setattr(owned.subprocess, "Popen", lambda argv, **kw: Process())
    with pytest.raises(OSError, match="assignment refused"):
        owned.start_windows_process([sys.executable, "-c", "pass"],
                                    cwd=ROOT, env=os.environ.copy(), gate_root=tmp_path)
    assert "kill" in calls and ("wait", 5) in calls
    assert not list(tmp_path.rglob("GO"))


@pytest.mark.parametrize("exit_code", [0, 7])
def test_owned_bootstrap_preserves_real_exit_environment_and_cwd(tmp_path, exit_code):
    record = tmp_path / "child.json"
    command = [sys.executable, "-c",
               "import os,sys,json;from pathlib import Path;"
               "Path(sys.argv[1]).write_text(json.dumps([os.getcwd(),os.environ['OWNED_SENTINEL']]));"
               "sys.exit(int(sys.argv[2]))", str(record), str(exit_code)]
    env = dict(os.environ, OWNED_SENTINEL="unchanged child environment")
    process = runner.start_owned_process(command, cwd=tmp_path, env=env,
                                         gate_root=tmp_path, start_new_session=os.name != "nt")
    try:
        assert process.wait(timeout=10) == exit_code
        assert json.loads(record.read_text()) == [str(tmp_path), env["OWNED_SENTINEL"]]
    finally:
        runner.stop_owned_process(process)


def test_owned_bootstrap_go_deadline_never_launches_child(tmp_path):
    from tools import _owned_test_process as owned
    marker = tmp_path / "must-not-exist"
    (tmp_path / "GO.pending").write_text("G")
    command = [sys.executable, "-c", "from pathlib import Path;import sys;Path(sys.argv[1]).touch()", str(marker)]
    result = subprocess.run([sys.executable, "-I", "-S", str(Path(owned.__file__)),
                             "--bootstrap", str(tmp_path / "GO"), "0.05", json.dumps(command)],
                            capture_output=True, text=True, timeout=5)
    assert result.returncode == 125
    assert "GO deadline expired" in result.stderr
    assert not marker.exists()


def test_owned_job_query_failure_is_error_and_close_backstop(monkeypatch):
    from tools import _owned_test_process as owned
    calls = []
    kernel = SimpleNamespace(TerminateJobObject=lambda *args: calls.append("terminate") or True,
                             CloseHandle=lambda *args: calls.append("close") or True)
    monkeypatch.setattr(owned, "_windows_kernel32", lambda: kernel)
    def fail(job): calls.append("query"); raise OSError("query failed")
    monkeypatch.setattr(owned, "_windows_job_active_processes", fail)
    with pytest.raises(OSError, match="query failed"):
        owned._retire_job("owned job")
    assert calls == ["terminate", "query", "close"]


def test_owned_job_checks_empty_before_closing(monkeypatch):
    from tools import _owned_test_process as owned
    calls = []
    counts = iter([2, 1, 0])
    kernel = SimpleNamespace(TerminateJobObject=lambda *args: calls.append("terminate") or True,
                             CloseHandle=lambda *args: calls.append("close") or True)
    monkeypatch.setattr(owned, "_windows_kernel32", lambda: kernel)
    monkeypatch.setattr(owned, "_windows_job_active_processes", lambda job: calls.append("query") or next(counts))
    monkeypatch.setattr(owned.time, "sleep", lambda delay: None)
    owned._retire_job("owned job")
    assert calls == ["terminate", "query", "query", "query", "close"]


def test_owned_job_nonempty_deadline_is_error(monkeypatch):
    from tools import _owned_test_process as owned
    calls = []
    ticks = iter([0, 6])
    monkeypatch.setattr(owned, "_windows_kernel32", lambda: SimpleNamespace(
        TerminateJobObject=lambda *args: True,
        CloseHandle=lambda *args: calls.append("close") or True))
    monkeypatch.setattr(owned, "_windows_job_active_processes", lambda job: 1)
    monkeypatch.setattr(owned.time, "monotonic", lambda: next(ticks))
    with pytest.raises(RuntimeError, match="did not become empty"):
        owned._retire_job("owned job")
    assert calls == ["close"]


def test_owned_job_primitives_match_application_owner_source():
    source = ast.parse((ROOT / "src/anyfem/job_process.py").read_text(encoding="utf-8-sig"))
    helper = ast.parse((ROOT / "tools/_owned_test_process.py").read_text())
    names = {"_windows_kernel32", "_create_kill_on_close_job", "_windows_job_active_processes"}
    original = {node.name: ast.dump(node, include_attributes=False) for node in source.body
                if isinstance(node, ast.FunctionDef) and node.name in names}
    copied = {node.name: ast.dump(node, include_attributes=False) for node in helper.body
              if isinstance(node, ast.FunctionDef) and node.name in names}
    assert original == copied and set(copied) == names


def test_windows_interrupt_retires_job_and_preserves_exception(monkeypatch, tmp_path):
    owner = runner._process_owner()
    calls = []
    original = KeyboardInterrupt("actual interrupted stream")
    class Output:
        def __iter__(self): raise original
        def close(self): calls.append("stdout closed")
    directory = SimpleNamespace(cleanup=lambda: calls.append("gate removed"))
    popen = SimpleNamespace(pid=123, stdout=Output(), poll=lambda: None,
                            wait=lambda timeout: calls.append("wait"))
    process = owner.WindowsOwnedProcess(popen, "retained Job", directory, None, ["bootstrap"])
    monkeypatch.setattr(owner, "_retire_job", lambda job: calls.append(("retire", job)))
    monkeypatch.setattr(runner, "start_owned_process", lambda *args, **kw: process)
    if os.name != "nt":
        # This is a Windows adapter unit with no native resource on POSIX.
        process.stop()
        assert calls == [("retire", "retained Job"), "wait", "gate removed"]
    else:
        with pytest.raises(KeyboardInterrupt) as caught:
            runner.execute(["logical pytest"], tmp_path / "pytest.log", {})
        assert caught.value is original
        assert calls == [("retire", "retained Job"), "wait", "gate removed", "stdout closed"]


def test_owned_bootstrap_real_command_failure_keeps_logical_argv(tmp_path):
    command = [sys.executable, "-c", "print('owned scalar output');raise SystemExit(7)"]
    assert runner.execute(command, tmp_path / "pytest.log", os.environ.copy()) == 7
    assert "owned scalar output" in (tmp_path / "pytest.log").read_text()
    if os.name == "nt":
        record = json.loads((tmp_path / "pytest-process.json").read_text())
        assert record["logical_command"] == command
        actual = record["bootstrap_command"]
        assert actual[:3] == [sys.executable, "-I", "-S"]
        assert json.loads(actual[-1]) == command
        assert record["ownership"] == "retained-kill-on-close-job-before-go"


def test_owned_output_propagates_original_read_exception_after_queued_lines():
    from tools import _owned_test_process as owned
    original = UnicodeError("actual read failure")
    calls = []
    class Output:
        def __iter__(self):
            yield "already read line\n"
            raise original
    process = SimpleNamespace(stdout=Output(), poll=lambda: None,
                              stop=lambda: calls.append("retired"))
    output = owned.owned_output(process)
    assert next(output) == "already read line\n"
    with pytest.raises(UnicodeError) as caught:
        next(output)
    assert caught.value is original
    assert calls == ["retired"]


def test_owned_output_eof_does_not_terminate_running_command():
    from tools import _owned_test_process as owned
    process = SimpleNamespace(stdout=iter(["last line\n"]), poll=lambda: None,
                              stop=lambda: pytest.fail("EOF alone cannot stop the command"))
    assert list(owned.owned_output(process)) == ["last line\n"]


def test_owned_output_uncertain_reader_never_enters_blocking_close():
    from tools import _owned_test_process as owned
    calls = []
    process = SimpleNamespace(_output_reader=SimpleNamespace(is_alive=lambda: True),
                              stdout=SimpleNamespace(close=lambda: pytest.fail("blocking close entered")))
    output = SimpleNamespace(close=lambda: calls.append("generator closed"))
    with pytest.raises(RuntimeError, match="reader remains active"):
        owned.close_owned_output(process, output)
    assert calls == ["generator closed"]


def test_owned_command_exit_retires_descendant_holding_stdout(tmp_path):
    marker = tmp_path / "descendant.pid"
    command = [sys.executable, "-c",
               "import subprocess,sys;from pathlib import Path;"
               "child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)']);"
               "Path(sys.argv[1]).write_text(str(child.pid));print('retained before exit',flush=True)",
               str(marker)]
    if os.name != "nt":
        # The reader/Job integration is Windows-only; exercise its actual
        # output behavior below without creating an uncontained POSIX child.
        from tools import _owned_test_process as owned
        calls = []
        process = SimpleNamespace(stdout=iter(["retained before exit\n"]), poll=lambda: 0,
                                  stop=lambda: calls.append("retire"))
        assert list(owned.owned_output(process)) == ["retained before exit\n"]
        assert calls
        return
    started = time.monotonic()
    assert runner.execute(command, tmp_path / "pytest.log", os.environ.copy()) == 0
    assert time.monotonic() - started < 10, "descendant's 60-second pipe held the runner"
    assert marker.exists()
    assert "retained before exit" in (tmp_path / "pytest.log").read_text()


@pytest.mark.parametrize("selector", ["--help", "../tests/x.py", "tests/../x.py",
                                      "tests/a/../../x.py", "tests/..\\x.py"])
def test_focused_refuses_outside_paths(selector):
    with pytest.raises(ValueError):
        runner.selectors("focused", [selector])


def test_full_cannot_be_narrowed_and_focused_requires_scope():
    for profile, paths in [("full", ["tests/test_io.py"]), ("focused", [])]:
        with pytest.raises(ValueError):
            runner.selectors(profile, paths)
    assert runner.selectors("focused", ["tests/test_io.py::test_example"]) == ["tests/test_io.py::test_example"]
    assert all((ROOT / path.split("::",1)[0]).is_file() for path in runner.selectors("quick", []))
    assert "tests/test_qt_activation_readiness.py" in runner.selectors("qt", [])


def test_dry_run_neither_imports_owners_nor_executes(monkeypatch, tmp_path, capsys):
    def forbidden(*args):
        pytest.fail("dry run executed work")
    monkeypatch.setattr(runner, "owner_capabilities", forbidden)
    monkeypatch.setattr(runner, "execute", forbidden)
    output = tmp_path / "evidence"
    assert runner.main(["--profile", "full", "--dry-run", "--out", str(output)]) == 0
    assert json.loads(capsys.readouterr().out)["acceptance"] == "not established"
    assert not output.exists()


def test_missing_owner_blocks_before_pytest(monkeypatch, tmp_path):
    monkeypatch.setattr(runner.importlib, "import_module", lambda name: SimpleNamespace())
    monkeypatch.setattr(runner, "execute", lambda *args: pytest.fail("pytest must not start"))
    output = tmp_path / "blocked"
    assert runner.main(["--profile", "full", "--out", str(output)]) == 2
    report = json.loads((output / "run.json").read_text())
    assert report["status"] == "blocked"
    assert "anygeometry.plan_intersections" in report["error"]
    assert not (output / "pytest.log").exists()


def test_existing_evidence_is_preserved(tmp_path):
    sentinel = tmp_path / "original.json"
    sentinel.write_text("original")
    with pytest.raises(SystemExit):
        runner.main(["--out", str(tmp_path)])
    assert sentinel.read_text() == "original"


def test_inherited_pytest_selection_cannot_narrow_a_profile(monkeypatch, tmp_path):
    monkeypatch.setenv("PYTEST_ADDOPTS", "-k only_one_test --collect-only")
    def execute(command, log, environment):
        assert "PYTEST_ADDOPTS" not in environment
        log.write_text("run")
        log.with_name("pytest.xml").write_text('<testsuites><testsuite tests="1"/></testsuites>')
        _completed_receipt(log, environment)
        return 0
    monkeypatch.setattr(runner, "execute", execute)
    output = tmp_path / "run"
    assert runner.main(["--out", str(output)]) == 0
    assert json.loads((output / "run.json").read_text())["ignored_pytest_addopts"] == "-k only_one_test --collect-only"


@pytest.mark.parametrize("mutation", ["empty", "partial", "duplicate", "failure", "counts"])
def test_full_rejects_unusable_scientific_evidence(tmp_path, mutation):
    data = {"status": "passed", "counts": {"total": 2, "passed": 2, "failed": 0},
            "results": [{"case_id": item, "status": "passed"} for item in ("A", "B")]}
    if mutation == "empty":
        data["results"] = []
    elif mutation == "partial":
        data["results"].pop()
    elif mutation == "duplicate":
        data["results"][1]["case_id"] = "A"
    elif mutation == "failure":
        data["results"][1]["status"] = "failed"
    else:
        data["counts"]["passed"] = 1
    path = tmp_path / "verification.json"
    path.write_text(json.dumps(data))
    with pytest.raises(RuntimeError):
        runner.validate_verification(path, {"A", "B"})


def _stub_completed_full_run(monkeypatch, execute):
    """Supply completed pytest artifacts for tests of main's final evidence checks."""
    def completed_caller_phases(command, output, environment, report):
        return execute(command, output / "pytest.log", environment)

    monkeypatch.setattr(runner, "execute", execute)
    monkeypatch.setattr(runner, "_execute_caller_phases", completed_caller_phases)


@pytest.mark.parametrize("data", [[], {"results": [None]}, {"results": [{"case_id": []}]},
                                  {"results": None}])
def test_malformed_evidence_is_recorded_as_failure(monkeypatch, tmp_path, data):
    from anyfem import verification
    monkeypatch.setattr(runner, "owner_capabilities", lambda: None)
    monkeypatch.setattr(verification, "cases", lambda: [SimpleNamespace(case_id="A")])
    def execute(command, log, environment):
        log.write_text("pytest passed")
        log.with_name("pytest.xml").write_text('<testsuites><testsuite tests="1"/></testsuites>')
        report_dir = Path(environment["ANYFEM_VERIFICATION_OUT"])
        report_dir.mkdir()
        (report_dir / "verification.json").write_text(json.dumps(data))
        _completed_receipt(log, environment)
        return 0
    _stub_completed_full_run(monkeypatch, execute)
    output = tmp_path / "run"
    assert runner.main(["--profile", "qualification", "--out", str(output)]) == 2
    report = json.loads((output / "run.json").read_text())
    assert report["status"] == "failed"
    assert report["exit_code"] == 2
    assert report["error"].startswith("RuntimeError: verification ")


def test_interruption_cleanup_escalates_with_bounded_wait(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(runner.signal, "SIGKILL", 9, raising=False)
    class Output:
        def __iter__(self):
            raise KeyboardInterrupt
        def close(self):
            calls.append("close")
    class Process:
        pid = 123456
        stdout = Output()
        def kill(self):
            calls.append("kill")
        def wait(self, timeout):
            calls.append(("wait", timeout))
            if "kill" not in calls:
                raise runner.subprocess.TimeoutExpired("owned pytest", timeout)
            return -9
    monkeypatch.setattr(runner, "start_owned_process", lambda *args, **kwargs: Process())
    monkeypatch.setattr(runner.os, "killpg", lambda pid, sig: calls.append(("signal", pid, sig)), raising=False)
    stop = runner.stop_owned_process
    monkeypatch.setattr(runner, "stop_owned_process", lambda process: stop(process, windows=False))
    with pytest.raises(KeyboardInterrupt):
        runner.execute(["owned pytest"], tmp_path / "pytest.log", {})
    assert calls == [("signal", 123456, runner.signal.SIGTERM), ("wait", 5),
                     ("signal", 123456, runner.signal.SIGKILL), "kill", ("wait", 5),
                     ("signal", 123456, runner.signal.SIGKILL), "close"]


def test_windows_cleanup_targets_only_owned_tree(monkeypatch):
    calls = []
    owner = runner._process_owner()
    process = owner.WindowsOwnedProcess(None, None, None, None, [])
    monkeypatch.setattr(process, "stop", lambda: calls.append("retire owned Job"))
    runner.stop_owned_process(process, windows=True)
    assert calls == ["retire owned Job"]
    with pytest.raises(RuntimeError, match="retained owned Job"):
        runner.stop_owned_process(SimpleNamespace(pid=123456), windows=True)


def test_cleanup_stops_real_owned_descendant(tmp_path):
    pid_file = tmp_path / "child.pid"
    script = ("import subprocess,sys,time;from pathlib import Path;"
              "child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)']);"
              "Path(sys.argv[1]).write_text(str(child.pid));time.sleep(60)")
    parent = runner.start_owned_process([sys.executable, "-c", script, str(pid_file)],
                                       cwd=ROOT, env=os.environ.copy(), gate_root=tmp_path,
                                       start_new_session=os.name != "nt")
    try:
        deadline = time.monotonic() + 5
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert pid_file.exists(), "owned test child did not start"
        pid = int(pid_file.read_text())
        runner.stop_owned_process(parent)
        assert parent.poll() is not None
        if os.name == "nt":
            import ctypes
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.OpenProcess.restype = ctypes.c_void_p
            kernel.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
            kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
            kernel.CloseHandle.argtypes = [ctypes.c_void_p]
            handle = kernel.OpenProcess(0x00100000, False, pid)
            if handle:
                try:
                    assert kernel.WaitForSingleObject(handle, 1000) == 0
                finally:
                    kernel.CloseHandle(handle)
            else:
                assert ctypes.get_last_error() == 87, "could not inspect owned child's exit"
        else:
            deadline = time.monotonic() + 1
            while time.monotonic() < deadline:
                if sys.platform == "linux":
                    state = Path(f"/proc/{pid}/stat")
                    try:
                        stopped = state.read_text().split(") ", 1)[1].startswith("Z")
                    except FileNotFoundError:
                        stopped = True
                else:
                    # No /proc (macOS): a missing /proc entry would read every
                    # live process as stopped.  Ask psutil; unknown raises.
                    from anyfem._darwin_process import pid_state
                    stopped = pid_state(pid) != "running"
                if stopped:
                    break
                time.sleep(0.01)
            else:
                pytest.fail("owned descendant remains running")
    finally:
        if parent.poll() is None:
            runner.stop_owned_process(parent)


def test_interruption_retains_nonzero_record(monkeypatch, tmp_path):
    def execute(*args):
        raise KeyboardInterrupt
    monkeypatch.setattr(runner, "execute", execute)
    output = tmp_path / "run"
    assert runner.main(["--out", str(output)]) == 130
    assert json.loads((output / "run.json").read_text())["status"] == "interrupted"


@pytest.mark.parametrize("exit_code, skipped, expected", [(1, 0, 1), (0, 1, 2), (0, 0, 0)])
def test_runner_propagates_failures_and_refuses_all_skipped(monkeypatch, tmp_path, exit_code, skipped, expected):
    def execute(command, log, environment):
        log.write_text("retained failure diagnostics")
        log.with_name("pytest.xml").write_text(
            f'<testsuites><testsuite tests="1" failures="{exit_code}" errors="0" skipped="{skipped}"/></testsuites>')
        if exit_code == 0:_completed_receipt(log,environment)
        return exit_code
    monkeypatch.setattr(runner, "execute", execute)
    output = tmp_path / "run"
    assert runner.main(["--out", str(output)]) == expected
    assert json.loads((output / "run.json").read_text())["counts"]["tests"] == 1
    assert (output / "pytest.log").read_text() == "retained failure diagnostics"


REQUIRED = ["tests/test_a.py::test_one", "tests/test_a.py::TestK::test_two[x-1]"]


def _junit(path, cases):
    rows = []
    for classname, name, child in cases:
        body = {"": "", "skip": '<skipped type="pytest.skip" message="s"/>',
                "xfail": '<skipped type="pytest.xfail" message="x"/>',
                "fail": '<failure message="f"/>', "error": '<error message="e"/>'}[child]
        rows.append(f'<testcase classname="{classname}" name="{name}">{body}</testcase>')
    path.write_text(f'<testsuites><testsuite tests="{len(rows)}">{"".join(rows)}</testsuite></testsuites>')


def _fake_root(tmp_path):
    (tmp_path / "tests").mkdir(parents=True, exist_ok=True)
    (tmp_path / "tests" / "test_a.py").write_text("")
    return tmp_path


def test_junit_node_ids_are_reconstructed_exactly(tmp_path):
    root = _fake_root(tmp_path)
    assert runner.junit_node_id("tests.test_a", "test_one", root) == "tests/test_a.py::test_one"
    assert runner.junit_node_id("tests.test_a.TestK", "test_two[x-1]", root) == \
        "tests/test_a.py::TestK::test_two[x-1]"


def test_required_ids_are_validated(tmp_path):
    good = tmp_path / "ids.json"
    good.write_text(json.dumps(REQUIRED))
    assert runner.load_required_ids(good) == REQUIRED
    for bad in ([], "x", [1], ["tests/test_a.py"], ["test_a.py::t"], ["tests/../x.py::t"],
                ["tests/test_a.py::t", "tests/test_a.py::t"], ["tests\\test_a.py::t"], ["tests/a.txt::t"]):
        path = tmp_path / "bad.json"
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            runner.load_required_ids(path)


@pytest.mark.parametrize("second, expected", [
    ("", "passed"), ("skip", "skipped"), ("xfail", "xfail"), ("fail", "failed"), ("error", "failed")])
def test_check_required_reports_each_outcome(tmp_path, second, expected):
    root = _fake_root(tmp_path)
    xml = tmp_path / "pytest.xml"
    _junit(xml, [("tests.test_a", "test_one", ""), ("tests.test_a.TestK", "test_two[x-1]", second)])
    statuses, problems = runner.check_required(xml, REQUIRED, root)
    assert statuses == {REQUIRED[0]: "passed", REQUIRED[1]: expected}
    assert bool(problems) == (expected != "passed")


def test_check_required_reports_a_missing_id_and_takes_the_worst_outcome(tmp_path):
    root = _fake_root(tmp_path)
    xml = tmp_path / "pytest.xml"
    # a passing call followed by a teardown error is not a pass
    _junit(xml, [("tests.test_a", "test_one", ""), ("tests.test_a", "test_one", "error")])
    statuses, problems = runner.check_required(xml, REQUIRED, root)
    assert statuses == {REQUIRED[0]: "failed", REQUIRED[1]: "missing"}
    assert len(problems) == 2


def _run_required(monkeypatch, tmp_path, cases, code=0):
    root = _fake_root(tmp_path / "root")
    original = runner.check_required
    monkeypatch.setattr(runner, "check_required", lambda xml, required: original(xml, required, root))
    ids = tmp_path / "ids.json"
    ids.write_text(json.dumps(REQUIRED))

    def execute(command, log, environment):
        log.write_text("run")
        _junit(log.with_name("pytest.xml"), cases)
        return code
    monkeypatch.setattr(runner, "execute", execute)
    output = tmp_path / "run"
    status = runner.main(["--out", str(output), "--require-passed", str(ids)])
    return status, json.loads((output / "run.json").read_text())


@pytest.mark.parametrize("second", ["skip", "xfail", "fail", "error"])
def test_runner_fails_when_a_required_id_is_not_passed(monkeypatch, tmp_path, second):
    # pytest itself exits 0 for skip/xfail: the required list alone must fail the run
    status, report = _run_required(monkeypatch, tmp_path, [
        ("tests.test_a", "test_one", ""), ("tests.test_a.TestK", "test_two[x-1]", second)],
        code=1 if second in ("fail", "error") else 0)
    assert status != 0 and report["status"] == "failed"
    assert report["required_tests"][REQUIRED[1]] != "passed"


def test_runner_fails_when_a_required_id_is_missing(monkeypatch, tmp_path):
    status, report = _run_required(monkeypatch, tmp_path, [("tests.test_a", "test_one", "")])
    assert status == 2 and report["status"] == "failed"
    assert report["required_tests"][REQUIRED[1]] == "missing"
    assert "required tests did not pass" in report["error"]


def test_require_passed_with_a_malformed_file_is_refused_before_running(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "execute", lambda *args: pytest.fail("pytest must not start"))
    bad = tmp_path / "ids.json"
    bad.write_text("[]")
    with pytest.raises(SystemExit):
        runner.main(["--out", str(tmp_path / "run"), "--require-passed", str(bad)])
    assert not (tmp_path / "run").exists()


def test_dry_run_lists_the_required_ids(tmp_path, capsys):
    ids = tmp_path / "ids.json"
    ids.write_text(json.dumps(REQUIRED))
    assert runner.main(["--dry-run", "--require-passed", str(ids)]) == 0
    assert json.loads(capsys.readouterr().out)["required_tests"] == REQUIRED


def test_macos_required_ids_are_exact_existing_node_ids():
    ids_path = ROOT / "tests/test_macos_containment.py"
    source = ids_path.read_text(encoding="utf-8")
    namespace = {}
    start = source.index("REQUIRED_TEST_IDS = [")
    exec(source[start:source.index("]\n", start) + 1], namespace)  # the literal only
    required = namespace["REQUIRED_TEST_IDS"]
    assert required and len(set(required)) == len(required)
    for identifier in required:
        file_part, _, name = identifier.partition("::")
        assert (ROOT / file_part).is_file(), identifier
        # Parameter IDs are verified by pytest collection and the JUnit gate;
        # the source definition itself has only the base function name.
        name = name.split("[", 1)[0]
        assert f"def {name}(" in (ROOT / file_part).read_text(encoding="utf-8"), identifier


def test_fixture_reuses_original_measured_report_including_failure(monkeypatch, tmp_path):
    from anyfem import verification
    measured = object()
    calls = []
    monkeypatch.setattr(verification, "run_verification", lambda: calls.append("solve") or measured)
    monkeypatch.setattr(verification, "write_verification_report",
                        lambda report, path: calls.append((report, path)))
    monkeypatch.setenv("ANYFEM_VERIFICATION_OUT", str(tmp_path))
    fixture = runpy.run_path(str(ROOT / "diagnostics/test_verification.py"))["report"]
    assert fixture.__wrapped__() is measured
    assert calls == ["solve", (measured, str(tmp_path))]


@pytest.mark.parametrize("computed, code", [(1.0, 0), (2.0, 1)])
def test_verification_cli_still_writes_reports_and_propagates_status(monkeypatch, tmp_path, computed, code):
    from anyfem import verification
    measured = verification.VerificationReport(results=[verification.VerificationResult(
        "CLI-TEST", "synthetic CLI wiring check", "test only", computed, 1.0, 0.01)])
    selections = []
    monkeypatch.setattr(verification, "run_verification", lambda selected: selections.append(selected) or measured)
    assert verification.main(["--case", "CLI-TEST", "--out", str(tmp_path)]) == code
    assert selections == [["CLI-TEST"]]
    assert json.loads((tmp_path / "verification.json").read_text()) == measured.to_dict()
    assert (tmp_path / "verification.md").read_text() == measured.to_markdown()


def test_default_pytest_argv_is_byte_for_byte_compatible(monkeypatch,tmp_path):
    seen=[]
    def execute(command,log,environment):
        seen.append(list(command))
        log.write_text('passed')
        log.with_name('pytest.xml').write_text('<testsuites><testsuite tests="1" failures="0" errors="0" skipped="0"/></testsuites>')
        _completed_receipt(log, environment)
        return 0
    monkeypatch.setattr(runner,'execute',execute)
    output=tmp_path/'default'
    assert runner.main(['--out',str(output)])==0
    assert seen==[[sys.executable,'-m','pytest',*runner.QUICK,'-q','--junitxml='+str(output/'pytest.xml')]]


def test_diagnostic_execute_surfaces_failure_before_suite_completion(monkeypatch,tmp_path,capsys):
    class Output(list):
        def close(self):pass
    process=SimpleNamespace(stdout=Output(['current node sentinel\n','first failure sentinel\n']),wait=lambda:1)
    cleanup=[]
    # Exercise the POSIX lifecycle using a recording cleanup boundary; this
    # diagnostic-only fake must never be signalled as an actual OS process.
    monkeypatch.setattr(runner,'os',SimpleNamespace(name='posix'))
    monkeypatch.setattr(runner,'stop_owned_process',cleanup.append)
    monkeypatch.setattr(runner,'start_owned_process',lambda *args,**kwargs:process)
    assert runner.execute(['owned pytest'],tmp_path/'pytest.log',{'ANYFEM_CI_DIAGNOSTICS_DIR':str(tmp_path)})==1
    assert cleanup==[process]
    output=capsys.readouterr().out
    assert 'current node sentinel' in output and 'first failure sentinel' in output
    assert (tmp_path/'pytest.log').read_text()=='current node sentinel\nfirst failure sentinel\n'


def test_diagnostics_and_fail_fast_are_explicit_flags_with_owned_output(monkeypatch,tmp_path):
    seen=[]
    def execute(command,log,environment):
        seen.append((command,dict(environment)))
        log.write_text('failed')
        return 1
    monkeypatch.setattr(runner,'execute',execute)
    monkeypatch.setenv('ANYFEM_RUN_GUI_TESTS','0')
    monkeypatch.setenv('ANYFEM_RUN_QT_TESTS','0')
    monkeypatch.setenv('ANYFEM_RUN_SCALE_GATES','0')
    output=tmp_path/'diagnostics'
    assert runner.main(['--ci-diagnostics','--fail-fast','--out',str(output)])==1
    command,environment=seen[0]
    assert command==[sys.executable,'-m','pytest',*runner.QUICK,'-q',
        '-p','tools.pytest_anyfem_progress','-o','anyfem_snapshot_timeout=60',
        '--maxfail=1','--junitxml='+str(output/'pytest.xml')]
    assert environment['ANYFEM_CI_DIAGNOSTICS_DIR']==str(output)
    assert {key:environment[key] for key in ('ANYFEM_RUN_GUI_TESTS','ANYFEM_RUN_QT_TESTS','ANYFEM_RUN_SCALE_GATES')}=={
        'ANYFEM_RUN_GUI_TESTS':'0','ANYFEM_RUN_QT_TESTS':'1','ANYFEM_RUN_SCALE_GATES':'0'}


def test_inherited_diagnostics_environment_cannot_enable_default(monkeypatch,tmp_path,capsys):
    monkeypatch.setenv('ANYFEM_CI_DIAGNOSTICS_DIR','inherited-must-not-activate')
    def execute(command,log,environment):
        assert 'ANYFEM_CI_DIAGNOSTICS_DIR' not in environment
        assert 'tools.pytest_anyfem_progress' not in command
        log.write_text('passed')
        log.with_name('pytest.xml').write_text('<testsuites><testsuite tests="1"/></testsuites>')
        _completed_receipt(log, environment)
        return 0
    monkeypatch.setattr(runner,'execute',execute)
    assert runner.main(['--out',str(tmp_path/'default')])==0


def test_fail_fast_diagnostics_do_not_waive_full_verification(monkeypatch,tmp_path):
    from anyfem import verification
    monkeypatch.setattr(runner,'owner_capabilities',lambda:None)
    monkeypatch.setattr(verification,'cases',lambda:[SimpleNamespace(case_id='A')])
    def execute(command,log,environment):
        assert '--maxfail=1' in command
        log.write_text('pytest passed, verification incomplete')
        log.with_name('pytest.xml').write_text('<testsuites><testsuite tests="1"/></testsuites>')
        directory=Path(environment['ANYFEM_VERIFICATION_OUT']);directory.mkdir()
        (directory/'verification.json').write_text(json.dumps({'status':'passed','counts':{'total':0,'passed':0,'failed':0},'results':[]}))
        _completed_receipt(log, environment)
        return 0
    _stub_completed_full_run(monkeypatch, execute)
    output=tmp_path/'full'
    assert runner.main(['--profile','qualification','--ci-diagnostics','--fail-fast','--out',str(output)])==2
    report=json.loads((output/'run.json').read_text())
    assert report['status']=='failed' and report['exit_code']==2
    assert 'incomplete' in report['error']


def _scalar_diagnostic_pytest(tmp_path, body, *extra):
    script=tmp_path/'test_scalar_child.py';script.write_text(body)
    config=tmp_path/'pytest.ini';config.write_text('[pytest]\n')
    output=tmp_path/'diagnostics';output.mkdir()
    environment=os.environ.copy()
    environment.pop('PYTEST_ADDOPTS',None)
    environment['PYTEST_DISABLE_PLUGIN_AUTOLOAD']='1'
    environment['ANYFEM_CI_DIAGNOSTICS_DIR']=str(output)
    command=[sys.executable,'-m','pytest','-q','-c',str(config),'--confcutdir',str(tmp_path),
             '-p','tools.pytest_anyfem_progress',str(script),*extra]
    result=subprocess.run(command,cwd=ROOT,env=environment,capture_output=True,text=True,timeout=15)
    return result,output


def test_plugin_named_phases_are_current_before_body_and_preserve_capture(tmp_path):
    body="""import json,os
from pathlib import Path
import pytest

def phase():return json.loads((Path(os.environ['ANYFEM_CI_DIAGNOSTICS_DIR'])/'pytest-current.json').read_text())
@pytest.fixture
def resource():
 assert phase()['event']=='phase_start' and phase()['phase']=='setup'
 yield
 assert phase()['event']=='phase_start' and phase()['phase']=='teardown'
def test_sample(resource,capsys):
 assert phase()['event']=='phase_start' and phase()['phase']=='call'
 assert phase()['nodeid'].endswith('::test_sample')
 print('body only')
 assert capsys.readouterr().out=='body only\\n'
"""
    result,output=_scalar_diagnostic_pytest(tmp_path,body)
    assert result.returncode==0,result.stdout+result.stderr
    rows=[json.loads(line) for line in (output/'pytest-progress.jsonl').read_text().splitlines()]
    assert [row['phase'] for row in rows if row['event']=='phase_start']==['setup','call','teardown']
    assert [row['sequence'] for row in rows]==list(range(1,len(rows)+1))
    assert rows[-1]['event']=='session_finish' and rows[-1]['exit_status']==0
    assert json.loads((output/'pytest-collection.json').read_text())['nodes']==['test_scalar_child.py::test_sample']


def test_plugin_failure_is_visible_before_the_next_node(tmp_path):
    result,output=_scalar_diagnostic_pytest(tmp_path,
        "def test_first():assert False,'visible first failure sentinel'\ndef test_second():pass\n")
    assert result.returncode==1
    text=result.stdout+result.stderr
    assert text.index('visible first failure sentinel')<text.index('"event": "node_start", "nodeid": "test_scalar_child.py::test_second"')
    rows=[json.loads(line) for line in (output/'pytest-progress.jsonl').read_text().splitlines()]
    failed=[row for row in rows if row['event']=='failure']
    assert len(failed)==1 and failed[0]['phase']=='call'
    assert 'visible first failure sentinel' in failed[0]['longrepr']


@pytest.mark.parametrize('phase', ['setup','teardown'])
def test_plugin_fixture_errors_are_immediate_and_named(tmp_path,phase):
    setup="assert False,'setup sentinel'" if phase=='setup' else 'pass'
    teardown="assert False,'teardown sentinel'" if phase=='teardown' else 'pass'
    body=f"import pytest\n@pytest.fixture\ndef resource():\n {setup}\n yield\n {teardown}\ndef test_sample(resource):pass\n"
    result,output=_scalar_diagnostic_pytest(tmp_path,body)
    assert result.returncode==1
    rows=[json.loads(line) for line in (output/'pytest-progress.jsonl').read_text().splitlines()]
    failed=[row for row in rows if row['event']=='failure']
    assert len(failed)==1 and failed[0]['phase']==phase
    assert f'{phase} sentinel' in failed[0]['longrepr']
    assert '[anyfem-ci failure] test_scalar_child.py::test_sample' in result.stdout


def test_plugin_fail_fast_keeps_failure_and_never_runs_second_body(tmp_path):
    marker=tmp_path/'second-ran'
    body=f"from pathlib import Path\ndef test_first():assert False,'first sentinel'\ndef test_second():Path({str(marker)!r}).write_text('ran')\n"
    result,output=_scalar_diagnostic_pytest(tmp_path,body,'--maxfail=1')
    assert result.returncode==1 and not marker.exists()
    rows=[json.loads(line) for line in (output/'pytest-progress.jsonl').read_text().splitlines()]
    assert len([row for row in rows if row['event']=='node_start'])==1
    assert rows[-1]['exit_status']==1 and rows[-1]['collected_count']==2


def test_plugin_collection_only_never_executes_a_body(tmp_path):
    marker=tmp_path/'body-ran'
    result,output=_scalar_diagnostic_pytest(tmp_path,
        f"from pathlib import Path\ndef test_sample():Path({str(marker)!r}).write_text('ran')\n",'--collect-only')
    assert result.returncode==0 and not marker.exists()
    rows=[json.loads(line) for line in (output/'pytest-progress.jsonl').read_text().splitlines()]
    assert not any(row['event'] in {'node_start','phase_start'} for row in rows)
    assert json.loads((output/'pytest-collection.json').read_text())['nodes']==['test_scalar_child.py::test_sample']


def test_standard_faulthandler_dump_does_not_abort_the_scalar_test(tmp_path):
    result,output=_scalar_diagnostic_pytest(tmp_path,
        "import time\ndef test_sample():time.sleep(.3)\n",'-o','faulthandler_timeout=0.05')
    assert result.returncode==0,result.stdout+result.stderr
    assert 'Timeout (' in result.stdout+result.stderr
    rows=[json.loads(line) for line in (output/'pytest-progress.jsonl').read_text().splitlines()]
    assert rows[-1]['exit_status']==0


def test_a_test_that_fails_os_replace_does_not_break_the_diagnostics(tmp_path):
    # The journal publishes its snapshot after each phase, while the test's own
    # monkeypatch is still active. It crashed the whole hosted full lane.
    body="""import os
def test_injected_disk_failure(monkeypatch):
 def fail(*args):raise OSError('injected disk failure')
 monkeypatch.setattr(os,'replace',fail)
def test_after():pass
"""
    result,output=_scalar_diagnostic_pytest(tmp_path,body)
    assert result.returncode==0,result.stdout+result.stderr
    assert '2 passed' in result.stdout
    assert json.loads((output/'pytest-current.json').read_text())['event']=='session_finish'


def test_a_test_that_fakes_the_clock_does_not_break_the_passive_watchdog(tmp_path):
    # The watchdog thread takes snapshots while a test's patches are active.
    body="""import os,time
def test_fake_clock_and_disk(monkeypatch):
 sleep=time.sleep
 def fail(*args):raise OSError('injected failure')
 monkeypatch.setattr(os,'replace',fail)
 monkeypatch.setattr(time,'monotonic',fail)
 monkeypatch.setattr(time,'sleep',fail)
 sleep(.4)
"""
    result,output=_scalar_diagnostic_pytest(tmp_path,body,'-o','anyfem_snapshot_timeout=0.05')
    assert result.returncode==0,result.stdout+result.stderr
    status=json.loads((output/'python-stack-watchdog-status.json').read_text())
    assert status['snapshots']>0 and not status['error'] and not status['status_error'],status


def test_reusable_lane_retains_named_diagnostics():
    text=(ROOT/'.github/workflows/application-lane.yml').read_text()
    assert '--ci-diagnostics' in text and '--out reports/application' in text
    assert 'timeout-minutes: 45' in text


def test_shared_lane_keeps_exact_physical_solver_and_results_pins():
    text=(ROOT/'.github/workflows/application-lane.yml').read_text()
    assert text.count('ref: 103aa92f1e5bef1054d767b26a39685f88391c9c') == 2
    assert 'ref: 9eb9713b92c1b3a476301150b5e89e350d515844' in text
    assert 'python -m build' in text and 'check_release_artifacts.py dist' in text


def test_canonical_results_runtime_install_does_not_share_editable_source_roots():
    text=(ROOT/'.github/workflows/application-lane.yml').read_text()
    assert '-e .ecosystem/ANYfeSolver ' in text
    assert '-e .ecosystem/ANYfeSolver-results/packages/results' not in text
    assert 'python -m pip install --no-deps .ecosystem/ANYfeSolver-results/packages/results' in text
    assert 'anyfesolver_results.principals' in text


def test_full_profile_still_runs_the_other_modules_after_a_collection_error(monkeypatch,tmp_path):
    # One module that cannot import used to interrupt pytest before any test ran.
    seen=[]
    def execute(command,log,environment):
        seen.append(command)
        log.write_text('failed')
        return 1
    monkeypatch.setattr(runner,'owner_capabilities',lambda:None)
    monkeypatch.setattr(runner,'execute',execute)
    assert runner.main(['--profile','full','--out',str(tmp_path/'full')])==1
    assert json.loads((tmp_path/'full'/'run.json').read_text())['status']=='failed'
    # Run real pytest with the lane's own options over one broken and one good module.
    modules=tmp_path/'modules';modules.mkdir()
    (modules/'test_broken.py').write_text('import a_module_that_does_not_exist\n')
    (modules/'test_good.py').write_text('def test_good():pass\n')
    config=tmp_path/'pytest.ini';config.write_text('[pytest]\n')
    options=[value for value in seen[0][3:] if value!='tests' and not value.startswith('--junitxml=')]
    environment={key:value for key,value in os.environ.items() if key not in ('PYTEST_ADDOPTS','PYTEST_PLUGINS')}
    environment['PYTEST_DISABLE_PLUGIN_AUTOLOAD']='1'
    result=subprocess.run([sys.executable,'-m','pytest',str(modules),*options,'-c',str(config),'--confcutdir',str(tmp_path),
                           '-p','no:cacheprovider'],cwd=tmp_path,env=environment,capture_output=True,text=True,timeout=60)
    assert result.returncode==1,result.stdout+result.stderr
    assert '1 passed, 1 error' in result.stdout,result.stdout+result.stderr


def test_lane_pins_a_section_library_that_exports_the_browser_choice():
    # tests/test_qt_section_library.py imports anysection.SectionChoice, added after 940fe01.
    text=(ROOT/'.github/workflows/application-lane.yml').read_text()
    assert 'ref: fc76b02d7f2f456e52966dc28bc6779586614096' in text


def test_known_failures_doc_names_the_solver_revision_the_lane_checks_out():
    lane=(ROOT/'.github/workflows/application-lane.yml').read_text()
    pins=set(re.findall(r'repository: audunarn/ANYfeSolver\s+(?:#[^\n]*\s+)?ref: ([0-9a-f]{40})',lane))
    assert len(pins)==1
    doc=(ROOT/'docs/KNOWN_FAILURES.md').read_text(encoding='utf-8')
    assert re.findall(r'current CI pin is \x60([0-9a-f]{40})\x60',doc)==list(pins)


SHARDS = 12


def _shards():
    spec = importlib.util.spec_from_file_location("test_full_shards_tool", ROOT / "tools/full_shards.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_shards_hold_every_full_suite_module_exactly_once():
    shards = _shards()
    expected = sorted(path.relative_to(ROOT).as_posix() for path in (ROOT / "tests").rglob("test_*.py"))
    parts = [shards.shard_files(ROOT, index, SHARDS) for index in range(1, SHARDS + 1)]
    assert all(parts)
    assert sorted(name for part in parts for name in part) == expected
    assert parts == [shards.shard_files(ROOT, index, SHARDS) for index in range(1, SHARDS + 1)]
    # Balance only: the estimate must leave room under the unchanged 1200 s deadline.
    seconds, default = shards.load_weights(ROOT)
    assert max(sum(seconds.get(name, default) for name in part) for part in parts) <= 800


def test_a_module_without_a_recorded_time_is_still_assigned_once():
    names = ["tests/test_a.py", "tests/test_b.py", "tests/test_new.py"]
    parts = _shards().partition(names, 2, {"tests/test_a.py": 100, "tests/test_gone.py": 500}, 3)
    assert parts == [["tests/test_a.py"], ["tests/test_b.py", "tests/test_new.py"]]


def test_runner_shard_selects_only_its_modules_and_keeps_the_full_options(capsys):
    assert runner.main(["--profile", "full", "--shard", "2/12", "--dry-run"]) == 0
    command = json.loads(capsys.readouterr().out)["command"]
    expected = _shards().shard_files(ROOT, 2, 12)
    assert command[3:3 + len(expected)] == expected and "tests" not in command
    assert "--continue-on-collection-errors" in command


@pytest.mark.parametrize("arguments", [["--profile", "quick", "--shard", "1/12"]] + [
    ["--profile", "full", "--shard", value] for value in ("0/12", "13/12", "1", "a/b", "1/0")])
def test_runner_refuses_a_shard_it_cannot_honour(arguments, capsys):
    with pytest.raises(SystemExit) as refusal:
        runner.main([*arguments, "--dry-run"])
    assert refusal.value.code == 2
    assert "shard" in capsys.readouterr().err


@pytest.mark.parametrize("holds_smoke", [True, False])
def test_shard_run_requires_the_qt_smoke_only_where_it_is_assigned(monkeypatch, tmp_path, holds_smoke):
    smoke = "tests/test_qt_workbench.py"
    index = next(i for i in range(1, SHARDS + 1) if (smoke in _shards().shard_files(ROOT, i, SHARDS)) is holds_smoke)
    required = []

    def execute(command, log, environment):
        log.write_text("passed")
        _completed_receipt(log, environment)
        return 0

    monkeypatch.setattr(runner, "owner_capabilities", lambda: None)
    monkeypatch.setattr(runner, "execute", execute)
    monkeypatch.setattr(runner, "validate_run_receipt",
                        lambda output, profile, *, qt_smoke=True: required.append(qt_smoke) or {})
    assert runner.main(["--profile", "full", "--shard", f"{index}/{SHARDS}", "--out", str(tmp_path / "run")]) == 0
    assert required == [holds_smoke]
    report = json.loads((tmp_path / "run" / "run.json").read_text())
    assert report["shard"] == {"index": index, "count": SHARDS}
    assert report["scope"].startswith(f"shard {index}/{SHARDS} ")


def _shard_evidence(tmp_path):
    """Two finished shards of a two-module tree, as the lane uploads them."""
    import xml.etree.ElementTree as ET
    shards = _shards()
    root = tmp_path / "checkout"
    (root / "tests").mkdir(parents=True)
    (root / "tools").mkdir()
    (root / "tools/full_shard_weights.json").write_text(json.dumps({"default_seconds": 3, "seconds": {}}))
    for name in ("test_one.py", "test_qt_workbench.py"):
        (root / "tests" / name).write_text("")
    evidence = tmp_path / "evidence"
    for index in (1, 2):
        files = shards.shard_files(root, index, 2)
        node = files[0] + ("::test_real_qt_mesh_solve_save_reopen" if "workbench" in files[0] else "::test_a")
        folder = evidence / f"application-full-{index}" / "application"
        folder.mkdir(parents=True)
        (folder / "run.json").write_text(json.dumps({
            "profile": "full", "status": "passed", "shard": {"index": index, "count": 2},
            "run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT")}))
        (folder / "suite-plan.json").write_text(json.dumps({"command_selectors": files}))
        (folder / "suite-collected.json").write_text(json.dumps({"selected": [node], "collection_skips": []}))
        suite = ET.Element("testsuite", tests="1")
        path, name = node.split("::")
        case = ET.SubElement(suite, "testcase", classname=path[:-3].replace("/", "."), name=name)
        ET.SubElement(ET.SubElement(case, "properties"), "property", name="anyfem_original_nodeid", value=node)
        ET.ElementTree(suite).write(folder / "pytest.xml")
    inventory = tmp_path / "inventory"
    inventory.mkdir()
    (inventory / "run.json").write_text(json.dumps({"profile": "full", "status": "passed", "collect_only": True}))
    (inventory / "suite-plan.json").write_text(json.dumps({"command_selectors": ["tests"]}))
    (inventory / "suite-collected.json").write_text(json.dumps({"selected": [
        node for path in sorted(evidence.rglob("suite-collected.json"))
        for node in json.loads(path.read_text())["selected"]], "collection_skips": []}))
    return shards, root, evidence


def _union(shards, root, evidence):
    inventory = evidence.parent / "inventory"
    summary, problems = shards.verify(evidence, root, 2, inventory, attempt=os.environ.get("GITHUB_RUN_ATTEMPT"))
    code = shards.main([str(evidence), "--count", "2", "--root", str(root), "--inventory", str(inventory)])
    assert code == (1 if problems else 0)
    return summary, problems


def test_shard_union_accepts_the_complete_set(tmp_path, capsys):
    shards, root, evidence = _shard_evidence(tmp_path)
    summary, problems = _union(shards, root, evidence)
    assert problems == []
    assert summary["collected"] == summary["unsharded"] == summary["passed"] == 2


def test_shard_union_counts_a_passing_test_with_a_skipped_subtest_as_passed(tmp_path):
    import xml.etree.ElementTree as ET
    shards, root, evidence = _shard_evidence(tmp_path)
    path = evidence / "application-full-2" / "application" / "pytest.xml"
    tree = ET.parse(path)
    parent = next(tree.iter("testcase"))
    node = parent.find("properties/property").get("value")
    child = ET.fromstring(ET.tostring(parent))
    child.set("name", child.get("name") + " (i=1)")
    ET.SubElement(child, "skipped", message="needs hardware")
    tree.getroot().append(child)
    tree.write(path)
    summary, problems = _union(shards, root, evidence)
    assert summary["passed"] == 2 and summary["skipped"] == 0
    assert problems == [f"skipped but not in tests/full_lane_expected_skips.tsv: {node} (i=1)\tneeds hardware"]
    (root / "tests/full_lane_expected_skips.tsv").write_text(f"# reason\n{node} (i=1)\tneeds hardware\n")
    assert _union(shards, root, evidence)[1] == []


@pytest.mark.parametrize("where", ["shard", "inventory"])
def test_shard_union_refuses_a_deselected_test(tmp_path, where):
    shards, root, evidence = _shard_evidence(tmp_path)
    folder = evidence / "application-full-2" / "application" if where == "shard" else tmp_path / "inventory"
    data = json.loads((folder / "suite-collected.json").read_text())
    data["deselected"] = ["tests/test_one.py::test_dropped"]
    (folder / "suite-collected.json").write_text(json.dumps(data))
    assert any("deselected tests/test_one.py::test_dropped" in problem for problem in _union(shards, root, evidence)[1])


def test_shard_union_refuses_a_module_that_silently_contributes_nothing(tmp_path):
    shards, root, evidence = _shard_evidence(tmp_path)
    for name in ("test_three.py", "test_four.py"):
        (root / "tests" / name).write_text("")
    for index in (1, 2):
        path = evidence / f"application-full-{index}" / "application" / "suite-plan.json"
        path.write_text(json.dumps({"command_selectors": shards.shard_files(root, index, 2)}))
    problems = _union(shards, root, evidence)[1]
    assert any("contributed no test and was not skipped" in problem for problem in problems)


def test_shard_union_refuses_evidence_left_by_an_earlier_run_attempt(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    shards, root, evidence = _shard_evidence(tmp_path)
    assert _union(shards, root, evidence)[1] == []
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    problems = _union(shards, root, evidence)[1]
    assert len(problems) == 2 and all("evidence of run attempt 1, not 2" in problem for problem in problems)


def test_shard_union_requires_a_listed_reason_for_a_module_skipped_as_a_whole(tmp_path):
    shards, root, evidence = _shard_evidence(tmp_path)
    folder = evidence / "application-full-2" / "application"
    module = shards.shard_files(root, 2, 2)[0]
    row = ["", module[:-3].replace("/", "."),
           "('/home/runner/x/" + module + "', 14, \"Skipped: could not import 'ezdxf'\")"]
    for path in (folder / "suite-collected.json", tmp_path / "inventory" / "suite-collected.json"):
        data = json.loads(path.read_text())
        data["collection_skips"] = [row]
        path.write_text(json.dumps(data))
    line = f"{module}\tSkipped: could not import 'ezdxf'"
    assert _union(shards, root, evidence)[1] == ["skipped but not in tests/full_lane_expected_skips.tsv: " + line]
    (root / "tests/full_lane_expected_skips.tsv").write_text(line + "\n")
    assert _union(shards, root, evidence)[1] == []


def test_shard_union_refuses_an_unlisted_skip_of_a_whole_test(tmp_path):
    import xml.etree.ElementTree as ET
    shards, root, evidence = _shard_evidence(tmp_path)
    path = next(path for path in evidence.rglob("pytest.xml") if "workbench" not in path.read_text())
    tree = ET.parse(path)
    case = next(tree.iter("testcase"))
    node = case.find("properties/property").get("value")
    ET.SubElement(case, "skipped", message="no triangles produced")
    tree.write(path)
    summary, problems = _union(shards, root, evidence)
    assert problems == [f"skipped but not in tests/full_lane_expected_skips.tsv: {node}\tno triangles produced"]
    (root / "tests/full_lane_expected_skips.tsv").write_text(node + "\tno triangles produced\n")
    summary, problems = _union(shards, root, evidence)
    assert problems == [] and summary["skipped"] == 1
    # A listed test that is now skipped for another reason is a new, unlisted skip.
    (root / "tests/full_lane_expected_skips.tsv").write_text(node + "\tneeds hardware\n")
    assert _union(shards, root, evidence)[1] != []


@pytest.mark.parametrize("damage,message", [("twice", "reported twice"), ("foreign", "reported but not collected")])
def test_shard_union_refuses_rows_that_do_not_match_the_collection(tmp_path, damage, message):
    import xml.etree.ElementTree as ET
    shards, root, evidence = _shard_evidence(tmp_path)
    path = evidence / "application-full-2" / "application" / "pytest.xml"
    tree = ET.parse(path)
    row = ET.fromstring(ET.tostring(next(tree.iter("testcase"))))
    if damage == "foreign":
        row.find("properties/property").set("value", "tests/test_one.py::test_never_collected")
        row.set("name", "test_never_collected")
    tree.getroot().append(row)
    tree.write(path)
    assert any(message in problem for problem in _union(shards, root, evidence)[1])


@pytest.mark.parametrize("damage,message", [
    ("missing_shard", "shard 2: no evidence"), ("duplicate_shard", "shard 1: evidence found 2 times"),
    ("failed_status", "shard 2: status timeout"), ("no_junit", "shard 2: no pytest.xml"),
    ("no_row", "collected but not reported"), ("selectors", "shard 2: ran other modules"),
    ("failure", "failed"), ("foreign_node", "outside its modules"),
    ("smoke_skipped", "Qt smoke"), ("new_module", "ran other modules"),
    ("lost_case", "in the unsharded collection but in no shard"),
    ("extra_case", "in a shard but not in the unsharded collection"),
    ("module_skip", "module skipped in only one"), ("no_inventory", "no unsharded collection"),
    ("inventory_error", "inventory: status failed"), ("narrow_inventory", "not an unsharded collection"),
])
def test_shard_union_refuses_incomplete_or_failing_evidence(tmp_path, damage, message):
    import shutil
    import xml.etree.ElementTree as ET
    shards, root, evidence = _shard_evidence(tmp_path)
    second = evidence / "application-full-2" / "application"
    report = json.loads((second / "run.json").read_text())
    smoke_folder = next(path.parent for path in evidence.rglob("pytest.xml") if "workbench" in path.read_text())
    if damage == "missing_shard":
        shutil.rmtree(second)
    elif damage == "duplicate_shard":
        shutil.copytree(evidence / "application-full-1", evidence / "application-full-1-again")
    elif damage == "failed_status":
        report["status"] = "timeout"
    elif damage == "selectors":
        (second / "suite-plan.json").write_text(json.dumps({"command_selectors": []}))
    elif damage == "no_junit":
        (second / "pytest.xml").unlink()
    elif damage == "no_row":
        ET.ElementTree(ET.Element("testsuite", tests="0")).write(second / "pytest.xml")
    elif damage == "foreign_node":
        (second / "suite-collected.json").write_text(json.dumps({"selected": ["tests/test_other.py::test_a"]}))
    elif damage in ("lost_case", "extra_case", "module_skip"):
        path = tmp_path / "inventory" / "suite-collected.json"
        data = json.loads(path.read_text())
        if damage == "lost_case":
            data["selected"].append("tests/test_one.py::test_a[only-unsharded]")
        elif damage == "extra_case":
            data["selected"].pop()
        else:
            data["collection_skips"] = [["", "tests.test_one", "skip reason"]]
        path.write_text(json.dumps(data))
    elif damage == "no_inventory":
        shutil.rmtree(tmp_path / "inventory")
    elif damage in ("inventory_error", "narrow_inventory"):
        path = tmp_path / "inventory" / ("run.json" if damage == "inventory_error" else "suite-plan.json")
        data = json.loads(path.read_text())
        data.update({"status": "failed"} if damage == "inventory_error" else {"command_selectors": ["tests/test_one.py"]})
        path.write_text(json.dumps(data))
    elif damage in ("failure", "smoke_skipped"):
        folder = second if damage == "failure" else smoke_folder
        tree = ET.parse(folder / "pytest.xml")
        ET.SubElement(next(tree.iter("testcase")), "failure" if damage == "failure" else "skipped")
        tree.write(folder / "pytest.xml")
    elif damage == "new_module":
        for name in ("test_three.py", "test_four.py"):
            (root / "tests" / name).write_text("")
    if second.exists():
        (second / "run.json").write_text(json.dumps(report))
    summary, problems = _union(shards, root, evidence)
    assert any(message in problem for problem in problems), problems


def test_workflow_runs_every_shard_and_then_checks_the_union():
    caller = (ROOT / ".github/workflows/tests.yml").read_text()
    lane = (ROOT / ".github/workflows/application-lane.yml").read_text()
    matrix = re.search(r"shard: \[([0-9, ]+)\]", caller)
    assert matrix and [int(value) for value in matrix.group(1).split(",")] == list(range(1, SHARDS + 1))
    assert caller.count(f"shard_count: {SHARDS}") == 2 and "shard: ${{ matrix.shard }}" in caller
    check = caller.split("\n  full_coverage:\n", 1)[1].split("\n  compatibility:\n", 1)[0]
    required = re.search(r"\n  full:\n    if: (.+)\n", caller).group(1)
    assert f'if: "!cancelled() && ({required})"' in check
    for line in ("needs: full", "verify_shards: true", "shards_result: ${{ needs.full.result }}"):
        assert line in check
    assert "format('--shard {0}/{1}', inputs.shard, inputs.shard_count)" in lane
    assert "format('-shard-{0}', inputs.shard)" in lane and "pattern: application-full-*-shard-*" in lane
    assert "--profile full --collect-only" in lane and "--inventory reports/inventory" in lane
    assert 'test "$SHARDS_RESULT" = success' in lane
    assert "overwrite: ${{ inputs.shard > 0 || inputs.verify_shards }}" in lane
    assert "!inputs.verify_shards" in lane and "timeout-minutes: 45" in lane


def test_union_accepts_what_the_runner_really_writes(tmp_path):
    # Receipts invented by a test hid that the checker read a field the runner never wrote.
    import shutil
    tree = tmp_path / "checkout"
    shutil.copytree(ROOT / "tools", tree / "tools", ignore=shutil.ignore_patterns(
        "__pycache__", "meshability", "prepared_candidate_controls"))
    (tree / "tools/full_shard_weights.json").write_text(json.dumps({"default_seconds": 3, "seconds": {}}))
    (tree / "pytest.ini").write_text("[pytest]\npython_files = test_*.py\n")
    # The runner's owner preflight is not under test: give the synthetic checkout its own
    # owners, so this test needs no particular installed geometry or mesher.
    (tree / "tools/anygeometry.py").write_text(
        "IntersectionBatchPolicy = plan_intersections = apply_intersections = print\n")
    (tree / "tools/anymesher.py").write_text("MeshAutomationOptions = MeshRecoveryIncomplete = print\n")
    (tree / "tests").mkdir()
    # The native subtests fixture arrived in pytest 9; pytest 8 is still allowed.
    native_subtests = int(pytest.__version__.split(".")[0]) >= 9
    if native_subtests:
        (tree / "tests/test_subtests.py").write_text(
            "def test_s(subtests):\n    for value in (1, 2):\n        with subtests.test(i=value):\n            pass\n")
    (tree / "tests/test_plain.py").write_text(
        "import pytest\n@pytest.mark.parametrize('value', [1, 2])\ndef test_a(value):\n    pass\n")
    (tree / "tests/test_qt_workbench.py").write_text("def test_real_qt_mesh_solve_save_reopen():\n    pass\n")
    (tree / "tests/test_skipped.py").write_text(
        "import pytest\npytest.skip('not here', allow_module_level=True)\n")
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith(("PYTEST_", "ANYFEM_SUITE_", "ANYFEM_CI_"))}

    def run(out, *arguments):
        result = subprocess.run(
            [sys.executable, "tools/test_anyfem.py", "--profile", "full", "--ci-diagnostics",
             "--out", str(tmp_path / out), *arguments],
            cwd=tree, env=environment, capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, result.stdout + result.stderr

    run("inventory", "--collect-only")
    assert json.loads((tmp_path / "inventory" / "suite-collected.json").read_text())["deselected"] == []
    for index in (1, 2):
        run(f"evidence/{index}", "--shard", f"{index}/2")
    shards = _shards()
    summary, problems = shards.verify(tmp_path / "evidence", tree, 2, tmp_path / "inventory",
                                      attempt=environment.get("GITHUB_RUN_ATTEMPT"))
    # The skipped module is reported with the reason the runner really recorded.
    assert problems == ["skipped but not in tests/full_lane_expected_skips.tsv: tests/test_skipped.py\tSkipped: not here"]
    assert summary["collected"] == summary["unsharded"] == summary["passed"] == 3 + native_subtests


def test_union_names_a_module_that_cannot_import_once_and_a_deselection(tmp_path):
    import shutil
    tree = tmp_path / "checkout"
    shutil.copytree(ROOT / "tools", tree / "tools", ignore=shutil.ignore_patterns(
        "__pycache__", "meshability", "prepared_candidate_controls"))
    (tree / "tools/full_shard_weights.json").write_text(json.dumps({"default_seconds": 3, "seconds": {}}))
    (tree / "tools/anygeometry.py").write_text(
        "IntersectionBatchPolicy = plan_intersections = apply_intersections = print\n")
    (tree / "tools/anymesher.py").write_text("MeshAutomationOptions = MeshRecoveryIncomplete = print\n")
    (tree / "pytest.ini").write_text(
        "[pytest]\npython_files = test_*.py\naddopts = --deselect=tests/test_dropped.py\n")
    (tree / "tests").mkdir()
    (tree / "tests/test_broken.py").write_text("import a_module_that_does_not_exist\n")
    (tree / "tests/test_dropped.py").write_text("def test_a():\n    pass\n")
    (tree / "tests/test_qt_workbench.py").write_text("def test_real_qt_mesh_solve_save_reopen():\n    pass\n")
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith(("PYTEST_", "ANYFEM_SUITE_", "ANYFEM_CI_"))}
    for out, arguments in (("inventory", ["--collect-only"]), ("evidence/1", ["--shard", "1/1"])):
        subprocess.run([sys.executable, "tools/test_anyfem.py", "--profile", "full", "--out",
                        str(tmp_path / out), *arguments],
                       cwd=tree, env=environment, capture_output=True, text=True, timeout=120)
    summary, problems = _shards().verify(tmp_path / "evidence", tree, 1, tmp_path / "inventory",
                                         attempt=environment.get("GITHUB_RUN_ATTEMPT"))
    assert "shard 1: deselected tests/test_dropped.py::test_a" in problems
    assert "shard 1: tests/test_dropped.py contributed no test and was not skipped" in problems
    assert not any("test_broken.py contributed no test" in problem for problem in problems), problems
    assert any(problem.startswith("failed: ") and "test_broken" in problem for problem in problems), problems


@pytest.mark.parametrize("arguments", [["--profile", "quick"], ["--profile", "full", "--shard", "1/12"]])
def test_collect_only_is_only_the_unsharded_full_inventory(arguments, capsys):
    with pytest.raises(SystemExit) as refusal:
        runner.main([*arguments, "--collect-only", "--dry-run"])
    assert refusal.value.code == 2
    assert "inventory" in capsys.readouterr().err


def test_hosted_skip_list_is_well_formed_and_names_existing_modules():
    shards = _shards()
    rows = shards.expected_skips(ROOT)
    assert rows and all(len(row) == 2 and all(row) for row in rows)
    lines = [line for line in (ROOT / shards.EXPECTED_SKIPS).read_text(encoding="utf-8").splitlines()
             if line and not line.startswith("#")]
    assert len({name for name, _ in rows}) == len(rows) == len(lines)
    # These two were skips only because the lane did not install the packages.
    assert not [reason for _, reason in rows if "'xdist'" in reason or "'yaml'" in reason]
    lane = (ROOT / ".github/workflows/application-lane.yml").read_text()
    assert 'python -m pip install "pytest-xdist>=3.8,<4" "pyyaml>=6,<7"' in lane
    assert {name.split("::", 1)[0] for name, _ in rows} <= set(shards.modules(ROOT))


def test_pytest_discovery_settings_stay_the_ones_the_full_lane_assumes():
    # The union compares shards with an unsharded collection from the same checkout, so a
    # setting that narrows discovery would narrow both alike.  Change these deliberately.
    import tomllib
    with (ROOT / "pyproject.toml").open("rb") as stream:
        options = tomllib.load(stream)["tool"]["pytest"]["ini_options"]
    assert options["testpaths"] == ["tests"] and options["python_files"] == ["test_*.py"]
    assert options["addopts"] == ["-ra", "-p", "no:cacheprovider"]
    narrowing = {"python_functions", "python_classes", "norecursedirs", "collect_ignore"}
    assert not narrowing & set(options)
    assert not [name for name in ("pytest.ini", ".pytest.ini", "pytest.toml", "tox.ini", "setup.cfg")
                if (ROOT / name).exists()]
    assert "collect_ignore" not in (ROOT / "tests/conftest.py").read_text(encoding="utf-8")
