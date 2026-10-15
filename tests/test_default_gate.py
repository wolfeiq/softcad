"""Gate orchestration checks; fake outcomes and tiny nonnumerical pytest children."""

import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("default_gate_under_test", ROOT / "scripts/default_gate.py")
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)


def report_for(nodes):
    return {"version": 1, "collected": nodes, "collection_complete": True,
            "collection_errors": [],
            "session_finished": True, "exitstatus": 0,
            "reports": [{"nodeid": node, "when": phase, "outcome": "passed"}
                        for node in nodes for phase in ("setup", "call", "teardown")]}


def test_partition_keeps_whole_files_and_covers_exact_collection_in_order():
    nodes = ["tests/test_a.py::test_1", "tests/test_a.py::test_2[x]",
             "tests/test_b.py::test_1", "tests/test_c.py::test_3", "tests/test_d.py::test_4"]
    groups = gate.partition(nodes, max_files=2)
    assert groups == [nodes[:3], nodes[3:]]
    assert [node for group in groups for node in group] == nodes
    assert gate.partition(nodes, max_files=1) == [nodes[:2], [nodes[2]], [nodes[3]], [nodes[4]]]
    with pytest.raises(ValueError):
        gate.partition(nodes, max_files=0)
    with pytest.raises(ValueError):
        gate.partition(nodes + [nodes[0]], max_files=2)


def test_report_distinguishes_pass_skip_xfail_and_xpass():
    nodes = [f"tests/test_probe.py::test_{name}" for name in ("pass", "skip", "xfail", "xpass")]
    report = report_for(nodes)
    report["reports"] = [item for item in report["reports"]
                         if not (item["nodeid"] == nodes[1] and item["when"] == "call")]
    for item in report["reports"]:
        if item["nodeid"] == nodes[1] and item["when"] == "setup":
            item["outcome"] = "skipped"
        if item["nodeid"] == nodes[2] and item["when"] == "call":
            item.update(outcome="skipped", wasxfail="deliberate expected failure")
        if item["nodeid"] == nodes[3] and item["when"] == "call":
            item.update(wasxfail="unexpected success")
    summary = gate.validate_report(nodes, report, 0)
    assert summary["passed"] == summary["skipped"] == summary["xfailed"] == summary["xpassed"] == 1


@pytest.mark.parametrize("defect", ["exit", "unfinished", "uncollected", "missing_test", "extra_test",
                                    "reordered", "no_call", "no_teardown", "duplicate", "failure"])
def test_incomplete_changed_or_failed_child_cannot_pass(defect):
    nodes = ["tests/test_a.py::test_one", "tests/test_b.py::test_two"]
    report = report_for(nodes)
    code = 0
    if defect == "exit": code = 1
    elif defect == "unfinished": report["session_finished"] = False
    elif defect == "uncollected": report["collection_complete"] = False
    elif defect == "missing_test": report["collected"] = nodes[:1]
    elif defect == "extra_test": report["collected"] = nodes + ["tests/test_c.py::test_three"]
    elif defect == "reordered": report["collected"] = list(reversed(nodes))
    elif defect == "no_call": report["reports"] = [r for r in report["reports"] if r["when"] != "call"]
    elif defect == "no_teardown": report["reports"] = [r for r in report["reports"] if r["when"] != "teardown"]
    elif defect == "duplicate": report["reports"].append(copy.deepcopy(report["reports"][0]))
    elif defect == "failure": report["reports"][1]["outcome"] = "failed"
    with pytest.raises(ValueError):
        gate.validate_report(nodes, report, code)


def test_atomic_checkpoint_keeps_previous_state_on_replace_failure(tmp_path, monkeypatch):
    path = tmp_path / "state.json"
    gate.atomic_write(path, {"old": "durable"})
    before = path.read_bytes()

    def fail(*args, **kwargs):
        raise OSError("controlled atomic replacement failure")

    monkeypatch.setattr(gate.os, "replace", fail)
    with pytest.raises(OSError, match="controlled"):
        gate.atomic_write(path, {"new": "unpublished"})
    assert path.read_bytes() == before
    assert json.loads(path.read_text()) == {"old": "durable"}


def test_fingerprint_detects_changed_added_removed_inputs_but_ignores_bookkeeping(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True, capture_output=True)
    (tmp_path / ".claude").mkdir()
    (tmp_path / ".gitignore").write_text(".solve-tier/\n", encoding="utf-8")
    code = tmp_path / "implementation.py"
    code.write_text("VALUE = 1\n", encoding="utf-8")
    (tmp_path / "WORKLOG.md").write_text("Initial evidence\n", encoding="utf-8")
    (tmp_path / ".claude/queue.json").write_text("{}", encoding="utf-8")
    first = gate.fingerprint(tmp_path)
    (tmp_path / "WORKLOG.md").write_text("More evidence\n", encoding="utf-8")
    (tmp_path / ".claude/queue.json").write_text('{"done":true}', encoding="utf-8")
    assert gate.fingerprint(tmp_path) == first
    code.write_text("VALUE = 2\n", encoding="utf-8")
    assert gate.fingerprint(tmp_path)["digest"] != first["digest"]
    code.write_text("VALUE = 1\n", encoding="utf-8")
    assert gate.fingerprint(tmp_path) == first
    added = tmp_path / "new_test.py"
    added.write_text("assert True\n", encoding="utf-8")
    assert gate.fingerprint(tmp_path)["digest"] != first["digest"]
    added.unlink()
    code.unlink()
    assert gate.fingerprint(tmp_path)["digest"] != first["digest"]


def test_child_environment_cannot_inherit_sharding_or_worker_options(monkeypatch):
    monkeypatch.setenv("PYTEST_ADDOPTS", "-n 8 -k excluded")
    monkeypatch.setenv("SOLVE_SHARD_COUNT", "12")
    monkeypatch.setenv("SOLVE_SHARD_INDEX", "9")
    monkeypatch.setenv("SOFTCAD_GATE_EXPECTED", "stale.json")
    monkeypatch.setenv("OMP_NUM_THREADS", "32")
    environment = gate.child_environment()
    assert "PYTEST_ADDOPTS" not in environment
    assert "SOLVE_SHARD_COUNT" not in environment
    assert "SOLVE_SHARD_INDEX" not in environment
    assert "SOFTCAD_GATE_EXPECTED" not in environment
    assert environment["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] == "1"
    assert all(environment[key] == "1" for key in gate.THREAD_VARIABLES)


def test_fingerprint_refuses_source_symlink_instead_of_reusing_target_name(tmp_path, monkeypatch):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True, capture_output=True)
    source = tmp_path / "linked_source.py"
    source.write_text("VALUE = 1\n")
    original = Path.is_symlink
    monkeypatch.setattr(Path, "is_symlink", lambda path: path == source or original(path))
    with pytest.raises(ValueError, match="symlink"):
        gate.fingerprint(tmp_path)


def test_machine_guard_excludes_only_own_ancestry_and_refuses_unknown_owner():
    ancestry = [{"pid": 1, "ppid": 0, "name": "python.exe"},
                {"pid": 2, "ppid": 1, "name": "python.exe"}]
    gate.assert_machine_idle(ancestry, own_pid=2)
    with pytest.raises(RuntimeError, match="Other Python"):
        gate.assert_machine_idle(ancestry + [{"pid": 3, "ppid": 1, "name": "python.exe"}], own_pid=2)
    with pytest.raises(RuntimeError, match="ancestry"):
        gate.assert_machine_idle(ancestry, own_pid=4)


def fake_gate(tmp_path, monkeypatch):
    nodes = ["tests/test_a.py::test_one", "tests/test_b.py::test_two"]
    identity = {"digest": "unchanged"}
    calls = []
    monkeypatch.setattr(gate, "fingerprint", lambda root: dict(identity))
    def collect(root, directory):
        gate.atomic_write(directory / "collection.json", {"collection_skips": []})
        return nodes[:], "collection.json", "collection.log"

    monkeypatch.setattr(gate, "_collect", collect)
    monkeypatch.setattr(gate, "assert_machine_idle", lambda: None)

    def child(root, directory, files, expected=None, collect=False):
        calls.append(expected[:])
        report = report_for(expected)
        name = f"controlled-{len(calls)}.json"
        gate.atomic_write(directory / name, report)
        return 0, report, name, name + ".log"

    monkeypatch.setattr(gate, "_child", child)
    return nodes, identity, calls, child, tmp_path / ".solve-tier/evidence"


def test_interrupted_run_resumes_only_verified_prefix(tmp_path, monkeypatch):
    nodes, identity, calls, child, directory = fake_gate(tmp_path, monkeypatch)

    def interrupted(*args, **kwargs):
        if calls:
            raise KeyboardInterrupt("controlled shutdown")
        return child(*args, **kwargs)

    monkeypatch.setattr(gate, "_child", interrupted)
    with pytest.raises(KeyboardInterrupt):
        gate.run_plan(tmp_path, directory, max_files=1, execute=True)
    assert len(json.loads((directory / "state.json").read_text())["completed"]) == 1
    assert not (tmp_path / ".solve-tier/default-gate.lock").exists()
    monkeypatch.setattr(gate, "_child", child)
    result = gate.run_plan(tmp_path, directory, max_files=1, execute=True)
    assert calls == [[nodes[0]], [nodes[1]]]
    assert result["status"] == "complete" and result["counts"]["passed"] == 2
    identity["digest"] = "edited"
    assert gate.status(tmp_path, directory)["status"] == "unverified"
    with pytest.raises(ValueError, match="changed"):
        gate.run_plan(tmp_path, directory, execute=True)
    assert len(calls) == 2


def test_collection_changes_and_source_changes_during_child_refuse_credit(tmp_path, monkeypatch):
    nodes, identity, calls, child, directory = fake_gate(tmp_path, monkeypatch)
    gate.run_plan(tmp_path, directory, max_files=1)
    monkeypatch.setattr(gate, "_collect", lambda *args: (nodes[::-1], "c.json", "c.log"))
    with pytest.raises(ValueError, match="collection differs"):
        gate.run_plan(tmp_path, directory, execute=True)
    assert not calls
    monkeypatch.setattr(gate, "_collect", lambda *args: (nodes[:], "collection.json", "collection.log"))

    def changing(*args, **kwargs):
        result = child(*args, **kwargs)
        identity["digest"] = "changed while running"
        return result

    monkeypatch.setattr(gate, "_child", changing)
    with pytest.raises(ValueError, match="changed"):
        gate.run_plan(tmp_path, directory, execute=True)
    state = json.loads((directory / "state.json").read_text())
    assert state["completed"] == [] and state["status"] == "failed_or_stale"


def test_tampered_report_and_existing_lock_cannot_resume(tmp_path, monkeypatch):
    nodes, identity, calls, child, directory = fake_gate(tmp_path, monkeypatch)
    gate.run_plan(tmp_path, directory, max_files=1, execute=True)
    (directory / "controlled-1.json").write_text(json.dumps(report_for(nodes[1:])))
    with pytest.raises(ValueError, match="Collected node"):
        gate.run_plan(tmp_path, directory, execute=True)
    with gate.gate_lock(tmp_path):
        with pytest.raises(RuntimeError, match="lock exists"):
            gate.run_plan(tmp_path, directory, fresh=True)
    assert (directory / "controlled-1.json").exists()


def test_fresh_plan_archives_existing_evidence(tmp_path, monkeypatch):
    nodes, identity, calls, child, directory = fake_gate(tmp_path, monkeypatch)
    gate.run_plan(tmp_path, directory, execute=True)
    original = (directory / "state.json").read_bytes()
    identity["digest"] = "new source"
    result = gate.run_plan(tmp_path, directory, fresh=True)
    archives = list(directory.parent.glob("evidence.archive-*"))
    assert len(archives) == 1
    assert (archives[0] / "state.json").read_bytes() == original
    assert result["completed_groups"] == 0


def test_real_probe_accounts_for_outcomes_and_refuses_mismatch_before_test_body(tmp_path):
    tests = tmp_path / "test_sample.py"
    tests.write_text("import pytest\n"
                     "def test_pass(): assert 2 + 2 == 4\n"
                     "@pytest.mark.skip(reason='controlled')\ndef test_skip(): pass\n"
                     "@pytest.mark.xfail(reason='controlled')\ndef test_xfail(): assert False\n"
                     "@pytest.mark.xfail(reason='controlled', strict=False)\ndef test_xpass(): pass\n",
                     encoding="utf-8")
    (tmp_path / "test_module_skip.py").write_text(
        "import pytest\npytest.importorskip('controlled_unavailable_dependency_70')\n")
    env = gate.child_environment()
    env["PYTHONPATH"] = str(ROOT)
    report_path = tmp_path / "report.json"
    env["SOFTCAD_GATE_REPORT"] = str(report_path)
    command = [sys.executable, "-m", "pytest", "-p", "scripts.default_gate_probe", "-q", str(tmp_path)]
    result = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(report_path.read_text())
    counts = gate.validate_report(report["collected"], report, result.returncode)
    assert [counts[k] for k in ("passed", "skipped", "xfailed", "xpassed")] == [1, 1, 1, 1]
    assert len(report["collection_skips"]) == 1
    assert "test_module_skip.py" in str(report["collection_skips"][0])
    tests.write_text("from pathlib import Path\ndef test_changed(): Path('body-ran').touch()\n")
    expected_path = tmp_path / "expected.json"
    expected_path.write_text(json.dumps(report["collected"]))
    env["SOFTCAD_GATE_EXPECTED"] = str(expected_path)
    result = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode != 0
    assert not (tmp_path / "body-ran").exists()
    assert json.loads(report_path.read_text())["collection_errors"]
