"""Bounded, serial, resumable evidence for the default pytest tier.

This is a software-test gate, not physical qualification. Collection-only --plan
never executes test bodies. --run requires an otherwise idle Python machine;
the process snapshot cannot stop an unrelated process starting afterwards.
Keep the machine exclusive for the whole run. Stale locks require manual review.
All evidence lives under .solve-tier; --fresh archives instead of deleting it.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import uuid

VERSION = 1
MARKER = "not slow and not solve"
EXCLUDED_FILES = {".claude/queue.json", "WORKLOG.md"}
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(obj, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def child_environment() -> dict[str, str]:
    # No user addopts, plugins, sharding or inherited evidence paths can shrink
    # the frozen selection or inject a second pytest worker.
    env = {key: value for key, value in os.environ.items()
           if not key.upper().startswith(("PYTEST_", "SOLVE_", "SOFTCAD_GATE_"))}
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    for key in THREAD_VARIABLES:
        env[key] = "1"
    return env


def fingerprint(root: Path) -> dict:
    """Hash tracked plus untracked nonignored bytes, runtime, deps and env.

    Only queue.json and WORKLOG.md are excluded for evidence bookkeeping.
    Git-ignored outputs, caches and virtualenvs are excluded by git's inventory;
    installed distribution versions and interpreter identity are frozen separately.
    """
    root = Path(root).resolve()
    inventory = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=root, capture_output=True, check=True,
    ).stdout.decode("utf-8").split("\0")
    files = {}
    for relative in sorted(set(inventory) - {""} - EXCLUDED_FILES):
        path = root / relative
        if path.is_symlink():
            raise ValueError(f"Source symlinks are unsupported by the gate: {relative}")
        elif path.is_file():
            files[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
        elif not path.exists():
            files[relative] = "missing"
        else:
            raise ValueError(f"Cannot fingerprint repository entry: {relative}")
    env = child_environment()
    environment = {key: value for key, value in sorted(env.items())
                   if key.upper().startswith(("PYTHON", "JAX", "XLA", "CUDA", "TF_", "SOFTCAD_"))
                   or key in THREAD_VARIABLES
                   or key.upper() in {"PATH", "LD_LIBRARY_PATH", "LANG", "LC_ALL", "TZ"}}
    distributions = sorted((distribution.metadata.get("Name", ""), distribution.version)
                           for distribution in importlib.metadata.distributions())
    value = {
        "files": files, "excluded_files": sorted(EXCLUDED_FILES),
        "runtime": {"executable": os.path.abspath(sys.executable),
                    "resolved_executable": str(Path(sys.executable).resolve()),
                    "version": sys.version, "platform": platform.platform(),
                    "distributions": distributions},
        "environment": environment,
    }
    value["digest"] = hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return value


def partition(nodeids: list[str], max_files: int = 8) -> list[list[str]]:
    """Preserve collection order and never split a test file across children."""
    if not isinstance(max_files, int) or isinstance(max_files, bool) or max_files < 1:
        raise ValueError("max_files must be a positive integer")
    if not nodeids or len(nodeids) != len(set(nodeids)):
        raise ValueError("Collection must be nonempty and contain unique node IDs")
    groups, current, files, closed = [], [], set(), set()
    previous = None
    for nodeid in nodeids:
        if not isinstance(nodeid, str) or "::" not in nodeid:
            raise ValueError("Expected test node IDs, not paths")
        file = nodeid.split("::", 1)[0]
        if file != previous:
            if file in closed:
                raise ValueError("Interleaved test files cannot be partitioned without reordering")
            if previous is not None:
                closed.add(previous)
            previous = file
        if file not in files and len(files) == max_files:
            groups.append(current)
            current, files = [], set()
        files.add(file)
        current.append(nodeid)
    if current:
        groups.append(current)
    return groups


def validate_report(expected: list[str], report: dict, returncode: int) -> dict:
    """Reject incomplete, reordered, failing or ambiguous child evidence."""
    if returncode != 0 or report.get("exitstatus") != 0:
        raise ValueError("Pytest child did not exit successfully")
    if report.get("version") != VERSION or report.get("session_finished") is not True:
        raise ValueError("Missing completed evidence session")
    if report.get("collection_complete") is not True or report.get("collected") != expected:
        raise ValueError("Collected node IDs differ from frozen selection")
    if not expected or len(expected) != len(set(expected)) or report.get("collection_errors"):
        raise ValueError("Empty, duplicate or failed collection")
    records = report.get("reports")
    if not isinstance(records, list):
        raise ValueError("Missing test reports")
    by_node = {nodeid: [] for nodeid in expected}
    encountered = []
    for record in records:
        if not isinstance(record, dict) or record.get("nodeid") not in by_node:
            raise ValueError("Unexpected test report")
        nodeid = record["nodeid"]
        if not by_node[nodeid]:
            encountered.append(nodeid)
        by_node[nodeid].append(record)
    if encountered != expected:
        raise ValueError("Missing or reordered terminal reports")
    counts = dict(passed=0, skipped=0, xfailed=0, xpassed=0, failed=0, errors=0)
    for nodeid, phases in by_node.items():
        names = [item.get("when") for item in phases]
        if names not in (["setup", "call", "teardown"], ["setup", "teardown"]):
            raise ValueError(f"Incomplete or duplicate report phases: {nodeid}")
        if any(item.get("outcome") not in {"passed", "skipped", "failed"} for item in phases):
            raise ValueError(f"Invalid outcome: {nodeid}")
        setup, teardown = phases[0], phases[-1]
        if teardown["outcome"] != "passed" or setup["outcome"] == "failed":
            raise ValueError(f"Fixture error: {nodeid}")
        if setup["outcome"] == "skipped":
            if len(phases) != 2:
                raise ValueError(f"Skipped setup unexpectedly called test: {nodeid}")
            result = setup
        else:
            if len(phases) != 3:
                raise ValueError(f"Missing test call: {nodeid}")
            result = phases[1]
        if result["outcome"] == "failed":
            raise ValueError(f"Failed test: {nodeid}")
        if "wasxfail" in result:
            category = "xfailed" if result["outcome"] == "skipped" else "xpassed"
        else:
            category = result["outcome"]
        counts[category] += 1
    return counts


def inspect_processes() -> list[dict]:
    """Read all processes or fail closed; no process is killed by this runner."""
    if os.name == "nt":
        command = ["powershell", "-NoProfile", "-NonInteractive", "-Command",
                   "$ErrorActionPreference='Stop'; @(Get-CimInstance Win32_Process | "
                   "Select-Object ProcessId,ParentProcessId,Name) | ConvertTo-Json -Compress"]
        result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=30)
        rows = json.loads(result.stdout)
        if isinstance(rows, dict):
            rows = [rows]
        return [{"pid": int(row["ProcessId"]), "ppid": int(row["ParentProcessId"]),
                 "name": row["Name"]} for row in rows]
    result = subprocess.run(["ps", "-eo", "pid=,ppid=,comm="], capture_output=True,
                            text=True, check=True, timeout=30)
    rows = []
    for line in result.stdout.splitlines():
        pid, ppid, name = line.strip().split(maxsplit=2)
        rows.append({"pid": int(pid), "ppid": int(ppid), "name": name})
    return rows


def assert_machine_idle(processes=None, own_pid=None) -> None:
    processes = inspect_processes() if processes is None else processes
    own_pid = os.getpid() if own_pid is None else own_pid
    by_pid = {row["pid"]: row for row in processes}
    if own_pid not in by_pid:
        raise RuntimeError("Cannot verify runner ancestry; numerical child refused")
    ancestors, cursor = set(), own_pid
    while cursor and cursor not in ancestors:
        ancestors.add(cursor)
        if cursor not in by_pid:
            break
        cursor = by_pid[cursor]["ppid"]
    others = [row for row in processes if row["pid"] not in ancestors
              and any(token in str(row["name"]).lower() for token in ("python", "pypy"))]
    if others:
        details = ", ".join(f"{row['pid']}:{row['name']}" for row in others)
        raise RuntimeError("Other Python processes are active; numerical child refused: " + details)


@contextmanager
def gate_lock(root: Path):
    path = root / ".solve-tier" / "default-gate.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise RuntimeError(f"Gate lock exists: {path}. Inspect its owner; no automatic stale-lock deletion.") from exc
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump({"pid": os.getpid(), "created_at": stamp()}, stream)
            stream.flush()
            os.fsync(stream.fileno())
        yield
    finally:
        path.unlink()


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _child(root: Path, directory: Path, files: list[str], expected=None, collect=False):
    name = ("collection-" if collect else "chunk-") + uuid.uuid4().hex
    report_path = directory / (name + ".json")
    log_path = directory / (name + ".log")
    env = child_environment()
    env["SOFTCAD_GATE_REPORT"] = str(report_path)
    if expected is not None:
        expected_path = directory / (name + "-expected.json")
        atomic_write(expected_path, expected)
        env["SOFTCAD_GATE_EXPECTED"] = str(expected_path)
    command = [sys.executable, "-m", "pytest", "-p", "scripts.default_gate_probe",
               "--override-ini=addopts=", "-m", MARKER, "-q"]
    if collect:
        command.append("--collect-only")
    command.extend(files)
    with log_path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps({"command": command, "started_at": stamp()}) + "\n")
        stream.flush()
        child = subprocess.run(command, cwd=root, env=env, stdout=stream, stderr=subprocess.STDOUT)
    report = _read(report_path) if report_path.exists() else {}
    return child.returncode, report, report_path.name, log_path.name


def _collect(root: Path, directory: Path):
    code, report, report_name, log_name = _child(root, directory, ["tests"], collect=True)
    if code != 0 or report.get("exitstatus") != 0 or report.get("session_finished") is not True:
        raise ValueError(f"Collection failed; inspect {directory / log_name}")
    if report.get("collection_complete") is not True or report.get("collection_errors"):
        raise ValueError("Collection evidence is incomplete")
    ids = report.get("collected")
    partition(ids)
    return ids, report_name, log_name


def _same_source(root: Path, plan: dict):
    if fingerprint(root)["digest"] != plan["fingerprint"]["digest"]:
        raise ValueError("Source, interpreter, dependencies or environment changed; use --fresh for new evidence")


def _validate_plan(plan: dict):
    if plan.get("version") != VERSION or plan.get("marker") != MARKER:
        raise ValueError("Unsupported plan")
    if plan.get("groups") != partition(plan["nodeids"], plan["max_files"]):
        raise ValueError("Plan groups differ from frozen collection")
    group_files = [list(dict.fromkeys(nodeid.split("::", 1)[0] for nodeid in group))
                   for group in plan["groups"]]
    if plan.get("group_files") != group_files:
        raise ValueError("File manifest differs from frozen node-ID groups")


def _verified_results(directory: Path, plan: dict, state: dict) -> list[dict]:
    if state.get("plan_id") != plan["id"]:
        raise ValueError("State does not belong to this plan")
    completed = state.get("completed", [])
    if not isinstance(completed, list) or len(completed) > len(plan["groups"]):
        raise ValueError("Invalid completed-group ledger")
    for index, item in enumerate(completed):
        if item.get("group") != index:
            raise ValueError("Completed groups are not a contiguous prefix")
        summary = validate_report(plan["groups"][index], _read(directory / item["report"]), item["returncode"])
        if summary != item["summary"]:
            raise ValueError("Stored summary differs from report")
    return completed


def run_plan(root: Path, directory: Path, max_files=8, execute=False, fresh=False) -> dict:
    """Create/resume a plan. Dependencies are small module functions for testing."""
    root, directory = Path(root).resolve(), Path(directory).resolve()
    with gate_lock(root):
        if fresh and directory.exists():
            archived = directory.with_name(directory.name + ".archive-" + uuid.uuid4().hex)
            directory.rename(archived)
        directory.mkdir(parents=True, exist_ok=True)
        plan_path, state_path = directory / "plan.json", directory / "state.json"
        if plan_path.exists():
            plan = _read(plan_path)
            _validate_plan(plan)
            _same_source(root, plan)
            state = _read(state_path)
            completed = _verified_results(directory, plan, state)
            ids, report_name, _ = _collect(root, directory)
            if ids != plan["nodeids"]:
                raise ValueError("Current collection differs from frozen plan; use --fresh")
            if _read(directory / report_name).get("collection_skips", []) != plan["collection_skips"]:
                raise ValueError("Current collection skips differ from frozen plan; use --fresh")
            _same_source(root, plan)
        else:
            before = fingerprint(root)
            ids, report_name, log_name = _collect(root, directory)
            if fingerprint(root)["digest"] != before["digest"]:
                raise ValueError("Source changed during collection; no plan created")
            plan = {"version": VERSION, "id": uuid.uuid4().hex, "created_at": stamp(),
                    "fingerprint": before, "marker": MARKER, "max_files": max_files,
                    "nodeids": ids, "groups": partition(ids, max_files),
                    "collection_report": report_name, "collection_log": log_name,
                    "collection_skips": _read(directory / report_name).get("collection_skips", [])}
            plan["group_files"] = [list(dict.fromkeys(nodeid.split("::", 1)[0] for nodeid in group))
                                   for group in plan["groups"]]
            state = {"plan_id": plan["id"], "completed": [], "attempts": [], "status": "planned"}
            atomic_write(plan_path, plan)
            atomic_write(state_path, state)
            completed = []
        if not execute:
            return {"status": "planned", "groups": len(plan["groups"]), "tests": len(plan["nodeids"]),
                    "completed_groups": len(completed), "directory": str(directory)}
        for index in range(len(completed), len(plan["groups"])):
            _same_source(root, plan)
            assert_machine_idle()
            expected = plan["groups"][index]
            files = plan["group_files"][index]
            state["status"] = "running"
            state["active_group"] = index
            atomic_write(state_path, state)
            code, report, report_name, log_name = _child(root, directory, files, expected=expected)
            attempt = {"group": index, "report": report_name, "log": log_name, "returncode": code,
                       "finished_at": stamp()}
            state["attempts"].append(attempt)
            try:
                _same_source(root, plan)
                summary = validate_report(expected, report, code)
            except Exception as exc:
                state["status"] = "failed_or_stale"
                state["error"] = str(exc)
                atomic_write(state_path, state)
                raise
            state["completed"].append({**attempt, "summary": summary})
            state["status"] = "checkpoint"
            state.pop("active_group", None)
            state.pop("error", None)
            atomic_write(state_path, state)
        _same_source(root, plan)
        state["status"] = "complete"
        atomic_write(state_path, state)
        return status(root, directory)


def status(root: Path, directory: Path) -> dict:
    try:
        plan, state = _read(directory / "plan.json"), _read(directory / "state.json")
        _validate_plan(plan)
        _same_source(root, plan)
        completed = _verified_results(directory, plan, state)
        counts = dict(passed=0, skipped=0, xfailed=0, xpassed=0, failed=0, errors=0)
        for item in completed:
            for key in counts:
                counts[key] += item["summary"][key]
        complete = len(completed) == len(plan["groups"]) and state.get("status") == "complete"
        return {"status": "complete" if complete else "incomplete", "current_source": True,
                "completed_groups": len(completed), "total_groups": len(plan["groups"]),
                "counts": counts, "collection_skips": plan.get("collection_skips", []),
                "last_state": state.get("status"), "directory": str(directory)}
    except Exception as exc:
        return {"status": "unverified", "current_source": False, "reason": str(exc),
                "directory": str(directory)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan", action="store_true", help="Collect only; no test bodies")
    action.add_argument("--run", action="store_true", help="Run/resume serial bounded chunks")
    action.add_argument("--status", action="store_true", help="Verify stored evidence against current source")
    parser.add_argument("--fresh", action="store_true", help="Archive old directory before creating a plan")
    parser.add_argument("--max-files", type=int, default=8)
    parser.add_argument("--output", default=".solve-tier/default-gate")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    directory = (root / args.output).resolve()
    evidence_root = root / ".solve-tier"
    if directory == evidence_root or evidence_root not in directory.parents:
        parser.error("--output must name a directory inside .solve-tier")
    if args.max_files < 1:
        parser.error("--max-files must be positive")
    if args.fresh and args.status:
        parser.error("--fresh requires --plan or --run")
    expected_python = root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if expected_python.exists() and os.path.normcase(os.path.abspath(sys.executable)) != os.path.normcase(str(expected_python.absolute())):
        parser.error(f"Use the repository interpreter: {expected_python}")
    try:
        result = status(root, directory) if args.status else run_plan(
            root, directory, args.max_files, execute=args.run, fresh=args.fresh)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 1 if result["status"] == "unverified" else 0
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        print(f"Default gate refused: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
