"""Pytest evidence plugin for default_gate; deliberately imports no Softcad code."""
from __future__ import annotations

import json
import os
from json import dump as dump_report
from os import replace as replace_report
from pathlib import Path
from tempfile import mkstemp as report_tempfile
import time

import pytest


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Tests inject I/O failures into shared stdlib modules. Evidence must
    # still report the test call before pytest tears those fixtures down.
    fd, name = report_tempfile(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            dump_report(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(7):
            try:
                replace_report(name, path)
                break
            except PermissionError as exc:
                if getattr(exc, "winerror", None) not in (5, 32) or attempt == 6:
                    raise
                time.sleep(0.025 * 2**attempt)
    finally:
        if os.path.exists(name):
            os.unlink(name)


class Evidence:
    def __init__(self, output: Path, expected: list[str] | None):
        self.output = output
        self.expected = expected
        self.data = {
            "version": 1, "collected": [], "collection_complete": False,
            "collection_errors": [], "collection_skips": [], "reports": [], "session_finished": False,
            "exitstatus": None,
        }
        self.save()

    def save(self):
        _write(self.output, self.data)

    @pytest.hookimpl(trylast=True)
    def pytest_collection_finish(self, session):
        ids = [item.nodeid for item in session.items]
        self.data["collected"] = ids
        self.data["collection_complete"] = True
        if self.expected is not None and ids != self.expected:
            self.data["collection_errors"].append("Collected node IDs differ from frozen plan")
            self.save()
            raise pytest.UsageError("default-gate collection differs from the frozen plan")
        self.save()

    def pytest_collectreport(self, report):
        if report.failed:
            self.data["collection_errors"].append(str(report.nodeid))
            self.save()
        elif report.skipped:
            self.data["collection_skips"].append({
                "nodeid": str(report.nodeid), "reason": str(report.longrepr),
            })
            self.save()

    def pytest_runtest_logreport(self, report):
        item = {"nodeid": report.nodeid, "when": report.when, "outcome": report.outcome}
        if hasattr(report, "wasxfail"):
            item["wasxfail"] = str(report.wasxfail)
        self.data["reports"].append(item)
        self.save()

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(self, session, exitstatus):
        self.data["session_finished"] = True
        self.data["exitstatus"] = int(exitstatus)
        self.save()


def pytest_configure(config):
    output = os.environ.get("SOFTCAD_GATE_REPORT")
    if not output:
        raise pytest.UsageError("SOFTCAD_GATE_REPORT is required by default_gate_probe")
    expected_path = os.environ.get("SOFTCAD_GATE_EXPECTED")
    expected = None
    if expected_path:
        expected = json.loads(Path(expected_path).read_text(encoding="utf-8"))
        if not isinstance(expected, list) or not all(isinstance(item, str) for item in expected):
            raise pytest.UsageError("Invalid frozen node-ID manifest")
    config.pluginmanager.register(Evidence(Path(output), expected), "softcad-default-gate-evidence")
