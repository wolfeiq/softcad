"""An analysis carries what its solves said, not only what its result was.

2.67 routed mesher and solver warnings to the user on the *solve* path and
recorded that the analysis path still dropped them. That is the path where it
matters more: a parameter sweep is `2N` solves, every one of which can trip the
mesh-grading check, and the user was told none of it — while the exported
report, whose whole reason for existing is that a caveat should not evaporate
when a number is shared, carried none of it either.

The notes are merged into each analysis's own `notes` list rather than given a
new field, so they render in the panel and travel into `_retain_report`
without a second mechanism to keep in step.

**The cap is the interesting part.** A single solve raises few warnings and
they de-duplicate. An analysis does not: the grading warning quotes the
concentration it measured, so `2N` solves give `2N` distinct paragraphs.
Twenty near-identical blocks bury the result as effectively as saying nothing.
Past `SOLVER_NOTE_LIMIT` the remainder collapses into a line that states how
many there were — this project's rule is that a list which quietly stops is
worse than a long one, because it reads as "that was all".
"""

from __future__ import annotations

import warnings

import pytest

from softcad.api import ws


def _emit(count: int, prefix: str = "mesh note"):
    """A callable standing in for a solve that warns `count` distinct times."""
    def run():
        for i in range(count):
            warnings.warn(f"{prefix} {i}: concentration {i / 1000:.3f}", RuntimeWarning)
        return "result"
    return run


class TestTheCapIsNeverSilent:
    def test_under_the_limit_everything_is_kept(self):
        _, notes = ws._capturing_solver_notes(_emit(ws.SOLVER_NOTE_LIMIT))
        assert len(notes) == ws.SOLVER_NOTE_LIMIT
        assert not any("further distinct" in n for n in notes)

    def test_over_the_limit_the_remainder_is_counted(self):
        _, notes = ws._capturing_solver_notes(_emit(ws.SOLVER_NOTE_LIMIT + 5))
        assert len(notes) == ws.SOLVER_NOTE_LIMIT + 1
        assert "5 further distinct solver warnings" in notes[-1]

    def test_the_count_is_the_real_number_hidden(self):
        """A cap that misreports how much it hid is worse than one that hides
        it — the reader would think they had seen nearly everything."""
        for extra in (1, 3, 17):
            _, notes = ws._capturing_solver_notes(_emit(ws.SOLVER_NOTE_LIMIT + extra))
            assert f"{extra} further distinct solver warning" in notes[-1]

    def test_one_hidden_warning_reads_singular(self):
        _, notes = ws._capturing_solver_notes(_emit(ws.SOLVER_NOTE_LIMIT + 1))
        assert "1 further distinct solver warning from" in notes[-1]
        assert "warnings" not in notes[-1].split("from")[0]

    def test_the_kept_notes_are_the_first_ones(self):
        _, notes = ws._capturing_solver_notes(_emit(ws.SOLVER_NOTE_LIMIT + 4))
        assert notes[0].startswith("mesh note 0")
        assert notes[ws.SOLVER_NOTE_LIMIT - 1].startswith(
            f"mesh note {ws.SOLVER_NOTE_LIMIT - 1}")

    def test_the_summary_says_where_the_rest_are(self):
        _, notes = ws._capturing_solver_notes(_emit(ws.SOLVER_NOTE_LIMIT + 2))
        assert "server log" in notes[-1]

    def test_identical_warnings_still_collapse_before_the_cap(self):
        """Dedup runs first, so a single repeated warning never triggers the
        cap and never reports phantom hidden ones."""
        def repeated():
            for _ in range(50):
                warnings.warn("the same thing", RuntimeWarning)
            return None

        _, notes = ws._capturing_solver_notes(repeated)
        assert notes == ["the same thing"]


class TestEveryAnalysisIsWired:
    """Three analyses, each running solves of its own. One left unwired would
    be silent in exactly the way this fire is closing."""

    def _source(self, fn) -> str:
        import inspect

        return inspect.getsource(fn)

    @pytest.mark.parametrize("fn_name", [
        "_run_analysis", "_run_material_table", "_run_strain_margin",
    ])
    def test_it_captures_and_merges(self, fn_name):
        source = self._source(getattr(ws, fn_name))
        assert "_capturing_solver_notes" in source, fn_name
        assert "notes.extend(solver_notes)" in source, fn_name

    @pytest.mark.parametrize("fn_name", [
        "_run_analysis", "_run_material_table", "_run_strain_margin",
    ])
    def test_the_merge_happens_before_the_report_is_retained(self, fn_name):
        """Otherwise the screen carries the caveat and the exported page does
        not, which is the split `Report` exists to prevent."""
        source = self._source(getattr(ws, fn_name))
        assert source.index("notes.extend(solver_notes)") < source.index("_retain_report"), fn_name


class TestTheyReachTheClientAndTheExport:
    def test_a_sweep_carries_its_solver_warnings(self, tmp_path, monkeypatch):
        """End to end over the wire, with a sweep whose solve warns."""
        from fastapi.testclient import TestClient

        from softcad.api import export as export_module
        from softcad.api import routes as routes_module
        from softcad.api import store as store_module
        from softcad.api.app import app
        from softcad.sim import harness as harness_module

        fresh = store_module.ProjectStore(tmp_path)
        for module in (store_module, ws, routes_module, export_module):
            monkeypatch.setattr(module, "store", fresh)
        client = TestClient(app)
        pid = client.post("/projects",
                          json={"name": "n", "seed": "loaded_finger"}).json()["id"]

        import numpy as np

        from softcad.sim.sweep import SweepResult

        values = np.array([8.0, 12.0, 16.0, 22.0])
        responses = np.array([8.0, 3.0, 1.6, 1.0])

        def warning_sweep(*a, **k):
            warnings.warn("this mesh is graded badly", RuntimeWarning)
            return SweepResult(parameter="size", values=values,
                               responses=responses, alternate=responses * 1.02)

        monkeypatch.setattr(harness_module, "sweep_document", warning_sweep)

        with client.websocket_connect(f"/ws/{pid}") as sock:
            sock.receive_json()
            sock.receive_json()
            sock.send_json({"type": "run_analysis", "kind": "parameter_sweep",
                            "request_id": "r1",
                            "params": {"node_id": "n", "parameter": "size",
                                       "values": list(values)}})
            for _ in range(20):
                msg = sock.receive_json()
                if msg.get("type") in {"analysis", "error"}:
                    break

        assert msg["type"] == "analysis", msg.get("message")
        assert any("graded badly" in n for n in msg["notes"]), msg["notes"]

        # and the exported page carries it too
        page = client.get(f"/export/{pid}/report.md?kind=parameter_sweep")
        assert page.status_code == 200
        assert "graded badly" in page.text
