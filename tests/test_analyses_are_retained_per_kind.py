"""A sweep and a strain margin no longer overwrite each other.

Recorded as not-done twice — in 2.33 ("a user who runs a sweep and then a
strain margin can export only the second") and again in 2.41 ("a sweep-then-
strain sequence loses the first"). `ProjectRecord` had one `last_report` slot,
so the second analysis replaced the first and the only symptom was that the
downloaded file described a different analysis than the user meant. Nothing
errored; the export was a real report of the wrong run, which is this
project's signature failure shape in a place with no physics in it.

The three analyses answer different questions — how the response scales with a
parameter, which material bends furthest, how close the part is to tearing —
so none of them is a replacement for another.

Verified by invariance rather than by a closed form, because the claim is
about state, not about a number: running A then B must leave A's report
byte-identical to its snapshot before B on the same input revision, and any document edit must
drop both rather than one.
"""

from __future__ import annotations

import pytest

from softcad.api import ws
from softcad.api.store import ProjectRecord
from softcad.report import Quantity
from softcad.tree.document import Document
from softcad.tree.nodes import NODE_TYPES


def _record() -> ProjectRecord:
    doc = Document()
    doc.add(NODE_TYPES["Box"](name="B", params={"size": [10, 10, 10]}))
    return ProjectRecord(id="p", name="p", document=doc)


def _quantity(value: float) -> Quantity:
    return Quantity(name="q", value=value, unit="mm",
                    basis="a closed form, so this passes __post_init__")


def _retain(record, kind: str, title: str, value: float = 1.0) -> None:
    ws._retain_report(record, title, "tier1", [_quantity(value)], [], kind=kind)


class TestOneSlotPerKind:
    def test_a_second_analysis_does_not_evict_the_first(self):
        """The defect, stated directly."""
        record = _record()
        _retain(record, "parameter_sweep", "Parameter sweep: wall")
        _retain(record, "strain_margin", "Strain margin")

        assert set(record.reports) == {"parameter_sweep", "strain_margin"}
        assert record.reports["parameter_sweep"].title == "Parameter sweep: wall"

    def test_the_sweep_survives_byte_identical(self):
        """Not merely present — unchanged. A retained-but-mutated report would
        pass a presence check and still export the wrong numbers."""
        record = _record()
        _retain(record, "parameter_sweep", "Parameter sweep: wall", 3.5)
        expected = record.reports["parameter_sweep"].to_markdown()
        _retain(record, "material_table", "Material comparison", 9.9)
        _retain(record, "strain_margin", "Strain margin", 0.1)

        assert record.reports["parameter_sweep"].to_markdown() == expected

    def test_re_running_a_kind_replaces_only_that_kind(self):
        record = _record()
        _retain(record, "parameter_sweep", "Parameter sweep: wall", 1.0)
        _retain(record, "strain_margin", "Strain margin")
        _retain(record, "parameter_sweep", "Parameter sweep: thickness", 2.0)

        assert record.reports["parameter_sweep"].title == "Parameter sweep: thickness"
        assert "strain_margin" in record.reports
        assert len(record.reports) == 2

    def test_last_report_is_still_the_most_recent(self):
        """The export route defaults to it, and the panel's own button means
        'the analysis on screen'."""
        record = _record()
        _retain(record, "parameter_sweep", "Parameter sweep: wall")
        _retain(record, "strain_margin", "Strain margin")
        assert record.last_report is record.reports["strain_margin"]

        _retain(record, "parameter_sweep", "Parameter sweep: wall")
        assert record.last_report is record.reports["parameter_sweep"]

    def test_insertion_order_is_recency(self):
        """`list(record.reports)` is what the client is sent, newest last."""
        record = _record()
        _retain(record, "strain_margin", "Strain margin")
        _retain(record, "parameter_sweep", "Parameter sweep: wall")
        assert list(record.reports) == ["strain_margin", "parameter_sweep"]

        _retain(record, "strain_margin", "Strain margin")
        assert list(record.reports) == ["parameter_sweep", "strain_margin"]


class TestAnEditDropsGeometryReports:
    """Geometry reports expire; independent material-data evidence survives."""

    def test_invalidate_clears_every_kind(self):
        record = _record()
        _retain(record, "parameter_sweep", "Parameter sweep: wall")
        _retain(record, "material_table", "Material comparison")
        _retain(record, "strain_margin", "Strain margin")

        record.invalidate_solve()

        assert record.reports == {}
        assert record.last_report is None

    def test_only_the_material_data_report_survives(self):
        """A material curve is independent of the edited shape (#31)."""
        record = _record()
        for kind in ws.ANALYSIS_KINDS:
            _retain(record, kind, kind)
        record.invalidate_solve()
        assert set(record.reports) == {"material_fit"}
        assert record.last_report is record.reports["material_fit"]


@pytest.fixture
def client_and_project(tmp_path, monkeypatch):
    """A real app against a fresh store, so the export route is exercised."""
    from fastapi.testclient import TestClient

    from softcad.api import export as export_module
    from softcad.api import routes as routes_module
    from softcad.api import store as store_module
    from softcad.api.app import app

    fresh = store_module.ProjectStore(tmp_path)
    for module in (store_module, ws, routes_module, export_module):
        monkeypatch.setattr(module, "store", fresh)
    client = TestClient(app)
    pid = client.post("/projects", json={"name": "r", "seed": "loaded_finger"}).json()["id"]
    return client, pid, fresh.get(pid)


class TestBothAnalysesCanBeDownloaded:
    """The capability, at the route a user actually hits."""

    def test_the_sweep_is_still_exportable_after_a_strain_margin(
            self, client_and_project):
        client, pid, record = client_and_project
        _retain(record, "parameter_sweep", "Parameter sweep: wall")
        _retain(record, "strain_margin", "Strain margin")

        page = client.get(f"/export/{pid}/report.html?kind=parameter_sweep")
        assert page.status_code == 200
        assert "Parameter sweep: wall" in page.text
        assert "Strain margin" not in page.text

    def test_each_kind_exports_its_own_report(self, client_and_project):
        client, pid, record = client_and_project
        _retain(record, "parameter_sweep", "Parameter sweep: wall")
        _retain(record, "material_table", "Material comparison")
        _retain(record, "strain_margin", "Strain margin")

        for kind, title in [("parameter_sweep", "Parameter sweep: wall"),
                            ("material_table", "Material comparison"),
                            ("strain_margin", "Strain margin")]:
            page = client.get(f"/export/{pid}/report.md?kind={kind}")
            assert page.status_code == 200, kind
            assert title in page.text, kind

    def test_omitting_the_kind_still_gives_the_most_recent(self, client_and_project):
        """Unchanged behaviour — the panel's existing button relies on it."""
        client, pid, record = client_and_project
        _retain(record, "parameter_sweep", "Parameter sweep: wall")
        _retain(record, "strain_margin", "Strain margin")

        page = client.get(f"/export/{pid}/report.md")
        assert page.status_code == 200
        assert "Strain margin" in page.text

    def test_the_filename_names_the_kind(self, client_and_project):
        """Two exports of one project would otherwise both land as
        `<project>-report.html` and overwrite each other."""
        client, pid, record = client_and_project
        _retain(record, "parameter_sweep", "Parameter sweep: wall")
        _retain(record, "strain_margin", "Strain margin")

        sweep = client.get(f"/export/{pid}/report.html?kind=parameter_sweep")
        strain = client.get(f"/export/{pid}/report.html?kind=strain_margin")
        first = sweep.headers["content-disposition"]
        second = strain.headers["content-disposition"]
        assert "parameter_sweep" in first and "strain_margin" in second
        assert first != second

    def test_asking_for_one_that_was_not_run_names_what_was(self, client_and_project):
        """A bare 409 reads as "nothing has been run" and sends the user off to
        re-run an analysis they already have."""
        client, pid, record = client_and_project
        _retain(record, "parameter_sweep", "Parameter sweep: wall")

        resp = client.get(f"/export/{pid}/report.md?kind=strain_margin")
        assert resp.status_code == 409
        assert "parameter_sweep" in resp.json()["detail"]

    def test_an_edit_drops_both_downloads(self, client_and_project):
        client, pid, record = client_and_project
        _retain(record, "parameter_sweep", "Parameter sweep: wall")
        _retain(record, "strain_margin", "Strain margin")
        record.invalidate_solve()

        for kind in ("parameter_sweep", "strain_margin"):
            assert client.get(f"/export/{pid}/report.md?kind={kind}").status_code == 409
        assert client.get(f"/export/{pid}/report.md").status_code == 409


class TestThePanel:
    """Cross-boundary: the kinds are strings in TypeScript and a tuple in
    Python, and nothing but a test connects them."""

    def _source(self) -> str:
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        return (root / "frontend" / "src" / "components"
                / "SweepPanel.tsx").read_text(encoding="utf-8")

    def _labelled_kinds(self) -> set:
        import re

        source = self._source()
        start = source.index("const ANALYSIS_LABELS")
        block = source[start:source.index("}", start)]
        return set(re.findall(r"^\s+(\w+):", block, re.M))

    def test_every_server_kind_has_a_label(self):
        kinds = self._labelled_kinds()
        assert kinds, "the parse found no labels — the test is broken, not the code"
        assert kinds == set(ws.ANALYSIS_KINDS)

    def test_it_lists_the_other_retained_analyses(self):
        source = self._source()
        assert "also still exportable" in source
        assert "retained" in source

    def test_the_export_links_name_the_kind(self, client_and_project):
        """Without `?kind=`, every link would fetch the most recent report and
        the list would be three ways to download the same file.

        Execute the panel's current URL helper, then follow its actual URLs
        through the app. The helper also pins the displayed input identity.
        """
        import json
        from pathlib import Path
        import shutil
        import subprocess
        from urllib.parse import parse_qs, urlsplit

        root = Path(__file__).resolve().parents[1]
        node = shutil.which("node")
        if node is None or not (root / "frontend/node_modules/typescript").is_dir():
            pytest.skip("executing the frontend helper requires Node.js and installed frontend dependencies")

        client, pid, record = client_and_project
        titles = {"parameter_sweep": "Parameter sweep: wall", "strain_margin": "Strain margin"}
        for kind, title in titles.items():
            _retain(record, kind, title)
        source = self._source()
        for fmt in ("html", "md"):
            assert f"href={{reportUrl('{fmt}', kind)}}" in source
        start = source.index("const reportUrl =")
        end = source.index("\n  }", start) + len("\n  }")
        helper = source[start:end]
        script = """
import fs from 'node:fs';
import ts from 'typescript';
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const code = ts.transpileModule(input.helper, {
  compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ESNext }
}).outputText;
const run = new Function('projectId', 'analysis', 'requests', code +
  ';return requests.map(({format,kind}) => ({format,kind,url:reportUrl(format,kind)}));');
process.stdout.write(JSON.stringify(run(input.projectId, input.analysis, input.requests)));
"""
        requests = [{"format": fmt, "kind": kind} for fmt in ("html", "md") for kind in titles]
        executed = subprocess.run([node, "--input-type=module", "--eval", script],
            input=json.dumps({"helper": helper, "projectId": pid,
                              "analysis": {"revision_id": record.revision_id}, "requests": requests}),
            cwd=root / "frontend", text=True, capture_output=True, timeout=20, check=True)
        links = json.loads(executed.stdout)
        assert len(links) == len(requests)
        for link in links:
            query = parse_qs(urlsplit(link["url"]).query)
            assert query == {"kind": [link["kind"]], "expected_revision_id": [record.revision_id]}
            downloaded = client.get(link["url"])
            assert downloaded.status_code == 200, downloaded.text
            assert titles[link["kind"]] in downloaded.text
            assert link["kind"] in downloaded.headers["content-disposition"]
            for other_kind, other_title in titles.items():
                if other_kind != link["kind"]:
                    assert other_title not in downloaded.text

    def test_the_on_screen_analysis_is_not_repeated_in_the_list(self):
        source = self._source()
        assert "filter((k) => k !== analysis?.kind)" in source

    def test_a_missing_retained_field_does_not_break_the_panel(self):
        """An older server sends no `retained`. Losing the export list is
        acceptable; losing the results on screen is not."""
        assert "analysis?.retained ?? []" in self._source()

    def test_it_explains_geometry_and_material_retention(self):
        """The retention rule is the risky part and must be visible where the
        links are, not only in the 409 a user gets after clicking."""
        assert "Geometry-dependent reports" in self._source()
        assert "cleared when it changes" in self._source()
        assert "Material-fit reports depend on their supplied" in self._source()


class TestTheKindMustBeOneTheExportCanAskFor:
    def test_an_unkeyed_report_is_refused(self):
        record = _record()
        with pytest.raises(ValueError, match="cannot retain a report under kind"):
            ws._retain_report(record, "t", "tier1", [_quantity(1.0)], [], kind=None)

    def test_an_unknown_kind_is_refused(self):
        record = _record()
        with pytest.raises(ValueError, match="expected one of"):
            _retain(record, "not_a_kind", "t")

    def test_the_message_names_the_kinds(self):
        record = _record()
        with pytest.raises(ValueError) as caught:
            _retain(record, "nope", "t")
        for kind in ws.ANALYSIS_KINDS:
            assert kind in str(caught.value)

    def test_every_analysis_kind_is_retainable(self):
        """Cross-check: if a fourth analysis is added to ANALYSIS_KINDS and
        never retained, it would be exportable only as `last_report`."""
        record = _record()
        for kind in ws.ANALYSIS_KINDS:
            _retain(record, kind, kind)
        assert set(record.reports) == set(ws.ANALYSIS_KINDS)
