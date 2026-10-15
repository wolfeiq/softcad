"""A sweep's two traces, drawn on one scale, reaching the exported page.

The sweep already sends both resolutions to the screen and the panel already
says "the gap between them is this sweep's noise floor". The report did not
carry that at all: `Report.figures` and `line_chart` both existed and nothing
built a figure, so an exported sweep was an exponent with a mark beside it and
no picture of the evidence.

The bug worth guarding against is not a missing chart. It is a chart that
**normalises each trace to its own range**. Two curves scaled independently
are drawn on top of each other whatever their disagreement, so the noise floor
— the one thing the second resolution exists to measure — renders as zero, and
the reader sees perfect agreement precisely when there is none. That is this
project's characteristic failure: not a crash, a beautiful wrong picture.

So the shared scale is tested by construction rather than by inspection: a
known constant offset must appear as a constant, *non-zero* pixel gap.
"""

import re

import pytest

from softcad.report import Quantity, Report, line_chart


def _polylines(svg):
    """Every polyline's points, as lists of (x, y) in SVG user units."""
    return [
        [tuple(float(n) for n in pair.split(",")) for pair in points.split()]
        for points in re.findall(r'points="([^"]+)"', svg)
    ]


class TestSharedScale:
    def test_constant_offset_draws_as_a_constant_nonzero_gap(self):
        """The measurement this chart exists to show must survive the drawing.

        `ys + 1` everywhere is a disagreement of exactly 1 at every point. On
        a shared scale that is one constant pixel gap. Under two independent
        normalisations both traces map to the same range and the gap is 0 —
        the curves coincide and the sweep looks converged when it is not.
        """
        xs = [1.0, 2.0, 3.0, 4.0]
        ys = [10.0, 12.0, 15.0, 20.0]
        svg = line_chart(xs, ys, overlay=[y + 1.0 for y in ys])

        main, over = _polylines(svg)
        gaps = [m[1] - o[1] for m, o in zip(main, over)]
        # Coordinates are written to 2dp, so "constant" means within one
        # rounding unit rather than bit-identical.
        assert max(gaps) - min(gaps) <= 0.02, (
            f"offset drawn as a varying gap: {gaps}")
        assert min(gaps) > 0.5, (
            "a constant offset collapsed to a zero gap, which is what "
            "per-series normalisation does — the noise floor would render "
            "as perfect agreement"
        )

    def test_identical_series_do_coincide(self):
        """The other half of the same claim: agreement must draw as agreement.

        Without this, a chart that simply offset the second trace by a fixed
        amount would pass the test above while lying in the opposite direction.
        """
        xs = [1.0, 2.0, 3.0]
        ys = [4.0, 9.0, 16.0]
        main, over = _polylines(line_chart(xs, ys, overlay=list(ys)))
        assert main == over

    def test_overlay_is_visually_distinguishable(self):
        svg = line_chart([1, 2, 3], [1, 2, 3], overlay=[2, 3, 4],
                         overlay_label="alternate resolution")
        assert svg.count("<polyline") == 2
        assert "stroke-dasharray" in svg, "the two traces must not look alike"
        assert "alternate resolution" in svg

    def test_overlay_of_different_length_is_refused(self):
        """Two series sampled at different points are not one measurement."""
        with pytest.raises(ValueError, match="overlay must match"):
            line_chart([1, 2, 3], [1, 2, 3], overlay=[1, 2])

    def test_non_finite_overlay_is_refused(self):
        with pytest.raises(ValueError, match="non-finite"):
            line_chart([1, 2, 3], [1, 2, 3], overlay=[1, float("nan"), 3])

    def test_a_single_series_still_works(self):
        """The overlay is optional and the old callers must be untouched."""
        svg = line_chart([1, 2, 3], [1, 2, 3])
        assert svg.count("<polyline") == 1
        assert "stroke-dasharray" not in svg


class TestFigureReachesTheExport:
    def test_svg_is_emitted_verbatim_not_escaped(self):
        """A figure that arrives HTML-escaped is a wall of text, not a chart.

        `to_html` escapes everything else in the report on purpose, so this is
        the one place where escaping would be the wrong default and needs
        pinning.
        """
        svg = line_chart([1, 2, 3], [1, 4, 9], overlay=[1, 3, 8],
                         caption="peak against size")
        report = Report(
            title="Parameter sweep: size", tier="tier1",
            quantities=[Quantity(name="size exponent", value=-2.5,
                                 unit="log-log slope",
                                 basis="power-law fit over 5 points",
                                 trustworthy=True)],
            figures=[("peak against size", svg)],
        )
        html = report.to_html()
        assert "<svg" in html and "&lt;svg" not in html
        assert html.count("<polyline") == 2, (
            "both traces must survive into the export; dropping the alternate "
            "one would export the number and discard the evidence for it"
        )

    def test_markdown_export_does_not_pretend_to_have_the_figure(self):
        """Markdown ignores figures, and that is fine as long as it is true.

        Checked because the UI offers both formats side by side: the failure
        to avoid is a markdown export containing a raw `<svg>` blob that most
        markdown readers render as nothing at all.
        """
        svg = line_chart([1, 2], [1, 2])
        report = Report(
            title="s", tier="tier1",
            quantities=[Quantity(name="q", value=1.0, unit="mm",
                                 basis="measured directly", trustworthy=True)],
            figures=[("c", svg)],
        )
        assert "<svg" not in report.to_markdown()


class TestSweepFigureBuilder:
    """`_sweep_figures` is what the analysis path actually calls."""

    def _sweep(self, values, responses, alternate):
        from softcad.sim.sweep import parameter_sweep

        return parameter_sweep(
            lambda v: responses[values.index(v)],
            values,
            parameter="size",
            alternate_solve=(None if alternate is None
                             else lambda v: alternate[values.index(v)]),
        )

    def test_both_resolutions_are_drawn(self):
        from softcad.api.ws import _sweep_figures

        values = [1.0, 2.0, 3.0, 4.0]
        sweep = self._sweep(values, [1.0, 2.0, 4.0, 8.0], [1.1, 2.2, 4.4, 8.8])
        figures = _sweep_figures("size", "peak_displacement", sweep)

        assert len(figures) == 1
        caption, svg = figures[0]
        assert "noise floor" in caption
        assert svg.count("<polyline") == 2

    def test_a_single_resolution_sweep_draws_one_trace(self):
        from softcad.api.ws import _sweep_figures

        values = [1.0, 2.0, 3.0]
        sweep = self._sweep(values, [1.0, 2.0, 4.0], None)
        (caption, svg), = _sweep_figures("size", "peak_displacement", sweep)
        assert svg.count("<polyline") == 1
        assert "noise floor" not in caption, (
            "with one resolution there is no gap to call a noise floor, and "
            "captioning it as though there were would be the same overclaim "
            "in words that the shared scale prevents in pixels"
        )

    def test_an_unplottable_sweep_yields_no_figure_rather_than_raising(self):
        """A missing picture is survivable; an unexportable report is not.

        Driven with a stub rather than a real sweep, deliberately.
        `parameter_sweep` refuses fewer than two values and `line_chart`
        refuses non-finite ones, so neither degenerate case can be produced
        through the front door today — which is exactly why the branch needs a
        test. A defensive guard nothing exercises is a guard nobody knows is
        broken, and a diverged solve returning nan is not a hypothetical.
        """
        from types import SimpleNamespace

        from softcad.api.ws import _sweep_figures

        one_point = SimpleNamespace(values=[1.0], responses=[1.0], alternate=None)
        assert _sweep_figures("size", "peak_displacement", one_point) == []

        nan_run = SimpleNamespace(values=[1.0, 2.0],
                                  responses=[1.0, float("nan")], alternate=None)
        assert _sweep_figures("size", "peak_displacement", nan_run) == []


class TestExportIsReachableFromTheUI:
    """The route existed with nothing pointing at it, which for a user is the
    same as not existing. Session 135 also got this URL wrong in its own tests
    (`/projects/` for `/export/`), so the two sides are pinned together.
    """

    def _panel(self):
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        return (root / "frontend" / "src" / "components"
                / "SweepPanel.tsx").read_text(encoding="utf-8")

    def test_the_panel_links_to_the_registered_route(self):
        from softcad.api.app import app

        source = self._panel()
        # Read from the OpenAPI schema rather than walking `app.routes`: this
        # FastAPI wraps included routers in `_IncludedRouter` objects that
        # carry no `.path`, so the naive walk finds nothing and a test built
        # on it passes by checking an empty set against nothing.
        registered = set(app.openapi()["paths"])
        assert "/export/{project_id}/report.{fmt}" in registered
        assert "/export/${encodeURIComponent(projectId!)}/report.${format}" in source

        for fmt in ("html", "md"):
            assert f"href={{reportUrl('{fmt}'," in source, (
                f"the {fmt} export has no link in the UI"
            )

    def test_the_link_is_tied_to_a_displayed_analysis(self):
        """The displayed analysis identifies the revision for retained reports."""
        source = self._panel()
        link = source.index("href={reportUrl('html', analysis.kind)}")
        guard = source.index("{analysis && (")
        assert guard < link, "the export link must sit inside the analysis block"

    def test_only_formats_the_server_accepts_are_offered(self):
        """Every format the panel links to must be one the route accepts."""
        import inspect
        import re as _re

        from softcad.api import export as export_module

        offered = set(_re.findall(r"href=\{reportUrl\('(\w+)'",
                                  self._panel()))
        assert offered, "the panel offers no export at all"

        body = inspect.getsource(export_module.export_report)
        guard = _re.search(r'fmt not in \(([^)]*)\)', body)
        assert guard, "the format guard moved; this test is now checking nothing"
        accepted = set(_re.findall(r'"(\w+)"', guard.group(1)))
        assert offered <= accepted, (
            f"the UI offers formats the server refuses: {offered - accepted}")


class TestFigureSurvivesTheWholePath:
    """`_sweep_figures` -> `_retain_report` -> `last_report` -> HTTP body.

    The unit tests above check each link. This checks that they are joined:
    it would be entirely possible to build a correct figure, retain a report
    without it, and export a page whose numbers are right and whose evidence
    is missing — which looks like a working export.
    """

    def test_the_chart_arrives_in_the_downloaded_html(self, tmp_path, monkeypatch):
        from types import SimpleNamespace

        from fastapi.testclient import TestClient

        from softcad.api.app import app

        from softcad.api import export as export_module
        from softcad.api import routes as routes_module
        from softcad.api import store as store_module
        from softcad.api import ws as ws_module
        from softcad.api.ws import _retain_report, _sweep_figures

        fresh = store_module.ProjectStore(tmp_path)
        for module in (store_module, ws_module, routes_module, export_module):
            monkeypatch.setattr(module, "store", fresh)
        client = TestClient(app)
        project_id = client.post(
            "/projects", json={"name": "fig", "seed": "loaded_finger"}
        ).json()["id"]

        sweep = SimpleNamespace(values=[1.0, 2.0, 3.0],
                                responses=[1.0, 2.0, 4.0],
                                alternate=[1.05, 2.1, 4.2])
        _retain_report(
            fresh.get(project_id), "Parameter sweep: size", "tier1",
            [Quantity(name="size exponent", value=-2.5, unit="log-log slope",
                      basis="power-law fit over 3 points", trustworthy=True)],
            ["a note"],
            figures=_sweep_figures("size", "peak_displacement", sweep),
            kind="parameter_sweep",
        )

        body = client.get(f"/export/{project_id}/report.html").text
        assert "<svg" in body and "&lt;svg" not in body
        assert body.count("<polyline") == 2, (
            "the alternate-resolution trace did not reach the export, so the "
            "page states an exponent and omits the evidence that it clears "
            "the noise floor"
        )
        assert "noise floor" in body

    def test_a_report_with_no_figure_still_exports(self, tmp_path, monkeypatch):
        """Figures are an addition, not a new requirement."""
        from fastapi.testclient import TestClient

        from softcad.api.app import app

        from softcad.api import export as export_module
        from softcad.api import routes as routes_module
        from softcad.api import store as store_module
        from softcad.api import ws as ws_module
        from softcad.api.ws import _retain_report

        fresh = store_module.ProjectStore(tmp_path)
        for module in (store_module, ws_module, routes_module, export_module):
            monkeypatch.setattr(module, "store", fresh)
        client = TestClient(app)
        project_id = client.post(
            "/projects", json={"name": "nofig", "seed": "loaded_finger"}
        ).json()["id"]

        _retain_report(
            fresh.get(project_id), "Material comparison", "tier1",
            [Quantity(name="ratio", value=2.0, unit="x",
                      basis="one shared mesh; the tier error cancels",
                      trustworthy=True)],
            [],
            kind="material_table",
        )
        resp = client.get(f"/export/{project_id}/report.html")
        assert resp.status_code == 200
        assert "<svg" not in resp.text


class TestTheClipDoesNotEatTheData:
    """The clip was added because the docstring had claimed it for eight
    sessions without it existing. A clip is also the kind of fix that quietly
    creates the defect it was meant to prevent: every endpoint lands exactly
    on the plot box edge, so an exact clip halves each endpoint marker and the
    outer half of the line. Both directions are pinned.
    """

    def _clip(self, svg):
        m = re.search(r'clipPath id="[^"]+"><rect x="([\d.-]+)" y="([\d.-]+)" '
                      r'width="([\d.-]+)" height="([\d.-]+)"', svg)
        assert m, "no clipPath in the chart"
        return tuple(float(v) for v in m.groups())

    def test_every_marker_survives_the_clip(self):
        svg = line_chart([1, 2, 3], [10, 20, 30], overlay=[11, 21, 31])
        cx, cy, cw, ch = self._clip(svg)
        dots = [(float(a), float(b), float(r)) for a, b, r in re.findall(
            r'circle cx="([\d.-]+)" cy="([\d.-]+)" r="([\d.-]+)"', svg)]
        assert len(dots) == 3
        for x, y, r in dots:
            assert cx <= x - r and x + r <= cx + cw, "a marker is clipped sideways"
            assert cy <= y - r and y + r <= cy + ch, "a marker is clipped vertically"

    def test_the_clip_still_shields_the_axis_labels(self):
        """The whole point of clipping. Values are placed at `pad_l - 6` with
        `text-anchor="end"`, so the y labels occupy x < 46."""
        cx, cy, _, ch = self._clip(line_chart([1, 2, 3], [10, 20, 30]))
        assert cx > 46, "the clip reaches into the y-axis labels"
        assert cy + ch < 198, "the clip reaches into the x-axis labels"

    def test_the_series_is_actually_inside_the_clip_group(self):
        """A clipPath defined and never referenced is the prose guard again."""
        svg = line_chart([1, 2, 3], [1, 2, 3], overlay=[2, 3, 4])
        clip_id = re.search(r'clipPath id="([^"]+)"', svg).group(1)
        group = re.search(r'<g clip-path="url\(#' + clip_id + r'\)">(.*?)</g>',
                          svg, re.S)
        assert group, "the clip is defined but nothing is drawn inside it"
        assert group.group(1).count("<polyline") == 2
        assert "<circle" in group.group(1)

    def test_two_charts_on_one_page_do_not_share_a_clip_id(self):
        """A shared id applies the first chart's box to the second.

        The id is keyed on drawn geometry and dimensions, so charts with
        different shapes or different sizes get different ids.
        """
        def clip_id(*a, **k):
            return re.search(r'clipPath id="([^"]+)"',
                             line_chart(*a, **k)).group(1)

        straight = clip_id([1, 2, 3], [1, 2, 3])
        curved = clip_id([1, 2, 3], [1, 2, 9])
        wider = clip_id([1, 2, 3], [1, 2, 3], width=600)
        assert len({straight, curved, wider}) == 3

    def test_identical_geometry_may_share_an_id_and_that_is_correct(self):
        """A deliberate non-guarantee, recorded because it looks like a bug.

        The y axis autoscales, so `[1,2,3]` and `[5,6,7]` draw the *same line*
        — only the axis labels differ, and those sit outside the clip. The two
        charts therefore need the same clip box, and sharing an id for it is
        right. Pinned so nobody 'fixes' it by hashing the raw data, and as a
        reminder of what a chart without its labels does not tell you.
        """
        def clip_id(ys):
            return re.search(r'clipPath id="([^"]+)"',
                             line_chart([1, 2, 3], ys)).group(1)

        assert clip_id([1, 2, 3]) == clip_id([5, 6, 7])


class TestTheChartIsDrawnInTheSpaceTheAnswerLivesIn:
    """A sweep reports a log-log slope. Drawn on linear axes, the two
    resolutions' *constant relative* disagreement is rendered proportional to
    the response — the noise floor appears to grow with the value when it is
    flat. Measured on an `x**-2.5` sweep over 8..22: a uniform 2% offset gives
    a 0.30 px gap at the small end and 3.70 px at the large one.
    """

    XS = [8.0, 11.0, 14.0, 17.0, 20.0, 22.0]

    def _ys(self):
        return [x ** -2.5 * 1e4 for x in self.XS]

    def _gaps(self, svg):
        pts = [[tuple(float(n) for n in p.split(",")) for p in s.split()]
               for s in re.findall(r'points="([^"]+)"', svg)]
        return [a[1] - b[1] for a, b in zip(pts[0], pts[1])]

    def test_a_constant_relative_offset_draws_flat_on_log_axes(self):
        ys = self._ys()
        gaps = self._gaps(line_chart(self.XS, ys, overlay=[y * 1.02 for y in ys],
                                     log_axes=True))
        assert max(gaps) - min(gaps) <= 0.02, (
            f"a uniform 2% offset is not drawn uniformly: {gaps}")
        assert min(gaps) > 0.5, "and it must still be visible"

    def test_the_same_data_is_distorted_on_linear_axes(self):
        """The measurement that motivated the log axes, kept as a test.

        If this ever stops holding, the log axes stopped being necessary and
        the reason recorded in the docstring is no longer true.
        """
        ys = self._ys()
        gaps = self._gaps(line_chart(self.XS, ys, overlay=[y * 1.02 for y in ys]))
        assert max(gaps) / min(gaps) > 5.0, (
            "linear axes no longer distort a constant relative offset; the "
            "justification for log_axes needs re-deriving")

    def test_ticks_stay_in_the_original_units(self):
        """A reader must never have to exponentiate an axis label by hand."""
        svg = line_chart(self.XS, self._ys(), log_axes=True)
        assert ">8</text>" in svg and ">22</text>" in svg

    def test_a_log_axis_says_so(self):
        svg = line_chart(self.XS, self._ys(), log_axes=True,
                         x_label="size", y_label="peak")
        assert "size (log)" in svg and "peak (log)" in svg
        linear = line_chart(self.XS, self._ys(), x_label="size", y_label="peak")
        assert "(log)" not in linear

    def test_non_positive_data_falls_back_to_linear_rather_than_raising(self):
        """A log axis cannot show a zero or a sign change. Losing the picture
        entirely would be a worse trade than an imperfect one."""
        svg = line_chart([1.0, 2.0, 3.0], [0.0, 1.0, 2.0], log_axes=True,
                         x_label="s")
        assert "(log)" not in svg
        assert "<polyline" in svg

    def test_the_sweep_figure_uses_it(self):
        from types import SimpleNamespace

        from softcad.api.ws import _sweep_figures

        ys = self._ys()
        sweep = SimpleNamespace(values=self.XS, responses=ys,
                                alternate=[y * 1.02 for y in ys])
        (_, svg), = _sweep_figures("size", "peak_displacement", sweep)
        assert "(log)" in svg, "the sweep's chart is not in log-log space"
        assert max(self._gaps(svg)) - min(self._gaps(svg)) <= 0.02
