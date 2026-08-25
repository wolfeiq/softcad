"""HTML export — the same guards, and one new way to lose a quantity.

`to_markdown` refuses to quote a number without its qualification. A second
renderer is a second chance to drop that on the floor, so these check the
guards survive the format change, plus the failure mode HTML adds that
markdown does not have.
"""

import pytest

from softcad.report import Quantity, Report, line_chart


def _report(**overrides):
    quantities = overrides.pop("quantities", [
        Quantity(name="peak strain", value=0.0115, unit="strain",
                 basis="single element; valid where strain < 0.05 & mesh is fine",
                 trustworthy=False),
        Quantity(name="fill time", value=0.385, unit="s",
                 basis="source-limited", trustworthy=True),
    ])
    kwargs = dict(title="Finger <v2> & rev", tier="tier1",
                  quantities=quantities, geometry={"wall": "1.5 mm"},
                  loads=["60 kPa"])
    kwargs.update(overrides)
    return Report(**kwargs)


def test_markup_characters_are_escaped_everywhere():
    """The failure HTML adds. An unescaped `<` opens a tag and a browser
    swallows everything to the next `>`, so a basis reading "valid where
    strain < 0.05" loses its qualification — not corrupted, **absent**. That
    is exactly the laundering this module exists to prevent, arriving
    through the renderer rather than the caller.
    """
    page = _report().to_html()

    assert "&lt; 0.05" in page          # present, as text
    assert "< 0.05" not in page         # never as markup
    assert "&amp;" in page
    assert "&lt;v2&gt;" in page         # the title too


def test_the_qualification_survives_as_readable_text():
    """Escaped is not enough on its own — the words have to still be there,
    since the point of a basis is that someone reads it."""
    page = _report().to_html()
    assert "single element" in page
    assert "mesh is fine" in page       # the part after the `<` survives


def test_every_unqualified_quantity_is_marked_in_its_own_row():
    """The same invariance `to_markdown` carries. A row is what gets copied
    out of a table, so the mark has to travel with it."""
    report = _report()
    page = report.to_html()

    for quantity in report.quantities:
        rows = [line for line in page.splitlines()
                if line.startswith("<tr") and quantity.name in line]
        assert len(rows) == 1
        marked = "UNVERIFIED" in rows[0] or "NOT CHECKED" in rows[0]
        assert marked is (not quantity.qualified)


def test_the_uncertifiable_banner_precedes_the_results():
    """A reader who has already read the number has already taken it."""
    page = _report().to_html()
    assert "not certifiable" in page
    assert page.index("not certifiable") < page.index("<h2>Results")


def test_a_certifiable_report_carries_no_banner():
    report = _report(quantities=[
        Quantity(name="air required", value=7.1e-6, unit="m^3",
                 basis="isothermal ideal gas at ambient", trustworthy=True),
    ])
    page = report.to_html()
    assert report.certifiable
    assert "not certifiable" not in page


def test_values_survive_the_second_renderer():
    report = _report()
    page = report.to_html()
    for quantity in report.quantities:
        assert f"{quantity.value:.6g}" in page


def test_the_page_is_self_contained():
    """A report is emailed as one file. It must not fetch anything, because
    a reader offline or behind a firewall would silently get a different
    document from the one that was reviewed."""
    page = _report().to_html()
    for external in ("http://", "https://", "<script", "<link", "<img"):
        assert external not in page.lower() or external == "<img"
    assert "<script" not in page.lower()
    assert "<link" not in page.lower()


def test_the_envelope_and_its_caveats_render():
    from softcad.report import TIER_ENVELOPES

    import html as _html

    page = _report().to_html()
    assert "0.36-0.56" in page
    for caveat in TIER_ENVELOPES["tier1"].caveats:
        # escaped, not verbatim: one caveat contains "Young's" and the
        # apostrophe is escaped along with everything else. Comparing
        # against the raw text would have read as a missing caveat.
        assert _html.escape(caveat, quote=True) in page
    assert "Young&#x27;s modulus" in page


# --- figures ---------------------------------------------------------------


def test_a_chart_is_valid_self_contained_svg():
    svg = line_chart([1, 2, 3, 4], [10.0, 12.5, 13.0, 13.1],
                     caption="deflection vs resolution",
                     x_label="resolution", y_label="mm")
    assert svg.startswith("<svg") and svg.endswith("</svg>")
    assert "xmlns=" in svg
    assert svg.count("<circle") == 4          # one marker per point
    assert "polyline" in svg
    assert "http://www.w3.org/2000/svg" in svg   # the one allowed URL: a namespace


def test_a_chart_escapes_its_labels():
    svg = line_chart([1, 2], [1.0, 2.0], caption="a & b", x_label="<x>")
    assert "&amp;" in svg
    assert "&lt;x&gt;" in svg
    assert "<x>" not in svg


def test_figures_render_with_their_caption_and_markdown_ignores_them():
    svg = line_chart([1, 2, 3], [1.0, 2.0, 2.5])
    report = _report(figures=[("mesh convergence", svg)])

    page = report.to_html()
    assert "<figure>" in page
    assert "mesh convergence" in page
    assert svg in page

    # markdown has no way to carry an SVG, and silently dropping it is
    # better than emitting markup a markdown reader will not render
    assert "<svg" not in report.to_markdown()


def test_a_chart_refuses_what_it_cannot_plot():
    with pytest.raises(ValueError, match="must match in length"):
        line_chart([1, 2, 3], [1.0, 2.0])
    with pytest.raises(ValueError, match="at least two points"):
        line_chart([1], [1.0])
    with pytest.raises(ValueError, match="non-finite"):
        line_chart([1, 2], [1.0, float("nan")])
    with pytest.raises(ValueError, match="non-finite"):
        line_chart([1, 2], [1.0, float("inf")])


def test_a_flat_series_does_not_divide_by_zero():
    """A converged sweep is flat, which is the case a chart is most likely
    to be asked to draw."""
    svg = line_chart([1, 2, 3], [5.0, 5.0, 5.0])
    assert "<svg" in svg
    assert "nan" not in svg.lower()
