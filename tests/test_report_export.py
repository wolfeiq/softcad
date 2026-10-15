"""The last analysis, as a document that survives leaving the screen.

A screenshot of an exponent carries no envelope, no mark, and no note saying
why it might not be an answer. Every caveat this project spent sessions
attaching evaporates at the moment a number gets shared, which is the failure
this export exists to prevent — so what these tests check is not that a file
comes back, but that nothing was lost on the way into it.
"""

import pytest
from fastapi.testclient import TestClient

from softcad.api import ws as ws_module
from softcad.api.app import app
from softcad.report import Quantity, Report


@pytest.fixture()
def project(tmp_path, monkeypatch):
    from softcad.api import export as export_module
    from softcad.api import routes as routes_module
    from softcad.api import store as store_module

    fresh = store_module.ProjectStore(tmp_path)
    for module in (store_module, ws_module, routes_module, export_module):
        monkeypatch.setattr(module, "store", fresh)
    client = TestClient(app)
    made = client.post("/projects", json={"name": "report", "seed": "loaded_finger"})
    return client, made.json()["id"], fresh


def _report():
    """One verified quantity and one not, plus a basis containing `<`."""
    return Report(
        title="Parameter sweep: size",
        tier="tier1",
        quantities=[
            Quantity(name="size exponent", value=-2.53, unit="log-log slope",
                     basis="power-law fit; trustworthy only if the trend spans "
                           "5x the discretisation noise floor",
                     trustworthy=False),
            Quantity(name="peak strain", value=0.0499, unit="strain",
                     basis="single element, valid where strain < 0.05",
                     trustworthy=True),
        ],
        notes=["The trend does not clear this sweep's own discretisation noise."],
    )


@pytest.mark.parametrize("fmt", ["html", "md"])
def test_every_caveat_survives_the_export(project, fmt):
    """The point of the feature, stated as an invariance.

    Each quantity, each basis, the envelope, the note and the mark on the
    unverified number must all appear. Losing any one of them turns a
    qualified result back into a bare figure — which is what a screenshot
    already does for free.
    """
    client, pid, store = project
    report = _report()
    store.get(pid).last_report = report

    body = client.get(f"/export/{pid}/report.{fmt}").text

    for quantity in report.quantities:
        assert quantity.name in body
    assert "power-law fit" in body
    assert "0.36" in body, "the tier envelope is missing"
    assert "does not clear" in body, "the note is missing"
    # the unverified quantity carries its mark rather than reading as verified
    assert report.quantities[0].mark in body
    assert report.certifiable is False


def test_a_less_than_in_a_basis_does_not_swallow_the_row(project):
    """HTML adds a way to lose a quantity that markdown does not.

    An unescaped `<` opens a tag and the browser eats everything to the next
    `>` — so a basis reading "strain < 0.05" would make the rest of the row
    *absent*, not corrupt. That is the same laundering this module exists to
    prevent, arriving through the renderer instead of through a caller.
    """
    client, pid, store = project
    store.get(pid).last_report = _report()

    body = client.get(f"/export/{pid}/report.html").text
    assert "&lt; 0.05" in body, "the `<` was not escaped"
    # and the text after it is still there, which is what escaping protects
    assert "0.05" in body and "peak strain" in body


def test_exporting_without_an_analysis_is_refused(project):
    client, pid, _ = project
    response = client.get(f"/export/{pid}/report.html")
    assert response.status_code == 409
    assert "no analysis to export" in response.json()["detail"]


def test_an_unknown_format_is_refused(project):
    client, pid, store = project
    store.get(pid).last_report = _report()
    assert client.get(f"/export/{pid}/report.pdf").status_code == 400


def test_an_edit_drops_the_retained_report(project):
    """A report of a shape that has since changed is worse than no report.

    Same reasoning as `last_solve`, and the same unconditional invalidation —
    the numbers would be real and would describe a part that no longer exists.
    """
    client, pid, store = project
    record = store.get(pid)
    record.last_report = _report()

    record.invalidate_solve()
    assert record.last_report is None
    assert client.get(f"/export/{pid}/report.html").status_code == 409


def test_a_report_cannot_be_built_without_naming_an_envelope():
    """`Report.__post_init__` refuses an unknown tier.

    That is what stops an export becoming the one path where a number escapes
    without its accuracy band.
    """
    with pytest.raises(ValueError, match="accuracy"):
        Report(title="x", tier="whatever", quantities=[])


def test_the_export_renders_the_servers_report_not_the_clients_payload(project):
    """A client-supplied payload could carry a number that never passed
    `Quantity.__post_init__`, which is the check that refuses a missing basis."""
    client, pid, store = project
    retained = _report()
    store.get(pid).last_report = retained
    forged = {"title": "CLIENT FORGERY", "tier": "geometry",
              "quantities": [{"name": "false claim", "value": 999, "unit": "mm"}]}
    for fmt, expected in (("html", retained.to_html()), ("md", retained.to_markdown())):
        response = client.request("GET", f"/export/{pid}/report.{fmt}", json=forged,
                                  headers={"X-Design-Revision": store.get(pid).revision_id})
        assert response.status_code == 200
        assert response.text == expected
        assert "CLIENT FORGERY" not in response.text
