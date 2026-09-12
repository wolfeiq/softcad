"""One transport for every analysis: `run_analysis` in, `analysis` out.

Two message types rather than ten, so adding an analysis is a registry entry
instead of a protocol change. What is tested here is the *wire*, not the
sweep — `test_harness.py` and `test_sweep.py` already check that the numbers
are right, and running a real sweep here would be 2N solves to verify a JSON
shape.

The field that matters is `certifiable`, and it is deliberately not the same
as "the job finished". A sweep whose trend does not clear its own
discretisation noise ran perfectly and means nothing.
"""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from softcad.api import ws as ws_module
from softcad.api.app import app
from softcad.report import TIER_ENVELOPES
from softcad.sim import harness as harness_module
from softcad.sim.sweep import SweepResult

VALUES = np.array([8.0, 12.0, 16.0, 22.0])


def _strong_trend():
    """A real trend: response moves 3x while the two resolutions agree to ~2%."""
    responses = np.array([8.0, 3.0, 1.6, 1.0])
    return SweepResult(parameter="size", values=VALUES, responses=responses,
                       alternate=responses * 1.02)


def _noise_dominated():
    """A flat response whose two resolutions disagree by more than it moves."""
    responses = np.array([1.00, 1.01, 0.99, 1.00])
    return SweepResult(parameter="size", values=VALUES, responses=responses,
                       alternate=responses * 1.30)


@pytest.fixture()
def project(tmp_path, monkeypatch):
    from softcad.api import routes as routes_module
    from softcad.api import store as store_module

    fresh = store_module.ProjectStore(tmp_path)
    monkeypatch.setattr(store_module, "store", fresh)
    monkeypatch.setattr(ws_module, "store", fresh)
    monkeypatch.setattr(routes_module, "store", fresh)
    client = TestClient(app)
    made = client.post("/projects", json={"name": "analysis", "seed": "loaded_finger"})
    return client, made.json()["id"]


def _run(client, pid, monkeypatch, result, **overrides):
    monkeypatch.setattr(harness_module, "sweep_document",
                        lambda *a, **k: result)
    params = {"node_id": "n", "parameter": "size", "values": list(VALUES)}
    params.update(overrides)
    with client.websocket_connect(f"/ws/{pid}") as sock:
        sock.receive_json()          # document
        sock.receive_json()          # mesh
        sock.send_json({"type": "run_analysis", "kind": "parameter_sweep",
                        "request_id": "r1", "params": params})
        seen = []
        for _ in range(20):
            msg = sock.receive_json()
            seen.append(msg)
            if msg.get("type") in {"analysis", "error"}:
                return msg, seen
    raise AssertionError("no analysis or error arrived")


def test_a_real_trend_comes_back_certifiable_with_both_traces(project, monkeypatch):
    client, pid = project
    msg, seen = _run(client, pid, monkeypatch, _strong_trend())

    assert msg["type"] == "analysis"
    assert msg["request_id"] == "r1"
    assert msg["certifiable"] is True

    # progress arrives before the result, and counts both resolutions
    progress = [m for m in seen if m["type"] == "analysis_progress"]
    assert progress and progress[0]["total"] == 2 * len(VALUES)

    # both traces travel, so the gap between them — which IS the noise floor —
    # can be drawn rather than collapsed into a flag
    assert len(msg["series"]) == 2
    assert "alternate" in msg["series"][1]["name"]
    assert len(msg["series"][0]["ys"]) == len(VALUES)


def test_a_noise_dominated_sweep_is_not_certifiable(project, monkeypatch):
    """It ran, it returned numbers, and it is not an answer.

    This is the distinction the whole reporting layer exists for: `certifiable`
    keys on whether the trend clears the sweep's own discretisation noise, not
    on whether the job completed.
    """
    client, pid = project
    result = _noise_dominated()
    assert result.trustworthy is False        # the premise of the test

    msg, _ = _run(client, pid, monkeypatch, result)
    assert msg["type"] == "analysis"
    assert msg["certifiable"] is False
    assert any("does not clear" in n for n in msg["notes"])

    # the number still travels — suppressing it would hide the evidence — but
    # its quantity carries the failed check
    assert msg["quantities"][0]["trustworthy"] is False
    assert msg["quantities"][0]["mark"], "an unverified number must carry a mark"


def test_every_quantity_on_the_wire_carries_a_basis(project, monkeypatch):
    """`Quantity.__post_init__` refuses an empty basis, and `to_dict` is the
    only way one reaches the client — so the guarantee travels for free.

    The frontend must never construct one: constructing it is what enforces
    the rule, and a client free to build its own could pick the flattering
    `trustworthy` flag.
    """
    client, pid = project
    msg, _ = _run(client, pid, monkeypatch, _strong_trend())
    assert msg["quantities"]
    for q in msg["quantities"]:
        assert q["basis"].strip(), q
        assert set(q) >= {"name", "value", "unit", "basis", "trustworthy",
                          "uncertainty", "location", "qualified", "mark", "rendered"}


def test_the_envelope_travels_with_the_result(project, monkeypatch):
    """A number without its envelope is the thing `report.py` exists to stop."""
    client, pid = project
    msg, _ = _run(client, pid, monkeypatch, _strong_trend())
    env = msg["envelope"]
    assert env["summary"] == TIER_ENVELOPES["tier1"].summary()
    assert env["caveats"], "an envelope with no caveats is not this project's"
    assert 0.0 < env["low"] <= env["high"] <= 1.0


def test_an_unknown_analysis_kind_is_refused(project, monkeypatch):
    client, pid = project
    monkeypatch.setattr(harness_module, "sweep_document", lambda *a, **k: _strong_trend())
    with client.websocket_connect(f"/ws/{pid}") as sock:
        sock.receive_json()
        sock.receive_json()
        sock.send_json({"type": "run_analysis", "kind": "vibes",
                        "request_id": "r2", "params": {}})
        for _ in range(10):
            msg = sock.receive_json()
            if msg["type"] == "error":
                assert "unknown analysis kind" in msg["message"]
                assert msg["request_id"] == "r2"
                return
    raise AssertionError("an unknown kind was not refused")


def test_an_analysis_is_cancellable_like_any_other_long_job():
    """A sweep is 2N solves; it has to be interruptible.

    C3 made long jobs cancellable by dispatching them off the receive loop.
    An analysis that was not in that set would block the socket for minutes
    and reintroduce exactly the problem C3 removed.
    """
    assert "run_analysis" in ws_module.LONG_RUNNING


def test_the_geometry_envelope_exists_so_tier_never_becomes_optional():
    """An analysis reporting pure geometry still has to name an envelope.

    Making `tier` optional for those would quietly end "no report without a
    stated envelope" for a whole class of results.
    """
    geometry = TIER_ENVELOPES["geometry"]
    assert geometry.fraction_of_closed_form == (1.0, 1.0)   # exact in the continuum
    assert geometry.caveats                                  # but not unqualified
    assert "no solver" in geometry.basis


def test_progress_advances_once_per_solve_and_reaches_the_total(project, monkeypatch):
    """A sweep is 2N solves and can run minutes; the bar has to move.

    `response_probe` is replaced with an instant fake so the *real*
    `sweep_document` and `parameter_sweep` run and fire their callbacks — the
    plumbing under test is the callback path, not the solver.
    """
    client, pid = project
    monkeypatch.setattr(harness_module, "response_probe",
                        lambda *a, **k: (lambda v: float(v) ** -2.5))

    with client.websocket_connect(f"/ws/{pid}") as sock:
        sock.receive_json()
        sock.receive_json()
        sock.send_json({"type": "run_analysis", "kind": "parameter_sweep",
                        "request_id": "p", "params": {
                            "node_id": "n", "parameter": "size",
                            "values": list(VALUES)}})
        progress, result = [], None
        for _ in range(40):
            msg = sock.receive_json()
            if msg["type"] == "analysis_progress":
                progress.append(msg)
            elif msg["type"] in {"analysis", "error"}:
                result = msg
                break

    assert result is not None and result["type"] == "analysis", result
    total = 2 * len(VALUES)

    counts = [p["done"] for p in progress]
    assert counts[0] == 0, "no initial zero, so the bar appears late"
    # every solve reports, in order, ending at the total
    assert counts == list(range(0, total + 1)), counts
    assert all(p["total"] == total for p in progress)
    assert all(p["request_id"] == "p" for p in progress)


def test_the_progress_total_counts_both_resolutions():
    """N values is 2N solves, and reporting N would finish at 50%.

    Checked directly on `parameter_sweep` rather than over the wire, because
    the count is its property: it is the function that knows whether an
    alternate solve was requested.
    """
    from softcad.sim.sweep import parameter_sweep

    seen = []
    values = [1.0, 2.0, 4.0]

    with_alternate = parameter_sweep(
        lambda v: v ** -2.0, values, alternate_solve=lambda v: v ** -2.0,
        on_progress=lambda done, total: seen.append((done, total)))
    assert with_alternate.alternate is not None
    assert seen[-1] == (2 * len(values), 2 * len(values))

    seen.clear()
    parameter_sweep(lambda v: v ** -2.0, values,
                    on_progress=lambda done, total: seen.append((done, total)))
    assert seen[-1] == (len(values), len(values)), "no alternate, so N not 2N"


def test_a_sweep_without_a_progress_callback_still_runs():
    """The callback is optional; every existing caller passes nothing."""
    from softcad.sim.sweep import parameter_sweep

    result = parameter_sweep(lambda v: v ** -2.0, [1.0, 2.0, 4.0])
    assert result.exponent == pytest.approx(-2.0, abs=1e-6)


# --- material comparison table (Phase D.2) ---

def _comparison(converged=True):
    """A real `Comparison`, so the attribute contract is exercised."""
    from softcad.materials.model import PRESETS
    from softcad.sim.compare import Comparison, MaterialResult

    return Comparison(
        results=[
            MaterialResult(material=PRESETS["ecoflex_00_30"], max_displacement=6.9964,
                           tip_displacement=np.zeros(3), converged=converged, steps=40),
            MaterialResult(material=PRESETS["dragon_skin_10"], max_displacement=3.2278,
                           tip_displacement=np.zeros(3), converged=True, steps=40),
        ],
        load_description="same geometry, same load",
    )


def test_the_fixed_mesh_ratio_is_what_gets_reported_as_trustworthy():
    """Absolute deflections are marked unverified; the ratio is not.

    That split is the whole argument for this table. One mesh and one Poisson
    ratio mean the tier's systematic error is common to every solve and
    divides out of the ratio — measured at **0.983 of exact 1/E** on a beam
    whose absolute deflections are 0.36-0.56 of closed form.
    """
    from softcad.report import comparison_quantities

    # `untrusted={}` is a claim that this preset-only set has none,
    # not an omission — the adapter has no default for exactly that reason
    quantities = comparison_quantities(_comparison(), untrusted={})
    by_name = {q.name: q for q in quantities}

    peaks = [q for q in quantities if "peak deflection" in q.name]
    ratios = [q for q in quantities if "vs softest" in q.name]
    assert peaks and ratios

    assert all(q.trustworthy is False for q in peaks), (
        "an absolute deflection from this tier is not a verified number"
    )
    assert all(q.trustworthy is True for q in ratios)

    # the ratio itself, against the modulus gap it should reproduce
    stiff = by_name["Dragon Skin 10 vs softest"]
    assert stiff.value == pytest.approx(6.9964 / 3.2278, rel=1e-6)
    modulus_gap = 152000 / 68900
    assert stiff.value == pytest.approx(modulus_gap, rel=0.05)


def test_a_ratio_against_an_unconverged_solve_is_not_trustworthy():
    """A ranking built on a run that stopped early is a ratio to an
    unfinished number, which looks exactly like a ratio to a finished one."""
    from softcad.report import comparison_quantities

    quantities = comparison_quantities(_comparison(converged=False), untrusted={})
    ratios = [q for q in quantities if "vs softest" in q.name]
    assert ratios and all(q.trustworthy is False for q in ratios)


def test_the_material_table_travels_with_its_envelope_and_certifiability(project, monkeypatch):
    from softcad.sim import compare as compare_module

    client, pid = project
    monkeypatch.setattr(compare_module, "compare_materials", lambda *a, **k: _comparison())

    with client.websocket_connect(f"/ws/{pid}") as sock:
        sock.receive_json()
        sock.receive_json()
        sock.send_json({"type": "run_analysis", "kind": "material_table",
                        "request_id": "m", "params": {}})
        msg = None
        for _ in range(20):
            got = sock.receive_json()
            if got["type"] in {"analysis", "error"}:
                msg = got
                break

    assert msg is not None and msg["type"] == "analysis", msg
    assert msg["kind"] == "material_table"
    assert msg["certifiable"] is True
    assert msg["envelope"]["caveats"]
    assert msg["series"] == [], "a table has no curves"
    assert any("cancels in the ratio" in n for n in msg["notes"])
    for q in msg["quantities"]:
        assert q["basis"].strip()


def test_the_material_table_is_a_registered_kind_and_cancellable():
    assert "material_table" in ws_module.ANALYSIS_KINDS
    assert "run_analysis" in ws_module.LONG_RUNNING


def test_a_ranking_at_preview_quality_is_refused_end_to_end():
    """`compare_materials` raises on preview with more than one material.

    Measured: an 8.61x modulus gap reads as 5.37x at preview against 7.72x at
    accurate, because preview reaches self-inconsistent fractions of closed
    form (0.55 and 0.88) for the two materials. The transport passes
    "accurate" explicitly rather than forwarding a client's choice, so the
    guard cannot be argued past from the UI.
    """
    import inspect

    from softcad.sim.compare import compare_materials

    # the guard itself still refuses, whatever the transport does
    with pytest.raises(ValueError, match="accurate"):
        compare_materials(None, [], ["ecoflex_00_30", "dragon_skin_10"],
                          quality="preview")

    # and the transport pins the quality rather than forwarding a client's,
    # so the refusal cannot be argued past from the UI
    source = inspect.getsource(ws_module._run_material_table)
    assert '"accurate"' in source, "the transport does not pin the quality"
    assert 'params.get("quality"' not in source, "quality is taken from the client"


# --- strain margin (Phase D.3) ---

def _strain_report(alternate=None):
    """A real `StrainReport` from a synthetic uniaxial stretch.

    Built by stretching a known mesh rather than fabricating the dataclass,
    so `deformation_gradients` and `principal_stretches` are genuinely
    exercised: a 10% stretch must read as ~0.10 engineering strain.
    """
    from softcad.sim.strain import strain_report
    from softcad.sim.tetmesh import tetrahedralize

    import softcad as sc

    mesh = tetrahedralize(sc.box((20, 20, 40), center=(0, 0, 20)), resolution=8)
    stretched = mesh.vertices.copy()
    stretched[:, 2] *= 1.10                    # 10% along z
    return strain_report(mesh.vertices, mesh.tets, stretched,
                         alternate_peak=alternate)


def test_a_known_stretch_reads_as_the_strain_it_is():
    """The adapter is only worth wiring if the number underneath is right."""
    report = _strain_report()
    assert report.peak == pytest.approx(0.10, abs=0.01)
    assert report.mean == pytest.approx(0.10, abs=0.01)


def test_location_and_magnitude_carry_different_marks():
    """Measured, not assumed: across resolutions 8 and 12 on one cantilever
    the peak location moved 1.70 mm — a sixth of a coarse cell, with x and y
    identical — while the peak magnitude moved 10.8%.
    """
    from softcad.report import strain_quantities

    quantities = {q.name: q for q in strain_quantities(_strain_report())}
    location = quantities["peak strain location"]
    magnitude = quantities["peak principal strain"]

    assert location.trustworthy is True
    # no alternate resolution was supplied, so the magnitude may not be quoted
    assert magnitude.trustworthy is False

    # the coordinates travel as data, not as prose in `basis`
    assert location.location is not None and len(location.location) == 3
    assert "(" not in location.basis, "coordinates are still encoded in prose"

    # and with a second resolution the magnitude becomes quotable
    with_alt = {q.name: q for q in strain_quantities(_strain_report(alternate=0.101))}
    assert with_alt["peak principal strain"].trustworthy is True


def test_a_strain_margin_without_a_solve_is_refused(project):
    """It reads a retained solve; there is nothing honest to do without one."""
    client, pid = project
    with client.websocket_connect(f"/ws/{pid}") as sock:
        sock.receive_json()
        sock.receive_json()
        sock.send_json({"type": "run_analysis", "kind": "strain_margin",
                        "request_id": "s", "params": {}})
        for _ in range(10):
            msg = sock.receive_json()
            if msg["type"] == "error":
                assert "solve first" in msg["message"]
                return
    raise AssertionError("a strain margin without a solve was not refused")


def test_a_barely_deformed_part_does_not_report_a_reassuring_margin():
    """A margin from a near-zero peak is ~100% of whatever break strain is
    passed, and says only that the part did not move."""
    from softcad.api.ws import MIN_REPORTABLE_STRAIN
    from softcad.sim.strain import strain_report
    from softcad.sim.tetmesh import tetrahedralize

    import softcad as sc

    mesh = tetrahedralize(sc.box((20, 20, 40), center=(0, 0, 20)), resolution=8)
    barely = mesh.vertices.copy()
    barely[:, 2] *= 1.0000001
    report = strain_report(mesh.vertices, mesh.tets, barely)

    assert report.peak < MIN_REPORTABLE_STRAIN
    # the margin it would produce is exactly the reassuring number
    assert report.margin_to(9.0) > 0.999


def test_break_strain_is_a_fraction_and_a_percentage_would_reassure_wrongly():
    """9.0 means 900%. Entering 900 divides the peak by 100x too much.

    The result is not an error but a margin of ~100% — the most reassuring
    number the panel can show, produced by a units slip. That is why the
    figure is stored as a fraction, the transport refuses non-positive
    values, and the presets carry the number rather than the user typing it.
    """
    from softcad.materials.model import PRESETS
    from softcad.sim.strain import strain_report
    from softcad.sim.tetmesh import tetrahedralize

    import softcad as sc

    mesh = tetrahedralize(sc.box((20, 20, 40), center=(0, 0, 20)), resolution=8)
    stretched = mesh.vertices.copy()
    stretched[:, 2] *= 1.50                      # 50% strain, a real design case
    report = strain_report(mesh.vertices, mesh.tets, stretched)
    assert report.peak == pytest.approx(0.50, abs=0.02)

    correct = report.margin_to(PRESETS["ecoflex_00_30"].elongation_at_break)
    as_percentage = report.margin_to(900.0)

    assert correct == pytest.approx(1 - 0.50 / 9.0, abs=0.01)   # ~94%
    assert as_percentage > 0.999                                 # ~100%, wrong
    # the slip moves the margin toward "certainly safe", which is the
    # direction that gets a part built
    assert as_percentage > correct


def test_only_materials_with_a_citable_figure_carry_one():
    """Most presets are None on purpose.

    `margin_to` divides the measured peak by this number, so an estimate
    produces a margin that is confident, plausible and invented. The two that
    are populated are the two `sim.strain` already cites from datasheets.
    """
    from softcad.materials.model import PRESETS

    known = {k: m.elongation_at_break for k, m in PRESETS.items()
             if m.elongation_at_break is not None}
    assert known == {"ecoflex_00_30": 9.0, "dragon_skin_30": 3.64}

    # fractions, not percentages: an elastomer breaks well above 100% strain
    # and a stored 900 would be the units slip above
    for key, value in known.items():
        assert 1.0 < value < 20.0, key

    # and the rest are absent rather than zero, which would divide by zero
    absent = [m for m in PRESETS.values() if m.elongation_at_break is None]
    assert absent, "the unknown path is not exercised by any preset"


def test_the_api_reports_an_unknown_break_strain_as_null():
    """The UI must be able to tell "no figure" from "a small figure"."""
    from fastapi.testclient import TestClient

    from softcad.api.app import app

    payload = {m["key"]: m["elongation_at_break"]
               for m in TestClient(app).get("/materials").json()}
    assert payload["ecoflex_00_30"] == 9.0
    assert payload["pla"] is None


def test_a_margin_is_omitted_rather_than_invented_when_none_is_asked_for():
    """No break strain means no margin and a note saying so — not a default."""
    import inspect

    source = inspect.getsource(ws_module._run_strain_margin)
    assert "No margin: none was requested" in source
    assert "elongation_at_break" in source
    # nothing reaches for a material's figure behind the caller's back
    assert "PRESETS" not in source and "DEFAULT_MATERIAL" not in source


# --- the material the peak is actually in ---

def test_a_uniform_field_resolves_to_its_material_and_a_gradient_does_not():
    """Elongation at break does not interpolate, so a blend has none.

    Modulus and density blend continuously and the field mixes them. A 50/50
    blend of a silicone breaking at 900% and a plastic breaking at 6% does not
    break at 453%, and reporting that would be a fabricated number wearing a
    computed one's clothes.
    """
    from softcad.materials import field as mfield
    from softcad.materials.field import DOMINANT_MATERIAL_WEIGHT
    from softcad.materials.model import PRESETS

    uniform = mfield.uniform(PRESETS["ecoflex_00_30"])
    material, weight = uniform.dominant_at([0.0, 0.0, 10.0])
    assert material is not None and material.name == "Ecoflex 00-30"
    assert weight == pytest.approx(1.0)

    graded = mfield.gradient(PRESETS["pla"], PRESETS["ecoflex_00_30"],
                             axis="z", start=0.0, end=40.0)
    # the ends are essentially one material
    assert graded.dominant_at([0.0, 0.0, 0.0])[0].name == "PLA"
    assert graded.dominant_at([0.0, 0.0, 40.0])[0].name == "Ecoflex 00-30"
    # the middle is not, and says so rather than picking the nearer one
    blended, share = graded.dominant_at([0.0, 0.0, 20.0])
    assert blended is None
    assert share == pytest.approx(0.5, abs=0.05)
    assert share < DOMINANT_MATERIAL_WEIGHT


def test_a_margin_against_the_wrong_materials_break_strain_is_refused():
    """The panel offers a list of materials and does not know what the part is.

    A margin is the peak divided by the break strain of the material the peak
    is *in*. Ecoflex breaks at 900% and Dragon Skin 30 at 364%, so using one
    for the other moves a survival answer by 2.5x — in whichever direction the
    user happened to pick.
    """
    import inspect

    from softcad.materials.model import PRESETS

    source = inspect.getsource(ws_module._run_strain_margin)
    assert "dominant_at" in source, "the peak's own material is never consulted"
    assert "confident wrong answer" in source

    ecoflex = PRESETS["ecoflex_00_30"].elongation_at_break
    dragon = PRESETS["dragon_skin_30"].elongation_at_break
    assert ecoflex is not None and dragon is not None
    # the mistake being guarded is large, not a rounding difference
    assert max(ecoflex, dragon) / min(ecoflex, dragon) > 2.0


def test_a_blended_peak_is_reported_as_blended_rather_than_resolved():
    """The note has to distinguish 'made of X' from 'somewhere between'."""
    import inspect

    source = inspect.getsource(ws_module._run_strain_margin)
    assert "graded region" in source
    assert "does not interpolate" in source
    # and the dominance threshold is a named constant, not an inline number
    from softcad.materials.field import DOMINANT_MATERIAL_WEIGHT
    assert 0.5 < DOMINANT_MATERIAL_WEIGHT < 1.0


def test_the_analysis_handler_retains_a_report_carrying_both_traces(
        tmp_path, monkeypatch):
    """The last link: `_run_analysis` -> retained report -> exported page.

    The other tests here check the wire and `tests/test_report_figures.py`
    checks the chart. Neither notices if the handler builds a correct figure
    and retains a report without it — which would export the exponent with its
    evidence missing and look like a working export.
    """
    from softcad.api import export as export_module
    from softcad.api import routes as routes_module
    from softcad.api import store as store_module

    fresh = store_module.ProjectStore(tmp_path)
    for module in (store_module, ws_module, routes_module, export_module):
        monkeypatch.setattr(module, "store", fresh)
    client = TestClient(app)
    pid = client.post("/projects",
                      json={"name": "fig", "seed": "loaded_finger"}).json()["id"]

    msg, _ = _run(client, pid, monkeypatch, _strong_trend())
    assert msg["type"] == "analysis", msg.get("message")

    page = client.get(f"/export/{pid}/report.html")
    assert page.status_code == 200
    assert "<svg" in page.text and "&lt;svg" not in page.text
    assert page.text.count("<polyline") == 2, (
        "the exported sweep is missing a trace: the primary and the alternate "
        "resolution are the measurement, and one of them alone is a number "
        "with no evidence"
    )
    assert "(log)" in page.text, "the exported chart is not in log-log space"
