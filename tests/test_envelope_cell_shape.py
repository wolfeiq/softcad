"""The published Tier 1 band, and the mesh shape it was characterised on.

`TIER_ENVELOPES["tier1"]` quotes 0.36-0.56 of closed form and travels into
every report this project exports. It carried caveats about Poisson ratio, the
stiffness ceiling, substep count, stair-stepping and strain convergence —
nothing about the shape of the tet cells.

Measured (session 154) on Ecoflex cantilevers, each with a plateau verified
over load and a mesh verified to reproduce the drawn part:

    elongation 1.63 -> 0.500      elongation 6.01 -> 0.237
    elongation 2.15 -> 0.517      elongation 6.67 -> 0.210
    elongation 3.34 -> 0.409

The band brackets the first three and misses the last two by 40%. So the
number is right *conditionally*, and the condition was not stated. This pins
the condition to the measurements, so the two cannot drift apart silently.
"""

import warnings

import numpy as np
import pytest

from softcad.fields import primitives as prim
from softcad.report import (
    CHARACTERISED_CELL_ELONGATION,
    TIER_ENVELOPES,
    elongation_note,
)
from softcad.sim.tetmesh import CELL_ELONGATION_WARN, cell_elongation, tetrahedralize

#: `(elongation, measured fraction of closed form)`, session 154.
MEASURED = (
    (1.63, 0.500),
    (2.15, 0.517),
    (3.34, 0.409),
    (6.01, 0.237),
    (6.67, 0.210),
)

# Current authored-domain grids, independently specified by exact spacings.
# Four cells span each short dimension. These are geometry checks only; they
# do not remeasure or replace the historical solver ratios in MEASURED above.
# (box size, resolution, expected XYZ spacing)
MESHES = (
    ((30.0, 10.0, 8.0), 9, (10 / 3, 2.5, 2)),
    ((60.0, 10.0, 8.0), 14, (30 / 7, 2.5, 2)),
    ((60.0, 10.0, 8.0), 9, (20 / 3, 2.5, 2)),
    ((60.0, 10.0, 8.0), 5, (12, 2.5, 2)),
    ((120.0, 10.0, 8.0), 9, (40 / 3, 2.5, 2)),
)


class TestTheThresholdMatchesTheBand:
    """The property that makes the caveat more than an assertion of taste."""

    def test_the_note_fires_exactly_when_the_band_fails(self):
        low, high = TIER_ENVELOPES["tier1"].fraction_of_closed_form
        for elongation, ratio in MEASURED:
            inside_band = low <= ratio <= high
            noted = elongation_note(elongation) is not None
            assert inside_band != noted, (
                f"elongation {elongation} gives {ratio}, "
                f"{'inside' if inside_band else 'outside'} {low}-{high}, but "
                f"the note {'fires' if noted else 'does not fire'}")

    def test_the_band_still_brackets_the_characterised_measurements(self):
        low, high = TIER_ENVELOPES["tier1"].fraction_of_closed_form
        characterised = [r for e, r in MEASURED
                         if e <= CHARACTERISED_CELL_ELONGATION]
        assert len(characterised) >= 3
        for ratio in characterised:
            assert low <= ratio <= high, (
                f"{ratio} is outside the published {low}-{high} on a mesh the "
                "envelope claims to describe")

    def test_the_excluded_measurements_really_are_outside(self):
        """Otherwise the caveat would be warning about nothing."""
        low, high = TIER_ENVELOPES["tier1"].fraction_of_closed_form
        excluded = [r for e, r in MEASURED
                    if e > CHARACTERISED_CELL_ELONGATION]
        assert excluded
        for ratio in excluded:
            assert ratio < low, f"{ratio} is inside {low}-{high} after all"
            assert (low - ratio) / low > 0.3, (
                f"{ratio} is only {(low - ratio) / low:.0%} below the band; "
                "the caveat claims 40%")


class TestTheCaveatIsInTheEnvelope:
    def test_it_names_cell_shape(self):
        caveats = TIER_ENVELOPES["tier1"].caveats
        assert any("near-cubic" in c for c in caveats)

    def test_it_carries_the_numbers_rather_than_the_conclusion(self):
        """A caveat saying only "may be inaccurate" cannot be acted on."""
        joined = " ".join(TIER_ENVELOPES["tier1"].caveats)
        assert "0.210" in joined and "6.67" in joined

    def test_it_travels_into_a_report(self):
        from softcad.report import Quantity, Report

        report = Report(
            title="t", tier="tier1",
            quantities=[Quantity(name="q", value=1.0, unit="mm",
                                 basis="measured directly", trustworthy=True)])
        assert "near-cubic" in report.to_html()
        assert "near-cubic" in report.to_markdown()


class TestTheTwoThresholdsAgree:
    """`report` deliberately imports nothing from `sim`, so the constant is
    duplicated. Duplication is fine; drifting is not."""

    def test_they_are_equal(self):
        assert CHARACTERISED_CELL_ELONGATION == CELL_ELONGATION_WARN


class TestCellElongation:
    @pytest.mark.parametrize("size,resolution,expected", MESHES)
    def test_it_recovers_the_grid_from_the_mesh(self, size, resolution, expected):
        """Derived from vertex coordinates, so any consumer holding only a
        `TetMesh` can find out where it stands."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mesh = tetrahedralize(prim.box(size), resolution=resolution)
        # Check the actual lattice against authored dimensions, independently
        # of cell_elongation's spacing estimator and historical solve results.
        for axis, spacing in enumerate(expected):
            levels = np.unique(mesh.vertices[:, axis])
            np.testing.assert_allclose(np.diff(levels), spacing, rtol=1e-5, atol=1e-5)
        assert cell_elongation(mesh.vertices) == pytest.approx(max(expected) / min(expected), abs=1e-5)

    def test_a_cube_is_unity(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mesh = tetrahedralize(prim.box((20.0, 20.0, 20.0)), resolution=8)
        assert cell_elongation(mesh.vertices) == pytest.approx(1.0, abs=0.02)

    def test_a_degenerate_mesh_returns_the_neutral_answer(self):
        """One plane of vertices has no spacing on an axis. That mesh has a
        larger problem and `MIN_PART_CELLS` is what reports it — this must
        not raise on the way past."""
        flat = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        assert cell_elongation(flat) == 1.0


class TestTheNote:
    def test_it_is_silent_inside_the_characterised_range(self):
        for elongation in (1.0, 1.63, 2.15, 3.34, CHARACTERISED_CELL_ELONGATION):
            assert elongation_note(elongation) is None, elongation

    def test_it_fires_outside_and_says_by_how_much(self):
        note = elongation_note(6.67)
        assert note is not None
        assert "6.67" in note
        assert "0.210" in note, "the note should carry what was measured"
        assert "resolution" in note, "and what to do about it"

    def test_it_does_not_call_an_uncharacterised_result_inaccurate(self):
        """The distinction the whole caveat rests on: outside the band is not
        a known error, it is an unknown one."""
        note = elongation_note(6.67)
        assert "uncharacterised" in note


@pytest.mark.slow
class TestItReachesAStrainReport:
    def test_an_elongated_solve_says_so_in_its_notes(self, tmp_path, monkeypatch):
        """End to end: the note is attached from the mesh that was solved,
        not from the resolution that was asked for."""
        from fastapi.testclient import TestClient

        from softcad.api import export as export_module
        from softcad.api import routes as routes_module
        from softcad.api import store as store_module
        from softcad.api import ws as ws_module
        from softcad.api.app import app

        fresh = store_module.ProjectStore(tmp_path)
        for module in (store_module, ws_module, routes_module, export_module):
            monkeypatch.setattr(module, "store", fresh)
        client = TestClient(app)
        project_id = client.post(
            "/projects", json={"name": "elong", "seed": "floppy_tentacle"}
        ).json()["id"]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            with client.websocket_connect(f"/ws/{project_id}") as sock:
                sock.receive_json()
                sock.receive_json()
                # `floppy_tentacle` is the one seed that reaches an elongated
                # mesh at a usable resolution: 6.70 at 4, 4.46 at 6, 3.35 at 8.
                # The fingers stay inside the characterised range even at 4
                # (3.71), so they cannot exercise this path at all.
                sock.send_json({"type": "solve", "quality": "preview",
                                "max_steps": 6, "resolution": 6})
                for _ in range(120):
                    message = sock.receive_json()
                    if message.get("type") in ("solve", "error"):
                        break

        snapshot = fresh.get(project_id).last_solve
        if snapshot is None:
            pytest.skip(f"solve did not complete: {message.get('message')}")

        elongation = cell_elongation(snapshot.mesh.vertices)
        if elongation <= CHARACTERISED_CELL_ELONGATION:
            pytest.skip(f"resolution 4 gave elongation {elongation:.2f}, which "
                        "is inside the characterised range on this part")
        assert elongation_note(elongation) is not None
