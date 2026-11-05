"""An exponent does not cancel an error that varies across the sweep.

Session 155 attached a cell-elongation note to the strain margin and left the
parameter sweep without one, on this reasoning: *"the sweep reports an
exponent, which is a ratio and cancels much of the tier's systematic error"*.
It was recorded as unmeasured. Measured, it is wrong.

The cancellation argument holds for a factor that is **constant across the
sweep**. Cell elongation is not: changing the swept parameter changes the
part's proportions, so at fixed resolution the cells stretch differently at
every sample, and the error varies along the very axis being fitted.

Measured on a 60 x 10 x t cantilever, t = 6, 8, 10, 12:

    resolution 12   elongation 3.35 -> 2.00   exponent -2.629
    resolution  5   elongation 8.03 -> 4.80   exponent -1.941

A 26% shift in the reported exponent, which is the sweep's entire headline.
"""

import warnings

import numpy as np
import pytest

from softcad.api.ws import DEFAULT_SWEEP_RESOLUTION
from softcad.report import CHARACTERISED_CELL_ELONGATION, sweep_elongation_note
from softcad.sim.harness import DEFAULT_RESOLUTION, sweep_cell_elongations
from softcad.tree.document import Document
from softcad.tree.nodes import NODE_TYPES

THICKNESSES = [6.0, 8.0, 10.0, 12.0]

#: `(resolution, elongations, fitted exponent)` — session 156.
MEASURED = (
    (12, [3.35, 2.50, 2.00, 2.00], -2.629),
    (5, [8.03, 6.01, 4.80, 4.80], -1.941),
)


def _beam():
    """A 60 x 10 x 8 Ecoflex cantilever whose thickness is the swept axis."""
    doc = Document()
    box = doc.add(NODE_TYPES["Box"](name="Beam", params={"size": [60.0, 10.0, 8.0]}),
                  set_root=False)
    material = doc.add(
        NODE_TYPES["MaterialAssign"](name="M", params={"preset": "ecoflex_00_30"},
                                     inputs=[doc.get_node(box)]),
        set_root=False)
    fixed = doc.add(
        NODE_TYPES["FixedSupport"](name="F", params={
            "selector_kind": "half_space",
            "selector_params": {"axis": "x", "value": -27.0, "side": "below"}},
            inputs=[doc.get_node(material)]),
        set_root=False)
    doc.add(NODE_TYPES["AppliedLoad"](name="L", params={
        "selector_kind": "half_space",
        "selector_params": {"axis": "x", "value": 27.0, "side": "above"},
        "force": [0.0, 0.0, -0.002]}, inputs=[doc.get_node(fixed)]))
    return doc, box


def _elongations(resolution):
    doc, box = _beam()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return sweep_cell_elongations(doc, box, "size", THICKNESSES,
                                      resolution=resolution, component=2)


class TestElongationVariesAcrossASweep:
    """The mechanism. Without this the exponent shift is a coincidence."""

    # With authored bounds, the cell length is 60/resolution and every
    # thin axis has at least four cells. MEASURED above belongs to the
    # older sampled grids on which the accompanying exponents were fitted.
    @pytest.mark.parametrize("resolution,expected",
                             [(12,[10/3,2.5,2.,2.]), (5,[8.,6.,4.8,4.8])])
    def test_cell_elongations_on_the_authored_box(self, resolution, expected):
        measured = _elongations(resolution)
        assert measured == pytest.approx(expected, rel=1e-6)

    @pytest.mark.parametrize("resolution,_expected,_exponent", MEASURED)
    def test_it_is_not_constant(self, resolution, _expected, _exponent):
        """The whole argument. A constant factor cancels from a log-log slope;
        one that moves with the swept parameter does not."""
        measured = _elongations(resolution)
        assert max(measured) / min(measured) > 1.5, (
            f"elongation is nearly constant at resolution {resolution} "
            f"({measured}); the cancellation argument would then hold and this "
            "whole note would be unnecessary")

    def test_it_moves_the_same_way_at_both_resolutions(self):
        """Falling with thickness in both cases — the part gets less slender
        as it thickens, so its cells get less stretched."""
        for resolution, _, _ in MEASURED:
            measured = _elongations(resolution)
            assert measured[0] > measured[-1]


class TestTheNote:
    def test_it_is_silent_when_every_sample_is_characterised(self):
        assert sweep_elongation_note([3.35, 2.50, 2.00, 2.00]) is None

    def test_it_fires_when_any_sample_is_not(self):
        assert sweep_elongation_note([8.03, 6.01, 4.80, 4.80]) is not None

    def test_the_worst_sample_decides(self):
        """One bad sample is enough: the fit runs through all of them."""
        assert sweep_elongation_note([2.0, 2.0, 2.0, 9.0]) is not None

    def test_it_quotes_the_measured_shift_not_a_verdict(self):
        note = sweep_elongation_note([8.03, 6.01, 4.80, 4.80])
        assert "-2.629" in note and "-1.941" in note
        assert "26%" in note

    def test_it_explains_why_the_ratio_does_not_save_it(self):
        """The reasoning this replaces was stated in a WORKLOG entry and was
        wrong; the note has to carry the correction, not just the number."""
        note = sweep_elongation_note([8.03, 6.01, 4.80, 4.80])
        assert "cancel" in note
        assert "not constant" in note

    def test_an_empty_sweep_is_silent(self):
        assert sweep_elongation_note([]) is None

    def test_it_differs_from_the_single_solve_note(self):
        """A strain margin and a sweep fail differently, so they must not be
        told the same thing."""
        from softcad.report import elongation_note

        assert sweep_elongation_note([8.03]) != elongation_note(8.03)


class TestTheResolutionsAgree:
    def test_the_check_meshes_at_the_resolution_the_sweep_uses(self):
        """Measuring elongation at a different resolution from the sweep
        would describe a mesh the sweep never built."""
        assert DEFAULT_SWEEP_RESOLUTION == DEFAULT_RESOLUTION

    def test_the_threshold_is_the_shared_one(self):
        assert CHARACTERISED_CELL_ELONGATION == 4.0


@pytest.mark.slow
class TestTheExponentActuallyMoves:
    """The measurement the note rests on. Eight solves.

    Re-fitted rather than asserted from the table, because the table is the
    claim: if a solver change makes the exponent elongation-independent, this
    note becomes noise and should be deleted rather than left to reassure.
    """

    def _exponent(self, resolution):
        from softcad.sim.harness import response_probe

        doc, box = _beam()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            probe = response_probe(doc, box, "size", resolution=resolution,
                                   quality="accurate", component=2, max_steps=120)
            responses = [probe(t) for t in THICKNESSES]
        return float(np.polyfit(np.log(THICKNESSES), np.log(responses), 1)[0])

    def test_stretched_cells_report_a_different_exponent(self):
        near_cubic = self._exponent(12)
        stretched = self._exponent(5)

        assert near_cubic == pytest.approx(-2.629, abs=0.08), near_cubic
        assert stretched == pytest.approx(-1.941, abs=0.08), stretched

        shift = abs(stretched - near_cubic) / abs(near_cubic)
        assert shift > 0.15, (
            f"the exponent moved only {shift:.1%} with cell shape; if a ratio "
            "does cancel this error after all, the sweep note is unnecessary "
            "and the reasoning it corrects was right")
