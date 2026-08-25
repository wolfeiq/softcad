"""Chamber compliance, and the regime it only exists in.

`chamber_capacitance` takes `dV_dP` as a single number. These pin what it
takes to measure one honestly: a plateau across pressure, and an explicit
note of the tier error it inherits.
"""

import numpy as np
import pytest

from softcad.sim.pneumatic import (
    MAX_COMPLIANCE_SPREAD,
    MM3_PER_KPA_TO_SI,
    cavity_compliance,
    chamber_capacitance,
)

# Measured on a hollow sphere -- shell r=10, cavity r=6, nu=0.45, Tier 1 at
# resolution 14. Cavity volume at zero gauge pressure is 915.441 mm^3 for
# both moduli, being the same mesh.
REFERENCE = 915.441
SOFT = {0.0: REFERENCE, 1.0: 939.298, 2.0: 963.237, 5.0: 1039.799}       # E=150 kPa
STIFF = {0.0: REFERENCE, 1.0: 930.546, 2.0: 945.352, 5.0: 991.357,      # E=300 kPa
         20.0: 1726.198}


def test_dv_dp_plateaus_in_the_linear_regime():
    """A real compliance is flat in pressure. Measured 15.106, 14.956,
    15.183 mm^3/kPa across a 5x range — 1.5% spread."""
    report = cavity_compliance(lambda k: STIFF[k], [1.0, 2.0, 5.0])

    assert report.spread < MAX_COMPLIANCE_SPREAD
    assert report.linear
    assert report.slopes == pytest.approx([15.106, 14.956, 15.183], abs=0.01)
    assert np.max(report.volume_change) < 0.10        # under 10% inflation


def test_a_stiffening_chamber_is_refused():
    """At 20 kPa the same chamber has nearly doubled in volume and its slope
    is **2.7x** the linear one — the wall thins as it inflates and geometric
    stiffening takes over. Averaging over that produces a number belonging
    to no pressure in particular."""
    report = cavity_compliance(lambda k: STIFF[k], [1.0, 2.0, 5.0, 20.0])

    assert not report.linear
    assert report.spread > 1.0
    assert report.volume_change[-1] > 0.8             # nearly doubled
    assert report.slopes[-1] / report.slopes[0] == pytest.approx(2.7, abs=0.15)


def test_the_wrong_slope_inflates_the_capacitance():
    """Why the plateau check earns its place: `chamber_capacitance` cannot
    tell a linear compliance from a stiffening one, and the 20 kPa slope
    over-states the capacitance — and so the fill time — by about a fifth."""
    linear = cavity_compliance(lambda k: STIFF[k], [1.0, 2.0, 5.0])
    stiffening = cavity_compliance(lambda k: STIFF[k], [1.0, 2.0, 5.0, 20.0])

    volume = 12e-6
    rigid = chamber_capacitance(volume)
    good = chamber_capacitance(volume, dV_dP=linear.compliance)
    bad = chamber_capacitance(volume, dV_dP=stiffening.slopes[-1] * MM3_PER_KPA_TO_SI)

    assert good / rigid == pytest.approx(1.13, abs=0.02)
    assert bad / rigid == pytest.approx(1.34, abs=0.02)
    assert bad / good > 1.15


def test_it_inherits_the_tier_pressure_ranking_error():
    """Halving the modulus must double the compliance — exactly, in the
    linear regime. Measured **1.58**, not 2.0.

    That is 0.79 of theory, which sits inside Tier 1's documented 0.73-0.94
    band for ranking under pressure. It is the known degradation appearing
    in a new measurement rather than a fresh defect, and it is why a
    compliance from this tier compares chambers rather than quoting an
    absolute fill time.
    """
    stiff = cavity_compliance(lambda k: STIFF[k], [1.0, 2.0, 5.0])
    soft = cavity_compliance(lambda k: SOFT[k], [1.0, 2.0, 5.0])

    assert stiff.linear and soft.linear
    ratio = soft.compliance / stiff.compliance
    assert ratio == pytest.approx(1.58, abs=0.05)
    assert ratio < 2.0                                # short of exact scaling
    assert 0.73 <= ratio / 2.0 <= 0.94                # inside the documented band


def test_the_ratio_does_not_improve_as_pressure_falls():
    """Worth checking rather than assuming: if the 1.58 were a large-strain
    effect it would approach 2.0 at low pressure. It does not — 1.579,
    1.598, 1.638 — so it is the tier, not the regime."""
    ratios = []
    for kpa in (1.0, 2.0, 5.0):
        stiff = cavity_compliance(lambda k: STIFF[k], [kpa])
        soft = cavity_compliance(lambda k: SOFT[k], [kpa])
        ratios.append(soft.slopes[0] / stiff.slopes[0])

    assert ratios == pytest.approx([1.579, 1.598, 1.638], abs=0.01)
    assert max(ratios) < 1.7                          # nowhere near 2.0
    assert ratios[0] < ratios[-1]                     # if anything it worsens


def test_units_cross_the_mm_to_si_boundary_once():
    """The solver is in mm and this module is SI. `compliance` returns
    m^3/Pa so it can go straight into `chamber_capacitance`; the raw
    `slopes` stay in the mm^3/kPa the solver produced."""
    report = cavity_compliance(lambda k: STIFF[k], [1.0, 2.0, 5.0])
    assert MM3_PER_KPA_TO_SI == 1e-12
    assert report.compliance == pytest.approx(
        float(np.mean(report.slopes)) * 1e-12)
    assert 10.0 < float(np.mean(report.slopes)) < 20.0        # mm^3/kPa
    assert 1e-12 < report.compliance < 1e-10                  # m^3/Pa


def test_a_single_pressure_gives_a_slope_but_not_a_plateau():
    """One point cannot show flatness, so `linear` is False — the same
    reasoning that makes an unmeasured noise floor not a small one."""
    report = cavity_compliance(lambda k: STIFF[k], [2.0])
    assert len(report.slopes) == 1
    assert not report.linear


def test_rejects_malformed_pressures():
    with pytest.raises(ValueError, match="at least one pressure"):
        cavity_compliance(lambda k: STIFF[k], [])
    with pytest.raises(ValueError, match="positive gauge"):
        cavity_compliance(lambda k: STIFF[k], [0.0])
    with pytest.raises(ValueError, match="positive gauge"):
        cavity_compliance(lambda k: STIFF[k], [-1.0])
