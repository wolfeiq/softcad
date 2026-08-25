"""Ogden fitted across deformation modes.

Yeoh could not span uniaxial and equibiaxial for this rubber — residual
0.0905, refused. Ogden has more parameters, so the question is whether it
can, and what it costs to ask for more of them.
"""

import numpy as np
import pytest

from softcad.materials.fit import (
    MAX_RELATIVE_RESIDUAL,
    MIN_START_AGREEMENT,
    fit_modes,
    fit_ogden,
    stress,
)

# The same synthetic rubber the Yeoh mode work used. Note alpha3 is
# **negative**, which no fit here can represent: OGDEN_ALPHA_BOUNDS starts at
# 0.1. That is deliberate — it makes this a material the fitted law genuinely
# cannot match, which is the point of using it to test span.
RUBBER = {"mu1": 1.2e5, "alpha1": 1.3, "mu2": 2.0e3, "alpha2": 5.0,
          "mu3": -8.0e3, "alpha3": -2.0}
L_UNI = np.linspace(1.05, 3.0, 30)
L_BI = np.linspace(1.05, 2.2, 25)
COMPARE = np.linspace(1.05, 2.2, 20)


def _data():
    return {"uniaxial": (L_UNI, stress("ogden", RUBBER, L_UNI, "uniaxial")),
            "equibiaxial": (L_BI, stress("ogden", RUBBER, L_BI, "equibiaxial"))}


def _err(model, coeffs, mode):
    truth = stress("ogden", RUBBER, COMPARE, mode)
    predicted = stress(model, coeffs, COMPARE, mode)
    return float(np.mean(np.abs(predicted - truth) / np.abs(truth)))


@pytest.fixture(scope="module")
def two_term():
    return fit_modes(_data(), model="ogden", ogden_terms=2, starts=24)


@pytest.fixture(scope="module")
def three_term():
    return fit_modes(_data(), model="ogden", ogden_terms=3, starts=24)


def test_multi_mode_ogden_recovers_an_adequate_law_exactly():
    """The control. Without it, a poor fit to the rubber below could be the
    mode stacking rather than the law — exactly the ambiguity the Yeoh work
    had to rule out."""
    truth = {"mu1": 2.4e4, "alpha1": 1.6, "mu2": 6.0e3, "alpha2": 4.2}
    fit = fit_modes({
        "uniaxial": (L_UNI, stress("ogden", truth, L_UNI, "uniaxial")),
        "equibiaxial": (L_BI, stress("ogden", truth, L_BI, "equibiaxial")),
    }, model="ogden", ogden_terms=2, starts=24)

    assert fit.relative_residual < 1e-9
    assert fit.modes == ("uniaxial", "equibiaxial")

    # compared as (mu, alpha) pairs, because the fit sorts terms by
    # descending alpha for reproducibility and this truth is written in the
    # other order -- the pairing is the result, not the index
    def pairs(coeffs):
        n = sum(1 for k in coeffs if k.startswith("mu"))
        return sorted((round(coeffs[f"mu{p}"], 2), round(coeffs[f"alpha{p}"], 4))
                      for p in range(1, n + 1))

    for (mu, alpha), (mu_t, alpha_t) in zip(pairs(fit.coeffs), pairs(truth)):
        assert mu == pytest.approx(mu_t, rel=1e-4)
        assert alpha == pytest.approx(alpha_t, rel=1e-4)


def test_ogden_spans_the_modes_better_than_yeoh_could(two_term):
    """Confirms the inadequacy diagnosis: Yeoh's 0.0905 was the law running
    out of parameters, not something about fitting across modes. With more
    parameters the same data fits to 0.038 and the membrane mode halves."""
    yeoh = fit_modes(_data(), model="yeoh")

    assert yeoh.relative_residual > MAX_RELATIVE_RESIDUAL
    assert two_term.relative_residual < yeoh.relative_residual / 2
    assert _err("ogden", two_term.coeffs, "equibiaxial") < \
        _err("yeoh", yeoh.coeffs, "equibiaxial") / 1.5


def test_more_terms_made_it_worse_not_better(two_term, three_term):
    """The result worth keeping.

    Going from two terms to three raises the residual (0.038 -> 0.048),
    worsens *every* mode, and collapses the restart consensus from 0.50 to
    0.04 — one start in twenty-four finding the best minimum — while the
    terms degenerate together. More parameters bought a worse fit and an
    unidentifiable one.

    Both are refused, by different guards, which is the machinery working.
    """
    assert three_term.relative_residual > two_term.relative_residual
    for mode in ("uniaxial", "equibiaxial", "planar"):
        assert _err("ogden", three_term.coeffs, mode) > \
            _err("ogden", two_term.coeffs, mode)

    assert three_term.start_agreement < MIN_START_AGREEMENT
    assert three_term.degenerate_terms
    assert not three_term.is_trustworthy


def test_the_two_term_fit_is_refused_for_running_to_its_bound(two_term):
    """And the refusal is correct: this rubber needs a negative `alpha`,
    which `OGDEN_ALPHA_BOUNDS` excludes, so the optimiser pushes to the edge
    and says so. The residual alone (0.038) would have passed it."""
    assert two_term.relative_residual < MAX_RELATIVE_RESIDUAL   # residual passes
    assert two_term.at_bounds                                    # but a term does not
    assert not two_term.is_trustworthy


def test_fit_modes_routes_ogden_and_keeps_its_guards(two_term):
    assert two_term.model == "ogden"
    assert two_term.start_agreement is not None      # restart search ran
    assert set(two_term.coeffs) == {"mu1", "alpha1", "mu2", "alpha2"}


def test_single_mode_fit_ogden_still_goes_through_the_same_code():
    """`fit_ogden` now delegates to the multi-mode core, so its existing
    behaviour has to be unchanged."""
    stretch = np.linspace(1.02, 3.0, 40)
    truth = {"mu1": 6.0e3, "alpha1": 4.2, "mu2": 2.4e4, "alpha2": 1.6}
    fit = fit_ogden(stretch, stress("ogden", truth, stretch, "uniaxial"), terms=2)

    assert fit.modes == ("uniaxial",)
    assert fit.relative_residual < 1e-9
    assert fit.coeffs["mu2"] == pytest.approx(2.4e4, rel=1e-4)
    assert fit.is_trustworthy


def test_multi_mode_ogden_rejects_malformed_input():
    with pytest.raises(ValueError, match="at least one mode"):
        fit_modes({}, model="ogden")
    with pytest.raises(ValueError, match="unknown mode"):
        fit_modes({"torsion": (L_UNI, L_UNI)}, model="ogden")
    with pytest.raises(ValueError, match="must match in length"):
        fit_modes({"uniaxial": (L_UNI, L_UNI[:-1])}, model="ogden")
    with pytest.raises(ValueError, match="at least one term"):
        fit_modes(_data(), model="ogden", ogden_terms=0)
    with pytest.raises(ValueError, match="unsupported model"):
        fit_modes(_data(), model="mooney_rivlin")
