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


def test_more_terms_now_recovers_the_truth_exactly(three_term):
    """This overturns a finding recorded one session earlier.

    With positive-only exponents, going from two terms to three made things
    *worse*: residual 0.038 -> 0.048, every mode degraded, restart consensus
    collapsing to 0.04. That was written up as "more parameters bought a
    worse fit and an unidentifiable one".

    It was an artifact of the bounds. This rubber's truth contains
    `alpha = -2.0`, which the search could not reach, so a third term had
    nowhere useful to go. With the sign-pattern search the three-term fit
    recovers the truth **exactly** — `alpha = [5.0, 1.3, -2.0]`,
    `mu = [2000, 120000, -8000]`, 0.00% error in all three modes.

    The earlier conclusion was about the search space, not about Ogden.
    """
    assert three_term.relative_residual < 1e-6
    assert three_term.is_trustworthy

    alphas = sorted(three_term.coeffs[f"alpha{p}"] for p in (1, 2, 3))
    assert alphas[0] == pytest.approx(-2.0, abs=0.05)      # the negative term
    for mode in ("uniaxial", "equibiaxial", "planar"):
        assert _err("ogden", three_term.coeffs, mode) < 1e-4


def test_every_term_is_drucker_stable(two_term, three_term):
    """`mu*alpha > 0` per term, which is what makes a negative exponent
    usable rather than merely reachable: the truth pairs `mu = -8000` with
    `alpha = -2.0`, and forcing `mu >= 0` would make that pair unreachable
    while also permitting unstable ones."""
    for fit in (two_term, three_term):
        n = sum(1 for k in fit.coeffs if k.startswith("mu"))
        for p in range(1, n + 1):
            assert fit.coeffs[f"mu{p}"] * fit.coeffs[f"alpha{p}"] > 0


def test_the_two_term_fit_no_longer_strains_against_a_bound(two_term):
    """It used to, and the refusal was correct at the time: this rubber
    needs a negative `alpha` the positive-only search could not reach, so
    the optimiser pinned itself at 0.1 with `mu = 1.5e6`.

    With the negative branch it finds `alpha = -0.513` on its own, well
    clear of the singularity floor, and the residual improves 0.038 -> 0.018
    with the membrane error more than halved (5.27% -> 2.11%).
    """
    assert two_term.relative_residual < 0.025
    assert not two_term.at_bounds
    assert two_term.is_trustworthy

    alphas = [two_term.coeffs[f"alpha{p}"] for p in (1, 2)]
    assert min(alphas) < 0                                # a genuine negative
    assert min(abs(a) for a in alphas) > 0.11             # clear of the floor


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
