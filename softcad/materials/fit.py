"""Fitting a hyperelastic law to measured test data.

Every material in the preset library carries a Young's modulus off a
datasheet. That number describes silicone at *small* strain, and these parts
run at 100% strain and beyond, where the shape of the stress-strain curve
dominates and a single modulus says almost nothing. Ecoflex 00-30 quoted at
68.9 kPa is a tangent at the origin; by 200% strain the material is several
times stiffer than that line predicts.

So: pull a real sample, and fit the law to what it did.

**Uniaxial incompressible forms.** With stretch `L` along the pull and
`1/sqrt(L)` across it (incompressible), engineering stress is

    Neo-Hookean   s = 2 C10 (L - 1/L^2)
    Yeoh          s = 2 (L - 1/L^2) [C10 + 2 C20 (I1-3) + 3 C30 (I1-3)^2]

with `I1 = L^2 + 2/L`. Yeoh's extra terms are what bend the curve upward at
large stretch, which is exactly the behaviour a single modulus misses.

**Why least squares on stress and not on strain.** A test machine controls
displacement and measures force, so stress carries the noise and strain does
not. Fitting the other way round would weight the low-strain end absurdly,
where the data is most precise and least interesting.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence

import numpy as np

#: Below this stretch a uniaxial test says nothing about the curve's shape —
#: every hyperelastic law is linear near the origin, so a fit to small-strain
#: data alone is fitting one number and inventing the rest. Silicone
#: actuators run past 100% strain (L = 2.0).
MIN_USEFUL_STRETCH = 1.3

#: Relative residual above which the law is not following the data.
#:
#: Set from measurement, not taste. A Yeoh fit to Yeoh data lands at 1e-13;
#: the same data with a realistic 2% of measurement noise lands at 0.031;
#: and a **neo-Hookean fit to a Yeoh curve** — a law that genuinely cannot
#: follow the shape — lands at 0.095. A 0.10 threshold therefore passes the
#: wrong model, which is the failure that matters here. 0.05 accepts noisy
#: data fitted by the right law and rejects the right data fitted by the
#: wrong one.
MAX_RELATIVE_RESIDUAL = 0.05

#: Bounds on the **magnitude** of `alpha`. Sign is free: real Ogden models
#: routinely use negative exponents, and the synthetic rubber these guards
#: were measured against has one at -2.0.
#:
#: `alpha` is unbounded in theory, but a fit that wants to run past 10 has
#: stopped being identified by the data rather than found something -- at
#: `alpha = 10` a term is nearly flat below stretch 2 and explodes above it.
#:
#: **The lower bound is a singularity guard, not taste.** The strain energy
#: carries `mu/alpha`, so `alpha = 0` is infinite energy while the *stress*
#: expression stays perfectly finite there -- the term simply vanishes.
#: Handing the optimiser a plain two-sided box therefore invites it straight
#: into the hole, and measured, it goes: with bounds (-10, 10) the rubber fit
#: returns `alpha2 = 0.0000` with `mu2 = 5.9e10`, improving the residual
#: (0.0381 -> 0.0329) while producing coefficients Tier 2 cannot evaluate at
#: all. A better-looking number that is physically unusable.
#:
#: So the search never sees that region: each restart draws a sign per term
#: and constrains that term to `[lo, hi]` or `[-hi, -lo]`, which is a box on
#: each restart while covering both branches across restarts.
OGDEN_ALPHA_BOUNDS = (0.1, 10.0)

#: Fraction of random restarts that must land on the best residual before an
#: Ogden fit's *coefficients* may be quoted.
#:
#: Ogden is not linear in its coefficients, so this is a genuine nonlinear
#: search with local minima — and measured on clean two-term synthetic data,
#: **only half of random starts reach the global optimum**. The other half
#: land on eleven distinct local minima whose relative residuals run 0.008 to
#: 0.014, i.e. **every one of them passes `MAX_RELATIVE_RESIDUAL`** while
#: carrying coefficients that are wrong by any amount you like — one reports
#: `mu = [14778, 346]` against a true `[6000, 24000]`.
#:
#: That is the whole reason this constant exists: for a linear fit the
#: residual certifies the answer, and for Ogden it does not. A single-start
#: Ogden fit is a coin flip that returns a plausible curve either way.
MIN_START_AGREEMENT = 0.25

#: Two Ogden terms whose `alpha` agree to within this have collapsed into
#: one, so the model is carrying a parameter pair the data does not support.
#: Seen directly in the local-minimum sweep above: two solutions came back
#: with alpha = (3.576, 3.575) and (3.591, 3.591).
OGDEN_DEGENERACY_TOLERANCE = 0.05

#: A term whose `mu` is below this fraction of the largest contributes
#: nothing to the curve, which makes its `alpha` unidentifiable — any value
#: gives the same prediction. Measured by fitting single-term data with two
#: terms: the optimiser correctly drives `mu2` to 0.0 and then reports an
#: `alpha2` of 0.693 that means nothing at all.
OGDEN_REDUNDANT_FRACTION = 1e-3


@dataclass
class MaterialFit:
    model: str
    coeffs: Dict[str, float]
    #: RMS of (fitted − measured) engineering stress, in the data's units.
    residual: float
    #: `residual` over the RMS of the measured stress. A number to compare
    #: across materials and models, where the raw residual is not.
    relative_residual: float
    #: Small-strain Young's modulus the fitted law implies, in Pa.
    #: For an incompressible solid E = 6*C10, not 2*C10 — a factor of three
    #: that is easy to lose and that silently triples every stiffness.
    youngs_modulus: float
    max_stretch: float
    n_points: int
    #: One-sigma uncertainty per coefficient, from the least-squares
    #: covariance. **Read this before quoting a coefficient.** A good
    #: residual means the curve is reproduced, not that the coefficients are
    #: determined: with 2% measurement noise the Yeoh fit reproduced the
    #: data to 3% while C20 was 44% wrong and C30 25% wrong, because the
    #: higher-order terms are nearly collinear over a finite stretch range.
    #: The *curve* is the result; the individual coefficients often are not.
    uncertainty: Dict[str, float] = None
    #: Fraction of random restarts that reached this residual. `None` for the
    #: linear laws, which have one minimum and need no restarts.
    start_agreement: Optional[float] = None
    #: Ogden term pairs whose `alpha` collapsed together, so the model is
    #: carrying parameters the data does not support.
    degenerate_terms: bool = False
    #: A parameter sitting on its bound, which means the optimiser wanted to
    #: keep going and the data stopped identifying it.
    at_bounds: bool = False
    #: A term carrying essentially no weight, so its `alpha` is arbitrary and
    #: the model has more terms than the data supports.
    redundant_terms: bool = False
    #: Deformation modes this was actually fitted to. A law reproduces the
    #: modes it saw far better than the ones it did not -- see
    #: `UNIAXIAL_EXTRAPOLATION_ERROR`.
    modes: tuple = ("uniaxial",)

    @property
    def is_trustworthy(self) -> bool:
        """Whether the fit is worth using.

        Two ways it is not for the linear laws: the data never left the
        linear regime, so the curve shape was never exercised; or the law
        simply does not follow the data.

        For Ogden there is a third, and it is the one that bites. The fit is
        a nonlinear search with local minima, and **the residual does not
        distinguish them** — measured, eleven distinct local minima on clean
        data all sat inside `MAX_RELATIVE_RESIDUAL` while carrying wrong
        coefficients. So a restart consensus is required, along with terms
        that have neither collapsed together nor run to their bounds.

        **True here certifies the curve, not the coefficients.** Read
        `well_determined` before quoting any `mu` or `alpha`. Measured on a
        two-term curve with 2% noise: the fit reproduces it to 2.1%, the
        restarts agree at 0.43, nothing is degenerate or at a bound, and
        `is_trustworthy` is True — while the coefficients come back as
        `mu = [10400, -6001]` against a true `[6000, 24000]`.
        `well_determined` flags three of the four as undetermined, which is
        the check that catches it.

        That case used to be caught here, by `at_bounds`, but only because
        the search could not reach negative exponents and so pinned itself
        against the lower bound. Allowing the negative branch removed an
        accidental guard; the honest replacement is that this flag was never
        a coefficient guarantee.
        """
        return self.failure_reason is None

    @property
    def failure_reason(self) -> Optional[str]:
        """Which check failed, as a sentence, or `None` if none did.

        **`is_trustworthy` has six exits and the error message had two.** It
        picked its reason with a ternary on `max_stretch`, so every one of the
        four Ogden-only failures was reported as a residual failure. Measured:
        a two-term Ogden fit to a clean neo-Hookean curve reproduces it to
        `relative_residual = 9.3e-11` and fails on a redundant term — and was
        told "relative residual 0.000 exceeds 0.05, so the law does not follow
        the data". A fit reproducing its data to one part in 10^10, told it does
        not follow the data, while the real defect (a term the data does not
        support) went unmentioned and has a completely different fix.

        Ordered as the checks are, so the first real failure is the one named.
        """
        if self.max_stretch < MIN_USEFUL_STRETCH:
            return (
                f"the data reaches only stretch {self.max_stretch:.3g}, under "
                f"{MIN_USEFUL_STRETCH}. Every hyperelastic law is linear near "
                "the origin, so a fit to small-strain data alone is fitting one "
                "number and inventing the rest of the curve — and these parts "
                "run past 100% strain. Pull the sample further")
        if self.relative_residual >= MAX_RELATIVE_RESIDUAL:
            return (
                f"relative residual {self.relative_residual:.4g} exceeds "
                f"{MAX_RELATIVE_RESIDUAL}, so the law does not follow the data. "
                "Try a different model rather than more data")
        if self.start_agreement is not None:
            if self.start_agreement < MIN_START_AGREEMENT:
                return (
                    f"only {self.start_agreement:.0%} of random restarts reached "
                    f"this residual, under {MIN_START_AGREEMENT:.0%}. The search "
                    "has local minima the residual cannot distinguish, so these "
                    "coefficients are one of several fits that look equally "
                    "good. Raise `starts`")
            if self.degenerate_terms:
                return (
                    "two term exponents collapsed together, so the model is "
                    "carrying parameters the data does not support. Fit fewer "
                    "terms")
            if self.at_bounds:
                return (
                    "a parameter is sitting on its bound, which means the "
                    "optimiser wanted to keep going and the data stopped "
                    "identifying it. Widen the bounds or fit fewer terms")
            if self.redundant_terms:
                return (
                    "a term carries essentially no weight, so its exponent is "
                    "arbitrary and the model has more terms than the data "
                    "supports. Fit fewer terms")
        return None

    def covers(self, mode: str) -> bool:
        """Whether `mode` was among the data this was fitted to.

        Predicting an uncovered mode is extrapolation across deformation
        space, not interpolation along a curve: a Yeoh fit to uniaxial data
        alone reproduces uniaxial to 1.7% and **equibiaxial to only 16.2%**,
        while passing every other check in this module.
        """
        if mode not in DEFORMATION_MODES:
            raise ValueError(f"unknown mode {mode!r}; use one of {DEFORMATION_MODES}")
        return mode in self.modes

    @property
    def well_determined(self) -> Dict[str, bool]:
        """Which coefficients the data actually pins down, one-sigma inside
        10% of the value. Everything else is reproducing the curve rather
        than measuring a property."""
        if not self.uncertainty:
            return {k: False for k in self.coeffs}
        return {
            k: abs(self.uncertainty[k]) < 0.10 * abs(v) if v else False
            for k, v in self.coeffs.items()
        }


#: Deformation modes a uniaxial-style test can be run in, and the
#: incompressible principal stretches each imposes.
#:
#:      uniaxial      L, L^-1/2, L^-1/2     a dumbbell pull
#:      equibiaxial   L, L,      L^-2       a membrane under pressure
#:      planar        L, 1,      L^-1       a wide strip, "pure shear"
DEFORMATION_MODES = ("uniaxial", "equibiaxial", "planar")

#: Mean error measured when a Yeoh law fitted to **uniaxial data alone** is
#: asked to predict the other modes.
#:
#: Truth was a three-term Ogden (real rubber is not exactly Yeoh, and fitting
#: a law to data generated from itself would prove nothing). The fit passes
#: every existing guard -- relative residual 0.0056, `is_trustworthy` True:
#:
#:      predicted mode   mean err   max err   ratio at L=2.2
#:      uniaxial           1.69%     6.45%        1.004
#:      planar             6.10%     7.32%        0.948
#:      equibiaxial       16.21%    19.34%        0.874
#:
#: Equibiaxial is the one that matters here: a pressurised chamber wall is a
#: membrane, so it is the mode a PneuNet actually runs in, and it is where a
#: uniaxial fit is worst -- under-predicting stress by 13% at stretch 2.2.
#: Hence `MaterialFit.covers` and the warning in `material_from_fit`.
UNIAXIAL_EXTRAPOLATION_ERROR = {"uniaxial": 0.017, "planar": 0.061,
                                "equibiaxial": 0.162}


def _mode_terms(mode: str, L: np.ndarray):
    """`(I1, base)` for a mode, where engineering stress is `base * dW/dI1`.

    `base` is `dI1/dL` for the mode, halved for equibiaxial because there
    both in-plane stretches vary together and `dW/dL` is then `P1 + P2`.
    Checked against each other: Ogden with one term at `alpha=2` reproduces
    the neo-Hookean form in all three modes to 0.00e+00.
    """
    if mode == "uniaxial":
        return L ** 2 + 2.0 / L, 2.0 * (L - L ** -2.0)
    if mode == "equibiaxial":
        return 2.0 * L ** 2 + L ** -4.0, 2.0 * (L - L ** -5.0)
    if mode == "planar":
        return L ** 2 + 1.0 + L ** -2.0, 2.0 * (L - L ** -3.0)
    raise ValueError(f"unknown mode {mode!r}; use one of {DEFORMATION_MODES}")


def _ogden_mode_stress(coeffs: Dict[str, float], L: np.ndarray, mode: str):
    total = np.zeros_like(L)
    terms = sum(1 for k in coeffs if k.startswith("mu"))
    for p in range(1, terms + 1):
        mu, alpha = coeffs[f"mu{p}"], coeffs[f"alpha{p}"]
        if mode == "uniaxial":
            total = total + mu * (L ** (alpha - 1.0) - L ** (-alpha / 2.0 - 1.0))
        elif mode == "equibiaxial":
            total = total + mu * (L ** (alpha - 1.0) - L ** (-2.0 * alpha - 1.0))
        elif mode == "planar":
            total = total + mu * (L ** (alpha - 1.0) - L ** (-alpha - 1.0))
        else:
            raise ValueError(f"unknown mode {mode!r}; use one of {DEFORMATION_MODES}")
    return total


def stress(model: str, coeffs: Dict[str, float], stretch, mode: str = "uniaxial"):
    """Engineering stress a law predicts, in any of `DEFORMATION_MODES`.

    Engineering rather than Cauchy: force over the *original* area, which is
    what a test machine reports and what a datasheet quotes.
    """
    L = np.asarray(stretch, dtype=np.float64)
    if model == "ogden":
        return _ogden_mode_stress(coeffs, L, mode)
    I1, base = _mode_terms(mode, L)
    d = I1 - 3.0
    if model == "neo_hookean":
        return base * coeffs["C10"]
    if model == "yeoh":
        return base * (coeffs["C10"] + 2.0 * coeffs["C20"] * d
                       + 3.0 * coeffs["C30"] * d ** 2)
    raise ValueError(f"unsupported model {model!r}")


def _uniaxial_stress(model: str, coeffs: Dict[str, float], stretch: np.ndarray) -> np.ndarray:
    """Engineering stress for an incompressible uniaxial pull."""
    L = np.asarray(stretch, dtype=np.float64)
    I1 = L ** 2 + 2.0 / L
    base = 2.0 * (L - 1.0 / L ** 2)
    if model == "neo_hookean":
        return base * coeffs["C10"]
    if model == "yeoh":
        d = I1 - 3.0
        return base * (coeffs["C10"] + 2.0 * coeffs["C20"] * d + 3.0 * coeffs["C30"] * d ** 2)
    if model == "ogden":
        # sum_p mu_p (L^(a_p - 1) - L^(-a_p/2 - 1)), from the incompressible
        # uniaxial state L1 = L, L2 = L3 = L^-1/2, divided by L to give
        # engineering rather than Cauchy stress
        total = np.zeros_like(L)
        for mu, alpha in _ogden_pairs(coeffs):
            total = total + mu * (L ** (alpha - 1.0) - L ** (-alpha / 2.0 - 1.0))
        return total
    raise ValueError(
        f"unsupported model {model!r}; use 'neo_hookean', 'yeoh' or 'ogden'"
    )


def _ogden_pairs(coeffs: Dict[str, float]):
    """`(mu_p, alpha_p)` pairs, ordered as stored."""
    terms = sum(1 for k in coeffs if k.startswith("mu"))
    return [(coeffs[f"mu{p}"], coeffs[f"alpha{p}"]) for p in range(1, terms + 1)]


def fit_uniaxial(
    stretch: Sequence[float],
    stress: Sequence[float],
    model: str = "yeoh",
    name: Optional[str] = None,
) -> MaterialFit:
    """Fit `model` to a measured uniaxial curve.

    `stretch` is L = 1 + engineering strain (so 2.0 is 100% strain);
    `stress` is engineering stress in pascals — force over the *original*
    cross-section, which is what a test machine reports.

    Both supported laws are **linear in their coefficients** once the stretch
    terms are evaluated, so this is one least-squares solve with no starting
    guess to get wrong and no local minimum to fall into. That matters more
    than it sounds: a nonlinear fit that converges to a poor optimum returns
    coefficients that reproduce the data badly while looking like a result.
    """
    L = np.asarray(stretch, dtype=np.float64)
    s = np.asarray(stress, dtype=np.float64)
    if L.shape != s.shape:
        raise ValueError(f"stretch and stress must match in length, got {L.shape} and {s.shape}")
    if np.any(L <= 0):
        raise ValueError("stretch must be positive; it is L = 1 + strain, not the strain itself")

    terms = {"neo_hookean": 1, "yeoh": 3}
    if model not in terms:
        raise ValueError(f"unsupported model {model!r}; use {sorted(terms)}")
    if len(L) < terms[model]:
        raise ValueError(
            f"{model} has {terms[model]} coefficients and needs at least that many points, "
            f"got {len(L)}"
        )

    I1 = L ** 2 + 2.0 / L
    base = 2.0 * (L - 1.0 / L ** 2)
    d = I1 - 3.0

    if model == "neo_hookean":
        design = np.column_stack([base])
        keys = ["C10"]
    else:
        design = np.column_stack([base, 2.0 * base * d, 3.0 * base * d ** 2])
        keys = ["C10", "C20", "C30"]

    solution, *_ = np.linalg.lstsq(design, s, rcond=None)
    coeffs = {k: float(v) for k, v in zip(keys, solution)}

    predicted = _uniaxial_stress(model, coeffs, L)
    residual = float(np.sqrt(np.mean((predicted - s) ** 2)))
    scale = float(np.sqrt(np.mean(s ** 2)))

    # Per-coefficient one-sigma, from the least-squares covariance
    # `sigma^2 (X^T X)^-1`. Needed because the higher-order Yeoh terms are
    # nearly collinear over any finite stretch range: the fit reproduces the
    # curve while the individual coefficients wander, and without this a
    # caller reads C20 as a measured material property when it is not.
    dof = max(len(L) - len(keys), 1)
    variance = float(np.sum((predicted - s) ** 2)) / dof
    try:
        covariance = variance * np.linalg.inv(design.T @ design)
        sigma = np.sqrt(np.abs(np.diag(covariance)))
    except np.linalg.LinAlgError:
        sigma = np.full(len(keys), np.inf)
    uncertainty = {k: float(v) for k, v in zip(keys, sigma)}

    return MaterialFit(
        model=model,
        coeffs=coeffs,
        residual=residual,
        relative_residual=residual / max(scale, 1e-30),
        # E = 6*C10 for an incompressible solid (E = 2G(1+nu), G = 2*C10,
        # nu = 0.5). Using 2*C10 here would report a third of the true
        # stiffness while looking entirely reasonable.
        youngs_modulus=6.0 * coeffs["C10"],
        max_stretch=float(L.max()),
        n_points=len(L),
        uncertainty=uncertainty,
    )


def _fit_ogden_modes(data, terms, starts, seed):
    """Ogden fitted across one or more deformation modes.

    Shared by `fit_ogden` (uniaxial) and `fit_modes(model="ogden")`. A mode
    changes only which closed form each residual uses, so the restart
    machinery -- and every guard it carries -- applies unchanged.
    """
    from scipy.optimize import least_squares

    if terms < 1:
        raise ValueError("an Ogden fit needs at least one term")
    if not data:
        raise ValueError("an Ogden fit needs at least one mode of data")

    prepared, points = [], 0
    for mode, (stretch, measured) in data.items():
        if mode not in DEFORMATION_MODES:
            raise ValueError(f"unknown mode {mode!r}; use one of {DEFORMATION_MODES}")
        L = np.asarray(stretch, dtype=np.float64)
        y = np.asarray(measured, dtype=np.float64)
        if L.shape != y.shape:
            raise ValueError(
                f"{mode}: stretch and stress must match in length, got "
                f"{L.shape} and {y.shape}")
        if np.any(L <= 0):
            raise ValueError(f"{mode}: stretch must be positive; it is L = 1 + strain")
        # weight each mode by its own scale so a stiff mode does not win the
        # fit on magnitude alone -- same reasoning as `fit_modes`
        weight = 1.0 / max(float(np.sqrt(np.mean(y ** 2))), 1e-30)
        prepared.append((mode, L, y, weight))
        points += len(L)

    if points < 2 * terms:
        raise ValueError(
            f"a {terms}-term Ogden law has {2 * terms} coefficients and needs at "
            f"least that many points, got {points}"
        )

    alpha_lo, alpha_hi = OGDEN_ALPHA_BOUNDS

    def _bounds_for(signs):
        """Box bounds for one sign pattern, with `mu*alpha > 0` per term.

        Drucker stability wants each term's `mu*alpha` positive, so a
        negative exponent needs a negative `mu` -- the synthetic rubber has
        exactly that pair (mu=-8e3, alpha=-2.0). Tying the two signs
        together enforces stability and is what makes a negative branch
        usable rather than merely reachable.
        """
        lower = np.empty(2 * terms)
        upper = np.empty(2 * terms)
        for p, sign in enumerate(signs):
            if sign > 0:
                lower[2 * p], upper[2 * p] = 0.0, np.inf
                lower[2 * p + 1], upper[2 * p + 1] = alpha_lo, alpha_hi
            else:
                lower[2 * p], upper[2 * p] = -np.inf, 0.0
                lower[2 * p + 1], upper[2 * p + 1] = -alpha_hi, -alpha_lo
        return lower, upper

    def _mode_prediction(params, L, mode):
        total = np.zeros_like(L)
        for p in range(terms):
            mu, alpha = params[2 * p], params[2 * p + 1]
            if mode == "uniaxial":
                total = total + mu * (L ** (alpha - 1.0) - L ** (-alpha / 2.0 - 1.0))
            elif mode == "equibiaxial":
                total = total + mu * (L ** (alpha - 1.0) - L ** (-2.0 * alpha - 1.0))
            else:
                total = total + mu * (L ** (alpha - 1.0) - L ** (-alpha - 1.0))
        return total

    def weighted_residual(params):
        return np.concatenate([
            (_mode_prediction(params, L, mode) - y) * weight
            for mode, L, y, weight in prepared
        ])

    all_stress = np.concatenate([y for _, _, y, _ in prepared])
    scale = float(np.sqrt(np.mean(all_stress ** 2)))

    rng = np.random.default_rng(seed)
    solutions = []
    for start in range(starts):
        # first restart is all-positive, so the common case is always tried
        signs = (np.ones(terms) if start == 0
                 else rng.choice([-1.0, 1.0], size=terms))
        lower, upper = _bounds_for(signs)
        guess = np.empty(2 * terms)
        magnitude = 10.0 ** rng.uniform(2.0, np.log10(max(scale, 10.0)) + 1.0, terms)
        guess[0::2] = magnitude * signs
        guess[1::2] = rng.uniform(alpha_lo, min(6.0, alpha_hi), terms) * signs
        try:
            found = least_squares(weighted_residual, guess,
                                  bounds=(lower, upper), max_nfev=4000)
        except Exception:
            continue
        solutions.append((float(np.sqrt(np.mean(found.fun ** 2))), found,
                          tuple(signs)))

    if not solutions:
        raise ValueError("no Ogden restart converged; the data may not be a pull curve")

    solutions.sort(key=lambda entry: entry[0])
    weighted_rms, best, best_signs = solutions[0]

    # Consensus: how many independent starts found this same minimum. A
    # residual within 1% of the best is the same basin for this purpose.
    #
    # The floor matters and is easy to get wrong. `weighted_rms` is already
    # divided by each mode's stress scale, so it is dimensionless -- a bare
    # 1e-12 floor is effectively zero and makes the comparison count only
    # starts that match an exact-to-machine-precision residual. That
    # measured 0.29 agreement on data where the scale-relative floor gives
    # 0.62, which is near enough MIN_START_AGREEMENT (0.25) to fail by luck.
    tolerance = max(1e-9, 1.01 * weighted_rms)

    # Counted among restarts that used the **winning sign pattern**, not all
    # of them. There are 2**terms branches and a restart on the wrong branch
    # cannot reach the best minimum however easy the landscape is, so a
    # global fraction is diluted by roughly 2**-terms for reasons that have
    # nothing to do with identifiability. Measured: a clean two-term
    # recovery that scored 0.62 before sign patterns existed scored 0.12
    # after, and an *exact* three-term recovery of the truth scored 0.12 --
    # both would have been refused for a difficulty they do not have.
    same_branch = [r for r, _, signs in solutions if signs == best_signs]
    agreement = sum(1 for r in same_branch if r <= tolerance) / len(same_branch)

    params = best.x
    order = np.argsort(-params[1::2])          # descending alpha, so a fit is
    mu_sorted = params[0::2][order]            # reproducible rather than
    alpha_sorted = params[1::2][order]         # ordered by the optimiser luck

    coeffs = {}
    for p, (mu, alpha) in enumerate(zip(mu_sorted, alpha_sorted), start=1):
        coeffs[f"mu{p}"] = float(mu)
        coeffs[f"alpha{p}"] = float(alpha)

    # residual reported unweighted, in the data own units, over every mode
    predicted = np.concatenate([_mode_prediction(params, L, mode)
                                for mode, L, _, _ in prepared])
    residual = float(np.sqrt(np.mean((predicted - all_stress) ** 2)))

    dof = max(points - 2 * terms, 1)
    variance = float(np.sum(best.fun ** 2)) / dof
    try:
        covariance = variance * np.linalg.inv(best.jac.T @ best.jac)
        sigma = np.sqrt(np.abs(np.diag(covariance)))
    except np.linalg.LinAlgError:
        sigma = np.full(2 * terms, np.inf)
    sigma_mu = sigma[0::2][order]
    sigma_alpha = sigma[1::2][order]
    uncertainty = {}
    for p in range(terms):
        uncertainty[f"mu{p + 1}"] = float(sigma_mu[p])
        uncertainty[f"alpha{p + 1}"] = float(sigma_alpha[p])

    degenerate = False
    for i in range(terms):
        for j in range(i + 1, terms):
            spread = abs(alpha_sorted[i] - alpha_sorted[j])
            if spread <= OGDEN_DEGENERACY_TOLERANCE * max(
                    abs(alpha_sorted[i]), abs(alpha_sorted[j]), 1e-30):
                degenerate = True

    # on magnitude, since alpha may now be negative. The lower edge is the
    # singularity guard, so sitting on it means the fit wanted an exponent
    # whose energy Tier 2 cannot evaluate.
    magnitudes = np.abs(alpha_sorted)
    at_bounds = bool(np.any(magnitudes <= alpha_lo * (1.0 + 1e-6))
                     or np.any(magnitudes >= alpha_hi * (1.0 - 1e-6)))

    # A term the optimiser has zeroed contributes nothing, so its alpha is
    # unidentifiable -- any value predicts the same curve. Fitting single-term
    # data with two terms drives mu2 to 0.0 and leaves an alpha2 of 0.693
    # that reads like a fitted material property and is not one.
    largest = float(np.max(np.abs(mu_sorted))) if terms else 0.0
    redundant = bool(terms > 1 and largest > 0
                     and np.any(np.abs(mu_sorted) < OGDEN_REDUNDANT_FRACTION * largest))

    return MaterialFit(
        model="ogden",
        coeffs=coeffs,
        residual=residual,
        relative_residual=residual / max(scale, 1e-30),
        # 2*G = sum(mu_p * alpha_p) and E = 3G for an incompressible solid,
        # so E = 1.5 * sum(mu*alpha). Cross-checked against the neo-Hookean
        # path: Ogden with a single term at alpha=2 reproduces
        # `2*C10*(L - 1/L^2)` to 2e-15 and gives the same E as `6*C10`.
        youngs_modulus=1.5 * float(np.sum(mu_sorted * alpha_sorted)),
        max_stretch=float(max(L.max() for _, L, _, _ in prepared)),
        n_points=points,
        uncertainty=uncertainty,
        start_agreement=agreement,
        degenerate_terms=degenerate,
        at_bounds=at_bounds,
        redundant_terms=redundant,
        modes=tuple(mode for mode, _, _, _ in prepared),
    )


def fit_ogden(
    stretch: Sequence[float],
    stress_data: Sequence[float],
    terms: int = 2,
    starts: int = 24,
    seed: int = 0,
) -> MaterialFit:
    """Fit an Ogden law to a measured **uniaxial** curve.

    Unlike Yeoh and neo-Hookean this is **not** linear in its coefficients,
    so it is a real nonlinear search -- with a starting guess to get wrong
    and local minima to converge into badly. `fit_uniaxial` is one
    least-squares solve for exactly that reason; this is what it costs to
    give that up.

    **The residual cannot tell you whether the search succeeded.** Measured
    on clean two-term synthetic data with 24 random restarts, half the
    starts reach the global optimum and the rest land on eleven distinct
    local minima with relative residuals from 0.008 to 0.014 -- all inside
    `MAX_RELATIVE_RESIDUAL`, all with wrong coefficients, one reporting
    `mu = [14778, 346]` against a true `[6000, 24000]`. So the fit restarts
    from many points and reports `start_agreement`, and `is_trustworthy`
    requires a consensus rather than a good residual.

    **Even at the global optimum the coefficients are usually not the
    result.** With 2% measurement noise the recovered curve is good to 1.5%
    while `mu` comes back as `[1.7, 18326]` against `[6000, 24000]` and one
    `alpha` runs to its bound. Read `well_determined`, `degenerate_terms`
    and `at_bounds`, and quote the curve.

    For several modes at once use `fit_modes(data, model="ogden")`, which
    shares this machinery.

    `terms` is the number of `(mu, alpha)` pairs. Two is the usual choice
    for silicone; more terms fit better and identify worse.
    """
    return _fit_ogden_modes({"uniaxial": (stretch, stress_data)},
                            terms=terms, starts=starts, seed=seed)

def uniaxial_stress(model: str, coeffs: Dict[str, float], stretch) -> np.ndarray:
    """Engineering stress a fitted law predicts — for plotting a fit against
    the data it came from, which is the only honest way to look at one."""
    return _uniaxial_stress(model, coeffs, np.asarray(stretch, dtype=np.float64))


def fit_modes(data: Dict[str, tuple], model: str = "yeoh",
              name: Optional[str] = None, ogden_terms: int = 2,
              starts: int = 24, seed: int = 0) -> MaterialFit:
    """Fit one coefficient set to several deformation modes at once.

    `data` maps a mode name to `(stretch, stress)`, e.g.
    `{"uniaxial": (Lu, su), "equibiaxial": (Lb, sb)}`.

    **Still one least-squares solve.** The mode changes only the basis
    functions multiplying the coefficients, not the linearity, so Yeoh and
    neo-Hookean keep the property that makes them trustworthy here: no
    starting guess to get wrong and no local minimum to converge into
    badly. That is why this is worth doing for them even though `fit_ogden`
    exists.

    **Why bother.** A law reproduces the modes it saw far better than the
    ones it did not. Fitted to uniaxial alone, Yeoh reproduces uniaxial to
    1.7% and equibiaxial to **16.2%** — while passing every other check in
    this module. A pressurised chamber wall is a membrane, so equibiaxial is
    the mode a PneuNet actually runs in.

    Modes are weighted by their own stress scale, so a stiff mode does not
    dominate the fit simply by carrying larger numbers.

    `model="ogden"` is accepted and routes to the restart search, since
    Ogden is not linear in its coefficients; `ogden_terms`, `starts` and
    `seed` apply only to that path.
    """
    if not data:
        raise ValueError("fit_modes needs at least one mode of data")
    for mode in data:
        if mode not in DEFORMATION_MODES:
            raise ValueError(f"unknown mode {mode!r}; use one of {DEFORMATION_MODES}")

    if model == "ogden":
        # not linear in its coefficients, so it takes the restart search
        # rather than one solve -- but the mode stacking is identical
        return _fit_ogden_modes(data, terms=ogden_terms, starts=starts, seed=seed)

    terms = {"neo_hookean": 1, "yeoh": 3}
    if model not in terms:
        raise ValueError(
            f"unsupported model {model!r}; use {sorted(terms)} or 'ogden'"
        )

    rows, targets, stretches, points = [], [], [], 0
    for mode, (stretch, measured) in data.items():
        L = np.asarray(stretch, dtype=np.float64)
        y = np.asarray(measured, dtype=np.float64)
        if L.shape != y.shape:
            raise ValueError(f"{mode}: stretch and stress must match in length")
        if np.any(L <= 0):
            raise ValueError(f"{mode}: stretch must be positive")
        I1, base = _mode_terms(mode, L)
        d = I1 - 3.0
        if model == "neo_hookean":
            design = np.column_stack([base])
        else:
            design = np.column_stack([base, 2.0 * base * d, 3.0 * base * d ** 2])
        # weight each mode by its own scale so a stiff mode does not win on
        # magnitude alone
        weight = 1.0 / max(float(np.sqrt(np.mean(y ** 2))), 1e-30)
        rows.append(design * weight)
        targets.append(y * weight)
        stretches.append(L)
        points += len(L)

    keys = ["C10"] if model == "neo_hookean" else ["C10", "C20", "C30"]
    if points < len(keys):
        raise ValueError(
            f"{model} has {len(keys)} coefficients and needs at least that many "
            f"points, got {points}"
        )

    solution, *_ = np.linalg.lstsq(np.vstack(rows), np.concatenate(targets), rcond=None)
    coeffs = {k: float(v) for k, v in zip(keys, solution)}

    # residual reported in the data's own units, unweighted, over every mode
    predicted, actual = [], []
    for mode, (stretch, measured) in data.items():
        predicted.append(stress(model, coeffs, np.asarray(stretch, dtype=np.float64), mode))
        actual.append(np.asarray(measured, dtype=np.float64))
    predicted = np.concatenate(predicted)
    actual = np.concatenate(actual)
    residual = float(np.sqrt(np.mean((predicted - actual) ** 2)))
    scale = float(np.sqrt(np.mean(actual ** 2)))

    dof = max(points - len(keys), 1)
    stacked = np.vstack(rows)
    # The objective uses stress-normalized rows. Its residual variance must
    # use those same units; Pa² residuals here would make sigma scale as Pa².
    # This covariance assumes common independent normalized residual noise
    # and fixed weights. It is not calibrated measurement uncertainty.
    weighted_residual = stacked @ solution - np.concatenate(targets)
    variance = float(np.sum(weighted_residual ** 2)) / dof
    try:
        covariance = variance * np.linalg.inv(stacked.T @ stacked)
        sigma = np.sqrt(np.abs(np.diag(covariance)))
    except np.linalg.LinAlgError:
        sigma = np.full(len(keys), np.inf)

    return MaterialFit(
        model=model,
        coeffs=coeffs,
        residual=residual,
        relative_residual=residual / max(scale, 1e-30),
        youngs_modulus=6.0 * coeffs["C10"],
        max_stretch=float(max(L.max() for L in stretches)),
        n_points=points,
        uncertainty={k: float(v) for k, v in zip(keys, sigma)},
        modes=tuple(data),
    )


def material_from_fit(
    fit: MaterialFit,
    name: str,
    nu: float = 0.499,
    rho: float = 1070.0,
    strict: bool = True,
):
    """Turn a fitted curve into a `Material` the solver can use.

    This is the step that makes fitting worth doing: without it a fit is a
    number on a screen and every solve still runs on a datasheet modulus.

    `E` comes from the fitted law rather than being carried alongside it —
    `6*C10` for an incompressible solid — so the small-strain stiffness and
    the large-strain curve are the *same* material rather than two
    descriptions that can drift apart.

    `nu` defaults to a real silicone's 0.499 rather than to the solver's
    working cap of 0.45. The material should describe the material; the
    tiers apply their own cap (see `xpbd.DEFAULT_POISSON`) for conditioning
    reasons, and baking their workaround into the material data would make
    that trade invisible at the point it matters.

    `strict` refuses a fit that failed its own checks — a law that could not
    follow the data, or data that never left the linear regime. Converting
    such a fit produces a `Material` that looks exactly like a good one and
    is wrong in a way nothing downstream can detect. Pass `strict=False`
    only if you intend to use it knowing that.
    """
    from .model import Material

    if not fit.covers("equibiaxial"):
        warnings.warn(
            f"fitted to {list(fit.modes)} only: a pressurised chamber wall is a "
            "membrane, and equibiaxial is the mode it runs in. Measured, a Yeoh "
            "law fitted to uniaxial data alone reproduces uniaxial to 1.7% and "
            "equibiaxial to 16.2%, under-predicting stress by 13% at stretch "
            "2.2 -- while passing every other check here. Add equibiaxial data "
            "and use fit_modes if the part is pressurised.",
            RuntimeWarning,
            stacklevel=2,
        )

    if strict and not fit.is_trustworthy:
        # `failure_reason` rather than a ternary on `max_stretch`. That ternary
        # reported all four Ogden-only failures as residual failures: a fit
        # reproducing its data to 9.3e-11 with a redundant term was told
        # "relative residual 0.000 exceeds 0.05, so the law does not follow the
        # data". The reasons have different fixes -- pull the sample further,
        # change the model, raise `starts`, fit fewer terms -- so naming the
        # wrong one sends the caller to change the wrong thing.
        reason = fit.failure_reason
        raise ValueError(
            f"refusing to build a Material from an untrustworthy fit: {reason}. "
            "The resulting Material would be indistinguishable from a good one "
            "downstream. Pass strict=False to override."
        )

    return Material(
        name=name,
        E=fit.youngs_modulus,
        nu=nu,
        rho=rho,
        model=fit.model,
        coeffs=dict(fit.coeffs),
    )
