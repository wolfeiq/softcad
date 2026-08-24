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

from dataclasses import dataclass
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

    @property
    def is_trustworthy(self) -> bool:
        """Whether the fit is worth using.

        Two ways it is not: the data never left the linear regime, so the
        curve shape was never exercised; or the law simply does not follow
        the data.
        """
        return (
            self.max_stretch >= MIN_USEFUL_STRETCH
            and self.relative_residual < MAX_RELATIVE_RESIDUAL
        )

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
    raise ValueError(f"unsupported model {model!r}; use 'neo_hookean' or 'yeoh'")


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


def uniaxial_stress(model: str, coeffs: Dict[str, float], stretch) -> np.ndarray:
    """Engineering stress a fitted law predicts — for plotting a fit against
    the data it came from, which is the only honest way to look at one."""
    return _uniaxial_stress(model, coeffs, np.asarray(stretch, dtype=np.float64))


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

    if strict and not fit.is_trustworthy:
        reason = (
            f"data reached only stretch {fit.max_stretch:.2f} (< {MIN_USEFUL_STRETCH}), "
            "so the curve's shape was never exercised"
            if fit.max_stretch < MIN_USEFUL_STRETCH
            else f"relative residual {fit.relative_residual:.3f} exceeds "
                 f"{MAX_RELATIVE_RESIDUAL}, so the law does not follow the data"
        )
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
