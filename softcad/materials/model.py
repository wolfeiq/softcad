"""Material properties and the hyperelastic constitutive models the Tier-2
solver (M4) consumes.

`Material` is the value carried by the material field — a plain dataclass of
scalars so it can be lerped continuously (see `blend`), which is what makes
`MaterialGradient` and material-aware `smooth_union` possible at all.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, Optional, Tuple


@dataclass(frozen=True)
class Material:
    """`E` in Pa, `nu` dimensionless, `rho` in kg/m^3.

    `model` names the hyperelastic constitutive law and `coeffs` holds its
    parameters (Pa, except dimensionless exponents) — e.g. `yeoh` with
    `{"C10":..., "C20":..., "C30":...}`, `ogden` with `{"mu1":..., "alpha1":...}`,
    `neo_hookean` with `{"C10":..., "D1":...}`, `mooney_rivlin` with
    `{"C10":..., "C01":...}`. `linear` means "no hyperelastic law, use E/nu",
    which is what rigid mounts and printed plastics get.
    """

    name: str
    E: float
    nu: float
    rho: float
    model: str = "linear"
    coeffs: Dict[str, float] = field(default_factory=dict)
    #: Datasheet elongation at break, as a **fraction** — 9.0 means 900%.
    #:
    #: `None` where this project does not have a figure it can cite, which is
    #: most of them. That is deliberate: `strain.margin_to` divides the
    #: measured peak by this number, so a guessed value produces a margin that
    #: is confident, plausible and made up. A missing margin is a smaller
    #: failure than a fabricated one.
    #:
    #: A fraction rather than a percentage because `margin_to` expects one,
    #: and the two differ by 100x in a quantity that ends up in a "will it
    #: survive" answer — entering 900 for Ecoflex would report every part as
    #: ~100% safe.
    elongation_at_break: Optional[float] = None

    def with_name(self, name: str) -> "Material":
        return replace(self, name=name)


def blend(a: Material, b: Material, t: float) -> Material:
    """Interpolate `a` -> `b` by `t` in [0, 1]. Scalar properties lerp
    directly. The constitutive model is discrete and can't be interpolated,
    so the dominant material's (`t < 0.5`) law is kept and its coefficients
    lerped toward the other's only where both define the same coefficient —
    blending a Yeoh tip into a linear-elastic mount has no meaningful
    intermediate law, so the honest thing is to keep one law rather than
    invent a hybrid. E/nu/rho still grade continuously, which is what the
    stiffness gradient the user actually authored depends on.
    """
    t = min(max(t, 0.0), 1.0)
    dominant, other, local_t = (a, b, t) if t < 0.5 else (b, a, 1.0 - t)

    coeffs = dict(dominant.coeffs)
    for key, value in dominant.coeffs.items():
        if key in other.coeffs:
            coeffs[key] = value * (1.0 - local_t) + other.coeffs[key] * local_t

    return Material(
        name=f"{a.name}~{b.name}" if 0.0 < t < 1.0 else (a.name if t == 0.0 else b.name),
        E=a.E * (1.0 - t) + b.E * t,
        nu=a.nu * (1.0 - t) + b.nu * t,
        rho=a.rho * (1.0 - t) + b.rho * t,
        model=dominant.model,
        coeffs=coeffs,
    )


# Literature values for the elastomers and print materials this community
# actually uses, so users don't hand-enter Yeoh/Ogden coefficients.
# Silicone Yeoh coefficients follow the widely-cited uniaxial fits for the
# Smooth-On elastomer line; treat them as sane defaults to be overridden by
# a user's own material characterization, not as certified data.
PRESETS: Dict[str, Material] = {
    "ecoflex_00_30": Material(
        name="Ecoflex 00-30",
        E=68.9e3,
        nu=0.499,
        rho=1070.0,
        model="yeoh",
        coeffs={"C10": 12.5e3, "C20": -0.717e3, "C30": 0.0631e3},
        # 900%, the figure `sim.strain` already cites. Populated here only
        # for the two materials this repo has a citable number for; the rest
        # stay None rather than being estimated.
        elongation_at_break=9.0,
    ),
    "ecoflex_00_50": Material(
        name="Ecoflex 00-50",
        E=82.7e3,
        nu=0.499,
        rho=1070.0,
        model="yeoh",
        coeffs={"C10": 19.0e3, "C20": -0.9e3, "C30": 0.09e3},
    ),
    "dragon_skin_10": Material(
        name="Dragon Skin 10",
        E=152.0e3,
        nu=0.499,
        rho=1070.0,
        model="yeoh",
        coeffs={"C10": 36.0e3, "C20": -1.2e3, "C30": 0.15e3},
    ),
    "dragon_skin_30": Material(
        name="Dragon Skin 30",
        E=593.0e3,
        nu=0.499,
        rho=1080.0,
        model="yeoh",
        coeffs={"C10": 119.0e3, "C20": -3.6e3, "C30": 0.45e3},
        elongation_at_break=3.64,        # 364%
    ),
    "smooth_sil_950": Material(
        name="Smooth-Sil 950",
        E=1.4e6,
        nu=0.499,
        rho=1210.0,
        model="yeoh",
        coeffs={"C10": 280.0e3, "C20": -8.0e3, "C30": 1.0e3},
    ),
    "tpu_95a": Material(
        name="TPU 95A",
        E=26.0e6,
        nu=0.45,
        rho=1210.0,
        model="mooney_rivlin",
        coeffs={"C10": 3.5e6, "C01": 0.9e6},
    ),
    "pla": Material(name="PLA", E=3.5e9, nu=0.36, rho=1240.0, model="linear"),
    "petg": Material(name="PETG", E=2.1e9, nu=0.40, rho=1270.0, model="linear"),
    "abs": Material(name="ABS", E=2.3e9, nu=0.35, rho=1040.0, model="linear"),
    "aluminium_6061": Material(name="Aluminium 6061", E=68.9e9, nu=0.33, rho=2700.0, model="linear"),
}

DEFAULT_MATERIAL = PRESETS["ecoflex_00_30"]


def preset(key: str) -> Material:
    if key not in PRESETS:
        raise KeyError(f"unknown material preset {key!r}; choices: {sorted(PRESETS)}")
    return PRESETS[key]


def stiffness_range() -> Tuple[float, float]:
    """Young's-modulus span across the preset library, for viewport
    stiffness-color normalization."""
    values = [m.E for m in PRESETS.values()]
    return min(values), max(values)
