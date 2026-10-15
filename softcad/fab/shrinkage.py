"""Cure shrinkage, and the mold you have to cut to end up with the part you drew.

Cast silicone comes out of the mold smaller than the mold. Platinum-cure
systems are around 0.1% linear, tin-cure nearer 0.5-1%, and the compensation
is to cut the mold *larger* by the reciprocal so the cured part lands on
nominal.

**The trap is the datasheet, not the arithmetic.** Shrinkage is quoted both
as a *linear* and a *volumetric* figure, and for small strains the volumetric
one is very nearly **three times** the linear one:

    linear   0.10%   0.50%   1.00%   2.00%
    volumetric  0.300%  1.493%  2.970%  5.881%
    ratio       2.997   2.985   2.970   2.940

So a 3% volumetric figure typed in where a linear one belongs asks for
1.031x compensation instead of 1.010x — **2.07 mm of error on a 100 mm
part**, in the direction that makes everything too big, and it renders as a
perfectly ordinary mold. `kind` is therefore a required argument with no
default: there is no safe guess, and making the caller name the convention
makes them look at the datasheet.

**The compensation form matters less, but it is still not `1 + s`.** To undo
a shrinkage of `s` you scale by `1/(1-s)`, not `1+s`; the two agree to first
order and leave a residual of `s²`. At 3% that is 0.09 mm on a 100 mm part,
which is inside the fit tolerance of a mold register. `shrink(compensate(x))`
returns `x` to machine precision here, and does not with the naive form.

**Scaling about the origin also moves the part.** A chamber drawn at
`center=(0, 0, 35)` scaled by 1.01 about the origin lands at 35.35 — it grew
*and* translated, which shifts it relative to the parting plane and the
registration pins. `compensate` scales about the part's own centre so it
grows in place.

**What this does not model.** Shrinkage in a real mold is not free: the part
grips cores and corners, so it shrinks anisotropically and residual stress
remains. This assumes free isotropic shrinkage, which is right for a part
that releases cleanly and wrong for one with a deep core it has to pull off.
The tool has no way to tell those apart, so the assumption is stated rather
than detected.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..fields.transform import scale, translate

#: Above this, a figure presented as *linear* shrinkage is almost certainly a
#: volumetric one — 5% linear is 14% by volume, which no castable elastomer
#: does. Refused rather than warned, because the failure is a mold cut 3x too
#: large and it looks entirely normal.
MAX_PLAUSIBLE_LINEAR_SHRINKAGE = 0.05

LINEAR = "linear"
VOLUMETRIC = "volumetric"


def linear_from_volumetric(volumetric: float) -> float:
    """Linear shrinkage implied by a volumetric figure.

    `(1 - s_l)^3 = 1 - s_v`, so `s_l = 1 - (1 - s_v)^(1/3)` — near `s_v/3`
    for small values, and that factor of three is the whole reason this
    function exists.
    """
    if not 0.0 <= volumetric < 1.0:
        raise ValueError(
            f"volumetric shrinkage {volumetric} must be a fraction in [0, 1); "
            "3% is 0.03, not 3"
        )
    return 1.0 - (1.0 - volumetric) ** (1.0 / 3.0)


def volumetric_from_linear(linear: float) -> float:
    """Volumetric shrinkage implied by a linear figure. `1 - (1 - s_l)^3`."""
    if not 0.0 <= linear < 1.0:
        raise ValueError(
            f"linear shrinkage {linear} must be a fraction in [0, 1); "
            "1% is 0.01, not 1"
        )
    return 1.0 - (1.0 - linear) ** 3


def _linear_shrinkage(shrinkage: float, kind: str) -> float:
    """Normalise a quoted figure to linear, refusing an implausible one."""
    if kind == VOLUMETRIC:
        return linear_from_volumetric(shrinkage)
    if kind != LINEAR:
        raise ValueError(
            f"kind must be {LINEAR!r} or {VOLUMETRIC!r}, got {kind!r}. There is "
            "no default: datasheets quote both, they differ by about 3x, and "
            "guessing wrong scales the mold by three times the intended amount."
        )
    if not 0.0 <= shrinkage < 1.0:
        raise ValueError(
            f"linear shrinkage {shrinkage} must be a fraction in [0, 1); "
            "1% is 0.01, not 1"
        )
    if shrinkage > MAX_PLAUSIBLE_LINEAR_SHRINKAGE:
        implied = volumetric_from_linear(shrinkage)
        equivalent = linear_from_volumetric(shrinkage)
        raise ValueError(
            f"{shrinkage:.3f} linear shrinkage is {implied:.3f} by volume, which "
            "no castable elastomer does. This is almost certainly a volumetric "
            f"figure: pass kind='{VOLUMETRIC}' and it becomes {equivalent:.5f} "
            "linear. Passing it as linear would cut the mold about three times "
            "too large and would look entirely normal."
        )
    return shrinkage


@dataclass(frozen=True)
class ShrinkageCompensation:
    """The scale factor to cut the mold at, and what it does to a dimension."""
    linear: float
    volumetric: float
    #: Multiply every mold dimension by this.
    factor: float

    def mold_dimension(self, nominal: float) -> float:
        """Mold dimension that cures to `nominal`."""
        return nominal * self.factor

    def cured_dimension(self, mold: float) -> float:
        """What a mold dimension cures to."""
        return mold * (1.0 - self.linear)

    @property
    def round_trip_error(self) -> float:
        """Relative error of `cured(mold(1.0))`, which must be zero.

        Computed rather than asserted so it can be reported: the naive
        `1 + s` compensation leaves `s²` here — 0.09 mm on a 100 mm part at
        3% — and this is the number that catches it.
        """
        return abs(self.cured_dimension(self.mold_dimension(1.0)) - 1.0)

    def __str__(self) -> str:
        return (
            f"shrinkage {100 * self.linear:.3f}% linear "
            f"({100 * self.volumetric:.3f}% volumetric)\n"
            f"  cut the mold at x{self.factor:.6f}  "
            f"(100 mm nominal -> {self.mold_dimension(100.0):.4f} mm mold)\n"
            f"  round-trip error {self.round_trip_error:.2e}"
        )


def compensation(shrinkage: float, kind: str) -> ShrinkageCompensation:
    """Scale factor for a mold, from a quoted shrinkage figure.

    `kind` must be `"linear"` or `"volumetric"` — there is no default,
    because the two differ by roughly three and guessing wrong produces a
    mold that is wrong by that factor and looks fine.

    The factor is `1/(1 - s_linear)`, not `1 + s_linear`. The two agree to
    first order; the difference is `s²`, which is small but sits inside a
    mold register's fit tolerance and costs nothing to get right.
    """
    linear = _linear_shrinkage(shrinkage, kind)
    return ShrinkageCompensation(
        linear=linear,
        volumetric=volumetric_from_linear(linear),
        factor=1.0 / (1.0 - linear),
    )


def part_centre(part, samples: int = 48, refine: int = 80) -> np.ndarray:
    """The part's centre, refined off the sampled bounds by bisection.

    **The grid estimate alone is not good enough, measured.** `tight_bounds`
    samples the field on a grid, so its bounds — and the centre from them —
    carry roughly a cell of quantisation. `compensate` and `cure` estimate
    the centre from *different* geometry (nominal and enlarged), and two
    quantised estimates that disagree by `e` scale about different points,
    which does not compose back to the identity: the round trip picks up
    about `(k-1)*e`. At 1% shrinkage that measured **+2.6e-3 mm** on a 20 mm
    box, while a bounds-based check of the same round trip reported exactly
    zero — the sampled check could not see its own error.

    Bisecting the zero level set along each axis takes the centre to ~1e-9
    and the round-trip residual with it.

    For a non-convex part this is the extent along axes through the centre
    rather than the true bounding box, which is what the centring needs and
    is not a general-purpose bounds routine.
    """
    from ..sim.tetmesh import tight_bounds

    low, high = tight_bounds(part, samples=samples)
    low = np.asarray(low, dtype=float)
    high = np.asarray(high, dtype=float)
    centre = 0.5 * (low + high)
    span = float(np.max(high - low))

    refined = np.empty((3, 2), dtype=float)
    for axis in range(3):
        for side, direction in enumerate((-1.0, 1.0)):
            inner = centre.copy()
            outer = centre.copy()
            outer[axis] += direction * (span + 1.0)
            # `inner` is inside the solid and `outer` outside it; if the
            # centre is not inside (an annulus, say) fall back to the
            # sampled bound rather than bisecting a bracket that has no root
            if float(part(inner.reshape(1, 3))[0]) >= 0.0:
                refined[axis, side] = low[axis] if direction < 0 else high[axis]
                continue
            for _ in range(refine):
                mid = 0.5 * (inner + outer)
                if float(part(mid.reshape(1, 3))[0]) < 0.0:
                    inner = mid
                else:
                    outer = mid
            refined[axis, side] = 0.5 * (inner[axis] + outer[axis])

    return 0.5 * (refined[:, 0] + refined[:, 1])


def _centre(part, samples: int = 48):
    return part_centre(part, samples=samples)


def compensate(part, shrinkage: float, kind: str, about=None):
    """Enlarge a part so that, after curing, it lands on the drawn geometry.

    This is what the mold should be cut from — pass the result to
    `two_part_mold`, not the nominal part.

    **Scaled about the part's own centre, not the origin.** Scaling a field
    about the origin translates anything not centred there: a chamber drawn
    at `center=(0, 0, 35)` and scaled 1.01 lands at 35.35, having grown *and*
    moved relative to the parting plane and the registration pins. Pass
    `about` to override.
    """
    factor = compensation(shrinkage, kind).factor
    origin = np.asarray(_centre(part) if about is None else about, dtype=float)
    if about is not None:
        # Compute the affine translation in float64 before field transforms
        # cast their constants to float32. The nested inverse (p-a)/g+a loses
        # small geometry through large intermediates when a is far away.
        # (p-a*(1-g))/g works at the transformed part's world coordinates.
        # It still has ordinary float32 world-coordinate resolution limits.
        return translate(scale(part, factor), origin * (1.0 - factor))
    return translate(scale(translate(part, -origin), factor), origin)


def cure(part, shrinkage: float, kind: str, about=None):
    """Shrink a part as curing would, for checking compensation closes.

    The inverse of `compensate`, and its reason for existing: `cure` after
    `compensate` must return the original geometry, which is an exact
    invariance rather than an approximation and so catches a compensation
    form that is merely nearly right.
    """
    linear = _linear_shrinkage(shrinkage, kind)
    origin = np.asarray(_centre(part) if about is None else about, dtype=float)
    if about is not None:
        return translate(scale(part, 1.0 - linear), origin * linear)
    return translate(scale(translate(part, -origin), 1.0 - linear), origin)
