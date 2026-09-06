"""Scoring a pressurised shell against Lame, the way that survives an audit.

Every pressure accuracy figure in this project was produced by the same
recipe: select a node set with a radius band, average `|p| - |p_rest|` over
it, divide by the closed form at one nominal radius. Sessions 111 and 112
found three separate defects in that recipe, two of which changed the answer:

  - The boundary condition was not the one Lame describes (a box clamping one
    side of the sphere), producing a 35-68x pole-to-pole spread whose *mean*
    landed near 1.0 and read as agreement. Fixed by anchoring the whole outer
    surface -- `Selector("sphere", {..., "outside": True})`.
  - A radius band is not a surface. It contains interior nodes, and `u(r)` is
    not flat across it -- in the anchored-outer case `u(b)` is exactly zero.
    Averaging the band mixes true displacements differing by 23% and biases
    the mean down, and the result is then scored against `u(a)`, one
    particular value out of that range.

`score_shell` fixes the second by comparing each node against the closed form
at **its own** rest radius. `band_mean_ratio` reproduces the old recipe, kept
so the bias between them stays measurable rather than asserted.

**The self-check that matters**: feed either function the exact analytic
field. `score_shell` returns 1.0 to machine precision; `band_mean_ratio` does
not, and by how much it misses is the bias in every previously recorded
figure. That comparison needs no solver, so it cannot inherit a solver's
errors.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

#: Below this fraction of the peak expected displacement, a per-node ratio is
#: not well posed and the node is dropped.
#:
#: Per-node scoring divides by the expected displacement at that node, and in
#: the anchored-outer case the expectation goes to **exactly zero** at the
#: outer surface. Nodes near it divide a small measured number by a smaller
#: expected one and produce enormous ratios that are noise, not accuracy. The
#: band-mean recipe hid this by never dividing per node; it is a real
#: constraint on the fix, not a defect introduced by it.
MIN_EXPECTED_FRACTION = 0.05

#: Fraction of nodes that may be dropped by the rule above before the score is
#: reporting on a subset too small to stand for the surface.
MAX_DROPPED_FRACTION = 0.5

#: Per-node scatter, as a fraction of the mean, below which a `ShellScore`
#: mean is worth quoting.
#:
#: Set well below 1.0 on purpose. Tier 1 on the pressurised shell reads
#: sd/mean **1.11** over all selected nodes and **0.95** over the material
#: band, and those are not two results — the 108 nodes in the band are
#: essentially the 102 nodes of the top valence band, because radius and
#: valence are collinear on this mesh at **r = +0.953**. A bar at 1.0 would
#: pass one and fail the other while both describe a distribution whose
#: scatter is about the size of its own centre.
USABLE_SCATTER = 0.5


@dataclass(frozen=True)
class ShellScore:
    """How a solve compares to the thick-wall closed form, per node."""

    ratio: float               #: mean over nodes of u_measured / u_exact(r_i)
    ratio_sd: float            #: scatter of that per-node ratio
    band_mean_ratio: float     #: the old recipe: mean(u_rad) / u_exact(a)
    non_radial_fraction: float  #: rms non-radial motion over |mean radial|
    n_scored: int
    n_dropped: int             #: too near the anchored surface, or outside the
                               #: material band, to be scored per node

    @property
    def usable(self) -> bool:
        """Whether the mean stands for anything.

        A scatter comparable to the mean is not a measurement with error bars,
        it is a distribution with no useful centre — the same failure the
        clamped shell's 35x pole-to-pole spread showed by averaging.

        The bar is `USABLE_SCATTER`, deliberately well below 1.0. A threshold
        at 1.0 would call sd/mean 0.95 usable and 1.03 not, which is a
        distinction this data cannot support: those are the same measurement
        under two node selections that differ by a collinear variable.
        """
        return bool(self.ratio and abs(self.ratio_sd / self.ratio)
                    < USABLE_SCATTER)

    @property
    def band_bias(self) -> float:
        """How far the old recipe sits from the per-node one, as a factor."""
        return self.band_mean_ratio / self.ratio if self.ratio else float("nan")


def _lame_constants(E: float, nu: float) -> Tuple[float, float]:
    return E / (3.0 * (1.0 - 2.0 * nu)), E / (2.0 * (1.0 + nu))


def shell_displacement(
    r_mm,
    pressure_pa: float,
    inner_mm: float,
    outer_mm: float,
    E: float,
    nu: float,
    outer_fixed: bool = True,
):
    """Exact radial displacement u(r) of a pressurised thick-wall sphere, mm.

    `outer_fixed=True` anchors the outer surface, which is the spherically
    symmetric problem and the only one Lame describes when the part is held.
    `outer_fixed=False` is the traction-free outer surface, whose `u(b)` is
    the growth the earlier benchmarks quoted.

    Both are exact solutions of the same equations; they differ only in the
    boundary condition, and mixing them up is worth more error than any
    solver setting in this project.
    """
    K, G = _lame_constants(E, nu)
    a, b = inner_mm * 1e-3, outer_mm * 1e-3
    r = np.asarray(r_mm, dtype=float) * 1e-3
    if outer_fixed:
        A = -pressure_pa / (3.0 * K + 4.0 * G * b ** 3 / a ** 3)
        return (A * (r - b ** 3 / r ** 2)) * 1000.0
    B = pressure_pa / (4.0 * G * (1.0 / a ** 3 - 1.0 / b ** 3))
    A = 4.0 * G * B / (3.0 * K * b ** 3)
    return (A * r + B / r ** 2) * 1000.0


def band_mean_ratio(
    rest: np.ndarray,
    positions: np.ndarray,
    mask: np.ndarray,
    pressure_pa: float,
    inner_mm: float,
    outer_mm: float,
    E: float,
    nu: float,
    at_mm: Optional[float] = None,
    outer_fixed: bool = True,
) -> float:
    """The old recipe, kept so its bias stays measurable.

    Mean radial displacement over the node band, divided by the closed form at
    a single radius. Applied to the exact analytic field this does **not**
    return 1.0 — see `score_shell`.
    """
    ri = rest[mask]
    rhat = ri / np.linalg.norm(ri, axis=1, keepdims=True)
    u_rad = np.einsum("ij,ij->i", (positions - rest)[mask], rhat)
    at = inner_mm if at_mm is None else at_mm
    expected = shell_displacement(
        at, pressure_pa, inner_mm, outer_mm, E, nu, outer_fixed)
    return float(u_rad.mean() / expected)


def score_shell(
    rest: np.ndarray,
    positions: np.ndarray,
    mask: np.ndarray,
    pressure_pa: float,
    inner_mm: float,
    outer_mm: float,
    E: float,
    nu: float,
    outer_fixed: bool = True,
) -> ShellScore:
    """Score a solve against the closed form at each node's own rest radius.

    The node set is still selected however the caller likes — the point is
    that it no longer has to be a surface, because each node is compared with
    the exact answer *there* rather than with one value borrowed from the
    cavity wall.

    Nodes whose expected displacement is below `MIN_EXPECTED_FRACTION` of the
    peak are dropped, and a warning is raised if that takes more than
    `MAX_DROPPED_FRACTION` of them, because a score over the remainder is no
    longer speaking for the region the caller selected.
    """
    ri = rest[mask]
    radii = np.linalg.norm(ri, axis=1)
    rhat = ri / radii[:, None]
    u = (positions - rest)[mask]
    u_rad = np.einsum("ij,ij->i", u, rhat)
    u_non = np.linalg.norm(u - u_rad[:, None] * rhat, axis=1)

    # The closed form describes the material, and a faceted mesh puts nodes
    # outside it: on this shell 36 of 398 "cavity" nodes sit at a mean radius
    # of 12.288 mm, 1.7 mm inside a nominal 14 mm cavity where there is no
    # material at all. Evaluating u(r) there is extrapolation, and it does not
    # fail loudly -- it returns a larger expected displacement and quietly
    # deflates those nodes' ratios.
    in_body = (radii >= inner_mm) & (radii <= outer_mm)
    n_outside = int((~in_body).sum())
    if n_outside:
        warnings.warn(
            f"{n_outside} of {len(radii)} selected nodes ({n_outside/len(radii):.0%}) "
            f"lie outside the shell's own material band [{inner_mm}, {outer_mm}] "
            "mm, where the closed form is an extrapolation rather than a "
            "solution. They are excluded from the score. This is normal for a "
            "faceted mesh whose surface nodes straddle the nominal radius, and "
            "it is why a band selector cannot be scored per node without it.",
            RuntimeWarning,
            stacklevel=2,
        )

    expected = shell_displacement(
        radii, pressure_pa, inner_mm, outer_mm, E, nu, outer_fixed)
    # Reference the peak over the whole shell, not over the selection. Scaling
    # to the selection's own maximum would let a sliver hard against the
    # anchored surface pass the test by being uniformly negligible.
    peak = np.abs(shell_displacement(
        np.linspace(inner_mm, outer_mm, 256), pressure_pa, inner_mm, outer_mm,
        E, nu, outer_fixed)).max()
    keep = (np.abs(expected) >= MIN_EXPECTED_FRACTION * peak) & in_body
    n_dropped = int((~keep).sum())
    if n_dropped > MAX_DROPPED_FRACTION * len(radii):
        warnings.warn(
            f"{n_dropped} of {len(radii)} nodes ({n_dropped/len(radii):.0%}) sit "
            "where the closed form predicts almost no displacement, so their "
            "per-node ratio is not well posed and they were dropped. The "
            "score now speaks for a minority of the selected region. This "
            "usually means the selection reaches the anchored surface, where "
            "the exact displacement is zero — select nearer the loaded "
            "surface, or score a region the closed form actually resolves.",
            RuntimeWarning,
            stacklevel=2,
        )

    ratios = u_rad[keep] / expected[keep]
    if ratios.size == 0:
        # Every node sat where the closed form predicts nothing. Report NaN
        # rather than an empty mean: there is no answer here, and a 0.0 would
        # read as "the solver did not move" instead of "nothing was measured".
        return ShellScore(float("nan"), float("nan"),
                          band_mean_ratio(rest, positions, mask, pressure_pa,
                                          inner_mm, outer_mm, E, nu,
                                          outer_fixed=outer_fixed),
                          float("nan"), 0, n_dropped)
    denom = abs(u_rad.mean()) or float("nan")
    return ShellScore(
        ratio=float(ratios.mean()),
        ratio_sd=float(ratios.std()),
        band_mean_ratio=band_mean_ratio(
            rest, positions, mask, pressure_pa, inner_mm, outer_mm, E, nu,
            outer_fixed=outer_fixed),
        non_radial_fraction=float(np.sqrt((u_non ** 2).mean()) / denom),
        n_scored=int(keep.sum()),
        n_dropped=n_dropped,
    )
