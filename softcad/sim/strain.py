"""Where the part is most strained, and whether that number is the part's or the mesh's.

Silicone actuators do not fail where the displacement is largest. They fail
at membrane folds and re-entrant corners, where the strain concentrates into
a region far smaller than the part — so "how far did the tip move" says
nothing about whether the thing survives, and peak strain is the number a
fatigue life is read off.

**Engineering strain, not Green-Lagrange, and the difference is not small.**
A datasheet quotes elongation at break as a percentage — Ecoflex 00-30 at
900%, Dragon Skin 30 at 364% — and those are engineering figures, `L/L0 - 1`.
The Green-Lagrange measure that finite-strain formulations carry internally
is `(L^2 - 1)/2`, which at 100% strain reads **1.5 against 1.0**: a 50%
overstatement, at exactly the strains these parts run at, in a number that
gets compared against a datasheet. Reporting the wrong one would fail parts
that are fine and would look entirely plausible doing it.

**Max principal, so tension.** Silicone tears in tension; compression is not
what ends it. `per_element` is therefore the largest principal engineering
strain, which goes negative only where an element is in compression on every
axis.

**The trap this module is mostly about: a peak is a single-element extremum.**
It is the noisiest statistic available — one badly-shaped tetrahedron sets it,
and refining the mesh does not fix a peak sitting on a geometric singularity,
it *increases* it. Linear elasticity says a re-entrant corner has unbounded
stress, so the computed peak there is a function of element size and nothing
else. A peak that keeps climbing as you refine is not converging on the
answer; it is reporting the mesh.

So `concentration_factor` (peak over 95th percentile) says how much of the
peak is carried by how little of the part, and `localised` flags the case
where the answer rests on a handful of elements.

**That is necessary and it is not sufficient, which was measured the hard
way.** The expectation going in was that a peak fails to converge *because*
it is a single-element extremum, and that the p95 — resting on hundreds of
elements — would behave. On a plain cantilever refined 6/8/10/12 neither
converges, and the p95 is the worse of the two (9.7% against 6.8%), turning
around at the same refinement. Both statistics move because the underlying
field does, not because the peak is noisy: Tier 1 stair-steps its boundary,
so refining changes the part's shape and not merely its discretisation.

`magnitude_trustworthy` therefore requires a second resolution and refuses
without one. To see whether a peak converges at all, run
`convergence.convergence_study` over it — and read its `order` sceptically,
because a sequence that reverses reports a flattering fourth-order fit while
doing the opposite of settling.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

#: Peak-over-p95 above which the peak rests on too little of the part to be
#: read as a material result. Not a statement that the concentration is
#: unreal — a genuine fold does concentrate strain — but that at this ratio
#: the number is set by a few elements, so it moves with the mesh and needs
#: a convergence check before it is quoted.
MAX_CONCENTRATION_RATIO = 3.0

#: Relative change in the peak between two mesh resolutions, above which the
#: magnitude is the mesh's and not the part's.
#:
#: Set from what a fatigue number needs rather than from what this solver can
#: deliver: crack-growth life goes as a high power of strain amplitude, so a
#: few percent of strain error is already a large error in cycles.
#:
#: **Tier 1 does not meet it, measured.** A cantilever peak refined 6/8/10/12
#: gave 0.00775, 0.01047, 0.01226, 0.01148 — changes of 26%, 15%, 6.8%, and
#: the value *turned around* between 10 and 12. `convergence_study` reported
#: `converged=False` with an apparent order of 4.53, which is itself the
#: tell: a linear-tet displacement solve cannot converge at fourth order, so
#: that flattering number is the sequence reversing rather than settling.
#:
#: **And a more robust statistic does not rescue it.** The p95 rests on
#: hundreds of elements rather than one, so it should be the better-behaved
#: number; measured on the same four meshes it is *worse* — 0.00504, 0.00630,
#: 0.00771, 0.00703, a 9.7% final change against the peak's 6.8% — and it
#: turns around at the same refinement.
#:
#: Two statistics with completely different sensitivity to single elements,
#: failing together and reversing at the same place, is not a peak-noise
#: problem. It is the whole strain field moving: Tier 1 stair-steps its
#: boundary, so refining changes the part's *shape* as well as its
#: discretisation, and the surface where bending strain is largest is
#: exactly where that bites.
#:
#: What survives from Tier 1 is therefore the *location* of the peak and its
#: *scaling* with load (flat to 1.7% over an 8x force range), not its
#: magnitude — from either statistic.
PEAK_CONVERGENCE_CHANGE = 0.05


def deformation_gradients(vertices: np.ndarray, tets: np.ndarray,
                          positions: np.ndarray) -> np.ndarray:
    """Per-element deformation gradient `F`, shape (n_tets, 3, 3).

    A linear tetrahedron has a constant `F`: the map from rest edge vectors
    to deformed ones. Built the same way Tier 2 builds it for its energy
    (`ds @ dm_inv`), so strain reported here is the strain the solver
    actually minimised rather than a second, subtly different definition.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    positions = np.asarray(positions, dtype=np.float64)
    tets = np.asarray(tets)
    if positions.shape != vertices.shape:
        raise ValueError(
            f"positions {positions.shape} must match vertices {vertices.shape}"
        )

    dm = np.stack([vertices[tets[:, i]] - vertices[tets[:, 0]] for i in (1, 2, 3)], axis=-1)
    ds = np.stack([positions[tets[:, i]] - positions[tets[:, 0]] for i in (1, 2, 3)], axis=-1)
    return ds @ np.linalg.inv(dm)


def principal_stretches(F: np.ndarray) -> np.ndarray:
    """Principal stretches per element, ascending, shape (n, 3).

    From the eigenvalues of the right Cauchy-Green tensor `C = F^T F`, whose
    eigenvalues are the squared stretches. Going through `C` rather than
    through `F` directly is what makes this **invariant to rigid rotation**:
    `C` discards the rotation entirely, so a part that swings without
    deforming reports zero strain (measured at 4e-16 for a 40deg rotation).

    The small-strain tensor `(grad u + grad u^T)/2` does not have that
    property, and the way it fails is worse than it first looks. On a *pure*
    rotation it reports `cos(theta) - 1` as spurious **compression** —
    -13.4% at 30deg, -50% at 60deg — while its max principal value stays at
    zero, so a tension-only peak looks clean and the error hides completely.
    Combine the rotation with real stretch, which is what an actuator
    actually does, and it surfaces as **under-reporting**:

        rotation      true peak    small-strain    error
          0 deg         0.500         0.500         0.0%
         15 deg         0.500         0.461        -7.9%
         30 deg         0.500         0.345       -31.0%
         40 deg         0.500         0.229       -54.2%

    Under-reporting is the dangerous direction: it declares a part safe that
    is not, and a curling finger rotates far past 40deg.
    """
    C = np.einsum("nji,njk->nik", F, F)
    eigenvalues = np.linalg.eigvalsh(C)          # ascending, symmetric
    return np.sqrt(np.maximum(eigenvalues, 0.0))


@dataclass
class StrainReport:
    #: Largest principal engineering strain per element, `lambda_max - 1`.
    per_element: np.ndarray
    #: Element centroids in the *rest* configuration — where on the part the
    #: strain is, which is what a design change has to act on.
    centroids: np.ndarray
    peak: float
    peak_element: int
    #: Rest-configuration centroid of the peak element.
    location: np.ndarray
    mean: float
    p95: float
    #: Peak from the same part solved at a *different* mesh resolution, or
    #: nan if none was supplied. Without it the magnitude cannot be
    #: certified, on the same reasoning as `SweepResult.noise_floor`.
    alternate_peak: float = float("nan")

    @property
    def peak_change(self) -> float:
        """Relative movement of the peak between the two resolutions.

        `nan` when no second resolution was given, which is the honest
        answer rather than an implied zero.
        """
        if not np.isfinite(self.alternate_peak):
            return float("nan")
        return abs(self.alternate_peak - self.peak) / max(abs(self.peak), 1e-30)

    @property
    def magnitude_trustworthy(self) -> bool:
        """Whether the peak *value* may be quoted, as opposed to its location.

        Requires a second resolution, a peak that barely moved between them,
        and a concentration low enough that the answer is not resting on a
        handful of elements. False without a second resolution: an unchecked
        peak is not a converged one.

        Tier 1 does not pass this on a plain cantilever (6.8% change at the
        finest pair measured). That is the honest state of the tier, not a
        threshold set too tight — see `PEAK_CONVERGENCE_CHANGE`.
        """
        change = self.peak_change
        if not np.isfinite(change):
            return False
        return bool(change < PEAK_CONVERGENCE_CHANGE and not self.localised)

    @property
    def concentration_factor(self) -> float:
        """Peak over 95th percentile.

        A uniform field gives 1.0. A genuine fold gives more. What it
        measures is how much of the peak rests on how little of the part —
        the higher it is, the fewer elements are carrying the answer and the
        more the answer moves when the mesh does.
        """
        denominator = abs(self.p95)
        if denominator < 1e-12:
            return float("inf") if abs(self.peak) > 1e-12 else 1.0
        return abs(self.peak) / denominator

    @property
    def localised(self) -> bool:
        """Whether the peak rests on too few elements to quote directly.

        Not "the concentration is fake" — it is usually real. It means the
        magnitude is mesh-dependent and needs `convergence_study` over the
        peak before it goes into a fatigue calculation.
        """
        return self.concentration_factor > MAX_CONCENTRATION_RATIO

    def margin_to(self, elongation_at_break: float) -> float:
        """Fraction of the material's break strain still unused.

        `elongation_at_break` is the datasheet figure as a *fraction* (9.0
        for Ecoflex 00-30's 900%, not 900). Returns 1.0 for an unloaded part
        and 0.0 at the break strain; negative means the peak is past it.

        This compares engineering strain against an engineering datasheet
        number, which is the only reason the two are comparable at all.
        """
        if elongation_at_break <= 0:
            raise ValueError("elongation_at_break must be positive, as a fraction")
        return 1.0 - self.peak / elongation_at_break

    def fraction_above(self, threshold: float) -> float:
        """Fraction of elements past a strain threshold.

        The companion to `peak`: one element over the limit is a meshing
        question, ten percent of the part over it is a design failure, and
        the peak alone cannot tell those apart.
        """
        return float(np.mean(self.per_element > threshold))

    def __str__(self) -> str:
        x, y, z = self.location
        change = self.peak_change
        moved = f"{change:.3f}" if np.isfinite(change) else "unmeasured"
        return (
            f"peak strain {self.peak:.4f} ({100 * self.peak:.1f}%) "
            f"at ({x:.2f}, {y:.2f}, {z:.2f})\n"
            f"  mean {self.mean:.4f}  p95 {self.p95:.4f}  "
            f"concentration {self.concentration_factor:.2f}\n"
            f"  localised={self.localised}  peak_change={moved}  "
            f"magnitude_trustworthy={self.magnitude_trustworthy}"
        )


def strain_report(vertices: np.ndarray, tets: np.ndarray,
                  positions: np.ndarray,
                  alternate_peak: Optional[float] = None) -> StrainReport:
    """Peak strain and where it is, from a solved configuration.

    Takes the rest mesh and the deformed positions, so it works on either
    tier: `XPBDSolver`'s result and `Tier2Result` both carry `positions` on
    the same vertex set. That is deliberate — the two solvers fail
    differently, so a peak that both agree on is worth more than either.

    `alternate_peak` is the peak from the same part meshed at a *different*
    resolution. Pass it, or `magnitude_trustworthy` is False: peak strain is
    a single-element extremum sitting wherever the geometry is sharpest, and
    it is the statistic least entitled to be believed on one mesh. The
    location and the load-scaling hold up without it; the magnitude does not.
    """
    F = deformation_gradients(vertices, tets, positions)
    stretches = principal_stretches(F)
    per_element = stretches[:, -1] - 1.0          # max principal, engineering

    vertices = np.asarray(vertices, dtype=np.float64)
    centroids = vertices[np.asarray(tets)].mean(axis=1)

    peak_element = int(np.argmax(per_element))
    return StrainReport(
        per_element=per_element,
        centroids=centroids,
        peak=float(per_element[peak_element]),
        peak_element=peak_element,
        location=centroids[peak_element].copy(),
        mean=float(np.mean(per_element)),
        p95=float(np.percentile(per_element, 95)),
        alternate_peak=(float("nan") if alternate_peak is None
                        else float(alternate_peak)),
    )
