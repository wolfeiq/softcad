"""Minimum wall thickness — and why it can only ever be a lower bound.

A PneuNet's chamber wall is 1.5 mm and its performance depends on staying
that thin, while casting it depends on the silicone actually filling a
1.5 mm gap. So "what is the thinnest wall in this part" is the question that
decides whether the design can be made at all.

**Method.** For a signed distance field the distance to the surface is
`|phi|`, so a point's local half-thickness is its distance to the nearest
surface, and the full thickness of a feature is `2 * phi` at the *ridge* of
the distance field inside it — the medial axis. Sample a grid, keep interior
points that are local maxima of the distance, and the smallest such value
doubled is the thinnest wall found.

**The local maximum must be over all 26 neighbours, not the 6 axis ones.**
This is not a refinement, it is the difference between working and not.
Every convex edge has a bisector plane on which the distance is maximal
*along one axis* while still rising toward the part's interior, so an
axis-only test reports the near-zero distances beside every edge. Measured
on a 20 mm cube: the 26-neighbour test gives **19.62**, the 6-neighbour test
gives **0.571**.

**What this cannot do, measured.** It reports the thinnest wall it *found*.
It cannot prove nothing thinner exists, because a feature thinner than the
sampling simply is not there:

    0.25 mm fin on a 12 mm block, grid spacing 0.86 mm  ->  reports 11.7 mm

The part is declared 47x thicker than it is, and the number is smooth and
plausible. Worse, that answer was *stable across two refinements* (11.660
then 11.746, agreeing to 0.7%) before collapsing to 0.082 at the next — so
stability under refinement does not establish correctness here either.

**Why the bar is two grid spacings and not the measured best case.** A fin
centred exactly on a grid plane is detected down to a startlingly consistent
**0.2963** of the spacing — identical to four decimals across five
resolutions, which looks like a usable constant. It is not: that number is
an artifact of the feature straddling the sample planes. The same fin moved
0.37 mm off-grid, or tilted 23 degrees, gives ratios scattered from 0.0084
to 0.2448, and some of those "detections" are the wedge where the fin meets
the block rather than the fin. Real geometry is not grid-aligned, so
`MIN_RESOLVABLE_SPACINGS` is set at 2.0 — conservative against a best case
of 0.30 precisely because alignment cannot be assumed.

So `certifies(process_minimum)` refuses unless the process minimum is itself
comfortably resolvable. A check that cannot see a feature at the limit it is
checking against has not performed the check.

**The check is asymmetric, and this is not fixable at any resolution.** A
failure is conclusive — a thin wall that was found is there. A pass is
conditional, because a violation *below* the resolution floor is invisible
and its absence looks identical to a thick part. Measured: the 12 mm block
with a 0.25 mm fin, sampled at 0.86 mm spacing, returns `certifies(2.0) ==
True` against a 2 mm process minimum while the 0.25 mm fin exists. The
process minimum clears the resolvable floor, so the guard above does not
fire; the violating feature is simply eight times finer than anything the
grid can represent.

Refining helps and never closes it: to prove no wall thinner than `P` exists
you would have to resolve features of every size below `P`. `explain()`
therefore always states the blind spot on a pass, and a pass should be read
as "nothing thinner was found, down to this floor" rather than as a
clearance.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Optional, Tuple

import numpy as np

#: A wall must be at least this many grid spacings thick before the sampling
#: can be relied on to see it. Conservative: a grid-aligned fin is detected
#: at 0.30 spacings, but that constant is an alignment artifact and off-grid
#: features scatter well below it. See the module docstring.
MIN_RESOLVABLE_SPACINGS = 2.0


@dataclass
class MinWallReport:
    """The thinnest wall *found*, which is not the same as the thinnest one."""
    #: Thinnest wall found, in mm, or nan if no interior ridge was sampled.
    min_wall: float
    #: Grid spacing the part was sampled at, in mm.
    spacing: float
    #: Rest-configuration location of the thinnest point found.
    location: np.ndarray
    #: Number of medial-ridge samples the minimum was drawn from.
    ridge_samples: int
    resolution: int

    @property
    def resolvable_below(self) -> float:
        """Thinnest wall this sampling can be trusted to notice at all.

        A feature below this may be absent from the result entirely, and its
        absence looks exactly like a thick part.
        """
        return MIN_RESOLVABLE_SPACINGS * self.spacing

    @property
    def measurable(self) -> bool:
        """Whether the reported minimum is itself above the resolution floor.

        A `min_wall` below `resolvable_below` is a number the sampling was
        not entitled to produce, and it is biased low as well — measured at
        0.082 mm for a true 0.25 mm fin.
        """
        return bool(np.isfinite(self.min_wall)
                    and self.min_wall >= self.resolvable_below)

    def certifies(self, process_minimum: float) -> bool:
        """Whether this part clears a process's minimum wall.

        Two conditions, and the second is the one that is easy to forget:
        the thinnest wall found must clear the process minimum, **and** the
        process minimum must itself be resolvable at this sampling. A check
        that cannot see a feature at the limit it is checking against has
        not performed the check — it has only confirmed that it found
        nothing, which a coarse grid does very reliably.

        **A False here is conclusive; a True is not.** A violation finer
        than `resolvable_below` is invisible, and its absence is
        indistinguishable from a thick part — measured, a 0.25 mm fin on a
        12 mm block returns True against a 2 mm minimum at 0.86 mm spacing.
        No resolution closes that gap, because proving no wall thinner than
        `P` exists would require resolving every size below `P`. Read a True
        as "nothing thinner was found, down to `resolvable_below`".
        """
        if process_minimum <= 0:
            raise ValueError("process_minimum must be positive, in mm")
        if not np.isfinite(self.min_wall):
            return False
        if process_minimum < self.resolvable_below:
            return False
        return self.min_wall >= process_minimum

    def explain(self, process_minimum: float) -> str:
        if not np.isfinite(self.min_wall):
            return ("no interior medial samples: the part is thinner than the "
                    f"{self.spacing:.3f} mm sampling everywhere, or empty")
        if process_minimum < self.resolvable_below:
            return (
                f"inconclusive: a {process_minimum:.3f} mm wall is below what a "
                f"{self.spacing:.3f} mm grid can be relied on to see "
                f"({self.resolvable_below:.3f} mm). Found {self.min_wall:.3f} mm, "
                "but a thinner feature would be invisible rather than reported. "
                "Raise the resolution."
            )
        if self.min_wall < process_minimum:
            x, y, z = self.location
            return (
                f"too thin: {self.min_wall:.3f} mm at ({x:.2f}, {y:.2f}, {z:.2f}), "
                f"against a {process_minimum:.3f} mm process minimum"
            )
        return (
            f"nothing thinner found: {self.min_wall:.3f} mm against a "
            f"{process_minimum:.3f} mm minimum. NOT a clearance — a feature "
            f"below {self.resolvable_below:.3f} mm would be invisible here "
            "rather than reported, so this is absence of evidence. Refine to "
            "narrow the blind spot; it never closes."
        )

    def __str__(self) -> str:
        if not np.isfinite(self.min_wall):
            return f"no wall found at {self.spacing:.3f} mm sampling"
        x, y, z = self.location
        return (
            f"thinnest wall found {self.min_wall:.3f} mm at "
            f"({x:.2f}, {y:.2f}, {z:.2f})\n"
            f"  sampled at {self.resolution}^3, spacing {self.spacing:.3f} mm, "
            f"{self.ridge_samples} ridge points\n"
            f"  blind below {self.resolvable_below:.3f} mm  "
            f"(measurable={self.measurable})"
        )


def minimum_wall(part, bounds: Optional[Tuple] = None,
                 resolution: int = 64) -> MinWallReport:
    """Thinnest wall found in `part`, by medial-axis sampling of the SDF.

    Returns the thinnest wall **found**, which is a lower bound on the part's
    thinness only in the sense that anything thinner was invisible. Read
    `certifies` rather than `min_wall` when the question is whether a part
    can be made.

    `resolution` is per axis, so cost is cubic — and the resolution is what
    sets whether a thin feature exists at all as far as this is concerned.
    """
    if resolution < 8:
        raise ValueError("resolution below 8 cannot resolve a medial ridge")

    if bounds is None:
        from ..sim.tetmesh import tight_bounds
        low, high = tight_bounds(part)
        low = np.asarray(low, dtype=float)
        high = np.asarray(high, dtype=float)
        margin = 0.05 * np.max(high - low)
        low, high = low - margin, high + margin
    else:
        low = np.asarray(bounds[0], dtype=float)
        high = np.asarray(bounds[1], dtype=float)

    axes = [np.linspace(low[d], high[d], resolution) for d in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    points = grid.reshape(-1, 3)
    spacing = float(np.max((high - low) / (resolution - 1)))

    # distance into the solid: positive inside, which is -phi for an SDF
    distance = (-np.asarray(part(points), dtype=float)).reshape(
        resolution, resolution, resolution
    )

    # Local maximum over all 26 neighbours. The axis-only test fails on every
    # convex edge — 0.571 against a true 20.0 on a cube — because an edge's
    # bisector is a maximum along one axis while still rising toward the
    # interior. Ties are kept (>=) so a flat ridge, which is what a slab's
    # mid-plane is, survives.
    neighbour_max = np.full_like(distance, -np.inf)
    for offset in product((-1, 0, 1), repeat=3):
        if offset == (0, 0, 0):
            continue
        shifted = np.roll(distance, offset, axis=(0, 1, 2))
        neighbour_max = np.maximum(neighbour_max, shifted)

    ridge = (distance > 0.0) & (distance >= neighbour_max - 1e-9)
    if not ridge.any():
        return MinWallReport(min_wall=float("nan"), spacing=spacing,
                             location=np.full(3, np.nan), ridge_samples=0,
                             resolution=resolution)

    ridge_distance = np.where(ridge, distance, np.inf)
    flat = int(np.argmin(ridge_distance))
    index = np.unravel_index(flat, ridge_distance.shape)

    return MinWallReport(
        min_wall=2.0 * float(distance[index]),
        spacing=spacing,
        location=grid[index].copy(),
        ridge_samples=int(ridge.sum()),
        resolution=resolution,
    )
