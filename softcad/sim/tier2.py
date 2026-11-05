"""Tier 2: the accurate solve.

Where Tier 1 answers "roughly how does this bend" in seconds on a
stair-stepped grid, Tier 2 answers "how much does it actually deflect" on a
conforming tet mesh with the real hyperelastic law the material presets carry
(Yeoh, Mooney-Rivlin, Neo-Hookean). The two tiers exist so that speed work on
one never constrains correctness work on the other.

**Method.** Static equilibrium is found by minimizing total potential energy
`Pi(u) = sum_e V_e * psi(F_e(u)) - f . u` over the free degrees of freedom.
Energy and gradient come from `jax.value_and_grad` of one expression, and
curvature from forward-over-reverse `jax.jvp`, so forces and stiffness are
consistent with the energy by construction and no stiffness matrix is ever
formed or hand-derived. A hand-differentiated residual is the classic place
for a sign or factor slip to hide, and that kind of error converges
confidently to the wrong answer rather than failing outright.

The minimization is SciPy's **Newton-CG**, on the same principle the
architecture applies to meshing: reuse a solver that already handles line
search and curvature. Quasi-Newton is not enough here — a nearly
incompressible solid is stiff and badly conditioned, and L-BFGS-B was still
40x short of the analytic cantilever deflection after 600 iterations where
Newton-CG converges in about 30.

Minimizing energy rather than root-finding a residual also buys robustness:
an energy that increases is unambiguously a worse configuration, so the line
search cannot wander into the inverted-element states that killed the naive
Neo-Hookean formulation in Tier 1.

**Accuracy limit.** These are linear (P1) tetrahedra, which shear-lock in
bending: the tier reaches **0.58 to 0.73** of the closed-form cantilever
deflection where Tier 1 reaches 0.5. Quadratic elements are the fix and are
not implemented, so treat the numbers as good for ranking designs rather than
certifying one.

That is a band across *parts*, not a tolerance on one. The same solver at the
same settings reads 0.6929 on a slender 100mm beam and 0.6213 on a stubby 80mm
one; section aspect moves the answer as much as refinement does. "Roughly
0.75" was the figure here for a long time, and it was the best single number
from one beam rather than the tier's behaviour — see `PART_ACCURACY`.

**Refine the interior, not the surface.** Tightening `quality_ratio` is
monotone (0.475 to 0.619). Raising `surface_resolution` is not: it nearly
doubled the element count and moved the answer *away* from the closed form,
0.6213 to 0.5828.

An earlier version of this docstring blamed the decimated surface's shape.
That was measured and refuted — the meshed volume and second moment both
converge toward the exact box as the surface refines, predicting a 0.6%
change against the 6.6% observed, with the wrong sign to be a cause. Both
solves converged, in 15 iterations each.

The cause is *where the elements go*. A finer surface at a fixed
`target_elements` spends the budget on a boundary skin and leaves the core
coarse, and the core is where a beam's bending energy is; half the mesh volume
ends up in 1.7% of its elements at `surface_resolution=64`. Refilling the
interior at that same surface recovers the accuracy — 28557 elements at
`quality_ratio=1.4` read 0.619. See `volume_concentration` and
`SURFACE_REFINEMENT_PAIR`.

**Incompressibility.** Silicones run at `nu ~ 0.499`, which makes the bulk
modulus thousands of times the shear modulus and the energy badly scaled.
Rather than pretend otherwise, `solve_static` takes `poisson_override` and
defaults it to 0.45: nearly all of the compressibility error, and the
deflection of a bending part is governed by shear anyway.

**0.45 is the right default, and the reason is accuracy.** Against the
analytic cantilever, same mesh, only `poisson_override` changed:

    mesh              nu = 0.45      nu = 0.499
    6521 elements     0.6929         0.2554
    21688 elements    0.7250         0.2970

A **2.4-2.7x** loss at the true value, closely matching Tier 1's 0.50 against
0.19 — the same volumetric locking, since these are linear tets too. Both
refine toward the closed form from below, as the accuracy limit above
describes.

**Its cost in iterations is part-dependent, and no generalisation survives
two parts.** On that cantilever 0.499 is the more expensive: 30 and 34
iterations against 20 and 22, at four times the wall clock. On a 3790-element
block under a load sweep the ordering reverses — 0.45 ran 1500 (capped), 22
and 93 while 0.499 ran a monotone 21, 54, 108, and the 0.45 arm was erratic
*between runs*, reading 93 once and 1500 capped on an identical earlier one.

So "0.499 simply costs iterations" was too strong, and so was the "it costs
fewer" that briefly replaced it here: one part supports each. What holds
across both is the accuracy table, which is why the default is 0.45 and why
changing it would need a reason better than solver behaviour on one part.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from . import diagnostics
from .diagnostics import (
    ELEMENT_OVERSHOOT,
    MESH_GRADING,
    QUALITY_RATIO_ENVELOPE,
    SLOW_SOLVE,
)
from .boundary import (
    AppliedLoad,
    AppliedPressure,
    FixedSupport,
    Gravity,
    warn_if_cavity_is_unbalanced,
)
from .tetmesh import (
    MIN_TET_QUALITY,
    TetMesh,
    surface_faces,
    tet_quality,
    tet_volumes,
    triangle_quality,
)
from .xpbd import DEFAULT_POISSON, MM_TO_M

# jax defaults to float32; a static energy minimization needs the extra
# precision to resolve a gradient that vanishes at the solution
jax.config.update("jax_enable_x64", True)

# DEFAULT_POISSON is imported from xpbd rather than redefined here, so the
# two tiers cannot silently disagree about the regime they solve in.
# See `xpbd.DEFAULT_POISSON` for the measurements behind the value.


@dataclass
class Tier2Result:
    positions: np.ndarray       # (n_nodes, 3) deformed, in mm
    displacement: np.ndarray    # (n_nodes, 3) in mm
    max_displacement: float
    energy: float               # final total potential, J
    gradient_norm: float        # residual force norm, N
    iterations: int
    converged: bool
    #: The law this was solved with, RESOLVED -- never the literal "auto" the
    #: caller may have passed, because `solve_static` resolves its own `model`
    #: before constructing this. Every revision of this module has done so --
    #: as an inline rebinding before `_assemble` was extracted, as
    #: `model = built.model` since. An earlier draft of this comment claimed
    #: the resolution was a bug being fixed here, and a mutation proof showed
    #: the defect did not exist.
    model: str
    #: The coefficients the solve actually used, after `_resolve_coefficients`
    #: filled whatever the caller left out. Recorded so a later adjoint can
    #: differentiate the SAME energy rather than a default one -- see
    #: `constitutive`, which is how it should be read.
    coeffs: Optional[dict] = None
    #: (n_nodes, 3) support reaction in newtons, zero away from supports.
    #: This is the blocked force: what the fixture has to supply to hold the
    #: part where it is. Summed over a region it is the force that region
    #: presses with, which is what a gripper is specced by.
    reactions: Optional[np.ndarray] = None

    def constitutive(self):
        """The law this result was solved with, as `(model, coeffs)`.

        **Always take both from here, never `result.model` alone.** A model
        name WITHOUT its coefficients is worse than neither: `_resolve_
        coefficients` fills a missing `C20`/`C30` with 0.0, so passing
        `model="yeoh", coeffs=None` builds a neo-Hookean energy wearing a Yeoh
        label -- for ecoflex_00_30 that is C10 11879 against the fitted 12500 /
        -717 / 63.1. The first version of the bug this method exists for
        reported the wrong law honestly; that one would report the right law
        and still be wrong, which is harder to catch.

        Returns `("auto", None)` when `coeffs` is absent, which is a result
        built before this field existed or by hand in a test. That pair
        reproduces the historical behaviour rather than inventing a law, and
        it is refused as a pair rather than half-used.
        """
        if self.coeffs is None:
            return "auto", None
        return self.model, dict(self.coeffs)

    def reaction_total(self, selector=None, vertices=None) -> np.ndarray:
        """Net reaction over a region, in newtons.

        With no selector, the total over every support — which must balance
        the applied load exactly, by equilibrium. That identity is the
        cheapest available check that the number means anything.
        """
        if self.reactions is None:
            raise ValueError("this result carries no reactions")
        if selector is None:
            return self.reactions.sum(axis=0)
        if vertices is None:
            raise ValueError("a selector needs the mesh vertices to evaluate against")
        return self.reactions[selector.mask(vertices)].sum(axis=0)


#: tetgen's radius-edge bound. Lower is stricter and inserts more Steiner
#: points. This is the **only** knob that actually controls element count
#: once quality refinement is on — measured on an 80mm cantilever with a
#: 300-face surface, against the closed-form deflection:
#:
#:     minratio   1.4     1.8     2.2     3.0     5.0
#:     elements   28557   17601   12169   9596    7709
#:     seconds      373      99      86      70      50
#:     fraction   0.619   0.583   0.533   0.525   0.475
#:
#: 3.7x fewer elements costs 23% of the accuracy, and by 2.2 the tier is
#: already inside Tier 1's documented 0.36-0.56 band — at which point the
#: second tier has stopped earning its cost. 1.8 is kept as the default for
#: that reason, not because it is cheap.
DEFAULT_QUALITY_RATIO = 1.8

#: The table above as data, so `report.TIER_ENVELOPES` cannot drift away from
#: what was actually measured here. Maps `quality_ratio` to
#: `(elements, seconds, fraction_of_closed_form)`.
#:
#: **Which part these are of matters, and it is not the one the published
#: envelope was measured on.** These are the 80mm cantilever — 12x20 section,
#: 74mm free length — against its bending *and shear* closed form, 3.198 mm.
#: `report.py`'s band came from a different and slenderer beam: 100mm, 10x10
#: section, against a bending-only closed form of 3.373 mm. Two parts, two
#: closed forms; the fractions are not interchangeable and were compared as
#: though they were.
QUALITY_RATIO_ACCURACY = {
    1.4: (28557, 373, 0.619),
    1.8: (17601, 99, 0.583),
    2.2: (12169, 86, 0.533),
    3.0: (9596, 70, 0.525),
    5.0: (7709, 50, 0.475),
}

#: Fraction of closed form by *part and mesh*, at `quality_ratio` 1.8. The
#: spread here is the tier's real envelope, and it is wider than the band that
#: was published for it. `(label, elements, fraction)`:
#:
#: The first two are reproductions to seven figures of the numbers behind
#: `report.py`'s band (2.336898 mm at sr32/te500). The third and fourth are
#: the same solver on a stubbier beam at the same settings — the tier loses
#: seven points to the part alone.
#:
#: `api/ws.py` runs `TIER2_ELEMENTS = 500`, so the *application* sits at the
#: coarse end of this list, not the fine end the envelope was written from.
PART_ACCURACY = (
    ("slender 100mm 10x10, sr32/te500", 6521, 0.6929),
    ("slender 100mm 10x10, sr40/te1500", 21688, 0.7250),
    ("stubby 80mm 12x20, sr32/te500", 9521, 0.6213),
    ("stubby 80mm 12x20, sr48/te500", 17601, 0.583),
)

#: **Refinement did not help here, and it is not yet known why.** The stubby
#: beam reads 0.6213 at 9521 elements (sr32) and 0.5828 at 17601 (sr48) — the
#: finer mesh is *further* from the closed form, against this module's claim
#: that the tier approaches "from the stiff side as the mesh refines".
#:
#: **Measured, and the explanation this comment used to give was wrong.** It
#: said `surface_resolution` changes the decimated surface's *shape*, so the
#: two meshes were of different solids and the coarser one was simply more
#: compliant. That was offered as an explanation, not a measurement, and it
#: does not survive being measured:
#:
#:     surface_resolution   32        48        64
#:     bbox extents         identical to 3 decimals in all three axes
#:     meshed volume        0.9933    0.9952    0.9969   of exact
#:     meshed I_yy/L        0.9843    0.9901    0.9941   of exact
#:
#: The geometry converges *toward* the exact box as the surface refines, so it
#: predicts the finer mesh is 0.6% **stiffer** — `I(48)/I(32) = 1.0059` against
#: a measured deflection ratio of `0.6213/0.5828 = 1.0661`. It accounts for 9%
#: of the effect and has the sign of a correction, not a cause.
#:
#: Non-convergence is not it either: both solves converged, both in 15
#: iterations.
#:
#: **What it is: where the elements go, not how many there are.** A finer
#: surface at a fixed `target_elements` spends the budget on a boundary skin
#: and leaves the core coarse, and the core is where a beam's bending energy
#: is. Half the mesh volume sits in the largest 4.8% of elements at sr32, 2.5%
#: at sr48 and 1.7% at sr64 — see `volume_concentration`.
#:
#: The confirming cross-check needs no new solve. `QUALITY_RATIO_ACCURACY[1.4]`
#: is this same sr48 surface with the interior refilled: 28557 elements reading
#: **0.619**, which recovers sr32's 0.6213. Refine the interior and the
#: accuracy comes back; refine only the surface and it does not.
#:
#: So refinement is monotone in `quality_ratio` (0.475, 0.525, 0.533, 0.583,
#: 0.619 as it tightens) and *not* in `surface_resolution`. Raising
#: `surface_resolution` to get a better answer is the one refinement that
#: measurably makes it worse. `(surface_resolution, elements, fraction)`:
SURFACE_REFINEMENT_PAIR = ((32, 9521, 0.6213), (48, 17601, 0.5828))

#: Meshed geometry against the exact 12x20x80 box, by `surface_resolution`.
#: The evidence that geometry is not the cause above.
#: `surface_resolution: (volume_fraction, second_moment_fraction)`.
SURFACE_GEOMETRY_FIDELITY = {
    32: (0.9933, 0.9843),
    48: (0.9952, 0.9901),
    64: (0.9969, 0.9941),
}

#: Fraction of elements holding half the mesh volume, by `surface_resolution`,
#: at `target_elements=500`. Lower is more skewed — more of the part is carried
#: by a few large interior elements that the surface budget never reaches.
MEASURED_VOLUME_CONCENTRATION = {32: 0.048, 48: 0.025, 64: 0.017}

#: The full picture on the reference cantilever at `target_elements=500`, and
#: the reason `surface_resolution` is the wrong knob to reach for:
#: `surface_resolution: (elements, concentration, fraction, seconds)`.
#:
#:     sr32    9521 el   conc 0.048   0.6213    28s
#:     sr48   17601 el   conc 0.025   0.5828   117s
#:     sr64   19187 el   conc 0.017   0.5221   588s
#:
#: **sr64 is what the application runs** — `solve_accurate`'s default surface
#: resolution with `api/ws.py`'s `TIER2_ELEMENTS = 500`. It is the least
#: accurate configuration measured, below the 0.58 floor of the band
#: `report.py` publishes for this tier, and it is also **21x slower** than
#: sr32, which is more accurate. Strictly dominated on both axes.
#:
#: **Cost is not a function of element count.** sr64 has 9% more elements than
#: sr48 and takes 5x the time. Concentration tracks the time far better than
#: the count does, which is consistent with a badly graded mesh — tiny surface
#: elements next to large interior ones — being ill-conditioned for the Krylov
#: solve. That is an explanation offered; the timings are the measurement.
#:
#: **The default is not changed on this evidence.** A sphere is insensitive to
#: `surface_resolution`: 0.9793 to 0.9838 of exact volume from sr24 to sr64,
#: concentration ~0.19 throughout, well graded at every setting. The pathology
#: is specific to box-like parts, and lowering a shipped default on one beam
#: is the generalisation session 101 was written to stop.
APP_CONFIGURATION_COST = {
    32: (9521, 0.048, 0.6213, 28),
    48: (17601, 0.025, 0.5828, 117),
    64: (19187, 0.017, 0.5221, 588),
}

#: The same sweep on a **second part** — the slender 100mm 10x10 cantilever,
#: against its bending-only closed form of 3.373mm. Run to answer whether
#: `volume_concentration` is a model or a statistic, since 2.67 shipped a
#: warning on the strength of one beam.
#: `surface_resolution: (elements, concentration, fraction, seconds)`.
#:
#: **It refutes the ordering claim.** 2.67 noted that concentration had put
#: the stubby beam's three configurations in the right accuracy order and
#: called that consistent rather than established. It was a coincidence of
#: that beam. Here concentration falls monotonically, 0.1158 to 0.0669 to
#: 0.0285, while accuracy **rises then falls**: 0.6929, 0.7199, 0.5940. The
#: sr32-to-sr48 step is ordinary convergence toward the closed form from
#: below, in the direction a displacement element must go, and concentration
#: predicted the opposite.
#:
#: So accuracy is *not* ordered by this number, and it must not be used to
#: rank two meshes that are both above the threshold.
SECOND_PART_COST = {
    32: (6521, 0.1158, 0.6929, 31),
    48: (13320, 0.0669, 0.7199, 73),
    64: (20342, 0.0285, 0.5940, 541),
}

#: **What the two parts agree on is cost.** Every one of the six measured
#: points obeys it: as concentration falls, solve time rises, and steeply —
#: the slender beam's sr48 to sr64 step is 1.5x the elements for **7.4x** the
#: time, and the stubby beam's is 1.09x the elements for 5.0x the time.
#:
#: This is the claim `MESH_GRADING_WARN` now rests on. It is the one that
#: survived a second part, and it is mechanically plausible: a mesh with tiny
#: surface elements against large interior ones is ill-conditioned for the
#: Krylov solve. That last clause is an explanation offered; the timings are
#: the measurement.
#:
#: The weaker accuracy claim that also survives: on both parts the
#: below-threshold configuration is the least accurate of the three measured
#: for that part. Two parts, so it is a pattern and not yet a law.
#:
#: `(part_name, cost_table)` for anything that wants to check both together.
MEASURED_PARTS = (("stubby 80mm 12x20", APP_CONFIGURATION_COST),
                  ("slender 100mm 10x10", SECOND_PART_COST))

#: Warn below this. Placed from the stubby beam, where sr32 sits at 0.048 and
#: reads 0.6213 while sr48 sits at 0.025 and reads 0.5828, at the band floor.
#:
#: **What a second part established, and what it refuted.** `SECOND_PART_COST`
#: shows this number does *not* order accuracy — the slender beam reads better
#: at lower concentration between sr32 and sr48, then worse at sr64. What it
#: does predict, on all six measured points, is solve time.
#:
#: As an accuracy check it is conservative in both directions worth naming:
#: the least accurate mesh on each part is flagged, but so is the stubby
#: beam's sr48, which reads inside the published band. And concentration is
#: part-dependent — the slender beam's *middle* mesh (0.0669) is better graded
#: than the stubby beam's *best* (0.048) — so the number compares
#: configurations of one part, never two parts against each other.
#:
#: Two parts at one element budget. It warns rather than refuses.
MESH_GRADING_WARN = 0.03

#: Warn when the mesher overshoots `target_elements` by more than this.
#: `target_elements` reaches tetgen only through surface decimation and is a
#: weak, non-monotonic control: 200 requested gave 10476 elements, 500 gave
#: 17601, and 1000 gave 15159 — fewer than 500 did. A caller who asks for a
#: small mesh and silently receives a 50x larger one has no way to know why
#: their solve took hours.
ELEMENT_OVERSHOOT_WARN = 4.0

#: The loosest `quality_ratio` that still leaves the tier inside the band
#: `report.TIER_ENVELOPES["tier2"]` publishes for it. From
#: `QUALITY_RATIO_ACCURACY`: 1.8 reads 0.583 and is the edge, 2.2 reads 0.533
#: and is outside. Past this the solve still succeeds and still returns a
#: plausible deflection — it is simply no longer the accuracy the report
#: attached to it, which is the failure this project keeps finding.
ENVELOPE_QUALITY_RATIO_LIMIT = 1.8

#: Measured solve cost on the reference 80mm cantilever, `elements: seconds`.
#: Meshing is not the expense — building 37254 elements takes about a second.
#: The Newton solve is, and it grows faster than the element count:
#: 1.6x the elements between 17601 and 28557 costs 3.8x the time.
MEASURED_SOLVE_COST = {7709: 50, 9596: 70, 12169: 86, 17601: 99, 28557: 373}

#: Warn above this many elements that the solve is minutes rather than
#: seconds. Just under 28557, the first measured point past six minutes.
#:
#: This exists because `solve_accurate`'s default `target_elements=6000`
#: builds **37254** elements on that beam, larger than any point in
#: `MEASURED_SOLVE_COST`, and a solve at it ran past 25 minutes without
#: finishing. Nothing said so: meshing returned in a second and the solve
#: simply sat there.
#:
#: **This threshold's original justification was wrong and is retracted.** It
#: was placed above 19187 — what the application's own settings produce — on
#: the stated ground that "the interactive path stays quiet". That assumed
#: 19187 elements was fast because it sits below the 28557/373s anchor. It is
#: not: measured, that mesh takes **588 seconds**, the slowest configuration in
#: this module. Element count is simply not the cost model — see
#: `APP_CONFIGURATION_COST`, where 9% more elements cost 5x the time.
#:
#: The count threshold is kept because it does catch the genuinely huge mesh it
#: was written for, but `MESH_GRADING_WARN` is the one that catches the
#: expensive-and-inaccurate case, and it fires on the application's path.
SLOW_SOLVE_ELEMENTS = 25_000


def volume_concentration(vertices, elements) -> float:
    """Fraction of elements that hold half the mesh's volume.

    A uniform mesh returns ~0.5. A boundary-refined mesh over a coarse core
    returns a small number: at `surface_resolution=64` half this project's
    reference cantilever sits in the largest 1.7% of its elements.

    This is the statistic that explains why raising `surface_resolution`
    lowers Tier 2's accuracy. Element *count* says the mesh got better —
    9521 to 17601 — while the part's interior, which is where a beam's
    bending energy is, got no more resolved. Refining `quality_ratio`
    instead refills the core and the accuracy returns.

    Returns 0.0 for an empty mesh rather than raising: callers use this to
    decide whether to warn, and a warning path should not be the thing that
    crashes a solve.
    """
    import numpy as _np

    tets = _np.asarray(elements)
    if tets.size == 0:
        return 0.0
    v = _np.asarray(vertices, dtype=float)
    a, b, c, d = v[tets[:, 0]], v[tets[:, 1]], v[tets[:, 2]], v[tets[:, 3]]
    vol = _np.abs(_np.einsum("ij,ij->i", b - a, _np.cross(c - a, d - a)) / 6.0)
    total = vol.sum()
    if total <= 0:
        return 0.0
    cumulative = _np.cumsum(_np.sort(vol)[::-1]) / total
    # +1 because searchsorted gives the index of the first element reaching
    # half, and we are counting elements rather than indexing them.
    return float(_np.searchsorted(cumulative, 0.5) + 1) / len(vol)


def conforming_tetmesh(
    field,
    surface_resolution: int = 64,
    max_volume: Optional[float] = None,
    target_elements: int = 6000,
    quality: bool = True,
    quality_ratio: float = DEFAULT_QUALITY_RATIO,
    opt_iterations: int = 3,
    optmaxdihedral: float = 177.0,
    chamber_points: tuple = (),
) -> TetMesh:
    """Mesh `field`'s surface, then fill it with a conforming tet mesh.

    Unlike Tier 1's background grid, the elements here follow the boundary, so
    a curved or tapered part is represented as such instead of as stair steps.

    `target_elements` sets the *surface* budget: tetgen must conform to every
    surface vertex, so the decimated surface's triangle count is what drives
    mesh size, and `max_volume` had no further effect in testing.

    `quality` enables tetgen's radius-edge refinement and defaults on. It is
    expensive — on a gripper finger it turns a 363-element mesh into
    38,205 — but it is not optional for this tier. Without it the fill is full
    of slivers, and on the analytic cantilever the solve then reached 0.09-0.21
    of the closed-form deflection and failed to converge, i.e. *worse than
    Tier 1*, which would defeat the point of having a second tier. Turn it off
    only for a fast mesh whose deflection you do not intend to believe.
    """
    import tetgen

    from ..mesh import repair
    from ..mesh.marching_cubes import marching_cubes

    surface = repair.clean(marching_cubes(field, resolution=(surface_resolution,) * 3))
    if not surface.is_watertight:
        raise ValueError(
            "surface mesh is not watertight, so it cannot be filled with tets; "
            "raise surface_resolution or check the geometry for degenerate features"
        )

    # Decimate first. tetgen conforms to every surface vertex, so element
    # count is driven by the surface's density and `maxvolume` can only
    # refine further, never coarsen — meshing a marching-cubes surface
    # directly yields six-figure element counts regardless of what size was
    # asked for, which is enough to make the solve intractable rather than
    # merely slow.
    target_faces = max(int(target_elements * 0.6), 200)
    if len(surface.faces) > target_faces:
        decimated = repair.clean(surface.simplify_quadric_decimation(face_count=target_faces))
        if decimated.is_watertight and decimated.volume > 0:
            surface = decimated

    if max_volume is None:
        max_volume = float(abs(surface.volume) / max(target_elements, 1))
    # Note this has no effect while `quality` is on. Measured across five
    # `quality_ratio` values with `maxvolume` varied 5x: byte-identical
    # element counts every time. Quality refinement already subdivides finer
    # than any volume target worth setting, so `maxvolume` is always the
    # looser constraint and never binds. It is passed anyway because it does
    # bind with `quality=False`.

    engine = tetgen.TetGen(np.asarray(surface.vertices), np.asarray(surface.faces))
    for point in chamber_points:
        if not float(np.asarray(field(np.asarray([point], dtype=float)))[0]) > 0:
            raise ValueError("declared chamber center is not inside an authored void")
        engine.add_hole(point)
    if quality:
        engine.tetrahedralize(
            order=1, quality=True, mindihedral=10,
            minratio=quality_ratio, maxvolume=max_volume,
            opt_iterations=opt_iterations, optmaxdihedral=optmaxdihedral,
        )
    else:
        engine.tetrahedralize(order=1, quality=False, maxvolume=max_volume)
    nodes = np.asarray(engine.node, dtype=np.float64)
    elements = np.asarray(engine.elem, dtype=np.int64)

    volumes = tet_volumes(nodes, elements)
    flipped = volumes < 0
    if flipped.any():
        elements[flipped] = elements[flipped][:, [0, 2, 1, 3]]
        volumes = np.abs(volumes)

    # Slivers of near-zero volume make the energy Hessian singular and stall
    # the line search. They carry no material, so dropping them costs nothing.
    keep = volumes > volumes.max() * 1e-8

    # Empty the internal cavities.
    #
    # tetgen fills everything inside the surface it is handed, and a part
    # with sealed voids arrives as several nested shells. Without hole
    # points it tetrahedralises the voids too, and a pneumatic actuator
    # comes out a solid block: the chamber walls are then interior faces
    # with no tributary area, `AppliedPressure` finds nothing to push on,
    # and the solve converges immediately to nearly zero displacement. That
    # is a wrong answer that looks like a converged one, and it made
    # `conforming_tetmesh` worse than Tier 1 for exactly the parts this tier
    # was recommended for.
    #
    # Rather than deriving hole points, use the thing this kernel has and a
    # mesh-based tool does not: the field itself. An element whose centroid
    # is outside the solid is inside a cavity, and `phi > 0` says so exactly.
    # Elements are conformal to the cavity walls already, since tetgen
    # conformed to a surface that included them, so removing the interior
    # ones leaves the walls intact.
    # nodes are in mm here, the same units as the surface tetgen was given;
    # the conversion to metres happens later, in `solve_static`
    centroids_mm = nodes[elements].mean(axis=1)
    # With explicit holes TetGen already omitted every declared chamber.
    # Reclassifying tessellated wall facets against the curved field can
    # punch spurious holes in that wall. Retain the surface-conforming mesh;
    # each chamber is independently checked for closure during assembly.
    if not chamber_points:
        outside = np.asarray(field.fn(centroids_mm), dtype=np.float64) > 0.0
        if outside.any():
            keep &= ~outside

    elements, volumes = elements[keep], volumes[keep]
    if len(elements) == 0:
        raise ValueError(
            "no elements survived cavity removal — the field appears to be "
            "empty inside its own surface"
        )

    used = np.unique(elements)
    remap = np.full(len(nodes), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    elements = remap[elements]
    nodes = nodes[used]

    concentration = volume_concentration(nodes, elements)
    if quality and concentration < MESH_GRADING_WARN:
        diagnostics.warn(
            f"half this mesh's volume is in its largest "
            f"{100 * concentration:.1f}% of elements, below the "
            f"{100 * MESH_GRADING_WARN:.0f}% this tier was characterised at. "
            "The element budget has gone to a boundary skin over a coarse "
            "core. **The measured cost of that is time**: across two beams, "
            "every drop in this number raised the solve time, by up to 7.4x "
            "for 1.5x the elements. On accuracy it is weaker — the least "
            "accurate mesh measured on each of those parts was flagged here "
            "(0.522 and 0.594 of closed form), but this check also flags "
            "meshes that read inside the published band, and it does not rank "
            "two meshes against each other. Treat it as a reason to look, not "
            "a verdict. Tighten `quality_ratio` "
            "to refill the interior, rather than raising `surface_resolution`. "
            "Characterised on two parts at one element budget, so this is a "
            "warning and not a refusal.",
            kind=MESH_GRADING, value=concentration,
        )

    if len(elements) > SLOW_SOLVE_ELEMENTS:
        anchor = max(MEASURED_SOLVE_COST)
        diagnostics.warn(
            f"this mesh has {len(elements)} elements, above the "
            f"{SLOW_SOLVE_ELEMENTS} where the solve stops being interactive. "
            f"Meshing is not the cost — the Newton solve is, and it grows "
            f"faster than the element count: {anchor} elements measured "
            f"{MEASURED_SOLVE_COST[anchor]}s on the reference cantilever, and "
            "solve_accurate's default target_elements=6000 builds 37254 and "
            "ran past 25 minutes without finishing. Expect minutes, not "
            "seconds; lower target_elements (the application uses 500) or "
            "surface_resolution if that is not what you wanted.",
            kind=SLOW_SOLVE, value=float(len(elements)),
        )

    if quality and quality_ratio > ENVELOPE_QUALITY_RATIO_LIMIT:
        measured = QUALITY_RATIO_ACCURACY.get(quality_ratio)
        reads = f" and reads {measured[2]:.3f} of closed form" if measured else ""
        diagnostics.warn(
            f"quality_ratio={quality_ratio} is looser than "
            f"{ENVELOPE_QUALITY_RATIO_LIMIT}{reads}, which puts this mesh outside "
            "the accuracy band report.TIER_ENVELOPES['tier2'] publishes "
            "(0.58-0.73 of closed form). The solve will still succeed and still "
            "return a plausible-looking deflection; it is simply no longer the "
            "accuracy any report attached to it will claim. See "
            "sim.tier2.QUALITY_RATIO_ACCURACY.",
            kind=QUALITY_RATIO_ENVELOPE, value=float(quality_ratio),
        )

    if quality and len(elements) > ELEMENT_OVERSHOOT_WARN * max(target_elements, 1):
        diagnostics.warn(
            f"conforming_tetmesh produced {len(elements)} elements for a requested "
            f"{target_elements}. `target_elements` only reaches tetgen through surface "
            "decimation and cannot overrule quality refinement, which inserts points "
            "until the radius-edge bound is met. Lower `surface_resolution` to coarsen "
            "the surface, or raise `quality_ratio` to relax the refinement — but see "
            "DEFAULT_QUALITY_RATIO first, because relaxing it drops the tier toward "
            "Tier 1 accuracy and there is no setting that is both small and accurate.",
            kind=ELEMENT_OVERSHOOT, value=float(len(elements)),
        )

    centroids = nodes[elements].mean(axis=1)
    if field.material is not None:
        E = np.asarray(field.material.youngs_modulus(centroids), dtype=np.float64)
        rho = np.asarray(field.material.density(centroids), dtype=np.float64)
        nu = np.asarray(field.material.poisson_ratio(centroids), dtype=np.float64)
    else:
        E = np.full(len(elements), 1.0e5)
        rho = np.full(len(elements), 1000.0)
        nu = np.full(len(elements), 0.45)

    # Slivers, before an expensive solve rather than after a failed one.
    #
    # tetgen's quality bound is on the radius-edge ratio, which does not
    # exclude slivers — a documented limitation of Delaunay refinement. The
    # median element is fine and the tail is not, so an average hides it.
    # Measured on a grooved bellows: 141 of 48418 elements below 0.01, worst
    # 9.0e-04, against a background grid whose elements are near-identical
    # at 0.6568-0.6582. Those 141 stall `solve_static`, which gives up after 60
    # iterations at a residual of 11.76 N where a grid mesh of the same part
    # reaches ~1e-07, and raising `max_iterations` fivefold changes nothing.
    quality = tet_quality(nodes, elements)
    slivers = int((quality < MIN_TET_QUALITY).sum())
    if slivers:
        # Name the layer at fault, because the volume and the surface have
        # different fixes and tetgen cannot apply the surface one: it must
        # conform to the triangles it is handed and will not move them.
        boundary = surface_faces(elements)
        surface_q = triangle_quality(nodes, boundary)
        bad_faces = int((surface_q < 0.05).sum())
        origin = (
            f" The surface it was given is the origin: {bad_faces} of "
            f"{len(boundary)} boundary triangles are below 0.05 (worst "
            f"{surface_q.min():.1e}; equilateral is 1.0), and tetgen cannot "
            "move a surface vertex. Raising `opt_iterations` only took the "
            "sliver count from 141 to 116 on a measured case and left the "
            "worst element untouched at 9.0e-04. **Lower `target_elements`** "
            "— decimation is what removes these, and harder decimation "
            "removes more: measured 282 bad triangles on the raw marching-"
            "cubes surface, 17 decimated to 4800 faces, 0 at 1200. On the "
            "same part `target_elements=8000` stalled the solve at a residual "
            "of 1.2e+01 while 3000 and 1500 converged at ~6e-07. There is a "
            "floor: at 800 the cavity vented."
        ) if bad_faces else ""
        warnings.warn(
            f"{slivers} of {len(elements)} elements are slivers (quality "
            f"below {MIN_TET_QUALITY}, worst {quality.min():.1e}; a regular "
            "tetrahedron is 1.0). Tier 2 may stall on these: measured on a "
            "comparable mesh it stopped after 60 iterations at a residual "
            "force norm of 11.76 N, against ~1e-07 on a background grid of "
            "the same part, and more iterations did not help. Read "
            "`Tier2Result.converged` before using the answer — this count is "
            "NOT a prediction and must not be used as a go/no-go gate. "
            "Across 11 measured meshes no pre-solve statistic separates the "
            "stalls: 123 slivers converged where 85 stalled, 18 elements "
            "below 1e-03 converged where 4 stalled, 26431 elements converged "
            "where 33488 stalled, and the worst boundary triangle overlaps "
            "outright (4.06e-03 converged, 4.43e-03 stalled). The sharpest "
            "pair differ by 0.5%: 35897 elements converged where 36076 "
            "stalled, same design family, same settings. Session 72 "
            "established the link by sweeping surface resolution, which moves "
            "all of these together; holding it fixed and varying the design "
            "breaks it. What is supported is the within-part lever below, "
            f"where one part was remeshed at several `target_elements`.{origin}",
            RuntimeWarning,
            stacklevel=2,
        )
    return TetMesh(vertices=nodes, tets=elements, youngs_modulus=E, density=rho, poisson_ratio=nu)


def _invariants(F):
    """Isochoric invariants of the deformation gradient."""
    J = jnp.linalg.det(F)
    # clamp away from inversion: J <= 0 makes J**(-2/3) complex/NaN, and the
    # line search must be able to evaluate a bad step without producing NaN
    J_safe = jnp.maximum(J, 1e-6)
    C = jnp.einsum("nki,nkj->nij", F, F)
    I1 = jnp.trace(C, axis1=1, axis2=2)
    I2 = 0.5 * (I1 ** 2 - jnp.trace(jnp.einsum("nij,njk->nik", C, C), axis1=1, axis2=2))
    scale = J_safe ** (-2.0 / 3.0)
    return J, J_safe, I1 * scale, I2 * (scale ** 2)


#: Splitting applied to the isochoric right Cauchy-Green eigenvalues before
#: differentiating an Ogden energy.
#:
#: Ogden needs *principal stretches*, so it needs an eigendecomposition, and
#: `eigvalsh`'s derivative carries `1/(lam_i - lam_j)` terms. At repeated
#: eigenvalues those are 0/0 and autodiff returns NaN — and the repeated
#: cases are not exotic: **uniaxial and equibiaxial states are exactly the
#: degenerate ones**, along with the undeformed state the solver starts from.
#: Measured, the first derivative survives this but the Hessian-vector
#: product does not, and Tier 2's Newton-CG is built on `hessp`.
#:
#: The singularity is an artifact rather than physics: for an *isotropic*
#: energy the eigenvector terms cancel and the limit exists. Measured by
#: splitting the eigenvalues apart by `delta` and watching the
#: Hessian-vector product in the degenerate subspace itself:
#:
#:      delta    1e-12    1e-10    1e-8     1e-6     1e-4     1e-2
#:      |hvp|   29.5559  29.5609  29.5609  29.5609  29.5634  29.8108
#:
#: It converges rather than diverging. Below ~1e-10 subtractive cancellation
#: starts to show (29.5559), and by 1e-2 the perturbation is biasing the
#: answer (0.8% high), so 1e-8 sits in the middle of the measured window at
#: a relative energy error of ~1e-8.
OGDEN_EIGEN_PERTURBATION = 1e-8


def _isochoric_stretches(F):
    """Isochoric principal stretches `lam_bar_i`, shape (n, 3).

    Eigenvalues of `C_bar = J^(-2/3) F^T F`, square-rooted. The eigenvalues
    are split by `OGDEN_EIGEN_PERTURBATION` first — see that constant for why
    the undeformed and uniaxial states make that necessary rather than
    merely tidy.
    """
    J = jnp.linalg.det(F)
    J_safe = jnp.maximum(J, 1e-6)
    C = jnp.einsum("nki,nkj->nij", F, F)
    C_bar = C * (J_safe ** (-2.0 / 3.0))[:, None, None]
    split = jnp.diag(jnp.array([0.0, 1.0, 2.0])) * OGDEN_EIGEN_PERTURBATION
    eigenvalues = jnp.linalg.eigvalsh(C_bar + split)
    return jnp.sqrt(jnp.maximum(eigenvalues, 1e-12))


def _ogden_energy(coeffs: dict, lam_bar):
    """`sum_p (mu_p/alpha_p) (lam1^a + lam2^a + lam3^a - 3)`."""
    terms = sum(1 for k in coeffs if k.startswith("mu"))
    density = 0.0
    for p in range(1, terms + 1):
        mu_p = coeffs[f"mu{p}"]
        alpha_p = coeffs[f"alpha{p}"]
        density = density + (mu_p / alpha_p) * (
            jnp.sum(lam_bar ** alpha_p, axis=-1) - 3.0
        )
    return density


def _deviatoric_energy(model: str, coeffs: dict, mu, stiffness_scale, I1_bar, I2_bar,
                       F=None):
    """Strain-energy density of the isochoric part, per unit reference volume.

    `coeffs` must already be resolved to concrete numbers — see
    `_resolve_coefficients`. Defaulting a missing coefficient from `mu` here
    would mean reading a value out of a traced array during compilation.

    `stiffness_scale` is per element and is what keeps a *graded* part graded.
    A named law's coefficients are single numbers measured on one material, so
    applying them unscaled gives every element the same stiffness and silently
    discards the material field — on a finger grading rigid PLA into soft
    silicone that reported 0.002mm of deflection instead of ~1.5mm, because
    the whole part inherited the average (nearly plastic) stiffness.
    """
    d = I1_bar - 3.0
    if model == "yeoh":
        density = coeffs["C10"] * d + coeffs["C20"] * d ** 2 + coeffs["C30"] * d ** 3
    elif model == "mooney_rivlin":
        density = coeffs["C10"] * d + coeffs["C01"] * (I2_bar - 3.0)
    elif model == "neo_hookean":
        density = coeffs["C10"] * d
    elif model == "ogden":
        if F is None:
            raise ValueError(
                "an Ogden energy needs the deformation gradient: it is written in "
                "principal stretches and cannot be built from I1/I2"
            )
        # F arrives flattened to (n, 3, 3); `d` already carries the caller's
        # shape, which is (elements,) for Tier 2 and (elements, quadrature)
        # for P2. Without this reshape the P2 path broadcasts (480, 4)
        # against (480, 1920) -- it raised rather than going quiet, but only
        # by luck of the quadrature count.
        density = _ogden_energy(coeffs, _isochoric_stretches(F)).reshape(jnp.shape(d))
    else:
        # "linear" and anything unrecognised: Neo-Hookean driven directly by
        # each element's own mu, which reproduces linear elasticity at small
        # strain rather than applying a rubber law to a rigid plastic
        return (mu / 2.0) * d
    return stiffness_scale * density


#: Residual force, as a fraction of the applied load, below which a solve
#: counts as converged.
#:
#: **This replaces scipy's `success` flag, which was measured to be noise.**
#: On one cantilever, four genuinely converged solves and four deliberately
#: truncated ones:
#:
#:      solver     iters   resid/load   scipy success
#:      tier2         21     2.2e-09        False
#:      tier2         20     9.0e-08        False
#:      p2            32     9.7e-08        False
#:      p2            32     6.0e-08        True
#:      tier2-cut      2     6.1e+00        False
#:      tier2-cut      6     7.5e-01        False
#:      p2-cut         2     3.3e+00        False
#:      p2-cut         8     2.9e-01        False
#:
#: `success` is True exactly once, on one of the converged runs, and False on
#: the other three — so a caller trusting it rejects good answers, and it
#: does not distinguish a converged solve from one stopped after two
#: iterations. Newton-CG reports "precision loss" on a problem it has in fact
#: solved to 1e-9 of the load.
#:
#: The residual separates the two groups by six orders of magnitude, so the
#: threshold is not delicate. 1e-3 means "the unbalanced force is under 0.1%
#: of the applied load", which is a statement about the physics rather than
#: about the optimiser's opinion of itself, and leaves four orders of margin
#: over the converged cluster.

#: How far the *same* solve may differ between runs, relative.
#:
#: **Repeating a solve inside one process badly understates this**, and that
#: was measured rather than assumed. Same mesh, same process, solved twice:
#:
#:      part                  tets   relative delta
#:      cantilever           12925         0.00e+00   bit-identical
#:      asymmetric bellows   35897         1.50e-05
#:
#: Re-running the same script fresh gives something three orders larger. The
#: finger, 106352 tets, same configuration:
#:
#:      quantity      run A     run B    delta
#:      ext_top      0.9002    0.9108    1.17%
#:      ext_bot      0.7665    0.7765    1.29%
#:      bend deg     0.7490    0.7522    0.43%
#:
#: Both faces move the same way, so it is a common-mode shift in where the
#: minimisation stopped, not noise — which is exactly why an in-process repeat
#: misses it: JAX has already compiled and the second solve retraces the first.
#: A third run of the same configuration read 0.7662, so the observed span on
#: that derived bend is **2.2%**.
#:
#: The mesher is exactly reproducible throughout — identical vertices and tets
#: — and the small case reproduces exactly across processes, so this grows
#: with problem size.
#:
#: **Do not compare results across runs below this.** Several conclusions in
#: this project rest on differences of a few percent; on a part this size they
#: need repeating before they mean anything.
#:
#: **And this is not the distance from the answer.** Two runs agreeing to 1.3%
#: says nothing about whether either is right. The finger at
#: `max_iterations=400` sits **42.9%** from where 1600 iterations put it, and
#: 1600 is still capped — so its run-to-run spread was two stops at slightly
#: different points on a trajectory that was still moving fast, not a wander
#: around a solution. Distance from the answer is bounded by how far the solve
#: stopped from `tolerance`, not by how well two runs agree:
#:
#:      part      scaled residual at cap 400   multiple of gtol
#:      bellows                     1.408e-08              1.4x
#:      finger                      1.090e-04            10900x
#:
#: **Where it comes from, decomposed.** Threading is the dominant arithmetic
#: contributor but not the whole story, and pinning it does not fix this.
#: Fresh subprocesses, twice each:
#:
#:      part          threads   relative between runs
#:      cantilever    default   0.00e+00   identical
#:      cantilever    single    0.00e+00   identical (a different value)
#:      bellows       default   6.26e-06
#:      bellows       single    2.41e-07   26x smaller, still not zero
#:
#: The cantilever is exactly reproducible either way, and the two modes give
#: *different* answers (3.3e-08 apart), so thread count changes the arithmetic
#: without making a short solve unstable.
#:
#: **And arithmetic noise does not explain the 1.3% above.** 6.26e-06 at 35897
#: elements against 1.17e-02 at 106352 is a factor of 1900 for a 3x size
#: increase, which is not how rounding propagates. Both finger runs reported
#: `converged=True` while differing 1.2% in displacement, and both faces moved
#: the *same* way — so the gradient bar is being met across a flat region
#: rather than at a point. See `_converged`: a residual bound is not a
#: displacement bound.
SOLVE_REPRODUCIBILITY = 0.013

CONVERGED_RESIDUAL_FRACTION = 1e-3


def _converged(gradient_norm: float, force_scale: float) -> bool:
    """Whether the unbalanced force is small against the applied load.

    Shared by Tier 2 and P2 for the same reason `_stiffness_scale` is: the
    last time this logic was duplicated the two copies diverged silently.

    **This bounds the residual, not the displacement.** On a problem with a
    flat direction the bar is met across a region rather than at a point, and
    two runs land in different places inside it. Measured on the finger: two
    solves of the same 106352-element mesh both reported converged, and their
    tip extensions differed by **1.2%** — in common mode, both faces moving
    the same way, which is a different stopping point and not scatter. The
    arithmetic noise available to cause it is 6.26e-06 on a comparable part,
    four orders too small.

    **The flat region is measured, and it is strongly anisotropic.** Perturb
    a converged solution and bisect for the largest perturbation still under
    the bar. Two directions, since a generic one is not the relevant one:

        part          random direction   along the solution   ratio
        cantilever                   —             0.0060%
        bellows                0.0075%             1.2363%     165x
        finger                 0.0061%             1.9295%     316x

    "Along the solution" means scaling the whole displacement field — the part
    ending up slightly more deformed. That is the direction the observed
    discrepancy actually took: between two finger runs *both* faces extended
    more. In a generic direction the region is ~0.006% for every part and
    explains nothing; along that one mode it is hundreds of times wider.

    **A linear response fixes the width exactly.** At equilibrium the internal
    force balances the applied one, so scaling by `1+eps` leaves a residual of
    `eps` times the load, and the bar is crossed at
    `eps = CONVERGED_RESIDUAL_FRACTION` — **0.1%**, independent of the part.
    Measured against that: the cantilever is 0.06x (it stiffens geometrically
    in bending), the bellows 12.4x and the finger 19.3x (they soften as the
    wall inflates). So the width is set by the tangent-to-secant ratio along
    the inflation mode, and spans **320x** between these parts.

    **Measured at a point that was not the solution, for the finger.** Its
    numbers above come from a `max_iterations=400` solve, and raising the cap
    to 1600 moves that shape by **42.9%** — so the finger's region describes
    somewhere the solver was passing through. The bellows row stands: it
    stopped 1.4x from its tolerance where the finger stopped 10900x from it.

    **Width bounds the wander; the stopping margin governs how much is used.**
    The finger halts with a residual only **9x** inside the bar and its runs
    differ by 1.2% within a 1.93% region — 62% of it. The bellows halts
    **71000x** inside and uses 0.05% of its 1.24%. Two points are not a law,
    but they are the missing half: a wide region permits a spread, and
    stopping near the bar is what spends it.

    So `converged=True` means the forces balance to `CONVERGED_RESIDUAL_FRACTION`
    of the load. It does not mean the shape is determined to better than
    `SOLVE_REPRODUCIBILITY`, and on a large or slender part those are very
    different statements.
    """
    if not np.isfinite(gradient_norm):
        return False
    return bool(gradient_norm <= CONVERGED_RESIDUAL_FRACTION * max(force_scale, 1e-12))


def _stiffness_scale(model: str, coeffs: dict, mu) -> np.ndarray:
    """Per-element factor that re-imposes the material field on a named law.

    A law's coefficients are single numbers measured on one material, so
    applying them unscaled gives every element the same stiffness and
    silently discards the material field. The ratio is `mu` over the shear
    modulus the coefficients imply at small strain, so it is 1 for an element
    made of exactly that material.

    **Shared by Tier 2 and P2 deliberately.** This logic used to be copied
    into `p2.py`, and when Ogden was added to the list here the copy was left
    behind — so a P2 Ogden solve would have silently fallen back to a scale
    of 1.0, which is the same 2.4%-on-a-uniform-part, material-field-ignored-
    on-a-graded-one bug that had just been fixed in this file. One
    definition, used twice.
    """
    if model == "mooney_rivlin":
        # 2*(C10 + C01), not 2*C10. Mooney-Rivlin's small-strain shear
        # modulus takes both terms -- `mu = 2(C10 + C01)` -- and using only
        # C10 as the reference leaves the C01 term unnormalised, so the part
        # solves **stiffer than the E it was given** by roughly
        # `1 + C01/C10`.
        #
        # Measured on a cantilever at small strain, every law set to the
        # same material E (they must then agree exactly, and the others do
        # to 1.000000):
        #
        #     C01 = 0        ratio to neo-Hookean 1.000000
        #     C01 = 4000     0.894    -- 12% stiff
        #     C01 = 10000    0.773    -- 29% stiff
        #
        # Nothing about those deflections looks wrong on its own.
        reference_mu = max(2.0 * (coeffs["C10"] + coeffs.get("C01", 0.0)), 1e-12)
    elif model in ("yeoh", "neo_hookean"):
        reference_mu = max(2.0 * coeffs["C10"], 1e-12)
    elif model == "ogden":
        # Ogden has no C10; its small-strain shear modulus is
        # `2G = sum(mu_p*alpha_p)`, which reduces to `2*C10` for a single
        # term at alpha=2 -- as it must, that case being neo-Hookean.
        terms = sum(1 for k in coeffs if k.startswith("mu"))
        implied = sum(coeffs[f"mu{p}"] * coeffs[f"alpha{p}"]
                      for p in range(1, terms + 1))
        reference_mu = max(0.5 * implied, 1e-12)
    else:
        return np.ones(len(mu))
    return np.asarray(mu / reference_mu, dtype=np.float64)


def _resolve_coefficients(model: str, coeffs: Optional[dict], mu: np.ndarray) -> dict:
    """Fill in a law's missing coefficients from the mesh's shear modulus.

    `C10 = mu/2` is the small-strain match for every one of these laws, so a
    preset that carries only some coefficients still behaves like its own
    material rather than falling back to a hard-coded stiffness.
    """
    resolved = dict(coeffs or {})
    default_c10 = float(np.mean(mu)) / 2.0
    if model in ("yeoh", "mooney_rivlin", "neo_hookean"):
        resolved.setdefault("C10", default_c10)
    if model == "yeoh":
        resolved.setdefault("C20", 0.0)
        resolved.setdefault("C30", 0.0)
    if model == "mooney_rivlin":
        resolved.setdefault("C01", 0.0)
    if model == "ogden" and not any(k.startswith("mu") for k in resolved):
        # a single term at alpha=2 is neo-Hookean with mu_1 = mu, which is the
        # small-strain match every other law here falls back to
        resolved.setdefault("mu1", float(np.mean(mu)))
        resolved.setdefault("alpha1", 2.0)
    return resolved




@dataclass(frozen=True)
class LoadContribution:
    """One boundary condition's nodal forces, before they are summed.

    `_assemble` adds these together and the solver never sees them apart. The
    gradient does: the work term is `sum(forces * u)` and is therefore linear
    in each load separately, so a per-load array is exactly what
    `d(work)/d(parameter)` needs.

    `parameter` and `unit` name what a derivative with respect to this load
    is a derivative *of* — `kilopascals` for a pressure, the force magnitude
    in newtons for a load, `magnitude` in m/s^2 for gravity. `scale` is that
    parameter's authored value, which is what converts a dimensionless
    per-load scale factor into the physical unit: the forces here are
    `scale x (unit contribution)`, so `dJ/d(parameter) = dJ/d(scale) / scale`.
    """

    label: str
    kind: str
    parameter: str
    unit: str
    scale: float
    forces: object


def validate_boundary_conditions(bcs: List) -> None:
    """Refuse conditions the accurate energy does not implement.

    Contact and self-contact are implemented only by the preview solver.
    Dropping them here would let a converged solve pass through obstacles.
    Keep this guard shared by meshing, direct solves and sensitivities.
    """
    supported = (FixedSupport, Gravity, AppliedLoad, AppliedPressure)
    unsupported = sorted({type(bc).__name__ for bc in bcs
                          if not isinstance(bc, supported)})
    if unsupported:
        raise ValueError(
            "Tier 2/P2 accurate solvers do not support "
            f"{', '.join(unsupported)} boundary conditions. "
            "Use preview fidelity for contact, or remove the unsupported "
            "conditions before solving."
        )


def load_contributions(mesh: TetMesh, bcs: List, volumes=None) -> List[LoadContribution]:
    """Per-load nodal forces, in `bcs` order, in newtons.

    Split out of `_assemble` rather than duplicated beside it. The solver sums
    these and is unchanged; `load_gradient` keeps them apart. Two copies of
    this loop is the divergence `_Assembly`'s own docstring records has
    already bitten this project four times — the point of the split is that
    there is still exactly one place where a load becomes a force.
    """
    validate_boundary_conditions(bcs)
    n = len(mesh.vertices)
    if volumes is None:
        volumes = np.abs(tet_volumes(mesh.vertices * MM_TO_M, mesh.tets))

    node_mass = np.zeros(n)
    tet_mass = volumes * mesh.density
    for i in range(4):
        np.add.at(node_mass, mesh.tets[:, i], tet_mass / 4.0)

    built: List[LoadContribution] = []
    for index, bc in enumerate(bcs):
        forces = np.zeros((n, 3), dtype=np.float64)
        if isinstance(bc, Gravity):
            direction = np.asarray(bc.direction, dtype=np.float64)
            direction /= np.linalg.norm(direction)
            forces += node_mass[:, None] * bc.magnitude * direction
            built.append(LoadContribution(
                label=f"gravity {index}", kind="Gravity", parameter="magnitude",
                unit="m/s^2", scale=float(bc.magnitude), forces=forces))
        elif isinstance(bc, AppliedLoad):
            selected = bc.selector.mask(mesh.vertices)
            count = int(selected.sum())
            if count:
                forces[selected] += np.asarray(bc.force, dtype=np.float64) / count
            magnitude = float(np.linalg.norm(np.asarray(bc.force, dtype=np.float64)))
            built.append(LoadContribution(
                label=f"load {index}", kind="AppliedLoad", parameter="force",
                unit="N", scale=magnitude, forces=forces))
        elif isinstance(bc, AppliedPressure):
            selected = bc.mesh_mask(mesh.vertices, mesh.tets)
            if selected.any():
                # A vented or clipped cavity converges smoothly to a wrong
                # answer -- Tier 1 has had this guard for a while and this
                # tier did not, which let a mesh-perforated chamber through
                # silently.
                warn_if_cavity_is_unbalanced(
                    bc, _node_area_vectors(mesh)[selected], source="selector or mesh"
                )
                # Negative because pressure pushes the solid away from the
                # fluid, while these area vectors point out of the solid and
                # so toward it — at a cavity wall, into the cavity. See the
                # same note in `xpbd.py`; the wrong sign collapses pneumatic
                # chambers instead of inflating them.
                forces[selected] -= _node_area_vectors(mesh)[selected] * (bc.kilopascals * 1e3)
            built.append(LoadContribution(
                label=f"pressure {index}", kind="AppliedPressure",
                parameter="kilopascals", unit="kPa",
                scale=float(bc.kilopascals), forces=forces))
    return built


@dataclass
class _Assembly:
    """Everything a Tier 2 solve needs, built once.

    Extracted from `solve_static` so the energy is reachable from
    outside it. `modulus_gradient` needs the same Hessian the solver
    uses, and rebuilding that separately is the copy-paste divergence
    that has already bitten this project four times.
    """
    total_potential: object
    strain_energy_of: object
    #: Per-element elastic energy density and Jacobian, without the inversion
    #: barrier. `fraction_gradient` weights this and re-forms the sum itself.
    elastic_density_of: object
    #: The inversion barrier, as a function of the Jacobian.
    barrier_density_of: object
    #: `volumes` as a jax array, so a caller re-forming the energy sums over
    #: exactly what the solver sums over rather than converting its own copy.
    volumes_j: object
    positions_from: object
    rest: object
    rest_j: object
    forces: object
    forces_j: object
    fixed: object
    free: object
    free_idx: object
    coeffs: object
    model: str
    u_scale: float
    energy_scale: float
    force_scale: float
    volumes: object


def _assemble(mesh: TetMesh, bcs: List, model: str,
              coeffs: Optional[dict], poisson_override: Optional[float]) -> "_Assembly":
    """Build the mesh state, loads and energy for a Tier 2 solve."""
    validate_boundary_conditions(bcs)
    n = len(mesh.vertices)
    rest = mesh.vertices * MM_TO_M

    fixed = np.zeros(n, dtype=bool)
    for bc in bcs:
        if isinstance(bc, FixedSupport):
            fixed |= bc.selector.mask(mesh.vertices)
    if not fixed.any():
        raise ValueError("no FixedSupport: an unanchored body has no static equilibrium")

    volumes = np.abs(tet_volumes(rest, mesh.tets))
    nu = np.full(len(mesh.tets), poisson_override) if poisson_override is not None else np.clip(
        mesh.poisson_ratio, 0.0, 0.4995
    )
    mu = mesh.youngs_modulus / (2.0 * (1.0 + nu))
    bulk = mesh.youngs_modulus / (3.0 * (1.0 - 2.0 * nu))

    # external forces, in newtons per node, one array per load
    contributions = load_contributions(mesh, bcs, volumes)
    forces = np.zeros_like(rest)
    for contribution in contributions:
        forces += contribution.forces

    if model == "auto":
        model = "neo_hookean"
    coeffs = _resolve_coefficients(model, coeffs, mu)

    # Per-element factor that re-imposes the material field on a law whose
    # coefficients are single measured numbers. `2*C10` is the shear modulus
    # those coefficients imply at small strain, so the ratio is 1 for an
    # element made of exactly that material and scales the whole energy
    # density elsewhere.
    stiffness_scale = _stiffness_scale(model, coeffs, mu)
    stiffness_scale_j = jnp.asarray(stiffness_scale)

    tets = jnp.asarray(mesh.tets)
    rest_j = jnp.asarray(rest)
    dm_inv = jnp.linalg.inv(
        jnp.stack([rest_j[tets[:, i]] - rest_j[tets[:, 0]] for i in (1, 2, 3)], axis=-1)
    )
    volumes_j = jnp.asarray(volumes)
    mu_j = jnp.asarray(mu)
    bulk_j = jnp.asarray(bulk)
    forces_j = jnp.asarray(forces)
    free = ~fixed
    free_idx = jnp.asarray(np.flatnonzero(free))

    # Non-dimensionalize before optimizing. In SI a soft part's total strain
    # energy is on the order of 1e-10 J, which is *smaller than the default
    # convergence tolerances* — the optimizer then reports success after one
    # iteration having moved nothing, and returns a confident zero. Scaling
    # displacements by a characteristic deflection and energy by the
    # corresponding work puts both near 1, so the tolerances mean what they
    # say.
    extent = float(np.linalg.norm(rest.max(axis=0) - rest.min(axis=0)))
    u_scale = max(extent * 1e-2, 1e-9)
    force_scale = float(np.abs(forces).sum())
    energy_scale = max(force_scale * u_scale, 1e-18)

    def positions_from(u_free):
        u = jnp.zeros_like(rest_j).at[free_idx].set(u_free.reshape(-1, 3) * u_scale)
        return rest_j + u, u

    def elastic_density_of(pos):
        """Per-element elastic energy density and the Jacobian, WITHOUT the
        inversion barrier.

        Split out so a caller can weight the elastic energy per element -- a
        material fraction, for topology sensitivity -- while leaving the
        barrier alone. Weighting the barrier too would let a near-void element
        invert for free, and `K` then stops being positive definite; the
        adjoint reports that only as a CG that fails to converge, which is a
        long way from the cause.

        The split reassociates nothing: `strain_energy_of` below still forms
        `(deviatoric + volumetric) + barrier` in that order, so it is bitwise
        identical to the single expression this replaced -- pinned by
        `test_the_energy_split_reproduces_a_value_measured_before_it`, which
        compares against a number captured from the pre-split code rather than
        from the split, since a test written after the edit would otherwise be
        comparing the code to itself.
        """
        ds = jnp.stack([pos[tets[:, i]] - pos[tets[:, 0]] for i in (1, 2, 3)], axis=-1)
        F = ds @ dm_inv
        J, J_safe, I1_bar, I2_bar = _invariants(F)
        psi = _deviatoric_energy(model, coeffs, mu_j, stiffness_scale_j, I1_bar, I2_bar,
                                 F=F)
        psi = psi + 0.5 * bulk_j * (J_safe - 1.0) ** 2
        return psi, J

    def barrier_density_of(J):
        # a barrier against inversion: without it the minimizer can find a
        # lower "energy" by turning elements inside out
        return jnp.where(J < 1e-6, 1e6 * (1e-6 - J) ** 2, 0.0)

    def strain_energy_of(pos):
        elastic, J = elastic_density_of(pos)
        return jnp.sum((elastic + barrier_density_of(J)) * volumes_j)

    def total_potential(u_free):
        pos, u = positions_from(u_free)
        work = jnp.sum(forces_j * u)
        return (strain_energy_of(pos) - work) / energy_scale


    return _Assembly(
        total_potential=total_potential,
        strain_energy_of=strain_energy_of,
        elastic_density_of=elastic_density_of,
        barrier_density_of=barrier_density_of,
        volumes_j=volumes_j,
        positions_from=positions_from,
        rest=rest, rest_j=rest_j,
        forces=forces, forces_j=forces_j,
        fixed=fixed, free=free, free_idx=free_idx,
        coeffs=coeffs, model=model,
        u_scale=u_scale, energy_scale=energy_scale, force_scale=force_scale,
        volumes=volumes,
    )

#: Minimisers `solve_static` accepts, and the only ones measured.
#:
#: All three take the Hessian-vector product this module supplies. That is the
#: whole reason the list is closed: scipy **silently ignores `hessp`** for a
#: gradient-only method, so passing one does not raise — it returns a
#: confident wrong answer. Measured on the analytic cantilever, L-BFGS-B was
#: still **40x short** of the closed-form deflection after 600 iterations,
#: which is exactly the shape of failure this project exists to catch.
#:
#: `trust-ncg` is listed because it was measured, not because it is
#: recommended: it stalls where Newton-CG stalls, and on a part Newton-CG
#: solves correctly at 6.124 deg it returns a plausible 4.096.
MINIMISERS = ("Newton-CG", "trust-krylov", "trust-ncg")


def solve_static(
    mesh: TetMesh,
    bcs: List,
    model: str = "auto",
    coeffs: Optional[dict] = None,
    poisson_override: Optional[float] = DEFAULT_POISSON,
    max_iterations: int = 400,
    tolerance: float = 1e-8,
    method: str = "trust-krylov",
) -> Tier2Result:
    """Minimize total potential energy to find static equilibrium.

    `model` selects the constitutive law. **`"auto"` does NOT inspect the
    mesh's materials** -- `_assemble` maps it to `"neo_hookean"` and nothing
    else. This docstring claimed otherwise for as long as the function has
    existed, and that claim is why two adjoint call sites shipped passing no
    model at all: the default read as "it works it out". If you want the
    material's own law you must pass it, as `_run_tier2` does.

    The old sentence, kept so the correction is legible: `"auto"` takes it
    from the mesh's
    material where one is available. `coeffs` overrides the law's parameters.

    **`method="trust-krylov"` solves parts the default cannot.** The default
    Newton-CG uses a line search and exits when its inner CG stops making
    progress on an ill-conditioned Hessian, which is the long-running stall:
    it stops after tens of iterations whatever `max_iterations` says. A
    trust region restricts the step instead of giving up. Measured on two
    asymmetric bellows differing only in groove depth, meshed identically:

        method          1.5mm root            0.5mm root
        Newton-CG       STALLED   0.269 deg   6.124 deg   181s
        trust-ncg       STALLED   0.466 deg   STALLED 4.096 deg
        trust-krylov    6.124-consistent 1.674 deg 1210s   6.124 deg   172s

    Read that as three separate facts. `trust-krylov` **converges where the
    default stalls**; it **reproduces the default's answer to four figures**
    on the part the default does solve, which is two different methods
    finding one equilibrium rather than one method being trusted; and it
    costs nothing on parts that already work (172s against 181s). It is slow
    only where the alternative is a wrong answer — 1210s on the hard part.

    `trust-ncg` is not a substitute: it stalls on both, and on the easy part
    returns a plausible 4.096 deg against the correct 6.124.

    **`trust-krylov`'s runtime is unbounded in practice, and it does not solve
    everything.** Measured across the asymmetric-bellows family: 172s, 284s,
    731s, 1175s, 1210s on parts it solves, and one 4-groove part ran past
    **3000s** without converging and was abandoned. Separately, a 2-groove
    part stalls under all three methods — Newton-CG, trust-ncg and
    trust-krylov returned 1.473, 0.011 and 0.018 deg for the same mesh, three
    different wrong answers. So budget for a solve that neither finishes nor
    fails quickly, and never read a number without `converged`.

    The 1.674 deg figure has an independent check. Session 76 measured axial
    extension of *symmetric* bellows at these two depths — a different part,
    a different node set, a different session — and the ratio between depths
    was 3.42x there against 3.66x here, agreeing to 93%.

    **The closed forms have now been revalidated under it, and nothing moved.**
    The analytic cantilever (`FL**3/3EI + FL/kGA`), solved on the same meshes
    by both methods:

        refinement    Newton-CG   trust-krylov   relative   speedup
        sr32/te500     2.336898       2.336898    1.3e-08      2.1x
        sr40/te1500    2.445057       2.445057    1.2e-09      2.4x

    That is the same equilibrium to eight figures, which is a far stronger
    statement than the test's own gate — it asserts only
    `0.55 < tier2/analytic < 1.2`, wide enough for two methods to differ by
    2x and both pass. The whole `test_tier2.py` suite including the `slow` and
    `solve` tiers passes under both, 39 tests, and runs **24% faster** under
    `trust-krylov` (468s against 619s).

    **It is now the default.** The remaining gate was the other modules that
    call `solve_static`; all of them pass under it, and the one failure found
    on the way was a test asserting a Newton-CG-shaped proxy rather than a
    defect — see `test_a_real_solve_reports_convergence_by_its_residual`.
    `test_sim.py` turned out to make no `solve_static` calls at all: its Lame
    thick-wall check is Tier 1, so it was never a gate on this.

    **What the switch costs.** `trust-krylov` takes conservative early steps,
    so a *truncated* solve is further along under Newton-CG. Measured on a
    cantilever beam at 2 iterations: Newton-CG reaches 48.3% of the full
    displacement, `trust-krylov` 8.1% — and reports a *smaller* residual while
    doing so, 9.4e-03 against 3.0e-01. A small gradient norm mid-solve does
    not mean proximity to the answer under either method. It does not affect
    a completed solve, and `converged` is unaffected: the bar is 1e-3 of the
    applied load, mid-solve residuals sit ~190x above it, and converged ones
    ~1e-8 below.

    The other cost is runtime on parts that are hard rather than merely large
    — see the unbounded-runtime note above. Those are parts Newton-CG returns
    a wrong answer for in ten seconds, so the trade is a slow right answer
    against a fast wrong one, and this project's whole history says take the
    former.
    """
    if method not in MINIMISERS:
        raise ValueError(
            f"unknown minimiser {method!r}; solve_static accepts "
            f"{', '.join(MINIMISERS)}. These all take the Hessian-vector "
            "product this module supplies, and scipy silently ignores `hessp` "
            "for a gradient-only method rather than raising — measured on the "
            "analytic cantilever, L-BFGS-B was 40x short of the closed form "
            "after 600 iterations. See MINIMISERS."
        )
    built = _assemble(mesh, bcs, model, coeffs, poisson_override)
    rest = built.rest
    n = len(rest)
    fixed = built.fixed
    free = built.free
    forces = built.forces
    free_idx = built.free_idx
    coeffs = built.coeffs
    model = built.model
    u_scale = built.u_scale
    energy_scale = built.energy_scale
    force_scale = built.force_scale
    positions_from = built.positions_from
    strain_energy_of = built.strain_energy_of
    total_potential = built.total_potential
    value_and_grad = jax.jit(jax.value_and_grad(total_potential))
    grad_only = jax.jit(jax.grad(total_potential))

    @jax.jit
    def hessian_vector(x, p):
        # exact Hessian-vector product by forward-over-reverse autodiff, so
        # curvature is consistent with the energy without ever forming (or
        # hand-deriving) the stiffness matrix
        return jax.jvp(grad_only, (x,), (p,))[1]

    def objective(x):
        value, grad = value_and_grad(jnp.asarray(x))
        return float(value), np.asarray(grad, dtype=np.float64)

    def hessp(x, p):
        return np.asarray(hessian_vector(jnp.asarray(x), jnp.asarray(p)), dtype=np.float64)

    x0 = np.zeros(int(free.sum()) * 3)
    # Newton-CG rather than L-BFGS-B: a nearly incompressible solid is stiff
    # and badly conditioned, and a quasi-Newton method crawls on it — measured
    # on a cantilever, L-BFGS-B was still 40x short of the analytic deflection
    # after 600 iterations. Newton-CG uses the true curvature and gets there
    # in tens of iterations.
    # Newton-CG takes `xtol` (a step tolerance); the trust-region methods take
    # `gtol` (a gradient norm). Passing the wrong one is silently ignored by
    # scipy, which would leave the tolerance at its default and make a
    # comparison between methods meaningless.
    if method == "Newton-CG":
        options = {"maxiter": max_iterations, "xtol": tolerance}
    else:
        options = {"maxiter": max_iterations, "gtol": tolerance}
    result = minimize(
        objective,
        x0,
        jac=True,
        hessp=hessp,
        method=method,
        options=options,
    )

    # A solve that stops because it converged lands at the minimum every time.
    # One that stops because it ran out of iterations lands wherever the
    # trajectory had reached, and the trajectory carries whatever arithmetic
    # noise the run happened to have — so this flag is what separates the parts
    # that reproduce from the parts that do not. Measured:
    #
    #     part          tets    iterations   residual   run-to-run spread
    #     cantilever   12925      20 of 400   6.6e-10   0, bit-exact
    #     bellows      35897     400, capped  2.8e-07   6.3e-06
    #     finger      106352     400, capped  8.5e-03   1.2%
    if result.nit >= max_iterations:
        residual = float(np.linalg.norm(result.jac))
        warnings.warn(
            f"the minimisation stopped on its iteration cap ({max_iterations}), "
            f"not on its tolerance: the residual is {residual:.2e} in scaled "
            f"units against a `tolerance` of {tolerance:.0e}, a factor of "
            f"{residual / max(tolerance, 1e-300):.0f}. "
            "**Read that factor, not this warning.** Hitting the cap does not "
            "by itself mean the answer is wrong: on one mesh swept over load, "
            "solves at 5 N and 20 N both ran the full 1500 iterations and "
            "stopped at residuals of 1.1e-07 and 5.5e-07, sitting exactly on "
            "the smooth trend their uncapped neighbours set. They found the "
            "answer and failed to notice. What does mean trouble is stopping "
            "far from tolerance — 1.4x on a part that was essentially done "
            "against 10900x on one that was 43% from where four times the "
            "budget put it. "
            "Raising `max_iterations` is the remedy, and there is no rule for "
            "how much: on that same mesh the count ran 8, 27, 1500, 22, 1500, "
            "462 as the load rose, so it is neither a function of size nor of "
            "load.",
            RuntimeWarning,
            stacklevel=2,
        )

    positions, _ = positions_from(jnp.asarray(result.x))
    positions_mm = np.asarray(positions) / MM_TO_M
    displacement = positions_mm - mesh.vertices

    # Reaction forces at the supports — the "blocked force" a gripper is
    # specced by, and the payload it can hold.
    #
    # No new physics is needed for this. The minimisation drives the energy
    # gradient to zero over the *free* degrees of freedom only; whatever the
    # gradient still is at the *fixed* ones is precisely the force the
    # support has to supply to keep them there. So
    #
    #     R = dU/du|_fixed - f_applied|_fixed
    #
    # taken at the solution. Reading it off the same energy the solve
    # minimised means it cannot disagree with the deformation it accompanies,
    # which a separately assembled reaction calculation easily can.
    internal = np.asarray(jax.grad(strain_energy_of)(positions), dtype=np.float64)
    reactions = np.zeros_like(internal)
    reactions[fixed] = internal[fixed] - forces[fixed]
    residual_force = float(np.linalg.norm(result.jac)) * energy_scale / u_scale
    return Tier2Result(
        positions=positions_mm,
        displacement=displacement,
        max_displacement=float(np.linalg.norm(displacement, axis=1).max()),
        # report in physical units, not the scaled ones the optimizer saw
        energy=float(result.fun) * energy_scale,
        gradient_norm=residual_force,
        iterations=int(result.nit),
        converged=_converged(residual_force, force_scale),
        model=model,
        coeffs=dict(built.coeffs),
        reactions=reactions,
    )


def _node_normals(mesh: TetMesh, selected: np.ndarray) -> np.ndarray:
    """Outward normals on the selected surface nodes, from the boundary
    faces' area-weighted normals."""
    from .tetmesh import surface_faces

    faces = surface_faces(mesh.tets)
    verts = mesh.vertices
    tri = verts[faces]
    face_normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])

    normals = np.zeros_like(verts)
    for i in range(3):
        np.add.at(normals, faces[:, i], face_normals)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(lengths, 1e-12)
    return normals[selected]


def _node_area_vectors(mesh: TetMesh) -> np.ndarray:
    """Each boundary node's tributary area vector (normal x area), in m^2.

    Direction and magnitude come from the same facets, which is what keeps a
    discretized surface's total pressure load equal to the smooth surface's:
    `sum(A_i n_i)` over a closed surface depends only on the enclosed volume,
    so faceting cancels rather than accumulating. Pairing a mesh's areas with
    exact analytic normals does not have that property and over-counts.
    """
    from .tetmesh import surface_faces

    faces = surface_faces(mesh.tets)
    tri = mesh.vertices[faces] * MM_TO_M
    doubled = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nodal = np.zeros_like(mesh.vertices, dtype=np.float64)
    for corner in range(3):
        np.add.at(nodal, faces[:, corner], doubled / 6.0)
    return nodal


def solve_accurate(
    field,
    bcs: List,
    surface_resolution: int = 64,
    target_elements: int = 6000,
    quality: bool = True,
    quality_ratio: float = DEFAULT_QUALITY_RATIO,
    order: int = 1,
    **kwargs,
):
    """Build a conforming mesh of `field` and solve it. Returns
    `(TetMesh, Tier2Result)`.

    `order=2` solves on quadratic tetrahedra instead of linear ones. It costs
    roughly ten nodes per element instead of four and is correspondingly
    slower, and it is the right choice whenever the answer depends on
    something *bending* — which for this tool means most of the time.

    Measured on the analytic cantilever, same mesh either way: linear reaches
    0.505 of the closed-form deflection, quadratic 0.873. A linear tet has a
    constant deformation gradient and so cannot bend at all; it fakes bending
    by shearing and comes out far too stiff. See `sim/p2.py`.

    The returned mesh is the linear one in both cases — the P2 midside nodes
    are internal to the solve, and displacements come back at the corners so
    the result drops into anything that already consumes a Tier-2 answer.

    **Cost.** `order=2` on a conforming mesh is expensive in a way worth
    planning around: tetgen's quality refinement already produces tens of
    thousands of elements, and P2 puts ten nodes on each. A cantilever at
    `surface_resolution=32, target_elements=400` ran over half an hour of
    CPU. Because P2 is accurate at far coarser meshes than P1, the right move
    is usually to *drop* `target_elements` substantially when raising the
    order rather than keeping it and paying twice.
    """
    if order not in (1, 2):
        raise ValueError(f"order must be 1 (linear) or 2 (quadratic), got {order!r}")
    validate_boundary_conditions(bcs)

    chamber_points = tuple(tuple(bc.selector.params['center']) for bc in bcs
                           if isinstance(bc, AppliedPressure) and bc.sealed_chamber)
    mesh = conforming_tetmesh(
        field,
        surface_resolution=surface_resolution,
        target_elements=target_elements,
        quality=quality,
        quality_ratio=quality_ratio,
        **({"chamber_points": chamber_points} if chamber_points else {}),
    )
    if order == 2:
        from .p2 import solve_static_p2

        return mesh, solve_static_p2(mesh, bcs, **kwargs)
    return mesh, solve_static(mesh, bcs, **kwargs)


def load_gradient(
    mesh: TetMesh,
    bcs: List,
    result: Tier2Result,
    response=None,
    model: str = "auto",
    coeffs: Optional[dict] = None,
    poisson_override: Optional[float] = DEFAULT_POISSON,
):
    """`dJ/dp` for every load parameter at once, without re-solving.

    Returns `(gradients, contributions, report)`, where `report` is the
    `AdjointGradient` carrying the equilibrium evidence. `gradients[i]` is the
    derivative of the response with respect to `contributions[i]`'s physical
    parameter — kPa for a pressure, newtons for a load, m/s^2 for gravity.

    **Why one linear solve covers all of them.** Loads enter the potential
    only through `work = sum(forces * u)`, and at this tier they are DEAD
    loads: `_assemble` builds every one on the rest mesh, so `forces` does not
    depend on `u`. The potential is therefore exactly linear in each load
    parameter and `dR/dp` is a constant vector. The adjoint solve against `K`
    is shared — the same `K`, one CG run, one adjoint vector dotted against
    each load's force array — so three gradients cost what one costs, and what
    they replace is `2N` full Newton solves of a finite-difference sweep.

    **Pressure is not a follower load here, and that is what makes this
    honest.** A follower pressure tracks the deforming surface, which would
    make `forces` a function of `u` and add a term this ignores. Tier 1
    recomputes area vectors in the deformed configuration (`xpbd.py`); Tier 2
    does not, so for THIS tier the linearity is exact rather than a small-
    displacement approximation. A gradient is only as honest as the model it
    differentiates, and it is differentiating the model that ships.

    Gravity's parameter is its magnitude, not the material density. Density is
    a material field and scaling it would also change nothing else here, but
    it is not what a user is asking when they ask what another g would do.

    **`response` receives the free displacement in MILLIMETRES**, not in the
    solver's scaled space. That is deliberate and it is a correction: the
    first version passed `u_free`, which `_assemble` non-dimensionalises by
    `u_scale = extent/100`, so the gradient came back in units of one percent
    of the part's diagonal while being labelled "mm per kPa". On a 12x12x40
    beam that is 2.3x too large, and the factor changes with the size of the
    part, so it is not a constant a reader could correct for. Taking mm in
    means the derivative that comes out is already in mm per unit.
    """
    import jax
    import jax.numpy as jnp

    from .adjoint import adjoint_gradient

    built = _assemble(mesh, bcs, model, coeffs, poisson_override)
    contributions = load_contributions(mesh, bcs, built.volumes)
    if not contributions:
        raise ValueError(
            "no loads to differentiate: add a Pressure, Load or Gravity")

    displacement = np.asarray(result.displacement, dtype=np.float64) * MM_TO_M
    u_free = jnp.asarray(displacement[built.free].ravel() / built.u_scale)
    per_load = jnp.asarray(np.stack([c.forces for c in contributions]))

    # scaled space -> millimetres. `u_scale` is in metres because `rest` is,
    # so this is the metre scale times 1000.
    mm_per_unit = float(built.u_scale) * 1.0e3

    if response is None:
        # Default: the deflection of the node that is peak in the RETAINED
        # solve, held fixed. Chosen here rather than by the caller because the
        # free mask lives here — rebuilding it outside is the divergence
        # `_Assembly` was extracted to prevent.
        #
        # The whole-part L2 norm was the first default and it was wrong:
        # `sqrt(sum(u*u))` over every free DOF grows with the node count,
        # measured +19.9% on one beam between 225 and 527 free DOFs with both
        # solves converged. A sensitivity that changes when you remesh is not
        # a sensitivity. A single node tracks a physical location instead.
        #
        # Held fixed rather than recomputed: `max` is not differentiable where
        # two nodes tie, and a moving argmax would differentiate a different
        # scalar at each step of any sweep that used this.
        free_mm = displacement[built.free] * 1.0e3
        peak_local = int(np.argmax(np.linalg.norm(free_mm, axis=1)))

        def response(values):
            at_peak = jax.lax.dynamic_slice(values, (3 * peak_local,), (3,))
            return jnp.sqrt(jnp.sum(at_peak * at_peak))

    def physical_response(scaled):
        return response(scaled * mm_per_unit)

    def energy(u, scales):
        pos, u_full = built.positions_from(u)
        # `scales` are dimensionless multipliers on each load, 1.0 at the
        # authored value. Written as a sum over loads rather than using
        # `built.forces_j` so each one can be differentiated separately; at
        # scales == 1 this is identical to `built.total_potential`, which
        # `test_the_load_energy_matches_the_solvers` pins.
        work = jnp.sum(scales[:, None, None] * per_load * u_full[None, :, :])
        return (built.strain_energy_of(pos) - work) / built.energy_scale

    scales = jnp.ones(len(contributions))
    # same budget argument as `modulus_gradient`: CG stops when it converges,
    # so a generous cap costs nothing and a tight one costs correct signalling
    report = adjoint_gradient(
        energy, u_free, scales, physical_response, load_scale=1.0,
        max_iterations=max(4 * int(u_free.size), 1000))
    d_scales = report.gradient

    # A scale is dimensionless; the user asked about kPa, newtons or m/s^2.
    # forces = scale x (unit contribution), so dJ/d(parameter) = dJ/d(scale)
    # divided by the authored value. A load authored at zero has no defined
    # relative scale, and reporting `inf` would be worse than saying so.
    gradients = []
    for value, contribution in zip(np.asarray(d_scales), contributions):
        if contribution.scale == 0.0:
            gradients.append(float("nan"))
        else:
            gradients.append(float(value) / contribution.scale)
    return gradients, contributions, report


def fraction_energy(built: "_Assembly"):
    """The total potential with a per-element material fraction on the elastic
    energy, built BESIDE the solver's rather than threaded through it.

    Module-level rather than a closure inside `fraction_gradient` so a test can
    exercise the composition that ships. Written as a closure it was
    untestable, and the mutation proof for "the fraction must not weight the
    inversion barrier" survived against a test that had transcribed the same
    arithmetic locally -- proving the expression works, not that this function
    uses it.

    At `fractions == 1.0` the value equals `built.total_potential` bitwise:
    `1.0 * x` is exact and the summation grouping is unchanged. The gradient
    agrees to about one ulp rather than bitwise, which does not matter because
    this is not the gradient the solver descends -- `total_potential` is never
    re-traced.
    """
    def energy(u, fractions):
        pos, u_full = built.positions_from(u)
        elastic, J = built.elastic_density_of(pos)
        # `fractions * elastic` and NOT a weighted barrier: weighting the
        # barrier would let a near-void element invert for free, and `K` then
        # stops being positive definite.
        strain = jnp.sum(
            (fractions * elastic + built.barrier_density_of(J)) * built.volumes_j)
        work = jnp.sum(built.forces_j * u_full)
        return (strain - work) / built.energy_scale

    return energy


def fraction_gradient(
    mesh: TetMesh,
    bcs: List,
    result: Tier2Result,
    response=None,
    model: str = "auto",
    coeffs: Optional[dict] = None,
    poisson_override: Optional[float] = DEFAULT_POISSON,
):
    """`dJ/d(material fraction)` for every element at once, without re-solving.

    Returns `(gradients, report)`. `gradients[e]` is the derivative of the
    response with respect to element `e`'s material fraction, a dimensionless
    multiplier on its elastic energy that is 1.0 everywhere in the solve this
    reads. Negative means *more* material there reduces the response.

    **This is "where material should be", and never d(deflection)/d(wall
    thickness).** PROBLEMS.md D1 asks for gradients that reach geometry
    parameters, and a feature-tree parameter cannot have one at this tier,
    because the mesh is REGENERATED from the SDF rather than morphed: nothing
    relates a parameter to where the nodes went, so there is no dX/dp for a
    chain rule to pass through. The discretisation also moves in steps rather
    than smoothly. Measured on a 40x20x20 shelled box at resolution 24, wall
    2.0mm: +0.1% and +1.0% both left it at 3294 nodes / 9612 tets, and +10%
    moved the ELEMENT count to 9936 with the node count unchanged. A changed
    element count re-assembles a different K over different elements, so the
    residual the implicit function theorem needs is not the same function
    either side of it.

    (This docstring previously claimed a 0.1% change took the mesh from 1059
    to 11348 nodes. The measurement above contradicts it: at +0.1% neither
    count moved. The figure is still quoted twice in `.claude/queue.json`,
    which this commit does not rewrite. Note also that no thickness tested
    here moved the NODE count, so this docstring does not claim one -- an
    earlier draft of this correction asserted a node-count jump its own
    measurement did not contain.) Mary chose
    density-on-a-fixed-grid over that on
    2026-09-13, which answers a different question honestly rather than the
    original question badly. The retained tet mesh IS the fixed grid, for one
    solve.

    **One CG solve covers every element**, which is the whole saving. The
    adjoint is agnostic to parameter shape, so a 384-element fraction vector
    costs the same linear solve a single scalar would — measured on a 384-tet
    beam: one solve, 486 iterations, linear residual 4.87e-11, against 768
    full re-solves for a central-difference sweep. (The 513/6.4e-11 this
    docstring used to quote was a pilot that drove `adjoint_gradient` directly;
    the numbers above are what this function does.)

    **Built BESIDE the solver's energy, not threaded through it.** The fraction
    weights `elastic_density_of` and this function re-forms the sum; the
    solver's `total_potential` is never re-traced. That is how `load_gradient`
    is built and it is not a style choice: with a traced fraction array as an
    operand of `total_potential`, XLA re-fuses and `jax.jit(jax.value_and_grad)`
    — which is what the solver calls — changed 56 of 300 gradient entries on
    the pilot part that was measured (a different box from this module's
    reference beam, with the same free-dof count).
    Last-bit differences do not stay last-bit here: two converged solves of one
    mesh in this module differ by 1.2% in tip extension along a flat mode.

    **The fraction does NOT weight the inversion barrier.** A near-void element
    could then invert for free, `K` stops being positive definite, and the
    adjoint reports that only as a CG that will not converge.

    **No floor on the fraction, deliberately.** A floor matters where the
    fraction approaches zero and `K` goes singular; this function only ever
    evaluates at 1.0, where `K` is exactly the solver's. Nothing in this repo
    derives a density floor, so choosing one here would be an invented
    tolerance. The optimiser that needs one can measure it: the smallest floor
    at which this still reports `trustworthy`.

    **A derivative is noisier than the deflection it comes from.** Measured on
    this tier, a load derivative moved 4.9% between the two finest of three
    mesh resolutions where the primal moved 1.7% — about 2.9x. (Across all
    three the spans are 25% and 5%, a ratio nearer 5x; the two are different
    comparisons of the same three numbers and must not be crossed.) A
    per-element fraction sensitivity is the
    same construction on one mesh and carries the same exposure, so read it as
    a ranking over elements rather than as a magnitude per element.
    """
    from .adjoint import adjoint_gradient

    built = _assemble(mesh, bcs, model, coeffs, poisson_override)

    # A P2 snapshot has its own node count, and `_assemble` is P1. Nothing
    # downstream would raise on the mismatch -- the free mask would simply
    # index a shorter vector -- so it is refused by name here rather than
    # returning a confidently wrong array.
    expected = len(mesh.vertices)
    actual = len(np.asarray(result.displacement))
    if actual != expected:
        raise ValueError(
            f"this result has {actual} nodes and the mesh has {expected}: a P2 "
            "solve cannot be differentiated against a P1 assembly. Re-solve at "
            "a tier2 quality, or pass the mesh that produced this result.")

    displacement = np.asarray(result.displacement, dtype=np.float64) * MM_TO_M
    u_free = jnp.asarray(displacement[built.free].ravel() / built.u_scale)
    mm_per_unit = float(built.u_scale) * 1.0e3

    if response is None:
        # The same default and the same reasoning as `load_gradient`: the peak
        # node of the RETAINED solve, held fixed. A whole-part L2 norm grows
        # with node count, and a moving argmax differentiates a different
        # scalar at every step.
        free_mm = displacement[built.free] * 1.0e3
        peak_local = int(np.argmax(np.linalg.norm(free_mm, axis=1)))

        def response(values):
            at_peak = jax.lax.dynamic_slice(values, (3 * peak_local,), (3,))
            return jnp.sqrt(jnp.sum(at_peak * at_peak))

    def physical_response(scaled):
        return response(scaled * mm_per_unit)

    fractions = jnp.ones(len(mesh.tets))
    energy = fraction_energy(built)
    report = adjoint_gradient(
        energy, u_free, fractions, physical_response, load_scale=1.0,
        max_iterations=max(4 * int(u_free.size), 1000))
    return np.asarray(report.gradient, dtype=np.float64), report


def modulus_gradient(
    mesh: TetMesh,
    bcs: List,
    result: Tier2Result,
    response,
    model: str = "auto",
    coeffs: Optional[dict] = None,
    poisson_override: Optional[float] = DEFAULT_POISSON,
):
    """`dJ/dk` for a response `J`, where `k` scales the material's modulus.

    The gradient of a *converged* solve with respect to stiffness, obtained
    without re-solving and without differentiating the solver — which is not
    possible, since `solve_static` minimises through scipy. See
    `sim.adjoint` for the identity this rests on.

    **Why the modulus and not the coefficients.** A Tier 2 solve is
    invariant to the coefficients' magnitude: `_stiffness_scale` divides by
    the shear modulus those same coefficients imply, so `C10` cancels
    outright and a gradient with respect to it is identically zero. What
    drives the solve is the material's `E`, which is what `k` scales.

    **The energy is exactly linear in `k`.** `mu`, `bulk` and
    `stiffness_scale` are all proportional to `E`, so the strain energy is
    too — every term except the inversion barrier, which is inactive at any
    equilibrium. That linearity is what makes this a one-line
    parameterisation rather than a reassembly.

    `response(u_free)` takes the scaled free-displacement vector the solver
    works in and returns a scalar. Use `free_displacement` to pick nodes out
    of it.
    """
    import jax.numpy as jnp

    from .adjoint import adjoint_gradient

    built = _assemble(mesh, bcs, model, coeffs, poisson_override)

    displacement = np.asarray(result.displacement, dtype=np.float64) * MM_TO_M
    u_free = jnp.asarray(displacement[built.free].ravel() / built.u_scale)

    def energy(u, k):
        pos, u_full = built.positions_from(u)
        work = jnp.sum(built.forces_j * u_full)
        return (k[0] * built.strain_energy_of(pos) - work) / built.energy_scale

    # CG stops as soon as it converges, so a generous cap costs nothing and
    # a tight one costs correctness signalling. Measured on a 375-degree-of-
    # freedom mesh at nu=0.45: CG needed **579** iterations -- more than the
    # dimension, which rounding does cause -- while `adjoint_gradient`'s
    # default budget of 500 stopped at a linear residual of 1.4e-5 and
    # reported `trustworthy=False` on a gradient already correct to 5.8e-10.
    # A flag that makes a caller discard a good answer is the same failure as
    # one that passes a bad one.
    #
    # `n + 100` was tried first and was still too small (475 for n=375), which
    # is why this is a multiple rather than an offset.
    return adjoint_gradient(energy, u_free, jnp.asarray([1.0]), response,
                            load_scale=1.0,
                            max_iterations=max(4 * int(u_free.size), 1000))


def free_displacement(mesh: TetMesh, bcs: List, node: int,
                      poisson_override: Optional[float] = DEFAULT_POISSON):
    """Index of `node`'s x/y/z entries within the free-displacement vector.

    Returns `None` if the node is fixed, which is the honest answer: a
    clamped node's displacement is a boundary condition, not a response, and
    its gradient is zero by construction rather than by physics.
    """
    fixed = np.zeros(len(mesh.vertices), dtype=bool)
    for bc in bcs:
        if isinstance(bc, FixedSupport):
            fixed |= bc.selector.mask(mesh.vertices)
    free = ~fixed
    if fixed[node]:
        return None
    return int(np.cumsum(free)[node] - 1)
