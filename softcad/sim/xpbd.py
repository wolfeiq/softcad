"""Tier-1 real-time solve: XPBD over the coarse tet mesh.

XPBD (extended position-based dynamics) rather than a literal linear FEM
solve, because it is unconditionally stable at large timesteps and cheap
per iteration — the two properties an interactive viewport actually needs.
Its stiffness is also *physical* rather than iteration-count-dependent,
which plain PBD's is not: compliance is the inverse of the material's Lame
parameters, so a stiffer preset really does bend less.

Constitutive model: **co-rotational linear elasticity**. Each tet's
deformation gradient F is compared against the nearest pure rotation R
(polar decomposition via SVD), giving a shape constraint ||F - R|| and a
volume constraint det(F) - 1.

Co-rotational rather than Neo-Hookean, deliberately. The Neo-Hookean
deviatoric constraint drives ||F|| toward zero and relies entirely on the
volume constraint to push back; for the nearly incompressible elastomers
this tool targets, lambda/mu runs to ~5000, and that stiff volume term does
not converge in the handful of iterations a real-time budget allows. The
result is not merely inaccurate — elements collapse and invert (det F < 0),
which is unrecoverable. Comparing against a rotation instead has no
collapsing mode at all: at rest F = R exactly, the constraint is zero, and
large rotations (the dominant motion in a bending soft finger) are
represented exactly rather than as accumulating strain.

The tradeoff is honest and bounded: co-rotational is exact for small strain
with arbitrarily large rotation, and progressively understiff at large
strain where a real elastomer's hyperelastic response stiffens. Capturing
that is precisely Tier 2's job (M4), which is why the tiers exist.

Units: CAD authoring is in millimetres while material moduli are in
pascals (N/m^2), so positions are converted to metres for the solve and
back on the way out. Mixing them silently would make every simulated
deflection wrong by a factor of 1000 while still looking plausible.
"""

from __future__ import annotations

import dataclasses
import warnings
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .boundary import (
    AppliedLoad,
    AppliedPressure,
    Contact,
    Gravity,
    SelfContact,
    Selector,
    fixed_vertices,
)
from .tetmesh import TetMesh, tet_volumes

MM_TO_M = 1e-3

#: Poisson's ratio this tier actually solves at, unless told otherwise.
#:
#: Every material preset ships the physical nu ~ 0.499 of a real silicone,
#: and at that value the volume term runs lambda/mu ~ 500 and Tier 1 falls
#: apart. Measured on an 80mm cantilever, 0.02 N tip load, against the
#: closed-form FL^3/3EI + FL/kGA:
#:
#:     nu = 0.45    6.996 mm   0.50x analytic   <- the documented Tier-1 band
#:     nu = 0.499   2.705 mm   0.19x analytic
#:
#: Worse than the absolute error is that the error is *stiffness-dependent*,
#: so it corrupts the one thing this tier is meant to be trusted for. The
#: ratio between two silicones 8.61x apart in modulus comes out 7.72x at
#: nu = 0.45 and 4.0x at nu = 0.499 -- a ranking off by more than half.
#:
#: This is the same trade Tier 2 already makes for the same reason (see
#: `tier2.DEFAULT_POISSON`): nearly all of the compressibility error, none
#: of the conditioning disaster, and a bending part's deflection is governed
#: by shear anyway. Pass `poisson_override=None` to solve at the material's
#: true value and accept the above.
#:
#: Note that no closed-form check in `tests/test_sim.py` ever ran above
#: 0.45, which is exactly why this went unnoticed: the tier was validated
#: only in the regime where it works.
DEFAULT_POISSON = 0.45

#: Quasi-static convergence, and why it is not a per-step movement threshold.
#:
#: `solve_to_rest` used to stop when `max|dx| < 1e-6` between consecutive
#: steps. This is damped *dynamic* relaxation, so that quantity passes
#: through zero at every turning point of an oscillation, not only at rest.
#:
#: Be clear about the evidence: that hazard is real in principle and was
#: *not* observed to fire here. A 600-step run with convergence testing
#: disabled settles at 2.7080mm by step 40 and stays flat to step 600; the
#: old criterion stopped at step 15 and reported 2.7052mm, within 0.1%. It
#: was suspected because raising the iteration budget made the answer
#: smaller (5.72 -> 2.71 -> 1.56mm), but the trace showed those are all
#: genuinely converged values that differ by substep count -- a separate
#: problem, in XPBD's supposedly timestep-independent compliance, which the
#: DEFAULT_POISSON cap suppresses to ~8% but does not eliminate.
#:
#: The threshold was also *absolute*, in metres, which biases by stiffness:
#: a soft part relaxes more slowly per step and therefore trips it earlier
#: relative to how far it still has to travel. Two materials stop at
#: different fractions of their own settled deflection, which is fatal for
#: the one job a comparison has.
#:
#: So: track peak deflection over a *window* long enough to span an
#: oscillation, and require its spread to be small *relative* to the
#: deflection itself. A window cannot be fooled by an instantaneous turning
#: point, and a relative test treats soft and stiff parts alike. This is
#: insurance rather than a measured correction -- it moved the validated
#: nu=0.45 cantilever from 6.9959mm to 6.9964mm.
#: Above roughly this modulus, Tier 1 stops getting stiffer.
#:
#: XPBD's effective compliance is `alpha/dt^2` with `alpha = 1/(2*mu*V)`, so
#: a stiff element drives that toward zero and the constraint approaches a
#: *rigid* one -- which a finite iteration budget cannot enforce. The
#: material stops responding to further increases in E, and the error is in
#: the dangerous direction: a stiff part comes out too soft.
#:
#: Measured on the 80mm cantilever at nu=0.45, agreement with 1/E scaling
#: against the softest material in the set:
#:
#:     modulus gap    2.2x   8.6x    58x    377x
#:     agreement      0.98   0.90   0.63    0.20
#:
#: At 377x (TPU 95A at 26 MPa against Ecoflex 00-30) the tier reports five
#: times the deflection linear theory gives. Silicones live below this and
#: are fine; rigid plastics do not and are not. The threshold is approximate
#: and depends on element size and timestep as well as modulus, since what
#: actually matters is `mu*V*dt^2` -- treat it as a flag, not a cliff.
TIER1_STIFFNESS_CEILING = 1.0e6

#: How far the peak-displacement node may sit from its own neighbours before
#: the peak stops being a feature of the field and becomes a single spike.
#:
#: `max_displacement` is this tool's headline number and `sim.compare` ranks
#: materials by it, so a peak that is one incoherent node quietly becomes a
#: ranking. That is not hypothetical: two sessions of this project's own
#: conclusions about pressure accuracy were drawn from a global maximum that
#: turned out to be 30x the coherent signal.
#:
#: The measure is the largest distance between a node's displacement and the
#: mean of its topological neighbours, over the peak displacement. A smooth
#: field keeps it small; a spike does not. Measured:
#:
#:      cantilever, bending (trusted)        0.129
#:      cube, pressure, grid-aligned          0.110
#:      shell, pressure, stair-stepped cavity 1.061
#:
#: The last one exceeds 1.0 — the worst node moves further from its
#: neighbours than the entire peak displacement. Note the middle row: a
#: grid-aligned pressure solve is perfectly coherent, so this is not about
#: pressure. It is about a stair-stepped curved boundary, which is why the
#: check measures the field instead of guessing from the load type.
PEAK_COHERENCE_LIMIT = 0.5

#: Fewest tetrahedra a pressure-loaded node may belong to before its
#: displacement stops meaning anything.
#:
#: This is the *cause* behind `PEAK_COHERENCE_LIMIT`, not another symptom. On
#: a stair-stepped cavity the worst-behaved nodes are slivers: every one of
#: the eight largest deviations on a pressurised shell belonged to exactly
#: **2** tetrahedra, against a median of 16, and all eight were
#: pressure-loaded. The worst 5% of nodes were **100%** pressure-loaded
#: against a 16% baseline. The peak-displacement node — the value
#: `max_displacement` reports and `sim.compare` ranks by — was one of them.
#:
#: A node on two tets receives its full share of `P * A * n` with almost no
#: material to resist it. Tier 2 constrains it through a global energy
#: minimisation and stays coherent on the same mesh; Tier 1 projects
#: positions by mass and flings it.
#:
#: `largest_face_connected_component` does not catch these — a sliver node
#: can be perfectly face-connected.
MIN_LOADED_VALENCE = 4

#: What Tier 1 does to a *pressure*-driven deflection, measured against a
#: closed form on a spherically symmetric problem.
#:
#: **This constant previously said `(2.0, 4.4)` — "over-predicts" — and that
#: was wrong in both sign and substance.** It came from
#: `SolveResult.max_displacement`, a global maximum over every node. On a
#: stair-stepped cavity that maximum is a single noisy node, not the
#: coherent expansion the closed form describes.
#:
#: The right measure is the mean *radial* displacement of the cavity's
#: boundary nodes, since for a sphere the exact displacement is purely
#: radial. On a shell with its outer surface fixed, where
#: `u(a) = C1 (a - b^3/a^2)` is exact:
#:
#:      resolution              10       12
#:      Tier 1 radial mean     0.13x    0.09x
#:      Tier 1 node scatter    0.039    0.043   <- exceeds its own mean
#:      Tier 1 non-radial rms  0.075    0.068   <- must be ZERO by symmetry
#:      Tier 2 radial mean     0.82x    0.79x
#:      Tier 2 non-radial rms  0.012    0.011
#:
#: So Tier 1 does not over-predict; it **under**-predicts by roughly 8-11x,
#: and worse than that, its cavity motion is **not coherent**: the
#: node-to-node scatter is larger than the mean, and most of the movement is
#: sideways on a problem where sideways displacement is exactly zero. The
#: direction now agrees with the bending band and with a direct bulk test,
#: where Tier 1 resists volumetric strain about 13x too strongly.
#:
#: Tier 2 on the same mesh and boundary conditions is coherent and lands at
#: 0.79-0.82x.
#:
#: **The shortfall narrows sharply with resolution** — see
#: `TIER1_PRESSURE_BY_RESOLUTION`. This range is a resolution 10-12 figure;
#: at 16 the same symmetric setup reaches 0.45-0.48x. Still an under-
#: prediction of roughly 2x, but not the 8-11x this pair alone implies.
#:
#: **These values do not reproduce from the setup described above.** Rebuilt
#: at resolution 12 — anchored outer surface, internal pressure, mean radial
#: displacement of the cavity nodes, exactly as this docstring specifies —
#: Tier 1 reads **0.7572** by the band mean and **0.5920** per node in the
#: material band, against the 0.09 recorded here. Tier 2 on the same mesh
#: reads 1.3169 and 1.2052 against the recorded 0.79-0.82. Both are out, and
#: Tier 1 by 8.4x.
#:
#: The description is therefore missing something that mattered — a different
#: cavity-node selection, resolution 10 rather than 12, another material, or
#: another pressure. Until that is identified, treat this pair as **not
#: independently reproducible**: it is quoted in a runtime warning on every
#: pressure solve, where it may be overstating Tier 1's error by roughly an
#: order of magnitude. The warning has been softened accordingly. What is not
#: in doubt is the *direction* — every method tried under-predicts against the
#: closed form — and `TIER_SCATTER_ON_ONE_MESH`, which is a controlled
#: within-run comparison and does not depend on this figure at all.
TIER1_PRESSURE_UNDERPREDICTION = (0.09, 0.13)

#: Per-node scatter (sd over mean) of the two tiers on **one** mesh.
#:
#: Five sessions failed to explain Tier 1's per-node pressure scatter: rigid
#: drift (1.0% of variance), effective geometry (refuted by volume), node
#: valence (collinear with radius at +0.953, so untestable on this geometry),
#: and the extrapolated nodes (excluding them is a selection effect). Each of
#: those asked what was wrong with the *measurement*. The remaining question
#: was whether the faceted mesh itself produces the scatter — and the second
#: solver answers it without needing a better mesh.
#:
#: Identical mesh (3312 tets), identical cavity nodes, identical boundary
#: conditions, identical load, identical scoring:
#:
#:      tier     n     mean       sd   sd/mean   non-radial    sec
#:      1       60   0.5920   0.6217      1.05        1.740    144
#:      2       60   1.2052   0.1762      0.15        0.247      4
#:
#: **Tier 2 is 7.2x tighter and 7.0x more coherent on the same nodes**, so the
#: mesh does not produce the scatter and neither does the scoring. It is
#: Tier 1's position projection. Tier 1 and Tier 2 fail differently by
#: construction — XPBD projects positions by mass, Tier 2 minimises a global
#: energy — which is what makes this a test rather than a repetition.
#:
#: Note Tier 2 sits **above** 1.0 here, over-predicting by 21% per node. That
#: is its own open question and is not evidence against the comparison, which
#: is about scatter rather than mean.
TIER_SCATTER_ON_ONE_MESH = {"tier1": 1.05, "tier2": 0.15}

#: Tier 1's cavity growth as a fraction of the closed form, by mesh
#: resolution, on the spherically symmetric setup (outer surface anchored via
#: `Selector("sphere", {..., "outside": True})`, internal pressure, measured
#: as the mean radial displacement of the cavity nodes):
#:
#:      resolution      10       12       16
#:      fraction       0.13x    0.09x    0.45-0.48x
#:
#: The 16 figures are 20 kPa and 2 kPa on an 8052-tet shell; the 20 kPa row
#: hit a 60-step cap without resting, so it is a lower bound.
#:
#: **The motion is still not coherent at 16.** Non-radial rms runs 2.4-3.6x
#: the radial mean, on a problem where non-radial displacement is exactly
#: zero, and node-to-node scatter is 1.15-1.46x the mean. A finer mesh moves
#: the average toward the closed form without making any individual node's
#: displacement meaningful.
TIER1_PRESSURE_BY_RESOLUTION = {10: 0.13, 12: 0.09, 16: (0.4516, 0.4818)}

#: A radius band is not a surface, and this is what that costs.
#:
#: The pressure benchmarks select "the cavity" as `radius < inner + 1.0` and
#: "the outer surface" as `radius > outer - 1.0`. Those are **bands**, and
#: they contain interior nodes. `u(r)` is not flat across a band — in the
#: anchored-outer case it falls to exactly zero at `b` — so a band mean
#: averages materially different true answers and then scores the result
#: against `u(a)`, a single one of them:
#:
#:      r mm      14.00   14.25   14.50   14.75   15.00
#:      u(r)     100.0%   93.8%   87.8%   82.1%   76.7%   of the surface value
#:
#: A node 1 mm into the wall genuinely moves 76.7% as far as one on the
#: surface, so the band mixes displacements differing by 23%. Score per node
#: against `u(r_i)` at that node's own rest radius, not a band mean against
#: `u(a)` — `sim.closed_form.score_shell` does this.
#:
#: **The direction of the resulting bias is up, not down.** This constant
#: originally said the band "biases the mean **down**", reasoning that the
#: extra nodes sit outward in the wall where `u` is smaller. They do not: the
#: band's nodes are centred at radius 13.616, mostly *inside* 14, where `u` is
#: **larger**. The arithmetic above was right and the population it was
#: attached to was wrong. Measured rather than reasoned — see
#: `BAND_MEAN_BIAS_ON_EXACT_FIELD`.
PRESSURE_BAND_DISPLACEMENT_DROP = 0.767

#: What the band-mean recipe returns when handed the **exact analytic field**.
#:
#: A correct scorer must return 1.0 on the exact solution. Feeding both the
#: closed-form displacement at every node — no solver involved, so nothing can
#: inherit a solver's error — `sim.closed_form.score_shell` returns 1.000000
#: (sd 2.3e-14) and is linear (half the field scores 0.500000), while the band
#: mean returns **1.1202**. That 12.0% is the recipe's bias, measured.
#:
#: **It is not a constant you can divide out.** On the real 2 kPa solve the
#: same comparison gives 1.0608, because the bias depends on how the measured
#: field is distributed across radii and the solver's field is not the exact
#: one. Recorded figures are overstated by somewhere in this range; there is
#: no single factor that corrects them.
#:
#: Corrected where it has been measured: Tier 1 at resolution 16, symmetric
#: BC, 2 kPa reads **0.4542 per node** against the 0.4818 recorded in 2.9.
#:
#: **And the per-node scatter is larger than the mean** — sd 0.5061 on a mean
#: of 0.4542, 111% of it, across 398 nodes. Averaging first concealed that.
#: The band mean was not merely biased, it was reporting a central value for a
#: distribution that has no useful centre, which is the same failure as the
#: 35x pole-to-pole spread in `CLAMPED_SHELL_POLAR_SPREAD`.
BAND_MEAN_BIAS_ON_EXACT_FIELD = 1.1202

#: Two corrections that looked real and are not. Recorded because both are
#: easy to re-derive and each would have shifted published numbers.
#:
#: **"The mesh is not the nominal shape."** Mean node radii in the bands above
#: come out at 13.616 and 20.511 against a nominal 14 and 20, implying an
#: effective wall of 6.9 mm rather than 6.0 and a closed form 1.170x the one
#: in use — a 17% systematic under every ratio in 2.6-2.9.
#: **Refuted by volume**, which is the invariant that does not care how nodes
#: are sampled: summing tet volumes gives 22134.8 mm^3 against a nominal
#: 22016.3 (**1.005x**) at resolution 16, and 0.980x at 12. The meshed body
#: *is* the nominal body. The band mean simply is not a surface radius — the
#: same defect `PRESSURE_BAND_DISPLACEMENT_DROP` describes. Solving the outer
#: radius from the volume instead gives 19.839 mm and a correction of
#: **1.045x**, which is the figure that survives.
#:
#: **"The incoherence is a rigid drift."** A rigid translation registers as
#: non-radial rms 0.82x its own magnitude with a radial mean of zero, so it
#: mimics incoherence exactly while contributing nothing to the quoted number.
#: **Refuted by decomposition**: the cavity's rigid translation is 0.0027 mm
#: and explains **1.0%** of the displacement variance; removing it moves
#: non-radial rms from 2.39x to 2.37x the radial mean. Tier 1's incoherence
#: under pressure is genuine per-node scatter and remains unexplained.
REFUTED_PRESSURE_CORRECTIONS = {"effective_geometry": 1.170,
                                "rigid_drift_variance": 0.010}

#: What a non-symmetric support does to a comparison against a *spherical*
#: closed form, measured on the shell used throughout 2.6-2.8.
#:
#: That setup anchored the sphere with a `FixedSupport` box across its bottom
#: (z < -18 on a 20 mm radius) and scored the mean outer growth against Lame.
#: Lame assumes spherical symmetry; a box on one side is not that, and the
#: closed form does not describe the clamped problem at all.
#:
#: The damage is not subtle, and it does not look like damage:
#:
#:      polar angle      0-30    30-60   60-90   90-120  120-150  150-180
#:      ratio, 20 kPa   2.089    1.804   1.402    0.868    0.316    0.059
#:      ratio,  2 kPa   1.891    1.549   1.204    0.728    0.216    0.028
#:
#: A 35x pole-to-pole spread at 20 kPa and 68x at 2 kPa, whose **mean lands at
#: 1.084 and 0.921** — looking like agreement to within 10% of a closed form.
#: Non-radial rms was 0.82x the mean at 20 kPa and 1.05x at 2 kPa.
#:
#: Anchoring the whole outer surface instead collapses the spread to 2.0x and
#: 1.9x, and the ratio drops to 0.45-0.48x at both pressures — no longer
#: anywhere near 1.0. **So the near-agreement was the boundary condition, not
#: the solver.** It also removes most of the load dependence: the clamped
#: setup moved -16.1% across a 10x load change and the symmetric one +6.7%,
#: so the "crossing through 1.0" recorded in `LAME_RATIO_BY_PRESSURE` is
#: substantially an artifact of the clamp.
#:
#: The general lesson, which is why this is a constant and not a comment: a
#: closed form scores the problem it describes. Averaging over a field the
#: boundary conditions have distorted can land on the right number for the
#: wrong reason, and a mean is exactly the statistic that hides it.
CLAMPED_SHELL_POLAR_SPREAD = {20: 35.0, 2: 68.0}

#: Fractional change in the converged answer per doubling of `substeps`.
#:
#: XPBD's compliance is written `alpha/dt^2` precisely so the converged
#: equilibrium does not depend on the timestep: at convergence the multiplier
#: is `-C dt^2/alpha` and the force is `grad(C)^T lambda / dt^2`, so `dt`
#: cancels. **Measured, it does not cancel here.**
#:
#: On the 80mm cantilever at nu=0.45, iterations held at 200 so every substep
#: converges, and every run reporting `converged=True`:
#:
#:      substeps      4       8      16      32
#:      deflection  1.6132  1.4161  1.3485  1.3241
#:      change            -13.9%   -5.0%   -1.8%
#:
#: Holding substeps at 32 and doubling *iterations* instead moves it -1%
#: (1.3347 -> 1.3213). **That was read as ruling out under-iteration, and it
#: does not** — it probes the arm that is already converged. `alpha_tilde =
#: alpha/sub_dt^2` is *largest* at 32 substeps, so that per-substep problem
#: is the softest and easiest one in the sweep. Repeating the same test at
#: **4** substeps, where the per-substep constraint is stiffest, moves the
#: answer 10% (2.4414 -> 2.1897 going 200 -> 400 iterations) and it is still
#: falling. See the iteration sweep below.
#:
#: **The changes shrink and the sequence converges**: run through
#: `convergence_study` it reports `converged=True`, monotone, order **1.47**,
#: extrapolating to **1.3103**.
#:
#: That was read as substep count behaving like a *time-discretisation
#: parameter*, exact only as `sub_dt -> 0`. The iteration sweep below says
#: otherwise: the sequence converges in substeps largely because the
#: low-substep entries are the under-converged ones, and giving them more
#: iterations moves them toward the high-substep answer rather than the two
#: meeting somewhere in between. Running a convergence study over substeps
#: at a *fixed* iteration count therefore measures the two effects together.
#:
#: **Practical exposure is much smaller than the headline.** The -13.9% is
#: the 4->8 doubling and no preset uses it: `preview` runs 16 substeps and
#: `accurate` 32. Against the extrapolated limit, `preview` is **2.9%** out
#: and `accurate` **1.1%** — so the tier used for considered work is within
#: about one percent of its own timestep-converged answer.
#:
#: Preset-to-preset the measured gap is ~5% (1.4119 vs 1.3347), but only
#: ~1.8% of that is the substeps: the presets differ in iteration count too
#: (12 against 25), and the rest is that. Quoting the raw per-doubling
#: figure alone would badly overstate what anyone meets.
#:
#: Ruled out by measurement rather than argument: it is not truncation (a
#: 15x longer step budget gives bit-identical answers, all converged), not
#: total work (the spread persists at constant `substeps x iterations`), and
#: not the per-substep damping (removing it does not remove the spread,
#: though it does make the sequence non-monotone, which suggests the scheme
#: leans on that damping for stability more than the formulation admits).
#:
#: **Consequence for callers:** two solves are comparable only at equal
#: substeps. `SolveResult.substeps` carries it for that reason, and the
#: quality presets differ in substep count, so `preview` and `accurate`
#: answers are not interchangeable -- which is the measured basis for the
#: guard `compare_materials` already applies.
#:
#: **The recorded suspect was wrong, and the derivation says why.** That
#: suspect was that `lambda` resets every substep, discarding accumulated
#: constraint force. Resetting `lambda` per substep is standard XPBD — it is
#: a per-timestep multiplier — and more to the point the fixed point does not
#: care. At an exact fixed point of `step()` the velocity leaving each
#: substep is zero, so
#:
#:      v1    = a * sub_dt * (1 - damping)
#:      Delta = -v1 * sub_dt = -a * (1 - damping) * sub_dt^2
#:
#: is the correction the constraints must supply. With the inner solve
#: converged, `lambda = -C sub_dt^2/alpha` and `Delta = M^-1 grad(C) lambda`,
#: so equating the two gives
#:
#:      f * (1 - damping) = grad(C) * C / alpha
#:
#: in which **`sub_dt` has cancelled exactly**. The formulation is therefore
#: substep independent *at a converged fixed point*, whatever `lambda` does
#: between substeps, and the measured dependence has to be a convergence
#: deficit rather than a defect in the scheme.
#:
#: **The derivation is confirmed by measurement.** It predicts that removing
#: damping (0.02 -> 0) multiplies the answer by `1/0.98 = 1.0204` at *every*
#: substep count, since damping enters once and not once per substep — the
#: alternative, `1/0.98^n`, would give 1.18 at 8 substeps and 1.91 at 32.
#: With rest actually required:
#:
#:      substeps   d=0.02              d=0                  ratio
#:       8         2.4749 (65 steps)   2.5243 (235 steps)   1.0200
#:      16         2.0814 (45 steps)   2.1234 (390 steps)   1.0202
#:
#: against 1.0204 predicted — and, decisively, **the same ratio at both
#: substep counts**, which is what "applied once" means. Compounding would
#: have given 1.18 and 1.38. So the fixed point really is
#: `f(1-damping) = grad(C)C/alpha` and `sub_dt` really does cancel in it.
#:
#: **That measurement only worked once rest was required, which is the whole
#: lesson.** The same comparison at a 60-step budget gave **0.956 at 8
#: substeps and 1.316 at 32** — matching neither candidate and disagreeing in
#: direction with itself. Undamped runs need 235 steps to settle against 65
#: damped at 8 substeps, and **390 against 45** at 16: removing damping costs
#: nearly an order of magnitude in settling time, so a budget that suffices
#: for one arm silently truncates the other and the ratio then describes two
#: different transients.
#:
#: The same contamination sank the attempt to identify *which* convergence is
#: at fault.
#:
#: **It is the inner constraint solve, and the asymmetry is the proof.** Re-run
#: with rest *required* on every arm rather than assumed (the earlier attempt
#: compared a settled 16-substep run against a 4-substep one that never
#: reached rest, mixing inner-solve error with an unsettled transient):
#:
#:      iterations   sub=4               sub=16              spread
#:         50        4.8013 rest@105     2.0814 rest@45      130.68%
#:        200        2.4414 rest@80      1.9671 rest@50       24.11%
#:        400        2.1897 rest@75      1.9668 rest@55       11.33%
#:        800        2.0704 rest@70      1.9682 rest@45        5.19%
#:
#: The spread roughly halves with each doubling of the iteration budget and
#: shows no sign of a floor. The 800-substep=16 run was originally skipped
#: as unnecessary -- it had stopped moving at 200 -- and its settled 1.9668
#: reused, giving 5.27%. It was then run anyway and came back 1.9682, so the
#: reuse was sound to 0.07% and the real figure is 5.19%.
#:
#: `sub=16` is stationary by 200 iterations — 1.9671 to 1.9668, a change of
#: 0.015% — while `sub=4` is still moving at 400 (2.4414 to 2.1897, 10%).
#: **Every bit of the spread reduction is the low-substep arm catching up.**
#: The two are not converging toward each other from opposite sides; one has
#: arrived and the other is still walking.
#:
#: The mechanism follows from the compliance. `alpha_tilde = alpha/sub_dt^2`
#: *grows* with substep count, so more substeps means a **softer,
#: better-conditioned per-substep constraint** that Gauss-Seidel resolves
#: quickly. Few substeps means a stiff per-substep problem where the same
#: iteration budget gets nowhere near the fixed point.
#:
#: **So substeps and iterations are not independent knobs.** Lowering
#: substeps to save work needs *more* iterations, not the same number, and
#: the "substep dependence" measured at a fixed iteration count is largely
#: this coupling rather than a property of the timestep.
#:
#: What is *not* established: that the spread goes to exactly zero. `sub=4`
#: had not converged even at 400 iterations, so the residual 11.33% is an
#: upper bound on any genuine time-discretisation floor, not a measurement
#: of one.
#:
#: One methodological note, because it nearly produced a wrong answer here:
#: an earlier sweep held `substeps x iterations` constant to control for
#: total work, which *confounded* the variables — raising substeps lowered
#: iterations per substep. It produced a clean monotone trend and an
#: order-0.74 convergence estimate that described two things moving at once.
#: The numbers above come from holding iterations fixed and high.
SUBSTEP_SENSITIVITY = 0.12

REST_WINDOW = 12
REST_REL_TOLERANCE = 1e-3

#: How the material constraints are projected each iteration.
#:
#: ``"colored"`` groups tets so no two in a group share a vertex and applies
#: each group as one batch — Gauss-Seidel across groups, and the only mode
#: with an XLA kernel. ``"jacobi"`` projects every tet from the same input
#: state and scatter-adds the corrections, which makes the sweep independent
#: of the order tets are visited in.
#:
#: That order-independence is the reason to reach for Jacobi: it is what a
#: signed quantity on a symmetric part needs, since a sequential sweep is not
#: mirror-symmetric. It costs the JAX backend — see the fallback in
#: `XPBDSolver.__init__`.
PROJECTIONS = ("colored", "jacobi")

#: Jacobi under-relaxes every constraint by `1/max_valence` so the
#: simultaneous corrections arriving at a shared node cannot overshoot. The
#: relaxation multiplies `delta`, before lambda takes it, which keeps lambda
#: and the positions on XPBD's `x - x_pred = W @ lambda` — so the equilibrium
#: is the colored path's. Each sweep then does `1/max_valence` of a colored
#: sweep's work, and matching it needs that many times the iterations.
#:
#: Measured on a 60x20x20 beam, max valence 24, as a ratio to the colored
#: answer:
#:
#:      iterations   20      100     400
#:      ratio        5.43    1.64    1.019
#:
#: So `preview`'s 12 iterations are nowhere near enough, and what comes back
#: is *smooth, converged-looking and several times too compliant* — the
#: failure this project keeps finding. `XPBDSolver` warns when the budget is
#: below the quality preset's colored iterations times `max_valence`.
#: Steps the rest detector must see before it may fire.
#:
#: **Firing at this floor is not evidence of a settled answer.** On a
#: pressurised shell every row of a substeps x iterations grid rested at
#: exactly 25 steps — this floor plus one — while spanning **5.03x to 1.03x**
#: of the Lame closed form. A row 400% wrong reported rest at the earliest
#: step it was allowed to.
#:
#: Rest means the peak deflection stopped changing across `REST_WINDOW` steps
#: within `REST_REL_TOLERANCE`. A uniformly under-converged step sequence
#: satisfies that immediately, because each step is wrong by the same amount.
#: See `MIN_USEFUL_SUBSTEPS`.
REST_MIN_STEPS = 24


class _RestDetector:
    """Has the deflection stopped changing, as opposed to momentarily paused?"""

    def __init__(
        self,
        window: int = REST_WINDOW,
        rel_tolerance: float = REST_REL_TOLERANCE,
        min_steps: int = REST_MIN_STEPS,
    ):
        self.window = max(2, window)
        self.rel_tolerance = rel_tolerance
        self.min_steps = min_steps
        self._history: List[float] = []

    def feed(self, deflection_mm: float, steps_taken: int) -> bool:
        self._history.append(float(deflection_mm))
        if len(self._history) > self.window:
            self._history.pop(0)
        if steps_taken < self.min_steps or len(self._history) < self.window:
            return False
        spread = max(self._history) - min(self._history)
        # a part that has not moved at all is at rest by definition; the
        # floor keeps the relative test from dividing by ~zero and never
        # converging on an unloaded body
        scale = max(max(self._history), 1e-6)
        return spread / scale < self.rel_tolerance

#: (substeps, iterations) per quality level, with the accuracy each reaches
#: on the uniaxial-tension benchmark in `tests/test_sim.py` (measured strain
#: vs. the analytic sigma/E, coarse mesh, elastomer moduli).
#:
#: **Those two figures are uniaxial-tension figures and do not transfer.**
#: On a pressurised part both presets are about twice as far out as the
#: annotations below suggest — see `PRESSURISED_PRESET_ERROR`. The direction
#: carries (too compliant either way); the magnitude does not.
#:
#: The levels are far apart because XPBD's convergence is steep here, not
#: because the numbers were picked for variety: dropping below "preview"
#: does not degrade gracefully, it collapses (a 12/8 setting already reads
#: ~2x too compliant, and 8/4 nearly 10x). Anything cheaper than "preview"
#: would return a plausible-looking number that is simply wrong, so it is
#: not offered.


QUALITY_LEVELS = {
    "preview": (16, 12),   # ~20% too compliant; seconds on a coarse mesh
    "accurate": (32, 25),  # ~5% of analytic; slower, for a considered check
}
DEFAULT_QUALITY = "preview"

#: How far each preset lands from the closed form **on a pressurised part**,
#: as a fraction: measured on the Lame thick-wall shell (8052 tets, outer
#: growth against the analytic 0.86142 mm), rest reached on every row.
#:
#: Roughly double the uniaxial-tension error annotated on `QUALITY_LEVELS`
#: — 45% against "~20%", 11% against "~5%". A caller sizing a pneumatic part
#: from the preset names is reading the wrong benchmark, and `preview` in
#: particular is not a 20%-class answer there.
#:
#: The 2x2 isolating each knob, since the presets move both at once:
#:
#:      substeps  iters    preset    /Lame     err     sec
#:            16     12   preview   1.4507   45.1%     139
#:            16     25             1.1432   14.3%     289
#:            32     12             1.0998   10.0%     276
#:            32     25  accurate   1.1062   10.6%     574
#:
#: **`accurate`'s cost is in its substeps; its extra iterations buy nothing
#: here.** Raising substeps helps at both iteration counts (45.1%->10.0% and
#: 14.3%->10.6%), but at 32 substeps raising iterations 12->25 does not: 10.0%
#: to 10.6%, a difference the wrong way and well inside what a run terminated
#: by a relative rest tolerance resolves. It costs 2.1x the wall clock for it.
#:
#: So on a pressurised part `(32, 12)` is the whole of `accurate` for half the
#: time. That is one shell at one resolution, which is why it is recorded here
#: rather than made a preset — but it is the opposite of what the beam grid on
#: `MIN_USEFUL_SUBSTEPS` suggested, where iterations largely substituted for
#: substeps.
#:
#: **RETRACTED as a distance from a closed form.** These were measured with a
#: `FixedSupport` box clamping one side of the sphere, which is not the
#: spherically symmetric problem Lame describes — see
#: `CLAMPED_SHELL_POLAR_SPREAD`. The underlying growth figures are
#: reproducible, and the *relative* comparison between solver settings on the
#: identical geometry still says something about the solver. But "45% from the
#: closed form" does not: the field varies 35x across the sphere and its mean
#: only happens to land near 1.0. Anchor the whole outer surface before
#: quoting any number here as accuracy.
PRESSURISED_PRESET_ERROR = {"preview": 0.451, "accurate": 0.106}

#: The ratio to the Lame closed form is **not a property of the solver
#: setting — it is a function of the load**, and every corner measured sweeps
#: through 1.0. `(substeps, iterations)` -> {pressure kPa: ratio}, same shell
#: (8052 tets), rest reached on every row:
#:
#:      corner        2 kPa    20 kPa    change   strain at 2 kPa
#:      (8, 100)     0.8297    1.0288    -19.4%             0.36%
#:      (32, 12)     0.9226    1.0998    -16.1%             0.40%
#:
#: **Agreement that sweeps through 1.0 as the load varies is two errors
#: cancelling, not accuracy.** `(8, 100)`'s 1.0288 was the best number in the
#: whole record and reproduced to four figures across three runs — and it is
#: simply where that corner crosses. Reproducibility says nothing about which
#: side of the crossing you are on.
#:
#: **The ranking reverses with the load**, which is the practical harm: at
#: 20 kPa `(8, 100)` is nearer the closed form than `(32, 12)` (2.9% against
#: 10.0%), and at 2 kPa it is further (17.0% against 7.7%). "Which setting is
#: most accurate under pressure" has no answer that does not name a pressure.
#:
#: Note which end is trustworthy. Lame is a **small-strain linear** solution,
#: so it is most valid at 2 kPa (0.4% strain) and least at 20 kPa (4.4%).
#: At the pressure where the closed form is actually in its domain, Tier 1
#: **under**-predicts growth by 8-17% — the flattering agreement sits where
#: the target is least entitled to be believed. Note also that this is the
#: opposite sign to `QUALITY_LEVELS`' "too compliant", which is a
#: uniaxial-tension reading: under pressure the direction itself depends on
#: the load.
#:
#: **Largely explained since: the crossing is mostly the clamp.** These rows
#: use the box-supported shell, and re-anchoring the whole outer surface
#: leaves the ratio at 0.4516 (20 kPa) and 0.4818 (2 kPa) — never near 1.0,
#: so nothing crosses. The load dependence also drops from -16.1% to +6.7%.
#: See `CLAMPED_SHELL_POLAR_SPREAD`. What survives is the warning itself:
#: agreement that sweeps through 1.0 is a symptom, and here the cause turned
#: out to be the boundary condition rather than the solver.
LAME_RATIO_BY_PRESSURE = {
    (8, 100): {2: 0.8297, 20: 1.0288},
    (32, 12): {2: 0.9226, 20: 1.0998},
}

#: Fewest substeps worth solving at. Below this the answer is wrong by more
#: than half and no iteration count tested rescues it.
#:
#: `substeps` and `iterations` are **not independent knobs**. A larger
#: `sub_dt` makes `alpha/dt^2` smaller, the constraints stiffer, and each
#: substep's inner solve harder — so a low substep count is penalised twice,
#: once by the time discretisation and once by an inner solve it has made
#: difficult. Measured on one beam, rest required on every row:
#:
#:      iterations   n=4      n=8      n=16     n=32
#:              25   16.593   4.909    2.029    1.515
#:             100    4.776   2.003    1.527    1.339
#:
#: Quadrupling iterations moves n=4 by -71% and n=32 by -12%: the inner solve
#: is badly short at coarse substeps and nearly converged at fine ones. Both
#: presets below raise the two together, which is why they behave.
#:
#: **Every one of those rows reported `converged=True`** from the rest
#: detector. Rest means the deflection stopped changing between steps, not
#: that it is right — if each step is equally under-converged it settles at a
#: stable wrong value.
#:
#: **The error is relative and does not shrink with the load**, so a gentle
#: load is no escape. The same grid at a tenth the load reproduces every
#: relative figure to about a point:
#:
#:      quantity                 load 0.02   load 0.002
#:      spread at 25 iters           90.9%        91.3%
#:      spread at 100 iters          72.0%        71.7%
#:      iters x4 at n=4             -71.2%       -72.7%
#:      iters x4 at n=32            -11.6%       -11.0%
#:
#: Deflections track the load ratio across the whole grid — the eight cells
#: span 9.47x to 9.98x against 10x — so this is not a large-deflection
#: artifact either; the response is linear even through the badly converged
#: arms. The lowest is n=4 at 25 iterations, the arm at 28% of beam length,
#: and it is the only cell where geometry shows: the other seven sit within
#: 1.4% of each other.
#:
#: **This floor is derived from a bending part, and bending is the hard case.**
#: The same grid on a pressurised thick shell, against the Lame closed form:
#:
#:      iterations   n=4      n=8      n=16     spread
#:              25   5.027x   1.574x   1.143x    78.0%
#:             100   1.161x   1.029x   1.119x    11.4%
#:
#: At 100 iterations the substep dependence has all but gone — 11.4% against
#: the beam's 72% — and the iteration sensitivity collapses far faster: -76.9%,
#: -34.6%, -2.1% against the beam's -71.2%, -59.2%, -24.7%. On a pressurised
#: part iterations largely substitute for substeps; on a bending part they do
#: not.
#:
#: **That does not license going below this floor on a pressurised part.** The
#: 1.029x at n=8 above reads like convergence and is not: it is where that
#: corner's error curve crosses 1.0 at this particular pressure. Drop the load
#: 10x and it falls to 0.830x, while n=32 at 12 iterations falls 1.100x ->
#: 0.923x — see `LAME_RATIO_BY_PRESSURE`. Both corners sweep through 1.0, and
#: which of them looks best reverses with the load. The floor stays at 16.
#:
#: That is the same asymmetry `report.TierEnvelope` records for Tier 2, which
#: reaches 0.72 of closed form in bending and 0.955 under pressure. Bending is
#: the hard mode for both tiers, for unrelated reasons.
MIN_USEFUL_SUBSTEPS = 16


def _polar_rotation(F: np.ndarray) -> np.ndarray:
    """Nearest pure rotation to each deformation gradient, via SVD.

    The sign fix matters: for an inverted element (det F < 0) the raw
    `U @ Vt` is a reflection, and treating a reflection as the rest pose
    would tell the solver the element is fine while it is inside out.
    Negating the column tied to the smallest singular value picks the
    nearest genuine rotation, so inverted elements are actively pushed
    back out instead of being locked in.
    """
    U, _, Vt = np.linalg.svd(F)
    R = U @ Vt
    flipped = np.linalg.det(R) < 0
    if flipped.any():
        U = U.copy()
        U[flipped, :, -1] *= -1.0
        R = U @ Vt
    return R


@dataclass
class SolveResult:
    positions: np.ndarray      # (n_verts, 3) deformed, in CAD units (mm)
    displacement: np.ndarray   # (n_verts, 3) from rest, in CAD units (mm)
    max_displacement: float
    iterations: int
    converged: bool
    #: Substep count this answer was produced at. Carried because the
    #: converged equilibrium depends on it -- see SUBSTEP_SENSITIVITY -- so
    #: two results are only comparable when this matches.
    substeps: int = 0
    #: How far the peak node sits from its own neighbours, over the peak.
    #: Travels with the result so a downstream ranking can see that its key
    #: is one spike. See `PEAK_COHERENCE_LIMIT`.
    peak_coherence: float = 0.0


class XPBDSolver:
    def __init__(
        self,
        mesh: TetMesh,
        bcs: List,
        dt: float = 1.0 / 60.0,
        substeps: Optional[int] = None,
        iterations: Optional[int] = None,
        damping: float = 0.02,
        projection: str = "colored",
        quality: str = DEFAULT_QUALITY,
        backend: str = "jax",
        host_check_every: int = 5,
        poisson_override: Optional[float] = DEFAULT_POISSON,
    ):
        if quality not in QUALITY_LEVELS:
            raise ValueError(f"unknown quality {quality!r}; choices: {sorted(QUALITY_LEVELS)}")
        default_substeps, default_iterations = QUALITY_LEVELS[quality]
        substeps = default_substeps if substeps is None else substeps
        iterations = default_iterations if iterations is None else iterations
        # Substeps and iterations are correctness parameters here, not
        # quality dials: XPBD's effective compliance is alpha/dt^2, so an
        # under-resolved solve is under-converged, and under-convergence
        # reads as *extra* stiffness — a plausible-looking number rather
        # than an obvious failure. Worse, the error grows with E, so
        # under-resolved materials cannot even be ranked against each other.
        # See QUALITY_LEVELS for the measured accuracy of each level.
        self.quality = quality
        self.mesh = mesh
        self.bcs = bcs
        self.dt = dt
        self.substeps = substeps
        self.iterations = iterations
        if substeps is not None and substeps < MIN_USEFUL_SUBSTEPS:
            warnings.warn(
                f"substeps={substeps} is below MIN_USEFUL_SUBSTEPS="
                f"{MIN_USEFUL_SUBSTEPS}. Measured on one beam with rest "
                "required at every point: 4 substeps gave 16.593 against "
                "1.339 at 32, and quadrupling iterations to 100 only brought "
                "it to 4.776 — still 3.6x the converged corner. `substeps` "
                "and `iterations` are coupled, because a larger sub_dt makes "
                "the constraints stiffer and the inner solve harder, so a low "
                "substep count cannot be bought back with iterations. "
                "`solve_to_rest` will still report converged=True: rest means "
                "the deflection stopped changing, not that it is right. The "
                "error is relative — a tenth the load reproduces the same "
                "spread to within a point — so a gentle load is no escape.",
                RuntimeWarning,
                stacklevel=2,
            )
        self.damping = damping
        self.poisson_override = poisson_override
        if projection not in PROJECTIONS:
            raise ValueError(
                f"projection must be one of {sorted(PROJECTIONS)}, got "
                f"{projection!r}. It was accepted silently until anything "
                "unrecognised fell through to the colored path, so a typo "
                "bought the default rather than an error."
            )
        self.projection = projection
        # The XLA kernel has no contact term, so with an obstacle present it
        # would return a perfectly smooth solve of the part passing straight
        # through it. Silently ignoring a boundary condition is the worst
        # available outcome, so contact selects the backend that implements
        # it rather than the fastest one.
        if backend == "jax" and any(isinstance(bc, (Contact, SelfContact)) for bc in bcs):
            backend = "numpy"
        # Same rule, and it was being broken. The XLA kernel projects by
        # color and has no Jacobi path at all, so `projection="jacobi"` on
        # the JAX backend ran colored and returned a *bit-identical* answer —
        # measured across two meshes and a 5x range of step counts before the
        # cause was found. A knob that silently does nothing is worse than
        # one that refuses, because the caller reads the number as evidence
        # about the setting they asked for.
        for bc in bcs:
            if not isinstance(bc, AppliedPressure):
                continue
            poor = self.underconstrained_loaded_nodes(self._resolved_pressure_selector(bc))
            if poor["count"]:
                warnings.warn(
                    f"{poor['count']} pressure-loaded nodes "
                    f"({poor['fraction']:.1%}) belong to fewer than "
                    f"{MIN_LOADED_VALENCE} tetrahedra, the worst to "
                    f"{poor['min_valence']}. A node on that few tets takes "
                    "its full share of the pressure with almost nothing to "
                    "resist it, and becomes the peak displacement without "
                    "meaning anything. Sweep `resolution` and re-check — but "
                    "note this is a *separate* test from `cavity_imbalance`, "
                    "and on a PneuNet the two conflict: every resolution that "
                    "sealed had slivers, and every one without slivers "
                    "leaked.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            if not bc.sealed_chamber:
                break

        if any(isinstance(bc, AppliedPressure) for bc in bcs):
            warnings.warn(
                "Tier 1 under-predicts pressure-driven deflection. The "
                f"recorded {TIER1_PRESSURE_UNDERPREDICTION[0]:.2f}-"
                f"{TIER1_PRESSURE_UNDERPREDICTION[1]:.2f}x does not reproduce "
                "from the setup its docstring describes (rebuilt: 0.76x by "
                "the same method, 0.59x per node), so treat it as a direction "
                "rather than a magnitude — the shortfall is real but may be "
                "far smaller than that pair implies. What is solid is that "
                "the response is not coherent — on a spherically symmetric "
                "case the node-to-node scatter exceeded the mean and most of "
                "the motion was non-radial, where the exact answer is zero. "
                "Read a pressure result as an average over many nodes, never "
                "as a single node's displacement, and use `solve_accurate` "
                "(0.79-0.82x, coherent) for a number you intend to quote. "
                "The shortfall narrows with resolution — 0.45-0.48x at 16 — "
                "but the incoherence does not: non-radial rms is still "
                "2.4-3.6x the radial mean there. If you are scoring against "
                "a symmetric closed form, anchor the whole outer surface "
                "(`Selector(\"sphere\", {..., \"outside\": True})`); a support "
                "on one side distorts the field into a 35-68x pole-to-pole "
                "spread whose mean sits near 1.0x and looks like agreement. "
                "Score per node against the closed form at that node's own "
                "rest radius: a `radius < r` band is not a surface, and "
                "averaging one mixes true displacements differing by 23%. "
                "Tier 1 remains fine for ranking and interactive preview.",
                RuntimeWarning,
                stacklevel=2,
            )
        if backend == "jax" and projection == "jacobi":
            warnings.warn(
                "projection='jacobi' has no XLA kernel, so the JAX backend "
                "would have run the colored path and returned an answer "
                "identical to projection='colored'. Falling back to the "
                "numpy backend to honour the request — this is much slower; "
                "pass backend='numpy' explicitly to silence this, or "
                "projection='colored' to keep the fast path.",
                RuntimeWarning,
                stacklevel=2,
            )
            backend = "numpy"
        self.backend = backend
        self.host_check_every = host_check_every
        self._jax_cache = None
        self._node_area_cache = None

        self.rest = mesh.vertices * MM_TO_M
        self.positions = self.rest.copy()
        self.velocities = np.zeros_like(self.rest)

        self.fixed = fixed_vertices(bcs, mesh.vertices)

        volumes = tet_volumes(self.rest, mesh.tets)
        # A negatively-oriented tet has an inverted rest state; its
        # constraint gradients point the wrong way and it explodes rather
        # than resisting. `tetrahedralize` now orients at construction, so
        # this is a fallback for a hand-built or externally supplied mesh.
        #
        # It used to write `mesh.tets` **in place**, which silently corrected
        # the caller's mesh — and therefore any later Tier 2 solve of it.
        # Same part, same pressure: 40.2mm on a fresh mesh against 1.69mm
        # once a Tier 1 solver had touched it. A solver must not edit its
        # input, so this replaces the local reference instead.
        flipped = volumes < 0
        if flipped.any():
            corrected = mesh.tets.copy()
            corrected[flipped] = corrected[flipped][:, [0, 2, 1, 3]]
            mesh = dataclasses.replace(mesh, tets=corrected)
            self.mesh = mesh
            volumes = np.abs(volumes)
        self.volumes = volumes

        self._build_rest_state()
        self._build_masses()
        self._contacts = [bc for bc in bcs if isinstance(bc, Contact)]
        self._self_contacts = [bc for bc in bcs if isinstance(bc, SelfContact)]
        self._self_contact_cache = None
        self._contact_impulse = np.zeros_like(self.rest)
        self._contact_nodes = np.zeros(len(self.rest), dtype=bool)
        self._contact_normal_cache: dict = {}
        self._build_lame()
        self._build_relaxation()

    def _build_relaxation(self) -> None:
        """Group tets into colors such that no two tets in a color share a
        vertex, so each color can be projected as one vectorized batch
        while still being true sequential Gauss-Seidel overall.

        Projecting every tet simultaneously (Jacobi) is the tempting
        vectorization, but a vertex shared by N tets then receives N
        corrections that each assume they act alone and it overshoots by
        roughly N — here vertices are shared by up to 14 tets, and the
        solve blows up to NaN. The two obvious patches both fail: averaging
        the corrections is stable but silently softens the material by the
        same factor, since the Lagrange multiplier is still solved as
        though the whole correction landed (stiffness then tracks mesh
        valence instead of E); and compensating by splitting mass across
        constraints raises the multiplier without shrinking the summed
        correction, which diverges faster still.

        Coloring avoids the tradeoff outright: within a color there are no
        shared vertices, so a batched projection is exactly what a
        one-at-a-time solver would have done, and the compliance stays the
        material's own.
        """
        n_tets = len(self.mesh.tets)
        tets = self.mesh.tets

        vertex_tets: List[List[int]] = [[] for _ in range(len(self.rest))]
        for tet_i in range(n_tets):
            for v in tets[tet_i]:
                vertex_tets[v].append(tet_i)

        color_of = np.full(n_tets, -1, dtype=np.int64)
        for tet_i in range(n_tets):
            taken = set()
            for v in tets[tet_i]:
                for other in vertex_tets[v]:
                    if color_of[other] >= 0:
                        taken.add(int(color_of[other]))
            color = 0
            while color in taken:
                color += 1
            color_of[tet_i] = color

        self.color_groups = [np.flatnonzero(color_of == c) for c in range(color_of.max() + 1)]

        # The inner loop runs substeps x iterations x colors x 2 times per
        # step — hundreds of thousands of calls on small arrays, where
        # re-deriving each color's slice by fancy indexing costs more than
        # the arithmetic. Slice once here instead.
        valence = np.bincount(self.mesh.tets.reshape(-1), minlength=len(self.rest))
        # (`inv_valence` lived here and damped the Jacobi *position* update
        # while lambda took full steps, which is what moved that path's
        # equilibrium. It is gone rather than left unused, so the same
        # per-node factor cannot be reached for again by mistake — the
        # relaxation is per tet now, on `delta`.)

        # Under-relaxation for the Jacobi path, per tet rather than per node,
        # because it multiplies `delta` — which is per tet — so that lambda
        # and the positions stay on XPBD's `x - x_pred = W @ lambda`. Taking
        # the worst (highest-valence) node of each tet keeps the total
        # correction arriving at any shared node at or below one full step,
        # which is what the averaging was there to guarantee.
        self.jacobi_relaxation = 1.0 / np.maximum(
            valence[self.mesh.tets].max(axis=1), 1)

        # See JACOBI_ITERATION_WARNING. Relaxing by 1/max_valence means a
        # Jacobi sweep does that fraction of a colored sweep's work, so the
        # honest budget scales with the mesh's worst valence. Warned rather
        # than raised: the answer is not wrong in kind, only under-converged,
        # and a caller doing a convergence study needs the small counts.
        # Keyed to the quality preset's *colored* budget, not to
        # `self.iterations` — scaling the requirement by the current setting
        # would make it recede as fast as a caller could raise it, so the
        # warning could never be satisfied.
        self.jacobi_iterations_needed = int(
            QUALITY_LEVELS[self.quality][1] * valence.max()
        ) if self.projection == "jacobi" else 0
        if self.projection == "jacobi" and self.iterations < self.jacobi_iterations_needed:
            warnings.warn(
                f"projection='jacobi' relaxes by 1/{valence.max()} (this "
                f"mesh's worst node valence), so {self.iterations} iterations "
                f"do about {self.iterations / valence.max():.2g} colored "
                f"sweeps' worth of work. Measured on a comparable beam, that "
                f"reads 5.4x too compliant at 20 iterations and 1.6x at 100 — "
                f"converged-looking and several times too soft. Raise "
                f"iterations toward {self.jacobi_iterations_needed}, or use "
                f"projection='colored' unless you specifically need the "
                f"order-independence.",
                RuntimeWarning,
                stacklevel=2,
            )

        all_idx = np.arange(n_tets)
        self.all_data = {
            "tets": self.mesh.tets,
            "jacobi_relaxation": self.jacobi_relaxation,
            "dm_inv": self.dm_inv,
            "dm_inv_t": np.transpose(self.dm_inv, (0, 2, 1)),
            "w": self.inv_mass[self.mesh.tets],
            "alpha_dev": 1.0 / np.maximum(2.0 * self.mu * self.volumes, 1e-12),
            "alpha_vol": 1.0 / np.maximum(self.lam * self.volumes, 1e-12),
            "index": all_idx,
        }

        self.color_data = [
            {
                "tets": self.mesh.tets[g],
                "dm_inv": self.dm_inv[g],
                "dm_inv_t": np.transpose(self.dm_inv[g], (0, 2, 1)),
                "volumes": self.volumes[g],
                "mu": self.mu[g],
                "lam": np.maximum(self.lam[g], 1e-12),
                "w": self.inv_mass[self.mesh.tets[g]],
                "alpha_dev": 1.0 / np.maximum(2.0 * self.mu[g] * self.volumes[g], 1e-12),
                "alpha_vol": 1.0 / np.maximum(self.lam[g] * self.volumes[g], 1e-12),
                "index": g,
            }
            for g in self.color_groups
        ]

    def _build_rest_state(self) -> None:
        t = self.mesh.tets
        p0 = self.rest[t[:, 0]]
        dm = np.stack([self.rest[t[:, i]] - p0 for i in (1, 2, 3)], axis=-1)  # (n, 3, 3)
        self.dm_inv = np.linalg.inv(dm)

    def _build_masses(self) -> None:
        # lump each tet's mass equally onto its four corners
        tet_mass = self.volumes * self.mesh.density
        mass = np.zeros(len(self.rest))
        for i in range(4):
            np.add.at(mass, self.mesh.tets[:, i], tet_mass / 4.0)
        mass = np.maximum(mass, 1e-12)
        self.inv_mass = np.where(self.fixed, 0.0, 1.0 / mass)

    def _build_lame(self) -> None:
        E = self.mesh.youngs_modulus
        nu = np.clip(self.mesh.poisson_ratio, 0.0, 0.4999)
        if self.poisson_override is not None:
            # capped, not replaced: a material that is genuinely more
            # compressible than the cap keeps its own value
            nu = np.minimum(nu, self.poisson_override)

        # The ceiling check asks "is the SOFT material too stiff for Tier 1",
        # and before declared inclusions existed it had no way to ask that: it
        # took max(E) over every element, so one deliberate insert made the
        # whole part look like a modelling mistake. A rigid inclusion raises
        # max(E) by three or four orders of magnitude BY DEFINITION — that is
        # what the user placed — so a node meaning "this region is
        # deliberately rigid" cannot ship while the first thing the solver
        # does afterwards is report it as an error.
        #
        # `is not None` rather than a truth test: an all-False mask is a mesh
        # that was asked and has no inclusions, `None` is a mesh that was
        # never asked, and only the first justifies narrowing the population.
        #
        # Still a warning about an under-resolved SOFT body, unchanged: the
        # insert itself really is solved too softly, and Tier 1 says nothing
        # about stress inside it. What that costs the interface strain is
        # `interface.py`'s subject, not this check's.
        if self.mesh.inclusion is not None and len(E):
            soft = E[~self.mesh.inclusion]
            # EVERY element inside an inclusion is not "nothing to judge", it
            # is a part with no soft material in it at all — an overmolded
            # rigid core whose skin is thinner than one grid cell masks 100%
            # of elements at every resolution. Narrowing to an empty array and
            # taking `0.0` for its peak puts the sentinel on the SAFE side of
            # the threshold, so the check silently stops firing on the stiffest
            # part it will ever see: measured 0.76 mm against a closed form of
            # 0.000146 mm, 5200x too much, converged=True, not one warning.
            # Fall back to the whole set, where the warning is not merely still
            # right but more so.
            if not len(soft):
                soft = E
        else:
            soft = E
        peak = float(np.max(soft)) if len(soft) else 0.0
        if peak > TIER1_STIFFNESS_CEILING:
            declared = (0 if self.mesh.inclusion is None
                        else int(np.count_nonzero(self.mesh.inclusion)))
            excluded = ("" if not declared else
                        f" ({declared} element{'s' if declared > 1 else ''} in "
                        "declared rigid inclusions are excluded from this "
                        "check — it is about the soft body)")
            warnings.warn(
                f"material modulus {peak / 1e6:.1f} MPa is above Tier 1's "
                f"~{TIER1_STIFFNESS_CEILING / 1e6:.0f} MPa ceiling: the solve will "
                "under-stiffen it and report too much deflection (measured 5x too "
                f"much at 26 MPa). Use Tier 2 for materials this stiff.{excluded}",
                RuntimeWarning,
                stacklevel=3,
            )
        self.mu = E / (2.0 * (1.0 + nu))
        self.lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))

    def _resolved_pressure_selector(self, bc):
        if not bc.sealed_chamber:
            return bc.selector
        # Geometry and mesh topology do not change between integration steps.
        # Scaling a pressure during animation must keep its resolved wall.
        cache = self.__dict__.setdefault('_arm_wall_selectors', {})
        key = (tuple(bc.selector.params['center']), bc.other_chamber_centers)
        if key not in cache:
            wall = bc.mesh_mask(self.mesh.vertices, self.mesh.tets)
            cache[key] = Selector('indices', {'indices': np.flatnonzero(wall), 'n_nodes': len(wall)})
        return cache[key]

    def _external_forces(self) -> np.ndarray:
        """Per-vertex external force in newtons."""
        forces = np.zeros_like(self.rest)
        verts_mm = self.mesh.vertices

        for bc in self.bcs:
            if isinstance(bc, Gravity):
                mass = np.where(self.inv_mass > 0, 1.0 / np.maximum(self.inv_mass, 1e-30), 0.0)
                direction = np.asarray(bc.direction, dtype=np.float64)
                direction = direction / np.linalg.norm(direction)
                forces += mass[:, None] * bc.magnitude * direction

            elif isinstance(bc, AppliedLoad):
                mask = bc.selector.mask(verts_mm)
                n = int(mask.sum())
                if n:
                    forces[mask] += np.asarray(bc.force, dtype=np.float64) / n

            elif isinstance(bc, AppliedPressure):
                mask = self._resolved_pressure_selector(bc).mask(verts_mm)
                if mask.any():
                    self._warn_if_cavity_is_clipped(bc, mask)
                    # Pressure pushes the solid *away from the fluid*. The
                    # surface normals point out of the solid and therefore
                    # toward the fluid — at a cavity wall, into the cavity —
                    # so the force is along the *negative* area vector. The
                    # same sign is right for external pressure. Using the
                    # positive direction collapses cavities instead of
                    # inflating them, which is backwards for every pneumatic
                    # actuator this tool exists to design.
                    area_vectors = self._node_area_vectors()[mask]
                    forces[mask] -= area_vectors * (bc.kilopascals * 1e3)

        return forces

    def _surface_normals(self, points_mm: np.ndarray) -> np.ndarray:
        field = getattr(self, "field", None)
        if field is None:
            return np.zeros_like(points_mm)
        eps = 1e-3
        grads = np.zeros_like(points_mm)
        for axis in range(3):
            offset = np.zeros(3)
            offset[axis] = eps
            plus = np.asarray(field(points_mm + offset))
            minus = np.asarray(field(points_mm - offset))
            grads[:, axis] = (plus - minus) / (2 * eps)
        norms = np.linalg.norm(grads, axis=1, keepdims=True)
        return grads / np.maximum(norms, 1e-12)

    #: A selection whose area vectors *nearly* cancel is a cavity someone
    #: meant to enclose and didn't. Below the lower bound it is closed; above
    #: the upper bound it is plainly an open face, which is a legitimate thing
    #: to pressurize. The band between them has no innocent reading.
    CLIPPED_CAVITY_BAND = (0.01, 0.5)

    def _warn_if_cavity_is_clipped(self, bc, mask: np.ndarray) -> None:
        """Flag a pressure selection that covers only part of a closed cavity.

        The area vectors over a *closed* surface sum to zero, so a sealed
        chamber feels no net force — it inflates through differential
        stiffness, not by being shoved bodily in one direction. A selector
        that clips the cavity (a box missing the chamber floor, say) leaves
        vectors that no longer cancel, and the model gets a large net force
        the real part would never feel.

        The failure is silent, convincing, and wildly out of proportion to the
        error: on a PneuNet finger a selector 1mm short of the chamber floor
        measured 8.8% unbalanced and produced a confident **+45.9mm** curl,
        against **-0.5mm** once the box enclosed the whole cavity. A hundredfold
        error from a millimetre, with nothing in the output looking wrong.
        """
        vectors = self._node_area_vectors()[mask]
        # total *area*, i.e. the sum of per-node magnitudes. Summing absolute
        # components instead inflates the denominator for every node whose
        # normal is not axis-aligned, which pushed a genuinely clipped cavity
        # below the threshold and let the artifact through silently.
        total = float(np.linalg.norm(vectors, axis=1).sum())
        if total <= 0:
            return
        imbalance = float(np.linalg.norm(vectors.sum(axis=0))) / total
        low, high = self.CLIPPED_CAVITY_BAND
        if low < imbalance < high:
            warnings.warn(
                f"pressure region {getattr(bc, 'name', 'AppliedPressure')!r} is "
                f"{imbalance * 100:.1f}% unbalanced — it looks like a cavity the selector "
                "does not quite enclose. A sealed chamber's surface cancels to zero, so the "
                "leftover applies a large net force the real part would never feel, and a "
                "sub-millimetre gap can change the answer a hundredfold. Either widen "
                "the selector to cover the whole cavity wall, or change `resolution` "
                "until `cavity_imbalance` reads zero -- refining is NOT monotonic, so "
                "a finer mesh is as likely to break the seal as to fix it.",
                stacklevel=3,
            )

    def cavity_imbalance(self, selector) -> float:
        """How far a pressure region is from enclosing a sealed cavity.

        Zero for a closed surface, because its area vectors cancel. Returned
        as a fraction of the region's total area, the same quantity the
        warning reports — but callable **before** committing to a solve.

        Two faults produce it and they need opposite fixes, which is why the
        number is worth having on its own:

        * the **selector** misses part of the cavity wall — widen it;
        * the **mesh** perforates a thin feature, because a stair-stepped
          grid keeps a cell only when its centroid is inside, so anything
          landing near a half-integer number of cells is straddled and the
          chamber vents.

        **Refining does not monotonically fix the second one.** Measured on
        a 3mm-walled PneuNet, as wall thickness in cells:

            wall/cell   1.47   1.72   1.96   2.21   2.45   2.70   2.94
            imbalance   12.8%  0.00%  0.00%  0.84%  9.99%  0.00%  0.00%

        The spikes sit near the half-integers. `resolution=40` (2.45 cells)
        is **far worse than 26** (1.72), so a caller refining "to be safe"
        can silently unseal a chamber that was sealed.

        **Do not turn that into a rule about the wall.** It is whichever
        thin feature lands badly, and on a different finger it was the
        cavity. Measured on a 96mm finger with a 3mm wall over a **4mm**
        cavity:

            wall/cell    1.46   1.95   2.19   2.44
            cavity/cell  1.95   2.60   2.92   3.25
            imbalance    0.40%  32.5%  0.84%  11.4%

        Here the wall rule is exactly inverted — 1.95 cells of wall, the
        value that sealed perfectly above, reads **32.5%** — while the
        cavity's fractional part predicts it. The two coincided on the first
        finger because its wall and cavity happened to be similar
        multiples of the cell.

        So there is no shortcut: sweep this and pick a resolution that reads
        near zero for the geometry in hand.
        """
        mask = selector.mask(self.mesh.vertices)
        vectors = self._node_area_vectors()[mask]
        total = float(np.linalg.norm(vectors, axis=1).sum())
        if total <= 0:
            return 0.0
        return float(np.linalg.norm(vectors.sum(axis=0))) / total

    def _warn_if_cavity_walls_passed_through(self, displacement) -> None:
        """Flag a pressurised chamber that has deformed further than it is
        thick, with no self-contact to stop it.

        A converged solve is not necessarily a physical one. Without a
        `SelfContact` boundary condition the chamber's own walls pass
        straight through each other, and the result is smooth, settled and
        impossible — the deformation then *saturates*, because the structure
        has stopped resisting in the way a real one would.

        Measured on a 96mm PneuNet with a **6mm** cavity: peak displacement
        **10.67mm at 5 kPa and 12.54mm at 10 kPa**. Both converged (at
        iterations 50 and 55, bit-identical at three times the step budget),
        so nothing in the convergence flag says anything is wrong. What gives
        it away is that doubling the pressure moved the peak by only 1.17x
        while the fitted curvature went *down*.

        The span is taken from the selected nodes themselves rather than
        from the geometry, so it works whatever the selector is.

        **Known false positive.** This compares the *global* peak
        displacement, which on a strongly bending part is the tip swinging
        through a rigid rotation rather than any wall meeting another. A
        long finger that genuinely bends a long way will trip it.

        It was checked rather than assumed for the case above: at 5 kPa the
        fitted curvature was 2.888e-04 1/mm, so the arc contributes about
        `L^2 * kappa / 2` = **1.3mm** of the 10.67mm peak. The other 9mm is
        local, so that finger really had walls through walls. A caller
        seeing this warning on a part that sweeps a large angle should do
        the same subtraction before believing it.
        """
        if any(isinstance(bc, SelfContact) for bc in self.bcs):
            return
        for bc in self.bcs:
            if not isinstance(bc, AppliedPressure):
                continue
            mask = self._resolved_pressure_selector(bc).mask(self.mesh.vertices)
            if mask.sum() < 4:
                continue
            selected = self.mesh.vertices[mask]
            span = float((selected.max(axis=0) - selected.min(axis=0)).min())
            peak = float(np.linalg.norm(displacement, axis=1).max())
            if span > 0 and peak > span:
                warnings.warn(
                    f"pressure region {getattr(bc, 'name', 'AppliedPressure')!r} "
                    f"deformed {peak:.2f}mm, more than the {span:.2f}mm span of "
                    "the region itself, and no SelfContact boundary condition is "
                    "present — so the chamber walls have passed through each "
                    "other. The solve still converges, and to a shape that "
                    "cannot exist: deflection saturates because the structure "
                    "has stopped resisting. Add SelfContact, or lower the "
                    "pressure until the deformation is smaller than the cavity.",
                    RuntimeWarning,
                    stacklevel=3,
                )
            break

    def underconstrained_loaded_nodes(self, selector) -> dict:
        """Pressure-loaded nodes with too few tetrahedra to resist the load.

        Returns `{"count", "fraction", "min_valence"}`. Callable *before*
        committing to a solve, like `cavity_imbalance`, because the remedy is
        the same: change `resolution` and measure again.

        **It is a separate test from sealing, and on a real part the two
        conflict.** Measured on a 48mm PneuNet, sweeping resolution:

            res          22    24    26    28    30    32    34    36    40
            imbalance   12.5% 12.8%  0.0%  0.0%  0.0%  0.0%  0.8%  0.8%  10.0%
            slivers        0     0     9    16    88   105   141   152    27

        Every resolution that seals has slivers; the only ones without
        slivers do not seal. **No setting satisfies both**, and slivers
        generally grow with refinement, because a finer staircase has more
        corners. That is a property of the grid mesher on a cavity, not a
        setting to be tuned around.

        **Pruning them does not fix the peak, and that was measured rather
        than assumed.** Dropping every tet touching a node below
        `MIN_LOADED_VALENCE`, repeatedly until none remain, on the
        pressurised shell at resolution 12:

            slivers        12  ->  0
            min valence     2  ->  6
            cavity imbalance    0.0000% both  (the seal survives)
            volume          9139.9 -> 8694.1  (-4.9% of the part)
            peak coherence  1.061 -> 0.822    (limit is 0.5)

        So the removal works on its own terms and the answer is still
        incoherent, at the price of a twentieth of the part. Valence is the
        best single predictor of a node's deviation (r = -0.689 over the
        loaded set) but explains under half the variance, and the "large
        tributary area over little material" story is not better --
        `|area|/mass` correlates at only +0.671. Do not reach for pruning;
        the route that works is Tier 2, which is coherent on the very meshes
        that defeat Tier 1.
        """
        valence = np.bincount(self.mesh.tets.reshape(-1),
                              minlength=len(self.mesh.vertices))
        loaded = valence[selector.mask(self.mesh.vertices)]
        if len(loaded) == 0:
            return {"count": 0, "fraction": 0.0, "min_valence": 0}
        poor = loaded < MIN_LOADED_VALENCE
        return {
            "count": int(poor.sum()),
            "fraction": float(poor.mean()),
            "min_valence": int(loaded.min()),
        }

    def peak_coherence(self, displacement) -> float:
        """How far the peak node sits from its own neighbours, over the peak.

        Zero for a perfectly smooth field. Above `PEAK_COHERENCE_LIMIT` the
        maximum displacement is a spike rather than a feature, and any number
        read off it — including `max_displacement`, which `sim.compare` ranks
        materials by — describes one node instead of the part.
        """
        d = np.asarray(displacement, dtype=np.float64)
        peak = float(np.linalg.norm(d, axis=1).max())
        if peak <= 0.0:
            return 0.0
        tets = self.mesh.tets
        total = np.zeros_like(d)
        count = np.zeros(len(d))
        for i in range(4):
            for j in range(4):
                if i == j:
                    continue
                np.add.at(total, tets[:, i], d[tets[:, j]])
                np.add.at(count, tets[:, i], 1)
        neighbour_mean = total / np.maximum(count, 1)[:, None]
        return float(np.linalg.norm(d - neighbour_mean, axis=1).max() / peak)

    def _nothing_is_driving_the_part(self) -> bool:
        """Is there no load, and nothing in contact, to deform this at all?

        `_external_forces` sums Gravity, AppliedLoad and AppliedPressure, and
        on an unloaded frame it is EXACTLY zero rather than nearly so —
        `animate._scaled` multiplies force, kilopascals and magnitude by 0.0,
        and those are the only terms. Contact and SelfContact are asked for
        separately because they move nodes without contributing any external
        force: an obstacle intersecting the undeformed mesh pushes it apart on
        the first step. `FixedSupport` cannot drive anything — it pins nodes to
        `self.rest` — and this repo has no prescribed-displacement condition,
        so those five plus Gravity are the complete list of things that move a
        part.

        Cheap enough to ask every time: `step()` already calls
        `_external_forces` once per iteration, so one more call per
        `solve_to_rest` is about a tenth of a percent. Measured at 0.014 ms
        against a 60-iteration solve.
        """
        if any(isinstance(bc, (Contact, SelfContact)) for bc in self.bcs):
            return False
        return not self._external_forces().any()

    def _warn_if_the_peak_is_a_spike(self, displacement) -> None:
        """Flag a peak displacement that no neighbouring node shares.

        SILENT WHEN NOTHING IS DRIVING THE PART, and that gate is the fix for a
        defect that made the solve tier's result depend on test execution
        order. An animated comparison ramps the load from zero
        (`animate.py:221` loops `range(frames + 1)` with `fraction =
        index / frames`), so its first frame solves an unloaded body whose
        displacement is pure rounding noise. `peak_coherence` is a ratio and
        therefore scale-free — the same field at 1e0 and at 1e-15 scores
        identically — so noise divided by its own peak scores whatever noise
        scores, around 1.0, and the check reported a spike on a part that had
        not moved.

        The MAGNITUDE of that noise shifts by five orders with what else is
        loaded in the process -- the same frame gives peak 7.70e-06mm in a bare
        process and 1.76e-11mm with the package imported -- and because the
        metric is scale-free the score stays above the limit either way, at
        0.53 and 0.89. Both warn, so that pair is NOT the order-dependence; it
        is why no magnitude floor works.

        What made the validation tier answer differently is this test's own two
        undeformed frames: 0.9283 and 0.7476 in the failing run, both above the
        0.5 limit, against 0.330 and 0.334 for the same two solves in the
        control run, both below it.

        (This read "Whether it fired depended on floating-point detail..."
        until 2026-09-13, directly above a pair in which both arms fire; and
        then cited 0.3301/1.0110 as one test's pair until the attribution was
        found to be disputed. PROBLEMS.md A1 carries the detail.)

        NOT A MAGNITUDE FLOOR, and not for want of trying. No absolute
        resolvable-displacement constant exists in this solver: the mesh
        diagonal times machine epsilon is 1.13e-14mm, eight orders below the
        7.70e-06mm one of those frames reaches; `REST_REL_TOLERANCE` is
        dimensionless; and `_RestDetector.feed`'s unnamed 1e-6 sits between the
        two frames above, so it would suppress one and not the other. The one
        expression that would work, `REST_REL_TOLERANCE` times the bounding-box
        diagonal at 0.0508mm, lands within 3.1x of the smallest genuine solve
        peak this test produces (0.1587mm) and would start silencing real
        spikes. Picking it would be a judgement about what "resolvable" means
        dressed as a derivation. The load is known exactly, so ask it instead.
        """
        if self._nothing_is_driving_the_part():
            return
        coherence = self.peak_coherence(displacement)
        if coherence > PEAK_COHERENCE_LIMIT:
            warnings.warn(
                f"peak displacement is not a coherent feature of the field: "
                f"the worst node sits {coherence:.2f} of the peak away from "
                f"the mean of its own neighbours, over a limit of "
                f"{PEAK_COHERENCE_LIMIT}. A smooth solve measures about 0.11-"
                f"0.13. `max_displacement` here describes one node, not the "
                f"part — average over a region instead, and note that "
                f"`sim.compare` ranks materials by exactly this number.",
                RuntimeWarning,
                stacklevel=3,
            )

    def _node_area_vectors(self) -> np.ndarray:
        """Each boundary node's tributary *area vector* (normal x area), m^2.

        Pressure is a force per unit area, so nodal force is `P * A * n`. Both
        factors must come from the *same* surface. Taking the area from this
        mesh's stair-stepped boundary while taking the direction from the
        exact SDF gradient mixes two different surfaces, and over-counts:
        an axis-aligned staircase around a sphere has 1.5x the area of the
        sphere, so the load came out about that much too high.

        Using each facet's own normal weighted by its own area fixes it
        exactly. Summed over a closed surface, `sum(A_i n_i)` depends only on
        the enclosed volume's projected extent, so the staircase and the
        smooth surface it approximates produce the *same* net pressure load —
        the stair-stepping cancels instead of accumulating.
        """
        if getattr(self, "_node_area_cache", None) is None:
            from .tetmesh import surface_faces

            faces = surface_faces(self.mesh.tets)
            tri = self.mesh.vertices[faces] * MM_TO_M
            # cross product magnitude is twice the triangle area, and its
            # direction is the facet normal — one quantity, not two
            doubled = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            nodal = np.zeros_like(self.rest)
            for corner in range(3):
                np.add.at(nodal, faces[:, corner], doubled / 6.0)
            self._node_area_cache = nodal
        return self._node_area_cache

    def step(self) -> None:
        sub_dt = self.dt / self.substeps
        forces = self._external_forces()
        accel = forces * self.inv_mass[:, None]
        # the patch accumulates over the step; the force does not
        self._contact_nodes[:] = False

        for _ in range(self.substeps):
            self.velocities += accel * sub_dt
            self.velocities *= 1.0 - self.damping
            self.velocities[self.fixed] = 0.0
            predicted = self.positions + self.velocities * sub_dt
            predicted[self.fixed] = self.rest[self.fixed]

            lambda_dev = np.zeros(len(self.mesh.tets))
            lambda_vol = np.zeros(len(self.mesh.tets))
            self._contact_normal_cache = {}   # normals hold for one substep
            # Reaction force is per substep, not cumulative. Each substep's
            # corrections are what balance that substep's applied load, so
            # summing across substeps would report the weight multiplied by
            # the substep count -- a number that changes when you change the
            # quality setting, which a force must not.
            self._contact_impulse[:] = 0.0
            for _ in range(self.iterations):
                self._solve_constraints(predicted, lambda_dev, lambda_vol, sub_dt)
                # Contact goes last in each iteration, so the material
                # constraints cannot pull a node back inside an obstacle
                # after it has been pushed out. A node resolved out of a
                # solid and then dragged back in by its neighbours reads as
                # jitter, and at a gripper's contact patch that jitter is
                # exactly where the force is being measured.
                self._project_contacts(predicted, sub_dt)
                self._project_self_contact(predicted, sub_dt)

            self.velocities = (predicted - self.positions) / sub_dt
            self.positions = predicted

    def _project_contacts(self, pos: np.ndarray, dt: float) -> None:
        """Push every node out of every obstacle, and apply Coulomb friction.

        Against an implicit surface this is almost free: `phi(x)` *is* the
        penetration depth and `grad phi(x)` *is* the contact normal, so there
        is no broad phase, no closest-triangle search, and no obstacle mesh.
        A mesh-based contact solver spends most of its time answering the
        question an SDF answers by evaluation.

        Accumulated impulses are recorded so the reaction force can be read
        back out — that number is the grip force, and it is the reason this
        exists rather than being a rendering nicety.
        """
        if not self._contacts:
            return

        # positions are metres internally; the geometry field is in mm
        points_mm = pos / MM_TO_M
        for index, bc in enumerate(self._contacts):
            phi = np.asarray(bc.obstacle.fn(points_mm), dtype=np.float64)
            inside = phi < 0.0
            if not inside.any():
                continue
            # only free nodes move; a fixed node inside an obstacle is a
            # modelling error the user has to fix, not one to silently hide
            inside &= self.inv_mass > 0
            if not inside.any():
                continue

            # Depth is re-read every iteration because it is what the
            # constraint is on, but the *normal* is cached for the substep.
            # A central-difference gradient costs six field evaluations, and
            # recomputing it inside the iteration loop made contact roughly
            # seven times the cost of the material solve it accompanies. The
            # surface a node is being pushed out of does not rotate
            # appreciably within one substep; how deep it is does change.
            normals = self._contact_normal_cache.get(index)
            if normals is None or normals.shape[0] != len(points_mm):
                full = np.zeros_like(points_mm)
                full[inside] = self._field_normals(bc.obstacle, points_mm[inside])
                self._contact_normal_cache[index] = full
                normals = full
            normals = normals[inside]
            # a node that entered contact mid-substep has no cached normal
            # yet; fall back rather than pushing it along a zero vector
            missing = np.linalg.norm(normals, axis=1) < 0.5
            if missing.any():
                idx = np.where(inside)[0][missing]
                fresh = self._field_normals(bc.obstacle, points_mm[idx])
                normals = normals.copy()
                normals[missing] = fresh
                self._contact_normal_cache[index][idx] = fresh
            depth_mm = -phi[inside]
            correction = normals * (depth_mm * MM_TO_M * bc.stiffness_scale)[:, None]

            if bc.friction > 0.0:
                # tangential motion since the substep started, opposed up to
                # the Coulomb limit. Without this a gripper slides off
                # whatever it is holding and reports zero payload however
                # well the fingers wrap.
                slid = pos[inside] - self.positions[inside]
                tangential = slid - normals * np.einsum("ij,ij->i", slid, normals)[:, None]
                mag = np.linalg.norm(tangential, axis=1)
                limit = bc.friction * np.linalg.norm(correction, axis=1)
                scale = np.where(mag > 1e-12, np.minimum(limit / np.maximum(mag, 1e-12), 1.0), 0.0)
                correction -= tangential * scale[:, None]

            pos[inside] += correction
            # impulse = m * dx / dt^2 gives the reaction force this
            # projection stood in for
            mass = np.where(self.inv_mass[inside] > 0, 1.0 / self.inv_mass[inside], 0.0)
            self._contact_impulse[inside] += correction * mass[:, None] / (dt * dt)
            self._contact_nodes[inside] = True

    def _self_contact_state(self):
        """Surface nodes, and which pairs of them are too close to count.

        Built once and cached: the *topology* does not change during a solve,
        only the positions. Recomputing adjacency each step would dominate
        the cost of the check it enables.

        The exclusion is the crux. Every surface node has neighbours nearer
        than any plausible contact thickness, so without dropping them the
        surface pushes against itself everywhere at once and the part
        inflates rather than resisting contact — a failure that looks like a
        material property, not a bug.
        """
        if self._self_contact_cache is not None:
            return self._self_contact_cache

        from .tetmesh import surface_faces

        faces = surface_faces(self.mesh.tets)
        nodes = np.unique(faces)
        index = {int(n): k for k, n in enumerate(nodes)}

        # adjacency among surface nodes, then grown `exclude_rings` times
        neighbours = [set() for _ in nodes]
        for tri in faces:
            a, b, c = (index[int(v)] for v in tri)
            neighbours[a].update((b, c))
            neighbours[b].update((a, c))
            neighbours[c].update((a, b))

        rings = max((bc.exclude_rings for bc in self._self_contacts), default=2)
        excluded = [set([k]) | n for k, n in enumerate(neighbours)]
        for _ in range(max(rings - 1, 0)):
            grown = []
            for k, near in enumerate(excluded):
                out = set(near)
                for j in near:
                    out |= neighbours[j]
                grown.append(out)
            excluded = grown

        self._self_contact_cache = (nodes, excluded)
        return self._self_contact_cache

    def _project_self_contact(self, pos: np.ndarray, dt: float) -> None:
        """Push apart surface nodes that have come within `thickness`.

        Node-based rather than node-versus-triangle, which is the honest
        limitation: it can only see contact at node resolution, so a
        thickness below the mesh's node spacing lets two surfaces pass
        between each other's samples. `SelfContact.thickness` documents that
        and the solver warns when it is set below the spacing it measured.
        """
        if not self._self_contacts:
            return
        from scipy.spatial import cKDTree

        nodes, excluded = self._self_contact_state()
        if len(nodes) < 2:
            return
        points_mm = pos[nodes] / MM_TO_M

        for bc in self._self_contacts:
            tree = cKDTree(points_mm)
            pairs = tree.query_pairs(bc.thickness, output_type="ndarray")
            if len(pairs) == 0:
                continue
            keep = np.fromiter(
                (b not in excluded[a] for a, b in pairs), dtype=bool, count=len(pairs)
            )
            pairs = pairs[keep]
            if len(pairs) == 0:
                continue

            a, b = nodes[pairs[:, 0]], nodes[pairs[:, 1]]
            delta = (pos[b] - pos[a]) / MM_TO_M
            distance = np.linalg.norm(delta, axis=1)
            # coincident nodes have no direction to separate along; nudging
            # them apart along an arbitrary axis is better than dividing by
            # zero and producing NaN positions that look like a diverged solve
            degenerate = distance < 1e-9
            direction = np.where(
                degenerate[:, None], np.array([1.0, 0.0, 0.0]), delta / np.maximum(distance, 1e-9)[:, None]
            )
            overlap = (bc.thickness - distance) * bc.stiffness_scale

            # split the correction by inverse mass so a fixed node does not
            # get pushed and its partner absorbs the whole separation
            wa, wb = self.inv_mass[a], self.inv_mass[b]
            total = wa + wb
            movable = total > 0
            if not movable.any():
                continue
            share_a = np.where(movable, wa / np.maximum(total, 1e-30), 0.0)
            share_b = np.where(movable, wb / np.maximum(total, 1e-30), 0.0)
            shift = direction * (overlap * MM_TO_M)[:, None]

            np.add.at(pos, a, -shift * share_a[:, None])
            np.add.at(pos, b, +shift * share_b[:, None])
            self._contact_nodes[a] = True
            self._contact_nodes[b] = True

    @staticmethod
    def _field_normals(obstacle, points_mm: np.ndarray) -> np.ndarray:
        """Outward unit normal of the obstacle surface, by central difference.

        Central rather than forward difference, and on a step scaled to the
        model: a one-sided gradient of an SDF is biased by half the step,
        which tilts every contact normal consistently in one direction and
        makes a symmetric grip come out asymmetric.
        """
        h = 1e-3
        grad = np.empty_like(points_mm)
        for axis in range(3):
            offset = np.zeros(3)
            offset[axis] = h
            ahead = np.asarray(obstacle.fn(points_mm + offset), dtype=np.float64)
            behind = np.asarray(obstacle.fn(points_mm - offset), dtype=np.float64)
            grad[:, axis] = (ahead - behind) / (2.0 * h)
        norms = np.linalg.norm(grad, axis=1, keepdims=True)
        return grad / np.maximum(norms, 1e-12)

    def contact_force(self) -> np.ndarray:
        """Net reaction force in newtons from every obstacle, over the last step.

        This is the grip force. Reported as a vector rather than a magnitude
        because direction is the part that tells you whether the fingers are
        squeezing the object or pushing it out of the jaws.
        """
        return self._contact_impulse.sum(axis=0)

    def contact_nodes(self) -> np.ndarray:
        """Boolean mask of nodes that touched an obstacle — the contact patch."""
        return self._contact_nodes.copy()

    def contact_force_split(self) -> dict:
        """Contact reaction split into normal and tangential parts, in newtons.

        Returns `{"normal", "tangential", "friction_demand", "nodes"}`.
        `friction_demand` is `|tangential| / |normal|`, the coefficient the
        grip is *asking* the surface for. It is the number that decides
        whether a grip holds: Coulomb says the surface can supply up to `mu`
        and no more, so a demand above the material's `mu` means the part is
        sliding, whatever the normal force is.

        Splitting matters because the total reaction alone cannot tell you
        that. A gripper squeezing hard enough to deform the object can still
        drop it, and the normal force at the moment it drops is *higher* than
        at the moment it held — so a payload figure computed from clamping
        force alone reads exactly backwards.
        """
        if not self._contacts or not self._contact_nodes.any():
            zero = np.zeros(3)
            return {"normal": zero, "tangential": zero,
                    "friction_demand": 0.0, "nodes": 0}

        points_mm = self.positions / MM_TO_M
        touching = self._contact_nodes
        impulse = self._contact_impulse[touching]

        # Sum along each node's own contact normal rather than a global
        # direction: on a curved obstacle the normals differ per node, and a
        # single averaged direction would mix normal and tangential parts
        # together, which is precisely the distinction being made.
        normals = np.zeros_like(impulse)
        for bc in self._contacts:
            phi = np.asarray(bc.obstacle.fn(points_mm[touching]), dtype=np.float64)
            near = np.abs(phi) < self._contact_normal_tolerance_mm
            if near.any():
                normals[near] = self._field_normals(bc.obstacle, points_mm[touching][near])

        along = np.einsum("ij,ij->i", impulse, normals)
        normal_part = normals * along[:, None]
        tangential_part = impulse - normal_part

        normal_total = normal_part.sum(axis=0)
        tangential_total = tangential_part.sum(axis=0)
        # magnitudes summed per node, not the norm of the sums: opposing
        # tangential forces on either side of a gripped object cancel
        # vectorially while both are still demanding friction
        normal_magnitude = float(np.abs(along).sum())
        tangential_magnitude = float(np.linalg.norm(tangential_part, axis=1).sum())
        return {
            "normal": normal_total,
            "tangential": tangential_total,
            "friction_demand": tangential_magnitude / max(normal_magnitude, 1e-12),
            "nodes": int(touching.sum()),
        }

    #: How close to the surface a node must be for its cached normal to be
    #: taken as that obstacle's. Generous, because contact is enforced by
    #: projection and a node in contact sits *on* the surface to within the
    #: correction it just received.
    _contact_normal_tolerance_mm = 0.5

    #: Below this, `friction_demand` is dominated by per-node tangential
    #: components that cancel in the vector sum but not in the magnitude sum.
    #: Measured on a block sliding on a floor: demand read 0.168 where 0.100
    #: was correct at a fifth of the slip load, and converged to exact
    #: (0.400 against 0.400) once the load was most of the way to the cone.
    #: So a demand near this value means "lightly loaded", not "nearly
    #: slipping".
    FRICTION_DEMAND_NOISE_FLOOR = 0.08

    def payload_capacity(self, gravity: float = 9.81) -> dict:
        """How much mass this grip can hold before it slides, in kilograms.

        Coulomb: the surface supplies at most `mu * N` of tangential force,
        so the holdable weight is `mu * N` and the mass is that over `g`.
        Returns `{"normal_force", "friction_demand", "capacity_kg",
        "holding", "margin"}`.

        This is the number a gripper is specced by, and it is *not* the
        clamping force. Squeezing harder raises `N` and therefore capacity,
        but only until the object deforms enough to change the contact
        geometry — and a grip can fail with the normal force at its maximum.
        `friction_demand` is what actually decides it: at or above `mu`, the
        part is sliding regardless of how hard it is being squeezed.

        Verified against the closed form on a block on a floor at mu=0.5:
        tangential reaction tracked the applied load up to the cone, then
        saturated at exactly `mu * N` (0.04355 N against 0.043555 predicted),
        while lateral drift jumped from 0.47mm to 146mm across the threshold.
        """
        split = self.contact_force_split()
        if not split["nodes"]:
            return {"normal_force": 0.0, "friction_demand": 0.0,
                    "capacity_kg": 0.0, "holding": False, "margin": 0.0}

        mu = max((bc.friction for bc in self._contacts), default=0.0)
        normal_force = float(np.linalg.norm(split["normal"]))
        demand = float(split["friction_demand"])
        return {
            "normal_force": normal_force,
            "friction_demand": demand,
            "capacity_kg": mu * normal_force / max(gravity, 1e-12),
            "holding": demand < mu * (1.0 - self.HOLDING_MARGIN),
            "margin": mu - demand,
        }

    #: Fraction of `mu` kept in reserve before a grip counts as holding.
    #:
    #: Needed because `friction_demand` **saturates**. Measured on a block on
    #: a floor at mu=0.5: demand read 0.500 at both 1.2x and 2.0x the slip
    #: load, while the block drifted 146mm and 626mm respectively. Once the
    #: surface is fully mobilised the number stops rising, so it says how
    #: close you are to the limit but not how far past it — "exactly at mu"
    #: and "sliding freely" look identical.
    #:
    #: A strict `demand < mu` therefore reported *holding* for a block that
    #: was sliding, because the saturated value lands a hair under mu in
    #: floating point. Erring toward "it will drop this" is the only safe
    #: direction for a payload figure, and being within 2% of your entire
    #: friction budget is not a hold in any engineering sense.
    #:
    #: To tell barely-holding from sliding, look at whether the part is
    #: actually moving; the demand alone cannot distinguish them.
    HOLDING_MARGIN = 0.02

    def _solve_constraints(
        self, pos: np.ndarray, lambda_dev: np.ndarray, lambda_vol: np.ndarray, dt: float
    ) -> None:
        # Deviatoric and hydrostatic are projected in separate passes over
        # the colors: the deformation gradient must be recomputed between
        # them, since the first pass moves the very positions the second
        # one's F is built from.
        for deviatoric, lagrange in ((True, lambda_dev), (False, lambda_vol)):
            if self.projection == "jacobi":
                self._apply_constraint(pos, self.all_data, lagrange, dt, deviatoric, jacobi=True)
            else:
                for cd in self.color_data:
                    self._apply_constraint(pos, cd, lagrange, dt, deviatoric)

    def _deformation_gradient(self, pos: np.ndarray, group: np.ndarray) -> np.ndarray:
        t = self.mesh.tets[group]
        p0 = pos[t[:, 0]]
        ds = np.stack([pos[t[:, i]] - p0 for i in (1, 2, 3)], axis=-1)
        return ds @ self.dm_inv[group]

    def _apply_constraint(
        self,
        pos: np.ndarray,
        cd: dict,
        lagrange: np.ndarray,
        dt: float,
        deviatoric: bool,
        jacobi: bool = False,
    ) -> None:
        t = cd["tets"]
        if len(t) == 0:
            return
        p0 = pos[t[:, 0]]
        ds = np.stack([pos[t[:, 1]] - p0, pos[t[:, 2]] - p0, pos[t[:, 3]] - p0], axis=-1)
        F = ds @ cd["dm_inv"]

        if deviatoric:
            # C = ||F - R||, zero exactly at rest and under any pure rotation.
            # Energy C^2/(2*alpha) with alpha = 1/(2*mu*V) is the co-rotational
            # shape energy mu*V*||F - R||^2.
            R = _polar_rotation(F)
            diff = F - R
            norm = np.sqrt(np.maximum(np.einsum("nij,nij->n", diff, diff), 1e-24))
            C = norm
            # R is held fixed when differentiating (the standard ARAP result:
            # the dR/dF terms cancel), so dC/dF is just the normalized residual
            dC_dF = diff / norm[:, None, None]
            alpha = cd["alpha_dev"]
        else:
            C = np.linalg.det(F) - 1.0
            f1, f2, f3 = F[:, :, 0], F[:, :, 1], F[:, :, 2]
            dC_dF = np.stack([np.cross(f2, f3), np.cross(f3, f1), np.cross(f1, f2)], axis=-1)
            alpha = cd["alpha_vol"]

        # chain rule through F = Ds @ Dm_inv
        grads123 = dC_dF @ cd["dm_inv_t"]
        g1, g2, g3 = grads123[:, :, 0], grads123[:, :, 1], grads123[:, :, 2]
        g0 = -(g1 + g2 + g3)

        w = cd["w"]  # (n, 4)
        grads = np.stack([g0, g1, g2, g3], axis=1)  # (n, 4, 3)
        denom = np.einsum("nk,nkj,nkj->n", w, grads, grads)

        index = cd["index"]
        alpha_tilde = alpha / (dt * dt)
        delta = (-C - alpha_tilde * lagrange[index]) / (denom + alpha_tilde)

        if jacobi:
            # Every tet is projected at once, so a shared vertex collects one
            # correction per incident tet and must be under-relaxed to avoid
            # overshooting. The relaxation has to be applied to `delta`
            # itself, before lambda takes it.
            #
            # It was applied to the *positions only*, and the comment claimed
            # that "only slows convergence — it does not move the fixed
            # point". It moves the fixed point. XPBD's equilibrium is
            # `x - x_pred = W @ lambda`; damping the position update alone
            # accumulates `x - x_pred = (1/valence) * W @ lambda` while
            # lambda still takes the full step, so the pair converges to a
            # state satisfying `C + alpha_tilde*lambda = 0` at positions
            # roughly `valence` times too compliant.
            #
            # Measured on a 60x20x20 beam at mean tet valence 13.7: peak
            # deflection **5.15mm against the colored path's 0.657mm**, a
            # factor of 7.8 too soft, and it **plateaus** rather than
            # converging: 7.75x at 20 iterations, 6.75x at 80, 6.53x at 320,
            # still 6.5x after 16x the work. Scaling `delta` instead
            # keeps lambda and the positions on the same relation, so the
            # equilibrium is the colored path's and the under-relaxation
            # costs only speed: the same beam goes 5.43x at 20 iterations to
            # 1.64x at 100 to **1.019x at 400**, landing on the colored
            # answer where the old path had flattened at 6.5x.
            delta = delta * cd["jacobi_relaxation"]
        lagrange[index] += delta

        corrections = w[:, :, None] * grads * delta[:, None, None]
        if jacobi:
            accumulated = np.zeros_like(pos)
            for i in range(4):
                np.add.at(accumulated, t[:, i], corrections[:, i, :])
            pos += accumulated
            return
        # no color shares a vertex, so plain indexed assignment is safe here
        # and no scatter-add is needed. Fixed vertices need no re-pinning:
        # their inverse mass is zero, so their correction is already zero.
        for i in range(4):
            pos[t[:, i]] += corrections[:, i, :]

    def _jax_state(self):
        """Build the padded, stacked arrays the compiled kernel needs. Cached
        because tracing and compiling once per solve is the whole point."""
        if getattr(self, "_jax_cache", None) is None:
            from .xpbd_jax import build_color_arrays

            self._jax_cache = build_color_arrays(
                self.mesh.tets,
                self.color_groups,
                self.dm_inv,
                self.all_data["alpha_dev"],
                self.all_data["alpha_vol"],
            )
        return self._jax_cache

    def advance(self, n_steps: int = 1) -> None:
        """Integrate `n_steps` forward in time without checking convergence.

        This is the entry point for animation: `solve_to_rest` stops as soon as
        the part settles, which is the opposite of what a motion capture wants.
        Uses the compiled kernel when available, since stepping through numpy
        takes seconds per step.
        """
        if self.backend != "jax":
            for _ in range(n_steps):
                self.step()
            return

        import jax.numpy as jnp

        from .xpbd_jax import run_steps

        c_tets, c_dm_inv, c_mask, c_alpha_dev, c_alpha_vol = self._jax_state()
        accel = self._external_forces() * self.inv_mass[:, None]
        free = (~self.fixed).astype(np.float64)

        positions, velocities = run_steps(
            jnp.asarray(self.positions), jnp.asarray(self.velocities), jnp.asarray(self.rest),
            jnp.asarray(accel), jnp.asarray(self.inv_mass), jnp.asarray(free),
            c_tets, c_dm_inv, c_mask, c_alpha_dev, c_alpha_vol,
            self.dt, self.damping, self.substeps, self.iterations, n_steps,
        )
        self.positions = np.asarray(positions)
        self.velocities = np.asarray(velocities)

    def _solve_to_rest_jax(self, max_steps: int, tolerance: float) -> SolveResult:
        import jax.numpy as jnp

        from .xpbd_jax import run_steps

        c_tets, c_dm_inv, c_mask, c_alpha_dev, c_alpha_vol = self._jax_state()
        accel = self._external_forces() * self.inv_mass[:, None]
        free = (~self.fixed).astype(np.float64)

        positions = jnp.asarray(self.positions)
        velocities = jnp.asarray(self.velocities)
        rest = jnp.asarray(self.rest)

        # Convergence is checked on the host, so the steps are run in
        # batches: every step would mean a device sync per step (throwing
        # away the speedup), and all of them at once would waste work after
        # the solve has already settled.
        batch = max(1, min(self.host_check_every, max_steps))
        # this backend only samples once per batch, so the window is set in
        # samples such that it still spans at least REST_WINDOW steps and
        # both backends judge rest over a comparable stretch of time
        samples = max(3, -(-REST_WINDOW // batch))
        detector = _RestDetector(window=samples, rel_tolerance=tolerance)
        vertices = jnp.asarray(self.mesh.vertices)
        converged = False
        done = 0
        while done < max_steps:
            n = min(batch, max_steps - done)
            positions, velocities = run_steps(
                positions, velocities, rest, jnp.asarray(accel), jnp.asarray(self.inv_mass),
                jnp.asarray(free), c_tets, c_dm_inv, c_mask, c_alpha_dev, c_alpha_vol,
                self.dt, self.damping, self.substeps, self.iterations, n,
            )
            done += n
            peak = float(jnp.linalg.norm(positions / MM_TO_M - vertices, axis=1).max())
            if detector.feed(peak, done):
                converged = True
                break

        self.positions = np.asarray(positions)
        self.velocities = np.asarray(velocities)
        positions_mm = self.positions / MM_TO_M
        displacement = positions_mm - self.mesh.vertices
        return SolveResult(
            positions=positions_mm,
            displacement=displacement,
            max_displacement=float(np.linalg.norm(displacement, axis=1).max()),
            iterations=done,
            converged=converged,
            substeps=self.substeps,
        )

    def solve_to_rest(
        self, max_steps: int = 120, tolerance: float = REST_REL_TOLERANCE
    ) -> SolveResult:
        """Run until the mesh stops moving — the quasi-static deflection an
        interactive viewport wants, rather than an animation.

        `tolerance` is *relative*: the peak deflection must vary by less than
        this fraction of itself across a window of steps. See `REST_WINDOW`
        for why it is neither absolute nor measured over a single step.

        Reaching rest is not the same as reaching a *physical* state — see
        `_warn_if_cavity_walls_passed_through`, which fires when a
        pressurised chamber has deformed further than the chamber is wide
        and nothing was there to stop its walls meeting.
        """
        if self.backend == "jax":
            result = self._solve_to_rest_jax(max_steps, tolerance)
            self._warn_if_cavity_walls_passed_through(result.displacement)
            self._warn_if_the_peak_is_a_spike(result.displacement)
            result.peak_coherence = self.peak_coherence(result.displacement)
            return result

        detector = _RestDetector(rel_tolerance=tolerance)
        converged = False
        step = 0
        for step in range(1, max_steps + 1):
            self.step()
            peak = float(np.linalg.norm(
                self.positions / MM_TO_M - self.mesh.vertices, axis=1).max())
            if detector.feed(peak, step):
                converged = True
                break

        positions_mm = self.positions / MM_TO_M
        displacement = positions_mm - self.mesh.vertices
        # both backends, or the warning would depend on which kernel ran
        self._warn_if_cavity_walls_passed_through(displacement)
        self._warn_if_the_peak_is_a_spike(displacement)
        return SolveResult(
            positions=positions_mm,
            displacement=displacement,
            max_displacement=float(np.linalg.norm(displacement, axis=1).max()),
            peak_coherence=self.peak_coherence(displacement),
            iterations=step,
            converged=converged,
            substeps=self.substeps,
        )


def solve(
    field,
    bcs: List,
    resolution: int = 14,
    max_steps: int = 120,
    tolerance: float = REST_REL_TOLERANCE,
    **solver_kwargs,
) -> tuple:
    """Tetrahedralize `field` and solve it under `bcs`. Returns
    `(TetMesh, SolveResult)`."""
    from .tetmesh import tetrahedralize

    mesh = tetrahedralize(field, resolution=resolution)
    solver = XPBDSolver(mesh, bcs, **solver_kwargs)
    solver.field = field  # pressure BCs need it for wall normals
    return mesh, solver.solve_to_rest(max_steps=max_steps, tolerance=tolerance)
