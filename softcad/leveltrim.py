"""The ballast that makes the attitude a part is DRAWN in an equilibrium.

**The question `waterline()` raises and does not answer.** That module reports
a horizontal separation between the centre of buoyancy and the centre of mass,
and the `waterline` route says outright that "a free body rotates until that
offset is gone, so the attitude measured here is not the one it settles into.
Every figure above describes the part as drawn, not as it will sit." That is a
true and useful refusal, and until this module it was the end of the road: the
user was told every number on the panel describes an attitude the part will not
hold, and given nothing to do about it.

The submerged case has no such gap. `buoyancy.trim()` answers the matching
question there -- what to add, how much, and how far down -- and ships as the
`ballast_trim` analysis. This is the floating analogue.

**WHY THE QUESTION IS WELL POSED WITHOUT ANY ROTATION MACHINERY.** Nothing here
rotates the part or searches for the attitude it settles into, which would be a
much larger piece of work. It asks the inverse question instead: if the drawn
attitude has no trimming moment, then the drawn attitude IS an equilibrium. So
levelling the part and making the drawing correct are the same act, and the
`metacentric height GM` the same panel already reports says whether that
equilibrium is a stable one. A zero offset with a negative GM is a part that
sits as drawn until something nudges it and then capsizes; the two numbers
answer different halves and neither substitutes for the other.

**FIRST ORDER, WITH THE RESIDUAL MEASURED RATHER THAN ASSUMED.** The closed
form is exact only if the centre of buoyancy holds still, and it does not:
ballast adds mass, mass deepens the draft, and a deeper draft on an asymmetric
hull moves B sideways -- the very quantity being cancelled. So this module
computes the closed form, RE-SOLVES the waterline at the ballasted mass, and
reports the offset that re-solve actually achieves. The number the panel quotes
is a number that was measured, not the zero the algebra asked for.

Measured on the explicit historical sponson grid in `tests/test_leveltrim.py` at resolution 96:
a 0.330886mm offset, 0.7137g at a 10mm station, and a residual of 0.094784mm --
28.6% of the original still there. That is not a rounding error and it is not
presented as one. On the current authored grid the same 10 mm station gives
0.58904 g and an offset of 0.07789 mm, or 28.36% of the original.

**AND THE FIRST-ORDER ANSWER CAN MAKE THINGS WORSE, which is why `improved` is
a field and not an assumption.** The closer the station, the more ballast the
closed form calls for, the larger the perturbation it made its own prediction
under, and the worse the prediction. On that same fixture the residual runs
28.6% of the original offset at a 10mm station, 94.4% at 3mm, 141.1% at 2mm and
167.8% at 1.68mm -- past 100%, i.e. a "levelling" ballast that leaves the part
further from level than it started. Below about 1.68mm the ballast exceeds the
part's 5.12g of reserve buoyancy and it SINKS. A route that reported the ballast
mass and stopped would have handed the user every one of those numbers with the
same confidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from .buoyancy import FRESH_WATER_KG_M3
from .fields.core import Field
from .measure import MAX_GROWTHS
from .waterline import PointBallast, Waterline, waterline

__all__ = ["LevelTrim", "level_trim"]


@dataclass(frozen=True)
class LevelTrim:
    """One part, one station, and what ballast there actually achieves."""

    #: The unballasted solve -- the part exactly as drawn.
    drawn: Waterline
    #: The solve carrying the ballast. `None` when no ballast was computed
    #: (already level, or no reachable station), and present but with
    #: `floats=False` when the ballast SANK the part.
    ballasted: Optional[Waterline]

    #: True when the drawn offset is at or below `offset_floor_mm`, so there is
    #: nothing to correct that this grid can see. Everything below is then
    #: `None` or the drawn value: a ballast figure computed from an offset
    #: indistinguishable from zero is noise with a unit on it.
    already_level: bool
    #: True when a station exists that the closed form can use -- that is,
    #: `station_mm > offset_before_mm`. False means no finite point mass
    #: anywhere in the part reaches level, the same shape of answer as
    #: `Trim.upright_feasible`.
    feasible: bool
    #: True when the ballast sank the part: at the ballasted mass the required
    #: displacement exceeds what the whole body can provide. A refusal, not a
    #: number -- and reachable, because a point ballast adds weight without
    #: adding any displacement of its own.
    sank: bool
    #: True when the measured residual is genuinely smaller than the offset it
    #: started from. NOT a formality: at close stations the first-order answer
    #: overshoots and this comes back False with a residual above 100%.
    improved: bool

    #: Where the ballast was put, mm from the centre of mass along
    #: `drawn.offset_direction`, and how far the solid reaches that way.
    #:
    #: ON THE DEFAULT PATH THE STATION NO LONGER DETERMINES THE MASS, and
    #: reporting it alone would be misleading. `_best_ballast_cell` optimises
    #: over the whole solid, so the ballast sits at its own `along_mm` rather
    #: than at `station_mm`, and the mass follows that arm: measured 0.49565g
    #: against the station form's 0.29109g on the sponson at resolution 32,
    #: 1.70x, because the chosen cell is nearer than the furthest one.
    #:
    #: (An earlier version of this comment attributed the difference to a
    #: `cos^2(theta)` factor of 0.091, "an eleven-fold difference in mass".
    #: That is the ratio at the cell #279 STOPPED choosing. The selection
    #: minimises `sin(theta)`, so `cos^2(theta)` is ~1.0 at the chosen cell on
    #: every part measured and the two forms agree there to about 1%. The real
    #: difference is the arm, not the angle.)
    #:
    #: The station is kept because a reader still wants to know how far out the
    #: ballast sits, but `along_mm` and `transverse_mm` below are what the
    #: answer is actually made of.
    #:
    #: On a SUPPLIED station the closed form still holds exactly, and
    #: `transverse_mm` is 0.0 by construction.
    station_mm: float
    station_limit_mm: float
    #: The ballast's lever arm resolved against the offset direction, mm:
    #: `along_mm` does the levelling, `transverse_mm` is what it leaves behind.
    #:
    #: THESE TWO ARE THE HONEST READOUT of a placement that is a POINT rather
    #: than a distance. Their ratio is the first-order prediction of
    #: `residual_fraction`, so a reader can see where the remaining offset
    #: comes from instead of being told a percentage with no cause attached.
    along_mm: float
    transverse_mm: float
    #: The point mass, g. `None` when already level or infeasible.
    ballast_g: Optional[float]
    #: Where it was placed, mm, in the part's own frame.
    ballast_position_mm: Optional[Tuple[float, float, float]]

    #: The offset as drawn and after the re-solve, mm. `offset_after_mm` is
    #: `nan` when the part sank -- there is no waterline to measure it at.
    offset_before_mm: float
    offset_after_mm: float

    @property
    def residual_fraction(self) -> float:
        """How much of the original offset the ballast left behind.

        Below 1.0 is an improvement, above 1.0 is an overshoot, and `nan` when
        the part sank or was already level. Reported as a fraction because the
        absolute residual means nothing without the offset it came from.
        """
        if self.already_level or self.ballast_g is None:
            return float("nan")
        if not np.isfinite(self.offset_after_mm) or self.offset_before_mm <= 0.0:
            return float("nan")
        return self.offset_after_mm / self.offset_before_mm


def _best_ballast_cell(drawn):
    """The solid cell whose ballast is predicted to leave the least offset.

    RETURNS `(position, mass_g, along_mm, transverse_mm)`, or `None` when no
    cell qualifies.

    THE CLOSED FORM. A mass `m` at `p` moves the centre of mass to
    `G + alpha*(p - G)` with `alpha = m/(M + m)`, which sweeps [0, 1) as `m`
    sweeps [0, inf) and inverts as `m = M*alpha/(1 - alpha)`. That shift of G
    is EXACT. The reported offset is a horizontal norm of a linear map, so IN
    THE FIRST-ORDER MODEL -- the one that holds the centre of buoyancy STILL --
    the offset vector after ballast is `s - alpha*u`, with `s` the horizontal
    vector from G to B and `u = horizontal(p - G)`.

    THE EXACTNESS IS IN THE G SHIFT, NOT IN THE OFFSET, and an earlier version
    of this sentence claimed otherwise. B moves when the draft does, and the
    table below measures that gap at up to two orders of magnitude.

    Minimising `|s - alpha*u|` over `alpha` gives

        alpha* = (s . u) / |u|^2        predicted residual = |s| sin(theta)

    with theta the angle between `u` and `s`. So the predicted RESIDUAL
    FRACTION is `sin(theta)` -- purely an alignment, which is why this picks
    by direction rather than by reach.

    WHY NOT THE FURTHEST CELL, WHICH IS WHAT THIS REPLACES (#279). Choosing
    the maximum projection makes the along-component cancel the offset exactly
    and leaves the TRANSVERSE component untouched, so the residual is
    identically the chosen cell's transverse-to-along ratio -- and nothing
    bounds that ratio. On `pneunet_finger` the furthest cell sits 29.3mm off
    the ray against a 9.3mm arm, so the "levelling" ballast left the part
    THREE TIMES further from level than it started, `improved` came back False,
    and the panel printed advice to move the station further out when the
    station was already the maximum. This returns 10.2% there.

    IT IS A RANKING, NOT AN ESTIMATE, AND THAT DISTINCTION IS LOAD-BEARING.
    `alpha*` minimises the FIRST-ORDER model, which holds the centre of
    buoyancy STILL -- and whether that is a good assumption depends entirely
    on the part. Historical sampled-grid measurements of predicted and re-solved residuals:

        pneunet_finger   res 24   14.20%  vs  14.04%       1.0x
        pneunet_finger   res 96    3.25%  vs   3.25%       1.0x
        closing_gripper  res 24    2.35%  vs   2.43%       1.0x
        closing_gripper  res 32    0.19%  vs   0.95%       5.1x
        closing_gripper  res 96   0.0004% vs   0.11%     290.8x
        sponson          res 24    0.61%  vs  18.61%      30.3x
        sponson          res 64    0.09%  vs  12.34%     132.6x

    IT IS NOT A PROPERTY OF THE PART, WHICH IS WHAT AN EARLIER VERSION OF THIS
    COMMENT CLAIMED. "Good on the fingers, bad on the hull" is false: the same
    `closing_gripper` reads 1.0x at resolution 24 and 290.8x at 96, worse than
    any sponson reading. What governs it is whether the ballast MOVES THE
    CENTRE OF BUOYANCY -- the quantity the model holds fixed -- and that
    depends on the part, the resolution, and how much mass the chosen cell
    needs. There is no part on which the prediction can be trusted as a value.
    The ordering is not monotone either: at
    resolution 32 this cell predicts 0.137% and measures 19.794%, while a
    longer-armed cell predicts 0.682%, five times worse, and measures 14.584%,
    a quarter better.

    SO THE PREDICTION CHOOSES AND THE RE-SOLVE REPORTS, and the cheap figure
    must never be shown to a user as the answer. It is good enough to rank
    cells, which is all the selection asks of it. Ranking by re-solve instead
    would cost one full solve per candidate -- seconds each, against 71ms for
    the whole search.

    TWO FILTERS, AND NEITHER IS A TUNED CONSTANT.

    `0 < alpha* < 1` is the range in which a POSITIVE FINITE mass exists.
    `alpha* <= 0` means the cell is on the wrong side of G -- over half of
    them, 1058 of 1896 on `pneunet_finger` at resolution 32 -- and because the
    predicted residual `|s| sin(theta)` is blind to sign, such a cell TIES
    with its mirror on the correct side. An unfiltered argmin can therefore
    return a NEGATIVE mass. `waterline()` refuses that outright -- the guard is
    there, not on `PointBallast`, which is a plain dataclass and will hold any
    number you give it -- so the failure is a raise rather than a bad answer.

    The reserve-buoyancy bound is the mass at which the part stops floating,
    `displacing_mm3 * rho_water * 1e-6 - mass_g`, in grams, strict because
    `required_mm3 >= displacing_mm3` is the sink refusal. It is DERIVED, not
    picked. It matters because the predicted residual is scale-free in the
    lever arm -- it ranks a cell 1.3mm from G identically to one 23mm away --
    so unbounded it chooses a short well-aligned arm and demands a huge mass:
    on the sponson at resolution 24 that is 7.58g against 5.00g of reserve,
    and the part sinks.

    THE UNITS OF THAT BOUND ARE A TRAP AND WERE GOT WRONG ONCE. `mass_g` is
    grams and `displacing_mm3` is cubic millimetres against a density in
    kg/m^3, so the conversion is `1e-6`; without it the bound is a million
    times too large, never binds, and silently restores the sink it exists to
    prevent.

    TIES ARE BROKEN TOWARD THE CENTRE OF MASS'S OWN HEIGHT, exactly as
    `station_point_mm` does and for exactly the same reason: `u` is
    horizontal, so with an axis-aligned `up` every solid cell in one vertical
    column has the same `alpha*` and the same predicted residual, to the bit.
    Taking the first would make the reported drill height a property of array
    order.
    """
    grid = drawn.grid
    if grid is None or grid.occupied is None:
        return None

    axis = np.asarray(drawn.up, dtype=np.float64)
    com = np.asarray(drawn.centre_of_mass_mm, dtype=np.float64)

    def horizontal(v):
        return v - np.outer(v @ axis, axis) if v.ndim == 2 else v - (v @ axis) * axis

    # `s` FROM THE TWO CENTRES RATHER THAN FROM `offset_direction`, because
    # the direction is normalised and its length is the quantity being
    # cancelled. Same vector, full precision.
    s = horizontal(np.asarray(drawn.centre_of_buoyancy_mm, dtype=np.float64) - com)
    s_norm = float(np.linalg.norm(s))
    if not s_norm > 0.0:
        return None

    solid = np.flatnonzero(grid.occupied)
    if not len(solid):
        return None
    centres = grid.centres[solid]
    u = horizontal(centres - com)
    u_sq = np.einsum("ij,ij->i", u, u)

    with np.errstate(divide="ignore", invalid="ignore"):
        alpha = np.where(u_sq > 0.0, (u @ s) / u_sq, -1.0)
        mass = np.where((alpha > 0.0) & (alpha < 1.0),
                        float(drawn.mass_g) * alpha / (1.0 - alpha), np.inf)

    reserve = (float(drawn.displacing_mm3) * float(drawn.water_density_kg_m3)
               * 1.0e-6 - float(drawn.mass_g))
    viable = (alpha > 0.0) & (alpha < 1.0) & (mass < reserve)
    if not viable.any():
        return None

    # The predicted residual, `|s| sin(theta)`, as the norm of what the
    # first-order model leaves: `|s - alpha*u|`. Written this way rather than
    # through a trig identity so it is the same expression the model is.
    left = s[None, :] - alpha[:, None] * u
    predicted = np.linalg.norm(left, axis=1)
    predicted = np.where(viable, predicted, np.inf)

    best = float(predicted.min())
    tied = np.flatnonzero(predicted == best)
    heights = np.abs(centres[tied] @ axis - com @ axis)
    chosen = tied[int(np.argmin(heights))]

    point = centres[chosen]
    arm = point - com
    along = float(horizontal(arm) @ (s / s_norm))
    transverse = float(np.linalg.norm(horizontal(arm) - along * (s / s_norm)))
    return (tuple(float(v) for v in point), float(mass[chosen]), along, transverse)


def level_trim(
    field: Field,
    resolution: int = 64,
    bounds: Optional[Tuple] = None,
    max_growths: int = MAX_GROWTHS,
    up: Sequence[float] = (0.0, 0.0, 1.0),
    water_density_kg_m3: float = FRESH_WATER_KG_M3,
    cavities_flooded: bool = False,
    station_mm: Optional[float] = None,
    offset_floor_mm: float = 0.0,
) -> LevelTrim:
    """Ballast the drawn attitude into an equilibrium, and measure the result.

    WITH NO `station_mm`, THE PLACEMENT IS CHOSEN BY SEARCH rather than by a
    rule: `_best_ballast_cell` ranks every solid cell by the offset its ballast
    is predicted to leave. The ballast goes at that cell, which is inside the
    part by construction.

    IT IS NOT THE SMALLEST BALLAST, and an earlier version of this docstring
    said it was. Taking the cell that reaches FURTHEST along the direction does
    minimise the mass -- that is what `station_limit_mm` is for -- but it says
    nothing about the transverse arm, and the transverse arm is the whole of
    the residual. The chosen cell is typically nearer, so the mass is LARGER:
    measured 0.49565g against 0.29109g on the sponson at resolution 32, 1.70x,
    and 0.33104g against 0.22788g on `closing_gripper`. That is the trade --
    more ballast, much better alignment.

    `station_mm` is still reported, because a reader wants to know how far out
    the ballast sits, but on the default path it no longer DETERMINES anything:
    `along_mm` and `transverse_mm` are what the answer is made of.

    **KG IS NO LONGER NEUTRAL, AND THAT CLAIM IS WITHDRAWN RATHER THAN
    QUIETLY DROPPED.** This module said the ballast sat "at the centre of
    mass's own height ... the choice that changes KG by nothing, so the
    ballasted GM the panel reports differs from the drawn one only through the
    displacement the added mass calls for -- one cause rather than two." The
    default placement is now a solid cell, and the solid is where it is: the
    tie-break takes the cell nearest the centre of mass's height, which gets
    within 0.27mm on the sponson but is 17.70mm LOW on `closing_gripper`,
    because that column of solid does not extend to the centre of mass's
    height at all. So the ballasted GM now differs from the drawn one through
    TWO causes, added displacement and a lowered KG, and the lowering is set by
    the part's geometry rather than chosen. A supplied station still sits at
    the centre of mass's height and still has the neutral property.

    `offset_floor_mm` is the caller's own uncertainty in the offset: an offset
    below it is indistinguishable from zero, so there is nothing to correct.
    It defaults to 0.0, which trims any offset at all.

    THE `level_trim` HANDLER LEAVES IT AT THAT DEFAULT and gates the answer
    itself, once, against the gap measured BETWEEN its two grids -- which it
    cannot pass in here, because neither solve knows what the other found. This
    docstring claimed the opposite until rule 11 measured it: the handler's
    `common` dict carries `bounds`, `water_density_kg_m3`, `up`,
    `cavities_flooded` and `station_mm`, and no floor. The parameter is for a
    caller that already knows its own uncertainty.

    TWO SOLVES, NOT ONE, and both on the same grid: the drawn part and the
    ballasted one. They must share a resolution, or the residual is a
    difference between two bodies rather than a property of one. (This cited
    #255 until rule 11 read it: #255 is about a TEST re-implementing the code
    under test, not about a resolution mismatch. The related discipline here is
    the one `Waterline.grid` exists for -- do not re-sample a second grid when
    the answer must be a property of the first.)
    """
    common = dict(bounds=bounds, max_growths=max_growths, up=up,
                  water_density_kg_m3=water_density_kg_m3,
                  cavities_flooded=cavities_flooded)
    drawn = waterline(field, resolution=resolution, **common)

    def answer(**kw):
        base = dict(drawn=drawn, ballasted=None, already_level=False,
                    feasible=False, sank=False, improved=False,
                    station_mm=float("nan"),
                    station_limit_mm=drawn.station_limit_mm,
                    along_mm=float("nan"), transverse_mm=float("nan"),
                    ballast_g=None, ballast_position_mm=None,
                    offset_before_mm=drawn.horizontal_offset_mm,
                    offset_after_mm=float("nan"))
        base.update(kw)
        return LevelTrim(**base)

    # A SINKING PART HAS NO ATTITUDE TO LEVEL. `horizontal_offset_mm` is `nan`
    # on that path, so every comparison below would be False and the route
    # would report `feasible=False` for the wrong reason -- a true statement
    # about a part whose real problem is that it does not float.
    if not drawn.floats:
        return answer()

    offset = float(drawn.horizontal_offset_mm)
    if not offset > float(offset_floor_mm):
        return answer(already_level=True, improved=True,
                      offset_after_mm=offset)

    station = (float(drawn.station_limit_mm) if station_mm is None
               else float(station_mm))
    # THE CLOSED FORM NEEDS THE STATION OUTSIDE THE OFFSET, and not as a
    # numerical nicety: `m = M * offset / (station - offset)` is the mass whose
    # moment about the centre of mass cancels the offset, and at
    # `station == offset` it diverges because the ballast would have to sit
    # exactly where it is trying to move the centre of mass TO. Inside that,
    # the sign flips and the formula returns a negative mass, which is not a
    # smaller answer but a meaningless one.
    if not np.isfinite(station) or station <= offset:
        return answer(station_mm=station)

    # WHERE THE BALLAST GOES, AND THE TWO PATHS NOW DIFFER IN THE MASS TOO.
    #
    # THE HISTORY MATTERS BECAUSE THIS IS THE THIRD ANSWER TO ONE QUESTION.
    # The first placed every ballast at `com + station * direction`, a point on
    # the ray, which has no guarantee of being inside the part -- outside on
    # two shipped seeds, inside on a third, depending on the shape and the
    # grid. #275 moved the default to `station_point_mm`, the solid cell that
    # attains the maximum projection: inside by construction, but nothing
    # bounds how far OFF-AXIS it sits, and the residual is identically that
    # cell's transverse-to-along ratio. On `pneunet_finger` that tripled the
    # offset it was meant to remove.
    #
    # Each of those was one point picked by one rule, and each was wrong in a
    # regime the other was not. #279 stops picking by a rule and OPTIMISES:
    # `_best_ballast_cell` ranks every solid cell by the offset its ballast is
    # predicted to leave, which is what the panel reports.
    #
    # WHAT IT BUYS, MEASURED, as `residual_fraction` against #275's argmax:
    # `pneunet_finger` 316.8% -> 10.2% at resolution 32 (and `improved` goes
    # from False back to True), `closing_gripper` 12.3% -> 1.0%,
    # `pneumatic_gripper` 12.9% -> 0.8%, sponson 36.1% -> 12.3% at 64. Better
    # on 15 of the 16 part/resolution pairs measured; the exception is the
    # sponson at 32, 17.6% -> 19.8%, which is shipped as measured rather than
    # tuned away.
    #
    # WHAT IT DOES NOT BUY: it never beats the ORIGINAL on-ray placement, which
    # ran 0.009% to 12.6% and is what #275 gave up to get a point inside the
    # solid. This recovers most of that loss while keeping containment. It is
    # not a return to the best numbers the route has ever printed.
    #
    # A SUPPLIED STATION KEEPS THE RAY AND THE STATION CLOSED FORM, because the
    # caller asked for a distance along the direction and that is what such a
    # distance means. It may well be outside the solid -- on the sponson the
    # ray does not enter until 18.17mm, so the 10mm and 12mm stations the tests
    # drive are both in the cavity. The handler reports containment rather than
    # refusing: a caller may be asking what an external weight would do.
    chosen = _best_ballast_cell(drawn) if station_mm is None else None
    if chosen is not None:
        position_t, mass_g, along_mm, transverse_mm = chosen
        position = np.asarray(position_t, dtype=np.float64)
    else:
        # THE SUPPLIED PATH, and the fallback when no cell qualifies -- no
        # solid mask carried, or every cell on the wrong side of the centre of
        # mass, or every viable mass past reserve buoyancy. Falling back to the
        # station keeps a usable answer rather than refusing, and the re-solve
        # below still measures whatever it produces.
        mass_g = float(drawn.mass_g) * offset / (station - offset)
        position = (np.asarray(drawn.centre_of_mass_mm, dtype=np.float64)
                    + station * np.asarray(drawn.offset_direction,
                                           dtype=np.float64))
        along_mm, transverse_mm = station, 0.0
    ballast = PointBallast(mass_g=mass_g,
                           position_mm=tuple(float(v) for v in position))
    ballasted = waterline(field, resolution=resolution, ballast=ballast, **common)

    if not ballasted.floats:
        return answer(ballasted=ballasted, feasible=True, sank=True,
                      station_mm=station, ballast_g=mass_g,
                      along_mm=along_mm, transverse_mm=transverse_mm,
                      ballast_position_mm=ballast.position_mm)

    after = float(ballasted.horizontal_offset_mm)
    return answer(ballasted=ballasted, feasible=True,
                  improved=bool(after < offset),
                  station_mm=station, ballast_g=mass_g,
                  along_mm=along_mm, transverse_mm=transverse_mm,
                  ballast_position_mm=ballast.position_mm,
                  offset_after_mm=after)
