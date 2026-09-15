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

Measured on the sponson fixture in `tests/test_leveltrim.py` at resolution 96:
a 0.330886mm offset, 0.7137g at a 10mm station, and a residual of 0.094784mm --
28.6% of the original still there. That is not a rounding error and it is not
presented as one.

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
    station_mm: float
    station_limit_mm: float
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

    `station_mm` defaults to the lever arm of `station_point_mm` -- the solid
    cell that reaches furthest along the offset direction -- and the ballast is
    placed AT THAT CELL, not on the ray. That is the MOST EFFECTIVE station and
    therefore the smallest ballast, which is also where the first-order answer
    is most accurate, because the smallest perturbation disturbs the centre of
    buoyancy least. It is a CAP and not a recommendation: a real insert has to
    sit somewhere a mould can reach, and a caller that knows where should say
    so rather than take the extreme.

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

    mass_g = float(drawn.mass_g) * offset / (station - offset)

    # WHERE THE BALLAST GOES, AND THE DEFAULT IS NOT ON THE RAY.
    #
    # This placed EVERY ballast at `com + station * direction` until #275, and
    # that point has NO GUARANTEE of being inside the part -- +0.53mm outside
    # on the sponson fixture at resolution 64, +10.90mm on `closing_gripper`.
    # Not always outside: `pneunet_finger`'s lands inside at every resolution
    # tried, and the sponson's own does at 96. That it sometimes lands inside
    # is luck rather than construction, which is exactly the problem. The reason
    # is that `station_limit_mm` is a SUPPORTING-PLANE distance: the furthest
    # any solid cell PROJECTS onto the direction, attained at a corner off the
    # ray. The ray runs past the solid and out the side.
    #
    # So the default takes `station_point_mm` -- the cell that attained the
    # figure, which is a solid cell and therefore inside. The moment is
    # unchanged, because the lever arm that matters is the component ALONG the
    # direction and that component IS the projection. What changes is a
    # TRANSVERSE offset, and it costs real trim: the sponson's residual goes
    # from 12.06% of the drawn offset to 36.09%, and `closing_gripper`'s from
    # 0.58% to 12.34%. That cost is MEASURED by the re-solve below rather than
    # argued away, and both still come back `improved`.
    #
    # A SUPPLIED STATION KEEPS THE RAY, because the caller asked for a distance
    # along the direction and that is what a distance along the direction
    # means. It may well be outside the solid -- on the sponson the ray does
    # not enter until 18.17mm, so the 10mm and 12mm stations the tests drive
    # are both outside. The handler reports containment rather than refusing:
    # a caller may be asking what an external weight would do.
    if station_mm is None and drawn.station_point_mm is not None:
        position = np.asarray(drawn.station_point_mm, dtype=np.float64)
    else:
        position = (np.asarray(drawn.centre_of_mass_mm, dtype=np.float64)
                    + station * np.asarray(drawn.offset_direction,
                                           dtype=np.float64))
    ballast = PointBallast(mass_g=mass_g,
                           position_mm=tuple(float(v) for v in position))
    ballasted = waterline(field, resolution=resolution, ballast=ballast, **common)

    if not ballasted.floats:
        return answer(ballasted=ballasted, feasible=True, sank=True,
                      station_mm=station, ballast_g=mass_g,
                      ballast_position_mm=ballast.position_mm)

    after = float(ballasted.horizontal_offset_mm)
    return answer(ballasted=ballasted, feasible=True,
                  improved=bool(after < offset),
                  station_mm=station, ballast_g=mass_g,
                  ballast_position_mm=ballast.position_mm,
                  offset_after_mm=after)
