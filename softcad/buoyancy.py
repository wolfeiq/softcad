"""Hydrostatics for a fully submerged part: does it sink, and which way up does it hang.

**This is hydrostatics and not fluid physics.** `describe.py` tells the user that
a submerged part is *solved* exactly as a part in air — no added mass, no drag,
no wake — and that stays true: nothing here changes a solve. What changes is
that buoyancy is now *measured* rather than absent. Added mass is the dominant
term for a soft body accelerating in water, so a part this module calls
comfortably stable may still be unswimmable, and `feasibility()`'s `unmodelled`
verdict on thrust and swim speed is unaffected.

**Fully submerged only.** A floating body is a different problem: its centre of
buoyancy is the centroid of the submerged portion, which needs a waterline solve
(find the draft at which displaced weight equals weight) and then a metacentric
criterion. Nothing here does that, and a reading from this module must not be
read as one.

**The stability sign is the opposite of the boat intuition.** A submerged body is
stable when its centre of buoyancy is ABOVE its centre of mass. There is no
waterplane, so the second moment of area is zero, `BM = I/V = 0`, and the
metacentre sits exactly at the centre of buoyancy — the familiar "metacentre
above the centre of mass" rule collapses to "B above G". A floating hull can be
stable with B below G because its waterplane supplies the missing `BM`; a
submarine cannot.

**Rest configuration only.** Mass is invariant under deformation; the centre of
mass is not, and a righting moment on a body that has already rotated needs the
deformed one. `measure.py` and `api/ws.py` both already record this about the
mass readout. Everything here describes the part as drawn.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Sequence, Tuple

import numpy as np

from .fields import Field
from .measure import DisplacedVolume, MassProperties, displaced_volume, mass_properties

#: Fresh water at 20 °C, kg/m^3. A datasheet value like every other density in
#: this project — see Mary's answer of 2026-09-13, NOTHING MEASURED.
FRESH_WATER_KG_M3 = 998.2

#: Sea water at 20 °C, kg/m^3. Carried as a named constant because the 2.7%
#: gap to fresh water is larger than several effects this project reports, so
#: "water" is not a specification and a caller has to say which.
SEA_WATER_KG_M3 = 1025.0

#: Matches `sim/boundary.py`'s `Gravity.magnitude` and `xpbd.payload_capacity`.
#: One number for gravity in the repo, not three.
GRAVITY_M_S2 = 9.81

_MM3_PER_M3 = 1.0e9
_G_PER_KG = 1000.0


@dataclass
class Buoyancy:
    """Whether a submerged part sinks, and which way up it hangs."""

    #: Which cavity reading this is. True means every enclosed void was taken
    #: as flooded, so only the solid displaces; False means they were taken as
    #: sealed and gas-filled. On a part with no enclosed void the two agree.
    cavities_flooded: bool
    displaced_mm3: float
    buoyant_force_n: float
    weight_n: float
    #: Weight minus buoyancy. POSITIVE SINKS. Named for the direction rather
    #: than left as a signed "net force" whose sign convention a reader has to
    #: reconstruct from the field order.
    net_downward_force_n: float
    centre_of_buoyancy_mm: Tuple[float, float, float]
    centre_of_mass_mm: Tuple[float, float, float]
    #: `(CB - CM) . up`, in mm. POSITIVE IS STABLE: the centre of buoyancy sits
    #: above the centre of mass and the part rights itself. Signed on purpose —
    #: an unsigned separation hides the only thing this number is for.
    separation_mm: float
    #: `buoyant force * separation`, N.mm per radian at small tilt, taken ABOUT
    #: THE CENTRE OF MASS. It is a pure couple only when the part is neutrally
    #: buoyant; otherwise the part also accelerates and the moment depends on
    #: the reference point, which is why the reference is named.
    righting_moment_n_mm_per_rad: float
    up: Tuple[float, float, float]
    water_density_kg_m3: float
    resolution: int
    contained: bool
    cell_mm: float
    cavity_count: int
    cavity_volume_mm3: float
    #: The leak bracket, carried from `DisplacedVolume`. `ws.py` only ever
    #: holds a `Buoyancy`, never the `DisplacedVolume` it was built from, so
    #: without this hop the handler cannot see it.
    wall_unresolved: bool
    #: Whole-cell volume of the conservative components no sign-mask cavity
    #: covers. When `wall_unresolved` is True this is a LOWER bound on what was
    #: missed -- the generous mask erodes the void by half a cell, so its
    #: component is strictly smaller than the cavity it stands for. It is not a
    #: measurement of the cavity and it is not an upper bound; the field was
    #: described as one until #186, including in the sentence shipped to the
    #: user.
    unseen_cavity_mm3: float
    #: How far below the CENTRE OF MASS the deepest solid point sits, along
    #: `up`. This is the ceiling on how much a ballast can move the centre of
    #: mass down: a point mass at this depth is the best any placement inside
    #: the part can do, which is what makes an upright-trim target reachable
    #: or not. Positive; zero would mean the centre of mass is already at the
    #: deepest material, which only a degenerate part manages.
    ballast_depth_limit_mm: float

    @property
    def sinks(self) -> bool:
        return self.net_downward_force_n > 0.0

    @property
    def stable(self) -> bool:
        """True when the part rights itself. See the module docstring: for a
        submerged body this is `CB above CM`, not the floating-hull rule."""
        return self.separation_mm > 0.0


def buoyancy(
    field: Field,
    resolution: int = 64,
    bounds: Optional[Tuple] = None,
    water_density_kg_m3: float = FRESH_WATER_KG_M3,
    up: Sequence[float] = (0.0, 0.0, 1.0),
    cavities_flooded: bool = False,
    displaced: Optional[DisplacedVolume] = None,
    mass: Optional[MassProperties] = None,
) -> Buoyancy:
    """Hydrostatics for `field` held fully submerged.

    `cavities_flooded` picks which of the two bounds `displaced_volume` reports
    is meant. It defaults to False — sealed — because a part with a modelled
    internal chamber is the case this was built for, and because the sealed
    reading is the one that differs from the mass readout and so is the one a
    caller silently getting the wrong answer would not notice. On a part with
    no enclosed void the flag changes nothing.

    Pass `displaced` and `mass` to reuse measurements already taken; they must
    come from the same `resolution` and `bounds` or the separation is a distance
    between points on two different grids. Nothing here checks that, because
    nothing here can: a `MassProperties` records the resolution it used but not
    the bounds.
    """
    if displaced is None:
        displaced = displaced_volume(field, resolution=resolution,
                                     bounds=bounds, up=up)
    if mass is None:
        mass = mass_properties(field, resolution=resolution, bounds=bounds)

    # The depth below is a projection on `up`, and `displaced.lowest_solid_mm`
    # is a projection on whatever axis IT was measured along. Subtracting one
    # from the other across two axes is not a depth: measured, box(10,20,60)
    # with up=+X reported a 29.653mm limit against a true 5.0mm, and moving the
    # part 100mm in x moved the "depth below the centre of mass" by 99.315mm,
    # which a depth cannot do. That is what this check exists to catch, and the
    # `up` field on DisplacedVolume exists to make it checkable.
    _axis_check = np.asarray(up, dtype=np.float64)
    _axis_norm = float(np.linalg.norm(_axis_check))
    if _axis_norm == 0.0:
        raise ValueError("`up` must be a non-zero direction")
    _axis_check = _axis_check / _axis_norm
    if not np.allclose(np.asarray(displaced.up, dtype=np.float64),
                       _axis_check, atol=1e-9):
        raise ValueError(
            f"the displaced volume was measured along {tuple(displaced.up)} but "
            f"buoyancy was asked for {tuple(float(v) for v in _axis_check)}. The "
            "depth to the deepest solid point is a projection on one axis and "
            "the separation is a projection on the other, so combining them "
            "gives a number that is not a depth. Re-measure `displaced` with "
            "the same `up`, or let this compute it.")

    if mass.centre_of_mass_mm is None or mass.mass_g is None:
        raise ValueError(
            "this field carries no material, so it has no weight and buoyancy "
            "is not defined for it. Assign a material — `mass_properties` "
            "returns volume alone in this case rather than substituting a "
            "density, and the same reasoning applies here.")

    if cavities_flooded:
        displaced_mm3 = displaced.solid_mm3
        centre_of_buoyancy = displaced.solid_centroid_mm
    else:
        displaced_mm3 = displaced.envelope_mm3
        centre_of_buoyancy = displaced.envelope_centroid_mm

    buoyant_force = (water_density_kg_m3 * GRAVITY_M_S2
                     * displaced_mm3 / _MM3_PER_M3)
    weight = mass.mass_g / _G_PER_KG * GRAVITY_M_S2

    axis = np.asarray(up, dtype=np.float64)
    norm = float(np.linalg.norm(axis))
    if norm <= 0.0:
        raise ValueError("`up` must be a non-zero direction")
    axis = axis / norm

    separation = float(np.dot(np.asarray(centre_of_buoyancy) - np.asarray(
        mass.centre_of_mass_mm), axis))

    return Buoyancy(
        cavities_flooded=bool(cavities_flooded),
        displaced_mm3=displaced_mm3,
        buoyant_force_n=buoyant_force,
        weight_n=weight,
        net_downward_force_n=weight - buoyant_force,
        centre_of_buoyancy_mm=tuple(float(v) for v in centre_of_buoyancy),
        centre_of_mass_mm=tuple(float(v) for v in mass.centre_of_mass_mm),
        separation_mm=separation,
        righting_moment_n_mm_per_rad=buoyant_force * separation,
        up=tuple(float(v) for v in axis),
        water_density_kg_m3=float(water_density_kg_m3),
        resolution=displaced.resolution,
        contained=bool(displaced.contained and mass.contained),
        cell_mm=displaced.cell_mm,
        cavity_count=len(displaced.cavities),
        cavity_volume_mm3=float(sum(c.volume_mm3 for c in displaced.cavities)),
        wall_unresolved=bool(displaced.wall_unresolved),
        unseen_cavity_mm3=float(displaced.unseen_cavity_mm3),
        ballast_depth_limit_mm=float(
            np.dot(np.asarray(mass.centre_of_mass_mm, dtype=np.float64), axis)
            - displaced.lowest_solid_mm),
    )


#: Default margin for "upright" in `trim`. A separation of zero is neutral
#: equilibrium, not stability -- the part has no preferred orientation and any
#: disturbance leaves it wherever it stops. This asks for a millimetre of real
#: righting arm instead. It is a DEFAULT, not a standard: nothing in this
#: project measures what margin a given swimmer needs, and the caller should
#: set it from the disturbance they expect.
DEFAULT_UPRIGHT_MARGIN_MM = 1.0


@dataclass(frozen=True)
class Trim:
    """What to add or remove to make a submerged part float level and upright.

    Two answers over the same `Buoyancy`, and they are COUPLED: ballast added
    for uprightness changes the neutral figure by its own mass. They are
    reported together for that reason and must not be applied independently.

    Every mass here is a POINT mass. A real insert has volume and a centroid
    that cannot sit at the deepest point, so `upright_mass_g` is a lower bound
    -- see its own note. Place the insert with `RigidInclusion` and re-run the
    `buoyancy` analysis to check it; that path measures a real placement
    through the density field rather than estimating it.
    """

    #: Mass of material of `density_kg_m3` to ADD for neutral buoyancy.
    #: Negative means remove that much. The sign follows
    #: `net_downward_force_n`: a part that sinks needs mass out.
    neutral_mass_g: float
    #: The density `neutral_mass_g` assumes. `None` means the zero-volume
    #: limit -- the sealed answer.
    density_kg_m3: Optional[float]
    #: The zero-volume answer, `net / g`. Correct for adding a very dense
    #: ballast and for removing material that leaves a SEALED gas pocket.
    neutral_mass_g_sealed: float
    #: The answer when the material removed leaves a FLOODED void, so its
    #: displacement goes with it: `net / (g * (1 - rho_water/rho_solid))`.
    #: Much larger than the sealed figure, and the gap is not a rounding --
    #: silicone at 1100 against water at 998.2 makes it about 11x. `None`
    #: when no solid density was supplied.
    neutral_mass_g_flooded: Optional[float]

    #: True when the part already meets `target_separation_mm`.
    already_upright: bool
    #: False when no ballast of ANY mass placed inside the part can reach the
    #: target: the centre of mass cannot be moved further down than the
    #: deepest solid point, so the reachable separation is capped.
    upright_feasible: bool
    #: Smallest point ballast that reaches the target, placed at
    #: `upright_depth_mm`. `None` when already upright or infeasible.
    upright_mass_g: Optional[float]
    #: How far below the centre of mass to put it -- always the deepest solid
    #: point, because that is where any given mass does the most work.
    upright_depth_mm: Optional[float]
    #: The margin asked for.
    target_separation_mm: float
    #: The cap: separation approaches `separation_mm + this` as ballast mass
    #: grows without bound.
    reachable_separation_mm: float


def trim(
    result: Buoyancy,
    target_separation_mm: float = DEFAULT_UPRIGHT_MARGIN_MM,
    density_kg_m3: Optional[float] = None,
    solid_density_kg_m3: Optional[float] = None,
) -> Trim:
    """Ballast and trim for an already-measured `Buoyancy`.

    Closed form throughout: no solver, no sampling, nothing that could disagree
    with the measurement it is handed. Everything comes from `result`.

    **Neutral trim is not one number.** `net / g` is exact only for a mass of
    zero volume. Removing material that leaves a FLOODED void takes that
    volume's displacement with it, so the net force changes by
    `V * g * (rho_solid - rho_water)` rather than `V * rho_solid * g`, and the
    mass that must go is larger by `1 / (1 - rho_water/rho_solid)`. For a
    silicone at 1100 kg/m^3 in fresh water that factor is about 11. Pass
    `solid_density_kg_m3` to get that reading; it is reported beside the
    zero-volume one rather than instead of it, because which applies depends on
    whether the cavity left behind floods, and this cannot know.

    **Upright trim solves for MASS, not depth.** Adding `m` at depth `h` below
    the centre of mass moves it down by `m*h/(M+m)`. Solving that for `h` given
    `m` diverges as `m` falls, so a small ballast returns a depth far outside
    the part. Solving for `m` at the deepest available `h` is bounded and is
    the question worth asking: what is the least ballast that does the job.
    """
    gravity = GRAVITY_M_S2
    net = float(result.net_downward_force_n)
    water = float(result.water_density_kg_m3)

    def mass_for(density: Optional[float]) -> float:
        """Grams to ADD of a material at `density`; negative means remove."""
        if density is None:
            return -net / gravity * 1000.0
        if density <= water:
            raise ValueError(
                f"ballast of {density:g} kg/m^3 is not denser than the "
                f"{water:g} kg/m^3 water around it, so adding it cannot make "
                "the part sink; it would have to be held down rather than "
                "placed")
        return -net / (gravity * (1.0 - water / density)) * 1000.0

    sealed = mass_for(None)
    flooded = (mass_for(solid_density_kg_m3)
               if solid_density_kg_m3 is not None else None)
    chosen = mass_for(density_kg_m3) if density_kg_m3 is not None else sealed

    separation = float(result.separation_mm)
    limit = float(result.ballast_depth_limit_mm)
    shortfall = float(target_separation_mm) - separation
    reachable = separation + limit

    already = shortfall <= 0.0
    # The two degenerate branches BOTH fall out of the mass expression as a
    # negative number -- measured, an unreachable target gives -176g and an
    # already-stable part -0.69g -- so the signs are tested before the divide
    # rather than after. A negative ballast is not a ballast.
    feasible = (not already) and shortfall < limit
    mass_g: Optional[float] = None
    depth_mm: Optional[float] = None
    if feasible:
        part_mass_kg = float(result.weight_n) / gravity
        mass_g = part_mass_kg * shortfall / (limit - shortfall) * 1000.0
        depth_mm = limit

    return Trim(
        neutral_mass_g=chosen,
        density_kg_m3=density_kg_m3,
        neutral_mass_g_sealed=sealed,
        neutral_mass_g_flooded=flooded,
        already_upright=already,
        upright_feasible=feasible,
        upright_mass_g=mass_g,
        upright_depth_mm=depth_mm,
        target_separation_mm=float(target_separation_mm),
        reachable_separation_mm=reachable,
    )


class AttitudeState(str, Enum):
    """Which of three answers a `Trim` gives about hanging upright.

    The state is THREE-WAY and was carried as two booleans -- `already_upright`
    and `upright_feasible` -- re-derived independently for the reported value,
    the trust mark, the uncertainty and the prose. Four readings of one fact is
    how #207, #209 and #210 all arrived: the note printed the same word for
    ALREADY and INFEASIBLE, which are opposite answers; the infeasible branch
    marked 0.0 g trustworthy; and a test meant to pin one branch only reached
    it by the sign of a float residue.

    Naming it once is the fix. Everything downstream reads this.
    """

    #: The part meets the target already. 0.0 g is a real answer: none needed.
    ALREADY = "already"
    #: A ballast reaches the target. `upright_mass_g` is the smallest that does.
    FEASIBLE = "feasible"
    #: No mass placed inside this part reaches it. 0.0 g is NOT an answer here,
    #: it is the absence of one, and the trust mark has to say so.
    INFEASIBLE = "infeasible"


def attitude_state(report: "Trim") -> AttitudeState:
    """The one place the two booleans are turned into a state.

    `(already=True, feasible=True)` is unreachable by construction -- `trim`
    computes `feasible = (not already) and shortfall < limit`, so the second
    conjunct cannot hold when the first does. It is asserted rather than
    handled: a fourth case appearing means `trim`'s own branch logic changed,
    and a silent fall-through would render as whichever arm came first.
    """
    already = bool(report.already_upright)
    feasible = bool(report.upright_feasible)
    assert not (already and feasible), (
        "already_upright and upright_feasible are exclusive by construction in "
        "`trim`; both set means that branch logic changed and every reader of "
        "the attitude state is now guessing")
    if already:
        return AttitudeState.ALREADY
    return AttitudeState.FEASIBLE if feasible else AttitudeState.INFEASIBLE


def attitude_verdict(report: "Trim") -> str:
    """One grid's answer, in words that distinguish the three states.

    ALREADY and INFEASIBLE both rendered as the single word "no" until #209 --
    "needs none" and "no mass reaches it" written identically, which is how a
    part that already hung upright was told uprightness might be unreachable.
    """
    state = attitude_state(report)
    if state is AttitudeState.ALREADY:
        return "needs none"
    if state is AttitudeState.FEASIBLE:
        return f"yes, {report.upright_mass_g:,.3f} g"
    # `:+.4g`, matching how `ws.py` formats the same quantity in its INFEASIBLE
    # note. `:+.4f` renders a structural-zero cap as "+0.0000mm", and the
    # degenerate parts this state arises on are exactly where that happens.
    return (f"unreachable, caps at "
            f"{report.reachable_separation_mm:+.4g}mm")


class AttitudeQuantity(str, Enum):
    """What two grids straddle when they disagree about attitude.

    AN ENUM RATHER THAN A STRING, because the string version documented three
    values -- "target separation", "reachable separation", "both" -- while the
    constructor emitted "separation". The renderer happened to test the same
    literal, so the shipped path was consistent and the DOCUMENTED contract was
    not; a reader following the docstring and testing `== "target separation"`
    fell through to the both-boundaries arm and raised TypeError unpacking a
    2-tuple of floats as a pair of pairs.

    That the first thing built to end "prose says one thing, code does another"
    shipped with prose saying one thing and code doing another is the reason
    this is an Enum now: the mismatch is unrepresentable rather than merely
    absent.
    """

    #: The boundary between "needs none" and "needs some" -- `already` is
    #: `target - separation <= 0`.
    SEPARATION = "separation"
    #: The boundary between "some mass works" and "none does" -- `feasible` is
    #: `target - separation < limit`, i.e. `target < separation + limit`.
    REACHABLE = "reachable separation"
    #: Both boundaries at once.
    BOTH = "both"


@dataclass(frozen=True)
class AttitudeDisagreement:
    """Which quantity two grids straddle, and what each read for it.

    THE INVARIANT THIS EXISTS TO ENFORCE: a disagreement is ABOUT a quantity,
    and the numbers shown to the user must be that quantity's. Three highs in
    `_run_ballast_trim` were the same mistake -- #205 gated the upright mass on
    a term measuring the separation, #209 described one of three disagreements,
    #214 bracketed the target with the depth limits when feasibility is
    `target < separation + limit`. Each time the case was identified correctly
    and the wrong numbers were named for it, because the pairing lived in an
    f-string where nothing could check it.

    Here the case and its quantity are chosen together and returned as one
    value, so a renderer cannot pick a different pair.
    """

    #: The two states, unordered, that disagree.
    states: frozenset
    #: What the two grids straddle. An `AttitudeQuantity`, so a renderer
    #: cannot test against a value the constructor never emits.
    quantity: AttitudeQuantity
    #: The coarse and fine readings OF THAT QUANTITY, in that order.
    readings: tuple
    #: The value being straddled -- the target the caller asked for.
    target_mm: float


def attitude_disagreement(coarse: "Trim", fine: "Trim",
                          coarse_result, fine_result) -> Optional[AttitudeDisagreement]:
    """What the two grids disagree about, or None when they agree.

    `coarse_result` and `fine_result` are the `Buoyancy` each `Trim` came from,
    because the separations live there rather than on `Trim`.

    WHICH QUANTITY EACH PAIR STRADDLES, and this is the whole point:

      ALREADY vs FEASIBLE     `AttitudeQuantity.SEPARATION`. `already` is
                              `target - separation <= 0`, so the boundary
                              between "needs none" and "needs some" is the
                              separation itself.
      FEASIBLE vs INFEASIBLE  `AttitudeQuantity.REACHABLE`, `separation + limit`.
                              `feasible` is `target - separation < limit`,
                              i.e. `target < separation + limit`. NOT the
                              depth limit, which is what #214 printed -- on a
                              part with a real righting arm the two differ by
                              exactly the separation, and the limit is not a
                              bound on the target at all.
      ALREADY vs INFEASIBLE   both boundaries at once.
    """
    coarse_state = attitude_state(coarse)
    fine_state = attitude_state(fine)
    if coarse_state is fine_state:
        return None

    pair = frozenset((coarse_state, fine_state))
    target = float(fine.target_separation_mm)
    if pair == frozenset((AttitudeState.ALREADY, AttitudeState.FEASIBLE)):
        return AttitudeDisagreement(
            states=pair, quantity=AttitudeQuantity.SEPARATION,
            readings=(float(coarse_result.separation_mm),
                      float(fine_result.separation_mm)),
            target_mm=target)
    if pair == frozenset((AttitudeState.FEASIBLE, AttitudeState.INFEASIBLE)):
        return AttitudeDisagreement(
            states=pair, quantity=AttitudeQuantity.REACHABLE,
            readings=(float(coarse.reachable_separation_mm),
                      float(fine.reachable_separation_mm)),
            target_mm=target)
    return AttitudeDisagreement(
        states=pair, quantity=AttitudeQuantity.BOTH,
        readings=((float(coarse_result.separation_mm),
                   float(coarse.reachable_separation_mm)),
                  (float(fine_result.separation_mm),
                   float(fine.reachable_separation_mm))),
        target_mm=target)
