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
        displaced = displaced_volume(field, resolution=resolution, bounds=bounds)
    if mass is None:
        mass = mass_properties(field, resolution=resolution, bounds=bounds)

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
    )
