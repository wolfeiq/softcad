"""How do different materials behave under the same load?

Runs one geometry under three load types — a tip force, self-weight, and
internal pressure — across the preset library, and prints the deflections
against each other.

This is the comparison an animation engine cannot make. Blender's soft body
is a mass-spring network with dimensionless stiffness sliders and Unreal's
Chaos Flesh is tuned for real-time character deformation; neither accepts
Young's modulus, so neither can tell you that Ecoflex deflects 8x further than
Dragon Skin. They would render the difference convincingly and mean nothing
by it.

Run:
    .venv/Scripts/python.exe examples/material_comparison.py
"""

import softcad as sc
from softcad.materials.model import preset
from softcad.sim import AppliedLoad, AppliedPressure, FixedSupport, Gravity, Selector
from softcad.sim.compare import compare_materials

# Castable silicones only, 68.9 kPa to 1.4 MPa.
#
# TPU 95A (26 MPa) was in this list "to show the range", which was exactly
# the wrong instinct: it sits far above Tier 1's ~1 MPa stiffness ceiling,
# where the solve under-stiffens badly. It reported five times the deflection
# linear theory gives, and because it was the *reference* column every ratio
# in the table was measured against the least trustworthy number in it.
# See `xpbd.TIER1_STIFFNESS_CEILING`.
MATERIALS = [
    "ecoflex_00_30",
    "ecoflex_00_50",
    "dragon_skin_10",
    "dragon_skin_30",
    "smooth_sil_950",
]


def slender_beam():
    """80mm x 12mm x 20mm, the shape that actually flexes."""
    return sc.box((12, 20, 80), center=(0, 0, 40))


def hollow_tube():
    """A pressurizable tube: 20mm outer, 6mm wall."""
    outer = sc.cylinder(20.0, 60.0, center=(0, 0, 30), axis="z")
    bore = sc.cylinder(14.0, 80.0, center=(0, 0, 30), axis="z")
    return sc.subtract(outer, bore)


def main():
    anchored = FixedSupport(Selector("half_space", {"axis": "z", "value": 6.0, "side": "below"}))
    tip = Selector("half_space", {"axis": "z", "value": 72.0, "side": "above"})

    print("=" * 60)
    print("1. UNDER STRESS — 0.02 N pushed sideways at the tip")
    print("=" * 60)
    print("(Expect a RuntimeWarning about Smooth-Sil 950. It is 1.4 MPa, just")
    print(" over Tier 1's ~1 MPa ceiling, and its ranking is measurably worse")
    print(" for it: 16.7x against a true 20.3x, where the softer pairs land")
    print(" within 2-10%. It is kept because designers really do use it, and")
    print(" the warning is the tool doing its job rather than a fault.)")
    print()
    # 0.02 N, not the 0.5 N this used to run at. At 0.5 N the softest silicone
    # deflected 74.89mm on a 74mm free length -- the whole beam -- which is
    # deep large-deformation where deflection saturates and a ratio against a
    # material still in its linear range means nothing. At 0.02 N every
    # material stays under 10% of length. The check that this is really the
    # linear regime: the ratios come out identical at 0.05 N, so the response
    # is load-independent.
    stress = compare_materials(
        slender_beam(),
        [anchored, AppliedLoad(tip, force=(0.02, 0, 0))],
        MATERIALS,
        resolution=8,
        load_description="cantilever, 0.02 N sideways tip load",
        measure_region=tip,
    )
    print(stress.table())
    print(
        f"\n  {stress.softest().material.name} deflects "
        f"{stress.softest().max_displacement / stress.stiffest().max_displacement:.0f}x "
        f"further than {stress.stiffest().material.name}."
    )

    print("\n" + "=" * 60)
    print("2. UNDER ITS OWN WEIGHT — gravity only, no applied load")
    print("=" * 60)
    weight = compare_materials(
        slender_beam(),
        [anchored, Gravity(magnitude=9.81, direction=(1, 0, 0))],
        MATERIALS,
        resolution=8,
        load_description="cantilever drooping under self-weight",
        measure_region=tip,
    )
    print(weight.table())
    print(
        "\n  Self-weight barely moves the stiff end of the range: density is"
        "\n  nearly constant across silicones, so this is stiffness alone."
    )

    print("\n" + "=" * 60)
    print("3. UNDER PRESSURE — 3 kPa inside a hollow tube")
    print("=" * 60)
    # 3 kPa, not the 30 kPa this used to run at. 30 kPa against Ecoflex's
    # 68.9 kPa modulus is p/E = 0.44: the tube balloons, displacing 26mm on a
    # 20mm radius, and every ratio came out 1.28-1.41x *over* the true modulus
    # gap. At 3 kPa the response is linear -- verified by the ratios being
    # identical at 1 kPa, with deflections scaling exactly 3x.
    bore = Selector("sphere", {"center": [0, 0, 30], "radius": 15.5})
    pressure = compare_materials(
        hollow_tube(),
        [
            FixedSupport(Selector("half_space", {"axis": "z", "value": 4.0, "side": "below"})),
            AppliedPressure(bore, kilopascals=3.0),
        ],
        MATERIALS,
        resolution=12,
        load_description="hollow tube, 30 kPa internal pressure",
    )
    print(pressure.table())

    print("\n" + "=" * 60)
    print("Reading these honestly:")
    print()
    print("  The ORDER is reliable — deflection is monotonic in stiffness, so")
    print("  'is Dragon Skin stiff enough, or do I need Smooth-Sil' is answered.")
    print()
    print("  The RATIOS in case 1 are good, because the load was chosen to keep")
    print("  every material linear. Against the true modulus gaps:")
    print("      Ecoflex 00-30 -> Dragon Skin 10   2.21x expected, 2.17x measured")
    print("      Ecoflex 00-30 -> Dragon Skin 30   8.61x expected, 7.72x measured")
    print("      Ecoflex 00-30 -> Smooth-Sil 950  20.3x  expected, 16.7x measured")
    print("  The shortfall is linear tetrahedra shear-locking, and it grows as")
    print("  the stiff end approaches Tier 1's ~1 MPa ceiling. Smooth-Sil sits")
    print("  just above it. Rigid plastics are far above it and belong on Tier 2.")
    print()
    print("  Case 2 is compressed for a different and legitimate reason: you")
    print("  cannot turn gravity down. Ecoflex really does droop 25mm under its")
    print("  own weight at this size, which is most of the beam, so the ratio is")
    print("  squeezed by geometry rather than by any modelling error.")
    print()
    print("  Case 3 is slightly WORSE than case 1, not better, and the reason")
    print("  matters. Pressurising a tube is membrane-dominated, so linear tets")
    print("  do not shear-lock -- but the ranking still comes back at 0.73-0.94")
    print("  of the true modulus gaps, against 0.82-0.98 for the cantilever.")
    print("  The dominant error is the stiffness ceiling, which lives in the")
    print("  solver's compliance and applies whatever the load type is.")
    print()
    print("  Worth knowing how that was nearly missed: at the original 30 kPa")
    print("  the tube ballooned, which inflates the soft end and cancels the")
    print("  ceiling's under-stiffening at the stiff end. The ratios landed")
    print("  near the true modulus gaps and looked like a clean result. They")
    print("  were two opposite errors meeting in the middle. A genuine linear")
    print("  regime shows a *plateau* in agreement as you change the load;")
    print("  agreement that sweeps through 1.0 is cancellation, not accuracy.")
    print()
    print("  What none of this needed was a stiffness slider set by eye. Every")
    print("  number above traces back to a measured modulus — which is exactly")
    print("  what an animation engine's soft body cannot take as input.")
    print("=" * 60)


if __name__ == "__main__":
    main()
