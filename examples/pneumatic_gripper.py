"""M5 demo: build a 3-finger pneumatic gripper entirely from the feature
library, solve it, and export STLs and molds.

Run:
    .venv/Scripts/python.exe examples/pneumatic_gripper.py
"""

import numpy as np

import softcad as sc
from softcad.fab import detect_undercuts, parting_plane, two_part_mold
from softcad.library import finger_actuator, gripper
from softcad.materials import field as mfield
from softcad.materials.model import preset
from softcad.mesh import repair
from softcad.mesh.marching_cubes import marching_cubes
from softcad.sim import AppliedLoad, FixedSupport, Selector, solve, solve_as_rod


def export(field, path, resolution=88):
    mesh = repair.clean(marching_cubes(field, resolution=(resolution,) * 3))
    mesh.export(path)
    return mesh


def main():
    print("=== A single PneuNet finger from the library ===")
    finger = finger_actuator(
        length=60.0, width=20.0, height=15.0, wall=2.5, chamber_count=5, strain_limiting_layer=3.0
    ).with_material(mfield.uniform(preset("ecoflex_00_50")))
    finger_mesh = export(finger, "gripper_finger_pneunet.stl")
    print(f"  gripper_finger_pneunet.stl: {len(finger_mesh.vertices)} verts, "
          f"watertight={finger_mesh.is_watertight}, {finger_mesh.volume:.0f} mm^3")

    print("\n=== 3-finger gripper on a rigid palm ===")
    hand = gripper(
        finger_count=3,
        palm_radius=25.0,
        palm_thickness=8.0,
        finger_length=60.0,
        finger_width=18.0,
        finger_height=14.0,
        blend=3.0,
    ).with_material(
        mfield.gradient(preset("pla"), preset("ecoflex_00_50"), start=6.0, end=30.0, axis="z")
    )
    hand_mesh = export(hand, "pneumatic_gripper.stl", resolution=104)
    print(f"  pneumatic_gripper.stl: {len(hand_mesh.vertices)} verts, "
          f"watertight={hand_mesh.is_watertight}, {hand_mesh.volume:.0f} mm^3")

    print("\n=== Tier-1 solve: hold the palm, push a fingertip ===")
    bcs = [
        FixedSupport(Selector("half_space", {"axis": "z", "value": 4.0, "side": "below"})),
        AppliedLoad(Selector("half_space", {"axis": "z", "value": 55.0, "side": "above"}), force=(0.0, 0.0, -0.2)),
    ]
    mesh, result = solve(hand, bcs, resolution=10, max_steps=60)
    print(f"  {mesh.n_tets} tets, converged={result.converged}, "
          f"max deflection {result.max_displacement:.2f} mm")

    print("\n=== Rod mode on the slender finger ===")
    # The same finger reduced to a 1D rod: orders of magnitude cheaper, valid
    # while its cross-section stays roughly rigid.
    slender = sc.box((14, 14, 80), center=(0, 0, 40)).with_material(mfield.uniform(preset("ecoflex_00_50")))
    segments = 16
    spacing = 80.0 / segments
    rod_bcs = [
        FixedSupport(Selector("half_space", {"axis": "z", "value": spacing * 1.6, "side": "below"})),
        AppliedLoad(Selector("half_space", {"axis": "z", "value": 80.0 - spacing, "side": "above"}),
                    force=(0.02, 0, 0)),
    ]
    centreline, properties, rod_result = solve_as_rod(slender, rod_bcs, axis="z", segments=segments, max_steps=300)
    print(f"  {len(centreline)} nodes, EI={properties.bending_stiffness:.3e} N*m^2")
    print(f"  tip deflection {rod_result.tip_displacement:.2f} mm (converged={rod_result.converged})")

    print("\n=== Molds for the finger ===")
    parting = parting_plane("z", 0.0)
    report = detect_undercuts(finger, parting, resolution=48)
    print(f"  {report.summary()}")
    halves = two_part_mold(finger, parting, wall=8.0, shrink=0.2)
    for name, half in (("core", halves.core), ("cavity", halves.cavity)):
        half_mesh = export(half, f"pneunet_mold_{name}.stl", resolution=88)
        print(f"  pneunet_mold_{name}.stl: watertight={half_mesh.is_watertight}, {half_mesh.volume:.0f} mm^3")

    assert finger_mesh.is_watertight and hand_mesh.is_watertight
    print("\nDone.")


if __name__ == "__main__":
    main()
