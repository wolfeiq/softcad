"""M4 demo: solve the finger's deflection, then export both an STL and a
two-part silicone mold.

Run:
    .venv/Scripts/python.exe examples/gripper_finger_mold.py
"""

import numpy as np

import softcad as sc
from softcad.fab import (
    DoseCalibration,
    detect_undercuts,
    grayscale_doses,
    parting_plane,
    registration_pins,
    sample_volume,
    two_part_mold,
)
from softcad.materials import field as mfield
from softcad.materials.model import preset
from softcad.mesh import repair
from softcad.mesh.marching_cubes import marching_cubes
from softcad.sim import AppliedLoad, FixedSupport, Selector, solve


def build_finger():
    """Rigid PLA base grading into an Ecoflex tip through one smooth_union."""
    base = sc.box((20, 10, 8)).with_material(mfield.uniform(preset("pla")))
    tip = (
        sc.Sketch.rectangle(20, 10)
        .extrude(distance=40, taper_angle=15)
        .with_material(mfield.uniform(preset("ecoflex_00_30")))
    )
    return sc.smooth_union(base, tip, k=3.0)


def export_stl(field, path, resolution=(96, 96, 96)):
    mesh = repair.clean(marching_cubes(field, resolution=resolution))
    mesh.export(path)
    return mesh


def main():
    finger = build_finger()

    print("=== Tier-1 solve: fixed base, sideways tip load ===")
    bcs = [
        FixedSupport(Selector("half_space", {"axis": "z", "value": 2.0, "side": "below"})),
        AppliedLoad(Selector("half_space", {"axis": "z", "value": 32.0, "side": "above"}), force=(0.05, 0, 0)),
    ]
    mesh, result = solve(finger, bcs, resolution=8, max_steps=60)
    print(f"  {mesh.n_tets} tets, converged={result.converged} in {result.iterations} steps")
    print(f"  max deflection {result.max_displacement:.2f} mm")

    print("\n=== STL export ===")
    part_mesh = export_stl(finger, "gripper_finger.stl")
    print(f"  gripper_finger.stl: {len(part_mesh.vertices)} verts, watertight={part_mesh.is_watertight}")

    print("\n=== Mold generation ===")
    # split lengthwise: a plane through the finger's long axis draws cleanly,
    # whereas splitting across it would trap the tapered tip
    parting = parting_plane("y", 0.0)
    report = detect_undercuts(finger, parting, resolution=48)
    print(f"  {report.summary()}")

    pins = registration_pins([(14.0, 0.0, 6.0), (-14.0, 0.0, 30.0)], radius=2.0, height=8.0, axis="y")
    halves = two_part_mold(finger, parting, wall=8.0, shrink=0.2, pins=pins)
    for name, half in (("core", halves.core), ("cavity", halves.cavity)):
        half_mesh = export_stl(half, f"gripper_finger_mold_{name}.stl", resolution=(88, 88, 88))
        print(
            f"  gripper_finger_mold_{name}.stl: {len(half_mesh.vertices)} verts, "
            f"watertight={half_mesh.is_watertight}, {half_mesh.volume:.0f} mm^3"
        )

    print("\n=== Grayscale-DLP volume ===")
    # stand-in for a real printer's calibration ladder; measure your own
    calibration = DoseCalibration(moduli=[6.9e4, 1.0e6, 3.5e9], levels=[40, 140, 255])
    grid = sample_volume(finger, spacing_mm=1.0)
    doses = grayscale_doses(finger, grid, calibration)
    inside = grid.inside
    print(f"  grid {grid.shape} at {grid.spacing[0]:.2f} mm, {int(inside.sum())} filled voxels")
    print(f"  dose range {doses[inside].min()}..{doses[inside].max()} of 255")

    assert part_mesh.is_watertight
    print("\nDone.")


if __name__ == "__main__":
    main()
