"""M0 success criterion: the gripper-finger demo produces a watertight
mesh that exports to a real STL file."""

import softcad as sc


def build_finger():
    base = sc.box((20, 10, 8))
    tip = sc.Sketch.rectangle(20, 10).extrude(distance=40, taper_angle=15)
    return sc.smooth_union(base, tip, k=3.0)


def test_gripper_finger_is_watertight(tmp_path):
    finger = build_finger()
    mesh = sc.mesh.marching_cubes(finger, resolution=(64, 64, 64))
    mesh = sc.mesh.repair.clean(mesh)
    assert mesh.is_watertight

    out = tmp_path / "gripper_finger.stl"
    mesh.export(out)
    assert out.exists()
    assert out.stat().st_size > 0
