"""M0 demo: sketch -> extrude/taper -> smooth_union -> mesh -> STL.

This is the milestone's "done" definition — see README.md M0. Run:
    .venv/Scripts/python.exe examples/gripper_finger.py
"""

import softcad as sc


def build_finger():
    base = sc.box((20, 10, 8))
    tip = sc.Sketch.rectangle(20, 10).extrude(distance=40, taper_angle=15)
    return sc.smooth_union(base, tip, k=3.0)


def main():
    finger = build_finger()
    mesh = sc.mesh.marching_cubes(finger, resolution=(128, 128, 128))
    mesh = sc.mesh.repair.clean(mesh)
    mesh.export("gripper_finger.stl")
    assert mesh.is_watertight
    print(
        f"exported gripper_finger.stl: {len(mesh.vertices)} verts, "
        f"{len(mesh.faces)} faces, watertight={mesh.is_watertight}"
    )


if __name__ == "__main__":
    main()
