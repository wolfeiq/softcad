"""Render the actual Blender specimen as a transparent scroll turntable."""

from math import pi
from pathlib import Path

import bpy
from mathutils import Matrix, Vector


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "dist" / "assets" / "turntable"
OUT.mkdir(parents=True, exist_ok=True)

bpy.ops.wm.open_mainfile(filepath=str(ROOT / "source" / "mint_fluorite.blend"))
scene = bpy.context.scene

specimen = []
for obj in scene.objects:
    if obj.name in {"Studio floor", "Backdrop"} or obj.name.startswith("Loose woodland stone"):
        obj.hide_render = True
    elif obj.type in {"MESH", "CURVE"} and not obj.hide_render:
        specimen.append(obj)

points = []
for obj in specimen:
    if obj.type == "MESH":
        points.extend(obj.matrix_world @ Vector(corner) for corner in obj.bound_box)
center = sum(points, Vector()) / len(points)
center.z = 0
original = {obj: obj.matrix_world.copy() for obj in specimen}

scene.render.film_transparent = True
scene.render.resolution_x = 800
scene.render.resolution_y = 800
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.cycles.samples = 24
scene.cycles.use_denoising = True

frames = 36
for i in range(frames):
    angle = 2 * pi * i / frames
    rotation = (
        Matrix.Translation(center)
        @ Matrix.Rotation(angle, 4, "Z")
        @ Matrix.Translation(-center)
    )
    for obj, transform in original.items():
        obj.matrix_world = rotation @ transform
    bpy.context.view_layer.update()
    scene.render.filepath = str(OUT / f"frame_{i:02d}.png")
    bpy.ops.render.render(write_still=True)
    print(f"FRAME {i + 1}/{frames}", flush=True)
