"""Render an isolated transparent fallback for browsers without WebGL."""

from pathlib import Path

import bpy


ROOT = Path(__file__).resolve().parent
bpy.ops.wm.open_mainfile(filepath=str(ROOT / "source" / "mint_fluorite.blend"))
for obj in bpy.context.scene.objects:
    if obj.name in {"Studio floor", "Backdrop"} or obj.name.startswith("Loose woodland stone"):
        obj.hide_render = True
scene = bpy.context.scene
scene.render.film_transparent = True
scene.render.resolution_x = 900
scene.render.resolution_y = 900
scene.cycles.samples = 48
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.render.filepath = str(ROOT / "dist" / "assets" / "mint_fluorite_fallback.png")
bpy.ops.render.render(write_still=True)
print("RENDERED", scene.render.filepath)
