"""Export the mint fluorite specimen as lightweight web geometry.

Run from this directory with Blender 5.x:
    blender --background --python export_model.py
"""

from pathlib import Path

import bpy


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source" / "mint_fluorite.blend"
DEST = ROOT / "dist" / "assets" / "mint_fluorite.glb"


def category(name):
    if "cloudy fracture planes" in name or "fine mineral inclusions" in name:
        return None
    if "surface grit" in name:
        return "grit"
    if name.startswith(("Large fluorite cube", "Small fluorite cube", "Fluorite cleave")):
        return "crystal"
    if name in {"Irregular moss clumps", "Moss filaments"}:
        return "moss"
    if name == "Earthy limestone matrix" or name.startswith("Slate fragment"):
        return "rock"
    return None


def simple_material(name, color, roughness):
    material = bpy.data.materials.new(name)
    material.diffuse_color = (*color, 1)
    material.use_nodes = True
    bsdf = material.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Roughness"].default_value = roughness
    return material


bpy.ops.wm.open_mainfile(filepath=str(SOURCE))
materials = {
    "crystal": simple_material("web-crystal", (0.34, 0.69, 0.47), 0.68),
    "grit": simple_material("web-grit", (0.19, 0.25, 0.16), 1.0),
    "moss": simple_material("web-moss", (0.09, 0.20, 0.06), 1.0),
    "rock": simple_material("web-rock", (0.18, 0.15, 0.11), 1.0),
}
depsgraph = bpy.context.evaluated_depsgraph_get()
objects = []
for original in list(bpy.context.scene.objects):
    if original.type != "MESH":
        continue
    kind = category(original.name)
    if kind is None:
        continue
    evaluated = original.evaluated_get(depsgraph)
    mesh = bpy.data.meshes.new_from_object(evaluated, preserve_all_data_layers=False, depsgraph=depsgraph)
    for layer in list(mesh.uv_layers):
        mesh.uv_layers.remove(layer)
    mesh.materials.clear()
    mesh.materials.append(materials[kind])
    for face in mesh.polygons:
        face.material_index = 0
    obj = bpy.data.objects.new(f"{kind}__{original.name}", mesh)
    bpy.context.collection.objects.link(obj)
    obj.matrix_world = evaluated.matrix_world.copy()
    objects.append(obj)

bpy.ops.object.select_all(action="DESELECT")
for obj in objects:
    obj.select_set(True)
bpy.context.view_layer.objects.active = objects[0]
DEST.parent.mkdir(parents=True, exist_ok=True)
bpy.ops.export_scene.gltf(
    filepath=str(DEST),
    export_format="GLB",
    use_selection=True,
    export_apply=False,
    export_yup=True,
    export_draco_mesh_compression_enable=True,
    export_draco_mesh_compression_level=6,
)
print(f"EXPORTED {len(objects)} specimen meshes to {DEST} ({DEST.stat().st_size} bytes)")
