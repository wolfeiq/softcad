"""Bake the large crystal faces and export a true textured WebGL specimen."""

from pathlib import Path

import bpy


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source" / "mint_fluorite.blend"
DEST = ROOT / "dist" / "assets" / "mint_fluorite_textured.glb"
BAKED = ROOT / "dist" / "assets" / "baked"
BAKED.mkdir(parents=True, exist_ok=True)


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


def simple_material(name, color, roughness=1.0):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    bsdf = material.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Roughness"].default_value = roughness
    return material


def image_bake(obj, label, image_kind, size):
    image = bpy.data.images.new(f"{label}-{image_kind}", width=size, height=size, alpha=False)
    if image_kind == "normal":
        image.colorspace_settings.name = "Non-Color"
    for material in obj.data.materials:
        material.use_nodes = True
        node = material.node_tree.nodes.new("ShaderNodeTexImage")
        node.image = image
        material.node_tree.nodes.active = node
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    if image_kind == "color":
        bpy.ops.object.bake(type="DIFFUSE", pass_filter={"COLOR"}, use_clear=True, margin=3)
        image.file_format = "JPEG"
        image.filepath_raw = str(BAKED / f"{label}_color.jpg")
        image.save()
    else:
        bpy.ops.object.bake(type="NORMAL", normal_space="TANGENT", use_clear=True, margin=3)
        image.file_format = "PNG"
        image.filepath_raw = str(BAKED / f"{label}_normal.png")
        image.save()
    return image


def baked_material(label, color_image, normal_image):
    material = bpy.data.materials.new(f"baked-{label}")
    material.use_nodes = True
    nodes = material.node_tree.nodes
    nodes.clear()
    output = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.59
    bsdf.inputs["IOR"].default_value = 1.43
    bsdf.inputs["Coat Weight"].default_value = 0.04
    color = nodes.new("ShaderNodeTexImage")
    color.image = color_image
    normal_texture = nodes.new("ShaderNodeTexImage")
    normal_texture.image = normal_image
    normal = nodes.new("ShaderNodeNormalMap")
    normal.inputs["Strength"].default_value = 0.66
    links = material.node_tree.links
    links.new(color.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(normal_texture.outputs["Color"], normal.inputs["Color"])
    links.new(normal.outputs["Normal"], bsdf.inputs["Normal"])
    links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])
    return material


bpy.ops.wm.open_mainfile(filepath=str(SOURCE))
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = 16
scene.render.bake.use_pass_direct = False
scene.render.bake.use_pass_indirect = False
scene.render.bake.use_pass_color = True

textured_materials = {}
for index in range(1, 9):
    obj = bpy.data.objects[f"Large fluorite cube {index:02d}"]
    label = f"large_{index:02d}"
    color_image = image_bake(obj, label, "color", 768)
    normal_image = image_bake(obj, label, "normal", 768)
    textured_materials[obj.name] = baked_material(label, color_image, normal_image)
    print(f"BAKED {obj.name}", flush=True)

small = bpy.data.objects["Small fluorite cube 01"]
small_color = image_bake(small, "small", "color", 512)
small_normal = image_bake(small, "small", "normal", 512)
small_material = baked_material("small", small_color, small_normal)
print("BAKED small crystal material", flush=True)

materials = {
    "cleave": simple_material("web-cleave", (0.37, 0.70, 0.51), 0.48),
    "grit": simple_material("web-grit", (0.18, 0.24, 0.16)),
    "moss": simple_material("web-moss", (0.12, 0.27, 0.08)),
    "rock": simple_material("web-rock", (0.22, 0.20, 0.16)),
}

depsgraph = bpy.context.evaluated_depsgraph_get()
objects = []
for original in list(scene.objects):
    if original.type != "MESH":
        continue
    kind = category(original.name)
    if kind is None:
        continue
    evaluated = original.evaluated_get(depsgraph)
    mesh = bpy.data.meshes.new_from_object(evaluated, preserve_all_data_layers=True, depsgraph=depsgraph)
    if original.name in textured_materials:
        material = textured_materials[original.name]
    elif original.name.startswith("Small fluorite cube") and "surface grit" not in original.name:
        material = small_material
    elif original.name.startswith("Fluorite cleave"):
        material = materials["cleave"]
    else:
        material = materials[kind]
    mesh.materials.clear()
    mesh.materials.append(material)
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
bpy.ops.export_scene.gltf(
    filepath=str(DEST),
    export_format="GLB",
    use_selection=True,
    export_apply=False,
    export_yup=True,
    export_draco_mesh_compression_enable=True,
    export_draco_mesh_compression_level=6,
)
print(f"EXPORTED {len(objects)} objects to {DEST} ({DEST.stat().st_size} bytes)", flush=True)
