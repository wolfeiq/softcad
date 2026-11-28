"""Build an aged, moss-covered gear from the supplied visual reference."""

from math import cos, pi, sin
from pathlib import Path
import random

import bpy
from mathutils import Vector


ROOT = Path(__file__).resolve().parent
BLEND = ROOT / "source" / "mossy_gear.blend"
GLB = ROOT / "dist" / "assets" / "mossy_gear.glb"
BAKED = ROOT / "dist" / "assets" / "baked"
BAKED.mkdir(parents=True, exist_ok=True)
random.seed(8139)

bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)
for material in list(bpy.data.materials):
    bpy.data.materials.remove(material)


def annulus(name, profile, inside, depth):
    count = len(profile)
    vertices = []
    for z, inner in ((depth / 2, False), (depth / 2, True), (-depth / 2, False), (-depth / 2, True)):
        for angle, radius in profile:
            r = inside if inner else radius
            vertices.append((r * cos(angle), r * sin(angle), z))
    faces = []
    for i in range(count):
        j = (i + 1) % count
        faces.extend((
            (i, j, count + j, count + i),
            (2 * count + j, 2 * count + i, 3 * count + i, 3 * count + j),
            (j, i, 2 * count + i, 2 * count + j),
            (count + i, count + j, 3 * count + j, 3 * count + i),
        ))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def circular_profile(radius, segments=96):
    return [(i * 2 * pi / segments, radius) for i in range(segments)]


def bevel(obj, width, segments=3):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    modifier = obj.modifiers.new("worn rounded edges", "BEVEL")
    modifier.width = width
    modifier.segments = segments
    modifier.limit_method = "ANGLE"
    bpy.ops.object.modifier_apply(modifier=modifier.name)
    for face in obj.data.polygons:
        face.use_smooth = True


tooth_count = 12
profile = []
for tooth in range(tooth_count):
    tip_wear = random.uniform(-0.09, 0.025)
    edge_wear = random.uniform(-0.035, 0.025)
    nick = random.uniform(0.095, 0.17) if tooth in (1, 5, 9) else 0
    for fraction, radius in (
        (0.00, 2.18), (0.10, 2.21 + edge_wear), (0.19, 2.59 + edge_wear),
        (0.29, 2.68 + tip_wear), (0.40, 2.72 + tip_wear),
        (0.50, 2.72 + tip_wear - nick), (0.61, 2.71 + tip_wear),
        (0.72, 2.67 + tip_wear), (0.81, 2.57 + edge_wear),
        (0.90, 2.20 + edge_wear),
    ):
        wobble = random.uniform(-0.015, 0.015) if fraction not in (0.0, 0.5) else 0
        profile.append(((tooth + fraction + wobble) * 2 * pi / tooth_count, radius))

metal_parts = []
rim = annulus("12 tooth forged rim", profile, 1.74, 0.55)
bevel(rim, 0.065)
metal_parts.append(rim)

inner_ridge = annulus("raised inner gear lip", circular_profile(1.89), 1.69, 0.40)
bevel(inner_ridge, 0.045)
metal_parts.append(inner_ridge)

hub = annulus("hollow central hub", circular_profile(1.02), 0.54, 0.82)
bevel(hub, 0.09, 4)
metal_parts.append(hub)

hub_lip = annulus("worn hub collar", circular_profile(1.16), 0.92, 0.50)
bevel(hub_lip, 0.055)
metal_parts.append(hub_lip)

for index in range(8):
    angle = 2 * pi * index / 8
    bpy.ops.mesh.primitive_cube_add(size=1)
    spoke = bpy.context.object
    spoke.name = f"forged spoke {index + 1:02d}"
    spoke.dimensions = (1.12, 0.32, 0.39)
    spoke.location = (1.42 * cos(angle), 1.42 * sin(angle), -0.035)
    spoke.rotation_euler[2] = angle
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    bevel(spoke, 0.07)
    metal_parts.append(spoke)

bpy.ops.object.select_all(action="DESELECT")
for obj in metal_parts:
    obj.select_set(True)
bpy.context.view_layer.objects.active = rim
bpy.ops.object.join()
metal = bpy.context.object
metal.name = "Aged steel gear"

bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.uv.smart_project(island_margin=0.012)
bpy.ops.object.mode_set(mode="OBJECT")

material = bpy.data.materials.new("Weathered forged steel")
material.use_nodes = True
nodes = material.node_tree.nodes
nodes.clear()
links = material.node_tree.links
out = nodes.new("ShaderNodeOutputMaterial")
bsdf = nodes.new("ShaderNodeBsdfPrincipled")
bsdf.inputs["Metallic"].default_value = 0.42
bsdf.inputs["Roughness"].default_value = 0.78
links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

coords = nodes.new("ShaderNodeTexCoord")
large = nodes.new("ShaderNodeTexNoise")
large.inputs["Scale"].default_value = 11
large.inputs["Detail"].default_value = 5
large.inputs["Roughness"].default_value = 0.68
links.new(coords.outputs["Generated"], large.inputs["Vector"])
ramp = nodes.new("ShaderNodeValToRGB")
ramp.color_ramp.elements[0].position = 0.24
ramp.color_ramp.elements[0].color = (0.052, 0.048, 0.041, 1)
ramp.color_ramp.elements[1].position = 0.76
ramp.color_ramp.elements[1].color = (0.47, 0.46, 0.42, 1)
ramp.color_ramp.elements.new(0.40).color = (0.15, 0.15, 0.14, 1)
ramp.color_ramp.elements.new(0.58).color = (0.31, 0.32, 0.30, 1)
links.new(large.outputs["Fac"], ramp.inputs["Fac"])

corrosion = nodes.new("ShaderNodeTexNoise")
corrosion.inputs["Scale"].default_value = 5.5
corrosion.inputs["Detail"].default_value = 5
corrosion.inputs["Roughness"].default_value = 0.72
links.new(coords.outputs["Generated"], corrosion.inputs["Vector"])
rust = nodes.new("ShaderNodeValToRGB")
rust.color_ramp.elements[0].position = 0.42
rust.color_ramp.elements[0].color = (0, 0, 0, 1)
rust.color_ramp.elements[1].position = 0.63
rust.color_ramp.elements[1].color = (0.88, 0.88, 0.88, 1)
links.new(corrosion.outputs["Fac"], rust.inputs["Fac"])
rust_grain = nodes.new("ShaderNodeTexNoise")
rust_grain.inputs["Scale"].default_value = 36
rust_grain.inputs["Detail"].default_value = 3
links.new(coords.outputs["Generated"], rust_grain.inputs["Vector"])
rust_color = nodes.new("ShaderNodeValToRGB")
rust_color.color_ramp.elements[0].position = 0.28
rust_color.color_ramp.elements[0].color = (0.075, 0.027, 0.014, 1)
rust_color.color_ramp.elements[1].position = 0.72
rust_color.color_ramp.elements[1].color = (0.34, 0.12, 0.032, 1)
rust_color.color_ramp.elements.new(0.52).color = (0.19, 0.064, 0.019, 1)
links.new(rust_grain.outputs["Fac"], rust_color.inputs["Fac"])
mixed = nodes.new("ShaderNodeMixRGB")
mixed.blend_type = "MIX"
links.new(rust.outputs["Color"], mixed.inputs[0])
links.new(ramp.outputs["Color"], mixed.inputs[1])
links.new(rust_color.outputs["Color"], mixed.inputs[2])
links.new(mixed.outputs["Color"], bsdf.inputs["Base Color"])

grain = nodes.new("ShaderNodeTexNoise")
grain.inputs["Scale"].default_value = 95
grain.inputs["Detail"].default_value = 4
links.new(coords.outputs["Generated"], grain.inputs["Vector"])
bump = nodes.new("ShaderNodeBump")
bump.inputs["Strength"].default_value = 0.55
bump.inputs["Distance"].default_value = 0.045
links.new(grain.outputs["Fac"], bump.inputs["Height"])
scratches = nodes.new("ShaderNodeTexWave")
scratches.wave_type = "BANDS"
scratches.bands_direction = "X"
scratches.inputs["Scale"].default_value = 56
scratches.inputs["Distortion"].default_value = 3.4
scratches.inputs["Detail"].default_value = 2
links.new(coords.outputs["Generated"], scratches.inputs["Vector"])
scratch_cut = nodes.new("ShaderNodeValToRGB")
scratch_cut.color_ramp.elements[0].position = 0.44
scratch_cut.color_ramp.elements[0].color = (0, 0, 0, 1)
scratch_cut.color_ramp.elements[1].position = 0.53
scratch_cut.color_ramp.elements[1].color = (1, 1, 1, 1)
links.new(scratches.outputs["Fac"], scratch_cut.inputs["Fac"])
scratch_bump = nodes.new("ShaderNodeBump")
scratch_bump.inputs["Strength"].default_value = 0.15
scratch_bump.inputs["Distance"].default_value = 0.006
links.new(scratch_cut.outputs["Color"], scratch_bump.inputs["Height"])
links.new(bump.outputs["Normal"], scratch_bump.inputs["Normal"])
links.new(scratch_bump.outputs["Normal"], bsdf.inputs["Normal"])
scratch_break = nodes.new("ShaderNodeTexNoise")
scratch_break.inputs["Scale"].default_value = 24
scratch_break.inputs["Detail"].default_value = 2
links.new(coords.outputs["Generated"], scratch_break.inputs["Vector"])
scratch_islands = nodes.new("ShaderNodeValToRGB")
scratch_islands.color_ramp.elements[0].position = 0.62
scratch_islands.color_ramp.elements[0].color = (0, 0, 0, 1)
scratch_islands.color_ramp.elements[1].position = 0.76
scratch_islands.color_ramp.elements[1].color = (1, 1, 1, 1)
links.new(scratch_break.outputs["Fac"], scratch_islands.inputs["Fac"])
score_mask = nodes.new("ShaderNodeMixRGB")
score_mask.blend_type = "MULTIPLY"
score_mask.inputs[0].default_value = 1
links.new(scratch_cut.outputs["Color"], score_mask.inputs[1])
links.new(scratch_islands.outputs["Color"], score_mask.inputs[2])
links.new(score_mask.outputs["Color"], scratch_bump.inputs["Height"])
score_amount = nodes.new("ShaderNodeMath")
score_amount.operation = "MULTIPLY"
score_amount.inputs[1].default_value = 0.38
links.new(score_mask.outputs["Color"], score_amount.inputs[0])
scored_steel = nodes.new("ShaderNodeMixRGB")
scored_steel.blend_type = "MIX"
scored_steel.inputs[2].default_value = (0.43, 0.42, 0.37, 1)
links.new(score_amount.outputs[0], scored_steel.inputs[0])
links.new(mixed.outputs["Color"], scored_steel.inputs[1])
links.new(scored_steel.outputs["Color"], bsdf.inputs["Base Color"])
metal.data.materials.clear()
metal.data.materials.append(material)


def bake_image(label, kind):
    image = bpy.data.images.new(label, width=1536, height=1536, alpha=False)
    if kind == "normal":
        image.colorspace_settings.name = "Non-Color"
    target = nodes.new("ShaderNodeTexImage")
    target.image = image
    nodes.active = target
    bpy.ops.object.select_all(action="DESELECT")
    metal.select_set(True)
    bpy.context.view_layer.objects.active = metal
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 16
    scene.render.bake.use_pass_direct = False
    scene.render.bake.use_pass_indirect = False
    scene.render.bake.use_pass_color = True
    if kind == "color":
        bpy.ops.object.bake(type="DIFFUSE", pass_filter={"COLOR"}, use_clear=True, margin=3)
        image.file_format = "JPEG"
        image.filepath_raw = str(BAKED / "mossy_gear_color.jpg")
    else:
        bpy.ops.object.bake(type="NORMAL", normal_space="TANGENT", use_clear=True, margin=3)
        image.file_format = "PNG"
        image.filepath_raw = str(BAKED / "mossy_gear_normal.png")
    image.save()
    return image


color_image = bake_image("baked steel color", "color")
normal_image = bake_image("baked steel scratches", "normal")
print("BAKED metal maps", flush=True)

baked = bpy.data.materials.new("Aged metal baked for web")
baked.use_nodes = True
bn = baked.node_tree.nodes
bn.clear()
bo = bn.new("ShaderNodeOutputMaterial")
bb = bn.new("ShaderNodeBsdfPrincipled")
bb.inputs["Metallic"].default_value = 0.57
bb.inputs["Roughness"].default_value = 0.64
bc = bn.new("ShaderNodeTexImage")
bc.image = color_image
nn = bn.new("ShaderNodeTexImage")
nn.image = normal_image
normal_map = bn.new("ShaderNodeNormalMap")
normal_map.inputs["Strength"].default_value = 0.72
bl = baked.node_tree.links
bl.new(bc.outputs["Color"], bb.inputs["Base Color"])
bl.new(nn.outputs["Color"], normal_map.inputs["Color"])
bl.new(normal_map.outputs["Normal"], bb.inputs["Normal"])
bl.new(bb.outputs["BSDF"], bo.inputs["Surface"])
metal.data.materials.clear()
metal.data.materials.append(baked)

moss_colors = [
    ("deep crevice moss", (0.013, 0.034, 0.008)),
    ("damp woodland moss", (0.035, 0.087, 0.016)),
    ("olive moss tips", (0.085, 0.145, 0.028)),
]
moss_materials = []
for name, color in moss_colors:
    moss = bpy.data.materials.new(name)
    moss.use_nodes = True
    shader = moss.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (*color, 1)
    shader.inputs["Roughness"].default_value = 1
    moss_materials.append(moss)

vertices = []
faces = []
indices = []


def add_face(points, shade):
    start = len(vertices)
    vertices.extend(tuple(point) for point in points)
    faces.append(tuple(range(start, len(vertices))))
    indices.append(shade)


def ribbon(start, end, width, shade):
    direction = end - start
    side = Vector((-direction.y, direction.x, 0)).normalized() * width
    add_face((start - side, start + side, end + side * 0.55, end - side * 0.55), shade)


patches = []
growth_centers = [random.uniform(0, 2 * pi) for _ in range(16)]
for index in range(132):
    angle = random.choice(growth_centers) + random.gauss(0, 0.055)
    if index % 11 == 0:
        radius = 1.34
        angle = random.randrange(8) * 2 * pi / 8 + random.uniform(-0.05, 0.05)
        height = 0.18
    elif index % 6 == 0:
        radius = 2.44
        angle = (random.randrange(12) + 0.5) * 2 * pi / 12
        height = 0.288
    else:
        radius = random.choice((1.78, 1.85, 1.91, 2.08, 2.16, 2.23))
        height = 0.29
    spread_angle = random.uniform(0.025, 0.07)
    spread_radius = random.uniform(0.045, 0.10)
    patches.append((angle, radius, height, spread_angle, spread_radius))

for angle, radius, height, spread_angle, spread_radius in patches:
    # A low, ragged carpet follows the face of the rim; fine shoots grow from it.
    center = len(vertices)
    vertices.append((radius * cos(angle), radius * sin(angle), height + 0.018))
    inner = []
    outer = []
    edge_noise = [random.uniform(0.78, 1.23) for _ in range(18)]
    for factor, indices_list in ((0.56, inner), (1.0, outer)):
        for side in range(18):
            a = side * 2 * pi / 18
            extent = edge_noise[side] * factor
            da = cos(a) * spread_angle * extent
            dr = sin(a) * spread_radius * extent
            r = radius + dr
            indices_list.append(len(vertices))
            vertices.append((r * cos(angle + da), r * sin(angle + da), height + (0.012 if factor < 1 else 0.002) + random.uniform(-0.004, 0.004)))
    for side in range(18):
        next_side = (side + 1) % 18
        faces.append((center, inner[side], inner[next_side]))
        indices.append(0)
        faces.append((inner[side], outer[side], outer[next_side], inner[next_side]))
        indices.append(0)

    for _ in range(random.randint(95, 155)):
        shoot_angle = angle + random.gauss(0, spread_angle * 0.46)
        shoot_radius = radius + random.gauss(0, spread_radius * 0.48)
        x = shoot_radius * cos(shoot_angle)
        y = shoot_radius * sin(shoot_angle)
        size = random.uniform(0.012, 0.045)
        lean = random.uniform(0, 2 * pi)
        base = Vector((x, y, height + 0.018))
        tip = base + Vector((cos(lean) * size * 0.55, sin(lean) * size * 0.55, size * random.uniform(0.6, 1.4)))
        ribbon(base, tip, size * 0.09, random.choices((0, 1, 2), weights=(2, 6, 2))[0])

    for _ in range(random.randint(8, 16)):
        stem_angle = angle + random.gauss(0, spread_angle * 0.32)
        stem_radius = radius + random.gauss(0, spread_radius * 0.32)
        base = Vector((stem_radius * cos(stem_angle), stem_radius * sin(stem_angle), height + 0.02))
        direction = random.uniform(0, 2 * pi)
        planar = Vector((cos(direction), sin(direction), 0))
        length = random.uniform(0.07, 0.14)
        bend = Vector((0, 0, random.uniform(0.025, 0.06)))
        middle = base + planar * length * 0.45 + bend
        tip = base + planar * length + bend * 1.45
        shade = random.choice((1, 1, 2))
        ribbon(base, middle, 0.0035, shade)
        ribbon(middle, tip, 0.0025, shade)
        sideways = Vector((-planar.y, planar.x, 0))
        for leaf_index in range(4):
            t = 0.28 + leaf_index * 0.17
            root = base.lerp(tip, t)
            leaf_size = random.uniform(0.018, 0.038) * (1 - t * 0.35)
            for sign in (-1, 1):
                end = root + sideways * sign * leaf_size + planar * leaf_size * 0.45 + Vector((0, 0, leaf_size * 0.32))
                ribbon(root, end, leaf_size * 0.15, shade)

moss_mesh = bpy.data.meshes.new("moss tufts mesh")
moss_mesh.from_pydata(vertices, [], faces)
moss_mesh.update()
moss_obj = bpy.data.objects.new("Crevice moss and tooth growth", moss_mesh)
bpy.context.collection.objects.link(moss_obj)
for moss in moss_materials:
    moss_mesh.materials.append(moss)
for face, index in zip(moss_mesh.polygons, indices):
    face.material_index = index
    face.use_smooth = True

metal.rotation_euler[0] = pi / 2
moss_obj.rotation_euler[0] = pi / 2

scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.render.film_transparent = True
scene.render.resolution_x = 800
scene.render.resolution_y = 800
scene.cycles.samples = 32
bpy.ops.object.camera_add(location=(0, -8.5, 0))
camera = bpy.context.object
camera.name = "Gear preview camera"
direction = Vector((0, 0, 0)) - camera.location
camera.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
camera.data.type = "ORTHO"
camera.data.ortho_scale = 6.5
scene.camera = camera
for name, location, power, color in (
    ("Soft top light", (-4, -4, 5), 850, (1, 0.93, 0.83)),
    ("Cool fill", (4, -3, 2), 500, (0.64, 0.82, 1)),
):
    bpy.ops.object.light_add(type="AREA", location=location)
    light = bpy.context.object
    light.name = name
    light.data.energy = power
    light.data.color = color
    light.data.shape = "DISK"
    light.data.size = 5
    light.rotation_euler = (Vector((0, 0, 0)) - light.location).to_track_quat("-Z", "Y").to_euler()

BLEND.parent.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=str(BLEND))
bpy.ops.object.select_all(action="DESELECT")
metal.select_set(True)
moss_obj.select_set(True)
bpy.context.view_layer.objects.active = metal
bpy.ops.export_scene.gltf(
    filepath=str(GLB),
    export_format="GLB",
    use_selection=True,
    export_yup=True,
    export_draco_mesh_compression_enable=True,
    export_draco_mesh_compression_level=6,
)
print(f"EXPORTED gear to {GLB} ({GLB.stat().st_size} bytes)", flush=True)
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.render.filepath = str(ROOT / "dist" / "assets" / "mossy_gear_preview.png")
bpy.ops.render.render(write_still=True)
print("RENDERED gear preview", flush=True)
