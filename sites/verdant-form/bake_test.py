from pathlib import Path
import bpy

root = Path(__file__).resolve().parent
bpy.ops.wm.open_mainfile(filepath=str(root / 'source' / 'mint_fluorite.blend'))
obj = bpy.data.objects['Large fluorite cube 01']
image = bpy.data.images.new('crystal-test-color', width=1024, height=1024, alpha=False)
for material in obj.data.materials:
    material.use_nodes = True
    node = material.node_tree.nodes.new('ShaderNodeTexImage')
    node.image = image
    material.node_tree.nodes.active = node
for current in bpy.context.selected_objects:
    current.select_set(False)
obj.select_set(True)
bpy.context.view_layer.objects.active = obj
bpy.context.scene.render.engine = 'CYCLES'
bpy.context.scene.cycles.samples = 16
bpy.context.scene.render.bake.use_pass_direct = False
bpy.context.scene.render.bake.use_pass_indirect = False
bpy.context.scene.render.bake.use_pass_color = True
bpy.context.scene.render.bake.margin = 4
bpy.ops.object.bake(type='DIFFUSE')
image.filepath_raw = str(root / 'bake_test.png')
image.file_format = 'PNG'
image.save()
normal = bpy.data.images.new('crystal-test-normal', width=1024, height=1024, alpha=False)
normal.colorspace_settings.name = 'Non-Color'
for material in obj.data.materials:
    node = material.node_tree.nodes.new('ShaderNodeTexImage')
    node.image = normal
    material.node_tree.nodes.active = node
bpy.ops.object.bake(type='NORMAL', normal_space='TANGENT')
normal.filepath_raw = str(root / 'bake_test_normal.png')
normal.file_format = 'PNG'
normal.save()
