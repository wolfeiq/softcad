from pathlib import Path
import bpy

source = Path(__file__).resolve().parent / 'source' / 'mint_fluorite.blend'
bpy.ops.wm.open_mainfile(filepath=str(source))
for obj in bpy.context.scene.objects:
    if obj.type == 'MESH' and obj.name.startswith(('Large fluorite cube','Small fluorite cube','Fluorite cleave')):
        print('CRYSTAL',obj.name,len(obj.data.vertices),len(obj.data.polygons),len(obj.data.materials),len(obj.data.uv_layers))
print('ENGINE',bpy.context.scene.render.engine)
