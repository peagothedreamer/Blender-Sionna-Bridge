"""Generate the self-contained example after the MIMO round trip."""
from pathlib import Path
import sys
import bpy

base = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(base))
import sionna_bridge as bridge

bridge.register()
ctx = bpy.context
old = ctx.scene
scene = bridge.demo.example(ctx)
bpy.data.scenes.remove(old)
scene.srt.simplify = True
scene.srt.recenter = True
scene.srt.tx_ant, scene.srt.rx_ant = 4, 2
scene.srt.backend = 'LOCAL'
scene.srt.directory = '//radio_runs/'
bridge.demo.node(ctx, 'TX', (-4,2,3))
bridge.demo.node(ctx, 'RX', (3,1,2))
folder = base/'dist'/'mimo'
obj = bridge.demo.draw_paths(ctx, bridge.read(folder, 'job.json'), bridge.read(folder, 'result.json'))
mat = bpy.data.materials.new('Preview amber')
mat.diffuse_color = (1, .32, .025, 1)
obj.data.materials.append(mat)
for area in ctx.screen.areas:
    if area.type == 'VIEW_3D':
        view = area.spaces.active
        view.shading.color_type = 'MATERIAL'
        view.overlay.show_floor = False
        view.overlay.show_axis_x = False
        view.overlay.show_axis_y = False
        view.region_3d.view_distance = 23
        view.region_3d.view_location = (0, 1, 1.75)
        view.show_region_ui = True
ctx.view_layer.update()
bpy.ops.wm.save_as_mainfile(filepath=str(base/'dist'/'RadioLab.blend'), compress=True)
