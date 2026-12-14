"""Run in Blender factory settings or pass --installed for an installed ZIP."""
import json
from pathlib import Path
import sys

import bpy
import numpy as np

root = Path(__file__).resolve().parents[1]
if '--installed' in sys.argv:
    import bl_ext.user_default.sionna_bridge as bridge
else:
    sys.path.insert(0, str(root))
    import sionna_bridge as bridge
    bridge.register()

ctx = bpy.context
action = bpy.ops.srt.action
action(action='DEMO')
s = ctx.scene.srt
s.directory = str(root/'runs')
s.recenter = True
action(action='CHECK')
action(action='EXPORT')
job = bridge.read(Path(s.last), 'job.json')
assert job['stats']['output_triangles'] == 4
assert job['stats']['input_triangles'] == 2050
assert len(ctx.scene.objects['Ground'].data.polygons) == 1024


def run():
    action(action='RUN')
    folder = Path(s.last)
    print(folder, flush=True)
    if bridge._jobs[-1][0].wait(timeout=300):
        raise RuntimeError((folder/'solver.log').read_text(errors='replace')[:1100])
    bridge.poll_jobs()
    result = bridge.read(folder, 'result.json')
    assert result['variant'].startswith('cuda')
    with np.load(folder/'cir.npz') as z:
        assert list(z['a'].shape) == result['shape']
        assert z['valid'].sum() == sum(l['paths'] for l in result['links'])
        assert np.iscomplexobj(z['a'])
    return result


if '--ssh' in sys.argv:
    s.backend = 'SSH'
    s.depth = 0
    result = run()
    link = result['links'][0]
    assert link['paths'] == 1
    assert abs(link['first_ns'] - 1e10/299792458) < 1e-4
    assert abs(link['gain_db'] - 20*np.log10(299792458/(4*np.pi*3.5e9*10))) < .005
    ctx.scene.objects['RX'].location.z = -1.5
    result = run()
    assert result['links'][0]['paths'] == 0
    assert result['links'][0]['gain_db'] is None
    ctx.scene.objects['RX'].location.z = 1.5
    s.depth, s.tx_ant, s.rx_ant = 2, 4, 2
    bridge.demo.node(ctx, 'TX', (-4,2,3))
    bridge.demo.node(ctx, 'RX', (3,1,2))
    result = run()
    assert result['shape'][:4] == [2,2,2,4] and len(result['links']) == 4
    assert all(l['paths'] >= 2 for l in result['links'])
    action(action='RAYS')
    paths = next(o for o in ctx.scene.objects if o.srt_role == 'IGNORE')
    assert len(paths.data.splines) == len(result['rays'])

# Exercise evaluated modifiers, mirrored mesh, material split and fallback.
ground = ctx.scene.objects['Ground']
ground.data.materials.append(ctx.scene.objects['Facade'].active_material)
ground.data.polygons[0].material_index = 1
ground.scale.x = -1
ground.modifiers.new('repeat', 'ARRAY').count = 2
ctx.scene.unit_settings.scale_length = .1
s.simplify = False
action(action='EXPORT')
job = bridge.read(Path(s.last), 'job.json')
assert job['stats']['output_triangles'] == 4098
assert next(m for m in job['materials'] if m['itu']=='brick')['triangles'] == 6
assert abs(job['origin_m'][0]+.5) < 1e-6
s.strict = True
ground.data.materials.clear()
try:
    bridge.exporter.export(ctx)
except ValueError as err:
    assert 'Unmapped' in str(err)
else:
    raise AssertionError('Unmapped material accepted')
if '--installed' not in sys.argv:
    bridge.unregister()
print("SIONNA BRIDGE PASS")
