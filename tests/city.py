"""Blender headless benchmark for the untransformed Sionna RT 2.1 SF fixture."""
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import sionna_bridge as bridge


def load_fixture(path):
    root = ET.parse(path)
    assert not root.findall('.//transform')
    mats = {}
    for b in root.findall('bsdf'):
        mat = bpy.data.materials.new(b.attrib['id'])
        mat.srt_type = b.find('string').attrib['value']
        mat.srt_thickness = float(b.find('float').attrib['value'])
        mats[mat.name] = mat
    for shape in root.findall('shape'):
        filename = path.parent / shape.find('string').attrib['value']
        header, body = filename.read_bytes().split(b'end_header\n', 1)
        assert b'binary_little_endian' in header
        nv = int(header.split(b'element vertex ')[1].split()[0])
        nf = int(header.split(b'element face ')[1].split()[0])
        stride = header.count(b'property float')
        xyz = np.frombuffer(body, '<f4', count=nv*stride).reshape(nv, stride)
        faces = np.frombuffer(body, [('n','u1'), ('v','<i4',3)], offset=nv*stride*4)
        assert len(faces) == nf and (faces['n'] == 3).all()
        mesh = bpy.data.meshes.new('city')
        mesh.from_pydata(xyz[:, :3].tolist(), [], faces['v'].tolist())
        mesh.materials.append(mats[shape.find('ref').attrib['id']])
        bpy.context.scene.collection.objects.link(bpy.data.objects.new('building', mesh))


bridge.register()
bpy.context.window.scene = bpy.data.scenes.new("SF benchmark")
ctx = bpy.context
load_fixture(Path(sys.argv[sys.argv.index('--')+1]))
bridge.demo.node(ctx, 'TX', (0, 0, 120))
bridge.demo.node(ctx, 'TX', (-150, 30, 100))
bridge.demo.node(ctx, 'RX', (80, 100, 80))
bridge.demo.node(ctx, 'RX', (70, -90, 60))
s = ctx.scene.srt
s.directory = str(ROOT/'runs')
s.strict = True
s.tx_ant, s.rx_ant = 4, 2
s.backend = 'SSH'
s.samples = 100000
paths = []
for simplify in [False, True]:
    s.simplify = simplify
    folder = bridge.exporter.export(ctx)
    cfg = bridge.read(folder, 'job.json')
    print(folder, cfg['stats'], flush=True)
    assert cfg['stats']['mesh_instances'] == 4735
    assert cfg['stats']['shapes'] == 3
    paths.append(str(folder))
    if '--ssh' in sys.argv:
        proc = bridge.launch(s, folder)
        assert proc.wait(timeout=600) == 0, (folder/'solver.log').read_text()[:1000]
        result = bridge.read(folder, 'result.json')
        assert result['variant'].startswith('cuda')
        assert result['shape'][:4] == [2, 2, 2, 4]
        print(result['links'], flush=True)
(ROOT/'runs'/'city.json').write_text(json.dumps(paths))
bridge.unregister()
