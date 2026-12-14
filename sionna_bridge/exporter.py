# SPDX-License-Identifier: GPL-3.0-or-later
"""Bake the evaluated view layer into metre-space radio meshes."""
import json
import shutil
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import bmesh
import bpy
import numpy as np

MATERIALS = ("concrete", "brick", "glass", "metal", "wood", "plasterboard",
             "ceiling_board", "chipboard", "plywood", "marble", "asphalt_concrete",
             "very_dry_ground", "medium_dry_ground", "wet_ground")


def radio(mat, settings):
    if mat and mat.srt_type != 'AUTO':
        return mat.srt_type, round(mat.srt_thickness, 6), False
    name = mat.name.lower().split('.')[0].replace('itu_', '').replace('itu-', '') if mat else ''
    if name in MATERIALS:
        return name, round(mat.srt_thickness, 6), False
    if settings.strict:
        raise ValueError(f"未映射电磁材质 / Unmapped material: {mat.name if mat else '<empty>'}")
    return settings.fallback, round(settings.thickness, 6), True


class Batch:
    """Spool two binary streams, so memory is bounded by the largest instance."""
    def __init__(self, root, index, key):
        self.id = f'{index:04d}-{key[0]}'
        self.key = key
        self.vertices = self.faces = 0
        self.parts = [root / 'meshes' / (self.id + ext) for ext in ('.v', '.f')]

    def append(self, xyz, triangles):
        indices, inverse = np.unique(triangles.ravel(), return_inverse=True)
        if self.vertices + len(indices) >= 2**31:
            raise ValueError("PLY vertex limit exceeded")
        faces = np.empty(len(triangles), dtype=[('n', 'u1'), ('xyz', '<i4', (3,))])
        faces['n'] = 3
        faces['xyz'] = inverse.reshape(-1, 3) + self.vertices
        for path, block in zip(self.parts, (xyz[indices], faces)):
            with path.open('ab') as stream:
                block.tofile(stream)
        self.vertices += len(indices)
        self.faces += len(faces)

    def finish(self, scene):
        path = self.parts[0].with_suffix('.ply')
        with path.open('wb') as stream:
            stream.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {self.vertices}\n"
                          "property float x\nproperty float y\nproperty float z\n"
                          f"element face {self.faces}\nproperty list uchar int vertex_indices\n"
                          "end_header\n").encode('ascii'))
            for part in self.parts:
                with part.open('rb') as src:
                    shutil.copyfileobj(src, stream)
                part.unlink()
        bid = 'mat-' + self.id
        bsdf = ET.SubElement(scene, 'bsdf', type='itu-radio-material', id=bid)
        ET.SubElement(bsdf, 'string', name='type', value=self.key[0])
        ET.SubElement(bsdf, 'float', name='thickness', value=str(self.key[1]))
        shape = ET.SubElement(scene, 'shape', type='ply', id='mesh-geo-' + self.id)
        ET.SubElement(shape, 'string', name='filename', value='meshes/' + path.name)
        ET.SubElement(shape, 'boolean', name='face_normals', value='true')
        ET.SubElement(shape, 'ref', id=bid, name='bsdf')
        return dict(file=path.name, itu=self.key[0], thickness_m=self.key[1],
                    triangles=self.faces, vertices=self.vertices, bytes=path.stat().st_size)


def bake(mesh, world, simplify, stats):
    mesh.calc_loop_triangles()
    stats['input_triangles'] += len(mesh.loop_triangles)
    if simplify and len(mesh.polygons) > 1:
        bm = bmesh.new()
        try:
            bm.from_mesh(mesh)
            bm.normal_update()
            bmesh.ops.dissolve_limit(bm, angle_limit=0.001, verts=bm.verts[:],
                                     edges=bm.edges[:], delimit={'MATERIAL'})
            bm.to_mesh(mesh)
        finally:
            bm.free()
        mesh.calc_loop_triangles()
    n = len(mesh.loop_triangles)
    xyz = np.empty((len(mesh.vertices), 3), np.float32)
    mesh.vertices.foreach_get('co', xyz.ravel())
    xyz = np.asarray(xyz @ world[:3, :3].T + world[:3, 3], dtype='<f4')
    if not np.isfinite(xyz).all():
        raise ValueError("Invalid coordinates")
    tri = np.empty((n, 3), np.int32)
    slot = np.empty(n, np.int32)
    mesh.loop_triangles.foreach_get('vertices', tri.ravel())
    mesh.loop_triangles.foreach_get('material_index', slot)
    if np.linalg.det(world[:3, :3]) < 0:
        tri = tri[:, ::-1]
    a, b, c = xyz[tri.T].astype(np.float64)
    ok = np.any(np.cross(b-a, c-a) != 0, axis=1)
    stats['degenerate'] += int(n - ok.sum())
    return xyz, tri[ok], slot[ok]


def export(context):
    start = time.perf_counter()
    settings = context.scene.srt
    if context.mode != 'OBJECT':
        raise ValueError("请切换到物体模式 / Object Mode")
    if not settings.directory or (settings.directory.startswith('//') and not bpy.data.filepath):
        raise ValueError("请先保存 .blend 或选择绝对输出路径")
    base = Path(bpy.path.abspath(settings.directory)).resolve()
    base.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix='rt_', dir=base))
    try:
        _write(context, root, start)
    except Exception:
        shutil.rmtree(root, ignore_errors=True)
        raise
    return root


def _write(context, root, start):
    s = context.scene.srt
    unit = context.scene.unit_settings.scale_length
    context.view_layer.update()
    deps = context.evaluated_depsgraph_get()
    nodes = []
    for obj in context.visible_objects:
        if obj.srt_role in {'TX', 'RX'}:
            pos = np.array(obj.evaluated_get(deps).matrix_world.translation) * unit
            rot = obj.evaluated_get(deps).matrix_world.to_euler('XYZ')
            nodes.append(dict(role=obj.srt_role, label=obj.name, position=pos.tolist(),
                              orientation=[rot.z, rot.y, rot.x], dbm=obj.srt_dbm))
    nodes.sort(key=lambda n: (n['role'], n['label']))
    if {n['role'] for n in nodes} != {'TX', 'RX'}:
        raise ValueError("需要至少一个可见 TX 和 RX")
    origin = (np.array(next(n['position'] for n in nodes if n['role'] == 'TX'))
              if s.recenter else np.zeros(3))
    for n in nodes:
        n['position'] = (n['position'] - origin).tolist()
    if any(a['position'] == b['position'] for a in nodes for b in nodes if a['role'] != b['role']):
        raise ValueError("TX / RX 位置重合")
    (root / 'meshes').mkdir()
    batches = {}
    stats = dict(input_triangles=0, degenerate=0, mesh_instances=0, fallback_triangles=0)
    for inst in deps.object_instances:
        obj = inst.object
        if obj.type != 'MESH' or obj.srt_role != 'GEOMETRY' or not inst.show_self:
            continue
        if inst.is_instance and inst.parent and inst.parent.srt_role != 'GEOMETRY':
            continue
        world = np.array(inst.matrix_world, dtype=float)
        world[:3] *= unit
        world[:3, 3] -= origin
        mesh = obj.to_mesh()
        try:
            xyz, tri, slots = bake(mesh, world, s.simplify, stats)
            stats['mesh_instances'] += 1
            for i in np.unique(slots):
                mat = obj.material_slots[int(i)].material if i < len(obj.material_slots) else None
                kind, thickness, fallback = radio(mat, s)
                upper = {'brick': 40, 'plywood': 40, 'marble': 60, 'asphalt_concrete': 40,
                         'very_dry_ground': 10, 'medium_dry_ground': 10, 'wet_ground': 10}
                if s.ghz > upper.get(kind, 100):
                    raise ValueError(f"{kind} 不支持当前载频，最高 {upper[kind]} GHz")
                key = (kind, thickness)
                if key not in batches:
                    batches[key] = Batch(root, len(batches), key)
                faces = tri[slots == i]
                batches[key].append(xyz, faces)
                if fallback:
                    stats['fallback_triangles'] += len(faces)
        finally:
            obj.to_mesh_clear()
    if not batches:
        raise ValueError("没有可导出的有效网格")
    scene = ET.Element('scene', version='2.1.0')
    materials = [b.finish(scene) for b in batches.values()]
    ET.indent(scene)
    ET.ElementTree(scene).write(root / 'scene.xml', encoding='utf-8')
    stats.update(output_triangles=sum(b.faces for b in batches.values()),
                 mesh_bytes=sum(m['bytes'] for m in materials), shapes=len(materials),
                 export_s=time.perf_counter()-start)
    config = dict(schema=1, frequency_hz=round(s.ghz, 6)*1e9, origin_m=origin.tolist(),
                  metres_per_unit=unit, nodes=nodes, materials=materials, stats=stats,
                  tx_ant=s.tx_ant, rx_ant=s.rx_ant, simplify=s.simplify, solver=dict(max_depth=s.depth, samples_per_src=s.samples,
                  max_num_paths_per_src=s.cap, seed=s.seed, refraction=s.refraction))
    (root / 'job.json').write_text(json.dumps(config, indent=2, ensure_ascii=False,
                                              allow_nan=False), encoding='utf8')
