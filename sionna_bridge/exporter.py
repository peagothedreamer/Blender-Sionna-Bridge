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
from .solver import MAX_GHZ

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


def bake(mesh, world, angle, stats):
    mesh.calc_loop_triangles()
    stats['input_triangles'] += len(mesh.loop_triangles)
    if angle and len(mesh.polygons) > 1:
        bm = bmesh.new()
        try:
            bm.from_mesh(mesh)
            bm.normal_update()
            bmesh.ops.dissolve_limit(bm, angle_limit=angle, verts=bm.verts[:],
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


def export(context, *, compare=False, plan=None):
    start = time.perf_counter()
    settings = context.scene.srt
    if context.mode != 'OBJECT':
        raise ValueError("请切换到物体模式 / Object Mode")
    if plan is not None and compare:
        raise ValueError("批量任务需要独立导出")
    lab = getattr(context.scene,'srt_lab',None)
    if lab and (lab.diffuse or lab.diffraction):
        modes = plan.get('modes') if plan else None
        if (compare or (settings.simplify and plan is None) or
                any(mode!='native' for mode in (modes or [settings.ray_mode]))):
            raise ValueError('漫反射和绕射请使用完整网格与原生追踪，关闭简化对照')
    if not settings.directory or (settings.directory.startswith('//') and not bpy.data.filepath):
        raise ValueError("请先保存 .blend 或选择绝对输出路径")
    base = Path(bpy.path.abspath(settings.directory)).resolve()
    base.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix='rt_', dir=base))
    try:
        if compare:
            from . import geometry, panels
            panel_study = settings.panel_merge or settings.ray_mode == 'planes'
            verify = settings.verify or panel_study
            terrain = settings.terrain if verify else None
            if terrain and panel_study:
                raise ValueError("规则平面对照与高度场保护不能同时使用，请清空保护地形或改用稀疏候选")
            if verify and settings.samples<2:
                raise ValueError("双档采样至少需要 2 个样本")
            levels = {'reference': 0., 'planar': .001, 'coarse': .12}
            if terrain:
                levels = {'reference': 0.}
            elif panel_study:
                levels = {'reference': 0., 'panels': 0.}
            configs = {}
            for name, angle in levels.items():
                folder = root / name
                folder.mkdir()
                configs[name] = _write(context, folder, time.perf_counter(), angle,
                    deterministic=True,terrain=terrain, panel_merge=(name=='panels'),
                    audit=panel_study, baseline=(panel_study and name=='reference'))
            limits = dict(gain_db=settings.gain_tol, delay_ns=settings.delay_tol,
                          nmse_db=settings.nmse_tol, bandwidth_mhz=settings.bandwidth,
                          tones=65)
            if verify:
                if terrain:
                    if settings.trace_guard and (len(configs['reference']['materials'])!=1
                                                 or settings.refraction or settings.depth<1):
                        raise ValueError('核验一次反射需要单独的地形网格、关闭折射并设置深度至少为 1')
                    observations = geometry.terrain_models(root,configs['reference'],
                        settings.clearance_tol,settings.height_tol,Batch,trace_guard=settings.trace_guard)
                    if configs['reference'].get('terrain_first'):
                        stations = observations['reference']['vertical_m'].values()
                        if any(down is None or down<=.01 or up is not None for down,up in stations):
                            raise ValueError('解析一次反射需要所有站点在地形覆盖范围内且高于地形 1 cm')
                else:
                    t0 = time.perf_counter()
                    observations = {k:geometry.inspect(root/k,cfg) for k,cfg in configs.items()}
                    observations['gates'] = {k:geometry.gate(observations['reference'],observations[k],
                        settings.clearance_tol) for k in configs if k!='reference'}
                    if panel_study:
                        try:
                            observations['oracle'] = geometry.panel_oracle(root/'reference',
                                                                          configs['reference'])
                        except panels.Ineligible as reason:
                            observations['oracle_unavailable'] = str(reason)
                    observations['geometry_s'] = time.perf_counter()-t0
                mode = 'terrain' if terrain else 'panels' if panel_study else 'angle'
                limits['validation'] = dict(mode=mode,
                    clearance_m=settings.clearance_tol,geometry=observations,
                    preparation_s=time.perf_counter()-start)
                if panel_study and settings.time_gate:
                    limits['validation']['choose_by_time'] = True
            (root/'study.json').write_text(json.dumps(limits, indent=2, allow_nan=False),
                                           encoding='utf8')
        elif plan is not None:
            from . import experiments
            config = _write(context,root,start,0.,deterministic=True,audit=True,plan=plan)
            experiments.validate(plan,config,MAX_GHZ)
            (root/'plan.json').write_text(json.dumps(plan,indent=2,allow_nan=False),encoding='utf8')
        else:
            angle = .001 if settings.simplify and settings.ray_mode!='planes' else 0.
            _write(context, root, start, angle)
    except Exception:
        shutil.rmtree(root, ignore_errors=True)
        raise
    return root


def _write(context, root, start, angle, deterministic=False,terrain=None, *,
           panel_merge=False, audit=False, baseline=False,plan=None):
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
    grid = plan is not None and plan['kind']=='grid'
    if grid:
        from .experiments import grid_nodes
        nodes = [n for n in nodes if n['role']=='TX']+grid_nodes(plan)
        if len(set(n['label'] for n in nodes))!=len(nodes):
            raise ValueError('TX 与网格探针同名，请重命名 TX')
    if {n['role'] for n in nodes} != {'TX', 'RX'}:
        raise ValueError("需要至少一个可见 TX 和 RX")
    origin = (np.array(next(n['position'] for n in nodes if n['role'] == 'TX'))
              if s.recenter else np.zeros(3))
    for n in nodes:
        n['position'] = (n['position'] - origin).tolist()
    positions = {r:[tuple(np.float32(n['position'])) for n in nodes if n['role']==r]
                 for r in ('TX','RX')}
    if set(positions['TX']).intersection(positions['RX']):
        raise ValueError("TX / RX 位置重合")
    if grid and len(set(positions['RX']))!=len(positions['RX']):
        raise ValueError('网格坐标在单精度下重叠，请增大间距或启用以 TX 为原点')
    (root / 'meshes').mkdir()
    batches = {}
    terrain_index = None
    stats = dict(input_triangles=0, degenerate=0, mesh_instances=0, fallback_triangles=0)
    if panel_merge:
        if angle or terrain is not None:
            raise ValueError("规则平面合并不能同时使用角度或高度场简化")
        from .panels import reduce_panels
        stats.update(panel_removed=0, panel_s=0.)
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
            xyz, tri, slots = bake(mesh, world, angle, stats)
            if panel_merge:
                t0 = time.perf_counter()
                before = len(tri)
                tri, slots = reduce_panels(xyz, tri, slots)
                stats['panel_removed'] += before-len(tri)
                stats['panel_s'] += time.perf_counter()-t0
            is_ground = terrain is not None and obj.original==terrain
            if is_ground:
                if terrain_index is not None or len(np.unique(slots))!=1:
                    raise ValueError("高度场需要单一材质槽和唯一可见实例")
                terrain_index = len(batches)
            stats['mesh_instances'] += 1
            for i in np.unique(slots):
                mat = obj.material_slots[int(i)].material if i < len(obj.material_slots) else None
                kind, thickness, fallback = radio(mat, s)
                if (plan is None or grid) and s.ghz > MAX_GHZ.get(kind, 100):
                    raise ValueError(f"{kind} 不支持当前载频，最高 {MAX_GHZ[kind]} GHz")
                key = (kind, thickness, is_ground)
                if key not in batches:
                    batches[key] = Batch(root, len(batches), key[:2])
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
                  tx_ant=s.tx_ant, rx_ant=s.rx_ant, simplify=bool(angle or panel_merge), angle_rad=angle,
                  deterministic=deterministic, solver=dict(max_depth=s.depth, samples_per_src=s.samples,
                  max_num_paths_per_src=s.cap, seed=s.seed, refraction=s.refraction))
    config['record_paths'] = True
    lab = getattr(context.scene,'srt_lab',None)
    if lab and lab.arrays:
        from .array_model import settings,ports
        config['arrays'] = {side:settings(s,lab,side) for side in ('tx','rx')}
        for side,array in config['arrays'].items():
            config[side+'_ant'] = ports(array)
    if lab and lab.diffuse:
        config['solver']['diffuse_reflection'] = True
        config['scattering_coefficient'] = float(lab.scattering)
    if lab and lab.diffraction:
        config['solver'].update(diffraction=True,edge_diffraction=lab.edge)
    if plan is not None and not grid:
        config['frequency_hz'] = plan['ghz'][0]*1e9
    if terrain is not None:
        if terrain_index is None:
            raise ValueError("请指定可见的高度场网格，或清空地形选择")
        config['terrain_index'] = terrain_index
        if s.trace_guard and s.ray_mode=='sparse' and s.terrain_first:
            if s.depth<2:
                raise ValueError('解析一次反射的双档核验需要最大深度至少为 2')
            config.update(terrain_first=True,audit_paths=True)
    if audit:
        config['audit_paths'] = True
    if not baseline and s.ray_mode != 'native':
        config.update(ray_mode=s.ray_mode, deterministic=True)
    (root / 'job.json').write_text(json.dumps(config, indent=2, ensure_ascii=False,
                                              allow_nan=False), encoding='utf8')
    return config
