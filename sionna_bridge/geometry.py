# SPDX-License-Identifier: GPL-3.0-or-later
"""Geometry checks on the same world-space triangles sent to the solver."""
import json
import shutil
from time import perf_counter
import xml.etree.ElementTree as ET

from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np

from . import terrain as terrain_ops
from . import panels


def read_mesh(path):
    header, data = path.read_bytes().split(b'end_header\n',1)
    n = int(header.split(b'element vertex ')[1].split()[0])
    vertices = np.frombuffer(data,'<f4',count=3*n).reshape(n,3)
    records = np.frombuffer(data,[('n','u1'),('v','<i4',3)],offset=12*n)
    if not (records['n']==3).all():
        raise ValueError('Expected triangulated PLY')
    return vertices,records['v'].copy()


def tree(vertices,faces):
    return BVHTree.FromPolygons(vertices.tolist(),faces.tolist(),all_triangles=True)


def clear(trees,a,b):
    a,b = Vector(a),Vector(b)
    distance = (b-a).length
    if distance<=.0002:
        return False
    d = (b-a).normalized()
    return all(t.ray_cast(a+.0001*d,d,distance-.0002)[0] is None for t in trees)


def links(nodes):
    return [(tx,rx) for tx in nodes if tx['role']=='TX'
            for rx in nodes if rx['role']=='RX']


def probe(trees,nodes):
    vertical = {}
    for node in nodes:
        p = Vector(node['position'])
        distances = []
        for dz in (-1,1):
            hits = [t.ray_cast(p,(0,0,dz))[3] for t in trees]
            distances.append(min((v for v in hits if v is not None),default=None))
        vertical[node['label']] = distances
    los = [dict(tx=t['label'],rx=r['label'],visible=clear(trees,t['position'],r['position']))
           for t,r in links(nodes)]
    return dict(vertical_m=vertical,los=los)


def gate(ref,other,tolerance):
    delta = 0.
    changes = set()
    for key,values in ref['vertical_m'].items():
        for a,b in zip(values,other['vertical_m'][key],strict=True):
            if a is not None and b is not None:
                delta = max(delta,abs(a-b))
            if (a is None)!=(b is None) or (a is not None and b is not None and abs(a-b)>tolerance):
                changes.add(key)
    los = [item for item,orig in zip(other['los'],ref['los'],strict=True) if orig!=item]
    return dict(passed=not changes and not los,max_clearance_delta_m=delta,
                clearance_changes=sorted(changes),los_changes=los)


def inspect(folder,cfg):
    trees = [tree(*read_mesh(folder/'meshes'/m['file'])) for m in cfg['materials']]
    return probe(trees,cfg['nodes'])


def panel_oracle(folder, cfg):
    """Check finite specular paths on the full export with Blender's BVH."""
    opts = cfg['solver']
    if opts['refraction']:
        raise panels.Ineligible('unsupported_interactions')
    meshes = [read_mesh(folder/'meshes'/m['file']) for m in cfg['materials']]
    keys, _ = panels.support_planes(meshes)
    pairs = links(cfg['nodes'])
    nt = sum(node['role']=='TX' for node in cfg['nodes'])
    chains = panels.sequences(len(keys),opts['max_depth'],nt,len(pairs)//nt,
                              opts['max_num_paths_per_src'])
    trees = [tree(*mesh) for mesh in meshes]
    def first_hit(a,b):
        # Work from a point slightly beyond the preceding hit to avoid
        # self-intersection. A hole or a nearer surface invalidates the chain.
        start, end = Vector(a), Vector(b)
        ray = (end-start).normalized()
        distances = [t.ray_cast(start+.0001*ray,ray,(end-start).length+.001)[3]
                     for t in trees]
        hit = min((d for d in distances if d is not None),default=None)
        return hit is not None and abs(hit+.0001-(end-start).length) <= .001

    rows = []
    for tx,rx in pairs:
        src, dst = tx['position'], rx['position']
        paths = [[]] if np.linalg.norm(np.subtract(src,dst))>.01 and clear(trees,src,dst) else []
        for via in panels.unfold(src,dst,keys,chains):
            if clear(trees,via[0],src) and all(first_hit(a,b) for a,b in
                    zip([dst,*via[:0:-1]],via[::-1],strict=True)):
                paths.append(via.tolist())
        rows.append(dict(tx=tx['label'],rx=rx['label'],paths=paths))
    return dict(planes=keys,chains=len(chains),min_segment_m=.01,links=rows)


def reflections(ground,trees,nodes):
    result = {}
    for tx,rx in links(nodes):
        a,b = np.array(tx['position']),np.array(rx['position'])
        points = terrain_ops.mirror_points(ground,a,b)
        result[(tx['label'],rx['label'])] = sorted(
            p.tolist() for p in points if clear(trees,p,a) and clear(trees,p,b))
    return result


def edges(faces):
    pairs = faces[:,[0,1,1,2,2,0]].reshape(-1,2)
    _,first,idx,count = np.unique(np.sort(pairs,axis=1),axis=0,return_index=True,
                                  return_inverse=True,return_counts=True)
    sign = np.where(pairs[:,0]<pairs[:,1],1,-1)
    balance = np.bincount(idx.ravel(),weights=sign)
    if np.any(count>2) or np.any((count==2)&(balance!=0)):
        raise ValueError('地形共享边异常')
    return {tuple(pair) for pair in pairs[first[count==1]]}


def write_candidate(src,out,xyz,faces,index,config,stats,batch_type):
    cfg = json.loads(json.dumps(config))
    (out/'meshes').mkdir(parents=True)
    for i,m in enumerate(cfg['materials']):
        if i!=index:
            shutil.copyfile(src/'meshes'/m['file'],out/'meshes'/m['file'])
            continue
        batch = batch_type(out,i,(m['itu'],m['thickness_m']))
        batch.append(xyz,faces)
        cfg['materials'][i] = batch.finish(ET.Element('scene'))
        if cfg['materials'][i]['file']!=m['file']:
            raise ValueError('Terrain filename mismatch')
    shutil.copyfile(src/'scene.xml',out/'scene.xml')
    cfg.update(simplify=True,terrain=stats)
    cfg['stats'].pop('export_s',None)
    cfg['stats'].update(output_triangles=sum(m['triangles'] for m in cfg['materials']),
                        mesh_bytes=sum(m['bytes'] for m in cfg['materials']))
    (out/'job.json').write_text(json.dumps(cfg,indent=2,allow_nan=False),encoding='utf8')
    return cfg


def terrain_models(root,cfg,tolerance,height,batch_type,*,trace_guard=False):
    start = perf_counter()
    src = root/'reference'
    index = cfg['terrain_index']
    nodes = cfg['nodes']
    xyz,faces = read_mesh(src/'meshes'/cfg['materials'][index]['file'])
    terrain_ops.grid(xyz,faces)
    outer = edges(faces)
    fixed = [tree(*read_mesh(src/'meshes'/m['file'])) for i,m in enumerate(cfg['materials']) if i!=index]
    original = xyz[faces].astype(float)
    trees = fixed+[tree(xyz,faces)]
    ref = probe(trees,nodes)
    baseline = reflections(original,trees,nodes)
    margin = terrain_ops.MARGIN
    lo,hi = original.min(axis=1)-margin,original.max(axis=1)+margin
    mask = np.zeros(len(faces),bool)
    for node in nodes:
        p = node['position']
        mask |= (lo[:,0]<=p[0])&(hi[:,0]>=p[0])&(lo[:,1]<=p[1])&(hi[:,1]>=p[1])
    for tx,rx in links(nodes):
        mask |= terrain_ops.intersects(lo,hi,tx['position'],rx['position'])
    report = dict(reference=ref,reference_points=sum(map(len,baseline.values())),
                  margin_m=margin,match_m=terrain_ops.MATCH_M,height_limit_m=height,
                  rounds=[],gates={})
    def records(points):
        return [dict(tx=t,rx=r,points=pts) for (t,r),pts in points.items()]

    if trace_guard:
        report['trace_guard'] = {'reference':records(baseline)}
    for step in range(terrain_ops.MAX_ROUNDS+1):
        reduced,stats = terrain_ops.reduce_grid(xyz,faces,mask,height)
        pts = xyz[reduced].astype(float)
        if edges(reduced)!=outer or np.any(np.cross(pts[:,1]-pts[:,0],pts[:,2]-pts[:,0])[:,2]<=0):
            raise ValueError('地形边界或三角形朝向异常')
        if not set(map(tuple,faces[mask])).issubset(map(tuple,reduced)):
            raise ValueError('受保护三角形缺失')
        trees = fixed+[tree(xyz,reduced)]
        mirrors = reflections(pts,trees,nodes)
        diff = terrain_ops.compare_points(baseline,mirrors)
        stats.update(round=step,triangles=len(reduced),missing=diff['missing'],added=diff['added'])
        report['rounds'].append(stats)
        next_mask = terrain_ops.repair_mask(mask,lo,hi,diff,True)
        final = step==terrain_ops.MAX_ROUNDS or np.array_equal(mask,next_mask)
        for name,save in [('guarded',step==0),('repaired',final)]:
            if not save:
                continue
            if trace_guard:
                report['trace_guard'][name] = records(mirrors)
            candidate = write_candidate(src,root/name,xyz,reduced,index,cfg,stats,batch_type)
            observations = inspect(root/name,candidate)
            report[name] = observations
            check = gate(ref,observations,tolerance)
            check.update(missing=len(diff['missing']),added=len(diff['added']))
            check['passed'] = check['passed'] and not any(diff.values())
            report['gates'][name] = check
        if final:
            break
        mask = next_mask
    report['geometry_s'] = perf_counter()-start
    return report
