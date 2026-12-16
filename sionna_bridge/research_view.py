# SPDX-License-Identifier: GPL-3.0-or-later
"""Non-propagating overlays created and owned by Sionna Bridge."""
import bpy
import numpy as np

from . import array_model, channel, coverage_map

TAG = 'srt_bridge_preview_v1'
KINDS = {0:'#1cba83',1:'#f59b37',2:'#cf61eb',4:'#3699ff',8:'#e95756',16:'#f4df5f',32:'#89949e'}
RAMP = ['#1b3055','#236495','#0a999a','#7dc787','#f5d35d','#e2542e']
MISSING,FLAGGED = '#77818b','#dd43b5'


def srgb(code):
    rgb = np.array([int(code[i:i+2],16) for i in (1,3,5)])/255.
    return np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)


def palette(n=41):
    stops = np.stack([srgb(s) for s in RAMP])
    r = np.linspace(0,len(stops)-1,n)
    return np.column_stack([np.interp(r,np.arange(len(stops)),c) for c in stops.T])


def color(rgb,label):
    name = 'SRT · '+label
    m = bpy.data.materials.get(name)
    if not m or not m.get(TAG) or not np.allclose(m.diffuse_color[:3],rgb,atol=1.e-5):
        m = bpy.data.materials.new(name)
        m[TAG] = True
        m.diffuse_color = (*rgb,1.)
    return m


def clear(scene,what=None):
    for obj in list(scene.objects):
        if not obj.get(TAG) or (what and obj.get(TAG)!=what) or obj.srt_role!='IGNORE':
            continue
        # Do not unlink from other scenes, or delete independent user data.
        if len(obj.users_scene)>1 or len(obj.users_collection)!=1:
            continue
        mesh = obj.type=='MESH'
        data = obj.data
        bpy.data.objects.remove(obj,do_unlink=True)
        if data and data.users==0 and data.get(TAG):
            (bpy.data.meshes if mesh else bpy.data.curves).remove(data)
    for m in list(bpy.data.materials):
        if m.get(TAG) and m.users==0:
            bpy.data.materials.remove(m)


def attach(context,data,what,label,front):
    data[TAG] = what
    obj = bpy.data.objects.new(label,data)
    obj[TAG] = what
    obj.srt_role = 'IGNORE'
    obj.show_in_front = front
    obj.hide_render = True
    context.scene.collection.objects.link(obj)
    for area in context.screen.areas if context.screen else []:
        if area.type=='VIEW_3D':
            view = area.spaces.active
            if view.shading.type=='SOLID':
                view.shading.color_type = 'MATERIAL'
    return obj


def classified(context,d,lab,*,slots=None,side=None):
    if not d['has_geometry']:
        raise ValueError('此文件未保存交互点，请用新版插件重新求解')
    mask = (np.isin(d['source_slot']+1,slots) if slots is not None else
            np.ones(len(d['kind']),bool) if lab.kind=='ALL' else d['kind']==int(lab.kind))
    if slots is not None and mask.sum()!=len(slots):
        raise ValueError('逐径差异与 CIR 的有效槽位不一致')
    ids = np.flatnonzero(mask)
    ids = ids[np.argsort(-d['power'][ids],kind='stable')]
    selected = ids[:lab.limit] if lab.limit else ids
    scale = context.scene.unit_settings.scale_length
    if side is None:
        clear(context.scene,'paths')
    if not len(selected):
        return None,f"筛选后没有路径 · 全部 {len(mask)} 条"
    curve = bpy.data.curves.new('SRT · Paths','CURVE')
    curve.dimensions = '3D'
    curve.bevel_depth = lab.radius/scale
    curve.bevel_resolution = 2
    if side:
        curve.materials.append(color(srgb('#ff5136' if side=='仅原生' else '#06bdd3'),side))
    else:
        for k,rgb in KINDS.items():
            curve.materials.append(color(srgb(rgb),channel.KINDS[k]))
    for k in selected:
        via = d['via_m'][k,d['events'][k]!=0]
        pts = (np.vstack((d['tx_xyz_m'],via,d['rx_xyz_m']))+d['origin_m'])/scale
        line = curve.splines.new('POLY')
        line.points.add(len(pts)-1)
        line.points.foreach_set('co',np.column_stack((pts,np.ones(len(pts)))).astype('f').ravel())
        line.material_index = 0 if side else list(KINDS).index(int(d['kind'][k]))
    title = 'SRT · '+(side+' · ' if side else '')+f"{d['tx']} → {d['rx']}"
    obj = attach(context,curve,'paths',title,lab.front)
    obj['path_slot_1based'] = (d['source_slot'][selected]+1).tolist()
    obj['path_gain_linear'] = d['power'][selected].tolist()
    obj['path_delay_ns'] = (d['tau_s'][selected]*1.e9).tolist()
    return obj,f"显示 {len(selected)}/{len(ids)} 条 · 全部 {len(mask)} 条"


def cubes(centres,dimensions,flat=False):
    corners = np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                        [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])
    faces = np.array([[3,2,1,0],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]])
    if flat:
        corners,faces = corners[:4].copy(),np.arange(4)[None,:]
        corners[:,2] = 0
    xyz = centres[:,None,:]+.5*corners*dimensions
    indices = faces[None,:,:]+np.arange(len(centres))[:,None,None]*len(corners)
    return xyz.reshape(-1,3),indices.reshape(-1,4),len(faces)


def mesh_data(name,xyz,faces):
    m = bpy.data.meshes.new('SRT · '+name)
    # Avoid a second, much larger list-of-lists copy for a stack of voxels.
    m.vertices.add(len(xyz))
    m.vertices.foreach_set('co',np.ascontiguousarray(xyz,dtype='f').ravel())
    m.loops.add(faces.size)
    m.loops.foreach_set('vertex_index',np.ascontiguousarray(faces,dtype=np.int32).ravel())
    m.polygons.add(len(faces))
    m.polygons.foreach_set('loop_start',np.arange(0,faces.size,faces.shape[1],dtype=np.int32))
    m.update(calc_edges=True)
    return m


def paint(mesh,v,lo,hi,missing=None,flagged=None):
    colors = palette()
    for i,rgb in enumerate(colors):
        mesh.materials.append(color(rgb,f'{i:02d}'))
    fraction = (np.nan_to_num(v,nan=lo)-lo)/(hi-lo)
    ids = np.rint(np.clip(fraction,0.,1.)*(len(colors)-1)).astype(np.int32)
    if missing is not None:
        mesh.materials.append(color(srgb(MISSING),'无路径'))
        mesh.materials.append(color(srgb(FLAGGED),'容量触顶'))
        ids[missing] = len(colors)
        ids[flagged] = len(colors)+1
    mesh.polygons.foreach_set('material_index',ids.ravel())


def coverage(context,data,lab):
    if lab.auto_scale:
        scale = coverage_map.limits(coverage_map.select(data,lab.metric,lab.map_tx))
        if scale:
            lab.low,lab.high = scale
    lo,hi = lab.low,lab.high
    if hi<=lo:
        raise ValueError('色标上限必须大于下限')
    info = coverage_map.select(data,lab.metric,lab.map_tx,lab.layer)
    summary = coverage_map.summary(info,lab.threshold)
    scale = context.scene.unit_settings.scale_length
    slab = lab.layer!=0 or len(data['xyz_m'])==1
    size = .96 if slab else lab.fill
    verts,faces,n = cubes(info['xyz'].reshape(-1,3)/scale,data['spacing_m']*size/scale,slab)
    clear(context.scene,'map')
    mesh = mesh_data('Coverage',verts,faces)
    def expand(name):
        return np.repeat(info[name].ravel(),n)
    values = expand('values')
    paint(mesh,values,lo,hi,~expand('active'),expand('flagged'))
    for name,v,typ in [(lab.metric,values,'FLOAT'),('has_signal',expand('active'),'BOOLEAN'),
                       ('capacity',expand('flagged'),'BOOLEAN'),('probe',expand('probe'),'INT'),
                       ('tx_index',expand('tx'),'INT')]:
        attr = mesh.attributes.new(name,typ,'FACE')
        dtype = {'FLOAT':np.float32,'INT':np.int32,'BOOLEAN':bool}[typ]
        attr.data.foreach_set('value',v.astype(dtype))
    unit = 'dBm' if lab.metric=='rx_dbm' else 'dB'
    label = str(data['tx'][lab.map_tx-1]) if lab.map_tx else '最佳 TX'
    obj = attach(context,mesh,'map',f"SRT · {label} · {lo:g} … {hi:g} {unit}",lab.front)
    obj['legend_min'] = float(lo)
    obj['legend_max'] = float(hi)
    obj['metric'] = lab.metric
    obj['layer'] = lab.layer
    return obj,summary


def antenna(context,lab):
    scene,s = context.scene,context.scene.srt
    target = context.active_object
    if not target or target.srt_role not in ('TX','RX'):
        raise ValueError('先在场景中选中 TX 或 RX')
    context.view_layer.update()
    matrix = target.evaluated_get(context.evaluated_depsgraph_get()).matrix_world
    origin = np.array(matrix.translation)
    rotation = np.array(matrix.to_euler('XYZ').to_matrix())
    scale = scene.unit_settings.scale_length
    cfg = array_model.settings(s,lab,target.srt_role.lower())
    direction,power = array_model.pattern_grid(cfg,array=lab.array_factor)
    db = channel.db(power)
    radius = np.clip(1.+db/lab.range_db,0.,1.)
    xyz = (direction*(.015+.985*radius[...,None])*lab.pattern_m/scale)@rotation.T+origin
    rows,cols = db.shape
    lo = np.arange((rows-1)*cols).reshape(rows-1,cols)
    hi = np.roll(lo,-1,axis=1)
    faces = np.stack((lo,hi,hi+cols,lo+cols),axis=-1).reshape(-1,4)
    clear(scene,'antenna')
    mesh = mesh_data('Pattern',xyz.reshape(-1,3),faces)
    mean = channel.db(power.ravel()[faces].mean(axis=1))
    paint(mesh,mean,-lab.range_db,0.)
    attr = mesh.attributes.new('relative_gain_db','FLOAT','POINT')
    attr.data.foreach_set('value',db.astype('f').ravel())
    mesh.polygons.foreach_set('use_smooth',np.ones(len(faces),bool))
    label = '等幅同相' if lab.array_factor else '单阵元'
    obj = attach(context,mesh,'antenna',f"SRT · {target.name} · {label}",False)
    obj['pattern'] = cfg['pattern']
    obj['polarization'] = cfg['polarization']
    obj['ports'] = array_model.ports(cfg)
    obj['display_radius_m'] = lab.pattern_m
    # The local array is in the YZ plane. A visual magnifier never reaches the solver.
    wavelength = 299792458./(round(s.ghz,6)*1.e9)
    spacing = wavelength*lab.enlarge/scale
    centres = array_model.positions(cfg)*spacing
    cube_size = min(cfg['horizontal_spacing'],cfg['vertical_spacing'])*spacing*.35
    v,f,_ = cubes(centres,np.repeat(cube_size,3))
    m = mesh_data('Elements',v@rotation.T+origin,f)
    m.materials.append(color(srgb('#f2ae2b'),'阵元'))
    markers = attach(context,m,'antenna',f"SRT · {target.name} · 阵元 ×{lab.enlarge:g}",True)
    markers['wavelength_m'] = wavelength
    markers['display_scale'] = lab.enlarge
    return obj,markers
