# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender controls for propagation, experiment runs, analysis and portable data."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import bpy
from bpy.props import (BoolProperty,EnumProperty,FloatProperty,FloatVectorProperty,
                       IntProperty,IntVectorProperty,StringProperty)
import numpy as np

from . import array_model, bands, channel, coverage_map, experiments, exporter, reports, stations
from . import research_view as view
from . import link_preview

_exports = []
SESSION = {'SKIP_SAVE'}
# Blender 5.2 requires explicitly flagging input and output folder properties
# which accept // paths. Older releases expand them without this option.
RELATIVE_PATH = ({'PATH_SUPPORTS_BLEND_RELATIVE'}
                 if 'is_path_supports_blend_relative' in bpy.types.StringProperty.bl_rna.properties
                 else set())
PATTERNS = [('iso','各向同性',''),('dipole','短偶极子',''),('hw_dipole','半波偶极子',''),
            ('tr38901','TR 38.901','')]
POL = [('V','垂直 V',''),('H','水平 H',''),('VH','双极化 V/H',''),('cross','双极化 ±45°','')]


def bridge():
    return sys.modules[__package__]


def metric_changed(self,context):
    start = -110 if self.metric=='rx_dbm' else -140
    self.low,self.high,self.threshold = start,start+80,start+20


class SRT_LabSettings(bpy.types.PropertyGroup):
    arrays: BoolProperty(name='配置平面阵列与极化',description='启用后，主面板的阵元数量对应列数')
    tx_rows: IntProperty(name='行数',min=1,max=64,default=1)
    rx_rows: IntProperty(name='行数',min=1,max=64,default=1)
    tx_dv: FloatProperty(name='竖向间距 / λ',min=.01,max=50,default=.5)
    rx_dv: FloatProperty(name='竖向间距 / λ',min=.01,max=50,default=.5)
    tx_dh: FloatProperty(name='横向间距 / λ',min=.01,max=50,default=.5)
    rx_dh: FloatProperty(name='横向间距 / λ',min=.01,max=50,default=.5)
    tx_pattern: EnumProperty(name='方向图',items=PATTERNS)
    rx_pattern: EnumProperty(name='方向图',items=PATTERNS)
    tx_pol: EnumProperty(name='极化',items=POL)
    rx_pol: EnumProperty(name='极化',items=POL)
    pattern_m: FloatProperty(name='显示半径 (m)',min=.01,max=10000.,default=1.5)
    array_factor: BoolProperty(name='叠加等幅同相阵列因子',default=True)
    range_db: FloatProperty(name='方向图范围 (dB)',default=35.,min=3.,max=100.)
    enlarge: FloatProperty(name='阵元显示倍率',default=1.,min=.01,max=1000.)
    diffuse: BoolProperty(name='漫反射',description='启用并统一设置场景材质的散射系数')
    scattering: FloatProperty(name='散射系数 S',default=.2,min=.001,max=1.,precision=3)
    diffraction: BoolProperty(name='绕射')
    edge: BoolProperty(name='包含自由边缘绕射')
    shape: IntVectorProperty(name='采样数 XYZ',size=3,default=(8,6,2),min=1,max=1024)
    spacing: FloatVectorProperty(name='间距 (m)',size=3,default=(1.,1.,1.),min=.001,precision=3)
    chunk: IntProperty(name='每批接收点',min=1,max=256,default=16)
    reuse: BoolProperty(name='复用静态场景',default=True,
        description='几何、载频和阵列不变时更新接收点，每次重新求解射线路径。关闭可独立加载对照')
    layer: IntProperty(name='高度层',min=0,default=0,description='0 显示所有高度，1 是最低层')
    fill: FloatProperty(name='体素占比',min=.05,max=.98,default=.58)
    map_tx: IntProperty(name='覆盖 TX',min=0,description='0 逐点选择数值最高的 TX，1 表示第一个 TX')
    metric: EnumProperty(name='覆盖量',items=[('rx_dbm','接收功率 (dBm)','各径非相干功率和，加 TX 功率'),
                                          ('gain_db','链路增益 (dB)','不含发射功率')],update=metric_changed)
    low: FloatProperty(name='色标下限',default=-110.)
    auto_scale: BoolProperty(name='各高度共用自动色标',default=True,
                             description='按全部高度的未触顶有效值取范围，关闭可跨实验手动比较')
    high: FloatProperty(name='上限',default=-30.)
    threshold: FloatProperty(name='覆盖阈值',default=-90.)
    probe: IntProperty(name='探针号',default=1,min=1)
    marker_m: FloatProperty(name='RX 标记宽度 (m)',default=.25,min=.001,precision=3)
    coverage_text: StringProperty(options=SESSION)
    coverage_stats: StringProperty(options=SESSION)
    batch_ghz: StringProperty(name='载频 (GHz)',default='')
    batch_depth: StringProperty(name='最大深度',default='1, 2')
    batch_samples: StringProperty(name='每源采样',default='')
    batch_seed: StringProperty(name='随机种子',default='')
    engines: EnumProperty(name='算法对照',items=[
        ('SINGLE','主面板所选算法','每个参数组合计算一次'),
        ('SPARSE','原生与稀疏候选','相同配置对照两次'),
        ('PLANES','原生与平面枚举','相同配置对照两次'),
        ('ALL','原生、稀疏与平面','相同配置对照三次')],default='SPARSE')
    folder: StringProperty(name='已有任务',subtype='DIR_PATH',options=SESSION|RELATIVE_PATH)
    number: IntProperty(name='实验序号',default=1,min=1,options=SESSION,update=link_preview.changed)
    series_count: IntProperty(default=0,options=SESSION)
    series_kind: StringProperty(options=SESSION)
    tx: IntProperty(name='TX 序号',min=1,default=1,update=link_preview.changed)
    rx: IntProperty(name='RX 序号',min=1,default=1,update=link_preview.changed)
    follow_link: BoolProperty(name='切换站点时更新路径',default=True,update=link_preview.changed,
        description='载入或显示分类路径后，选择收发站或更换序号会更新本地预览，无需重新仿真')
    tx_port: IntProperty(name='TX 端口',min=1,default=1)
    rx_port: IntProperty(name='RX 端口',min=1,default=1)
    kind: EnumProperty(name='传播类型',items=[('ALL','全部','')]+[
        (str(k),v,'按整条路径分类') for k,v in channel.KINDS.items()])
    limit: IntProperty(name='最多显示',min=0,default=128,description='按功率降序。0 显示全部，可能耗时较长')
    radius: FloatProperty(name='半径 (m)',default=.015,min=.0001,precision=4)
    front: BoolProperty(name='透过遮挡显示',default=True)
    bandwidth: FloatProperty(name='分析带宽 (MHz)',min=.001,max=10000.,default=100.,precision=3)
    tones: IntProperty(name='频偏点数（奇数）',min=3,max=8193,default=129,step=2)
    bin_ns: FloatProperty(name='时延分箱 (ns)',default=1.,min=.0001,max=1.e6,precision=4)
    angle: EnumProperty(name='角度分箱',items=[(str(v),f'{v}°','') for v in (1,2,3,5,10,15,30,45)],default='5')
    rank_db: FloatProperty(name='秩相对门限 (dB)',min=.1,max=150.,default=30.)
    headline: StringProperty(options=SESSION)
    detail: StringProperty(options=SESSION)
    warning: StringProperty(options=SESSION)
    report: StringProperty(options=SESSION)
    overview: StringProperty(options=SESSION)
    export_python: StringProperty(name='本机 Python',subtype='FILE_PATH',options=SESSION)
    destination: StringProperty(name='另存到',subtype='DIR_PATH',options=SESSION|RELATIVE_PATH)
    fmt: EnumProperty(name='文件格式',items=[('both','MAT 与 HDF5',''),('mat','MAT v5',''),('h5','HDF5','')])
    all_runs: BoolProperty(name='全部实验组或扫频点',default=True)
    derive: BoolProperty(name='附加所选链路的完整 H、谱和奇异值',default=True)
    export_status: StringProperty(options=SESSION)
    export_folder: StringProperty(options=SESSION)


def reset_result(lab):
    link_preview.release(lab.id_data)
    stations.remember(lab.id_data)
    lab.number = lab.tx = lab.rx = 1
    lab.series_kind,lab.series_count = '',0
    lab.headline = lab.detail = lab.warning = lab.report = ''
    lab.overview = ''
    lab.coverage_stats = lab.coverage_text = ''
    lab.export_status = lab.export_folder = ''


def experiment_plan(scene,grid):
    s,lab = scene.srt,scene.srt_lab
    if grid:
        return dict(kind='grid',shape_xyz=list(lab.shape),spacing_m=list(lab.spacing),
                    anchor_m=[float(x)*scene.unit_settings.scale_length for x in scene.cursor.location],
                    chunk=lab.chunk,reuse_scene=lab.reuse)
    nums = experiments.numbers
    return dict(kind='batch',ghz=nums(lab.batch_ghz,round(s.ghz,6)),reuse_scene=lab.reuse,
                depth=nums(lab.batch_depth,s.depth,True),samples=nums(lab.batch_samples,s.samples,True),
                seed=nums(lab.batch_seed,s.seed,True),
                modes={'SINGLE':[s.ray_mode],'SPARSE':['native','sparse'],
                       'PLANES':['native','planes'],'ALL':list(experiments.MODES)}[lab.engines],
                limits=dict(gain_db=s.gain_tol,delay_ns=s.delay_tol,nmse_db=s.nmse_tol,
                            bandwidth_mhz=s.bandwidth,tones=65))


def controls(lab):
    return dict(bandwidth_mhz=lab.bandwidth,tones=lab.tones,bin_ns=lab.bin_ns,
                angle_deg=int(lab.angle),rank_db=lab.rank_db)


def finished(scene,root):
    s,lab = scene.srt,scene.srt_lab
    m = channel.load(root/'series'/'manifest.json')
    if not m['complete'] or len(m['runs'])!=m['count']:
        raise ValueError('实验未完成')
    lab.number = 1
    rows = m['runs']
    lab.series_kind,lab.series_count = m['kind'],len(rows)
    if m['kind']=='grid':
        stat = m['coverage']
        s.status = f"覆盖计算完成 · {stat['points']} 探针 · {len(rows)} 组"
        s.detail = f"有信号 {stat['with_signal']} 点 · 容量触顶 {stat['flagged_points']} 点"
    else:
        candidates = [r for r in rows if r['passed'] is not None]
        s.status = f"参数扫描完成 · {len(rows)} 次"
        if candidates:
            s.status += f" · 对照通过 {sum(r['passed'] for r in candidates)}/{len(candidates)}"
        s.detail = (f"容量触顶 {sum(r['saturated'] for r in rows)} 次 · "
                    f"算法回退 {sum(bool(r['fallback']) for r in rows)} 次")


def launch_series(context,grid):
    scene = context.scene
    b,s = bridge(),scene.srt
    if b._jobs:
        raise ValueError('请等待当前求解结束')
    if s.backend=='SSH' and not s.host.strip():
        raise ValueError('请先填写 SSH 主机别名')
    plan = experiment_plan(scene,grid)
    root = exporter.export(context,plan=plan)
    proc = b.launch(s,root)
    b._jobs.append((proc,root))
    if not bpy.app.timers.is_registered(b.poll_jobs):
        bpy.app.timers.register(b.poll_jobs,persistent=True)
    reset_result(scene.srt_lab)
    s.last,s.sweep_labels,s.detail = str(root),'',''
    s.status = ('覆盖计算' if grid else '参数扫描')+f' · 共 {experiments.size(plan)} 次求解'


def current(scene):
    s,lab = scene.srt,scene.srt_lab
    if not s.last or (Path(s.last)/'worker_failed.txt').exists():
        raise ValueError('请先完成仿真或载入已有结果')
    return Path(s.last),s.preview_band if s.sweep_labels else lab.number


def load_result(scene,context=None):
    s,lab = scene.srt,scene.srt_lab
    if not lab.folder or bridge()._jobs:
        raise ValueError('请在仿真结束后选择任务根目录')
    root = Path(bpy.path.abspath(lab.folder)).resolve()
    cfg,report,path = channel.entry(root)
    z = channel.read(path)
    channel.validate(z)
    channel.devices(cfg,z)
    # Preserve the selected names across two results even when array order changes.
    old=link_preview.previous_names(scene)
    previous=lab.tx,lab.rx
    old_mode=scene.srt_sites.mode
    was_grid=lab.series_kind=='grid'
    reset_result(lab)
    s.sweep_labels = ''
    if (root/'series'/'manifest.json').is_file():
        finished(scene,root)
    elif (root/'sweep'/'manifest.json').is_file():
        s.status,s.detail,s.sweep_labels = bands.summary(root)
        s.preview_band = 1
    else:
        s.status,s.detail = '已载入已有结果',f"{len(report['links'])} 条链路"
    s.last = str(root)
    s.budget_model,s.budget_link = 0,1
    view.clear(scene,'paths')
    view.clear(scene,'map')
    if lab.series_kind!='grid':
        def restore(names,name,n):
            labels=list(map(str,names))
            if name in labels:
                return labels.index(name)+1
            return n if n<=len(labels) else 1
        lab.tx=restore(z['tx'],old[0],previous[0])
        lab.rx=restore(z['rx'],old[1],1 if was_grid else previous[1])
        scene.srt_sites.mode=old_mode
        if lab.follow_link and context is not None and 'via' in z and 'events' in z:
            link_action(context,False,loaded=(cfg,report,z))
        else:
            stations.remember(scene,z['tx'][lab.tx-1],z['rx'][lab.rx-1])


def remember_link(scene,d):
    if scene.srt_lab.series_kind=='grid':
        probe = str(d['rx']).removeprefix('SRT_probe_').lstrip('0')
        stations.remember(scene,d['tx'],'#'+probe,d['rx_xyz_m']+d['origin_m'])
    else:
        stations.remember(scene,d['tx'],d['rx'])


def link_action(context,analyze,loaded=None):
    lab = context.scene.srt_lab
    root,n = current(context.scene)
    if loaded is None:
        cfg,report,path = channel.entry(root,n)
        z=channel.read(path)
    else:
        cfg,report,z=loaded
    d = channel.link_paths(z,cfg,lab.tx-1,lab.rx-1)
    lab.warning = '、'.join(channel.warnings_for(report))
    label = f"{d['tx']} → {d['rx']} · {d['frequency_hz']/1e9:.6g} GHz"
    if analyze:
        if d['has_geometry'] and lab.follow_link:
            view.classified(context,d,lab)
        else:
            view.clear(context.scene,'paths')
        d = channel.analyze(d,**controls(lab))
        folder = reports.report(root,n,d,report,lab.tx_port,lab.rx_port)
        lab.report = str(folder/'index.html')
        lab.detail = (f"{d['gain_db']:.2f} dB · RMS {d['rms_ns']:.2f} ns · 秩 {d['center_rank']}"
                      if d['gain_db'] is not None else '无有效信号')
    else:
        obj,lab.detail = view.classified(context,d,lab)
        if not len(d['kind']):
            lab.detail='无有效路径 · 已清除旧路径'
    lab.headline = f'第 {n} 组 · '+label
    remember_link(context.scene,d)
    if d['has_geometry']:
        link_preview.remember(context.scene,z)
    return lab.detail


def next_link(context,direction):
    scene=context.scene
    lab=scene.srt_lab
    root,n=current(scene)
    cfg,report,path=channel.entry(root,n)
    z=channel.read(path)
    channel.validate(z)
    live=z['valid'].any(axis=2)
    dest,src=live.shape
    # Cycle through receivers for each TX before moving on to the next TX.
    start=(lab.tx-1)*dest+lab.rx-1
    for delta in range(1,src*dest+1):
        i,j=divmod((start+direction*delta)%(src*dest),dest)
        if live[j,i]:
            lab.tx,lab.rx=i+1,j+1
            lab.report=''
            lab.kind='ALL'
            return link_action(context,False,loaded=(cfg,report,z))
    raise ValueError('本组没有有效路径')


def difference_action(context):
    lab = context.scene.srt_lab
    root,n = current(context.scene)
    cfg,report,path = channel.entry(root,n)
    if path.parent.parent!=root/'series' or not (path.parent/'comparison.json').is_file():
        raise ValueError('请选择参数扫描中有原生参考的候选组，组号见实验汇总')
    cmp = channel.load(path.parent/'comparison.json')
    ref = cmp['reference']
    baseline,_,other = channel.entry(root,ref)
    keys = ('nodes','arrays','frequency_hz','origin_m','solver')
    if not (1<=ref<n and baseline.get('ray_mode')=='native'
            and all(baseline.get(k)==cfg.get(k) for k in keys)):
        raise ValueError('对照的站点、阵列或求解设置不一致')
    d = channel.link_paths(channel.read(path),cfg,lab.tx-1,lab.rx-1)
    b = channel.link_paths(channel.read(other),baseline,lab.tx-1,lab.rx-1)
    def selected(r):
        return r['tx']==d['tx'] and r['rx']==d['rx']
    row = next((r for r in cmp['paths']['failed'] if selected(r)),None)
    check = next(r for r in cmp['links'] if selected(r))
    lab.headline = f"原生 {ref} / 候选 {n} · {d['tx']} → {d['rx']}"
    link_preview.release(context.scene)
    remember_link(context.scene,d)
    lab.warning = '、'.join(sorted(set(channel.warnings_for(report)+check['failed'])))
    view.clear(context.scene,'paths')
    if row is None:
        lab.detail = '该链路逐径匹配 · 请另看复信道误差'
    else:
        if 'reference_only' not in row:
            raise ValueError('此对照未记录差异槽位，请重新运行')
        a,c = row['reference_only'],row['candidate_only']
        view.classified(context,b,lab,slots=a,side='仅原生')
        view.classified(context,d,lab,slots=c,side='仅候选')
        lab.detail = f"红色仅原生 {len(a)} 条 · 青色仅候选 {len(c)} 条"
        if lab.limit and max(len(a),len(c))>lab.limit:
            lab.detail += f" · 各显示前 {lab.limit} 条"
    return lab.detail


def grid_action(context,draw):
    scene = context.scene
    root,number = current(scene)
    lab = scene.srt_lab
    if bridge()._jobs:
        raise ValueError('请等待当前求解结束')
    series = (root/'series').is_dir() or (root/'plan.json').is_file()
    prefix = warning = ''
    if series:
        path = root/'series'/'coverage.npz'
        if not path.is_file() or not channel.load(path.parent/'manifest.json')['complete']:
            raise ValueError('请先计算三维覆盖或载入已有网格任务')
        data = channel.read(path)
    else:
        cfg,report,path = channel.entry(root,number)
        data = coverage_map.receivers(cfg,report,lab.marker_m)
        with np.load(path,allow_pickle=False) as z:
            if any(z[key].tolist()!=data[key] for key in ('tx','rx')):
                raise ValueError('覆盖站点与 CIR 不匹配')
        prefix = f"{cfg['frequency_hz']*1.e-9:g} GHz · "
        if set(channel.warnings_for(report))-{'capacity'}:
            warning = ' · 有核验提示'
        elif 'candidates' not in report:
            warning = ' · 容量未核验'
    if not draw:
        p = coverage_map.probe(data,lab.probe,lab.map_tx,lab.metric)
    link_preview.release(scene)
    view.clear(scene,'paths')
    u = 'dBm' if lab.metric=='rx_dbm' else 'dB'
    if draw:
        layer = lab.layer
        try:
            if not series:
                lab.layer = 0
            obj,stats = view.coverage(context,data,lab)
        finally:
            if not series:
                lab.layer = layer
        stations.remember(scene)
        ratio = f"{stats['ratio']:.1%}" if stats['ratio'] is not None else '无可用点'
        lab.coverage_text = prefix+f"≥ {lab.threshold:g} {u} · {stats['over']}/{stats['eligible']} · {ratio}"
        lab.coverage_stats = f"灰色无信号 {stats['missing']} · 粉色触顶剔除 {stats['flagged']}"+warning
        return lab.coverage_text
    if series:
        lab.number = p['run']
    lab.rx,lab.tx = p['rx'],p['tx'] or 1
    name = '#'+str(lab.probe) if series else data['rx'][lab.rx-1]
    if not series:
        scene.srt.budget_link = (lab.rx-1)*len(data['tx'])+lab.tx
    stations.remember(scene,data['tx'][lab.tx-1] if p['tx'] else '',name,
                      p['xyz_m'] if series else None)
    xyz = ', '.join(f'{x:.3f}' for x in p['xyz_m'])
    v = f"{p['value']:.2f} {u}" if p['active'] else '无有效信号'
    lab.coverage_text = f"{prefix}{name} · {v}"+(' · 容量触顶' if p['flagged'] else '')
    lab.coverage_stats = f'({xyz}) m'+warning
    return lab.coverage_text


def launch_export(scene):
    if _exports:
        raise ValueError('已有导出正在运行')
    root,n = current(scene)
    channel.entry(root,n)
    s,lab = scene.srt,scene.srt_lab
    preferred = lab.export_python or s.python
    exe = bpy.path.abspath(preferred) if preferred else shutil.which('python') or shutil.which('python3')
    if not exe or not Path(exe).is_file():
        raise ValueError('请指定安装了 SciPy 或 h5py 的系统 Python')
    if lab.destination and lab.destination.startswith('//') and not bpy.data.filepath:
        raise ValueError('请先保存 .blend 或选择绝对路径')
    parent = Path(bpy.path.abspath(lab.destination)).resolve() if lab.destination else root/'exports'
    parent.mkdir(parents=True,exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix='sionna_',dir=parent))
    args = [exe,'-I','-u',str(Path(__file__).with_name('scientific_export.py')),str(root),str(folder),
            '--format',lab.fmt,'--number',str(n),'--tx',str(lab.tx),'--rx',str(lab.rx),
            '--analysis',json.dumps(controls(lab))]
    if lab.all_runs:
        args.append('--all')
    if not lab.derive:
        args.append('--raw')
    env = {k:v for k,v in os.environ.items() if k not in ('PYTHONPATH','PYTHONHOME')}
    with (folder/'export.log').open('wb') as log:
        proc = subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,env=env,
                                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    _exports.append((proc,folder))
    lab.export_folder,lab.export_status = str(folder),'正在本机导出…'
    if not bpy.app.timers.is_registered(poll_export):
        bpy.app.timers.register(poll_export,persistent=True)


def poll_export():
    for proc,folder in _exports.copy():
        code = proc.poll()
        if code is None:
            continue
        _exports.remove((proc,folder))
        if code or not (folder/'index.json').is_file():
            log = (folder/'export.log').read_text(encoding='utf8',errors='replace').splitlines()
            message = '导出失败 · '+(log[-1] if log else '请看 export.log')
        else:
            n = len(channel.load(folder/'index.json')['runs'])
            message = f'已导出 {n} 组 · 查看 index.json'
        for scene in bpy.data.scenes:
            if scene.srt_lab.export_folder==str(folder):
                scene.srt_lab.export_status = message
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.type=='VIEW_3D':
                    area.tag_redraw()
    return .5 if _exports else None


class SRT_OT_lab(bpy.types.Operator):
    bl_idname = 'srt.lab'
    bl_label = 'Sionna Bridge'
    action: StringProperty()

    def execute(self,context):
        scene,act = context.scene,self.action
        lab = scene.srt_lab
        message = None
        try:
            if act=='ARRAY':
                obj,_ = view.antenna(context,lab)
                message = f"已绘制方向图 · {obj['ports']} 端口"
            elif act in ('GRID','BATCH'):
                launch_series(context,act=='GRID')
            elif act in ('MAP','PROBE'):
                message = grid_action(context,act=='MAP')
            elif act=='LOAD':
                load_result(scene,context)
            elif act in ('PREV_LINK','NEXT_LINK'):
                message=next_link(context,1 if act=='NEXT_LINK' else -1)
            elif act in ('PATHS','ANALYZE'):
                message = link_action(context,act=='ANALYZE')
            elif act=='DIFF':
                message = difference_action(context)
            elif act=='SUMMARY':
                root,_ = current(scene)
                if not (root/'series'/'manifest.json').is_file():
                    raise ValueError('请先载入覆盖或参数扫描任务')
                lab.overview = str(reports.study(root))
                message = '已生成实验汇总'
            elif act in ('REPORT','OVERVIEW'):
                path = Path(lab.report if act=='REPORT' else lab.overview)
                if path.name!='index.html' or not path.is_file():
                    raise ValueError('请先生成链路报告')
                bpy.ops.wm.url_open(url=path.resolve().as_uri())
            elif act in ('RESULTS','FILES'):
                path = Path(lab.report).parent if act=='RESULTS' else Path(lab.export_folder)
                if not path.is_absolute() or not path.is_dir():
                    raise ValueError('请先生成报告或导出文件')
                bpy.ops.wm.path_open(filepath=str(path))
            elif act=='EXPORT':
                launch_export(scene)
            elif act=='CLEAR':
                view.clear(scene)
                link_preview.release(scene)
                stations.remember(scene)
                lab.headline=lab.detail=lab.warning=''
                lab.coverage_stats = lab.coverage_text = ''
                message = '已清除阵列、分类路径和覆盖预览'
            else:
                raise ValueError('未知操作')
        except Exception as exc:
            self.report({'ERROR'},str(exc))
            return {'CANCELLED'}
        if message:
            self.report({'INFO'},message)
        return {'FINISHED'}


def button(layout,key,label,icon='NONE'):
    layout.operator('srt.lab',text=label,icon=icon).action = key


def props(row,target,*keys):
    for key in keys:
        row.prop(target,key)


def gradient(box,start,end,unit='dB'):
    row = box.row(align=True)
    row.label(text=f'{start:g}')
    for i in range(0,41,5):
        m = bpy.data.materials.get(f'SRT · {i:02d}')
        if m and m.get(view.TAG):
            swatch = row.row(align=True)
            swatch.enabled = False
            swatch.prop(m,'diffuse_color',text='')
    row.label(text=f'{end:g} {unit}')


def status(layout,scene):
    if scene.srt.status:
        layout.label(text=scene.srt.status)
    if scene.srt.detail:
        layout.label(text=scene.srt.detail)
    if scene.srt.last and (Path(scene.srt.last)/'series'/'manifest.json').is_file():
        row = layout.row(align=True)
        button(row,'SUMMARY','生成实验汇总','GRAPH')
        if scene.srt_lab.overview:
            button(row,'OVERVIEW','打开汇总','URL')


class LabPanel:
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Sionna'
    bl_options = {'DEFAULT_CLOSED'}

    def body(self,ctx):
        col = self.layout.column()
        col.enabled = ctx.mode=='OBJECT'
        return col,ctx.scene.srt,ctx.scene.srt_lab


class SRT_PT_arrays(LabPanel,bpy.types.Panel):
    bl_label = '天线阵列与传播机制'
    bl_idname = 'SRT_PT_arrays'

    def draw(self,context):
        col,s,l = self.body(context)
        col.prop(l,'arrays')
        if l.arrays:
            for side in ('tx','rx'):
                box = col.box()
                try:
                    n = array_model.ports(array_model.settings(s,l,side))
                    box.label(text=f'{side.upper()} · {n} 端口')
                except ValueError as exc:
                    box.label(text=str(exc),icon='ERROR')
                row = box.row(align=True)
                row.prop(l,side+'_rows')
                row.prop(s,side+'_ant',text='列数')
                props(box.row(align=True),l,side+'_dv',side+'_dh')
                props(box,l,side+'_pattern',side+'_pol')
        box = col.box()
        box.label(text='选择 TX 或 RX · 主载频预览')
        box.prop(l,'array_factor')
        props(box.row(align=True),l,'pattern_m','range_db')
        box.prop(l,'enlarge')
        button(box,'ARRAY','绘制三维方向图与阵元','MESH_UVSPHERE')
        box.label(text='归一化功率 · 预览不施加波束权重')
        gradient(box,-l.range_db,0.)
        box = col.box()
        box.prop(s,'refraction')
        box.prop(l,'diffuse')
        if l.diffuse:
            box.prop(l,'scattering')
        box.prop(l,'diffraction')
        if l.diffraction:
            box.prop(l,'edge')
        if l.diffuse or l.diffraction:
            box.label(text='使用完整网格和原生追踪',icon='INFO')
        button(col,'CLEAR','清除科研预览','X')


class SRT_PT_grid(LabPanel,bpy.types.Panel):
    bl_label = '三维信号覆盖'
    bl_idname = 'SRT_PT_grid'

    def draw(self,context):
        col,s,l = self.body(context)
        col.label(text='3D 游标定位最低层中心 · 世界 XYZ')
        col.label(text='以探针替代场景 RX · 朝向 +X')
        for key in ('shape','spacing'):
            col.label(text='探针数 XYZ' if key=='shape' else '各轴间距 (m)')
            row = col.row(align=True)
            for i,axis in enumerate('XYZ'):
                row.prop(l,key,index=i,text=axis)
        col.prop(l,'chunk')
        col.prop(l,'reuse')
        plan = experiment_plan(context.scene,True)
        n = int(np.prod(l.shape))
        col.label(text=f"{n} 探针 · {experiments.size(plan)} 批 · 上限 {experiments.MAX_POINTS}")
        col.label(text='完整网格 · 主载频 · 主面板算法')
        row = col.row()
        row.enabled = not bridge()._jobs and n<=experiments.MAX_POINTS
        button(row,'GRID','上传并计算覆盖' if s.backend=='SSH' else '本机计算覆盖','PLAY')
        status(col,context.scene)
        box = col.box()
        discrete = bool(s.last and not l.series_kind)
        if discrete:
            box.label(text='当前结果 · RX 离散点，不插值')
            if s.sweep_labels:
                box.prop(s,'preview_band',text='扫频序号')
            box.prop(l,'marker_m')
        box.prop(l,'metric')
        if discrete:
            box.prop(l,'map_tx',text='覆盖 TX（0 取最大值）')
        else:
            box.label(text='TX 0 逐点取最大值 · 层 0 显示全部')
            props(box.row(align=True),l,'map_tx','layer')
            if not l.layer:
                box.prop(l,'fill')
        box.prop(l,'auto_scale')
        if not l.auto_scale:
            props(box.row(align=True),l,'low','high')
        gradient(box,l.low,l.high,'dBm' if l.metric=='rx_dbm' else 'dB')
        props(box.row(align=True),l,'threshold','front')
        button(box,'MAP','绘制 RX 覆盖点' if discrete else '绘制覆盖热力图','MESH_GRID')
        row = box.row(align=True)
        row.prop(l,'probe',text='RX 序号' if discrete else '探针号')
        button(row,'PROBE','选中 RX 链路' if discrete else '选中探针链路')
        if l.coverage_text:
            box.label(text=l.coverage_text)
            box.label(text=l.coverage_stats)
        button(col,'CLEAR','清除科研预览','X')


class SRT_PT_batch(LabPanel,bpy.types.Panel):
    bl_label = '批量参数扫描与对照'
    bl_idname = 'SRT_PT_batch'

    def draw(self,context):
        col,s,l = self.body(context)
        col.label(text='用逗号分隔 · 留空沿用主面板数值')
        col.label(text='完整网格 · 各参数交叉组合 · 确定性')
        props(col,l,'batch_ghz','batch_depth','batch_samples','batch_seed','engines','reuse')
        if l.engines!='SINGLE':
            box = col.box()
            box.label(text='同参数逐径对照 · 65 个频点')
            props(box,s,'gain_tol','delay_tol','nmse_tol','bandwidth')
        try:
            plan = experiment_plan(context.scene,False)
            n = experiments.size(plan)
            col.label(text=f'共 {n} 次求解 · 上限 {experiments.MAX_BATCH}')
        except ValueError as e:
            col.label(text=str(e),icon='ERROR')
            n = 0
        row = col.row()
        row.enabled = not bridge()._jobs and 0<n<=experiments.MAX_BATCH
        button(row,'BATCH','上传并批量求解' if s.backend=='SSH' else '本机批量求解','PLAY')
        status(col,context.scene)
        if s.last:
            col.label(text='逐组结果见 series / summary.csv')
            bridge().button(col,'OPEN','打开结果目录','FILE_FOLDER')


class SRT_PT_analysis(LabPanel,bpy.types.Panel):
    bl_label = '多径与信道分析'
    bl_idname = 'SRT_PT_analysis'

    def draw(self,context):
        col,s,l = self.body(context)
        box = col.box()
        box.prop(l,'folder')
        button(box,'LOAD','载入已有结果','FILE_FOLDER')
        if s.last:
            col.label(text='当前任务 · '+Path(s.last).name)
        if s.sweep_labels:
            col.prop(s,'preview_band',text='扫频序号')
        elif l.series_count:
            key = '覆盖批次' if l.series_kind=='grid' else '实验组'
            col.prop(l,'number',text=f'{key} (1–{l.series_count})')
        props(col.row(align=True),l,'tx','rx')
        col.prop(l,'follow_link')
        if s.last:
            row=col.row(align=True)
            button(row,'PREV_LINK','上一条有效链路')
            button(row,'NEXT_LINK','下一条有效链路')
        box = col.box()
        box.prop(l,'kind')
        props(box.row(align=True),l,'limit','radius')
        box.prop(l,'front')
        button(box,'PATHS','显示分类路径','CURVE_DATA')
        if s.last and (Path(s.last)/'series'/f'{l.number-1:04d}'/'comparison.json').is_file():
            button(box,'DIFF','显示与原生的差异路径','ARROW_LEFTRIGHT')
        for start in (0,3,6):
            row = box.row(align=True)
            for k in list(view.KINDS)[start:start+3]:
                label = channel.KINDS[k]
                m = bpy.data.materials.get('SRT · '+label)
                if m and m.get(view.TAG):
                    swatch = row.row(align=True)
                    swatch.enabled = False
                    swatch.prop(m,'diffuse_color',text='')
                    row.label(text=label)
        box = col.box()
        box.label(text='CIR / PDP / CFR · AoA / AoD · MIMO')
        props(box.row(align=True),l,'tx_port','rx_port')
        props(box,l,'bandwidth','tones')
        props(box.row(align=True),l,'bin_ns','angle')
        box.prop(l,'rank_db')
        button(box,'ANALYZE','计算并生成链路报告','GRAPH')
        if l.headline:
            box.label(text=l.headline)
            box.label(text=l.detail)
        if l.warning:
            box.label(text='请检查 · '+l.warning,icon='ERROR')
        if l.report:
            row = box.row(align=True)
            button(row,'REPORT','打开上次报告','URL')
            button(row,'RESULTS','查看数据','FILE_FOLDER')
        button(col,'CLEAR','清除科研预览','X')


class SRT_PT_export(LabPanel,bpy.types.Panel):
    bl_label = 'MATLAB 与 HDF5 导出'
    bl_idname = 'SRT_PT_export'

    def draw(self,context):
        col,s,l = self.body(context)
        col.label(text='原始 CIR 保存全部链路、端口和有效性')
        if s.sweep_labels:
            col.prop(s,'preview_band')
        elif s.last and (Path(s.last)/'series'/'manifest.json').is_file():
            col.prop(l,'number')
        props(col,l,'fmt','all_runs','derive')
        if l.derive:
            props(col.row(align=True),l,'tx','rx')
            col.label(text='按分析参数计算 · 网格只分析所选批次')
        col.prop(l,'export_python')
        col.label(text='MAT 需 SciPy · HDF5 需 h5py')
        col.prop(l,'destination')
        col.label(text='留空写入当前任务的 exports 目录')
        row = col.row()
        row.enabled = not _exports and not bridge()._jobs
        button(row,'EXPORT','在本机导出','EXPORT')
        if l.export_status:
            col.label(text=l.export_status)
        if l.export_folder:
            button(col,'FILES','打开导出目录','FILE_FOLDER')


CLASSES = (SRT_LabSettings,SRT_OT_lab,SRT_PT_arrays,SRT_PT_grid,
           SRT_PT_batch,SRT_PT_analysis,SRT_PT_export)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.srt_lab = bpy.props.PointerProperty(type=SRT_LabSettings)


def unregister():
    if bpy.app.timers.is_registered(poll_export):
        bpy.app.timers.unregister(poll_export)
    del bpy.types.Scene.srt_lab
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
