# SPDX-License-Identifier: GPL-3.0-or-later
"""Small, reproducible receiver grids and matched solver comparisons.

Only stdlib and NumPy are needed. The remote worker reads a data-only plan.
"""
import copy
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import runpy
import time

import numpy as np

MAX_POINTS = 32768
MAX_BATCH = 256
AXES = ('ghz','depth','samples','seed','modes')
MODES = ('native','sparse','planes')


def numbers(value,default,integer=False):
    """Parse explicit values only. No eval or implicit ranges."""
    if not value.strip():
        return [default]
    tokens = [f for f in re.split(r'[,，;；、\s]+',value.strip()) if f]
    if not tokens or len(tokens)>MAX_BATCH:
        raise ValueError('请用逗号或空格列出 1 至 256 个值')
    try:
        vals = [int(s) if integer else float(s) for s in tokens]
    except ValueError as exc:
        raise ValueError('参数列表包含非数字或需要整数') from exc
    if not all(math.isfinite(v) for v in vals) or len(set(vals))!=len(vals):
        raise ValueError('请移除重复值、NaN 或无穷值')
    return vals


def size(plan):
    if plan['kind']=='grid':
        return math.ceil(math.prod(plan['shape_xyz'])/plan['chunk'])
    return math.prod(len(plan[a]) for a in AXES)


def grid_nodes(plan):
    shape = plan['shape_xyz']
    anchor,spacing = np.asarray(plan['anchor_m'],float),np.asarray(plan['spacing_m'],float)
    if (len(shape)!=3 or not all(type(n) is int and n>=1 for n in shape)
            or math.prod(shape)>MAX_POINTS or spacing.shape!=(3,) or anchor.shape!=(3,)
            or not (np.isfinite(anchor).all() and np.isfinite(spacing).all() and np.all(spacing>0))):
        raise ValueError(f'网格参数不合法，最多 {MAX_POINTS} 个接收点')
    nx,ny,nz = shape
    z,y,x = np.indices((nz,ny,nx))
    xyz = np.stack((x-(nx-1)/2,y-(ny-1)/2,z),axis=-1)*spacing+anchor
    return [dict(role='RX',label=f'SRT_probe_{k+1:05d}',position=pos.tolist(),
                 orientation=[0.,0.,0.],dbm=0.) for k,pos in enumerate(xyz.reshape(-1,3))]


def validate(plan,config,limits):
    options = config['solver']
    nt = sum(n['role']=='TX' for n in config['nodes'])
    nr = sum(n['role']=='RX' for n in config['nodes'])
    cap = options['max_num_paths_per_src']
    if not nt or not nr or config['simplify']:
        raise ValueError('需要完整几何、发射机和接收机')
    if plan['kind']=='grid':
        nodes = grid_nodes(plan)
        if (type(plan['chunk']) is not int or not 1<=plan['chunk']<=256 or len(nodes)!=nr):
            raise ValueError('请检查网格点数与接收机分组大小')
        supplied = [n for n in config['nodes'] if n['role']=='RX']
        if any(a['label']!=b['label'] or not np.allclose(
                np.subtract(a['position'],config['origin_m']),b['position'],rtol=0,atol=1e-8)
               for a,b in zip(nodes,supplied)):
            raise ValueError('网格坐标与任务不符')
        nr = min(nr,plan['chunk'])
        freq,depth,samples = [config['frequency_hz']/1.e9],options['max_depth'],options['samples_per_src']
        modes = [config.get('ray_mode','native')]
    elif plan['kind']=='batch':
        if (any(not plan[a] or len(set(plan[a]))!=len(plan[a]) for a in AXES)
                or not 1<=size(plan)<=MAX_BATCH):
            raise ValueError('参数组合必须唯一且不超过 256 次求解')
        freq,modes = plan['ghz'],plan['modes']
        if len(modes)>1 and modes[0]!='native':
            raise ValueError('多种算法对照需要第一项为原生追踪')
        for axis,lo,hi in [('depth',0,12),('samples',1,2**31-1),('seed',0,2**31-1)]:
            if any(type(n) is not int or not lo<=n<=hi for n in plan[axis]):
                raise ValueError(f'{axis} 参数应为 {lo} 至 {hi} 的整数')
        depth,samples = max(plan['depth']),max(plan['samples'])
        tol = plan['limits']
        if not (0<=tol['gain_db']<math.inf and 0<=tol['delay_ns']<math.inf
                and -100<=tol['nmse_db']<=0 and 0<tol['bandwidth_mhz']<=1000 and tol['tones']==65):
            raise ValueError('增益、时延、带宽或 NMSE 对照参数错误')
    else:
        raise ValueError('未知实验类型')
    if (not set(modes).issubset(MODES) or ((options.get('diffraction') or
            options.get('diffuse_reflection')) and modes!=['native'])):
        raise ValueError('当前传播机制需要原生追踪')
    upper = min(limits.get(m['itu'],100) for m in config['materials'])
    if any(not 1<=f<=upper for f in freq):
        raise ValueError(f'载频超出材质范围，请使用 1 至 {upper} GHz')
    if cap<nr or nt*cap>=2**31 or nt*max(1,depth)*cap>=2**32:
        raise ValueError('每源路径上限过小或过大，请调整接收分组或上限')
    if depth*samples*nt*nr>=2**32:
        raise ValueError('超过求解器索引上限，请降低采样数、深度或分组大小')


def cases(plan,config):
    """Yield one job at a time, preserving order and an unmodified export."""
    base = {**config,'deterministic':True,'audit_paths':True,'record_paths':True}
    if plan['kind']=='grid':
        tx,rx = [[n for n in base['nodes'] if n['role']==role] for role in ('TX','RX')]
        chunk = plan['chunk']
        for start in range(0,len(rx),chunk):
            yield dict(base,nodes=tx+rx[start:start+chunk]),start
    else:
        for ghz,depth,samples,seed,mode in itertools.product(*(plan[a] for a in AXES)):
            cfg = copy.deepcopy(base)
            cfg.update(frequency_hz=ghz*1e9,ray_mode=mode)
            cfg['solver'].update(max_depth=depth,samples_per_src=samples,seed=seed)
            yield cfg,None


def save(path,data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False,ensure_ascii=False),encoding='utf8')
    tmp.replace(path)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def metadata(root):
    paths = [root/'plan.json',root/'job.json',root/'scene.xml',*sorted((root/'meshes').glob('*.ply'))]
    sha = {p.relative_to(root).as_posix():digest(p) for p in paths}
    for name in ('solver.py','fast_rt.py','panels.py','experiments.py','accuracy.py'):
        sha[name] = digest(Path(__file__).with_name(name))
    return sha


def coverage(folder,config,plan,rows):
    """Assemble a world-space [z,y,x,tx] grid. No filling or interpolation."""
    tx,rx = [[n for n in config['nodes'] if n['role']==role] for role in ('TX','RX')]
    shape = (*reversed(plan['shape_xyz']),len(tx))
    gain = np.full((len(rx),len(tx)),np.nan)
    flags = np.zeros_like(gain,bool)
    case = np.zeros(len(rx),np.int32)
    local = np.zeros_like(case)
    xyz = np.array([n['position'] for n in rx],float)+config['origin_m']
    for row in rows:
        report = json.loads((folder/row['folder']/'result.json').read_text(encoding='utf8'))
        counts = report['candidates']['counts']
        start = row['probe_start']
        for k,link in enumerate(report['links']):
            j,i = start+k//len(tx), k%len(tx)
            if (link['rx'],link['tx'])!=(rx[j]['label'],tx[i]['label']):
                raise ValueError('Inconsistent grid link order')
            if link['gain_db'] is not None:
                gain[j,i] = link['gain_db']
            flags[j,i] = counts[i]>=report['candidates']['cap']
            case[j],local[j] = row['run'],j-start+1
    if not case.all():
        raise ValueError('Missing grid chunk')
    power = gain+np.array([n['dbm'] for n in tx])
    np.savez_compressed(folder/'coverage.npz',xyz_m=xyz.reshape(*shape[:-1],3),
                        tx=[t['label'] for t in tx],gain_db=gain.reshape(shape),
                        rx_dbm=power.reshape(shape),valid=np.isfinite(gain).reshape(shape),
                        saturated=flags.reshape(shape),run=case.reshape(shape[:-1]),
                        rx_index=local.reshape(shape[:-1]),spacing_m=plan['spacing_m'])
    with (folder/'coverage.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['probe','run','rx_index','x_m','y_m','z_m','tx','gain_db','rx_dbm','valid','saturated'])
        for j,i in np.ndindex(gain.shape):
            active = bool(np.isfinite(gain[j,i]))
            writer.writerow([j+1,case[j],local[j],*xyz[j],safe(tx[i]['label']),
                             gain[j,i] if active else '',power[j,i] if active else '',active,flags[j,i]])
    return dict(points=len(rx),receivers_per_group=plan['chunk'],transmitters=len(tx),
                with_signal=int(np.isfinite(gain).any(axis=1).sum()),
                flagged_points=int(flags.any(axis=1).sum()))


def safe(value):
    if isinstance(value,str) and value.lstrip().startswith(('=','+','-','@')):
        return "'"+value
    return value


def check_pair(folder,ref,trial,limits,quality,accuracy):
    with np.load(ref/'cir.npz',allow_pickle=False) as z:
        first = dict(z)
    with np.load(folder/'cir.npz',allow_pickle=False) as z:
        second = dict(z)
    result = accuracy['compare'](first,second,limits)
    result['paths'] = accuracy['path_check'](second,reference=first,differences=True)
    reasons = []
    if quality['saturated'] or trial['saturated']:
        reasons.append('capacity')
    if trial['requested']!=trial['used'] or trial['fallback']:
        reasons.append('algorithm_fallback')
    if not result['active']:
        reasons.append('no_reference_signal')
    if not result['passed']:
        reasons.append('channel')
    if not result['paths']['passed']:
        reasons.append('path_set')
    result.update(passed=not reasons,issues=reasons,reference=quality['run'])
    save(folder/'comparison.json',result)
    trial.update(reference=quality['run'],passed=result['passed'],issues='|'.join(reasons),
                 path_mismatches=len(result['paths']['failed']))
    for key in ('gain_db','first_ns','rms_ns','nmse'):
        trial['max_'+key] = max((l[key] for l in result['links'] if key in l),default=None)


def run(root,cpu,solve,limits):
    root = Path(root)
    t0 = time.perf_counter()
    plan,config = [json.loads((root/f).read_text(encoding='utf8')) for f in ('plan.json','job.json')]
    validate(plan,config,limits)
    folder = root/'series'
    folder.mkdir()
    rows = []
    grid = plan['kind']=='grid'
    paired = not grid and len(plan['modes'])>1
    manifest = dict(schema=1,kind=plan['kind'],plan=plan,complete=False,runs=rows,
                    sha256=metadata(root),count=size(plan),paired=paired)
    save(folder/'manifest.json',manifest)
    accuracy = runpy.run_path(str(Path(__file__).with_name('accuracy.py'))) if paired else None
    slot = {}
    with (folder/'links.csv').open('w',newline='',encoding='utf-8-sig') as f:
        links = csv.writer(f)
        columns = ['tx','rx','paths','first_ns','gain_db','rx_dbm']
        links.writerow(['run',*columns,'saturated'])
        for index,(cfg,start) in enumerate(cases(plan,config)):
            out = folder/f'{index:04d}'
            out.mkdir()
            save(out/'job.json',cfg)
            print(f"Run {index+1}/{manifest['count']}",flush=True)
            report = solve(root,cpu=cpu,config=cfg,destination=out,
                           resident=slot if plan.get('reuse_scene',True) else None)
            en,opt = report['engine'],cfg['solver']
            counts,cap = report['candidates']['counts'],report['candidates']['cap']
            row = dict(run=index+1,folder=out.name,frequency_hz=cfg['frequency_hz'],
                       depth=opt['max_depth'],samples=opt['samples_per_src'],seed=opt['seed'],
                       requested=en['requested'],used=en['used'],
                       fallback=en.get('fallback') or en.get('sparse_fallback') or '',
                       paths=sum(l['paths'] for l in report['links']),links=len(report['links']),
                       active=sum(l['gain_db'] is not None for l in report['links']),
                       saturated=report['candidates']['saturated'],trace_cir_s=report['trace_cir_s'],
                       load_s=report['load_s'],prepare_s=report['prepare_s'],probe_start=start,
                       scene_reused=report['scene_reused'],solver_reused=report['solver_reused'],
                       reference=None,passed=None,issues='',path_mismatches=None,
                       max_gain_db=None,max_first_ns=None,max_rms_ns=None,max_nmse=None)
            if paired:
                if en['requested']=='native':
                    ref,baseline = out,row
                else:
                    check_pair(out,ref,row,plan['limits'],baseline,accuracy)
            for k,link in enumerate(report['links']):
                links.writerow([index+1,*[safe(link[key]) for key in columns],counts[k%len(counts)]>=cap])
            f.flush()
            rows.append(row)
            if len(rows)<=20 or len(rows)%50==0:
                save(folder/'manifest.json',manifest)
    if grid:
        manifest['coverage'] = coverage(folder,config,plan,rows)
    with (folder/'summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        csvout = csv.DictWriter(f,fieldnames=list(rows[0]))
        csvout.writeheader()
        csvout.writerows(rows)
    manifest.update(complete=True,elapsed_s=time.perf_counter()-t0)
    save(folder/'manifest.json',manifest)
    return manifest
