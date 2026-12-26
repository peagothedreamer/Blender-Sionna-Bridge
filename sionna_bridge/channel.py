# SPDX-License-Identifier: GPL-3.0-or-later
"""Local analysis of a synthetic-array Bridge CIR. No Blender or RT dependency."""
import json
import math
from pathlib import Path

import numpy as np

KINDS = {0:'直达',1:'镜面反射',2:'漫反射',4:'折射',8:'绕射',16:'混合',32:'未知'}
EVENTS = {0:'LOS',1:'SPEC',2:'DIFFUSE',4:'REFRACT',8:'DIFFRACT',16:'MIXED',32:'UNKNOWN'}
ANGLES = ('aod_az_deg','aod_el_deg','aoa_az_deg','aoa_el_deg')
MODELS = {'reference','panels','planar','coarse','guarded','repaired','adaptive'}
MAX_MATRIX_VALUES = 8_000_000


def load(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def read(path):
    with np.load(path,allow_pickle=False) as z:
        return dict(z)


def entry(root,number=1):
    """Resolve a one-based entry from a finished single, sweep or experiment."""
    root = Path(root)
    if (root/'worker_failed.txt').exists():
        raise ValueError('求解进程未成功完成，不能使用该结果')
    src = out = root
    prefix = ''
    expected = None
    if number<1:
        raise ValueError('结果序号从 1 开始')
    if (root/'series'/'manifest.json').is_file():
        manifest = load(root/'series'/'manifest.json')
        if (number>len(manifest['runs']) or not manifest['complete'] or manifest['count']!=len(manifest['runs'])
                or manifest['runs'][number-1]['folder']!=f'{number-1:04d}'):
            raise ValueError('实验未完成或序号超出范围')
        expected = manifest['runs'][number-1]['frequency_hz']
        src = out = root/'series'/f'{number-1:04d}'
    elif (root/'sweep'/'manifest.json').is_file():
        manifest = load(root/'sweep'/'manifest.json')
        if number>len(manifest['bands']):
            raise ValueError('扫频序号超出范围')
        record = manifest['bands'][number-1]
        expected = record['frequency_hz']
        if record['folder']!=f'{number-1:04d}':
            raise ValueError('扫频结果目录不匹配')
        out = root/'sweep'/record['folder']
        if manifest['compare']:
            selected = record['selected']
            if selected not in MODELS:
                raise ValueError('未知扫频模型')
            src,prefix = root/selected,selected+'_'
    elif number!=1:
        raise ValueError('此任务仅有一组结果')
    cfg = load(src/'job.json')
    report = load(out/(prefix+'result.json'))
    if (out/'comparison.json').is_file():
        cmp = load(out/'comparison.json')
        issues = list(report.get('dual_trace_issues',[]))
        if 'selected' in cmp:
            chosen = cmp['selected']
            if prefix and prefix!=chosen+'_':
                raise ValueError('扫频模型与选择记录不一致')
            check = cmp.get('validation',{})
            issues.extend(cmp['models'][chosen].get('trace_issues',[]))
            if not (check.get('reference_ok',True)
                    and check.get('reference_check',{}).get('passed',True)):
                issues.append('unstable_reference')
        elif not cmp['passed']:
            issues.extend(cmp['issues'])
        report['dual_trace_issues'] = sorted(set(issues))
    if 'frequency_hz' in report:
        if report['frequency_hz']!=(cfg['frequency_hz'] if expected is None else expected):
            raise ValueError('结果频率不匹配')
        cfg['frequency_hz'] = report['frequency_hz']
    data = out/(prefix+'cir.npz')
    if not data.is_file():
        raise ValueError('缺少 CIR 数据')
    return cfg,report,data


def count(root):
    for folder,key in (('series','runs'),('sweep','bands')):
        path = Path(root)/folder/'manifest.json'
        if path.is_file():
            return len(load(path)[key])
    return 1


def devices(cfg,z):
    items = {n['label']:n for n in cfg['nodes']}
    if len(items)!=len(cfg['nodes']):
        raise ValueError('站点标识重复')
    if ('tx_ant' in cfg and cfg['tx_ant']!=z['a'].shape[3]
            or 'rx_ant' in cfg and cfg['rx_ant']!=z['a'].shape[1]):
        raise ValueError('CIR 端口数与任务配置不一致')
    groups = []
    for role in ('tx','rx'):
        ordered = [items[str(name)] for name in z[role]]
        if (len({n['label'] for n in ordered})!=len(ordered)
                or any(n['role']!=role.upper() for n in ordered)):
            raise ValueError('站点标识与结果不匹配')
        groups.append(ordered)
    return groups


def validate(z):
    a,v,t = z['a'],z['valid'],z['tau_s']
    if (a.ndim!=5 or not all(a.shape[:4]) or not np.iscomplexobj(a)
            or v.shape!=a.shape[::2] or v.shape!=t.shape
            or v.dtype!=np.bool_ or v.shape[:2]!=(len(z['rx']),len(z['tx']))
            or not np.isfinite(a).all() or not np.isfinite(t[v]).all() or np.any(t[v]<0)):
        raise ValueError('CIR 数值、轴顺序或有效路径掩码无效')
    if ('events' in z)!=('via' in z):
        raise ValueError('缺少交互类型或坐标')
    if 'events' in z:
        ev = z['events']
        if (ev.ndim!=4 or ev.shape[1:]!=v.shape or z['via'].shape!=ev.shape+(3,)
                or ev.dtype.kind not in 'iu'
                or not np.isfinite(z['via'][(ev!=0)&v[None,...]]).all()
                or ('materials' in z and z['materials'].shape!=ev.shape)):
            raise ValueError('逐径交互数组无效')
    if any(key in z for key in ANGLES) and not all(
            key in z and z[key].shape==v.shape and np.isfinite(z[key][v]).all() for key in ANGLES):
        raise ValueError('角度数据不完整')


def warnings_for(report):
    issues = list(report.get('dual_trace_issues',[]))
    if report.get('candidates',{}).get('saturated'):
        issues.append('capacity')
    issues.extend(report.get('trace_check',{}).get('issues',[]))
    if any(report.get('engine',{}).get(k) for k in ('fallback','sparse_fallback','field_fallback')):
        issues.append('algorithm_fallback')
    return sorted(set(issues))


def directions(vector):
    """World azimuth from +X towards +Y. Elevation from XY towards +Z."""
    x,y,z = np.moveaxis(np.asarray(vector,dtype=float),-1,0)
    horizontal = np.hypot(x,y)
    if np.any(np.hypot(horizontal,z)<1.e-10):
        raise ValueError('路径端点重合，角度未定义')
    return ((np.degrees(np.arctan2(y,x))+180.)%360.-180.,
            np.degrees(np.arctan2(z,horizontal)))


def classify(events):
    codes = set(map(int,events))-{0}
    if not codes:
        return 0
    if not codes.issubset({1,2,4,8}):
        return 32
    return next(iter(codes)) if len(codes)==1 else 16


def db(values,floor=-300.):
    return 10.*np.log10(np.maximum(values,10.**(floor/10.)))


def link_paths(z,cfg,i,j):
    """Compact one link. Indices in the numerical API start at zero."""
    validate(z)
    tx,rx = devices(cfg,z)
    if not (0<=i<len(tx) and 0<=j<len(rx)):
        raise ValueError(f'序号超出范围，当前有 {len(tx)} 个 TX、{len(rx)} 个 RX')
    src,dst = np.asarray(tx[i]['position'],float),np.asarray(rx[j]['position'],float)
    keep = np.flatnonzero(z['valid'][j,i])
    keep = keep[np.argsort(z['tau_s'][j,i,keep],kind='stable')]
    a = z['a'][j,:,i,:,:][...,keep].astype(np.complex128)
    tau = z['tau_s'][j,i,keep].astype(float)
    power = np.mean(np.abs(a)**2,axis=(0,1))
    n = len(keep)
    known = 'events' in z
    if known:
        events = z['events'][:,j,i,:][:,keep].T.copy()
        via = z['via'][:,j,i,:,:][:,keep,:].transpose(1,0,2).copy()
        kinds = np.array([classify(e) for e in events],np.uint8)
    else:
        events,via = np.empty((n,0),np.uint32),np.empty((n,0,3),float)
        kinds = np.full(n,32,np.uint8)
    if all(k in z for k in ANGLES):
        angles = [z[key][j,i,keep].astype(float) for key in ANGLES]
        angles[0],angles[2] = [(v+180.)%360.-180. for v in (angles[0],angles[2])]
        source = 'solver'
    elif known:
        first,last = np.tile(dst,(n,1)),np.tile(src,(n,1))
        for k in range(n):
            hits = via[k,events[k]!=0]
            if len(hits):
                first[k],last[k] = hits[0],hits[-1]
        angles = [*directions(first-src),*directions(last-dst)]
        source = 'geometry'
    else:
        angles = [np.full(n,np.nan) for _ in ANGLES]
        source = 'unavailable'
    return dict(tx=tx[i]['label'],rx=rx[j]['label'],tx_index=i,rx_index=j,
                frequency_hz=float(cfg['frequency_hz']),tx_xyz_m=src,rx_xyz_m=dst,
                origin_m=np.asarray(cfg['origin_m'],float),source_slot=keep,
                a=a,tau_s=tau,power=power,events=events,via_m=via,kind=kinds,
                has_geometry=known,angle_source=source,**dict(zip(ANGLES,angles)))


def response(a,tau,offsets):
    """Baseband complex CFR [offset, rx port, tx port]. Carrier phase is in a."""
    shape = (len(offsets),*a.shape[:2])
    if math.prod(shape)>MAX_MATRIX_VALUES:
        raise ValueError('频偏点数与阵列组合过大，请减少频偏点或端口')
    out = np.zeros(shape,np.complex128)
    if len(tau):
        # Bound the delay/offset workspace even when scattering yields many paths.
        chunk = max(1,1_000_000//len(tau))
        array = a.reshape(-1,len(tau))
        for start in range(0,len(offsets),chunk):
            values = offsets[start:start+chunk]
            phase = np.exp(-2j*np.pi*tau[:,None]*values)
            out[start:start+len(values)] = (array@phase).T.reshape(-1,*a.shape[:2])
    return out


def analyze(link,bandwidth_mhz=100.,tones=129,bin_ns=1.,angle_deg=5,rank_db=30.):
    """Compute linear-power histograms, coherent transfer matrix and its SVD."""
    if not (math.isfinite(bandwidth_mhz) and 0<bandwidth_mhz<2.*link['frequency_hz']/1e6
            and type(tones) is int and 3<=tones<=8193 and tones%2==1
            and math.isfinite(bin_ns) and bin_ns>0 and math.isfinite(rank_db) and rank_db>0
            and type(angle_deg) is int and 1<=angle_deg<=90 and 180%angle_deg==0):
        raise ValueError('检查分析参数。频偏点数应为 3 至 8193 的奇数，角度步长应整除 180')
    tau,p = link['tau_s'],link['power']
    energy = float(p.sum())
    active = energy>0.
    centre = float(np.dot(tau,p)/energy) if active else None
    rms = float(np.sqrt(np.dot((tau-centre)**2,p)/energy)) if active else None
    first = float(tau[p>0].min()) if active else None
    # Sparse time bins retain absolute delay without a giant leading zero vector.
    indices = tau*1e9/bin_ns
    if not np.isfinite(indices).all() or np.any(indices>=2**63):
        raise ValueError('时延分箱过细或结果存在异常时延')
    bins,inv = np.unique(np.floor(indices).astype(np.int64),return_inverse=True)
    pdp = np.bincount(inv.ravel(),weights=p,minlength=len(bins)).astype(float)
    az = np.linspace(-180.,180.,360//angle_deg+1)
    el = np.linspace(-90.,90.,180//angle_deg+1)
    angular = {}
    for name in ('aoa','aod'):
        x,y = link[name+'_az_deg'],link[name+'_el_deg']
        if link['angle_source']=='unavailable':
            angular[name+'_power'] = np.full((len(el)-1,len(az)-1),np.nan)
        else:
            angular[name+'_power'] = np.histogram2d(y,x,bins=(el,az),weights=p)[0]
            if not np.isclose(angular[name+'_power'].sum(),energy,rtol=1.e-10,atol=0.):
                raise ValueError('角度谱功率不守恒')
    offsets = np.linspace(-.5,.5,tones)*bandwidth_mhz*1e6
    h = response(link['a'],tau,offsets)
    sv = np.linalg.svd(h,compute_uv=False)
    rank = np.sum(sv>sv[:,:1]*10.**(-rank_db/20.),axis=1)
    cond = np.divide(sv[:,0],sv[:,-1],out=np.full(len(sv),np.inf),
                     where=sv[:,-1]>sv[:,0]*max(h.shape[1:])*np.finfo(float).eps)
    mid = tones//2
    return dict(**link,pdp_left_ns=bins.astype(float)*bin_ns,pdp_power=pdp,
                bin_ns=bin_ns,az_edges_deg=az,el_edges_deg=el,**angular,
                offsets_hz=offsets,H=h,singular_values=sv,rank=rank,rank_db=rank_db,
                condition=cond,gain_db=10.*math.log10(energy) if active else None,
                first_ns=first*1e9 if active else None,mean_ns=centre*1e9 if active else None,
                rms_ns=rms*1e9 if active else None,center_rank=int(rank[mid]),
                center_condition=float(cond[mid]) if np.isfinite(cond[mid]) else None)
