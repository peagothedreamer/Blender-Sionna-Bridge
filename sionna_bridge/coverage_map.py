# SPDX-License-Identifier: GPL-3.0-or-later
"""Grid selection and presentation. Never interpolate unknown link values."""
import numpy as np


def receivers(config, report, marker_m):
    """Map one finished run's actual RX positions, without filling between them."""
    tx, rx = [[p for p in config['nodes'] if p['role']==role] for role in ('TX','RX')]
    n, m = len(rx), len(tx)
    if (not n or not m or len(report['links'])!=n*m or
            len({p['label'] for p in tx+rx})!=n+m):
        raise ValueError('站点或覆盖链路不完整')
    xyz = np.asarray([p['position'] for p in rx],float) + config['origin_m']
    dbm = np.asarray([p['dbm'] for p in tx],float)
    if (xyz.shape!=(n,3) or not np.isfinite(xyz).all() or not np.isfinite(dbm).all()
            or not 0 < marker_m < np.inf):
        raise ValueError('站点位置、功率或标记尺寸无效')
    gains = np.full((1,1,n,m),np.nan)
    for k, link in enumerate(report['links']):
        j,i = divmod(k,m)
        if (link['rx'],link['tx'])!=(rx[j]['label'],tx[i]['label']):
            raise ValueError('覆盖链路顺序与任务不符')
        if link['gain_db'] is not None:
            if not np.isfinite(link['gain_db']):
                raise ValueError('链路增益无效')
            gains[0,0,j,i] = link['gain_db']
    flags = np.zeros_like(gains,bool)
    audit = report.get('candidates')
    if audit is not None:
        counts = np.asarray(audit['counts'])
        cap = audit['cap']
        if (counts.shape!=(m,) or counts.dtype.kind not in 'iu' or np.any(counts<0)
                or not isinstance(cap,int) or cap<1):
            raise ValueError('候选容量记录无效')
        flags[:] = counts >= cap
        if audit.get('saturated',False) and not flags.any():
            raise ValueError('候选容量记录不一致')
    elif config.get('audit_paths'):
        raise ValueError('缺少候选容量记录')
    # Comparison may flag another sample budget even when this run was not full.
    if 'capacity' in report.get('dual_trace_issues',[]) and not flags.any():
        flags[:] = True
    return dict(xyz_m=xyz[None,None],tx=[p['label'] for p in tx],
                rx=[p['label'] for p in rx],gain_db=gains,rx_dbm=gains+dbm,
                valid=np.isfinite(gains),saturated=flags,spacing_m=np.full(3,marker_m),
                run=np.ones((1,1,n),int),rx_index=np.arange(1,n+1).reshape(1,1,n))


def select(data,metric='rx_dbm',tx=0,layer=0):
    """Index zero means best TX (max, not sum) or all Z layers."""
    if metric not in ('rx_dbm','gain_db'):
        raise ValueError('未知覆盖指标')
    matrix = data[metric]
    valid,flags,xyz = data['valid'],data['saturated'],data['xyz_m']
    if (matrix.ndim!=4 or min(matrix.shape)<1 or valid.shape!=matrix.shape
            or flags.shape!=matrix.shape or xyz.shape!=matrix.shape[:3]+(3,)
            or not np.isfinite(matrix[valid]).all() or not np.isfinite(xyz).all()
            or matrix.shape[-1]!=len(data['tx'])):
        raise ValueError('网格数据缺失或维度不符')
    if not (0<=tx<=matrix.shape[-1] and 0<=layer<=matrix.shape[0]):
        raise ValueError(f'当前仅有 {matrix.shape[-1]} 个 TX 和 {matrix.shape[0]} 层')
    sl = slice(layer-1,layer) if layer else slice(None)
    inds = np.arange(matrix[...,0].size).reshape(matrix.shape[:-1])[sl]
    if tx:
        choice = np.full(inds.shape,tx-1)
        flagged = flags[sl,...,tx-1]
    else:
        choice = np.where(valid[sl],matrix[sl],-np.inf).argmax(axis=-1)
        # A capped transmitter can invalidate the winner even if another TX wins.
        flagged = flags[sl].any(axis=-1)
    def take(a):
        return np.take_along_axis(a[sl],choice[...,None],axis=-1)[...,0]
    good = take(valid)
    return dict(values=np.where(good,take(matrix),np.nan),xyz=xyz[sl],
                probe=inds+1,active=good,flagged=flagged,tx=np.where(good,choice+1,tx))


def summary(selection,threshold):
    valid = ~selection['flagged']
    hit = valid & selection['active'] & (selection['values']>=threshold)
    n = int(valid.sum())
    return dict(total=valid.size,flagged=int((~valid).sum()),
                missing=int((valid & ~selection['active']).sum()),
                over=int(hit.sum()),eligible=n,ratio=float(hit.sum()/n) if n else None)


def limits(selection):
    """Use the same scale across all layers, ignoring unconfirmed samples."""
    values = selection['values'][selection['active'] & ~selection['flagged']]
    if not values.size:
        return None
    lo = float(np.floor(values.min()))
    return lo,max(lo+1.,float(np.ceil(values.max())))


def probe(data,number,tx,metric):
    selected = select(data,metric,tx)
    k = number-1
    if not 0<=k<selected['values'].size:
        raise ValueError(f"探针序号应为 1 至 {selected['values'].size}")
    return dict(run=int(data['run'].flat[k]),rx=int(data['rx_index'].flat[k]),
                tx=int(selected['tx'].flat[k]),active=bool(selected['active'].flat[k]),
                flagged=bool(selected['flagged'].flat[k]),value=float(selected['values'].flat[k]),
                xyz_m=selected['xyz'].reshape(-1,3)[k])
