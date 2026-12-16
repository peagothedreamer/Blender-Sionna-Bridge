# SPDX-License-Identifier: GPL-3.0-or-later
"""Grid selection and presentation. Never interpolate unknown link values."""
import numpy as np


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
