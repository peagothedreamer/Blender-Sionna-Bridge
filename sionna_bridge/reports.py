# SPDX-License-Identifier: GPL-3.0-or-later
"""Portable, self-contained link reports. No plotting package in Blender."""
import csv
import json
import math
from pathlib import Path
import tempfile

import numpy as np

if __package__:
    from . import channel as ch
else:
    import channel as ch


def clean(v):
    if isinstance(v,np.ndarray):
        return clean(v.tolist())
    if isinstance(v,np.generic):
        return clean(v.item())
    if isinstance(v,dict):
        return {k:clean(val) for k,val in v.items()}
    if isinstance(v,(list,tuple)):
        return [clean(item) for item in v]
    if isinstance(v,float) and not math.isfinite(v):
        return None
    return v


def save_html(path,data,template='report.html'):
    # Never put labels supplied by the scene into HTML markup.
    encoded = json.dumps(clean(data),ensure_ascii=False,separators=(',',':'),allow_nan=False)
    encoded = encoded.replace('<',r'\u003c').replace('>',r'\u003e').replace('&',r'\u0026')
    text = Path(__file__).with_name(template).read_text(encoding='utf8')
    path.write_text(text.replace('__SRT_DATA__',encoded),encoding='utf8')


def write_csv(path,columns,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        w = csv.writer(stream)
        w.writerow(columns)
        for row in rows:
            w.writerow(clean(row))


def spectrum_csv(path,d):
    def rows():
        for which in ('aoa','aod'):
            hist = d[which+'_power']
            for i,j in zip(*np.where(hist>0)):
                yield [which,*d['az_edges_deg'][j:j+2],*d['el_edges_deg'][i:i+2],hist[i,j]]
    write_csv(path,['spectrum','az_lo_deg','az_hi_deg','el_lo_deg','el_hi_deg','power'],rows())


def magnitude(x):
    return np.abs(x)


def phase(x):
    return np.where(np.abs(x)>0,np.angle(x,deg=True),np.nan)


def report(root,number,d,report,tx_port=1,rx_port=1):
    """Save all numeric paths and matrices, chart the selected port pair."""
    root = Path(root)
    h = d['H']
    nf,nr,nt = h.shape
    if not (1<=tx_port<=nt and 1<=rx_port<=nr):
        raise ValueError(f'当前链路有 {nt} 个 TX 端口、{nr} 个 RX 端口')
    out = root/'analysis'
    out.mkdir(exist_ok=True)
    name = f"run{number:04d}_tx{d['tx_index']+1}_rx{d['rx_index']+1}_"
    folder = Path(tempfile.mkdtemp(prefix=name,dir=out))
    i,j = tx_port-1,rx_port-1
    a = d['a'][j,i]
    pair = h[:,j,i]
    mid = nf//2
    issues = ch.warnings_for(report)
    np.savez_compressed(folder/'channel.npz',**{k:v for k,v in d.items() if v is not None},
                        tx_port=tx_port,rx_port=rx_port,issues=np.asarray(issues,dtype=str))
    types = [ch.EVENTS[int(k)] for k in d['kind']]
    chains = ['>'.join(ch.EVENTS.get(int(k),'UNKNOWN') for k in events if k) or kind
              for events,kind in zip(d['events'],types)]
    write_csv(folder/'paths.csv',
        ['slot_1based','kind','sequence','delay_ns','mean_port_power','pair_real','pair_imag',
         'pair_phase_deg',*ch.ANGLES],
        zip(d['source_slot']+1,types,chains,d['tau_s']*1e9,d['power'],a.real,a.imag,phase(a),
            *(d[key] for key in ch.ANGLES)))
    write_csv(folder/'cfr.csv',
        ['offset_hz','pair_real','pair_imag','pair_magnitude','pair_phase_deg','rank','condition',
         *[f'sigma_{k+1}' for k in range(min(nr,nt))]],
        ([offset,c.real,c.imag,abs(c),p,r,q,*sv] for offset,c,p,r,q,sv in zip(
            d['offsets_hz'],pair,phase(pair),d['rank'],d['condition'],d['singular_values'])))
    write_csv(folder/'pdp.csv',['left_ns','right_ns','power'],
              zip(d['pdp_left_ns'],d['pdp_left_ns']+d['bin_ns'],d['pdp_power']))
    spectrum_csv(folder/'angles.csv',d)
    basic = ('tx','rx','frequency_hz','angle_source','gain_db','first_ns','mean_ns','rms_ns',
             'center_rank','center_condition','bin_ns','rank_db')
    meta = dict(**{k:d[k] for k in basic},tx_port=tx_port,rx_port=rx_port,nt=nt,nr=nr,
                paths=len(a),run=number,issues=issues,engine=report.get('engine',{}),
                observed='candidates' in report,shape=list(h.shape),
                angle_deg=float(np.diff(d['az_edges_deg'])[0]),bandwidth_mhz=d['offsets_hz'][-1]*2.e-6,
                axes=dict(H='offset,rx_port,tx_port',a='rx_port,tx_port,valid_path',
                          via_m='valid_path,depth,xyz',aoa_power='el,az',aod_power='el,az'),
                indexing='UI, CSV slot and pair ports start at 1. NPZ source_slot, tx_index, rx_index start at 0.')
    (folder/'summary.json').write_text(json.dumps(clean(meta),ensure_ascii=False,indent=2,allow_nan=False),
                                       encoding='utf8')
    # Limit the browser payload. The NPZ and CSV retain every path and mode.
    idx = np.arange(len(a))
    if len(a)>6000:
        idx = np.sort(np.argpartition(-d['power'],5999)[:6000])
    data = dict(meta=meta,t=d['tau_s'][idx]*1e9,slot=d['source_slot'][idx]+1,
                chain=[chains[k] for k in idx],kind=d['kind'][idx],
                p=d['power'][idx],amp=magnitude(a[idx]),phase=phase(a[idx]),
                delay=d['pdp_left_ns'],pdp=d['pdp_power'],f=d['offsets_hz']*1.e-6,
                h=magnitude(pair),hp=phase(pair),rank=d['rank'],cond=d['condition'],
                sv=d['singular_values'][:,:8].T,matrix=magnitude(h[mid]),matrix_phase=phase(h[mid]),
                az=d['az_edges_deg'],el=d['el_edges_deg'],aoa=d['aoa_power'],aod=d['aod_power'],
                angles={key:d[key][idx] for key in ch.ANGLES})
    save_html(folder/'index.html',data)
    return folder


def study(root):
    """Generate a local overview from data files, without any executable remote HTML."""
    folder = Path(root)/'series'
    m = ch.load(folder/'manifest.json')
    if not m['complete'] or m['count']!=len(m['runs']):
        raise ValueError('实验尚未完成')
    data = dict(kind=m['kind'],plan=m['plan'],seconds=m['elapsed_s'])
    if m['kind']=='grid':
        grid = ch.read(folder/'coverage.npz')
        if grid['valid'].size>1_500_000:
            raise ValueError('此网格超过网页预览上限，请在 Blender 中查看切片或导出 HDF5')
        data.update({k:grid[k] for k in ('gain_db','rx_dbm','saturated','tx','run','rx_index')})
        xyz = grid['xyz_m']
        data.update(x=xyz[0,0,:,0],y=xyz[0,:,0,1],z=xyz[:,0,0,2])
        cfg = ch.load(Path(root)/'job.json')
        data['hz'] = cfg['frequency_hz']
    elif m['kind']=='batch':
        data.update(runs=m['runs'],paired=m['paired'])
        links = []
        for i,row in enumerate(m['runs']):
            out = folder/f'{i:04d}'
            report = ch.load(out/'result.json')
            names = [[link['tx'],link['rx']] for link in report['links']]
            if i==0:
                data['names'] = names
            if data['names']!=names:
                raise ValueError('对照链路次序不一致')
            if len(names)*len(m['runs'])>500_000:
                raise ValueError('此批次超过网页预览上限，请查看汇总 CSV')
            links.append([[link['gain_db'],link['first_ns'],link['paths']] for link in report['links']])
        data['links'] = links
    else:
        raise ValueError('未知实验类型')
    dst = Path(root)/'analysis'
    dst.mkdir(exist_ok=True)
    path = Path(tempfile.mkdtemp(prefix=m['kind']+'_',dir=dst))/'index.html'
    save_html(path,data,'study.html')
    return path
