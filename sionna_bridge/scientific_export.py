# SPDX-License-Identifier: GPL-3.0-or-later
"""Isolated, local MAT v5 / HDF5 writer. No Blender, RT or GPU dependency."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

if __package__:
    from . import channel as ch
else:
    # Blender starts the installed worker with python -I. Never import from a job.
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import channel as ch

AXES = dict(a='rx,rx_port,tx,tx_port,path',tau_s='rx,tx,path',valid='rx,tx,path',
            events='depth,rx,tx,path',via='depth,rx,tx,path,xyz',
            materials='depth,rx,tx,path',tx='tx',rx='rx',origin_m='xyz',
            tx_world_m='tx,xyz',rx_world_m='rx,xyz',tx_dbm='tx',batches='batch',
            **{k:'rx,tx,path' for k in ch.ANGLES})
ANALYSIS = dict(a='rx_port,tx_port,valid_path',tau_s='valid_path',
                events='valid_path,depth',via_m='valid_path,depth,xyz',
                H='offset,rx_port,tx_port',singular_values='offset,mode',
                rank='offset',condition='offset',offsets_hz='offset',
                pdp_power='time_bin',pdp_left_ns='time_bin',
                aoa_power='el,az',aod_power='el,az',az_edges_deg='az_edge',el_edges_deg='el_edge',
                **{k:'valid_path' for k in ch.ANGLES})
COVERAGE = dict(xyz_m='z,y,x,xyz',rx_dbm='z,y,x,tx',gain_db='z,y,x,tx',
                saturated='z,y,x,tx',valid='z,y,x,tx',tx='tx',run='z,y,x',rx_index='z,y,x',
                spacing_m='xyz')


def encode(data):
    return json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False)


def h5_write(group,data,axes):
    import h5py
    for name,value in data.items():
        if isinstance(value,dict):
            h5_write(group.create_group(name),value,ANALYSIS)
            continue
        v = np.asarray(value)
        opt = dict(compression='gzip',compression_opts=4,shuffle=True) if v.size>=512 and v.ndim else {}
        if v.dtype.kind in 'US':
            v = v.astype(h5py.string_dtype('utf-8'))
            opt = {}
        d = group.create_dataset(name,data=v,**opt)
        if name in axes:
            d.attrs['axes'] = axes[name]


def write_files(folder,name,data,fmt,axes):
    if fmt in ('h5','both'):
        import h5py
        with h5py.File(folder/(name+'.h5'),'x') as f:
            f.attrs['format'] = 'Sionna Bridge 1.3'
            h5_write(f,data,axes)
    if fmt in ('mat','both'):
        from scipy.io import savemat
        def check(value):
            if isinstance(value,dict):
                return sum(check(v) for v in value.values())
            return np.asarray(value).nbytes
        if any(check(val)>=2_000_000_000 for val in data.values()):
            raise ValueError('单个变量超出 MAT v5 大小限制，请选择 HDF5')
        with (folder/(name+'.mat')).open('xb') as stream:
            savemat(stream,data,format='5',do_compression=True,oned_as='column',long_field_names=True)


def linked(z,cfg,i,j,analysis):
    d = ch.analyze(ch.link_paths(z,cfg,i-1,j-1),**analysis)
    return {k:(np.nan if v is None else v) for k,v in d.items()}


def export(root,folder,fmt,number=1,all_runs=False,tx=1,rx=1,analysis=None,derive=True):
    root,folder = Path(root),Path(folder)
    if fmt not in ('mat','h5','both'):
        raise ValueError('未知文件类型')
    if not root.is_dir() or number<1:
        raise ValueError('请选择仿真目录及序号')
    if fmt in ('mat','both'):
        from scipy import io
    if fmt in ('h5','both'):
        import h5py
    report = dict(format=fmt,all_runs=all_runs,derived=derive,selected_tx=tx,selected_rx=rx,
                  analysis_options=analysis or {},runs=[],axes=AXES,analysis_axes=ANALYSIS,
                  description='Raw array coordinates in metres relative to origin_m. Angles in degrees. '
                     'source_slot, tx_index, rx_index in analysis and material indices are zero-based. '
                     'Series runs and grid mapping are one-based. Only valid=true slots are physical. '
                     'All links are raw. Optional derived data refer to one port matrix per selected link.')
    total = ch.count(root)
    if not 1<=number<=total:
        raise ValueError('结果序号超出范围')
    inputs = range(1,total+1) if all_runs else [number]
    folder.mkdir(parents=True,exist_ok=True)
    series = root/'series'/'manifest.json'
    grid = False
    if series.is_file():
        manifest = ch.load(series)
        if not manifest['complete']:
            raise ValueError('实验尚未结束')
        report['series'] = manifest
        if manifest['kind']=='grid':
            grid = True
            report['grid_analysis_run'] = number if derive else None
            report['coverage_axes'] = COVERAGE
            data = ch.read(root/'series'/'coverage.npz')
            data.update(axes_json=encode(COVERAGE),manifest_json=encode(manifest))
            write_files(folder,'coverage',data,fmt,COVERAGE)
    elif (root/'sweep'/'manifest.json').is_file():
        report['sweep'] = ch.load(root/'sweep'/'manifest.json')
    for n in inputs:
        print(f'Export {n}/{total}',flush=True)
        cfg,meta,path = ch.entry(root,n)
        z = ch.read(path)
        ch.validate(z)
        # Export known fields only. User-provided NPZ names must not become HDF5 paths.
        data = {k:z[k] for k in AXES if k in z}
        src,dst = ch.devices(cfg,z)
        origin = np.array(cfg['origin_m'],float)
        data.update(frequency_hz=cfg['frequency_hz'],origin_m=origin,run=n,
                    tx_world_m=np.array([s['position'] for s in src])+origin,
                    rx_world_m=np.array([s['position'] for s in dst])+origin,
                    tx_dbm=np.array([s['dbm'] for s in src],float),
                    job_json=encode(cfg),result_json=encode(meta),
                    axes_json=encode(AXES),analysis_axes_json=encode(ANALYSIS))
        details = path.parent/'comparison.json'
        if details.is_file():
            data['comparison_json'] = encode(ch.load(details))
        if derive and (not grid or n==number):
            data['analysis'] = linked(z,cfg,tx,rx,analysis or {})
        name = f'run_{n:04d}'
        write_files(folder,name,data,fmt,AXES)
        report['runs'].append(dict(run=n,base=name,frequency_hz=cfg['frequency_hz'],
                                   has_analysis='analysis' in data,
                                   shape=list(z['a'].shape),issues=ch.warnings_for(meta)))
    (folder/'index.json').write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2),
                                     encoding='utf8')
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--format',choices=('mat','h5','both'),default='both')
    parser.add_argument('--number',type=int,default=1)
    parser.add_argument('--tx',type=int,default=1)
    parser.add_argument('--rx',type=int,default=1)
    parser.add_argument('--all',action='store_true')
    parser.add_argument('--raw',action='store_true')
    parser.add_argument('--analysis',default='{}')
    opts = parser.parse_args()
    if hasattr(sys.stdout,'reconfigure'):
        sys.stdout.reconfigure(encoding='utf8')
        sys.stderr.reconfigure(encoding='utf8')
    export(opts.root,opts.folder,opts.format,opts.number,opts.all,opts.tx,opts.rx,
           json.loads(opts.analysis),not opts.raw)


if __name__=='__main__':
    main()
