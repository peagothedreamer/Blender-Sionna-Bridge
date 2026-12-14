# SPDX-License-Identifier: GPL-3.0-or-later
"""External Python worker. No Blender imports."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid


def solve(root, cpu=False, *, merge=False):
    import drjit as dr
    import mitsuba as mi
    import numpy as np
    if cpu:
        mi.set_variant('llvm_ad_mono_polarized')
    import sionna.rt as rt

    cfg = json.loads((root/'job.json').read_text(encoding='utf8'))
    start = time.perf_counter()
    scene = rt.load_scene(str(root/'scene.xml'), merge_shapes=merge)
    scene.frequency = cfg['frequency_hz']
    tx, rx = [[n for n in cfg['nodes'] if n['role'] == role] for role in ('TX', 'RX')]
    def array(count):
        return rt.PlanarArray(num_rows=1, num_cols=count, pattern='iso', polarization='V')
    scene.tx_array = array(cfg['tx_ant'])
    scene.rx_array = array(cfg['rx_ant'])
    for i, node in enumerate(tx):
        scene.add(rt.Transmitter(name=f'tx{i}', position=node['position'],
                                power_dbm=node['dbm'], orientation=node['orientation']))
    for j, node in enumerate(rx):
        scene.add(rt.Receiver(name=f'rx{j}', position=node['position'],
                             orientation=node['orientation']))
    dr.sync_thread()
    loaded = time.perf_counter()
    paths = rt.PathSolver()(scene, synthetic_array=True, **cfg['solver'])
    a, tau = paths.cir(normalize_delays=False, out_type='numpy')
    a = np.asarray(a)[..., 0]
    tau = np.asarray(tau).reshape(len(rx), len(tx), a.shape[-1])
    valid = np.asarray(paths.valid).reshape(tau.shape)
    dr.sync_thread()
    solved = time.perf_counter()
    if not (np.isfinite(a).all() and np.isfinite(tau[valid]).all()):
        raise ValueError("Non-finite path data")
    vertices = interactions = None
    if cfg['solver']['max_depth'] and a.shape[-1]:
        vertices = np.asarray(paths.vertices)
        interactions = np.asarray(paths.interactions)
    links, lines = [], []
    for j, rec in enumerate(rx):
        for i, src in enumerate(tx):
            keep = np.flatnonzero(valid[j, i])
            power = np.mean(np.abs(a[j, :, i, :, :]).astype(float)**2, axis=(0, 1))
            total = float(power[keep].sum())
            gain = 10*math.log10(total) if total > 0 else None
            links.append(dict(tx=src['label'], rx=rec['label'], paths=len(keep),
                              first_ns=float(tau[j, i, keep].min()*1e9) if len(keep) else None,
                              gain_db=gain, rx_dbm=src['dbm']+gain if total > 0 else None))
            for k in keep[np.argsort(-power[keep])[:5]]:
                via = []
                if vertices is not None:
                    mask = interactions[:, j, i, k] != 0
                    via = vertices[:, j, i, k][mask].tolist()
                lines.append([src['position'], *via, rec['position']])
    np.savez_compressed(root/'cir.npz', a=a, tau_s=tau, valid=valid,
                        tx=[n['label'] for n in tx], rx=[n['label'] for n in rx])
    report = dict(rt=rt.__version__, mitsuba=mi.__version__, drjit=dr.__version__,
                  variant=mi.variant(), load_s=loaded-start, solve_cir_s=solved-loaded,
                  shape=list(a.shape), links=links, rays=lines)
    (root/'result.json').write_text(json.dumps(report, indent=2, ensure_ascii=False,
                                               allow_nan=False), encoding='utf8')
    print(report['variant'], report['shape'], links[:3], file=sys.stderr)



def remote(root, host, gpu, cpu=False):
    if not re.fullmatch(r'[a-zA-Z0-9_][a-zA-Z0-9_.@-]*', host):
        raise ValueError("Use an SSH host alias")
    job = 'blender-sionna-bridge/jobs/' + uuid.uuid4().hex
    flags = ['-oBatchMode=yes', '-oConnectTimeout=15']
    def execute(*args):
        subprocess.run(args, check=True, timeout=3600)
    execute('ssh', *flags, host, 'mkdir -p ' + job)
    execute('scp', *flags, '-r', str(Path(__file__).resolve()), str(root/'scene.xml'),
            str(root/'job.json'), str(root/'meshes'), host+':'+job+'/')
    print("Remote job", job, flush=True)
    rel = job.split('/', 1)[1]
    execute('ssh', *flags, host,
            'cd blender-sionna-bridge && '
            'if test -d optix; then export LD_LIBRARY_PATH="$PWD/optix:$LD_LIBRARY_PATH"; fi && '
            f'CUDA_VISIBLE_DEVICES={gpu} .venv/bin/python {rel}/solver.py {rel}'
            + (' --cpu' if cpu else ''))
    for name in ('cir.npz', 'result.json'):
        execute('scp', *flags, host+':'+job+'/'+name, str(root/name))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('--ssh')
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()
    os.environ['PYTHONIOENCODING'] = 'utf8'
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf8')
    if args.ssh:
        remote(args.directory.resolve(), args.ssh, args.gpu, args.cpu)
    else:
        solve(args.directory.resolve(), args.cpu)
