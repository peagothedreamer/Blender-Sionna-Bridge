# SPDX-License-Identifier: GPL-3.0-or-later
"""External Python worker. No Blender imports."""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace
import uuid


# Project carrier range (1–100 GHz) intersected with each supported ITU band.
MAX_GHZ = {'brick':40, 'plywood':40, 'marble':60, 'asphalt_concrete':40,
           'very_dry_ground':10, 'medium_dry_ground':10, 'wet_ground':10}


def observe_candidates(solver,rt):
    """Instrument one worker-local deterministic generator, never patch the installation."""
    if rt.__version__!='2.1.0':
        raise RuntimeError('Candidate observation requires Sionna RT 2.1.0')
    from sionna.rt.path_solvers.sb_deterministic import SBDeterministicCandidateGenerator

    class Observer(SBDeterministicCandidateGenerator):
        def _shoot_and_bounce(self,scene,src,tgt,paths,samples,cap,depth,counters,*args):
            super()._shoot_and_bounce(scene,src,tgt,paths,samples,cap,depth,counters,*args)
            self.counts = counters
            self.total = paths.paths_counter

    solver._candidate_generator = Observer()
    return solver._candidate_generator


def load_scene(rt, root, cfg, merge=False):
    scene = rt.load_scene(str(root/'scene.xml'), merge_shapes=merge)
    scene.frequency = cfg['frequency_hz']
    tx, rx = [[n for n in cfg['nodes'] if n['role'] == role] for role in ('TX', 'RX')]
    def array(side):
        if 'arrays' in cfg:
            return rt.PlanarArray(**cfg['arrays'][side])
        count = cfg[side+'_ant']
        return rt.PlanarArray(num_rows=1, num_cols=count, pattern='iso', polarization='V')
    scene.tx_array = array('tx')
    scene.rx_array = array('rx')
    if cfg['solver'].get('diffuse_reflection'):
        for mat in scene.radio_materials.values():
            mat.scattering_coefficient = cfg['scattering_coefficient']
    for i, node in enumerate(tx):
        scene.add(rt.Transmitter(name=f'tx{i}', position=node['position'],
                                power_dbm=node['dbm'], orientation=node['orientation']))
    for j, node in enumerate(rx):
        scene.add(rt.Receiver(name=f'rx{j}', position=node['position'],
                             orientation=node['orientation']))
    return scene, tx, rx


def scene_key(root, cfg, cpu, merge):
    """The worker only reuses a single immutable Bridge export within a study."""
    files = [root/'scene.xml']
    for material in cfg['materials']:
        name = material['file']
        if Path(name).name != name or not name.endswith('.ply'):
            raise ValueError('Invalid Bridge mesh name')
        files.append(root/'meshes'/name)
    def digest(path):
        with path.open('rb') as stream:
            return hashlib.file_digest(stream, 'sha256').digest()
    return root, cpu, merge, json.dumps(cfg,sort_keys=True), tuple(map(digest, files))


def experiment_key(cfg):
    """Only RX labels/locations and solver controls may change on a resident scene."""
    radio = dict(cfg)
    for key in ('ray_mode','solver'):
        radio.pop(key,None)
    radio['diffuse_materials'] = cfg['solver'].get('diffuse_reflection',False)
    radio['nodes'] = [dict(n,position=None,label=None) if n['role']=='RX' else n
                      for n in cfg['nodes']]
    return radio


def configure_solver(rt, scene, cfg, observe, *, fast_sweep=False):
    """Select an explicit deterministic mode. Retain the user's native default."""
    mode = cfg.get('ray_mode', 'native')
    deterministic = cfg.get('deterministic', False)
    if mode not in ('native','sparse','planes') or (mode != 'native' and not deterministic):
        raise ValueError('Invalid ray tracing mode')
    if fast_sweep:
        check_sweep_mode(cfg)
    ground = cfg.get('terrain_first',False)
    if ground and (mode!='sparse' or cfg.get('terrain_index')!=0 or len(cfg['materials'])!=1
                   or not cfg.get('audit_paths') or cfg['solver']['refraction']
                   or cfg['solver']['max_depth']<2):
        raise ValueError('Analytic first bounce requires an audited, opaque terrain')
    if mode != 'native' or observe:
        options = cfg['solver']
        nt,nr = len(scene.transmitters),len(scene.receivers)
        cap,depth = options['max_num_paths_per_src'], options['max_depth']
        if cap < nr or nt*cap >= 2**31 or nt*cap*max(1,depth) >= 2**32:
            raise ValueError('Invalid per-source capacity for this receiver count or depth')
        if depth*options['samples_per_src']*nt*nr >= 2**32:
            raise ValueError('Sionna RT candidate index range exceeded')
    solver = rt.PathSolver(deterministic=deterministic)
    details = dict(requested=mode, used=mode)
    if mode != 'native':
        if rt.__version__ != '2.1.0':
            raise RuntimeError('Accelerated tracing requires Sionna RT 2.1.0')
        fast = runpy.run_path(str(Path(__file__).with_name('fast_rt.py')))
        if mode == 'planes':
            panels = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('panels.py'))))
            try:
                generator, keys = fast['prepare_planes'](scene, cfg['solver'], panels)
                details.update(planes=keys, chains=generator.num_chains)
            except panels.Ineligible as error:
                details.update(used='sparse', fallback=str(error))
        if details['used'] == 'sparse':
            generator = fast['TerrainGenerator' if ground else 'SparseGenerator']()
            if ground:
                details['analytic_first'] = True
        solver._candidate_generator = generator
        if fast_sweep:
            import drjit as dr
            import mitsuba as mi
            if (dr.__version__!='1.5.0' or mi.__version__!='3.9.1'
                    or mi.variant()!='cuda_ad_mono_polarized'):
                raise RuntimeError('Fast sweeps require CUDA, Mitsuba 3.9.1 and Dr.Jit 1.5.0')
            fast['enable_sweep'](scene,solver)
    elif observe:
        if not deterministic:
            raise ValueError('Verification needs deterministic candidate generation')
        observe_candidates(solver,rt)
    return solver, details


def path_evidence(scene, paths, valid, interactions, vertices, depth):
    """Save all interactions, including those outside the five-path preview."""
    import numpy as np
    if interactions is None:
        interactions = np.zeros((depth,*valid.shape),dtype=np.uint32)
        vertices = np.zeros((*interactions.shape,3),dtype=np.float32)
    labels = np.full(interactions.shape,-1,dtype=np.int32)
    hit = (interactions != 0) & valid[None,...]
    if hit.any():
        ids = np.asarray(paths.objects)
        # Object IDs are runtime pointers. Use the stable XML batch name instead.
        for k, obj in enumerate(sorted(scene.objects.values(), key=lambda o:o.name)):
            labels[hit & (ids == obj.object_id)] = k
        if (labels[hit] < 0).any() or not np.isfinite(vertices[hit]).all():
            raise ValueError('Unidentified material or invalid path coordinate')
    return dict(events=interactions, via=np.where(hit[...,None],vertices,0.), materials=labels,
                batches=np.array(sorted(o.name for o in scene.objects.values())))


def path_angles(paths,valid):
    """Use the solver's path directions, including near edges and depth zero."""
    import numpy as np
    data = {}
    for key,side in (('aod','t'),('aoa','r')):
        for axis,angle in (('az','phi_'),('el','theta_')):
            values = np.zeros(valid.shape,dtype=np.float32)
            if valid.any():
                rad = np.asarray(getattr(paths,angle+side)).reshape(valid.shape)[valid]
                if not np.isfinite(rad).all():
                    raise ValueError('Non-finite path direction')
                deg = np.degrees(rad.astype(float))
                values[valid] = (deg+180.)%360.-180. if axis=='az' else np.clip(90.-deg,-90.,90.)
                if axis=='az':
                    values[values>=180.] -= 360.
            data[key+'_'+axis+'_deg'] = values
    return data


def set_carrier(scene, frequency_hz, dr):
    """Update ITU materials first, then avoid embedding this band in JIT code."""
    scene.frequency = frequency_hz
    dr.make_opaque(scene.frequency)
    for material in scene.radio_materials.values():
        dr.make_opaque(material.relative_permittivity, material.conductivity)


def trace_cir(scene,solver,options):
    """Run the identical hot path for production and paired timing."""
    import drjit as dr
    import numpy as np
    paths = solver(scene, synthetic_array=True, **options)
    a,tau = paths.cir(normalize_delays=False,out_type='numpy')
    a = np.asarray(a)[...,0]
    tau = np.asarray(tau).reshape(len(scene.receivers),len(scene.transmitters),a.shape[-1])
    valid = np.asarray(paths.valid).reshape(tau.shape)
    dr.sync_thread()
    return paths,a,tau,valid


def solve(root, cpu=False, *, merge=False, samples=None, mirrors=None, resident=None,
          frequency_hz=None, destination=None, fast_sweep=False, study_slots=None,config=None):
    import drjit as dr
    import mitsuba as mi
    import numpy as np
    if cpu:
        mi.set_variant('llvm_ad_mono_polarized')
    import sionna.rt as rt

    cfg = (json.loads((root/'job.json').read_text(encoding='utf8'))
           if config is None else copy.deepcopy(config))
    dest = root if destination is None else destination
    start = time.perf_counter()
    reuse = False
    if resident is not None:
        if config is not None and (fast_sweep or frequency_hz is not None or samples is not None):
            raise ValueError('Series jobs must retrace all paths for each setting')
        key = scene_key(root,experiment_key(cfg) if config is not None else cfg,cpu,merge)
        reuse = resident.get('key') == key
        if not reuse:
            resident.clear()
    if reuse:
        scene,tx,rx = resident['data']
        if config is not None:
            # Only reuse the loaded scene. The solver always generates paths anew.
            rx = [n for n in cfg['nodes'] if n['role']=='RX']
            for j,node in enumerate(rx):
                scene.receivers[f'rx{j}'].position = node['position']
            resident['data'] = scene,tx,rx
    else:
        scene,tx,rx = load_scene(rt,root,cfg,merge)
        if resident is not None:
            resident.update(key=key, data=(scene,tx,rx))
    if frequency_hz is not None:
        # Use Sionna's setter, which updates each ITU material. Never
        # extrapolate a previous carrier's field or baseband coefficients.
        cfg['frequency_hz'] = frequency_hz
        set_carrier(scene,frequency_hz,dr)
    if samples is not None:
        cfg['solver']['samples_per_src'] = samples
    dr.sync_thread()
    loaded = time.perf_counter()
    deterministic = cfg.get('deterministic', False)
    audit = cfg.get('audit_paths',False)
    if mirrors is not None:
        if (not deterministic or cfg['solver']['refraction'] or cfg['solver']['max_depth']<1
                or len(cfg['materials'])!=1 or cfg.get('terrain_index')!=0):
            raise ValueError('Reflection verification requires one specular terrain')
    observe = mirrors is not None or audit
    if fast_sweep and (frequency_hz is None or resident is None):
        raise ValueError('Fast sweeps require an explicit list of carriers')
    options_key = (json.dumps([cfg['solver'],cfg.get('ray_mode','native')],sort_keys=True)
                   if config is not None else None)
    reuse_solver = (reuse and resident.get('observe')==observe and
                    resident.get('fast_sweep')==fast_sweep and resident.get('options_key')==options_key)
    if reuse_solver:
        solver, details = resident['solver']
    else:
        solver, details = configure_solver(rt, scene, cfg, observe,fast_sweep=fast_sweep)
        if resident is not None:
            resident.update(observe=observe,solver=(solver,details),fast_sweep=fast_sweep,
                            options_key=options_key)
    engine = dict(details)
    if fast_sweep and study_slots:
        solver._field_calculator.resident_scenes = tuple(
            slot['data'][0] for slot in study_slots.values() if slot is not resident)
    dr.sync_thread()
    prepared = time.perf_counter()
    paths,a,tau,valid = trace_cir(scene,solver,cfg['solver'])
    solved = time.perf_counter()
    if fast_sweep:
        engine.update(geometry_reused=getattr(solver._candidate_generator,'reused',False),
                      field_recordings=solver._field_calculator.compute.n_recordings)
        if solver._field_calculator.fallback:
            engine['field_fallback'] = solver._field_calculator.fallback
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
            nonzero = keep[power[keep]>0]
            links.append(dict(tx=src['label'], rx=rec['label'], paths=len(keep),
                              first_ns=float(tau[j, i, nonzero].min()*1e9) if len(nonzero) else None,
                              gain_db=gain, rx_dbm=src['dbm']+gain if total > 0 else None))
            for k in keep[np.argsort(-power[keep])[:5]]:
                via = []
                if vertices is not None:
                    mask = interactions[:, j, i, k] != 0
                    via = vertices[:, j, i, k][mask].tolist()
                lines.append([src['position'], *via, rec['position']])
    extra = (path_evidence(scene,paths,valid,interactions,vertices,cfg['solver']['max_depth'])
             if audit or cfg.get('record_paths') else {})
    if cfg.get('record_paths'):
        extra.update(path_angles(paths,valid))
    np.savez_compressed(dest/'cir.npz', a=a, tau_s=tau, valid=valid, **extra,
                        tx=[n['label'] for n in tx], rx=[n['label'] for n in rx])
    report = dict(rt=rt.__version__, mitsuba=mi.__version__, drjit=dr.__version__,
                  variant=mi.variant(), deterministic=deterministic, solver=cfg['solver'],
                  frequency_hz=cfg['frequency_hz'],solver_reused=reuse_solver,
                  runtime_carrier=frequency_hz is not None,
                  load_s=loaded-start, solve_cir_s=solved-loaded, scene_reused=reuse,
                  prepare_s=prepared-loaded, trace_cir_s=solved-prepared, engine=engine,
                  shape=list(a.shape), links=links, rays=lines)
    if mirrors is not None or audit or engine['requested'] != 'native':
        observer = solver._candidate_generator
        if getattr(observer,'fallback',None):
            engine.update(used='native', sparse_fallback=observer.fallback)
        if cfg['solver']['max_depth'] == 0:
            counts = valid.sum(axis=(0,2)).tolist()
            engine.update(used='native',los_only=True)
        else:
            counts = np.asarray(observer.counts).tolist()
            if sum(counts)!=int(observer.total[0]):
                raise ValueError('Inconsistent candidate counters')
        cap = cfg['solver']['max_num_paths_per_src']
        report['candidates'] = dict(counts=counts, cap=cap, saturated=any(c>=cap for c in counts))
        if hasattr(observer,'clipped'):
            report['candidates']['clipped'] = observer.clipped
        if hasattr(observer,'first'):
            report['candidates']['first_before_visibility'] = observer.first
    if mirrors is not None:
        if interactions is None:
            interactions = np.zeros((cfg['solver']['max_depth'],*valid.shape),dtype=np.uint32)
            vertices = np.zeros((*interactions.shape,3))
        check = runpy.run_path(str(Path(__file__).with_name('terrain.py')))['trace_check']
        report['trace_check'] = check(mirrors,[n['label'] for n in tx],[n['label'] for n in rx],
            cfg['solver']['max_num_paths_per_src'],counts,valid,interactions,vertices)
    (dest/'result.json').write_text(json.dumps(report, indent=2, ensure_ascii=False,
                                               allow_nan=False), encoding='utf8')
    print(report['variant'], report['shape'], links[:3], file=sys.stderr)
    return report



def levels(root):
    settings = json.loads((root/'study.json').read_text(encoding='utf8'))
    if 'adaptive' in settings:
        if settings['adaptive']['require_zero']:
            return ('reference','adaptive')
        return ('reference','planar','coarse','adaptive')
    if settings.get('validation',{}).get('mode')=='terrain':
        return ('reference','guarded','repaired')
    if settings.get('validation',{}).get('mode')=='panels':
        return ('reference','panels')
    return ('reference','planar','coarse')


def finalize(root):
    out = root/'evaluation'
    comparison = json.loads((out/'comparison.json').read_text(encoding='utf8'))
    selected = comparison['selected']
    if selected not in levels(root):
        raise ValueError('Invalid model name')
    for name in ('scene.xml', 'job.json'):
        shutil.copyfile(root/selected/name, root/name)
    shutil.copytree(root/selected/'meshes', root/'meshes')
    shutil.copyfile(out/'comparison.json', root/'comparison.json')
    for name in ('cir.npz', 'result.json'):
        shutil.copyfile(out/f'{selected}_{name}', root/name)
    model = comparison['models'][selected]
    if 'trace_issues' in model:
        path = root/'result.json'
        result = json.loads(path.read_text(encoding='utf8'))
        result['dual_trace_issues'] = model['trace_issues']
        path.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')


def check_sweep_mode(cfg):
    opts = cfg['solver']
    if (not cfg.get('deterministic') or cfg.get('ray_mode') not in ('planes','sparse')
            or opts['max_depth']<1 or opts.get('refraction',True)
            or any(opts.get(k,False) for k in ('diffraction','edge_diffraction','diffuse_reflection'))
            or not opts.get('specular_reflection',True)):
        raise ValueError('Fast sweeps require deterministic specular planes or sparse tracing')


def validate_sweep(root, frequencies, compare, fast_sweep=False):
    if compare and 'motion' in json.loads((root/'study.json').read_text(encoding='utf8')):
        raise ValueError('Micro-Doppler requires one fixed carrier')
    if (root/'sweep').exists():
        raise ValueError('A sweep already exists. Use a fresh export or copy.')
    folders = [root/k for k in levels(root)] if compare else [root]
    for folder in folders:
        cfg = json.loads((folder/'job.json').read_text(encoding='utf8'))
        upper = min(MAX_GHZ.get(m['itu'],100) for m in cfg['materials'])
        if not frequencies or any(not 1 <= f <= upper for f in frequencies):
            raise ValueError(f'All carriers must be between 1 and {upper} GHz')
        if fast_sweep and (not compare or folder.name!='reference'):
            check_sweep_mode(cfg)
            if cfg.get('terrain_first') and not compare:
                raise ValueError('Use --compare for audited terrain sweeps')


def choose_by_time(samples):
    from statistics import median
    a,b = samples['reference'],samples['panels']
    if len(a)!=len(b) or len(a)<2 or not all(math.isfinite(t) and t>0 for t in (*a,*b)):
        raise ValueError('Incomplete timing pairs')
    wins = sum(y<x for x,y in zip(a,b))
    use = wins>len(a)//2 and median(b)<median(a)
    return dict(samples_ms=samples,wins=wins,median_ratio=median(a)/median(b),
                preferred='panels' if use else 'reference')


def time_panels(root,slots):
    import drjit as dr
    import numpy as np
    names = ('reference','panels')
    options = json.loads((root/'reference'/'job.json').read_text(encoding='utf8'))['solver']
    values = {k:[] for k in names}
    # Alternate the order to balance thermal drift. No timing-run CIR is
    # substituted for the validated output.
    for repeat in range(10):
        for name in names[::1 if repeat%2==0 else -1]:
            slot = slots[root/name]
            scene,solver = slot['data'][0],slot['solver'][0]
            dr.sync_thread()
            start = time.perf_counter()
            paths,a,tau,valid = trace_cir(scene,solver,options)
            ms = 1000*(time.perf_counter()-start)
            if not np.isfinite(a).all() or not np.isfinite(tau[valid]).all():
                raise ValueError('Invalid timing-run channel')
            if repeat>=2:
                values[name].append(ms)
            del paths,a,tau,valid
    return choose_by_time(values)


def study_runner(root,cpu,fast_sweep=False):
    """Share at most one slot per model. No reuse across unrelated jobs."""
    evaluate = runpy.run_path(str(Path(__file__).with_name('accuracy.py')))['evaluate']
    validation = json.loads((root/'study.json').read_text(encoding='utf8')).get('validation',{})
    timed = validation.get('choose_by_time',False) and validation.get('mode')=='panels'
    slots = {}
    def run(frequency_hz=None,output=None):
        def worker(model,cpu,**kwargs):
            key = model if timed or output is not None else None
            return solve(model,cpu,frequency_hz=frequency_hz,resident=slots.setdefault(key,{}),
                         destination=output,fast_sweep=fast_sweep and model.name!='reference',
                         study_slots=slots,**kwargs)
        timer = (lambda:time_panels(root,slots)) if timed else None
        evaluate(root,worker,cpu,output=output,timer=timer)
    return run


def sweep(root, frequencies, cpu=False, compare=False, fast_sweep=False):
    """Share static scenes and solvers only inside this explicit frequency list."""
    validate_sweep(root,frequencies,compare,fast_sweep)
    out = root/'sweep'
    out.mkdir()
    start = time.perf_counter()
    if compare:
        evaluate_band = study_runner(root,cpu,fast_sweep)
    slots = {}
    rows = []
    for i,ghz in enumerate(frequencies):
        folder = out/f'{i:04d}'
        folder.mkdir()
        tick = time.perf_counter()
        hz = ghz*1e9
        if compare:
            evaluate_band(hz,folder)
            comparison = json.loads((folder/'comparison.json').read_text(encoding='utf8'))
            selected = comparison['selected']
            prefix = selected+'_'
            record = json.loads((folder/(prefix+'result.json')).read_text(encoding='utf8'))
        else:
            record = solve(root,cpu,frequency_hz=hz,resident=slots.setdefault(root,{}),
                           destination=folder,fast_sweep=fast_sweep)
            selected,prefix = 'input',''
        rows.append(dict(frequency_hz=hz,selected=selected,folder=folder.name,
            cir=prefix+'cir.npz',report=prefix+'result.json',seconds=time.perf_counter()-tick,
            engine=record['engine'],reused=record['scene_reused'],
            saturated=record.get('candidates',{}).get('saturated')))
    summary = dict(compare=compare,fast_sweep=fast_sweep,bands=rows,elapsed_s=time.perf_counter()-start)
    (out/'manifest.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf8')
    return summary


def _motion_inputs(root, study):
    motion = study['motion']
    n = motion['count']
    if (study.get('task')!='doppler' or type(n)!=int or not 4<=n<=256
            or not 0 < motion['dt_s'] < math.inf or study.get('adaptive')
            or study.get('validation',{}).get('mode','angle')!='angle'):
        raise ValueError('Invalid slow-time comparison settings')
    names = levels(root)
    folders = [root]+[root/'frames'/f'{i:04d}' for i in range(1,n)]
    def config(path):
        return json.loads(path.read_text(encoding='utf8'))
    def radios(frame):
        cfg = config(frame/'reference'/'job.json')
        return (cfg['frequency_hz'],cfg['solver'],cfg.get('arrays'),cfg['tx_ant'],cfg['rx_ant'],
                cfg.get('ray_mode','native'),[(a['role'],a['label'],a['dbm']) for a in cfg['nodes']])
    first = radios(root)
    for frame in folders[1:]:
        spec = config(frame/'study.json')
        keys = ('task','gain_db','delay_ns','nmse_db','bandwidth_mhz','tones','doppler_hz')
        if (any(study[k]!=spec[k] for k in keys) or names!=levels(frame)
                or radios(frame)!=first or ('validation' in spec)!=('validation' in study)
                or spec.get('validation',{}).get('mode','angle')!='angle'):
            raise ValueError('Animation changed radios, budgets, solver settings or device labels')
    return folders


def compare_study(root, cpu):
    study = json.loads((root/'study.json').read_text(encoding='utf8'))
    if 'motion' not in study:
        if study.get('task')=='doppler':
            raise ValueError('Use the complete animation export, not an individual frame')
        study_runner(root,cpu)()
        return
    import numpy as np
    compare_motion = runpy.run_path(str(Path(__file__).with_name('motion.py')))['compare_motion']
    frames = _motion_inputs(root,study)
    out = root/'evaluation'
    names = levels(root)
    reports = []
    for i,frame in enumerate(frames):
        print('Animation sample',i+1,'/',len(frames),flush=True)
        study_runner(frame,cpu)()
        folder = frame/'evaluation'
        reports.append(json.loads((folder/'comparison.json').read_text(encoding='utf8')))
        if i:
            target = out/'frames'/f'{i:04d}'
            target.parent.mkdir(exist_ok=True)
            folder.rename(target)
    first = reports[0]
    first['motion'] = study['motion']
    limits = first['limits']
    def series(name):
        rows = []
        for i in range(len(frames)):
            path = out/'frames'/f'{i:04d}' if i else out
            with np.load(path/(name+'_cir.npz'),allow_pickle=False) as z:
                rows.append({k:z[k] for k in ('tx','rx','tau_s','valid','a')})
        return rows
    reference = series('reference')
    dt = study['motion']['dt_s']
    if 'validation' in first:
        low = series('reference_half')
        first['motion_reference_check'] = compare_motion(reference,low,limits,dt)
        first['validation']['reference_ok'] = (first['motion_reference_check']['passed'] and all(
            item['validation']['reference_check']['passed'] and not item['models']['reference'].get('trace_issues')
            for item in reports))
    for name in names:
        model = first['models'][name]
        parts = [r['models'][name] for r in reports]
        model['clip_triangles'] = sum(p['triangles'] for p in parts)
        if name=='reference':
            model['trace_issues'] = sorted({x for p in parts for x in p.get('trace_issues',[])})
            continue
        model['failed_samples'] = [i+1 for i,p in enumerate(parts) if not p['passed']]
        motion = compare_motion(reference,series(name),limits,dt)
        model['motion'] = motion
        model['passed'] = not model['failed_samples'] and motion['passed']
        if 'validation' in first:
            secondary = model['motion_secondary'] = compare_motion(low,series(name+'_half'),limits,dt)
            if not first['validation']['reference_ok'] or not secondary['passed']:
                model.setdefault('rejected_by',[]).append('doppler_secondary')
                model['passed'] = False
        if not motion['passed']:
            model.setdefault('rejected_by',[]).append('doppler')
        if model['failed_samples']:
            model.setdefault('rejected_by',[]).append('frame')
    first['selected'] = min((k for k in names if k=='reference' or first['models'][k]['passed']),
                            key=lambda k:first['models'][k]['clip_triangles'])
    (out/'comparison.json').write_text(json.dumps(first,indent=2,allow_nan=False,
                                                  ensure_ascii=False),encoding='utf8')


def remote(root, host, gpu, cpu=False, compare=False, frequencies=None, fast_sweep=False,
           experiment=False):
    if not re.fullmatch(r'[a-zA-Z0-9_][a-zA-Z0-9_.@-]*', host):
        raise ValueError("Use an SSH host alias")
    job = 'blender-sionna-bridge/jobs/' + uuid.uuid4().hex
    flags = ['-oBatchMode=yes','-oConnectTimeout=35','-oServerAliveInterval=30','-oServerAliveCountMax=6']
    directory = os.environ.get('SIONNA_BRIDGE_SSH_DIR')
    msys = bool(os.name=='nt' and directory and (Path(directory)/'msys-2.0.dll').is_file())
    def local_path(path):
        # Git for Windows scp interprets a drive colon as a remote hostname.
        if msys and path.drive.endswith(':'):
            return '/'+path.drive[0].lower()+path.as_posix()[2:]
        return str(path)
    def execute(tool,*args,**options):
        exe = str(Path(directory)/(tool+('.exe' if os.name=='nt' else ''))) if directory else tool
        if tool=='scp' and directory:
            ssh = Path(directory)/('ssh.exe' if os.name=='nt' else 'ssh')
            args = ('-S',local_path(ssh),*args)
        return subprocess.run([exe,*args], check=True, timeout=3600, **options)
    script = Path(__file__).resolve()
    inputs = [root/'scene.xml', root/'job.json', root/'meshes']
    transfer = None
    publish = ''
    if not compare and json.loads((root/'job.json').read_text(encoding='utf8')).get(
            'stats',{}).get('geometry_cache') in ('miss', 'hit'):
        helper = script.with_name('mesh_transfer.py')
        key, size = runpy.run_path(str(helper))['fingerprint'](root)
        ident = job.rsplit('/',1)[1]
        # Only generated hex identifiers enter the remote command. The helper
        # runs from our local plugin, not a script found in a previous job.
        result = execute('ssh', *flags, host,
                         'cd blender-sionna-bridge && .venv/bin/python -I - '
                         f'lookup {ident} {key}', input=helper.read_bytes(), stdout=subprocess.PIPE)
        status = result.stdout.rstrip().split(b'\n')[-1].strip()
        if status not in (b'hit', b'miss'):
            raise RuntimeError('Unexpected Bridge geometry lookup response')
        if status == b'hit':
            inputs = [root/'job.json']
        else:
            inputs.append(helper)
            publish = f'.venv/bin/python -I jobs/{ident}/mesh_transfer.py publish {ident} {key} && '
        transfer = dict(remote_job=job, geometry_cache=status.decode('ascii'), geometry_sha256=key,
                        geometry_bytes=size, uploaded_geometry_bytes=0 if status==b'hit' else size)
    else:
        execute('ssh', *flags, host, 'mkdir -p ' + job)
    if experiment:
        inputs.extend((root/'plan.json',script.with_name('experiments.py'),
                       script.with_name('accuracy.py')))
    if compare:
        inputs = [script.with_name('accuracy.py'),script.with_name('terrain.py'),
                  script.with_name('channel_bounds.py'),root/'study.json']
        study = json.loads((root/'study.json').read_text(encoding='utf8'))
        if 'motion' in study:
            frames = _motion_inputs(root,study)[1:]
            parent = root/'frames'
            if (parent.is_symlink() or set(parent.iterdir())!=set(frames)
                    or any(f.is_symlink() or {p.name for p in f.iterdir()}!={'study.json',*levels(root)}
                           for f in frames)):
                raise ValueError('Use a fresh animation export')
            for f in frames:
                for name in levels(root):
                    if {p.name for p in (f/name).iterdir()}!={'job.json','scene.xml','meshes'}:
                        raise ValueError('Unexpected files in animation export')
            if any(p.is_symlink() for p in parent.rglob('*')):
                raise ValueError('Unexpected animation symlink')
            inputs.extend((script.with_name('motion.py'),parent))
        for name in levels(root):
            folder = root/name
            if folder.is_symlink() or {p.name for p in folder.iterdir()} != {'job.json', 'scene.xml', 'meshes'}:
                raise ValueError('Use a fresh comparison export')
            inputs.append(folder)
    inputs.extend((script.with_name('fast_rt.py'),script.with_name('panels.py')))
    execute('scp', *flags, '-r', local_path(script), *map(local_path,inputs), host+':'+job+'/')
    if transfer is not None:
        (root/'transfer.json').write_text(json.dumps(transfer,indent=2),encoding='utf8')
    print("Remote job", job, flush=True)
    rel = job.split('/', 1)[1]
    execute('ssh', *flags, host,
            'cd blender-sionna-bridge && ' + publish +
            'if test -d optix; then export LD_LIBRARY_PATH="$PWD/optix:$LD_LIBRARY_PATH"; fi && '
            f'CUDA_VISIBLE_DEVICES={gpu} .venv/bin/python {rel}/solver.py {rel}'
            + (' --experiment' if experiment else '')
            + (' --cpu' if cpu else '') + (' --compare' if compare else '')
            + (' --fast-sweep' if fast_sweep else '')
            + (' --frequencies-ghz '+' '.join(str(float(f)) for f in frequencies)
               if frequencies else ''))
    if experiment:
        execute('scp', *flags, '-r', host+':'+job+'/series', local_path(root))
        return
    if frequencies:
        execute('scp', *flags, '-r', host+':'+job+'/sweep', local_path(root))
        return
    if compare:
        execute('scp', *flags, '-r', host+':'+job+'/evaluation', local_path(root))
        return
    for name in ('cir.npz', 'result.json'):
        execute('scp', *flags, host+':'+job+'/'+name, local_path(root/name))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('--ssh')
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--compare', action='store_true')
    parser.add_argument('--experiment', action='store_true',
                        help='Run a Bridge receiver grid or parameter study from plan.json')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--frequencies-ghz', type=float, nargs='+',
                        help='Recompute the channel at each carrier in one process')
    parser.add_argument('--fast-sweep', action='store_true',
                        help='Use CUDA field kernel replay and reuse only enumerated plane geometry')
    args = parser.parse_args()
    os.environ['PYTHONIOENCODING'] = 'utf8'
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf8')
    root = args.directory.resolve()
    if args.experiment and (args.compare or args.frequencies_ghz or (root/'series').exists()):
        parser.error('An experiment needs a fresh stand-alone export')
    if args.compare and (root/'meshes').exists():
        parser.error('Use a fresh comparison export')
    if args.fast_sweep and (args.cpu or not args.frequencies_ghz or len(args.frequencies_ghz)<2):
        parser.error('--fast-sweep requires CUDA and at least two carriers')
    if args.frequencies_ghz:
        validate_sweep(root,args.frequencies_ghz,args.compare,args.fast_sweep)
    windows_cpu = (os.name=='nt' and not args.ssh and args.cpu and args.compare)
    if windows_cpu:
        # Scope the LLVM lifetime and thread policy to this standalone worker.
        # The parent still treats any abnormal process exit as a failed job.
        import ctypes
        import gc
        runtime = os.environ.get('DRJIT_LIBLLVM_PATH')
        if runtime and Path(runtime).is_absolute() and Path(runtime).is_file():
            llvm_library = ctypes.WinDLL(runtime)
        import drjit as dr
        dr.set_thread_count(1)
    if args.ssh:
        remote(root,args.ssh,args.gpu,args.cpu,args.compare,args.frequencies_ghz,args.fast_sweep,
               args.experiment)
    elif args.experiment:
        runpy.run_path(str(Path(__file__).with_name('experiments.py')))['run'](
            root,args.cpu,solve,MAX_GHZ)
    elif args.frequencies_ghz:
        sweep(root,args.frequencies_ghz,args.cpu,args.compare,args.fast_sweep)
    elif args.compare:
        # Blender launches this worker with isolated Python (-I).
        compare_study(root,args.cpu)
    else:
        solve(root, args.cpu)
    if args.compare and not args.frequencies_ghz:
        finalize(root)
    if windows_cpu:
        dr.sync_thread()
        gc.collect()
        dr.flush_malloc_cache()
        dr.flush_kernel_cache()
