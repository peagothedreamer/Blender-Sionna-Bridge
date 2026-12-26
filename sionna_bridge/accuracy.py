# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare coherent MIMO channels without aligning paths, delays or phases."""
import json
import hashlib
import math
import runpy
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

LEVELS = ('reference', 'planar', 'coarse')
TASKS = ('legacy', 'coverage', 'localization', 'coherent', 'doppler')


@lru_cache(maxsize=1)
def _bound_function():
    # The worker also runs from a standalone directory under python -I or SSH.
    return runpy.run_path(str(Path(__file__).with_name('channel_bounds.py')))['link_bounds']


def _link_paths(cir, j, i):
    keep = cir['valid'][j,i]
    return cir['a'][j,:,i,:,:][...,keep], cir['tau_s'][j,i,keep]


def model_fingerprint(folder, cfg):
    """Bind an export-time geometry decision to the radios, XML and PLY bytes."""
    key = hashlib.sha256(json.dumps(cfg,sort_keys=True,allow_nan=False).encode())
    for file in [folder/'scene.xml',*(folder/'meshes'/m['file'] for m in cfg['materials'])]:
        with file.open('rb') as f:
            while chunk := f.read(1048576):
                key.update(chunk)
    return key.hexdigest()


def features(cir, offsets):
    a, tau, valid = cir['a'], cir['tau_s'], cir['valid']
    if (a.ndim != 5 or tau.shape != a.shape[::2] or valid.shape != tau.shape
            or valid.dtype != np.bool_ or not np.iscomplexobj(a)
            or not np.isfinite(a).all() or not np.isfinite(tau[valid]).all()
            or (tau[valid] < 0).any()):
        raise ValueError('Invalid CIR dimensions, mask or values')
    tx, rx = cir['tx'].tolist(), cir['rx'].tolist()
    if (len(rx), len(tx)) != tau.shape[:2]:
        raise ValueError('Device count mismatch')
    for j, i in np.ndindex(tau.shape[:2]):
        keep = valid[j, i]
        delays = tau[j, i, keep].astype(np.float64)
        coeff = a[j, :, i, :, :][..., keep].astype(np.complex128)
        power = np.mean(np.abs(coeff)**2, axis=(0, 1))
        total = float(power.sum())
        if total == 0:
            yield (tx[i], rx[j]), None
            continue
        mean = np.dot(delays, power)/total
        rms = math.sqrt(np.dot((delays-mean)**2, power)/total)
        # a includes carrier phase. Only apply baseband frequency offsets here.
        response = coeff @ np.exp(-2j*np.pi*delays[:, None]*offsets)
        yield (tx[i], rx[j]), (10*math.log10(total), delays[power > 0].min()*1e9,
                               rms*1e9, response)


def compare(ref, trial, limits):
    task = limits.get('task','legacy')
    if task not in TASKS:
        raise ValueError('Unknown simplification task')
    coherent = task in ('legacy','coherent','doppler')
    if ref['a'].shape[:4] != trial['a'].shape[:4]:
        raise ValueError('Array layout mismatch')
    offsets = np.linspace(-.5, .5, limits['tones'])*limits['bandwidth_mhz']*1e6
    links = []
    active = 0
    for index, ((key, left), (other, right)) in enumerate(zip(
            features(ref, offsets), features(trial, offsets), strict=True)):
        if key != other:
            raise ValueError('TX/RX order mismatch')
        link = dict(tx=key[0], rx=key[1], reference_active=left is not None,
                    candidate_active=right is not None, failed=[])
        links.append(link)
        if task != 'legacy':
            j,i = divmod(index,len(ref['tx']))
            link['bounds'] = _bound_function()(*_link_paths(ref,j,i), *_link_paths(trial,j,i),
                                              limits['bandwidth_mhz']*1.e6,limits['tones'])
        active += int(left is not None)
        if left is None or right is None:
            if left is not right:
                link['failed'].append('coverage')
            continue
        energy = float(np.vdot(left[3], left[3]).real)
        delta = left[3] - right[3]
        link.update(gain_db=abs(left[0]-right[0]), first_ns=abs(left[1]-right[1]),
                    rms_ns=abs(left[2]-right[2]))
        if energy > 0:
            link['nmse'] = float(np.vdot(delta, delta).real)/energy
        elif coherent:
            link['failed'].append('zero_reference_energy')
        checks = [('gain_db', limits['gain_db'])]
        if task=='coverage' and 'coverage' in limits:
            threshold = limits['coverage']['gain_thresholds'][key[0]]
            if not math.isfinite(threshold):
                raise ValueError('Invalid map threshold')
            link.update(reference_covered=bool(left[0]>=threshold),candidate_covered=bool(right[0]>=threshold))
            if link['reference_covered'] != link['candidate_covered']:
                link['failed'].append('coverage_threshold')
        if task != 'coverage':
            checks += [('first_ns', limits['delay_ns']), ('rms_ns', limits['delay_ns'])]
        threshold = 10**(limits['nmse_db']/10)
        if coherent and energy > 0:
            checks.append(('nmse',threshold))
        for metric, limit in checks:
            if not math.isfinite(link[metric]) or link[metric] > limit:
                link['failed'].append(metric)
        if task in ('coherent','doppler'):
            upper = link['bounds']['nmse']
            if upper is None or not 0 <= upper <= threshold:
                link['failed'].append('band_nmse')
    return dict(links=links, active=active,
                passed=active > 0 and not any(row['failed'] for row in links))


def select(models, levels=LEVELS):
    # Reference wins ties. Never increase the triangle count.
    return min((k for k in levels if k == 'reference' or models[k]['passed']),
               key=lambda k: models[k]['triangles'])


def decision(model, control, secondary, geometry):
    reasons = []
    if not control['passed']:
        reasons.append('unstable_reference' if control['active'] else 'no_reference_coverage')
    if not geometry['passed']:
        reasons.append('geometry')
    if not model['passed']:
        reasons.append('primary')
    if not secondary['passed']:
        reasons.append('secondary')
    model.update(primary_passed=model['passed'],secondary=secondary,geometry=geometry,
                 rejected_by=reasons,passed=not reasons)


def guard_selection(models, levels):
    """A rejected reference remains the original geometry, never a verified channel."""
    for name in levels:
        model = models[name]
        checks = model['trace_checks']
        if len(checks)!=2:
            raise ValueError('Both sample budgets require trace checks')
        model['trace_issues'] = sorted({issue for c in checks for issue in c['issues']})
        if name!='reference':
            if models['reference']['trace_issues']:
                model['rejected_by'].append('reference_trace')
            if model['trace_issues']:
                model['rejected_by'].append('candidate_trace')
            model['passed'] = not model['rejected_by']


def _assignment(left,right,tolerance):
    """Maximum bipartite matching with a 3D bound at every interaction."""
    if not len(left) or not len(right):
        return {}
    if not len(left[0]):
        return {i:i for i in range(min(len(left),len(right)))}
    b = np.asarray(right,float)
    if not np.isfinite(b).all():
        return {}
    order = np.argsort(b[:,0,0])
    x = b[order,0,0]
    choices = []
    for points in left:
        first = points[0,0]
        lo,hi = np.searchsorted(x,first-tolerance), np.searchsorted(x,first+tolerance,'right')
        idx = order[lo:hi]
        distance = np.linalg.norm(b[idx]-points,axis=2).max(axis=1)
        candidates = np.flatnonzero(distance<=tolerance)
        choices.append(idx[candidates[np.argsort(distance[candidates],kind='stable')]])
    owners, assigned = {}, {}
    # Find augmenting paths iteratively, including coincident or ambiguous hits.
    for start in range(len(left)):
        queue, parent = [start], {}
        free = None
        for i in queue:
            for j in choices[i]:
                if j in parent:
                    continue
                parent[j] = i
                if j not in owners:
                    free = j
                    break
                queue.append(owners[j])
            if free is not None:
                break
        if free is None:
            continue
        i = parent[free]
        while i != start:
            old = assigned[i]
            assigned[i], owners[free] = free, i
            free, i = old, parent[old]
        assigned[start], owners[free] = free, start
    return assigned


def _match_group(left,right,tolerance):
    return len(left)==len(right) and len(_assignment(left,right,tolerance))==len(left)


def unmatched(left,right,tolerance):
    """Return valid-array indices unique to each side, without assuming path order."""
    def groups(codes):
        result = defaultdict(list)
        for k,code in enumerate(codes):
            result[tuple(code)].append(k)
        return result
    a,b = groups(left[0]),groups(right[0])
    missing,extra = [],[]
    for code in a.keys()|b.keys():
        i,j = a[code],b[code]
        matches = _assignment(left[1][i],right[1][j],tolerance)
        taken = set(matches.values())
        missing.extend(k for u,k in enumerate(i) if u not in matches)
        extra.extend(k for u,k in enumerate(j) if u not in taken)
    return sorted(missing),sorted(extra)


def _records(cir, with_material):
    valid, events, via = cir['valid'], cir['events'], cir['via']
    materials, names = cir['materials'], cir['batches'].tolist()
    if (valid.dtype!=np.bool_ or valid.ndim!=3 or events.shape[1:]!=valid.shape
            or events.ndim!=4 or via.shape!=(*events.shape,3) or materials.shape!=events.shape
            or len(set(names))!=len(names) or (len(cir['rx']),len(cir['tx']))!=valid.shape[:2]):
        raise ValueError('Incomplete path evidence')
    hit = (events!=0)&valid[None,...]
    if (not np.isfinite(via[hit]).all() or np.any(materials[hit]<0)
            or np.any(materials[hit]>=len(names))):
        raise ValueError('Invalid hit location or material')
    codes = events
    if with_material:
        codes = np.concatenate((events,np.where(hit,materials+1,0)),axis=0)
    coords = np.where(hit[...,None],via,0.).astype(float)
    records = {}
    for j,i in np.ndindex(valid.shape[:2]):
        key = (str(cir['tx'][i]),str(cir['rx'][j]))
        if key in records:
            raise ValueError('Duplicate device label')
        keep = valid[j,i]
        records[key] = codes[:,j,i].T[keep], coords[:,j,i].transpose(1,0,2)[keep]
    return records


def _oracle_records(oracle, depth):
    records = {}
    for row in oracle['links']:
        key = (row['tx'],row['rx'])
        if key in records:
            raise ValueError('Duplicate oracle link')
        lengths = np.array(list(map(len,row['paths'])),dtype=int)
        if np.any(lengths>depth):
            raise ValueError('Oracle path exceeds solver depth')
        hit = np.arange(depth)<lengths[:,None]
        points = np.zeros((*hit.shape,3))
        if hit.any():
            points[hit] = [p for path in row['paths'] for p in path]
        if not np.isfinite(points).all():
            raise ValueError('Invalid analytic reflection')
        records[key] = hit.astype(int),points
    return records


def _same_paths(left,right,tolerance):
    def ordered(codes,via):
        # Rounding only proposes a permutation. All acceptance checks use
        # unrounded coordinates. Ambiguous permutations use exact matching.
        keys = np.column_stack((codes,np.rint(via.reshape(len(via),-1)*10)))
        order = np.lexsort(keys.T[::-1])
        return codes[order],via[order]
    if left[0].shape!=right[0].shape:
        return False
    if not left[0].size:
        return True
    a,x = ordered(*left)
    b,y = ordered(*right)
    if not np.array_equal(a,b):
        return False
    gap = np.linalg.norm(x-y,axis=2)
    if (gap<=tolerance).all():
        return True
    groups = defaultdict(list)
    for k,code in enumerate(a):
        groups[tuple(code)].append(k)
    return all(_match_group(list(x[g]),list(y[g]),tolerance) for g in groups.values()
               if (gap[g]>tolerance).any())


def path_check(trial, *, reference=None, oracle=None, tolerance=.01,differences=False):
    """Compare all valid paths regardless of array order, without power pruning."""
    if (reference is None)==(oracle is None):
        raise ValueError('Expected one path reference')
    actual = _records(trial,reference is not None)
    if reference is not None:
        if not np.array_equal(trial['batches'],reference['batches']):
            raise ValueError('Radio material list changed')
        expected = _records(reference,True)
    else:
        expected = _oracle_records(oracle,trial['events'].shape[0])
    if expected.keys()!=actual.keys():
        raise ValueError('Missing output links')
    failed = []
    count = total = 0
    for link,(key,got) in enumerate(actual.items()):
        wanted = expected[key]
        n,m = len(wanted[0]),len(got[0])
        count += n
        total += m
        if not _same_paths(wanted,got,tolerance):
            row = dict(tx=key[0],rx=key[1],expected=n,observed=m)
            if differences:
                if reference is None:
                    raise ValueError('Physical path slots require a CIR reference')
                missing,extra = unmatched(wanted,got,tolerance)
                j,i = divmod(link,len(trial['tx']))
                rj = reference['rx'].tolist().index(key[1])
                ri = reference['tx'].tolist().index(key[0])
                row.update(reference_only=(np.flatnonzero(reference['valid'][rj,ri])[missing]+1).tolist(),
                           candidate_only=(np.flatnonzero(trial['valid'][j,i])[extra]+1).tolist())
            failed.append(row)
    return dict(passed=not failed,failed=failed,tolerance_m=tolerance,expected=count,observed=total)


def evaluate_panels(root, out, limits, validation, trial):
    """One native reference at each budget. Plane enumeration is sample-free."""
    configs = [json.loads((root/k/'job.json').read_text(encoding='utf8'))
               for k in ('reference','panels')]
    ref, alt = configs
    keys = ('frequency_hz','origin_m','metres_per_unit','nodes','tx_ant','rx_ant','solver')
    def media(c):
        return [(m['file'],m['itu'],m['thickness_m']) for m in c['materials']]
    if (ref['simplify'] or ref.get('ray_mode','native')!='native' or not alt['simplify']
            or any(not c['deterministic'] or not c.get('audit_paths') for c in configs)
            or ref.get('arrays')!=alt.get('arrays')
            or any(ref[k]!=alt[k] for k in keys) or media(ref)!=media(alt)
            or alt['angle_rad']!=0 or ref['solver']['samples_per_src']<2):
        raise ValueError('Invalid controlled panel comparison')
    n = ref['solver']['samples_per_src']
    validation.update(samples=[n,n//2])
    geo = validation['geometry']
    oracle = geo.pop('oracle',None)
    models = {}
    pairs = []
    for name,cfg in zip(('reference','panels'),configs):
        folder = root/name
        first = trial(folder,name)
        def report(prefix):
            return json.loads((out/f'{prefix}_result.json').read_text(encoding='utf8'))
        meta = [report(name)]
        exact = meta[0]['engine']['used']=='planes'
        if exact:
            # No second independent sampling experiment is possible here.
            second = first
        else:
            second = trial(folder,name+'_half',n//2)
            meta.append(report(name+'_half'))
        pairs.append((first,second))
        model = models[name] = dict(triangles=cfg['stats']['output_triangles'],
            mesh_bytes=cfg['stats']['mesh_bytes'],angle_rad=cfg['angle_rad'],
            engine=meta[0]['engine'],candidates=[m['candidates'] for m in meta],
            calls=len(meta),trace_issues=[])
        if any(c['saturated'] for c in model['candidates']):
            model['trace_issues'].append('capacity')
        if oracle is not None:
            checks = [path_check(z,oracle=oracle) for z in (first,second)[:len(meta)]]
            model['oracle_checks'] = checks
            if not all(check['passed'] for check in checks):
                model['trace_issues'].append('geometry_oracle')
        elif exact:
            model['trace_issues'].append('unverified_planes')
    (a,b),(x,y) = pairs
    control = compare(a,b,limits)
    stable = path_check(b,reference=a)
    full, test = models['reference'], models['panels']
    validation.update(reference_check=control,reference_paths=stable,
                      reference_ok=control['passed'] and stable['passed'] and not full['trace_issues'])
    test.update(compare(a,x,limits))
    decision(test,control,compare(b,y,limits),geo['gates']['panels'])
    test['path_checks'] = [path_check(x,reference=a),path_check(y,reference=b)]
    if not stable['passed'] or full['trace_issues']:
        test['rejected_by'].append('reference_trace')
    if test['trace_issues'] or not all(c['passed'] for c in test['path_checks']):
        test['rejected_by'].append('candidate_trace')
    if test['triangles']>full['triangles']:
        test['rejected_by'].append('triangle_count')
    test['passed'] = not test['rejected_by']
    selected = select(models,('reference','panels'))
    if test['passed'] and test['engine']['used']=='planes':
        selected = 'panels'  # allow an unchanged mesh with verified plane search
    return dict(selected=selected,models=models,limits=limits,deterministic=True,validation=validation)


def evaluate(root, solve, cpu, *, output=None, timer=None):
    import time
    start = time.perf_counter()
    root = Path(root)
    limits = json.loads((root/'study.json').read_text(encoding='utf8'))
    limits.pop('motion',None)  # The worker selects one model across the complete clip.
    validation = limits.pop('validation',None)
    levels = ('reference','guarded','repaired') if validation and validation['mode']=='terrain' else LEVELS
    adaptive = limits.pop('adaptive',None)
    if adaptive is not None:
        if validation and validation['mode'] != 'angle':
            raise ValueError('Adaptive candidates require an angle comparison')
        levels = ('reference','adaptive') if adaptive['require_zero'] else (*LEVELS,'adaptive')
        if 'fingerprints' in adaptive:
            for name in ('reference','adaptive'):
                folder = root/name
                cfg = json.loads((folder/'job.json').read_text(encoding='utf8'))
                if model_fingerprint(folder,cfg)!=adaptive['fingerprints'][name]:
                    raise ValueError('Scene changed after geometry checks. Export a new study.')
                if adaptive['certified'] and (cfg['solver']['max_depth']>1 or any(
                        cfg['solver'].get(k) for k in ('refraction','diffuse_reflection','diffraction'))):
                    raise ValueError('Geometry bound does not cover these interactions')
    mirrors = None
    if validation and validation['mode']=='terrain' and 'trace_guard' in validation['geometry']:
        mirrors = validation['geometry'].pop('trace_guard')
        if (not isinstance(mirrors,dict) or set(mirrors)!=set(levels)
                or not all(isinstance(rows,list) and rows for rows in mirrors.values())):
            raise ValueError('Missing model reflection evidence')
    if not (0 <= limits['gain_db'] and 0 <= limits['delay_ns'] and
            -100 <= limits['nmse_db'] <= 0 and 0 < limits['bandwidth_mhz'] <= 1000
            and limits['tones'] == 65):
        raise ValueError('Invalid comparison limits')
    models = {}
    out = root/'evaluation' if output is None else Path(output)
    out.mkdir(exist_ok=True)

    def trial(folder,prefix,samples=None):
        if mirrors is not None:
            solve(folder,cpu,samples=samples,mirrors=mirrors[folder.name])
        elif samples is None:
            solve(folder,cpu)
        else:
            solve(folder,cpu,samples=samples)
        for filename in ('cir.npz','result.json'):
            source = folder if output is None else out
            (source/filename).replace(out/f'{prefix}_{filename}')
        with np.load(out/f'{prefix}_cir.npz',allow_pickle=False) as z:
            return dict(z)

    if validation and validation['mode']=='panels':
        result = evaluate_panels(root,out,limits,validation,trial)
        if validation.get('choose_by_time') and result['models']['panels']['passed']:
            if timer is None:
                raise ValueError('Paired timing requested but not available')
            timing = validation['timing'] = timer()
            result['selected'] = timing['preferred']
        validation['evaluation_s'] = time.perf_counter()-start
        (out/'comparison.json').write_text(json.dumps(result,indent=2,allow_nan=False,
                                                       ensure_ascii=False),encoding='utf8')
        return

    for name in levels:
        folder = root/name
        cfg = json.loads((folder/'job.json').read_text(encoding='utf8'))
        settings = {key:cfg[key] for key in ('frequency_hz', 'origin_m', 'metres_per_unit',
                                             'nodes', 'tx_ant', 'rx_ant', 'solver')}
        settings.update(ray_mode=cfg.get('ray_mode','native'),terrain_first=cfg.get('terrain_first',False))
        settings.update(arrays=cfg.get('arrays'))
        if settings['terrain_first'] and (mirrors is None or not cfg.get('audit_paths')):
            raise ValueError('Terrain candidate enumeration requires independent verification')
        if name == 'reference':
            if cfg['simplify']:
                raise ValueError('Reference must use full geometry')
            common = settings
        if settings != common or cfg.get('deterministic') is not True:
            raise ValueError('Comparison requires identical radios and deterministic tracing')
        cir = trial(folder,name)
        model = models[name] = dict(triangles=cfg['stats']['output_triangles'],
                                    mesh_bytes=cfg['stats']['mesh_bytes'], angle_rad=cfg['angle_rad'])
        if validation:
            count = cfg['solver']['samples_per_src']
            if count<2:
                raise ValueError('Two distinct sample counts required')
            secondary = trial(folder,name+'_half',count//2)
            if mirrors is not None:
                model['trace_checks'] = [
                    json.loads((out/f'{name}{suffix}_result.json').read_text(encoding='utf8'))['trace_check']
                    for suffix in ('','_half')]
                if settings['terrain_first']:
                    # Check higher orders and materials too. Equal path power
                    # does not justify an unmatched path or a missing bounce.
                    checks = ([path_check(secondary,reference=cir)] if name=='reference' else
                              [path_check(cir,reference=reference),path_check(secondary,reference=low)])
                    model['path_checks'] = checks
                    for i,check in enumerate(checks):
                        if not check['passed']:
                            model['trace_checks'][i]['issues'].append('path_mismatch')
        if cfg.get('ray_mode','native')!='native' or cfg.get('audit_paths'):
            if cfg.get('ray_mode','native') not in ('sparse','native'):
                raise ValueError('Plane enumeration requires a panel comparison')
            reports = [json.loads((out/f'{name}{suffix}_result.json').read_text(encoding='utf8'))
                       for suffix in (('','_half') if validation else ('',))]
            model['candidates'] = [r['candidates'] for r in reports]
            if mirrors is None:
                full = any(c['saturated'] for c in model['candidates'])
                model['trace_issues'] = ['capacity'] if full else []
        if name == 'reference':
            reference = cir
            if validation:
                low = secondary
                control = compare(reference,low,limits)
                validation.update(samples=[count,count//2],reference_check=control)
        else:
            model.update(compare(reference, cir, limits))
            if validation:
                decision(model,control,compare(low,secondary,limits),validation['geometry']['gates'][name])
            if name=='adaptive':
                model['geometry_bound'] = adaptive
                if adaptive['certified']:
                    for row in model['links']:
                        # Equality of ideal paths implies equality of all defined metrics.
                        value = 0. if row['reference_active'] and row['candidate_active'] else None
                        row['geometry_bound'] = dict(peak_abs=0., gain_db=value,first_ns=value,rms_ns=value)
                if adaptive['require_zero'] and not adaptive['certified']:
                    model.setdefault('rejected_by',[]).append('uncertified')
                    model['passed'] = False
    if mirrors is not None:
        guard_selection(models,levels)
    elif 'candidates' in models['reference']:
        for name in levels[1:]:
            candidate = models[name]
            if models['reference']['trace_issues'] or candidate['trace_issues']:
                candidate.setdefault('rejected_by',[]).append('capacity')
                candidate['passed'] = False
    result = dict(selected=select(models,levels), models=models, limits=limits, deterministic=True)
    if validation:
        validation['evaluation_s'] = time.perf_counter()-start
        result['validation'] = validation
    (out/'comparison.json').write_text(json.dumps(result, indent=2, allow_nan=False,
                                                   ensure_ascii=False), encoding='utf8')
