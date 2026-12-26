# SPDX-License-Identifier: GPL-3.0-or-later
"""Validate a list of carriers and read the results of a completed worker."""
import json
import math
import re


MODELS = {'reference':'原模型','planar':'近共面','coarse':'较强简化','guarded':'保护地形',
          'repaired':'反射修复','panels':'规则平面','input':'输入模型','adaptive':'逐物体简化'}


def carriers(first,additional):
    fields = [v for v in re.split(r'[\s,，、]+',additional) if v]
    if not fields:
        raise ValueError('请至少追加一个载频，单位 GHz')
    try:
        values = [float(first),*map(float,fields)]
    except ValueError as exc:
        raise ValueError('请用逗号或空格分隔载频数值') from exc
    if not all(math.isfinite(f) and 1<=f<=100 for f in values):
        raise ValueError('每个载频必须在 1 至 100 GHz 之间')
    return values


def _read(path):
    return json.loads(path.read_text(encoding='utf8'))


def _paths(root,manifest,i):
    entry = manifest['bands'][i]
    name = entry['selected']
    if (name not in MODELS or (name!='input')!=manifest['compare']
            or entry['folder']!=f'{i:04d}'):
        raise ValueError('扫频结果目录与清单不符')
    folder = root/'sweep'/entry['folder']
    prefix = '' if name=='input' else name+'_'
    if entry['report']!=prefix+'result.json' or entry['cir']!=prefix+'cir.npz':
        raise ValueError('扫频结果文件与清单不符')
    if not (folder/entry['report']).is_file() or not (folder/entry['cir']).is_file():
        raise ValueError('扫频结果缺失')
    return folder,entry


def summary(root):
    manifest = _read(root/'sweep'/'manifest.json')
    labels = []
    original = failed = fallback = 0
    for i in range(len(manifest['bands'])):
        folder,entry = _paths(root,manifest,i)
        selected = entry['selected']
        engine = entry['engine']
        bad = bool(entry.get('saturated'))
        switched = any(engine.get(k) for k in ('fallback','sparse_fallback','field_fallback'))
        if manifest['compare']:
            comparison = _read(folder/'comparison.json')
            if comparison['selected']!=selected:
                raise ValueError('逐频选择与清单不符')
            model = comparison['models'][selected]
            v = comparison.get('validation',{})
            original += selected=='reference'
            bad |= (bool(model.get('trace_issues')) or not v.get('reference_ok',True)
                    or not v.get('reference_check',{}).get('passed',True)
                    or (selected!='reference' and not model['passed']))
        failed += bad
        fallback += switched
        label = f"{entry['frequency_hz']*1e-9:.7g} GHz · {MODELS[selected]}"
        labels.append(label+(' · 未通过核验' if bad else ' · 已回退' if switched else ''))
    if not labels:
        raise ValueError('扫频没有输出')
    status = f"扫频完成 · {len(labels)} 个载频"
    detail = f"保留原模型 {original} 个" if manifest['compare'] else '单模型 · 未对照'
    if failed:
        status += f' · {failed} 个未通过核验'
    if fallback:
        detail += f' · {fallback} 个引擎回退'
    return status,detail,'|'.join(labels)


def preview(root,number):
    manifest = _read(root/'sweep'/'manifest.json')
    if not 1<=number<=len(manifest['bands']):
        raise ValueError('请选择清单内的载频序号')
    folder,entry = _paths(root,manifest,number-1)
    source = root/entry['selected'] if manifest['compare'] else root
    cfg = _read(source/'job.json')
    data = _read(folder/entry['report'])
    if data['frequency_hz']!=entry['frequency_hz']:
        raise ValueError('预览载频与清单不符')
    cfg['frequency_hz'] = data['frequency_hz']
    return cfg,data
