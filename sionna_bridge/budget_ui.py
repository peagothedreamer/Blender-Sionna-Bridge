# SPDX-License-Identifier: GPL-3.0-or-later
"""Display the last completed task comparison without loading any CIR arrays."""
import json
import math
from functools import lru_cache
from pathlib import Path

if __package__:
    from .bands import MODELS
else:
    from bands import MODELS


_TASKS = dict(coverage='覆盖图', localization='定位', coherent='复信道', doppler='微多普勒')
_REASONS = dict(coverage='覆盖状态变化', coverage_threshold='跨越覆盖阈值',gain_db='增益超限', first_ns='首径超限',
                rms_ns='时延扩展超限', nmse='NMSE 超限', band_nmse='频带界超限或缺失',
                zero_reference_energy='参考频响能量为零', geometry='几何检查失败',
                unstable_reference='参考结果不稳定', no_reference_coverage='参考无覆盖',
                reference_trace='参考路径异常', candidate_trace='候选路径异常',
                capacity='路径容量已满', triangle_count='三角形增加', uncertified='无几何保证',
                primary='主采样未通过', secondary='半采样未通过', frame='逐帧检查失败',
                doppler='整段频谱未通过', doppler_secondary='整段双档核验失败',
                peak_shift_hz='谱峰偏移超限',
                insufficient_reference_energy='参考动态能量不足',
                insufficient_trial_energy='候选动态能量不足')


def _number(value):
    return f'{value:.4g}' if value is not None and math.isfinite(value) else '—'


def _db(value):
    if value is None or value < 0 or not math.isfinite(value):
        return '不可用'
    return '−∞ dB' if value == 0 else f'{10 * math.log10(value):.5g} dB'


def _failure(model):
    """Find the first useful explanation once, not on every panel redraw."""
    if model.get('active') == 0:
        return '参考无覆盖'
    for code in model.get('rejected_by', []):
        if code in _REASONS and code not in ('primary', 'secondary', 'frame', 'doppler'):
            return _REASONS[code]
    for title, check in [('', model), ('半采样', model.get('secondary', {})),
                         ('频谱', model.get('motion', {})),
                         ('半采样频谱', model.get('motion_secondary', {}))]:
        for i, link in enumerate(check.get('links', []), 1):
            if link.get('failed'):
                reason = _REASONS.get(link['failed'][0], '未通过')
                return f'{title}链路 {i} · {reason}'
    if model.get('failed_samples'):
        return f"第 {model['failed_samples'][0]} 个采样时刻未通过"
    if model.get('motion', {}).get('active') == 0:
        return '无动态参考'
    return next((_REASONS[k] for k in model.get('rejected_by', []) if k in _REASONS),
                '未通过，详见 comparison.json')


@lru_cache(maxsize=2)
def _read(path, modified_ns, size):
    report = json.loads(path.read_text(encoding='utf8'))
    if report.get('limits', {}).get('task') not in _TASKS:
        return None
    for name, model in report['models'].items():
        if name != 'reference' and not model['passed']:
            model['_failure'] = _failure(model)
        guard = model.get('geometry_bound')
        if guard:
            rows = guard.pop('objects', [])
            changed = sum(row['selected'] < row['original'] for row in rows)
            guard['_counts'] = changed, len(rows) - changed
            guard['_links'] = len(model.get('links', []))
    return report


def _geometry(box, guard):
    changed, kept = guard['_counts']
    box.label(text='逐物体候选 · 简化前检查')
    box.label(text=f'简化 {changed} 个 · 保留 {kept} 个')
    if (guard.get('certified') and guard.get('path_set_unchanged')
            and guard.get('scope') == 'opaque_los_single_specular'):
        box.label(text=f"理想几何路径不变 · {guard['_links']} 条链路")
        box.label(text='几何导致的复信道误差为零')
        box.label(text='固定站点与材质 · 不透明表面')
        box.label(text='仅直达与一次镜面反射')
        box.label(text='不含求解器漏径与数值误差')
    else:
        box.label(text='当前传播设置无事前零误差保证', icon='INFO')


def _channel(box, row, limits, title):
    box.label(text=title)
    covered = row['reference_active'] and row['candidate_active']
    if not covered:
        box.label(text=('覆盖状态改变' if row['reference_active'] != row['candidate_active']
                        else '双方均无覆盖'))
    else:
        box.label(text=f"增益差 {_number(row.get('gain_db'))} dB")
        box.label(text=f"首径差 {_number(row.get('first_ns'))} ns")
        if limits.get('task')=='localization' and row.get('first_ns') is not None:
            box.label(text=f"单程首径距离差 {_number(row['first_ns']*.299792458)} m")
        box.label(text=f"RMS 时延差 {_number(row.get('rms_ns'))} ns")
        box.label(text=f"{limits['tones']} 点 NMSE {_db(row.get('nmse'))}")
    bounds = row.get('bounds', {})
    box.label(text=f"连续带宽 {_number(limits['bandwidth_mhz'])} MHz")
    nmse = bounds.get('nmse')
    peak = bounds.get('peak_abs')
    if covered or nmse == 0:
        box.label(text='积分 NMSE 上界不可用' if nmse is None else f'积分 NMSE 上界 {_db(nmse)}')
    box.label(text='峰值上界不可用' if peak is None else f'‖ΔH‖F 峰值上界 {_number(peak)}')
    for code in row.get('failed', []):
        box.label(text=_REASONS.get(code, '链路未通过'), icon='ERROR')


def _motion(box, report, index, title):
    status = '通过' if report['passed'] else '未通过'
    box.label(text=f"{title} · {status}")
    if not report['active']:
        box.label(text='无动态参考，无法核验', icon='ERROR')
        return
    box.label(text=f"动态参考 {report['active']} 条")
    row = report['links'][index]
    if row.get('status') == 'static_identical':
        box.label(text='本链路静态且一致')
        return
    box.label(text=f"频谱 NMSE {_db(row.get('nmse'))}")
    box.label(text=f"谱峰偏移 {_number(row.get('peak_shift_hz'))} Hz")
    box.label(text=f"最大谱幅差 {_number(row.get('peak_abs_error'))}")
    box.label(text=f"各频格幅差上界 {_number(row.get('peak_abs_bound'))}")
    for code in row.get('failed', []):
        box.label(text=_REASONS.get(code, '频谱未通过'), icon='ERROR')


def _details(box, s, report, candidates):
    limits = report['limits']
    task = limits['task']
    motion = task == 'doppler'
    box.label(text=f"要求覆盖一致 · 增益差 ≤ {_number(limits['gain_db'])} dB")
    if 'coverage' in limits:
        metric = limits['coverage']
        unit = 'dBm' if metric['metric']=='rx_dbm' else 'dB'
        box.label(text=f"覆盖阈值 {_number(metric['threshold'])} {unit}")
    if task != 'coverage':
        box.label(text=f"首径与 RMS 差 ≤ {_number(limits['delay_ns'])} ns")
    if task in ('coherent', 'doppler'):
        box.label(text=f"NMSE 限值 {_number(limits['nmse_db'])} dB")
    if motion:
        box.label(text=f"谱峰偏移 ≤ {_number(limits['doppler_hz'])} Hz")

    for i, (name, model) in enumerate(candidates.items(), 1):
        status = '通过' if model['passed'] else '未通过'
        box.label(text=f'{i}  {MODELS[name]} · {status}')
        if '_failure' in model:
            box.label(text=model['_failure'], icon='ERROR')
        if model.get('geometry_bound'):
            _geometry(box.column(align=True), model['geometry_bound'])
    if not candidates:
        return
    pick = getattr(s, 'budget_model', 0)
    if len(candidates) > 1 and hasattr(s, 'budget_model'):
        box.prop(s, 'budget_model', text=f'候选 (0 自动，1–{len(candidates)})')
        if not 0 <= pick <= len(candidates):
            box.label(text='请选择有效候选序号', icon='INFO')
            return
    if len(candidates) > 1 and 1 <= pick <= len(candidates):
        name = list(candidates)[pick - 1]
    elif report['selected'] in candidates:
        name = report['selected']
    else:
        key = 'clip_triangles' if motion else 'triangles'
        name = min(candidates, key=lambda k: candidates[k][key])
    model = candidates[name]
    links = model['links']
    box.label(text=f"查看{MODELS[name]}与原模型之差")
    if not links:
        return
    if hasattr(s, 'budget_link'):
        box.prop(s, 'budget_link', text=f'链路 (1–{len(links)})')
    i = getattr(s, 'budget_link', 1) - 1
    if not 0 <= i < len(links):
        box.label(text='请选择有效链路序号', icon='INFO')
        return
    row = links[i]
    box.label(text=f"{row['tx']} → {row['rx']}")
    box.label(text='以下误差仅针对已求得的路径')
    prefix = '首帧 · ' if motion else ''
    _channel(box.column(align=True), row, limits, prefix + '主采样 CIR')
    if 'secondary' in model:
        _channel(box.column(align=True), model['secondary']['links'][i], limits,
                 prefix + '半采样 CIR')
    if not motion:
        return
    data = model['motion']
    failures = model.get('failed_samples', [])
    box.label(text=f"整段 {data['frames']} 次采样 · {len(failures)} 次未通过")
    if failures:
        box.label(text=f'首次失败在第 {failures[0]} 个采样时刻')
    box.label(text=f"频格间隔 {_number(data['resolution_hz'])} Hz")
    if limits['doppler_hz'] < data['resolution_hz']:
        box.label(text='容限小于间隔，仅检查同频格', icon='INFO')
    box.label(text=f"频移绝对值须低于 {_number(data['nyquist_hz'])} Hz")
    box.label(text='超出范围可能混叠', icon='INFO')
    _motion(box.column(align=True), data, i, '整段主采样频谱')
    if 'motion_secondary' in model:
        _motion(box.column(align=True), model['motion_secondary'], i, '整段半采样频谱')
    control = report.get('motion_reference_check') or report.get('validation', {}).get(
        'motion_reference_check')
    if control:
        _motion(box.column(align=True), control, i, '参考双档频谱')


def draw(layout, s, root):
    """Render one completed single-carrier or sweep comparison, if available."""
    root = Path(root)
    if (root / 'sweep').is_dir():
        root = root / 'sweep' / f'{s.preview_band - 1:04d}'
    path = root / 'comparison.json'
    try:
        stat = path.stat()
        report = _read(path, stat.st_mtime_ns, stat.st_size)
        if not report:
            return
        task = report['limits']['task']
        selected, models = report['selected'], report['models']
        candidates = {k: v for k, v in models.items() if k != 'reference'}
        key = 'clip_triangles' if task == 'doppler' else 'triangles'
        before, after = models['reference'][key], models[selected][key]
        box = layout.box()
        box.prop(s, 'budget_expanded', text=f'{_TASKS[task]} · {MODELS[selected]}',
                 icon='TRIA_DOWN' if s.budget_expanded else 'TRIA_RIGHT', emboss=False)
        if task == 'doppler':
            box.label(text='整段三角形合计')
        label = '' if task == 'doppler' else '三角形 '
        box.label(text=f'{label}{before:,} → {after:,}')
        if after < before:
            box.label(text=f'减少 {before - after:,} 个面片 ({1 - after / before:.1%})')
        elif selected == 'reference':
            passed = any(m['passed'] for m in candidates.values())
            box.label(text='通过的候选未减少面片' if passed else '候选未通过，保留原模型',
                      icon='INFO' if passed else 'ERROR')
        if any(m.get('motion', {}).get('active') == 0 for m in candidates.values()):
            box.label(text='无动态参考，微多普勒未核验', icon='ERROR')
        if not report.get('validation', {}).get('reference_ok', True):
            box.label(text='参考双档核验失败', icon='ERROR')
        if s.budget_expanded:
            _details(box, s, report, candidates)
    except FileNotFoundError:
        return
    except (OSError, ValueError, KeyError, IndexError, AttributeError, TypeError):
        layout.label(text='无法读取对照结果，检查 comparison.json', icon='ERROR')
