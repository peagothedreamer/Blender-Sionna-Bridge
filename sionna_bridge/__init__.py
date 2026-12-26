# SPDX-License-Identifier: GPL-3.0-or-later
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty
from . import bands, exporter, solver, lab_ui, stations, link_preview, scene_tools, budget_ui, mesh_cache

# Older benchmark drivers call bridge.demo.node() when preparing their own geometry.
demo = scene_tools

TYPES = [(key, key.replace('_', ' ').title(), '') for key in exporter.MATERIALS]
_jobs = []


class RadioSettings(bpy.types.PropertyGroup):
    directory: StringProperty(name="输出目录", subtype='DIR_PATH', default="//radio_runs/",
                              options={'ANIMATABLE'}|lab_ui.RELATIVE_PATH)
    fallback: EnumProperty(name="默认材质", items=TYPES)
    thickness: FloatProperty(name="默认厚度 (m)", default=.1, min=.0001, precision=4)
    strict: BoolProperty(name="拒绝未映射材质")
    zijingang: BoolProperty(name="紫金港材质映射", default=False,
        description="仅用于紫金港 Atlas。自动材质按场景名称映射，水面按湿地近似，排除树冠、人车等。手工指定优先")
    use_geometry_cache: BoolProperty(name="复用已导出网格", default=True,
        description="普通完整网格与批量任务复用经过校验的场景，移动站点仍重新追踪。SSH 命中时跳过网格上传")
    simplify: BoolProperty(name="合并近共面三角形", default=False,
                           description="实验性简化，保留材质边界。精度对照时请关闭")
    panel_merge: BoolProperty(name="仅合并严格共面的规则网格", default=False,
        description="按世界坐标核实共面、孔洞和材质，使用完整网格双档参考及所有有效路径筛选")
    time_gate: BoolProperty(name="按实测耗时择优",default=False,
        description="精度通过后，各预热两次、交替测速八次。候选需中位数更快且赢得多数对照。会增加筛选时间和显存占用")
    ray_mode: EnumProperty(name="射线追踪", default='native',items=[
        ('native','原生','保持原生求解，误差对照时使用确定性模式'),
        ('sparse','稀疏候选','确定性 SBR，保持原采样、哈希与容量，压缩哈希筛选后的候选'),
        ('planes','平面枚举','适用于少量严格平整的反射面。仍用 Sionna 求交与算场，不适用时回退稀疏候选')])
    recenter: BoolProperty(name="以首个 TX 为原点", description="适合远离原点的场景，可能改变浮点误差")
    compare: BoolProperty(name="按信道误差筛选简化模型", description="仿真时对照原始、近共面和较强简化。只导出 XML 不做筛选")
    simplify_task: EnumProperty(name="简化任务",default='legacy',items=[
        ('legacy','原有对照 · 65 点','保留原有筛选规则，逐链路检查增益、首径、RMS 时延和 65 点复信道'),
        ('coverage','覆盖图 · 功率','保护当前所有收发点的有无信号状态和非相干增益'),
        ('localization','定位 · 到达时延','约束增益、首径与 RMS 时延，不能直接保证定位坐标误差'),
        ('coherent','复信道 · 全带宽','同时检查功率、时延、65 点和两份 CIR 在整个频带上的积分 NMSE 上界'),
        ('doppler','微多普勒 · 动画','从当前帧开始采样，逐帧检查复信道，并对整段动态频谱和峰值偏移择优')])
    require_zero: BoolProperty(name="仅允许几何零误差简化",
        description="只改变可排除直射和一次镜反影响的物体。仅限不透明场景、最大深度 0 或 1，仍对照实际求解结果")
    motion_count: IntProperty(name="时间采样点数",default=16,min=4,max=256)
    motion_rate: IntProperty(name="每帧采样次数",default=1,min=1,max=1024,
        description="包含子帧，须有可插值的动画。提高采样率能扩大无混叠频率范围")
    doppler_tol: FloatProperty(name="谱峰偏移上限 (Hz)",default=2.,min=0.,precision=2)
    budget_expanded: BoolProperty(name="简化误差详情",default=True,options={'SKIP_SAVE'})
    budget_link: IntProperty(name="链路序号",default=1,min=1,options={'SKIP_SAVE'})
    budget_model: IntProperty(name="查看候选",default=0,min=0,options={'SKIP_SAVE'},
        description="0 自动查看已采用或面数最少的候选。序号从 1 开始")
    verify: BoolProperty(name="双档采样验证", description="同时检查净空、直达路径和完整模型的采样稳定性，共求解六次")
    trace_guard: BoolProperty(name="核验候选容量与一次反射", default=False,
        description="限单一地形、深度至少 1、关闭折射、Sionna RT 2.1.0。容量触顶或一次反射不匹配时拒绝简化")
    terrain_first: BoolProperty(name="逐三角形求一次反射候选",default=False,
        description="单一高度场，深度至少 2。一次反射按镜像法枚举，高阶保持 SBR，逐径核验后选择")
    terrain: bpy.props.PointerProperty(name="保护地形",type=bpy.types.Object,
        poll=lambda self,obj: obj.type=='MESH' and obj.srt_role=='GEOMETRY',
        description="可选。选择一个单材质、朝上的规则 XY 高度场，保留其余物体，检查并修复一次反射")
    clearance_tol: FloatProperty(name="净空偏差上限 (m)",default=.05,min=0,precision=3)
    height_tol: FloatProperty(name="地形垂直误差上限 (m)",default=.5,min=0,precision=3)
    gain_tol: FloatProperty(name="增益误差 (dB)", default=.5, min=0)
    delay_tol: FloatProperty(name="首径及 RMS 误差 (ns)", default=5., min=0)
    nmse_tol: FloatProperty(name="NMSE 上限 (dB)", default=-20., min=-100., max=0)
    bandwidth: FloatProperty(name="评估带宽 (MHz)", default=100., min=.01, max=1000)
    ghz: FloatProperty(name="载频 (GHz)", default=3.5, min=1, max=100, precision=4)
    multi_band: BoolProperty(name="多载频扫频",default=False,
        description="仿真时按列表逐频重算信道。只导出 XML 和对照输入时使用主载频")
    additional_ghz: StringProperty(name="追加载频 (GHz)",default="7, 14, 28",
        description="先计算上方主载频，再按输入顺序扫频。可用空格或逗号分隔，可重复")
    fast_sweep: BoolProperty(name="快速扫频（CUDA）",default=False,
        description="静态镜面场景重放电场计算。仅平面枚举复用路径，完整对照仍逐频独立求解")
    sweep_labels: StringProperty(options={'HIDDEN'})
    preview_band: IntProperty(name="预览序号",default=1,min=1,update=link_preview.changed)
    tx_ant: IntProperty(name="TX 阵元数", min=1, max=64, default=1)
    rx_ant: IntProperty(name="RX 阵元数", min=1, max=64, default=1)
    depth: IntProperty(name="最大深度", min=0, max=12, default=2)
    samples: IntProperty(name="每源采样", min=1, default=50000)
    cap: IntProperty(name="每源路径上限", min=1, default=10000)
    seed: IntProperty(name="随机种子", min=0, default=42)
    refraction: BoolProperty(name="折射")
    backend: EnumProperty(name="仿真", default='LOCAL', items=[('LOCAL', '本机 Python', ''), ('SSH', 'SSH 远端', '')])
    python: StringProperty(name="Python", subtype='FILE_PATH', options={'SKIP_SAVE'}, description="留空自动查找系统 Python")
    host: StringProperty(name="SSH 别名", default=os.environ.get('SIONNA_SSH_HOST', ''), options={'SKIP_SAVE'})
    ssh_client: StringProperty(name="SSH 客户端",subtype='FILE_PATH',options={'SKIP_SAVE'},
        description="可选。指定受信任的 ssh 可执行文件，同时使用同目录的 scp。留空使用系统默认路径")
    cpu: BoolProperty(name="使用 LLVM CPU")
    llvm_library: StringProperty(name="LLVM-C.dll",subtype='FILE_PATH',options={'SKIP_SAVE'},
        description="可选。指定受信任的本机 LLVM 运行库，仅供当前求解子进程加载。留空沿用环境配置")
    gpu: IntProperty(name="GPU 编号", min=0, default=0)
    last: StringProperty(name='最近任务', subtype='DIR_PATH', options={'SKIP_SAVE'})
    status: StringProperty(default='', options={'SKIP_SAVE'})
    detail: StringProperty(default='', options={'SKIP_SAVE'})


def sweep_options(s):
    if not s.multi_band:
        return []
    if s.fast_sweep and (s.cpu or s.ray_mode=='native' or s.refraction or s.depth<1):
        raise ValueError('快速扫频需要 CUDA、稀疏候选或平面枚举、深度至少 1，并关闭折射')
    return bands.carriers(s.ghz,s.additional_ghz)


def launch(s, root):
    if s.backend == 'SSH':
        if not s.host.strip():
            raise ValueError("请填写 SSH 主机别名")
        exe = Path(sys.prefix)/'bin'/('python.exe' if os.name == 'nt' else 'python3')
        python = str(exe) if exe.is_file() else shutil.which('python3')
    else:
        python = bpy.path.abspath(s.python) if s.python else shutil.which('python') or shutil.which('python3')
    if not python:
        raise ValueError("请选择已安装 Sionna RT 的 Python")
    cmd = [python, '-I', '-u', str(Path(__file__).with_name('solver.py')), str(root)]
    compare = (root/'study.json').is_file()
    if compare:
        cmd.append('--compare')
    experiment = (root/'plan.json').is_file()
    if experiment:
        cmd.append('--experiment')
    carriers = [] if experiment else sweep_options(s)
    if carriers:
        solver.validate_sweep(root,carriers,compare,s.fast_sweep)
        cmd.extend(['--frequencies-ghz',*map(str,carriers)])
        if s.fast_sweep:
            cmd.append('--fast-sweep')
    if s.backend == 'SSH':
        cmd.extend(['--ssh', s.host, '--gpu', str(s.gpu)])
    if s.cpu:
        cmd.append('--cpu')
    env = {k: v for k, v in os.environ.items() if k not in ('PYTHONHOME', 'PYTHONPATH')}
    if s.backend=='SSH' and s.ssh_client:
        ssh = Path(bpy.path.abspath(s.ssh_client)).resolve()
        scp = ssh.with_name('scp'+ssh.suffix)
        if ssh.stem.lower()!='ssh' or not ssh.is_file() or not scp.is_file():
            raise ValueError('请选择 ssh 客户端，且同目录需要有 scp')
        env['SIONNA_BRIDGE_SSH_DIR'] = str(ssh.parent)
        if os.name=='nt' and (ssh.parent/'msys-2.0.dll').is_file():
            env['HOME'] = str(Path.home())
    if os.name=='nt' and s.backend=='LOCAL' and s.cpu:
        if s.llvm_library:
            dll = Path(bpy.path.abspath(s.llvm_library)).resolve()
            if not dll.is_file() or dll.name.lower()!='llvm-c.dll':
                raise ValueError('请指定 LLVM-C.dll 文件或留空使用环境配置')
            env['DRJIT_LIBLLVM_PATH'] = str(dll)
        if compare:
            env['OPENBLAS_NUM_THREADS']='1'
    with (root/'solver.log').open('wb') as log:
        return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))


def read(root, name):
    return json.loads((root/name).read_text(encoding='utf8'))


def poll_jobs():
    for proc, root in _jobs.copy():
        code = proc.poll()
        if code is None:
            continue
        _jobs.remove((proc, root))
        if code:
            # A scene can be closed or point elsewhere while its worker exits.
            detail = f"PID {proc.pid} · 0x{code & 0xffffffff:08X}"
            try:
                (root/'worker_failed.txt').write_text(detail,encoding='utf8')
                with (root/'solver.log').open('a',encoding='utf8') as log:
                    log.write(f"\nWorker failed: {detail}\n")
            except OSError:
                pass
        for scene in bpy.data.scenes:
            if scene.srt.last != str(root):
                continue
            try:
                if code:
                    raise RuntimeError
                if (root/'series'/'manifest.json').is_file():
                    lab_ui.finished(scene,root)
                    continue
                if (root/'sweep'/'manifest.json').is_file():
                    state = scene.srt
                    state.status,state.detail,state.sweep_labels = bands.summary(root)
                    state.preview_band = 1
                    continue
                data = read(root, 'result.json')
                first = data['links'][0]
                gain = first['gain_db']
                scene.srt.detail = (f"{first['tx']} → {first['rx']}  {gain:.2f} dB"
                                    if gain is not None else "首条链路无有效路径")
                scene.srt.status = f"完成 · {len(data['links'])} 链路 · {len(data['rays'])} 条预览"
                if data.get('engine',{}).get('fallback'):
                    scene.srt.status = '平面枚举不可用 · 已回退确定性 SBR'
                if data.get('candidates',{}).get('saturated'):
                    scene.srt.status = '候选容量触顶 · 信道未通过核验'
                if (root/'comparison.json').is_file():
                    report = read(root, 'comparison.json')
                    name = report['selected']
                    n = report['models'][name]['triangles']
                    label = {'reference':'保留原模型', 'planar':'近共面', 'coarse':'较强简化',
                             'guarded':'站点与直达保护','repaired':'双向反射修复','panels':'规则平面',
                             'adaptive':'逐物体简化'}[name]
                    scene.srt.status = f"{label} · {n} 三角形"
                    if 'capacity' in report['models'][name].get('trace_issues',[]):
                        scene.srt.status = '候选容量触顶 · 信道未通过核验'
                    if 'validation' in report:
                        check = report['validation']['reference_check']
                        original = report['models']['reference']['triangles']
                        issues = report['models'][name].get('trace_issues',[])
                        if report['validation']['mode']=='panels':
                            trial = report['models']['panels']
                            if name=='reference':
                                scene.srt.detail = '未采用加速候选，详见 comparison.json'
                                if 'timing' in report['validation']:
                                    scene.srt.detail = '候选通过精度检查，但未稳定提速'
                                if not report['validation']['reference_ok']:
                                    scene.srt.status = '保留原模型 · 信道未通过核验'
                            else:
                                used = {'planes':'平面枚举','sparse':'稀疏候选','native':'原生'}
                                scene.srt.detail = (f"逐径及信道通过 · {used[trial['engine']['used']]} "
                                                    f"· 减面 {1-n/original:.1%}")
                                timing = report['validation'].get('timing')
                                if timing:
                                    scene.srt.status += f" · 热求解 {timing['median_ratio']:.2f}×"
                        elif issues:
                            scene.srt.status = '保留原模型 · 信道未通过核验'
                            scene.srt.detail = ('候选容量触顶，请提高每源路径上限' if 'capacity' in issues
                                                else '一次反射不匹配，请查看 comparison.json')
                            if 'path_mismatch' in issues and 'capacity' not in issues:
                                scene.srt.detail = '路径核验不一致，请查看 comparison.json'
                        elif not check['passed']:
                            scene.srt.detail = '完整模型两档不一致' if check['active'] else '完整模型无有效覆盖'
                        elif name=='reference':
                            scene.srt.detail = '无通过全部检查且面数更少的候选'
                            if any(m.get('trace_issues') for m in report['models'].values()):
                                scene.srt.detail = '简化模型核验异常，详见 comparison.json'
                        else:
                            scene.srt.detail = f"双档通过 · 减面 {1-n/original:.1%}"
                    if 'motion' in report:
                        scene.srt.detail = f"共 {report['motion']['count']} 个采样 · 预览首帧"
            except Exception:
                scene.srt.status = "仿真失败，查看 solver.log"
                if code:
                    scene.srt.detail = detail
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.type == 'VIEW_3D':
                    area.tag_redraw()
    return 1.0 if _jobs else None


class SRT_OT_action(bpy.types.Operator):
    bl_idname = 'srt.action'
    bl_label = "Sionna Bridge"
    action: StringProperty()

    def execute(self, context):
        s = context.scene.srt
        try:
            if self.action in {'TX', 'RX'}:
                obj = scene_tools.node(context, self.action, context.scene.cursor.location)
                bpy.ops.object.select_all(action='DESELECT')
                obj.select_set(True)
                context.view_layer.objects.active = obj
            elif self.action == 'CLEAR_CACHE':
                mesh_cache.clear()
                s.status, s.detail = '已清除本机网格缓存索引', ''
            elif self.action == 'RAYS':
                root = Path(s.last)
                if s.sweep_labels:
                    cfg,data = bands.preview(root,s.preview_band)
                    preview = scene_tools.draw_paths(context,cfg,data)
                    preview.name = f"Sionna paths · {s.preview_band} · {data['frequency_hz']*1e-9:.7g} GHz"
                else:
                    scene_tools.draw_paths(context, read(root, 'job.json'), read(root, 'result.json'))
            elif self.action == 'OPEN':
                bpy.ops.wm.path_open(filepath=s.last)
            elif self.action in {'CHECK', 'EXPORT', 'STUDY', 'RUN'}:
                s.detail = ''
                compare = self.action == 'STUDY' or (self.action == 'RUN' and s.compare)
                if self.action == 'RUN' and s.backend == 'SSH' and not s.host.strip():
                    raise ValueError("请填写 SSH 主机别名")
                if self.action == 'RUN':
                    sweep_options(s)
                root = exporter.export(context, compare=compare)
                stats = read(root/'reference' if compare else root, 'job.json')['stats']
                status = (f"{stats['input_triangles']} → {stats['output_triangles']} 三角形"
                          f" · 默认材质 {stats['fallback_triangles']}")
                if stats.get('geometry_cache') == 'hit':
                    status = "复用网格 · " + status
                if stats.get('excluded_triangles'):
                    s.detail = f"紫金港映射 · 排除 {stats['excluded_triangles']} 面"
                if self.action == 'CHECK':
                    shutil.rmtree(root)
                    s.status = status
                    self.report({'INFO'}, status)
                else:
                    s.last = str(root)
                    s.budget_link = 1
                    s.budget_model = 0
                    s.sweep_labels = ''
                    lab_ui.reset_result(context.scene.srt_lab)
                    s.status = status
                    if self.action=='STUDY':
                        s.status = '已导出对照输入 · 未求解'
                    if self.action == 'RUN':
                        proc = launch(s, root)
                        _jobs.append((proc, root))
                        s.status = '正在对照完整模型与候选…' if compare else '仿真中 · ' + status
                        if s.multi_band:
                            s.status = f'正在扫频 · {len(sweep_options(s))} 个载频'
                        if not bpy.app.timers.is_registered(poll_jobs):
                            bpy.app.timers.register(poll_jobs, persistent=True)
            else:
                raise ValueError("未知操作")
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}


def button(layout, action, label, icon='NONE'):
    layout.operator('srt.action', text=label, icon=icon).action = action


class SRT_PT_bridge(bpy.types.Panel):
    bl_label = "Sionna Bridge"
    bl_idname = "SRT_PT_bridge"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Sionna"

    def draw(self, context):
        col = self.layout.column()
        col.enabled = context.mode == 'OBJECT'
        s = context.scene.srt
        row = col.row(align=True)
        button(row, 'TX', "添加 TX", 'ADD')
        button(row, 'RX', "添加 RX", 'ADD')
        box = col.box()
        obj = context.active_object
        if obj:
            box.prop(obj, 'srt_role')
            if obj.srt_role == 'TX':
                box.prop(obj, 'srt_dbm')
            if obj.type == 'MESH' and obj.srt_role == 'GEOMETRY':
                box.template_ID(obj, "active_material", new="material.new")
                mat = obj.active_material
                if mat:
                    box.prop(mat, 'srt_type')
                    box.prop(mat, 'srt_thickness')
        box.prop(s, 'zijingang')
        if s.zijingang:
            box.label(text="湿地近似水面 · 适用 1–10 GHz", icon='INFO')
            box.label(text="排除树冠、人车等 · 未做实测校准")
        box.prop(s, 'strict')
        if not s.strict:
            box.prop(s, 'fallback')
            box.prop(s, 'thickness')
        if s.ray_mode!='planes' and not s.compare:
            box.prop(s, 'simplify')
        box.prop(s, 'recenter')
        box.prop(s, 'ray_mode')
        if s.ray_mode!='native':
            box.label(text="确定性追踪 · 需 Sionna RT 2.1.0")
        if s.ray_mode=='planes':
            box.label(text="有限镜面 · 超出范围回退稀疏候选")
            if not s.compare:
                box.label(text="单次求解未核验 · 建议先开启对照",icon='INFO')
        box.prop(s, 'compare')
        if s.compare:
            box.prop(s,'simplify_task')
            task = s.simplify_task
            if s.ray_mode!='planes':
                box.prop(s,'panel_merge')
            panel_study = s.panel_merge or s.ray_mode=='planes'
            if panel_study:
                box.label(text="规则平面合并 · 完整参考双档与逐径核验")
                box.prop(s,'clearance_tol')
                box.prop(s,'time_gate')
                if s.time_gate:
                    box.label(text="精度通过后额外 20 次求解",icon='INFO')
                if s.terrain:
                    box.prop(s,'terrain',text="请清空保护地形")
            else:
                box.prop(s,'verify')
            automatic = task in ('coverage','localization','coherent') and not panel_study and not (s.verify and s.terrain)
            choices = 3
            if automatic:
                box.prop(s,'require_zero')
                choices = 2 if s.require_zero else 4
                if s.require_zero and (s.depth>1 or s.refraction):
                    box.label(text='请关闭折射并设深度 ≤ 1',icon='ERROR')
                elif s.depth>1 or s.refraction:
                    box.label(text='逐物体保护 · 以求解对照为准')
                else:
                    box.label(text='逐物体检查直射与一次镜反')
            if s.verify and not panel_study:
                box.label(text=f"每源 {s.samples} 和 {s.samples//2} · 每组 {choices*2} 次",icon='INFO')
                box.prop(s,'clearance_tol')
                box.prop(s,'terrain')
                if s.terrain:
                    box.label(text="仅简化所选高度场 · 双向反射修复")
                    box.prop(s,'height_tol')
                    box.prop(s,'trace_guard')
                    if s.trace_guard:
                        box.label(text="仅单一地形 · 关闭折射 · 深度 ≥ 1")
                        box.label(text="需要 Sionna RT 2.1.0")
                        if s.ray_mode=='sparse':
                            box.prop(s,'terrain_first')
                            if s.terrain_first:
                                box.label(text="深度 ≥ 2 · 高阶仍由 SBR 生成")
                else:
                    box.label(text="未选地形 · 对照两档角度简化")
            elif not panel_study:
                box.label(text=f"每组对照 {choices} 个模型", icon='INFO')
            box.prop(s,'gain_tol')
            if task=='coverage':
                box.label(text='保留各 RX 的阈值判定')
                box.prop(context.scene.srt_lab,'metric')
                box.prop(context.scene.srt_lab,'threshold')
            if task!='coverage':
                box.prop(s,'delay_tol')
            if task=='localization':
                box.label(text=f"单程首径距离差 ≤ {s.delay_tol*.299792458:.4g} m")
                box.label(text='不代表定位坐标误差',icon='INFO')
            if task not in ('coverage','localization'):
                box.prop(s,'nmse_tol')
            box.prop(s,'bandwidth')
            if task!='legacy':
                box.label(text='全频带误差界仅针对已求得的 CIR')
            if task=='doppler':
                if panel_study or s.multi_band or (s.verify and s.terrain):
                    box.label(text='请关闭扫频、平面及地形保护',icon='ERROR')
                box.prop(s,'motion_count')
                box.prop(s,'motion_rate')
                box.prop(s,'doppler_tol')
                fps = context.scene.render.fps / context.scene.render.fps_base * s.motion_rate
                box.label(text=f"±{fps/2:.2f} Hz · 分辨率 {fps/s.motion_count:.3g} Hz")
                box.label(text=f"从当前帧采样 · 共 {s.motion_count*3*(2 if s.verify else 1)} 次求解")
                box.label(text="超出采样范围会混叠",icon='INFO')
        box = col.box()
        box.prop(s, 'ghz')
        box.prop(s, 'multi_band')
        if s.multi_band:
            box.prop(s,'additional_ghz')
            box.prop(s,'fast_sweep')
            if s.fast_sweep:
                box.label(text="仅 CUDA · 镜面反射 · 稀疏候选或平面枚举")
            if s.compare:
                box.label(text="每个载频均进行完整对照",icon='INFO')
            else:
                box.label(text="单模型扫频 · 未对照",icon='INFO')
        row = box.row(align=True)
        advanced = context.scene.srt_lab.arrays
        row.prop(s, 'tx_ant',text="TX 列数" if advanced else "TX 阵元数")
        row.prop(s, 'rx_ant',text="RX 列数" if advanced else "RX 阵元数")
        if advanced:
            box.label(text="行数、极化与间距见下方阵列面板",icon='INFO')
        if context.scene.srt_lab.diffuse or context.scene.srt_lab.diffraction:
            box.label(text="已启用额外传播机制 · 请用原生追踪",icon='INFO')
        for key in ('depth', 'samples', 'cap', 'seed', 'refraction'):
            box.prop(s, key)
        col.prop(s, 'directory')
        row = col.row(align=True)
        row.prop(s, 'use_geometry_cache')
        button(row, 'CLEAR_CACHE', "清除本机索引", 'X')
        if s.use_geometry_cache and (s.compare or s.simplify):
            col.label(text="仅完整网格与批量任务可复用", icon='INFO')
        if s.use_geometry_cache and s.recenter:
            col.label(text="首个 TX 移动后原点改变，需重建")
        col.prop(s, 'backend')
        if s.backend == 'SSH':
            col.label(text="将上传几何、材质和站点配置", icon='INFO')
            col.prop(s, 'host')
            col.prop(s, 'ssh_client')
            if not s.cpu:
                col.prop(s, 'gpu')
        else:
            col.prop(s, 'python')
        col.prop(s, 'cpu')
        if os.name=='nt' and s.backend=='LOCAL' and s.cpu:
            col.prop(s,'llvm_library')
            if s.compare:
                col.label(text="Windows LLVM 对照使用单线程")
                col.label(text="异常退出时结果不可用",icon='INFO')
        controls = col.column()
        controls.enabled = not _jobs
        row = controls.row(align=True)
        button(row, 'CHECK', "场景检查")
        button(row, 'EXPORT', "导出 XML")
        if s.compare:
            button(controls, 'STUDY', "仅导出对照输入", 'EXPORT')
        button(controls, 'RUN', "上传并仿真" if s.backend == 'SSH' else "本机仿真", 'PLAY')
        if s.status:
            col.label(text=s.status)
        if s.detail:
            col.label(text=s.detail)
        if s.last:
            button(col, 'OPEN', "打开结果目录", 'FILE_FOLDER')
            if not _jobs and not (Path(s.last)/'worker_failed.txt').exists():
                if s.sweep_labels:
                    labels = s.sweep_labels.split('|')
                    col.prop(s,'preview_band',text=f"预览序号 (1–{len(labels)})")
                    if s.preview_band<=len(labels):
                        col.label(text=labels[s.preview_band-1])
                        button(col,'RAYS',"显示该频点最强路径",'CURVE_DATA')
                elif (Path(s.last)/'result.json').is_file():
                    button(col, 'RAYS', "显示最强路径", 'CURVE_DATA')
                budget_ui.draw(col,s,Path(s.last))


CLASSES = (RadioSettings, SRT_OT_action, SRT_PT_bridge)


def _update_radio(owner, context):
    # A custom RNA property alone does not refresh evaluated object/material copies.
    owner.update_tag()


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.srt = bpy.props.PointerProperty(type=RadioSettings)
    bpy.types.Object.srt_role = EnumProperty(name="对象用途", update=_update_radio, items=[
        ('GEOMETRY', '场景几何', ''), ('TX', '发射机 TX', ''),
        ('RX', '接收机 RX', ''), ('IGNORE', '排除', '')])
    bpy.types.Object.srt_dbm = FloatProperty(name="功率 (dBm)", default=30)
    bpy.types.Material.srt_type = EnumProperty(name="ITU 材质", update=_update_radio,
                                              items=[('AUTO', '自动识别', '')]+TYPES)
    bpy.types.Material.srt_thickness = FloatProperty(name="厚度 (m)", min=.0001,
                                                   default=.1, precision=4, update=_update_radio)
    stations.register()
    lab_ui.register()
    link_preview.register()


def unregister():
    mesh_cache.clear()
    link_preview.unregister()
    lab_ui.unregister()
    stations.unregister()
    if bpy.app.timers.is_registered(poll_jobs):
        bpy.app.timers.unregister(poll_jobs)
    for cls, name in ((bpy.types.Material, 'srt_type'), (bpy.types.Material, 'srt_thickness'),
                      (bpy.types.Object, 'srt_role'), (bpy.types.Object, 'srt_dbm'),
                      (bpy.types.Scene, 'srt')):
        delattr(cls, name)
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
