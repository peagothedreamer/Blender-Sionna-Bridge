# SPDX-License-Identifier: GPL-3.0-or-later
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty
from . import demo, exporter

TYPES = [(key, key.replace('_', ' ').title(), '') for key in exporter.MATERIALS]
_jobs = []


class RadioSettings(bpy.types.PropertyGroup):
    directory: StringProperty(name="输出目录", subtype='DIR_PATH', default="//radio_runs/")
    fallback: EnumProperty(name="默认材质", items=TYPES)
    thickness: FloatProperty(name="默认厚度 (m)", default=.1, min=.0001, precision=4)
    strict: BoolProperty(name="拒绝未映射材质")
    simplify: BoolProperty(name="合并近共面三角形", default=False,
                           description="实验性简化，保留材质边界。精度对照时请关闭")
    recenter: BoolProperty(name="以首个 TX 为原点", description="适合远离原点的场景，可能改变浮点误差")
    ghz: FloatProperty(name="载频 (GHz)", default=3.5, min=1, max=100, precision=4)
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
    cpu: BoolProperty(name="使用 LLVM CPU")
    gpu: IntProperty(name="GPU 编号", min=0, default=0)
    last: StringProperty(name='最近任务', subtype='DIR_PATH', options={'SKIP_SAVE'})
    status: StringProperty(default='', options={'SKIP_SAVE'})
    detail: StringProperty(default='', options={'SKIP_SAVE'})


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
    if s.backend == 'SSH':
        cmd.extend(['--ssh', s.host, '--gpu', str(s.gpu)])
    if s.cpu:
        cmd.append('--cpu')
    env = {k: v for k, v in os.environ.items() if k not in ('PYTHONHOME', 'PYTHONPATH')}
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
        for scene in bpy.data.scenes:
            if scene.srt.last != str(root):
                continue
            try:
                if code:
                    raise RuntimeError
                data = read(root, 'result.json')
                first = data['links'][0]
                gain = first['gain_db']
                scene.srt.detail = (f"{first['tx']} → {first['rx']}  {gain:.2f} dB"
                                    if gain is not None else "首条链路无有效路径")
                scene.srt.status = f"完成 · {len(data['links'])} 链路 · {len(data['rays'])} 条预览"
            except Exception:
                scene.srt.status = "仿真失败，查看 solver.log"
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
            if self.action == 'DEMO':
                scene = demo.example(context)
                scene.srt.directory = str(Path.home()/'SionnaRuns')
                scene.srt.backend = s.backend
                scene.srt.host = s.host
                scene.srt.python = s.python
                scene.srt.gpu = s.gpu
                scene.srt.cpu = s.cpu
                scene.srt.simplify = True
            elif self.action in {'TX', 'RX'}:
                obj = demo.node(context, self.action, context.scene.cursor.location)
                bpy.ops.object.select_all(action='DESELECT')
                obj.select_set(True)
                context.view_layer.objects.active = obj
            elif self.action == 'RAYS':
                root = Path(s.last)
                demo.draw_paths(context, read(root, 'job.json'), read(root, 'result.json'))
            elif self.action == 'OPEN':
                bpy.ops.wm.path_open(filepath=s.last)
            elif self.action in {'CHECK', 'EXPORT', 'RUN'}:
                s.detail = ''
                root = exporter.export(context)
                stats = read(root, 'job.json')['stats']
                status = (f"{stats['input_triangles']} → {stats['output_triangles']} 三角形"
                          f" · 默认材质 {stats['fallback_triangles']}")
                if self.action == 'CHECK':
                    shutil.rmtree(root)
                    s.status = status
                    self.report({'INFO'}, status)
                else:
                    s.last = str(root)
                    s.status = status
                    if self.action == 'RUN':
                        proc = launch(s, root)
                        _jobs.append((proc, root))
                        s.status = '仿真中 · ' + status
                        if not bpy.app.timers.is_registered(poll_jobs):
                            bpy.app.timers.register(poll_jobs, persistent=True)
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
        button(col, 'DEMO', "新建示例场景", 'SCENE_DATA')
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
        box.prop(s, 'strict')
        if not s.strict:
            box.prop(s, 'fallback')
            box.prop(s, 'thickness')
        box.prop(s, 'simplify')
        box.prop(s, 'recenter')
        box = col.box()
        box.prop(s, 'ghz')
        row = box.row(align=True)
        row.prop(s, 'tx_ant')
        row.prop(s, 'rx_ant')
        for key in ('depth', 'samples', 'cap', 'seed', 'refraction'):
            box.prop(s, key)
        col.prop(s, 'directory')
        col.prop(s, 'backend')
        if s.backend == 'SSH':
            col.label(text="将上传几何、材质和站点配置", icon='INFO')
            col.prop(s, 'host')
            if not s.cpu:
                col.prop(s, 'gpu')
        else:
            col.prop(s, 'python')
        col.prop(s, 'cpu')
        controls = col.column()
        controls.enabled = not _jobs
        row = controls.row(align=True)
        button(row, 'CHECK', "场景检查")
        button(row, 'EXPORT', "导出 XML")
        button(controls, 'RUN', "上传并仿真" if s.backend == 'SSH' else "本机仿真", 'PLAY')
        if s.status:
            col.label(text=s.status)
        if s.detail:
            col.label(text=s.detail)
        if s.last:
            button(col, 'OPEN', "打开结果目录", 'FILE_FOLDER')
            if not _jobs and (Path(s.last)/'result.json').is_file():
                button(col, 'RAYS', "显示最强路径", 'CURVE_DATA')


CLASSES = (RadioSettings, SRT_OT_action, SRT_PT_bridge)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.srt = bpy.props.PointerProperty(type=RadioSettings)
    bpy.types.Object.srt_role = EnumProperty(name="对象用途", items=[
        ('GEOMETRY', '场景几何', ''), ('TX', '发射机 TX', ''),
        ('RX', '接收机 RX', ''), ('IGNORE', '排除', '')])
    bpy.types.Object.srt_dbm = FloatProperty(name="功率 (dBm)", default=30)
    bpy.types.Material.srt_type = EnumProperty(name="ITU 材质", items=[('AUTO', '自动识别', '')]+TYPES)
    bpy.types.Material.srt_thickness = FloatProperty(name="厚度 (m)", min=.0001,
                                                   default=.1, precision=4)


def unregister():
    if bpy.app.timers.is_registered(poll_jobs):
        bpy.app.timers.unregister(poll_jobs)
    for cls, name in ((bpy.types.Material, 'srt_type'), (bpy.types.Material, 'srt_thickness'),
                      (bpy.types.Object, 'srt_role'), (bpy.types.Object, 'srt_dbm'),
                      (bpy.types.Scene, 'srt')):
        delattr(cls, name)
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
