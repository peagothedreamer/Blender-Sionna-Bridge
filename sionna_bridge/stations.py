# SPDX-License-Identifier: GPL-3.0-or-later
"""Viewport-only radio markers. No helper meshes or writes during drawing."""
from math import cos, hypot, pi, sin
from time import monotonic

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, StringProperty
from mathutils import Vector

from .station_layout import Site, arrange, caption, order
from . import link_preview

_HANDLER = None
_LAST_ERROR = 0.
_SESSION = {'SKIP_SAVE', 'HIDDEN'}


def redraw(_props, context):
    for window in context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


class SRT_StationSettings(bpy.types.PropertyGroup):
    enabled: BoolProperty(name='显示 TX / RX 标记', default=True, update=redraw,
        description='在三维视图中置顶显示，跟随 Blender 的显示叠加层开关。不参与导出或渲染')
    mode: EnumProperty(name='显示范围', items=[
        ('ALL','全部站点','优先标记正在查看的链路，密集区域自动省略放不下的标签'),
        ('PAIR','当前链路','仅显示最近载入或显示的链路两端，可包含覆盖探针'),
        ('TX','仅发射机','隐藏接收机标记'),
        ('SELECTED','选中站点','仅标记在 Blender 中选中的站点')],
        default='ALL', update=redraw)
    size: FloatProperty(name='标记倍率', min=.6, max=2.5, default=1., precision=2,
        description='随界面缩放，保持屏幕大小，与场景单位和视距无关', update=redraw)
    names: BoolProperty(name='站点名称', default=True, update=redraw)
    forward: BoolProperty(name='TX 朝向', description='按发射机的本地 +X 轴投影，仅表示朝向', update=redraw)
    pair_tx: StringProperty(options=_SESSION)
    pair_rx: StringProperty(options=_SESSION)
    probe: BoolProperty(options=_SESSION)
    probe_m: FloatVectorProperty(size=3, options=_SESSION)


def remember(scene, tx='', rx='', xyz_m=None):
    """Keep only the result actually being shown. A grid RX need not be an object."""
    view = scene.srt_sites
    view.pair_tx, view.pair_rx = str(tx), str(rx)
    view.probe = xyz_m is not None
    if view.probe:
        view.probe_m = tuple(float(a) for a in xyz_m)
    elif not tx and not rx and view.mode=='PAIR':
        view.mode='ALL'
    redraw(view, bpy.context)


def sources(context, mode):
    """Read evaluated positions and match named endpoints, never ordinals after a rename."""
    scene = context.scene
    state = scene.srt_sites
    for ob in context.visible_objects:
        role = ob.srt_role
        if role not in {'TX', 'RX'} or (mode == 'TX' and role != 'TX'):
            continue
        endpoint = (ob.name == state.pair_tx if role == 'TX' else
                    not state.probe and ob.name == state.pair_rx)
        if mode == 'PAIR' and not endpoint:
            continue
        selected = ob.select_get(view_layer=context.view_layer)
        if mode == 'SELECTED' and not selected:
            continue
        priority = 0 if endpoint else 1 if selected else 2 if role == 'TX' else 3
        matrix = ob.matrix_world
        forward = (matrix.to_quaternion() @ Vector((1., 0., 0.))
                   if role == 'TX' and state.forward else None)
        yield ob.name, role, matrix.translation.copy(), priority, forward
    if state.probe and mode in {'ALL', 'PAIR'} and state.pair_rx:
        # The reserved key is distinct from every real Blender object name.
        yield '\0'+state.pair_rx, 'RX', Vector(state.probe_m)/scene.unit_settings.scale_length, 0, None


def limits(area, region, scale):
    # The Window region can extend under the floating N-panel and toolbar.
    left, bottom, right, top = 0., 0., region.width, region.height
    for r in area.regions:
        if r.width < 2 or r.height < 2 or r.type not in {'TOOLS','UI','HEADER','TOOL_HEADER','ASSET_SHELF','ASSET_SHELF_HEADER'}:
            continue
        if r.type in ('TOOLS','UI'):
            if r.x <= region.x:
                left = max(left, r.x+r.width-region.x)
            else:
                right = min(right, r.x-region.x)
        elif r.y > region.y+region.height/2:
            top = min(top, r.y-region.y)
        else:
            bottom = max(bottom, r.y+r.height-region.y)
    gap = 6*scale
    return left+gap, bottom+gap, right-gap, top-gap


def project(context, state, scale, bounds):
    rv = context.region_data
    region = context.region
    transform = rv.perspective_matrix
    left, bottom, right, top = bounds
    points, directions = [], {}
    for name, role, world, priority, forward in sources(context, state.mode):
        p = transform @ world.to_4d()
        if p.w <= 1.e-7 or abs(p.z) > p.w:
            continue
        if rv.use_clip_planes and any(Vector(pl[:3]).dot(world)+pl[3]<0 for pl in rv.clip_planes):
            continue
        x, y = .5*region.width*(1+p.x/p.w), .5*region.height*(1+p.y/p.w)
        if not (left <= x <= right and bottom <= y <= top):
            continue
        radius = (10 if priority == 0 else 8.5 if priority == 1 else 7.5 if role == 'TX' else 6.5)*scale
        points.append(Site(name, role, x, y, priority, radius))
        if forward is not None:
            delta = transform @ Vector((*forward, 0.))
            dx = (delta.x*p.w-p.x*delta.w)*region.width
            dy = (delta.y*p.w-p.y*delta.w)*region.height
            length = hypot(dx, dy)
            if length > 1.e-6:
                directions[name] = dx/length, dy/length
    return sorted(points, key=order), directions


# Display-referred RGB values. Shape and printed role remain meaningful in grayscale.
DARK = (.039, .086, .137, .97)
OUTLINE = (.016, .047, .078, .93)
WHITE = (1., 1., 1., 1.)
INK = (.025, .075, .12, 1.)
ACCENT = {'TX': (1., .62, .125, 1.), 'RX': (.17, .842, 1., 1.)}


class DrawList:
    def __init__(self):
        self.vertices = []
        self.colors = []

    def poly(self, points, color):
        for i in range(1,len(points)-1):
            self.vertices.extend((points[0], points[i], points[i+1]))
            self.colors.extend((color, color, color))

    def line(self, x, y, u, v, width, color):
        dist = hypot(u-x, v-y)
        if dist < .01:
            return
        a, b = (v-y)*width/(2*dist), (x-u)*width/(2*dist)
        self.poly(((x+a,y+b),(u+a,v+b),(u-a,v-b),(x-a,y-b)), color)

    def box(self, rect, radius, color, pad=0.):
        x, y, u, v = rect
        r = radius+pad
        centres = ((u+pad-r,v+pad-r),(x-pad+r,v+pad-r),
                   (x-pad+r,y-pad+r),(u+pad-r,y-pad+r))
        self.poly([(cx+r*cos((q+i/4)*pi/2),cy+r*sin((q+i/4)*pi/2))
                   for q,(cx,cy) in enumerate(centres) for i in range(5)], color)

    def icon(self, site, scale):
        x, y, r = site.x, site.y, site.radius
        def shape(rad, color):
            if site.role=='TX':
                self.poly(((x,y+rad*1.18),(x-rad*1.06,y-rad*.83),(x+rad*1.06,y-rad*.83)), color)
            else:
                self.poly([(x+rad*cos(i*pi/12),y+rad*sin(i*pi/12)) for i in range(24)], color)
        shape(r+3.5*scale, OUTLINE)
        shape(r+2*scale, WHITE)
        shape(r, ACCENT[site.role])
        shape(r*.46, INK)
        if site.priority==0:
            shape(r*.22, WHITE)

    def arrow(self, site, direction, scale):
        x, y, r = site.x, site.y, site.radius
        a, b = direction
        u, v = x+a*(r+26*scale), y+b*(r+26*scale)
        for color, width in ((OUTLINE, 5*scale), (ACCENT['TX'], 2.4*scale)):
            self.line(x,y,u,v,width,color)
            for sign in (-1,1):
                self.line(u,v,u+(-a*8+b*sign*5)*scale,v+(-b*8-a*sign*5)*scale,width,color)

    def draw(self):
        import gpu
        from gpu_extras.batch import batch_for_shader
        shader = gpu.shader.from_builtin('SMOOTH_COLOR')
        batch = batch_for_shader(shader, 'TRIS', {'pos':self.vertices, 'color':self.colors})
        shader.bind()
        batch.draw(shader)


def layout(context):
    import blf
    state = context.scene.srt_sites
    ui = context.preferences.system.ui_scale
    scale = state.size*ui
    bounds = limits(context.area, context.region, ui)
    points, directions = project(context, state, scale, bounds)
    left, bottom, right, top = bounds
    reserved = [(left,top-74*ui,left+210*ui,top)]
    if context.space_data.show_gizmo:
        reserved.append((right-108*ui,top-186*ui,right,top))
    styles, sizes = {}, {}
    if state.names:
        for p in points[:96]:
            font = max(10,round((16 if p.priority==0 else 14)*scale))
            blf.size(0, font)
            label = caption(p.role,p.name.lstrip('\0'))
            if blf.dimensions(0,label)[0]>164*scale:
                while len(label)>4 and blf.dimensions(0,label+'…')[0]>161*scale:
                    label = label[:-1]
                label += '…'
            w = blf.dimensions(0,label)[0]
            h = blf.dimensions(0,'TX 01')[1]
            styles[p.name] = font, label, w, h
            sizes[p.name] = round(w+17*scale), round(h+12*scale)
    boxes = arrange(points,sizes,bounds,scale,reserved,directions) if sizes else {}
    return scale, points, directions, styles, boxes


def paint(context):
    import blf
    import gpu
    state = context.scene.srt_sites
    if not state.enabled or not context.space_data.overlay.show_overlays:
        return
    scale,points,directions,styles,boxes=layout(context)
    if not points:
        return
    shapes = DrawList()
    texts = []
    for p in reversed(points):
        if p.name in directions:
            shapes.arrow(p,directions[p.name],scale)
        if p.name not in boxes:
            continue
        x,y,u,v = boxes[p.name]
        ex, ey = max(x,min(u,p.x)),max(y,min(v,p.y))
        shapes.line(p.x,p.y,ex,ey,3.8*scale,OUTLINE)
        shapes.line(p.x,p.y,ex,ey,1.9*scale,ACCENT[p.role])
    for p in reversed(points):
        shapes.icon(p,scale)
        if p.name not in boxes:
            continue
        box = boxes[p.name]
        x,y,u,v = box
        font, text, w, h = styles[p.name]
        color = ACCENT[p.role]
        active = p.priority==0
        shapes.box(box,5*scale,OUTLINE,2.4*scale)
        shapes.box(box,5*scale,WHITE if p.priority<=1 else color,1.25*scale)
        shapes.box(box,5*scale,color if active else DARK)
        texts.append((font,text,round((x+u-w)*.5),round((y+v-h)*.5),
                      INK if active else color if p.priority==1 else WHITE))
    old = gpu.state.blend_get(),gpu.state.depth_test_get()
    try:
        gpu.state.blend_set('ALPHA')
        gpu.state.depth_test_set('NONE')
        shapes.draw()
        for font, text, x, y, color in texts:
            blf.size(0,font)
            blf.position(0,x,y,0)
            blf.color(0,*color)
            blf.draw(0,text)
    finally:
        gpu.state.depth_test_set(old[1])
        gpu.state.blend_set(old[0])


def draw():
    global _LAST_ERROR
    context = bpy.context
    if context.region_data is None or not hasattr(context.scene,'srt_sites'):
        return
    try:
        paint(context)
    except Exception:
        # Avoid flooding Blender's console in case a GPU backend cannot draw.
        if monotonic()-_LAST_ERROR > 30:
            import traceback
            traceback.print_exc()
            _LAST_ERROR=monotonic()


class SRT_OT_station_view(bpy.types.Operator):
    bl_idname = 'srt.station_view'
    bl_label = '定位收发站'
    bl_description = '只调整三维视图，不移动站点。当前链路以最近载入或显示的结果为准'
    mode: EnumProperty(items=[('ALL','全部站点',''),('PAIR','当前链路','')])

    def execute(self,context):
        if context.area is None or context.area.type!='VIEW_3D':
            return {'CANCELLED'}
        points = [v[2] for v in sources(context,self.mode)]
        if not points or (self.mode=='PAIR' and len(points)!=2):
            self.report({'WARNING'},'请先显示一条链路，并确认两个站点都可见')
            return {'CANCELLED'}
        space = context.space_data
        region = next(r for r in context.area.regions if r.type=='WINDOW')
        rv = space.region_3d
        if rv.view_perspective=='CAMERA' or rv.lock_rotation or space.lock_object or space.lock_cursor:
            self.report({'WARNING'},'请先退出相机、轴向锁定或对象锁定视图')
            return {'CANCELLED'}
        centre = Vector([(min(c)+max(c))/2 for c in zip(*points)])
        radius = max(1/context.scene.unit_settings.scale_length,max((v-centre).length for v in points))
        l,b,r,t = limits(context.area,region,context.preferences.system.ui_scale)
        span = max(region.width,region.height)
        distance = radius*2.7*span/max(50,min(r-l,t-b))*space.lens/72.
        rv.view_distance = distance
        shift = Vector(((region.width-l-r)*.5,(region.height-b-t)*.5,0.))
        rv.view_location = centre+rv.view_rotation @ (shift*(72./space.lens*distance/span))
        state=context.scene.srt_sites
        state.enabled, state.mode = True,self.mode
        context.area.tag_redraw()
        return {'FINISHED'}


class SRT_OT_station_names(bpy.types.Operator):
    bl_idname = 'srt.station_names'
    bl_label = '隐藏站点自带名称'
    bl_description = '仅关闭可见收发站的 Blender 对象名称，保留彩色标记。可撤销'
    bl_options = {'REGISTER','UNDO'}

    def execute(self,context):
        count = 0
        for ob in context.visible_objects:
            if ob.srt_role in {'TX','RX'} and ob.show_name and ob.is_editable:
                ob.show_name = False
                count += 1
        self.report({'INFO'},f'已隐藏 {count} 个站点的旧名称')
        return {'FINISHED'}


def hit_test(context, x, y):
    scale,points,_,_,boxes=layout(context)
    for name, (l,b,r,t) in boxes.items():
        if l<=x<=r and b<=y<=t:
            return name
    choices = [(hypot(p.x-x,p.y-y),i,p) for i,p in enumerate(points)]
    return next((p.name for dist,_,p in sorted(choices) if dist<=p.radius+4*scale),None)


class SRT_OT_station_pick(bpy.types.Operator):
    bl_idname = 'srt.station_pick'
    bl_label = '点选站点标记'
    bl_description = '在三维视图单击名称或图标选中对应对象，Shift 加选，Esc 取消'

    @classmethod
    def poll(cls, context):
        return (context.area is not None and context.area.type=='VIEW_3D' and
                context.mode=='OBJECT' and context.scene.srt_sites.enabled and
                context.space_data.overlay.show_overlays)

    def invoke(self,context,event):
        self.area=context.area.as_pointer()
        context.workspace.status_text_set('单击 TX / RX 名称或图标选中站点    Shift 加选    Esc 取消')
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def cancel(self,context):
        context.workspace.status_text_set(None)

    def modal(self,context,event):
        if (event.type in {'ESC','RIGHTMOUSE','WINDOW_DEACTIVATE'} or not self.poll(context)
                or context.area.as_pointer()!=self.area):
            self.cancel(context)
            return {'CANCELLED'}
        if event.type!='LEFTMOUSE' or event.value!='PRESS':
            return {'PASS_THROUGH'}
        self.cancel(context)
        area=context.area
        regions=[r for r in area.regions if r.type=='WINDOW' and
                 r.x<=event.mouse_x<r.x+r.width and r.y<=event.mouse_y<r.y+r.height]
        if not regions:
            return {'CANCELLED'}
        region=regions[0]
        with context.temp_override(area=area,region=region):
            if context.region_data is None:
                return {'CANCELLED'}
            name=hit_test(context,event.mouse_x-region.x,event.mouse_y-region.y)
            if not name or name.startswith('\0'):
                self.report({'INFO'},'覆盖探针没有独立的 RX 对象' if name else '未点中站点')
                return {'CANCELLED'}
            ob=context.view_layer.objects.get(name)
            if ob is None or not any(o==ob for o in context.selectable_objects):
                self.report({'WARNING'},'此站点已锁定选择')
                return {'CANCELLED'}
            if not event.shift:
                bpy.ops.object.select_all(action='DESELECT')
            ob.select_set(True)
            context.view_layer.objects.active=ob
            link_preview.select_device(context.scene,ob)
        return {'FINISHED'}


class SRT_PT_stations(bpy.types.Panel):
    bl_idname = 'SRT_PT_stations'
    bl_label = 'TX / RX 站点标记'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Sionna'
    bl_options = {'DEFAULT_CLOSED'}

    def draw_header(self,context):
        self.layout.prop(context.scene.srt_sites,'enabled',text='')

    def draw(self,context):
        v = context.scene.srt_sites
        col = self.layout.column()
        col.label(text='三角形 TX  ·  圆形 RX')
        col.prop(v,'mode')
        col.prop(v,'size',slider=True)
        row = col.row(align=True)
        row.prop(v,'names')
        row.prop(v,'forward')
        row = col.row(align=True)
        row.operator('srt.station_view',text='定位全部').mode='ALL'
        row.operator('srt.station_view',text='定位链路').mode='PAIR'
        col.operator('srt.station_pick',icon='RESTRICT_SELECT_OFF')
        l=context.scene.srt_lab
        if link_preview.source(context.scene):
            row=col.row(align=True)
            row.prop(l,'tx')
            row.prop(l,'rx')
            col.prop(l,'follow_link')
            row=col.row(align=True)
            row.operator('srt.lab',text='上一条有效').action='PREV_LINK'
            row.operator('srt.lab',text='下一条有效').action='NEXT_LINK'
            if not l.follow_link:
                col.operator('srt.lab',text='显示所选链路').action='PATHS'
        elif l.folder:
            col.operator('srt.lab',text='载入已有结果',icon='FILE_FOLDER').action='LOAD'
        if v.pair_tx and v.pair_rx:
            col.label(text=f'当前显示   {v.pair_tx} → {v.pair_rx}')
        if l.detail and link_preview.source(context.scene):
            col.label(text=l.detail)
        if any(ob.srt_role in {'TX','RX'} and ob.show_name for ob in context.visible_objects):
            col.operator('srt.station_names',icon='HIDE_ON')
        if not context.space_data.overlay.show_overlays:
            col.label(text='请打开视图叠加层',icon='INFO')


CLASSES = (SRT_StationSettings, SRT_OT_station_view, SRT_OT_station_names,
           SRT_OT_station_pick, SRT_PT_stations)


def register():
    global _HANDLER
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.srt_sites=bpy.props.PointerProperty(type=SRT_StationSettings)
    if not bpy.app.background and _HANDLER is None:
        _HANDLER = bpy.types.SpaceView3D.draw_handler_add(draw, (), 'WINDOW', 'POST_PIXEL')


def unregister():
    global _HANDLER
    if _HANDLER is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_HANDLER, 'WINDOW')
        _HANDLER = None
    del bpy.types.Scene.srt_sites
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
