# SPDX-License-Identifier: GPL-3.0-or-later
"""Tie the visible paths to one explicitly loaded, local result in this session."""
from dataclasses import dataclass

import bpy
from bpy.app.handlers import persistent


@dataclass
class Source:
    folder: str
    tx: tuple
    rx: tuple
    shown: tuple


_sources = {}
_pending = set()
_owner = object()
_subscribed = False


def _key(scene):
    return scene.session_uid if hasattr(scene,'session_uid') else scene.as_pointer()


def choice(scene):
    s,l=scene.srt,scene.srt_lab
    return (s.preview_band if s.sweep_labels else l.number,l.tx,l.rx)


def source(scene):
    item=_sources.get(_key(scene))
    return item if item and item.folder==scene.srt.last else None


def release(scene):
    key=_key(scene)
    _sources.pop(key,None)
    _pending.discard(key)


def remember(scene,z):
    # Keep just names, never a second copy of the full MIMO arrays.
    global _subscribed
    _pending.discard(_key(scene))
    _sources[_key(scene)]=Source(scene.srt.last,tuple(map(str,z['tx'])),tuple(map(str,z['rx'])),choice(scene))
    if not _subscribed and not bpy.app.background:
        bpy.msgbus.subscribe_rna(key=(bpy.types.LayerObjects,'active'),owner=_owner,
                                 args=(),notify=active_changed)
        _subscribed=True


def previous_names(scene):
    src=source(scene)
    _,i,j=choice(scene)
    return (src.tx[i-1] if src and i<=len(src.tx) else None,
            src.rx[j-1] if src and j<=len(src.rx) else None)


def select_device(scene,ob):
    """Object selection only chooses the matching endpoint. It never re-runs RT."""
    src=source(scene)
    if src is None or ob is None or not scene.srt_lab.follow_link:
        return
    lab=scene.srt_lab
    if ob.srt_role=='TX' and ob.name in src.tx:
        n=src.tx.index(ob.name)+1
        if lab.tx!=n:
            lab.tx=n
    elif ob.srt_role=='RX' and lab.series_kind!='grid' and ob.name in src.rx:
        n=src.rx.index(ob.name)+1
        if lab.rx!=n:
            lab.rx=n


def active_changed():
    ctx=bpy.context
    if ctx.scene and ctx.view_layer and ctx.mode=='OBJECT':
        ob=ctx.view_layer.objects.active
        if ob and ob.select_get(view_layer=ctx.view_layer):
            select_device(ctx.scene,ob)


def changed(props,context):
    """RNA callbacks may run during UI updates. Modify geometry only on the main timer."""
    scene=props.id_data
    if _key(scene) not in _sources or bpy.app.background:
        return
    _pending.add(_key(scene))
    if not bpy.app.timers.is_registered(refresh):
        bpy.app.timers.register(refresh,first_interval=.075)


def refresh():
    from . import lab_ui, research_view, stations
    for uid in tuple(_pending):
        _pending.discard(uid)
        win=next((w for w in bpy.context.window_manager.windows if _key(w.scene)==uid),None)
        if win is None:
            continue
        scene=win.scene
        lab=scene.srt_lab
        src=source(scene)
        if not src or not lab.follow_link or src.shown==choice(scene):
            continue
        with bpy.context.temp_override(window=win):
            if bpy.context.mode!='OBJECT':
                _pending.add(uid)
                continue
            lab.report=''
            try:
                lab_ui.link_action(bpy.context,False)
            except (OSError, ValueError, KeyError, RuntimeError, TypeError, IndexError) as error:
                # An invalid index must not leave the previous trace underneath the new values.
                research_view.clear(scene,'paths')
                stations.remember(scene)
                lab.headline='未显示链路'
                lab.detail=str(error)
                lab.warning=''
                src.shown=()
    return .15 if _pending else None


@persistent
def clear_session(*args):
    global _subscribed
    _pending.clear()
    _sources.clear()
    if bpy.app.timers.is_registered(refresh):
        bpy.app.timers.unregister(refresh)
    if _subscribed:
        bpy.msgbus.clear_by_owner(_owner)
        _subscribed=False


def register():
    if clear_session not in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.append(clear_session)


def unregister():
    clear_session()
    if clear_session in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(clear_session)
