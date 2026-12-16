# SPDX-License-Identifier: GPL-3.0-or-later
import bpy


def node(context, role, location):
    obj = bpy.data.objects.new(role, None)
    obj.srt_role = role
    obj.empty_display_type = 'SINGLE_ARROW' if role == 'TX' else 'SPHERE'
    obj.empty_display_size = 0.35 / context.scene.unit_settings.scale_length
    obj.location = location
    # The viewport handler labels devices at screen scale. Do not double-print.
    obj.show_name = False
    obj.color = (1, 0.3, 0.04, 1) if role == 'TX' else (0, 0.55, 1, 1)
    context.scene.collection.objects.link(obj)
    return obj


def draw_paths(context, config, report):
    scale = context.scene.unit_settings.scale_length
    origin = config['origin_m']
    curve = bpy.data.curves.new("Radio paths", 'CURVE')
    curve.dimensions = '3D'
    curve.bevel_depth = 0.012 / scale
    curve.bevel_resolution = 1
    for line in report['rays']:
        spline = curve.splines.new('POLY')
        spline.points.add(len(line)-1)
        for point, xyz in zip(spline.points, line):
            point.co = (*[(x+o)/scale for x, o in zip(xyz, origin)], 1)
    obj = bpy.data.objects.new("Sionna paths", curve)
    obj.srt_role = 'IGNORE'
    obj.show_in_front = True
    obj.color = (1, 0.48, 0.03, 1)
    context.scene.collection.objects.link(obj)
    return obj
