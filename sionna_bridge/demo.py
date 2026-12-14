# SPDX-License-Identifier: GPL-3.0-or-later
import bpy


def node(context, role, location):
    obj = bpy.data.objects.new(role, None)
    obj.srt_role = role
    obj.empty_display_type = 'SINGLE_ARROW' if role == 'TX' else 'SPHERE'
    obj.empty_display_size = 0.35 / context.scene.unit_settings.scale_length
    obj.location = location
    obj.show_name = True
    obj.color = (1, 0.3, 0.04, 1) if role == 'TX' else (0, 0.55, 1, 1)
    context.scene.collection.objects.link(obj)
    return obj


def example(context, divisions=32):
    # Only create new datablocks. Existing user scenes stay intact.
    scene = bpy.data.scenes.new("Radio Lab")
    context.window.scene = scene
    def plane(name, kind, vertices, faces):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(vertices, [], faces)
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(obj)
        mat = bpy.data.materials.new(kind)
        mat.srt_type = kind
        mat.diffuse_color = (0.25, 0.37, 0.46, 1) if kind == 'concrete' else (0.84, 0.39, 0.23, 1)
        mesh.materials.append(mat)
    n = divisions + 1
    plane("Ground", "concrete",
          [(24*x/divisions-12, 16*y/divisions-8, 0) for y in range(n) for x in range(n)],
          [(k, k+1, k+n+1, k+n) for y in range(divisions) for x in range(divisions)
           for k in [y*n+x]])
    plane("Facade", "brick", [(-12, 6, 0), (12, 6, 0), (12, 6, 8), (-12, 6, 8)],
          [(0, 1, 2, 3)])
    node(context, 'TX', (-5, 0, 1.5))
    node(context, 'RX', (5, 0, 1.5))
    context.view_layer.update()
    return scene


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
