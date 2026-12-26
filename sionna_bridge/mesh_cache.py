# SPDX-License-Identifier: GPL-3.0-or-later
"""One verified full-geometry export per Blender session. Never cache stations or CIRs."""
from copy import deepcopy
import hashlib
from pathlib import Path
import shutil
import struct

import numpy as np

_last = None


def clear():
    global _last
    _last = None


def instances(deps):
    """Use identical inclusion rules for the signature and the actual bake."""
    for item in deps.object_instances:
        obj = item.object
        if obj.type != 'MESH' or obj.srt_role != 'GEOMETRY' or not item.show_self:
            continue
        if item.is_instance and item.parent and item.parent.srt_role != 'GEOMETRY':
            continue
        yield item


def _mesh_digest(mesh):
    # The full exporter consumes exactly vertices, loop triangles and material indices.
    # Hash evaluated data, including same-size edits and changes driven by modifiers.
    mesh.calc_loop_triangles()
    h = hashlib.sha256()
    for items, field, cols, dtype in (
            (mesh.vertices, 'co', 3, np.float32),
            (mesh.loop_triangles, 'vertices', 3, np.int32),
            (mesh.loop_triangles, 'material_index', 1, np.int32)):
        values = np.empty(len(items) * cols, dtype)
        if len(values):
            items.foreach_get(field, values)
        h.update(struct.pack('<Q', len(values)))
        h.update(values)
    return h.digest()


def signature(deps, unit, origin, settings, profile):
    """Pointers only deduplicate within this traversal, never across exports."""
    h = hashlib.sha256()
    h.update(struct.pack('<4d', unit, *origin))
    h.update(repr((settings.recenter, settings.fallback, settings.thickness,
                   settings.strict, profile)).encode())
    meshes, objects = {}, {}
    for item in instances(deps):
        obj = item.object
        mesh = obj.data
        mid = mesh.as_pointer()
        if mid not in meshes:
            meshes[mid] = _mesh_digest(mesh)
        oid = (obj.as_pointer(), mid)
        if oid not in objects:
            slots = []
            for slot in obj.material_slots:
                m = slot.material
                slots.append((m.name, m.srt_type, m.srt_thickness) if m else None)
            objects[oid] = hashlib.sha256(repr((obj.name, slots)).encode()).digest()
        h.update(meshes[mid])
        h.update(objects[oid])
        h.update(struct.pack('<16f', *(v for row in item.matrix_world for v in row)))
    return h.hexdigest()


def _digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').digest()


def remember(key, root, materials, stats):
    global _last
    paths = [Path('scene.xml'), *(Path('meshes') / m['file'] for m in materials)]
    files = {p: _digest(root/p) for p in paths}
    _last = key, root, files, deepcopy(materials), deepcopy(stats)


def restore(key, root):
    """Make independent job files and verify every byte. Missing/edited source is a miss."""
    if _last is None:
        return None
    current, source, files, materials, stats = _last
    if key != current or source.parent != root.parent:
        return None
    try:
        for rel, fingerprint in files.items():
            path = source/rel
            if path.is_symlink() or not path.is_file():
                raise OSError('Missing cached mesh')
            shutil.copyfile(path, root/rel)
            if _digest(root/rel) != fingerprint:
                raise OSError('Cached mesh was modified')
    except OSError:
        clear()
        # root is the newly allocated empty job, never the previous user's job.
        for rel in files:
            (root/rel).unlink(missing_ok=True)
        return None
    return deepcopy(materials), deepcopy(stats)
