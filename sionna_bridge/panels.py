# SPDX-License-Identifier: GPL-3.0-or-later
"""Retriangulate verified planar patches of world-space radio surfaces."""
import math

import numpy as np


class Ineligible(ValueError):
    """A finite exact plane search would be unsafe or too expensive."""


def _integer_plane(triangle):
    """Canonical homogeneous plane of three binary floating-point positions.

    All coordinate denominators are powers of two. Consequently a common
    denominator, an integer cross product and a gcd give an exact key. No
    angular tolerance is used to group tilted triangles.
    """
    ratios = [float(v).as_integer_ratio() for v in triangle.ravel()]
    scale = max(d for _,d in ratios)
    p = [n*(scale//d) for n,d in ratios]
    x,y,z = (p[i+3]-p[i] for i in range(3))
    u,v,w = (p[i+6]-p[i] for i in range(3))
    a,b,c = y*w-z*v,z*u-x*w,x*v-y*u
    equation = (a*scale,b*scale,c*scale,a*p[0]+b*p[1]+c*p[2])
    factor = math.gcd(*equation)
    if not factor:
        raise Ineligible('degenerate_geometry')
    if next(i for i in equation if i) < 0:
        factor = -factor
    return tuple(i//factor for i in equation)


def _all_on_plane(xyz, plane):
    """Certify a whole float32 sheet in one exact integer dot product.

    Scaling by 2**shift makes every binary32 mantissa integral. Test all
    intermediate products against int64 bounds using unbounded Python ints.
    Failure here just selects the per-triangle integer implementation.
    """
    if xyz.dtype!=np.float32:
        return False
    magnitude = np.abs(xyz)
    nonzero = magnitude[magnitude>0]
    if not len(nonzero):
        return False
    shift = max(0,24-math.frexp(float(nonzero.min()))[1])
    vertices = np.ldexp(xyz.astype(float),shift)
    upper = max(1,int(np.max(np.abs(vertices))))
    target = plane[3]<<shift
    if max(abs(target),upper*sum(map(abs,plane[:3])))>=2**63:
        return False
    dots = vertices.astype(np.int64) @ np.asarray(plane[:3],np.int64)
    return bool(np.all(dots==target))


def _oblique(xyz, faces, which):
    if len(which)>=12:
        key = _integer_plane(xyz[faces[which[0]]])
        # Most CAD panels have one exact plane. An early negative probe is
        # cheap on curved surfaces. Never use a few samples as positive proof.
        if key==_integer_plane(xyz[faces[which[-1]]]):
            used = xyz if len(which)==len(faces) else xyz[np.unique(faces[which])]
            if _all_on_plane(used,key):
                return {key:which}
    groups = {}
    for i in which:
        key = _integer_plane(xyz[faces[i]])
        groups.setdefault(key,[]).append(i)
        if len(groups)>64:
            raise Ineligible('too_many_planes')
    return groups


def _normal(direction):
    if isinstance(direction,int):
        return [float(i==direction) for i in range(3)]
    return direction


def support_planes(meshes):
    """Find a representative triangle for each *exact* supporting plane.

    Material and normal direction are resolved by the actual hit in the
    backtracking step. An opposite winding is the same mirror operation.
    """
    found, slopes = {}, {}
    for shape, (xyz, faces) in enumerate(meshes):
        a,b,c = xyz[faces.T]
        fixed = (a == b) & (a == c)
        if not np.isfinite(xyz).all():
            raise Ineligible('invalid_geometry')
        axis = np.where(fixed.any(axis=1),fixed.argmax(axis=1),-1)
        first = np.arange(len(faces))
        area = np.abs(np.cross(b.astype(float)-a, c.astype(float)-a)).max(axis=1)
        if np.any(area == 0):
            raise Ineligible('degenerate_geometry')
        # A large representative reduces sensitivity to small-triangle normals.
        for i in range(3):
            which = first[axis == i]
            keys, groups = np.unique(a[which,i], return_inverse=True)
            if len(keys) > 64:
                raise Ineligible('too_many_planes')
            for g, key in enumerate(keys):
                ids = which[groups == g]
                k = ids[np.argmax(area[ids])]
                pair = (i, float(key))
                if pair not in found or area[k] > found[pair][0]:
                    found[pair] = (area[k], shape, int(k), a[k].copy())
            if len(found)+len(slopes) > 64:
                raise Ineligible('too_many_planes')
        for plane,ids in _oblique(xyz,faces,first[axis==-1]).items():
            k = ids[np.argmax(area[ids])]
            if plane not in slopes or area[k] > slopes[plane][0]:
                slopes[plane] = (area[k],shape,int(k),a[k].copy())
            if len(found)+len(slopes)>64:
                raise Ineligible('too_many_planes')
    if not found and not slopes:
        raise Ineligible('empty_geometry')
    keys = sorted(found)
    representatives = [found[key][1:] for key in keys]
    for plane in sorted(slopes):
        length = math.hypot(*plane[:3])
        keys.append((tuple(a/length for a in plane[:3]),plane[3]/length))
        representatives.append(slopes[plane][1:])
    # The native image test has finite spatial resolution. Reject ambiguous
    # nearly coincident supports instead of merging or quantizing them.
    normals = np.array([_normal(k) for k,_ in keys])
    offsets = np.array([v for _,v in keys])
    for i,n in enumerate(normals):
        dot = normals[:i]@n
        if ((np.abs(dot)>1.-5e-7)&(np.abs(offsets[:i]-np.sign(dot)*offsets[i])<.02)).any():
            raise Ineligible('nearby_parallel_planes')
    return keys, representatives


def sequences(count, depth, nt, nr, cap):
    """Enumerate every ordered chain except consecutive identical mirrors.

    After a reflection the outgoing straight segment cannot meet the same
    infinite plane again at a positive distance (grazing paths excluded).
    Zero is padding. Check bounds *before* allocating a candidate matrix.
    """
    if not 1 <= depth <= 4 or not 1 <= count <= 64 or min(nt, nr, cap) < 1:
        raise Ineligible('unsupported_search_size')
    size = sum(count*(count-1)**i for i in range(depth))
    if (1 + size)*nr >= cap or (1 + size)*nr*nt > 250000:
        raise Ineligible('search_budget')
    result = np.zeros((size, depth), dtype=np.uint32)
    head, end = 0, count
    result[:count,0] = np.arange(1, count+1)
    for i in range(1, depth):
        previous = result[head:end,:i]
        children = np.repeat(previous, count-1, axis=0)
        new = np.tile(np.arange(1, count, dtype=np.uint32), len(previous))
        new += (new >= children[:,-1])
        head, end = end, end+len(new)
        result[head:end,:i] = children
        result[head:end,i] = new
    return result


def unfold(tx, rx, keys, chains, min_segment=.01):
    """Double precision image points before finite facet and occlusion checks.

    This is separate from the Dr.Jit image implementation. The geometric
    length cut is Sionna RT 2.1's MIN_SEGMENT_LENGTH in metres.
    """
    tx, rx = np.asarray(tx,float), np.asarray(rx,float)
    normals = np.array([[0.,0.,0.]]+[_normal(k) for k,_ in keys])
    offsets = np.array([0.]+[x for _,x in keys])
    current = np.tile(tx,(len(chains),1))
    images = []
    for code in chains.T:
        normal = normals[code]
        current += 2*(offsets[code]-(current*normal).sum(axis=1))[:,None]*normal
        images.append(current.copy())
    vertex = np.tile(rx,(len(chains),1))
    points = np.zeros((*chains.shape,3))
    valid = np.ones(len(chains),bool)
    for j in reversed(range(chains.shape[1])):
        code = chains[:,j]
        normal = normals[code]
        move = images[j]-vertex
        denom = (move*normal).sum(axis=1)
        t = np.divide(offsets[code]-(vertex*normal).sum(axis=1),denom,
                      out=np.zeros_like(denom),where=(code!=0)&(denom!=0))
        delta = t[:,None]*move
        valid &= (code==0) | ((t>0)&(t<1)&(np.linalg.norm(delta,axis=1)>min_segment))
        vertex += delta
        points[:,j] = vertex
    valid &= np.linalg.norm(tx-vertex,axis=1)>min_segment
    return [points[i,:np.count_nonzero(chains[i])] for i in np.flatnonzero(valid)]


def _rectangles(occupied):
    """Coalesce identical contiguous cell runs on successive rows."""
    # The sentinel row closes every open rectangle, including the last.
    opened = {}
    for j in range(len(occupied) + 1):
        spans = set()
        if j < len(occupied):
            ends = np.flatnonzero(np.diff(occupied[j], prepend=False, append=False))
            spans = set(map(tuple, ends.reshape(-1, 2)))
        for start, end in sorted(opened.keys() - spans):
            yield start, end, opened.pop((start, end)), j
        for span in spans - opened.keys():
            opened[span] = j


def _cover(vertices, x0, x1, y0, y1):
    """Triangulate a rectangle without removing any boundary knot."""
    sides = (vertices[y0,x0:x1+1], vertices[y0:y1+1,x1],
             vertices[y1,x0:x1+1][::-1], vertices[y0:y1+1,x0][::-1])
    w, h = x1-x0, y1-y0
    if min(w,h)<3 or w*h<=w+h+3:
        rim = np.concatenate([side[:-1] for side in sides])
        centre = vertices[(y0+y1)//2, (x0+x1)//2]
        return np.column_stack((np.full_like(rim,centre),rim,np.roll(rim,-1)))
    # Keep long, narrow triangles in a strip at the boundary. Most rays
    # intersect the two large interior triangles, not overlapping fan boxes.
    a,b,c,d = (vertices[y0+1,x0+1],vertices[y0+1,x1-1],
               vertices[y1-1,x1-1],vertices[y1-1,x0+1])
    blocks = [np.array([(a,b,c),(a,c,d)],dtype=vertices.dtype)]
    for side,left,right in zip(sides,(a,b,c,d),(b,c,d,a)):
        half = len(side)//2
        centres = np.full_like(side[:-1],left)
        centres[half:] = right
        blocks.append(np.column_stack((centres,side[:-1],side[1:])))
        blocks.append(np.array([[side[half],right,left]],dtype=vertices.dtype))
    return np.concatenate(blocks)


def _patch(xyz, tris, axis, sign, uses):
    """Return kept face mask and new triangles, or leave ambiguous groups alone."""
    ids, inverse = np.unique(tris, return_inverse=True)
    u, v = (axis + 1) % 3, (axis + 2) % 3
    xs, x = np.unique(xyz[ids, u], return_inverse=True)
    ys, y = np.unique(xyz[ids, v], return_inverse=True)
    w, h = len(xs)-1, len(ys)-1
    # Limit both the grid allocation and Python iteration for sparse inputs.
    if min(w, h) < 2 or (w+1)*(h+1) > 4*len(ids):
        return None
    if len(np.unique(y*(w+1)+x)) != len(ids):
        return None  # coincident but separate vertices, do not weld seams
    local = inverse.reshape(-1, 3)
    a, b = x[local], y[local]
    if np.any(np.ptp(a, axis=1) != 1) or np.any(np.ptp(b, axis=1) != 1):
        return None
    cell = b.min(axis=1)*w + a.min(axis=1)
    occupied, counts = np.unique(cell, return_counts=True)
    if np.any(counts != 2):
        return None
    # Each cell needs two complementary triangles, not just the right area.
    order = np.argsort(cell, kind='stable')
    omitted = 6 - ((a % 2) + 2*(b % 2)).sum(axis=1)
    if np.any(omitted[order].reshape(-1, 2).sum(axis=1) != 3):
        return None
    vertices = np.full((h+1, w+1), -1, dtype=tris.dtype)
    vertices[y, x] = ids
    safe = np.zeros(h*w, bool)
    safe[occupied] = True
    # A vertex referenced outside this sheet (another material or a crease)
    # must not disappear. Retain all cells touching it, even in the interior.
    shared = uses[ids] != np.bincount(local.ravel(), minlength=len(ids))
    safe[cell[shared[local].any(axis=1)]] = False
    replaced = np.zeros((h, w), bool)
    fans = []
    for x0, x1, y0, y1 in _rectangles(safe.reshape(h, w)):
        if min(x1-x0, y1-y0) < 2 or (x1-x0)*(y1-y0) <= x1-x0+y1-y0:
            continue
        patch = _cover(vertices,x0,x1,y0,y1)
        fans.append(patch if sign>0 else patch[:,::-1])
        replaced[y0:y1, x0:x1] = True
    if not fans:
        return None
    return replaced.ravel()[cell], fans


def reduce_panels(xyz, faces, slots):
    """Preserve oriented support and slots of panels on a rectangular projection.

    Coordinates must be the final float32 positions, *after* world transforms.
    There is deliberately no distance/angle tolerance or vertex snapping.
    Input is the nondegenerate triangle list produced by exporter.bake().
    """
    if len(faces) < 12:
        return faces, slots
    p, q, r = xyz[faces.T]
    constant = (p == q) & (q == r)
    axial = constant.sum(axis=1) == 1
    chosen = np.flatnonzero(axial)
    codes = np.zeros(len(faces),dtype=np.int32)
    sloped = np.flatnonzero(~axial)
    if len(sloped)>=12:
        # Oblique groups still have to pass all rectangular-cell tests in
        # projection. A curved mesh with many planes is retained as-is.
        try:
            groups = _oblique(xyz,faces,sloped)
        except Ineligible:
            groups = {}
        for code,ids in enumerate(groups.values(),1):
            if len(ids)>=12:
                codes[ids] = code
        chosen = np.flatnonzero(axial | (codes!=0))
    if len(chosen) < 12:
        return faces, slots
    normal = np.cross(q[chosen].astype(float)-p[chosen], r[chosen].astype(float)-p[chosen])
    axes = np.abs(normal).argmax(axis=1)
    signs = np.sign(normal[np.arange(len(chosen)), axes])
    offsets = np.where(axial[chosen],p[chosen,axes],0.)
    keys = (slots[chosen], axes, offsets, signs, codes[chosen])
    order = np.lexsort(keys)
    changes = np.logical_or.reduce([np.diff(key[order])!=0 for key in keys])
    breaks = np.flatnonzero(changes)+1
    first = order[np.r_[0,breaks]]
    counts = np.diff(np.r_[0,breaks,len(chosen)])
    uses = np.bincount(faces.ravel(), minlength=len(xyz))
    keep = np.ones(len(faces), bool)
    added, materials = [], []
    ends = counts.cumsum()
    for i in np.flatnonzero(counts >= 12):
        k = first[i]
        if signs[k] == 0:
            continue
        indices = chosen[order[ends[i]-counts[i]:ends[i]]]
        result = _patch(xyz, faces[indices], int(axes[k]), signs[k], uses)
        if result is not None:
            removed, fans = result
            keep[indices[removed]] = False
            added.extend(fans)
            materials.extend(np.full(len(fan), slots[chosen[k]], slots.dtype) for fan in fans)
    if not added:
        return faces, slots
    return np.concatenate([faces[keep], *added]), np.concatenate([slots[keep], *materials])
