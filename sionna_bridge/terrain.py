# SPDX-License-Identifier: GPL-3.0-or-later
"""Coarsen a single world-space XY height field with two-sided reflection checks."""
import numpy as np

MATCH_M = .001
MAX_ROUNDS = 5
MARGIN = 2.


def grid(xyz, faces):
    """Validate a complete upward triangulated grid. Return vertex and face indices."""
    if (xyz.ndim!=2 or xyz.shape[1]!=3 or not np.isfinite(xyz).all()
            or faces.ndim!=2 or faces.shape[1]!=3 or faces.dtype.kind not in 'iu'
            or not len(faces) or faces.min()<0 or faces.max()>=len(xyz)):
        raise ValueError('Invalid mesh')
    xs,x = np.unique(xyz[:,0],return_inverse=True)
    ys,y = np.unique(xyz[:,1],return_inverse=True)
    w,h = len(xs)-1,len(ys)-1
    ids = y*(w+1)+x
    if (min(h,w)<1 or len(xyz)!=(h+1)*(w+1) or len(np.unique(ids))!=len(ids)
            or len(faces)!=2*h*w):
        raise ValueError('Expected a single height on each point of a complete grid')
    a,b,c = xyz[faces.T].astype(float)
    if np.any(np.cross(b-a,c-a)[:,2]<=0):
        raise ValueError('Expected strictly upward faces')
    u,v = x[faces],y[faces]
    if np.any(np.ptp(u,axis=1)!=1) or np.any(np.ptp(v,axis=1)!=1):
        raise ValueError('Triangle crosses a cell boundary')
    cell = v.min(axis=1)*w+u.min(axis=1)
    order = np.argsort(cell,kind='stable')
    if not np.array_equal(cell[order],np.arange(w*h).repeat(2)):
        raise ValueError('Expected two triangles per cell')
    # With four corners numbered 0,1,2,3, omitted corners must be opposite.
    omitted = 6-((u%2)+2*(v%2)).sum(axis=1)
    if np.any(omitted[order].reshape(-1,2).sum(axis=1)!=3):
        raise ValueError('Overlapping cell triangles')
    return np.argsort(ids).reshape(h+1,w+1),order.reshape(h,w,2)


def reduce_grid(xyz, faces, keep, tolerance=.5, max_side=16):
    """Keep full protected cells. All output vertices belong to the source grid."""
    if keep.shape!=(len(faces),) or keep.dtype.kind!='b':
        raise ValueError('Expected one boolean per face')
    if not np.isfinite(tolerance) or tolerance<0 or max_side<2 or max_side & (max_side-1):
        raise ValueError('Invalid height tolerance or maximum block side')
    verts, cells = grid(xyz,faces)
    h,w = cells.shape[:2]
    locked = keep[cells].any(axis=2)
    points = xyz[verts].astype(float)
    xs,ys,z = points[0,:,0],points[:,0,1],points[:,:,2]
    corners = np.zeros_like(verts,dtype=bool)
    corners[[0,-1],:] = True
    corners[:,[0,-1]] = True
    leaves = []
    unchanged = np.zeros_like(locked)

    def visit(i,j,n):
        if i>=h or j>=w:
            return
        if n==1:
            unchanged[i,j] = True
            corners[i:i+2,j:j+2] = True
            return
        if i+n<=h and j+n<=w and not locked[i:i+n,j:j+n].any():
            block = z[i:i+n+1,j:j+n+1]
            sx = np.mean(block[:,-1]-block[:,0])/(xs[j+n]-xs[j])
            sy = np.mean(block[-1,:]-block[0,:])/(ys[i+n]-ys[i])
            # After subtraction of one affine function, both piecewise-linear
            # surfaces stay inside the same interval of vertex residuals.
            residual = block-(xs[j:j+n+1]-xs[j])*sx-(ys[i:i+n+1,None]-ys[i])*sy
            bound = float(np.ptp(residual))
            if bound<=tolerance:
                leaves.append((i,j,n,bound))
                corners[i:i+n+1:n,j:j+n+1:n] = True
                return
        for y in (i,i+n//2):
            for x in (j,j+n//2):
                visit(y,x,n//2)

    for i in range(0,h,max_side):
        for j in range(0,w,max_side):
            visit(i,j,max_side)
    # Walk the same set of knots on each side of a shared edge, in reverse order.
    # Each fan centre lies strictly inside its rectangle, even for irregular spacing.
    output = faces[cells[unchanged].ravel()].tolist()
    for i,j,n,_ in leaves:
        t = i+n
        r = j+n
        centre = verts[i+n//2,j+n//2]
        rim = ([verts[i,x] for x in range(j,r) if corners[i,x]] +
               [verts[y,r] for y in range(i,t) if corners[y,r]] +
               [verts[t,x] for x in range(r,j,-1) if corners[t,x]] +
               [verts[y,j] for y in range(t,i,-1) if corners[y,j]])
        output.extend((centre,a,b) for a,b in zip(rim,rim[1:]+rim[:1]))
    result = np.asarray(output,dtype=faces.dtype)
    if len(result)>len(faces):
        raise ValueError('Refusing to increase triangle count')
    stats = dict(protected_faces=int(keep.sum()),protected_cells=int(locked.sum()),
                 original_cells=int(unchanged.sum()),fan_blocks=len(leaves),
                 height_bound_m=max((row[3] for row in leaves),default=0.0))
    return result,stats


def mirror_points(ground,tx,rx):
    """All same-side specular points on upward faces, prior to testing visibility."""
    a,b,c = ground.transpose(1,0,2)
    u,v = b-a,c-a
    normal = np.cross(u,v)
    normal /= np.linalg.norm(normal,axis=1)[:,None]
    dot = lambda p,q: np.sum(p*q,axis=1)
    dt,dr = dot(tx-a,normal),dot(rx-a,normal)
    valid = (dt>0)&(dr>0)
    mirrored = tx-2*dt[:,None]*normal
    w = np.divide(dt,dt+dr,out=np.zeros_like(dt),where=valid)
    points = mirrored+w[:,None]*(rx-mirrored)
    for start,end in ((a,b),(b,c),(c,a)):
        valid &= dot(np.cross(end-start,points-start),normal)>=-1e-9
    return points[valid]


def intersects(lo, hi, a, b):
    """Conservative slab intersection, including zero-length station probes."""
    start = np.zeros(len(lo))
    stop = np.ones(len(lo))
    valid = np.ones(len(lo), dtype=bool)
    for axis, step in enumerate(np.subtract(b, a)):
        lower = lo[:,axis] - a[axis]
        upper = hi[:,axis] - a[axis]
        if abs(step) < 1e-12:
            valid &= (lower <= 0) & (upper >= 0)
        else:
            t, u = lower/step, upper/step
            start = np.maximum(start, np.minimum(t, u))
            stop = np.minimum(stop, np.maximum(t, u))
    return valid & (stop >= start)


def unmatched(a,b,tolerance=MATCH_M):
    """Maximum cardinality within tolerance. Never match two points to one."""
    choices = []
    for p in a:
        distances = [(float(np.linalg.norm(np.subtract(p,q))),j) for j,q in enumerate(b)]
        choices.append([j for d,j in sorted(distances) if d<=tolerance])
    owner = {}

    def assign(i,seen):
        for j in choices[i]:
            if j not in seen:
                seen.add(j)
                if j not in owner or assign(owner[j],seen):
                    owner[j] = i
                    return True
        return False

    for i in range(len(a)):
        assign(i,set())
    used = set(owner.values())
    return ([p for i,p in enumerate(a) if i not in used],
            [p for j,p in enumerate(b) if j not in owner])


def trace_check(expected, tx, rx, cap, counts, valid, events, vertices):
    """Compare every valid first-order interaction, including paths outside the preview."""
    keys = {(t,r) for t in tx for r in rx}
    points = {(item['tx'],item['rx']):item['points'] for item in expected}
    if (not keys or len(keys)!=len(tx)*len(rx) or len(points)!=len(expected)
            or keys!=points.keys() or len(counts)!=len(tx) or cap<1
            or any(type(c)!=int or not 0<=c<=cap for c in counts)):
        raise ValueError('Incomplete reflection or candidate evidence')
    if (valid.dtype!=np.bool_ or valid.ndim!=3 or valid.shape[:2]!=(len(rx),len(tx))
            or events.ndim!=4 or events.shape[0]<1 or events.shape[1:]!=valid.shape
            or vertices.shape!=(*events.shape,3) or not np.isin(events,[0,1]).all()):
        raise ValueError('Expected labelled specular paths')
    tolerance = .01
    saturated = [t for t,c in zip(tx,counts) if c==cap]
    missing,extra = [],[]
    for j,r in enumerate(rx):
        for i,t in enumerate(tx):
            wanted = points[t,r]
            if len(wanted) and (np.shape(wanted)!=(len(wanted),3) or not np.isfinite(wanted).all()):
                raise ValueError('Invalid mirror point')
            hit = events[:,j,i,:]==1
            first = valid[j,i] & (hit.sum(axis=0)==1)
            observed = vertices[:,j,i,:,:][hit & first]
            if not np.isfinite(observed).all():
                raise ValueError('Invalid reflection point')
            left,right = unmatched(wanted,observed,tolerance)
            for target,diff in ((missing,left),(extra,right)):
                if diff:
                    target.append(dict(tx=t,rx=r,count=len(diff)))
    issues = [key for key,value in (('capacity',saturated),('missing',missing),('extra',extra)) if value]
    return dict(issues=issues,cap=cap,stored=dict(zip(tx,counts)),saturated=saturated,
                tolerance_m=tolerance,missing=missing,extra=extra)


def compare_points(reference,trial):
    if set(reference)!=set(trial):
        raise ValueError('Different radio pairs')
    result = dict(missing=[],added=[])
    for link in sorted(reference):
        missing,added = unmatched(reference[link],trial[link])
        for key,points in [('missing',missing),('added',added)]:
            result[key].extend(dict(link=link,point=p) for p in points)
    return result


def repair_mask(mask,lo,hi,diff,include_added):
    """Freeze full-resolution triangles near mismatched XY locations, even if Z moved."""
    out = mask.copy()
    targets = diff['missing']+(diff['added'] if include_added else [])
    for item in targets:
        x,y,_ = item['point']
        out |= (lo[:,0]<=x)&(hi[:,0]>=x)&(lo[:,1]<=y)&(hi[:,1]>=y)
    return out
