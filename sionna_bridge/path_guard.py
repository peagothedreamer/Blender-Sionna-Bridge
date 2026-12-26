# SPDX-License-Identifier: GPL-3.0-or-later
"""Sufficient, zero-change certificate for edits to opaque triangle soups.

Only direct rays and one specular bounce between fixed point terminals are
covered. All other geometry, material parameters and terminals must stay fixed.
This certifies ideal paths, not finite-sample ray discovery or floating-point
agreement between solver runs. Multiple accepted edits to disjoint originals
compose: no edit can introduce a reflector, and we protect even *occluded*
reference paths. Never combine an unchecked edit with this guarantee.
"""
import numpy as np


_MAX_LINKS = 2048
_MAX_WORK = 2_000_000
_MAX_REFLECTORS = 65536
_CHUNK = 8192
# A tiny mesh still incurs fixed NumPy setup costs for each link.
_BLOCK_COST = 64


class _Unknown(Exception):
    pass


# Closed intervals in IEEE binary64. Each elementary operation gets its
# own outward rounding step. No dot/reduction with unspecified rounding.
def _out(lo, hi):
    return np.nextafter(lo, -np.inf), np.nextafter(hi, np.inf)


def _add(a, b):
    return _out(a[0] + b[0], a[1] + b[1])


def _sub(a, b):
    return _out(a[0] - b[1], a[1] - b[0])


def _mul(a, b):
    p, q = a[0]*b[0], a[0]*b[1]
    r, s = a[1]*b[0], a[1]*b[1]
    return _out(np.minimum(np.minimum(p, q), np.minimum(r, s)),
                np.maximum(np.maximum(p, q), np.maximum(r, s)))


def _dot(a, b):
    lo, hi = _mul(a, b)
    return _add(_add((lo[:, :1], hi[:, :1]), (lo[:, 1:2], hi[:, 1:2])),
                (lo[:, 2:], hi[:, 2:]))


def _cross(a, b):
    def rotate(x, k):
        return tuple(np.roll(i, k, axis=1) for i in x)
    return _sub(_mul(rotate(a, -1), rotate(b, 1)),
                _mul(rotate(a, 1), rotate(b, -1)))


def _coords(values):
    # Include the positions both before and after export/solver float32 casts.
    x = np.asarray(values, dtype=np.float64)
    with np.errstate(over='ignore'):
        y = x.astype(np.float32).astype(np.float64)
    if not np.isfinite(y).all():
        raise _Unknown('invalid_geometry')
    return np.minimum(x, y), np.maximum(x, y)


def _hull(a, b):
    return np.minimum(a[0], b[0]), np.maximum(a[1], b[1])


def _overlap(a, b):
    return np.all((a[0] <= b[1]) & (b[0] <= a[1]), axis=-1)


def _mirrors(vertices, tx, rx):
    """Enclose all possible reflection points, including triangle boundaries."""
    a, b, c = vertices
    n = _cross(_sub(b, a), _sub(c, a))
    norm2 = _dot(n, n)
    if np.any(norm2[0] <= 0):
        raise _Unknown('degenerate_triangle')
    inv = _out(1. / norm2[1], 1. / norm2[0])
    s, r = _dot(n, _sub(tx, a)), _dot(n, _sub(rx, a))
    opposite = ((s[0] > 0) & (r[1] < 0)) | ((s[1] < 0) & (r[0] > 0))

    # A reflection is on the segment joining both terminals' orthogonal
    # projections. The exact division ratio is |s| : |r|. Use the entire
    # segment for an ambiguous grazing ray, never divide by an uncertain zero.
    p = _sub(tx, _mul(n, _mul(s, inv)))
    q = _sub(rx, _mul(n, _mul(r, inv)))
    lo, hi = _hull(p, q)
    total = _add(s, r)
    regular = ((total[0] > 0) | (total[1] < 0)).ravel()
    if regular.any():
        t = _out(1. / total[1][regular], 1. / total[0][regular])
        weighted = _add(_mul(p, r), _mul(q, s))
        point = _mul((weighted[0][regular], weighted[1][regular]), t)
        lo[regular] = np.maximum(lo[regular], point[0])
        hi[regular] = np.minimum(hi[regular], point[1])
    box = _hull(a, _hull(b, c))
    lo, hi = np.maximum(box[0], lo), np.minimum(box[1], hi)
    possible = ~opposite.ravel() & np.all(lo <= hi, axis=1)
    return lo[possible], hi[possible]


def _blocks(xyz, tri):
    xyz, tri = np.asarray(xyz), np.asarray(tri)
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.dtype.kind not in 'fiu'
            or tri.ndim != 2 or tri.shape[1] != 3 or tri.dtype.kind not in 'iu'
            or tri.size and (tri.min() < 0 or tri.max() >= len(xyz))):
        raise _Unknown('invalid_geometry')
    for start in range(0, len(tri), _CHUNK):
        yield tuple(_coords(xyz[i]) for i in tri[start:start+_CHUNK].T)


class _Guard:
    def __init__(self, nodes):
        txs = [n for n in nodes if n['role'] == 'TX']
        rxs = [n for n in nodes if n['role'] == 'RX']
        self.links = []
        self.work = _MAX_WORK
        self.error = None
        if not txs or not rxs:
            self.error = 'missing_terminals'
        elif len(txs)*len(rxs) > _MAX_LINKS:
            self.error = 'budget_exceeded'
        else:
            self.links = [(t['label'], r['label']) for t in txs for r in rxs]
            try:
                def position(n):
                    if np.shape(n['position']) != (3,):
                        raise _Unknown('invalid_geometry')
                    return _coords(n['position'])
                self.points = [(position(t), position(r)) for t in txs for r in rxs]
                if any(_overlap(t, r) for t, r in self.points):
                    self.error = 'coincident_terminals'
            except _Unknown as exc:
                self.error = str(exc)

    def _charge(self, cost):
        self.work -= cost
        if self.work < 0:
            raise _Unknown('budget_exceeded')

    def _prepare(self, meshes):
        # Do not discard blocked rays: simultaneous edits could unblock them.
        boxes = [[] for _ in self.links]
        count = 0
        for xyz, tri in meshes:
            self._charge((len(tri)+_BLOCK_COST)*len(self.links))
            for vertices in _blocks(xyz, tri):
                for i, (tx, rx) in enumerate(self.points):
                    p = _mirrors(vertices, tx, rx)
                    if len(p[0]):
                        count += len(p[0])
                        if count > _MAX_REFLECTORS:
                            raise _Unknown('budget_exceeded')
                        boxes[i].extend((_hull(tx, p), _hull(rx, p)))
        self.legs = [tuple(np.concatenate(side) for side in zip(*parts))
                     if parts else None for parts in boxes]

    def _edit(self, xyz, tri, affected, is_new):
        self._charge((len(tri)+_BLOCK_COST)*len(self.links))
        for vertices in _blocks(xyz, tri):
            box = _hull(vertices[0], _hull(vertices[1], vertices[2]))
            bounds = box[0].min(axis=0), box[1].max(axis=0)
            for i, (tx, rx) in enumerate(self.points):
                if i in affected:
                    continue
                if self.legs[i] is not None:
                    self._charge(1 + len(self.legs[i][0])//32)
                if _overlap(bounds, _hull(tx, rx)):
                    affected[i] = 'direct_path'
                elif self.legs[i] is not None and _overlap(bounds, self.legs[i]).any():
                    # An original reflector always touches its own path box.
                    affected[i] = 'reflection_path'
                elif is_new and len(_mirrors(vertices, tx, rx)[0]):
                    affected[i] = 'possible_new_reflection'

    def check(self, xyz, tri, other_xyz, other_tri):
        """Check replacement of one complete reference object (or patch)."""
        error = self.error
        affected = {}
        if not error:
            try:
                with np.errstate(over='raise', invalid='raise', divide='raise', under='ignore'):
                    self._edit(xyz, tri, affected, False)
                    self._edit(other_xyz, other_tri, affected, True)
            except (_Unknown, FloatingPointError) as exc:
                error = str(exc) if isinstance(exc, _Unknown) else 'numeric_range'
        links = self.links or [('*', '*')]
        issues = [dict(tx=t, rx=r, reason=error or affected[i])
                  for i, (t, r) in enumerate(links) if error or i in affected]
        return dict(safe=not issues, affected=issues)


def prepare(meshes, nodes):
    """Index every original triangle before checking any candidate changes.

    Supply all exported (xyz, tri) pairs and exporter node dictionaries in
    the same coordinate system. Budget limits are shared by all calls.
    """
    with np.errstate(over='raise', invalid='raise', divide='raise', under='ignore'):
        guard = _Guard(list(nodes))
        if not guard.error:
            try:
                guard._prepare(meshes)
            except (_Unknown, FloatingPointError) as exc:
                guard.error = str(exc) if isinstance(exc, _Unknown) else 'numeric_range'
    return guard
