# SPDX-License-Identifier: GPL-3.0-or-later
"""Screen-space station label placement. Units are device pixels, never metres."""
from dataclasses import dataclass
from math import floor
import re


def caption(role, name):
    """Use the original suffix for numbered stations. Keep custom names intact."""
    if name.casefold() == role.casefold():
        return role
    prefix = re.fullmatch(role[0] + r'X?[\s_.-]*(\d+)', name, re.I)
    return role + ' ' + (prefix.group(1) if prefix else name)


@dataclass(frozen=True)
class Site:
    name: str
    role: str
    x: float
    y: float
    # 0 is a path endpoint, then selected objects, TX, RX.
    priority: int
    radius: float


def order(site):
    return site.priority, site.role != 'TX', site.name


def intersects(a, b):
    return a[2] > b[0] and b[2] > a[0] and a[3] > b[1] and b[3] > a[1]


class Occupancy:
    def __init__(self, size):
        self.size = max(1., size)
        self.cells = {}

    def keys(self, r):
        for i in range(floor(r[0]/self.size), floor(r[2]/self.size)+1):
            for j in range(floor(r[1]/self.size), floor(r[3]/self.size)+1):
                yield i, j

    def add(self, rect):
        for key in self.keys(rect):
            self.cells.setdefault(key, []).append(rect)

    def busy(self, rect):
        return any(intersects(rect, other) for key in self.keys(rect)
                   for other in self.cells.get(key, ()))


def arrange(sites, sizes, frame, scale=1., obstacles=(), headings=None):
    """Return labels that fit without moving any point or covering nearby sites."""
    left, bottom, right, top = frame
    occ = Occupancy(48*scale)
    for box in obstacles:
        occ.add(box)
    for site in sites:
        x, y, r = site.x, site.y, site.radius + 3*scale
        occ.add((x-r, y-r, x+r, y+r))
    result = {}
    pair = [p for p in sites if p.priority==0]
    if len(pair)==2:
        # Reserve the straight sightline for the projected ray, including against other labels.
        a,b=pair
        steps=max(1,round(max(abs(b.x-a.x),abs(b.y-a.y))/(6*scale)))
        pad=4*scale
        for i in range(steps+1):
            x,y=a.x+(b.x-a.x)*i/steps, a.y+(b.y-a.y)*i/steps
            occ.add((x-pad,y-pad,x+pad,y+pad))
    named=[p for p in sites if p.name in sizes]
    # Dense groups need their choice of side before an isolated neighbour.
    def density(p):
        d=min(((q.x-p.x)**2 + (q.y-p.y)**2 for q in named if q is not p), default=1.e12)
        return order(p)[:2], d, p.name
    for site in sorted(named, key=density):
        if site.name not in sizes:
            continue
        w, h = sizes[site.name]
        x, y = site.x, site.y
        if w > right-left or h > top-bottom:
            continue
        # Prefer short leaders and give TX/RX at the same screen point opposite sides.
        up = 1 if site.role == 'TX' else -1
        directions = ((1, 0), (-1, 0), (0, up), (0, -up),
                      (1, up), (-1, up), (1, -up), (-1, -up))
        # Put endpoint text on the outside of the link, leaving the ray between them visible.
        if site.priority==0 and len(pair)==2:
            other = pair[0] if site is pair[1] else pair[1]
            dx,dy = other.x-x,other.y-y
        elif headings and site.name in headings:
            dx,dy = headings[site.name]
        else:
            dx,dy = 0.,0.
        if dx or dy:
            directions = sorted(directions, key=lambda d:
                (d[0]*dx+d[1]*dy)/(1.85 if d[0] and d[1] else 1.))
        for extra in (0, 16, 34, 55, 79) if site.priority < 2 else (0, 12, 26, 42):
            offset = site.radius + (6+extra)*scale
            for dx, dy in directions:
                u = min(right-w, max(left, round(x+dx*(offset+w/2)-w/2)))
                v = min(top-h, max(bottom, round(y+dy*(offset+h/2)-h/2)))
                rect = u, v, u+w, v+h
                if occ.busy(rect):
                    continue
                # A leader through a neighbour's pin would misidentify that neighbour.
                a, b = max(u,min(x,u+w))-x, max(v,min(y,v+h))-y
                if any(leader_crosses(site,other,a,b,scale) for other in named):
                    continue
                result[site.name] = rect
                pad = 4*scale
                occ.add((u-pad, v-pad, u+w+pad, v+h+pad))
                break
            if site.name in result:
                break
    return result


def leader_crosses(site, other, dx, dy, scale):
    if other is site:
        return False
    x, y = other.x-site.x, other.y-site.y
    t = (x*dx+y*dy)/max(1.,dx*dx+dy*dy)
    # Coincident anchors can still be distinguished by their two separate labels.
    return 0<t<1 and (x-t*dx)**2+(y-t*dy)**2 < (other.radius+2*scale)**2
