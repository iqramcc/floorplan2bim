"""Skeleton-graph wall fitting: one straight constant-width run per wall segment.

A connected wall network is skeletonized into a graph. Each branch is split into
straight pieces (RDP), and every piece is fitted by regression over transverse
sections: the midpoint of the two edges at each section gives a robust centreline,
and the median section width gives the thickness. Collinear pieces on both sides
of a junction are merged, adjoining runs are extended to meet at junctions or
mitred at bends, and the wall is rebuilt from parallel edges.

Unlike `primitive_fit.fit_line` this works on junction networks, and it accepts an
edge moving up to half the local thickness (heatmap boundaries are uncertain by
about that much). Small closed holes (< 3 t^2) are treated as mask artefacts and
filled; open channels are never bridged. Source material that no run explains is
kept as raw pieces. Everything abstains by returning None, and `fit_walls` then
falls back to `src.wall_runs.fit_wall_runs`.

FP_WALL_FIT=baseline disables this module (for ablation).
"""
import logging
import os
from collections import defaultdict

import cv2
import numpy as np
import shapely
from scipy.ndimage import (binary_dilation, center_of_mass, convolve,
                           distance_transform_edt, find_objects, label, map_coordinates)
from scipy.optimize import least_squares
from shapely.geometry import Point, Polygon, shape
from shapely.ops import unary_union
from skimage.morphology import skeletonize

from src import thresholds
from src.polygon_parts import solid_parts

log = logging.getLogger(__name__)

EDGE_TOL_FRAC = thresholds.value('wall_graph_fit.EDGE_TOL_FRAC', .5,
    'x local thickness: how far a fitted run edge may move from the source edge (clamped 1-4 px)')
HOLE_FILL_T2 = thresholds.value('wall_graph_fit.HOLE_FILL_T2', 3.,
    't^2: closed holes smaller than this are mask artefacts and filled')
AXIS_SNAP_DEG = thresholds.value('wall_graph_fit.AXIS_SNAP_DEG', 3.,
    'deg: runs this close to 0/90 are made exactly axis-aligned')
MIN_RUN_T = thresholds.value('wall_graph_fit.MIN_RUN_T', 1.5,
    'x thickness: shorter runs are not fitted')
RUN_INSIDE_MIN = thresholds.value('wall_graph_fit.RUN_INSIDE_MIN', .75,
    'share of a fitted run rectangle that must lie inside the source wall', high=1.)
RUN_OUTSIDE_MAX = thresholds.value('wall_graph_fit.RUN_OUTSIDE_MAX', .03,
    'share of a fitted run rectangle allowed beyond the edge-tolerance zone')
RDP_EPS_T = thresholds.value('wall_graph_fit.RDP_EPS_T', .3,
    'x local thickness: Douglas-Peucker epsilon that splits a skeleton branch into straight pieces (min 1.5 px)')
_N8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
_ONES3 = np.ones((3, 3))
STEP = .5                # transverse sampling step, native px


HAIRLINE_CLEARANCE = 1e-6  # a boundary feature narrower than this (px) is float noise, not material
HAIRLINE_AREA = 1e-2       # repair is accepted only if it moves under this much area (px^2)
METRE_SCALE = .01          # px -> m of the IFC export (`BIMPipeline(scale=.01)`); only used to detect fragility


def _in_metres(geometry, height):
    """The export's pixel -> metre float transform, (x*scale, (H - y)*scale)."""
    return shapely.transform(geometry, lambda xy: np.column_stack(
        [xy[:, 0]*METRE_SCALE, (height-xy[:, 1])*METRE_SCALE]))


def _despike_ring(coords):
    """Return (ring, changed) with zero-width spikes removed from an open ring.

    A spike is ...A -> B, C -> D... with B and C within HAIRLINE_CLEARANCE of each other
    and edges AB, CD antiparallel: the ring runs out to B/C and straight back, enclosing
    ~0 area. Dropping B and C joins A to D, which lies on the same line.
    """
    c = [tuple(p) for p in coords]
    changed, again = False, True
    while again and len(c) > 4:
        again = False
        n = len(c)
        for k in range(n):
            a, b, cc, d = c[k-1], c[k], c[(k+1) % n], c[(k+2) % n]
            if not 0. <= np.hypot(b[0]-cc[0], b[1]-cc[1]) < HAIRLINE_CLEARANCE:
                continue
            v1, v2 = (b[0]-a[0], b[1]-a[1]), (d[0]-cc[0], d[1]-cc[1])
            l1, l2 = np.hypot(*v1), np.hypot(*v2)
            if l1 > 1e-3 and l2 > 1e-3 and (v1[0]*v2[0]+v1[1]*v2[1])/(l1*l2) < -.99999:
                c, changed, again = [p for i, p in enumerate(c) if i not in (k, (k+1) % n)], True, True
                break
    return (c, True) if changed else (list(coords), False)


def remove_hairlines(geometry, height=None):
    """Repair zero-width spikes/slits that make a wall envelope invalid in metres.

    `source.difference(covered)` leaves ~1e-9 px wide strips where a fitted run edge
    differs from the source edge by float error (e.g. x=950.9999999960563 against 951).
    Such a remainder is valid in pixels but self-touches after the export's pixel-to-metre
    float transform ("Invalid wall host geometry"). Only a geometry that is *invalid after
    that transform* is touched; every other geometry is returned as the same object, so
    output stays bit-identical for plans without the defect. Repair, in order:
    1. drop spike vertices (area-neutral, same polygon, no topology change);
    2. snap to a HAIRLINE_CLEARANCE grid with valid topology (may split a pinched ring in two).
    A repair is accepted only if the result is valid in pixels and metres and moves less than
    HAIRLINE_AREA px^2; otherwise the input is returned (the exporter's snap is the net).
    """
    if geometry.is_empty or geometry.geom_type != 'Polygon':
        return geometry
    h = height if height is not None else np.ceil(geometry.bounds[3])
    if _in_metres(geometry, h).is_valid:
        return geometry

    def acceptable(fixed):
        return (not fixed.is_empty and fixed.is_valid and _in_metres(fixed, h).is_valid
                and fixed.symmetric_difference(geometry).area < HAIRLINE_AREA)
    shell, changed = _despike_ring(list(geometry.exterior.coords)[:-1])
    holes = []
    for ring in geometry.interiors:
        hole, hole_changed = _despike_ring(list(ring.coords)[:-1])
        holes.append(hole)
        changed |= hole_changed
    if changed:
        spiked = Polygon(shell, holes)
        if acceptable(spiked):
            return spiked
    snapped = shapely.set_precision(geometry, HAIRLINE_CLEARANCE)
    return snapped if acceptable(snapped) else geometry


def _abstain(reason):
    log.debug('graph fit abstains: %s', reason)


def _parts(g):
    if g.is_empty:
        return []
    if g.geom_type == 'Polygon':
        return [g]
    return [p for p in getattr(g, 'geoms', []) if p.geom_type == 'Polygon' and not p.is_empty]


class _Raster:
    """Pixel-centre raster of a polygon: pixel (r, c) is at (x0+c+.5, y0+r+.5)."""

    def __init__(self, source, pad=3):
        x0, y0, x1, y1 = source.bounds
        self.x0, self.y0 = int(np.floor(x0))-pad, int(np.floor(y0))-pad
        w, h = int(np.ceil(x1))-self.x0+pad, int(np.ceil(y1))-self.y0+pad
        mask = np.zeros((h, w), np.uint8)

        def ring(r):
            return np.rint((np.asarray(r.coords)-[self.x0+.5, self.y0+.5])*256).astype(np.int32)
        # fillPoly also fills pixels whose centre lies exactly on an edge, which
        # adds a pixel of width to mask-derived polygons (edges on pixel
        # boundaries). A sub-pixel inward offset breaks those ties.
        inner = source.buffer(-.02, join_style=2)
        for p in _parts(inner if not inner.is_empty else source):
            cv2.fillPoly(mask, [ring(p.exterior)], 1, shift=8)
            for hole in p.interiors:
                cv2.fillPoly(mask, [ring(hole)], 0, shift=8)
        self.mask = mask.astype(bool)
        self.occ = mask.astype(np.float32)
        self.dt = distance_transform_edt(self.mask)

    def to_xy(self, rc):
        rc = np.asarray(rc, float)
        return np.c_[rc[:, 1]+self.x0+.5, rc[:, 0]+self.y0+.5]

    def sample(self, xy):
        xy = np.asarray(xy, float)
        return map_coordinates(self.occ, [xy[..., 1]-self.y0-.5, xy[..., 0]-self.x0-.5],
                               order=1, mode='constant', cval=0.)

    def width_at(self, rc):
        return 2*float(np.median(self.dt[rc[:, 0], rc[:, 1]]))


def _rdp(P, eps):
    keep = np.zeros(len(P), bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(P)-1)]
    while stack:
        a, b = stack.pop()
        if b <= a+1:
            continue
        d = P[b]-P[a]
        length = np.hypot(*d)
        seg = P[a+1:b]
        dist = (np.hypot(*(seg-P[a]).T) if length < 1e-9 else
                np.abs(d[0]*(seg[:, 1]-P[a][1])-d[1]*(seg[:, 0]-P[a][0]))/length)
        i = int(np.argmax(dist))
        if dist[i] > eps:
            k = a+1+i
            keep[k] = True
            stack += [(a, k), (k, b)]
    return np.flatnonzero(keep)


def _order(pixels):
    """Walk a one-pixel-wide branch from an endpoint to the other."""
    pixels = set(map(tuple, pixels))

    def neighbours(p):
        return [(p[0]+dy, p[1]+dx) for dy, dx in _N8 if (p[0]+dy, p[1]+dx) in pixels]
    ends = [p for p in pixels if len(neighbours(p)) <= 1]
    cur = min(ends) if ends else min(pixels)
    path, seen = [cur], {cur}
    while True:
        options = [q for q in neighbours(cur) if q not in seen]
        if not options:
            return np.asarray(path)
        cur = min(options, key=lambda q: abs(q[0]-cur[0])+abs(q[1]-cur[1]))
        path.append(cur)
        seen.add(cur)


def _length(P):
    return float(np.sum(np.hypot(*np.diff(P, axis=0).T))) if len(P) > 1 else 0.


def _branches(raster, skeleton):
    """Return (branches, node_xy). A branch is {pts (x,y), rc, ends: [node|None]*2}."""
    nb = convolve(skeleton.astype(np.uint8), np.ones((3, 3), np.uint8), mode='constant')-skeleton
    junction = skeleton & (nb >= 3)
    grown = binary_dilation(junction, _ONES3)
    jlab, jn = label(grown, _ONES3)
    node_xy = {}
    if jn:
        com = center_of_mass(grown, jlab, range(1, jn+1))
        for i, (r, c) in enumerate(com, 1):
            node_xy[i] = raster.to_xy([[r, c]])[0]
    blab, bn = label(skeleton & ~grown, _ONES3)
    out = []
    for b, sl in enumerate(find_objects(blab), 1):
        rows, cols = np.nonzero(blab[sl] == b)
        rc = _order(np.c_[rows+sl[0].start, cols+sl[1].start])
        ends = []
        for r, c in (rc[0], rc[-1]):
            near = jlab[max(r-1, 0):r+2, max(c-1, 0):c+2]
            near = near[near > 0]
            ends.append(int(np.bincount(near).argmax()) if len(near) else None)
        out.append(dict(rc=rc, pts=raster.to_xy(rc), ends=ends))
    return out, node_xy


def _prune_and_join(raster, branches, node_xy):
    """Clean the skeleton graph until stable: drop spurs from edge noise,
    contract short links between junction nodes (an X crossing of thick bands
    skeletonizes to two nearby nodes), and join branches at degree-2 nodes."""
    def degrees():
        deg = defaultdict(int)
        for b in branches:
            for n in b['ends']:
                if n is not None:
                    deg[n] += 1
        return deg

    def prune_spur():
        deg = degrees()
        for b in branches:
            free = [n is None or deg[n] <= 1 for n in b['ends']]
            tiny = _length(b['pts']) < 1.5*raster.width_at(b['rc'])
            if tiny and (free.count(True) == 1 or b['ends'][0] is not None and b['ends'][0] == b['ends'][1]):
                branches[:] = [x for x in branches if x is not b]
                return True

    def contract_link():
        for b in branches:
            n0, n1 = b['ends']
            if (n0 is not None and n1 is not None and n0 != n1
                    and _length(b['pts']) < 2*raster.width_at(b['rc'])):
                node_xy[n0] = (node_xy[n0]+node_xy[n1])/2
                branches[:] = [x for x in branches if x is not b]
                for x in branches:
                    x['ends'] = [n0 if n == n1 else n for n in x['ends']]
                return True

    def join_degree_two():
        for n, dg in degrees().items():
            inc = [(b, i) for b in branches for i in (0, 1) if b['ends'][i] == n]
            if dg == 2 and inc[0][0] is not inc[1][0]:
                (a, ia), (b, ib) = inc
                pa, ra, ea = (a['pts'], a['rc'], a['ends']) if ia == 1 else (
                    a['pts'][::-1], a['rc'][::-1], a['ends'][::-1])
                pb, rb, eb = (b['pts'], b['rc'], b['ends']) if ib == 0 else (
                    b['pts'][::-1], b['rc'][::-1], b['ends'][::-1])
                branches[:] = [x for x in branches if x is not a and x is not b]
                branches.append(dict(pts=np.r_[pa, [node_xy[n]], pb], rc=np.r_[ra, rb],
                                     ends=[ea[0], eb[1]]))
                return True

    while prune_spur() or contract_link() or join_degree_two():
        pass
    deg = degrees()
    for b in branches:  # a node left with one branch is just a free end
        b['ends'] = [n if n is not None and deg[n] >= 3 else None for n in b['ends']]
    return branches


class _Run:
    """A straight constant-width run: centreline point c, unit direction d, width t."""

    def __init__(self, c, d, t, pts, ends):
        self.c, self.d, self.t, self.pts, self.ends = c, d, t, pts, list(ends)
        self.u = [0., 0.]

    @property
    def n(self):
        return np.array([-self.d[1], self.d[0]])

    def project(self, xy):
        return float(np.dot(np.asarray(xy)-self.c, self.d))

    def point(self, u):
        return self.c+u*self.d


def _fit_run(raster, pts, t0, ends, trim_ends, axis=None):
    """Regress the midpoints of the two edges at transverse sections."""
    if len(pts) < 3:
        return _abstain('run: too few points')
    centre = pts.mean(axis=0)
    d = np.linalg.svd(pts-centre, full_matrices=False)[2][0] if axis is None else np.asarray(axis, float)
    if np.dot(d, pts[-1]-pts[0]) < 0:
        d = -d
    run = _Run(centre, d, t0, pts, ends)
    t = t0
    for _ in range(3):
        u = (pts-run.c)@run.d
        trim = [.5*t if trim_ends[0] else 0., .5*t if trim_ends[1] else 0.]
        lo, hi = u.min()+trim[0], u.max()-trim[1]
        if hi-lo < 2:
            return _abstain('run: too short after trimming')
        count = int(min(120, max(8, hi-lo)))
        us = np.linspace(lo, hi, count)
        K = int(np.ceil((.75*t+4)/STEP))
        vs = np.arange(-K, K+1)*STEP
        grid = run.c+us[:, None, None]*run.d+vs[None, :, None]*run.n
        prof = raster.sample(grid)
        w = int(round(.25*t/STEP))
        rows = []
        for ui, row in zip(us, prof):
            if row[K] >= .5:
                k = K
            else:
                near = np.flatnonzero(row[K-w:K+w+1] >= .5)
                if not len(near):
                    continue
                k = K-w+int(near[np.argmin(abs(near-w))])
            a = b = k
            while a > 0 and row[a-1] >= .5:
                a -= 1
            while b < len(vs)-1 and row[b+1] >= .5:
                b += 1
            if a == 0 or b == len(vs)-1:
                continue  # run leaves the window: junction or branch
            va = vs[a-1]+STEP*(.5-row[a-1])/max(row[a]-row[a-1], 1e-6)
            vb = vs[b]+STEP*(row[b]-.5)/max(row[b]-row[b+1], 1e-6)
            rows.append((ui, (va+vb)/2, vb-va))
        if len(rows) < max(5, .6*count):
            return _abstain('run at (%.0f,%.0f) len %.0f: only %d of %d sections usable' % (*pts.mean(axis=0), hi-lo, len(rows), count))
        rows = np.asarray(rows)
        t = float(np.median(rows[:, 2]))
        keep = abs(rows[:, 2]-t) <= max(1.5, .35*t)
        if keep.sum() < max(5, .5*count):
            return _abstain('run at (%.0f,%.0f): widths inconsistent (t=%.1f)' % (*pts.mean(axis=0), t))
        x, y = rows[keep, 0], rows[keep, 1]
        fit = least_squares(lambda p: p[0]*x+p[1]-y, [0., np.median(y)], loss='soft_l1', f_scale=.5)
        slope, shift = fit.x
        if axis is not None:  # direction fixed: only the offset is free
            slope, shift = 0., float(np.median(y))
        resid = y-(slope*x+shift)
        angle = np.arctan(slope)
        cos, sin = np.cos(angle), np.sin(angle)
        d_new = run.d*cos+run.n*sin
        run = _Run(run.c+run.n*shift, d_new/np.linalg.norm(d_new), t, pts, ends)
    t = float(np.median(rows[keep, 2]))
    if t < 1.5 or np.quantile(abs(resid), .9) > max(1., .3*t):
        return _abstain('run at (%.0f,%.0f) len %.0f t=%.1f: centreline residual %.2f' % (*pts.mean(axis=0), np.ptp(rows[:, 0]), t, np.quantile(abs(resid), .9)))
    run.t = t
    u = (pts-run.c)@run.d
    run.u = [float(u.min()), float(u.max())]
    if axis is None:
        run = _snap_axis(raster, run, trim_ends) or run
    return run


def _snap_axis(raster, run, trim_ends):
    """Make a run exactly horizontal/vertical when it is within AXIS_SNAP_DEG of
    an axis and the axis-fixed fit passes the same residual gate."""
    angle = np.degrees(np.arctan2(run.d[1], run.d[0]))
    nearest = round(angle/90.)*90.
    if not 1e-6 < abs(angle-nearest) <= AXIS_SNAP_DEG:
        return None
    axis = (np.cos(np.radians(nearest)), np.sin(np.radians(nearest)))
    snapped = _fit_run(raster, run.pts, run.t, run.ends, trim_ends, axis=axis)
    return snapped if snapped is not None and abs(snapped.t-run.t) <= max(1., .15*run.t) else None


def _line_hit(a, b):
    """Intersection of two centrelines, or None when near parallel."""
    cross = a.d[0]*b.d[1]-a.d[1]*b.d[0]
    if abs(cross) < np.sin(np.radians(8)):
        return None
    w = b.c-a.c
    return a.c+a.d*((w[0]*b.d[1]-w[1]*b.d[0])/cross)


def _mergeable(a, b, xy, bend):
    """Candidate pair for merging; the combined fit must still pass its own gate.

    Short noisy pieces wobble by several degrees, so the angle limit is loose
    at a bend (RDP vertex) and tight at a junction. The centrelines must meet
    at the node, measured there rather than centre to centre.
    """
    if abs(np.dot(a.d, b.d)) < np.cos(np.radians(10 if bend else 4)):
        return False
    narrow = min(a.t, b.t)
    if abs(a.t-b.t) > max(1.5, .25*narrow):
        return False
    gap = np.hypot(*(a.point(a.project(xy))-b.point(b.project(xy))))
    return gap <= max(1., .3*narrow)


def _march(raster, run, end):
    """Walk the centreline outward until the source stops; never crosses a gap."""
    sign = 1. if end else -1.
    u = start = run.u[end]-sign*.5*run.t
    offsets = np.array([-.25, 0., .25])*run.t
    last = None
    for _ in range(int(3*run.t/STEP)):
        occ = float(raster.sample(run.point(u)+offsets[:, None]*run.n).mean())
        if occ < .5:
            if last is None:
                return start
            return last[0]+sign*STEP*(last[1]-.5)/max(last[1]-occ, 1e-6)
        last = (u, occ)
        u += sign*STEP
    return u


def _butt(r, e, p, o):
    """u at which run r (end e) meets the near face of run o, given the
    centreline intersection p. Perpendicular joints then share an edge instead
    of overlapping, which later planar reconciliation would otherwise carve."""
    sin = abs(r.d[0]*o.d[1]-r.d[1]*o.d[0])
    x = min(1.5*o.t, (o.t/2)/max(sin, .3))
    return r.project(p)+(x if e == 0 else -x)


def _end_positions(raster, runs):
    """Set each run's final u-range at junctions and bends.

    T junction: the branch ends on the through wall's near face. L bend: the
    shorter run owns the outer corner and the longer one butts into it; oblique bends
    are mitred and overlap. A lone run end at a bend is a free end.
    """
    node_runs = defaultdict(list)
    for r in runs:
        for e, n in enumerate(r.ends):
            if n is not None:
                node_runs[n].append((r, e))
    final = {id(r): list(r.u) for r in runs}
    done = set()

    def hit(r, o, xy):
        p = _line_hit(r, o)
        return p if p is not None and np.hypot(*(p-xy)) <= 1.5*(r.t+o.t) else None

    for n, items in node_runs.items():
        xy = items[0][0].ends_xy[items[0][1]]
        ending = [r for r, _ in items]
        through = [r for r in runs if r not in ending
                   and abs(np.dot(xy-r.c, r.n)) <= .75*r.t+1.5 and r.u[0]-r.t <= r.project(xy) <= r.u[1]+r.t]
        if len(items) == 1 and not through:
            continue  # a lone run end at a bend is a free end: march to the wall end
        owners = through
        if not through and len(items) >= 3:
            # Unmerged collinear walls through a junction own it; others butt in.
            pair = max(((a, b) for i, (a, _) in enumerate(items) for b, _ in items[i+1:]),
                       key=lambda ab: abs(np.dot(ab[0].d, ab[1].d)))
            owners = list(pair)
            for r, e in items:
                if r in pair:
                    final[id(r)][e] = r.project(xy)
                    done.add((id(r), e))
        if not owners and len(items) == 2:
            (a, ea), (b, eb) = items
            p = hit(a, b, xy)
            if p is not None:
                perpendicular = abs(np.dot(a.d, b.d)) < .15
                # The shorter run owns the corner so the long wall stays a pure rectangle.
                (ra, ea_), (rb, eb_) = ((a, ea), (b, eb)) if (a.u[1]-a.u[0]) <= (b.u[1]-b.u[0]) else ((b, eb), (a, ea))
                if perpendicular:
                    final[id(ra)][ea_] = ra.project(p)+(-rb.t/2 if ea_ == 0 else rb.t/2)
                    final[id(rb)][eb_] = _butt(rb, eb_, p, ra)
                else:
                    for r, e, o in ((a, ea, b), (b, eb, a)):
                        away = r.d if e == 0 else -r.d
                        far = o.d if o.project(p) < sum(o.u)/2 else -o.d
                        phi = np.arccos(np.clip(np.dot(away, far), -1, 1))
                        ext = min(r.t, (r.t/2)/max(np.tan(phi/2), 1e-6))
                        final[id(r)][e] = r.project(p)+(-ext if e == 0 else ext)
                done.update({(id(a), ea), (id(b), eb)})
                continue
        for r, e in items:
            if (id(r), e) in done:
                continue
            best, other = None, None
            for o in owners+[x for x in ending if x is not r and x not in owners]:
                p = hit(r, o, xy)
                if p is not None and (best is None or np.hypot(*(p-xy)) < np.hypot(*(best-xy))):
                    best, other = p, o
            final[id(r)][e] = _butt(r, e, best, other) if best is not None else r.project(xy)
            done.add((id(r), e))
    for r in runs:
        for e in (0, 1):
            if (id(r), e) not in done:
                final[id(r)][e] = _march(raster, r, e)
    return final


def _rect(r, u0, u1):
    a, b = r.point(u0), r.point(u1)
    h = r.n*r.t/2
    return Polygon([a-h, b-h, b+h, a+h])


def fit_wall_network(geometry, image_height=None):
    """Fit one connected wall polygon; return rings, or None to abstain.

    image_height (px) only selects the pixel -> metre frame used to detect fragile remainders."""
    source = shape(geometry)
    if not source.is_valid:
        source = source.buffer(0)
    if source.geom_type != 'Polygon' or source.is_empty:
        return _abstain('not a single polygon')
    raster = _Raster(source)
    skeleton = skeletonize(raster.mask)
    if skeleton.sum() < 3:
        return _abstain('no skeleton')
    t_glob = 2*float(np.median(raster.dt[skeleton]))
    kept_holes = [h for h in source.interiors if Polygon(h).area >= HOLE_FILL_T2*t_glob**2]
    if len(kept_holes) != len(source.interiors):
        source = Polygon(source.exterior, kept_holes)
        raster = _Raster(source)
        skeleton = skeletonize(raster.mask)
    branches, node_xy = _branches(raster, skeleton)
    branches = _prune_and_join(raster, branches, node_xy)

    runs = []
    for b in branches:
        P, rc = b['pts'], b['rc']
        if len(P) < 3:
            continue
        local_t = raster.width_at(rc)
        keep = list(_rdp(P, max(1.5, RDP_EPS_T*local_t)))

        def short(k):
            return np.hypot(*(P[keep[k+1]]-P[keep[k]])) < MIN_RUN_T*local_t
        while len(keep) > 2:  # absorb pieces too short to fit into a neighbour
            if short(0):
                del keep[1]
            elif short(len(keep)-2):
                del keep[-2]
            else:
                k = next((k for k in range(1, len(keep)-2) if short(k)), None)
                if k is None:
                    break
                keep[k:k+2] = [(keep[k]+keep[k+1])//2]
        bends = {}
        for k in range(1, len(keep)-1):
            bends[k] = ('bend', id(b), k)
        for k in range(len(keep)-1):
            sub, subrc = P[keep[k]:keep[k+1]+1], rc[keep[k]:keep[k+1]+1]
            if _length(sub) < MIN_RUN_T*local_t:
                continue
            first = b['ends'][0] if k == 0 else bends[k]
            last = b['ends'][1] if k == len(keep)-2 else bends[k+1]
            ends = [first, last]
            trim = [first is not None, last is not None]
            run = _fit_run(raster, sub, raster.width_at(subrc), ends, trim)
            if run is not None:
                xy = [node_xy.get(e) if isinstance(e, int) else (P[keep[k if i == 0 else k+1]] if e else None)
                      for i, e in enumerate(ends)]
                run.ends_xy = xy
                runs.append(run)
    if not runs:
        return _abstain('no straight run passed the regression gate (%d branches)' % len(branches))

    changed = True
    while changed:  # merge collinear runs across junctions and bends
        changed = False
        by_node = defaultdict(list)
        for r in runs:
            for e, n in enumerate(r.ends):
                if n is not None:
                    by_node[n].append((r, e))
        for n, items in by_node.items():
            for i, (a, ea) in enumerate(items):
                for b, eb in items[i+1:]:
                    if a is b or not _mergeable(a, b, a.ends_xy[ea], isinstance(n, tuple)):
                        continue
                    # Order the points outer-end(a) .. junction .. outer-end(b) so
                    # the merged run keeps ends[0] at its low-u end.
                    pts = np.r_[a.pts if ea == 1 else a.pts[::-1], b.pts if eb == 0 else b.pts[::-1]]
                    ends = [a.ends[1-ea], b.ends[1-eb]]
                    xys = [a.ends_xy[1-ea], b.ends_xy[1-eb]]
                    run = _fit_run(raster, pts, (a.t+b.t)/2, ends, [e is not None for e in ends])
                    if run is None or abs(run.t-(a.t+b.t)/2) > max(1.5, .25*min(a.t, b.t)):
                        continue
                    run.ends_xy = xys
                    runs = [r for r in runs if r is not a and r is not b]+[run]
                    changed = True
                    break
                if changed:
                    break
            if changed:
                break

    spans = _end_positions(raster, runs)
    rects, kept = [], []
    cache = {}
    for r in runs:
        u0, u1 = spans[id(r)]
        if u1-u0 < MIN_RUN_T*r.t:
            continue
        tol = float(np.clip(EDGE_TOL_FRAC*r.t, 1., 4.))
        tol = round(tol*2)/2
        zone = cache.setdefault(tol, source.buffer(tol, join_style=2))
        rect = _rect(r, u0, u1)
        inside = rect.intersection(source).area/rect.area
        outside = rect.difference(zone).area/rect.area
        if not rect.is_valid or inside < RUN_INSIDE_MIN or outside > RUN_OUTSIDE_MAX:
            log.debug('run rejected at (%.0f,%.0f): t=%.1f len=%.0f inside=%.2f outside=%.3f', *r.c, r.t, u1-u0, inside, outside)
            continue
        rects.append(rect)
        kept.append((r, tol))
    if not rects:
        return _abstain('no run passed the support gate')
    covered = unary_union(rects)
    if source.intersection(covered).area < .5*source.area:
        return _abstain('runs explain under half of the wall area')

    # Snap to a 1/64 px grid: exactly representable in float32 and float64, so
    # corners shared by adjoining runs stay bit-identical through later stages
    # (a float32 round trip would otherwise make noding insert duplicate vertices).
    pieces = [[tuple(c) for c in np.round(np.asarray(p.exterior.coords)[:-1]*64)/64] for p in rects]
    t_min = min(r.t for r, _ in kept)
    tol_max = max(t for _, t in kept)
    zone = covered.buffer(tol_max, join_style=2)
    for rem in _parts(source.difference(covered)):
        core = rem.difference(zone)
        if not any(p.area >= max(4., .25*t_min**2) for p in _parts(core)):
            continue  # edge noise inside the accepted tolerance
        # A sliver along a fitted run that cannot hold a disc of the tolerance
        # radius is the wobble of the raw edge, not an unexplained structure.
        if rem.distance(covered) < 1e-6 and rem.buffer(-tol_max).is_empty:
            continue
        simple = rem.simplify(min(2., tol_max), preserve_topology=True)
        if (simple.geom_type == 'Polygon' and simple.is_valid
                and len(simple.interiors) == len(rem.interiors)
                and simple.symmetric_difference(rem).area <= .05*rem.area):
            rem = simple
        # Keep/drop decisions above use the exact remainder; only what is emitted is cleaned.
        rem = remove_hairlines(rem, image_height)
        pieces.extend([list(p.exterior.coords)[:-1] for p in solid_parts(rem.__geo_interface__)])
    return pieces


def fit_walls(geometry, image_height=None):
    """Graph fit per connected component, falling back to the baseline fitter."""
    from src.wall_runs import fit_wall_runs
    if os.environ.get('FP_WALL_FIT', 'graph') == 'baseline':
        return fit_wall_runs(geometry)
    source = shape(geometry)
    if not source.is_valid:
        source = source.buffer(0)
    from src.primitive_fit import fit_primitive
    out = []
    for part in _parts(source):
        # An isolated line or arc is better described by its exact model.
        primitive = fit_primitive(part)
        if primitive is not None:
            out.append(list(primitive[0].exterior.coords)[:-1])
            continue
        try:
            fitted = fit_wall_network(part.__geo_interface__, **({} if image_height is None else {'image_height': image_height}))
        except Exception:  # abstain on any numerical or topological surprise
            log.exception('wall graph fit failed; using baseline')
            fitted = None
        out.extend(fitted if fitted is not None else fit_wall_runs(part.__geo_interface__))
    return out
