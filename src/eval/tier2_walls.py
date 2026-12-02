"""Wall centreline correspondence and graph diagnostics (pure functions over saved features).

Both ground-truth and predicted wall footprints are decomposed by the *same* procedure into
straight centreline segments, then matched one-to-one.

Decomposition (raster-derived, native pixels, about one pixel accurate):
  footprint union -> 1 px skeleton -> junction clusters (crossing number >= 3) -> branches
  between junctions -> Douglas-Peucker straight pieces -> spur pruning -> free ends extended by
  the local inscribed radius -> collinear pieces merged across joints and (optionally) across
  openings that bridge a wall gap.  Thickness is twice the median Euclidean distance transform
  value along the centreline.

Correspondence: a GT/prediction segment pair is a candidate when the undirected angle difference
is small, the mean perpendicular centreline distance on their overlap is below half the mean
thickness (at least a few pixels), and their projected overlap is positive.  Candidates are
assigned one-to-one by maximum total overlap length (Hungarian).  Matched length is the sum of
overlaps of assigned pairs.  A gate-only (many-to-many) coverage upper bound is reported as well,
so fragmentation is not confused with absence.

These are diagnostics of a heuristic decomposition, not annotated wall identities: GT walls come
from CubiCasa footprints, which may merge or split walls differently from the network.
"""
from __future__ import annotations
import math
from collections import deque
import numpy as np
from scipy.ndimage import distance_transform_edt, label, binary_dilation, find_objects, center_of_mass
from scipy.optimize import linear_sum_assignment
from shapely.geometry import shape, LineString
from shapely.ops import unary_union
from skimage.measure import approximate_polygon, euler_number
from skimage.morphology import skeletonize

PARAMS = {
    'dp_tolerance_px': 2.0,          # Douglas-Peucker tolerance for branch pieces
    'junction_snap_px': 3.5,         # branch end within this of a junction pixel snaps to its centroid
    'spur_factor': 1.0,              # prune end branches shorter than spur_factor * thickness ...
    'min_spur_px': 6.0,              # ... and at least this long
    'min_length_factor': 1.0,        # final segments shorter than this * thickness are blobs, not walls
    'collinear_angle_deg': 4.0,
    'collinear_offset_factor': 0.35, # perpendicular offset allowed when merging, x min thickness (>= 2 px)
    'joint_gap_factor': 1.5,         # gap allowed between collinear ends without an opening, x max thickness
    'opening_buffer_px': 3.0,
    'bridge_max_px': 600.0,
    'bridge_cover_fraction': 0.95,   # share of a bridged gap line that must be wall or opening footprint
    'match_angle_deg': 10.0,
    'match_distance_factor': 0.5,    # x mean thickness of the pair
    'match_distance_min_px': 4.0,
    'min_overlap_px': 2.0,
    'min_overlap_fraction': 0.25,    # of the shorter segment
    'graph_tol_factor': 0.75,        # node snapping tolerance x median GT thickness
    'graph_tol_min_px': 4.0,
    'junction_match_factor': 2.0,    # junction match radius x graph tolerance
}


def _unit(a, b):
    d = np.asarray(b, float) - np.asarray(a, float)
    n = float(np.hypot(*d))
    return d / n if n > 0 else np.array([1., 0.])


def _angle(a, b):
    d = np.asarray(b, float) - np.asarray(a, float)
    return float(math.atan2(d[1], d[0]) % math.pi)


def _angle_diff(a, b):
    d = abs(a - b) % math.pi
    return min(d, math.pi - d)


def _segment(p0, p1, thickness, sources=1):
    p0, p1 = [float(x) for x in p0], [float(x) for x in p1]
    return {'p0': p0, 'p1': p1, 'length': float(math.dist(p0, p1)), 'angle': _angle(p0, p1),
            'thickness': float(thickness)}


# ---------------------------------------------------------------- skeleton decomposition
def _ring(p):
    return [p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:], p[2:, 2:], p[2:, 1:-1], p[2:, :-2], p[1:-1, :-2], p[:-2, :-2]]


def _junction_pixels(skel):
    ring = _ring(np.pad(skel, 1).astype(np.int8))
    crossing = sum(np.abs(ring[i] - ring[(i + 1) % 8]) for i in range(8)) // 2
    return skel & (crossing >= 3)


def _order_path(pixels):
    """Order the pixels of one thin branch component by hop distance from a diameter end."""
    pixels = [tuple(p) for p in pixels]
    members = set(pixels)

    def neighbours(p):
        return [(p[0] + dy, p[1] + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                if (dy or dx) and (p[0] + dy, p[1] + dx) in members]

    def sweep(start):
        distance = {start: 0}
        queue = deque([start])
        while queue:
            p = queue.popleft()
            for q in neighbours(p):
                if q not in distance:
                    distance[q] = distance[p] + 1
                    queue.append(q)
        return distance

    first = sweep(pixels[0])
    a = max(first, key=first.get)
    distance = sweep(a)
    return sorted(distance, key=distance.get)


def _is_loop(component):
    ys, xs = np.nonzero(component)
    crop = component[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return int(euler_number(crop, connectivity=2)) == 0 and len(ys) > 8


def _decompose(mask, params):
    """Return straight pieces [(p0, p1, thickness, free0, free1)] from a boolean footprint mask."""
    edt = distance_transform_edt(mask)
    skel = skeletonize(mask)
    if not skel.any():
        return [], edt
    junction = _junction_pixels(skel)
    labels, count = label(junction, np.ones((3, 3)))
    centroids = [np.array(c) for c in center_of_mass(junction, labels, range(1, count + 1))]  # (y, x)
    branches = skel & ~binary_dilation(junction, np.ones((3, 3), bool)) if junction.any() else skel
    branch_labels, branch_count = label(branches, np.ones((3, 3)))
    pieces = []
    snap = params['junction_snap_px']
    boxes = find_objects(branch_labels)
    for b in range(1, branch_count + 1):
        box = boxes[b - 1]
        local_mask = branch_labels[box] == b
        offset = np.array([box[0].start, box[1].start])
        pixels = np.argwhere(local_mask) + offset
        if len(pixels) < 2:
            continue
        closed = _is_loop(local_mask)
        ordered = np.array(_order_path(pixels[1:] if closed else pixels), float)
        if closed:  # cut the loop at one pixel and close the polyline again
            ordered = np.vstack([pixels[:1], ordered, pixels[:1]]).astype(float)
        vertices = approximate_polygon(ordered, tolerance=params['dp_tolerance_px'])
        end_state = []
        for end in (vertices[0], vertices[-1]):
            near = [(np.hypot(*(c - end)), i) for i, c in enumerate(centroids)]
            d, i = min(near) if near else (np.inf, -1)
            end_state.append(i if d <= snap + 1.5 else None)
        if closed:
            end_state = [-1, -1]  # the cut ends of a loop are not free ends
        local = _thickness(edt[tuple(ordered.astype(int).T)])
        length = float(np.hypot(*np.diff(ordered[[0, -1]], axis=0)[0])) if len(ordered) > 1 else 0.
        one_free = (end_state[0] is None) != (end_state[1] is None)
        if one_free and length < max(params['min_spur_px'], params['spur_factor'] * local):
            continue  # skeleton whisker at a corner/junction
        vertices = vertices.copy()
        for k, i in ((0, end_state[0]), (-1, end_state[1])):
            if i is not None and i >= 0:
                vertices[k] = centroids[i]
        for k in range(len(vertices) - 1):
            seg = vertices[k:k + 2]
            thickness = _thickness(_sample_edt(edt, seg[0], seg[1]))
            free0 = k == 0 and end_state[0] is None
            free1 = k == len(vertices) - 2 and end_state[1] is None
            pieces.append((seg[0, ::-1].copy(), seg[1, ::-1].copy(), thickness, free0, free1,
                           max(0., float(edt[tuple(np.clip(seg[0].astype(int), 0, np.array(edt.shape) - 1))]) - .5),
                           max(0., float(edt[tuple(np.clip(seg[1].astype(int), 0, np.array(edt.shape) - 1))]) - .5)))
    return pieces, edt


def _thickness(edt_values):
    """Wall thickness from the Euclidean distance transform along the centreline.

    The EDT measures pixel-centre to background-pixel-centre distance, half a pixel more than the
    distance to the boundary, so the thickness is 2 * (median EDT - 0.5)."""
    return max(0., 2. * (float(np.median(edt_values)) - .5))


def _sample_edt(edt, a, b):
    n = max(2, int(math.dist(a, b)))
    ys = np.clip(np.linspace(a[0], b[0], n).round().astype(int), 0, edt.shape[0] - 1)
    xs = np.clip(np.linspace(a[1], b[1], n).round().astype(int), 0, edt.shape[1] - 1)
    return edt[ys, xs]


def _extend_free_ends(pieces):
    segments = []
    for p0, p1, thickness, free0, free1, r0, r1 in pieces:
        u = _unit(p0, p1)
        if free0:
            p0 = p0 - u * r0
        if free1:
            p1 = p1 + u * r1
        segments.append(_segment(p0, p1, thickness))
    return segments


# ---------------------------------------------------------------- merging
def _try_merge(a, b, params, cover):
    """Return merged segment of two collinear segments, or None."""
    if _angle_diff(a['angle'], b['angle']) > math.radians(params['collinear_angle_deg']):
        return None
    pts = np.array([a['p0'], a['p1'], b['p0'], b['p1']])
    w = np.array([a['length'], b['length']]) + 1e-9
    direction = _unit(a['p0'], a['p1']) * a['length'] + (_unit(b['p0'], b['p1']) if np.dot(_unit(a['p0'], a['p1']), _unit(b['p0'], b['p1'])) >= 0 else -_unit(b['p0'], b['p1'])) * b['length']
    u = direction / (np.hypot(*direction) or 1.)
    normal = np.array([-u[1], u[0]])
    origin = np.array(a['p0'])
    s = (pts - origin) @ u
    d = (pts - origin) @ normal
    offset_tol = max(2., params['collinear_offset_factor'] * min(a['thickness'], b['thickness']))
    # all four endpoints must lie within a thin band around the common line
    if float(d.max() - d.min()) > 2 * offset_tol:
        return None
    ia = (min(s[:2]), max(s[:2]))
    ib = (min(s[2:]), max(s[2:]))
    gap = max(ia[0], ib[0]) - min(ia[1], ib[1])
    allowed = params['joint_gap_factor'] * max(a['thickness'], b['thickness'])
    if gap > allowed:
        # beyond a plain joint the gap is bridged only where the straight gap line is covered by
        # wall footprint and/or (when enabled) opening polygons
        if gap > params['bridge_max_px'] or cover is None:
            return None
        lo, hi = min(ia[1], ib[1]), max(ia[0], ib[0])
        mean_d = float(np.mean(d))
        line = LineString([origin + u * lo + normal * mean_d, origin + u * hi + normal * mean_d])
        if cover.intersection(line).length < params['bridge_cover_fraction'] * line.length:
            return None
    s_all = s
    lo, hi = s_all.min(), s_all.max()
    offset = float(np.average([np.mean(d[:2]), np.mean(d[2:])], weights=w))
    thickness = (a['thickness'] * a['length'] + b['thickness'] * b['length']) / (a['length'] + b['length'] + 1e-9)
    merged = _segment(origin + u * lo + normal * offset, origin + u * hi + normal * offset, thickness)
    return merged


def _merge_collinear(segments, params, cover):
    segments = list(segments)
    changed = True
    while changed:
        changed = False
        for i in range(len(segments)):
            for j in range(i + 1, len(segments)):
                merged = _try_merge(segments[i], segments[j], params, cover)
                if merged is not None:
                    segments = [s for k, s in enumerate(segments) if k not in (i, j)] + [merged]
                    changed = True
                    break
            if changed:
                break
    return segments


def centreline_segments(polygons, size, openings=None, bridge_openings=True, params=None):
    """Decompose wall footprints (shapely polygons, native px) into straight centreline segments.

    `openings` are polygons of doors/windows; collinear segments are merged into one wall when the gap
    between them is covered by wall footprint and, with ``bridge_openings``, by opening polygons
    (otherwise only plain joints up to ``joint_gap_factor`` x thickness merge).
    """
    from src.eval.tier2_vec import raster_union
    params = {**PARAMS, **(params or {})}
    polygons = [p for p in polygons if p is not None and not p.is_empty]
    if not polygons:
        return []
    mask = raster_union(unary_union(polygons), size)
    if not mask.any():
        return []
    pieces, _ = _decompose(mask, params)
    segments = _extend_free_ends(pieces)
    cover = unary_union(polygons + ([p.buffer(params['opening_buffer_px']) for p in openings or []] if bridge_openings else []))
    segments = _merge_collinear(segments, params, cover)
    segments = [s for s in segments if s['length'] >= params['min_length_factor'] * s['thickness']]
    return sorted(segments, key=lambda s: (s['p0'][1], s['p0'][0], s['p1'][1], s['p1'][0]))


# ---------------------------------------------------------------- correspondence
def _frame_stats(ref, other, params):
    """Stats of `other` expressed in the frame of `ref`, or None when not a candidate."""
    if _angle_diff(ref['angle'], other['angle']) > math.radians(params['match_angle_deg']):
        return None
    origin = np.array(ref['p0'])
    u = _unit(ref['p0'], ref['p1'])
    normal = np.array([-u[1], u[0]])
    q = np.array([other['p0'], other['p1']]) - origin
    s, d = q @ u, q @ normal
    if abs(s[1] - s[0]) < 1e-9:
        return None
    lo, hi = max(0., min(s)), min(ref['length'], max(s))
    overlap = hi - lo
    if overlap < params['min_overlap_px'] or overlap < params['min_overlap_fraction'] * min(ref['length'], other['length']):
        return None
    ts = np.linspace(lo, hi, 5)
    offsets = np.interp(ts, [s[0], s[1]] if s[0] <= s[1] else [s[1], s[0]], [d[0], d[1]] if s[0] <= s[1] else [d[1], d[0]])
    distance = float(np.mean(np.abs(offsets)))
    tolerance = max(params['match_distance_min_px'], params['match_distance_factor'] * 0.5 * (ref['thickness'] + other['thickness']))
    if distance > tolerance:
        return None
    return {'overlap': float(overlap), 'distance': distance,
            'angle_deg': math.degrees(_angle_diff(ref['angle'], other['angle'])),
            'thickness_error': float(other['thickness'] - ref['thickness']), 'interval': (float(lo), float(hi))}


def _union_length(intervals):
    total, end = 0., -math.inf
    for lo, hi in sorted(intervals):
        if hi <= end:
            continue
        total += hi - max(lo, end)
        end = hi
    return total


def match_segments(gt, pred, params=None):
    """One-to-one assignment of GT and predicted centreline segments (maximum total overlap)."""
    params = {**PARAMS, **(params or {})}
    gated = {}
    weights = np.zeros((len(gt), len(pred)))
    for i, g in enumerate(gt):
        for j, p in enumerate(pred):
            stats = _frame_stats(g, p, params)
            if stats:
                gated[(i, j)] = stats
                weights[i, j] = stats['overlap']
    rows, cols = linear_sum_assignment(-weights) if weights.size else (np.array([], int), np.array([], int))
    assigned = {(int(i), int(j)): gated[(int(i), int(j))] for i, j in zip(rows, cols) if weights[i, j] > 0}
    # coverage upper bounds from the many-to-many gate (reference frame swapped for precision)
    cover_gt = [[] for _ in gt]
    for (i, j), s in gated.items():
        cover_gt[i].append(s['interval'])
    cover_pred = [[] for _ in pred]
    for j, p in enumerate(pred):
        for i, g in enumerate(gt):
            s = _frame_stats(p, g, params)
            if s:
                cover_pred[j].append(s['interval'])
    return {'assigned': assigned, 'gated': gated, 'gt_covered_length': sum(_union_length(c) for c in cover_gt),
            'pred_covered_length': sum(_union_length(c) for c in cover_pred), 'params': params}


# ---------------------------------------------------------------- graph diagnostics
def segment_graph(segments, tol):
    """Planar graph of centreline segments: snapped endpoints, T-junctions and crossings."""
    n = len(segments)
    result = {'segments': n, 'nodes': 0, 'edges': 0, 'components': 0, 'cycles': 0, 'junctions': 0,
              'dead_ends': 0, 'junction_points': []}
    if not n:
        return result
    parent = list(range(2 * n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    pts = [np.array(s[k]) for s in segments for k in ('p0', 'p1')]
    for a in range(2 * n):
        for b in range(a + 1, 2 * n):
            if a // 2 != b // 2 and np.hypot(*(pts[a] - pts[b])) <= tol:
                parent[find(a)] = find(b)
    clusters = {}
    for a in range(2 * n):
        clusters.setdefault(find(a), []).append(a)
    nodes = [{'point': np.mean([pts[a] for a in members], axis=0), 'on': {a // 2: (a % 2) * segments[a // 2]['length'] for a in members}}
             for members in clusters.values()]
    # T-junctions: a node lying on the interior of another segment splits it
    for node in nodes:
        for j, s in enumerate(segments):
            if j in node['on']:
                continue
            u = _unit(s['p0'], s['p1'])
            t = float((node['point'] - np.array(s['p0'])) @ u)
            if tol < t < s['length'] - tol and abs(float((node['point'] - np.array(s['p0'])) @ np.array([-u[1], u[0]]))) <= tol:
                node['on'][j] = t
    # crossings of interiors
    for i in range(n):
        for j in range(i + 1, n):
            a, b = segments[i], segments[j]
            if _angle_diff(a['angle'], b['angle']) < math.radians(5):
                continue
            ua, ub = _unit(a['p0'], a['p1']), _unit(b['p0'], b['p1'])
            matrix = np.array([ua, -ub]).T
            if abs(np.linalg.det(matrix)) < 1e-9:
                continue
            ta, tb = np.linalg.solve(matrix, np.array(b['p0']) - np.array(a['p0']))
            if tol < ta < a['length'] - tol and tol < tb < b['length'] - tol:
                point = np.array(a['p0']) + ua * ta
                existing = next((nd for nd in nodes if np.hypot(*(nd['point'] - point)) <= tol), None)
                if existing is None:
                    nodes.append({'point': point, 'on': {i: float(ta), j: float(tb)}})
                else:
                    existing['on'].update({i: float(ta), j: float(tb)})
    edges, degree, links = 0, [0] * len(nodes), []
    for j in range(n):
        on = sorted((nd['on'][j], k) for k, nd in enumerate(nodes) if j in nd['on'])
        for (_, k0), (_, k1) in zip(on, on[1:]):
            if k0 != k1:
                edges += 1
                degree[k0] += 1
                degree[k1] += 1
                links.append((k0, k1))
    comp = list(range(len(nodes)))

    def cfind(x):
        while comp[x] != x:
            comp[x] = comp[comp[x]]
            x = comp[x]
        return x

    for a, b in links:
        comp[cfind(a)] = cfind(b)
    used = {k for link in links for k in link}
    components = len({cfind(k) for k in used})
    result.update(nodes=len(used), edges=edges, components=components, cycles=edges - len(used) + components,
                  junctions=sum(1 for k in used if degree[k] >= 3), dead_ends=sum(1 for k in used if degree[k] == 1),
                  junction_points=[nodes[k]['point'].tolist() for k in used if degree[k] >= 3])
    return result


def _graph_errors(pred, gt, tol):
    out = {}
    for key in ('components', 'junctions', 'cycles', 'dead_ends'):
        out[f'{key}_gt'] = gt[key]
        out[f'{key}_pred'] = pred[key]
        out[f'{key}_signed_error'] = pred[key] - gt[key]
        out[f'{key}_abs_error'] = abs(pred[key] - gt[key])
    radius = PARAMS['junction_match_factor'] * tol
    a, b = np.array(pred['junction_points']).reshape(-1, 2), np.array(gt['junction_points']).reshape(-1, 2)
    matched = 0
    if len(a) and len(b):
        cost = np.hypot(*(a[:, None, :] - b[None, :, :]).transpose(2, 0, 1))
        rows, cols = linear_sum_assignment(np.where(cost <= radius, cost, 1e6))
        matched = int(sum(cost[r, c] <= radius for r, c in zip(rows, cols)))
    out.update(junctions_matched=matched, junction_match_radius_px=float(radius),
               junction_precision=matched / len(a) if len(a) else (0. if len(b) else None),
               junction_recall=matched / len(b) if len(b) else None)
    return out


# ---------------------------------------------------------------- evaluation
def evaluate_segments(gt, pred, params=None):
    """Metrics for already decomposed segments (lists of dicts)."""
    params = {**PARAMS, **(params or {})}
    match = match_segments(gt, pred, params)
    glen, plen = sum(s['length'] for s in gt), sum(s['length'] for s in pred)
    pairs = list(match['assigned'].values())
    matched = sum(p['overlap'] for p in pairs)
    precision = matched / plen if plen else (None if not glen else 0.)
    recall = matched / glen if glen else None
    f1 = 2 * precision * recall / (precision + recall) if precision is not None and recall is not None and precision + recall > 0 else (0. if precision is not None and recall is not None else None)

    def weighted(key):
        return float(sum(p[key] * p['overlap'] for p in pairs) / matched) if matched else None
    gated_per_gt = [sum(1 for (i, j) in match['gated'] if i == k) for k in range(len(gt))]
    tol = max(params['graph_tol_min_px'], params['graph_tol_factor'] * float(np.median([s['thickness'] for s in gt] or [0])))
    graph_gt, graph_pred = segment_graph(gt, tol), segment_graph(pred, tol)
    thickness_pairs = [p['thickness_error'] * p['overlap'] for p in pairs]
    result = {
        'gt_segments': len(gt), 'pred_segments': len(pred), 'matched_segments': len(pairs),
        'gt_length_px': glen, 'pred_length_px': plen, 'matched_length_px': float(matched),
        'length_precision': precision, 'length_recall': recall, 'length_f1': f1,
        'segment_precision': len(pairs) / len(pred) if pred else (0. if gt else None),
        'segment_recall': len(pairs) / len(gt) if gt else None,
        'matched_centreline_distance_px': weighted('distance'),
        'matched_thickness_mae_px': float(sum(abs(p['thickness_error']) * p['overlap'] for p in pairs) / matched) if matched else None,
        'matched_thickness_bias_px': float(sum(thickness_pairs) / matched) if matched else None,
        'matched_angle_mae_deg': weighted('angle_deg'),
        'coverage_precision_gated': match['pred_covered_length'] / plen if plen else None,
        'coverage_recall_gated': match['gt_covered_length'] / glen if glen else None,
        'pred_candidates_per_matched_gt': float(np.mean([gated_per_gt[i] for i, _ in match['assigned']])) if pairs else None,
        'graph_tolerance_px': float(tol),
        'graph_gt': {k: v for k, v in graph_gt.items() if k != 'junction_points'},
        'graph_pred': {k: v for k, v in graph_pred.items() if k != 'junction_points'},
        'graph': _graph_errors(graph_pred, graph_gt, tol),
    }
    return result, match


def _polygons(features, classes):
    out = []
    for f in features:
        if f['class_id'] in classes:
            g = shape(f['geometry'])
            out.extend([g] if g.geom_type == 'Polygon' else [p for p in getattr(g, 'geoms', []) if p.geom_type == 'Polygon'])
    return out


def decompose_features(features, size, bridge_openings=True, params=None):
    """Wall segments of a feature list (GT or prediction) with its own opening polygons as bridges."""
    return centreline_segments(_polygons(features, {7}), size, _polygons(features, {8, 9}), bridge_openings, params)


def evaluate(prediction, truth, size, gt_segments=None, params=None):
    """Plan-level wall correspondence metrics; `gt_segments` may be pre-computed once per plan."""
    gt = decompose_features(truth, size, params=params) if gt_segments is None else gt_segments
    pred = decompose_features(prediction, size, params=params)
    result, _ = evaluate_segments(gt, pred, params)
    result['method'] = ('centreline segments from 1px skeleton (both sides, same procedure), collinear merge across joints and '
                        'openings, one-to-one Hungarian on overlap length; angle<=10deg, mean distance<=max(4px,0.5*mean thickness)')
    return result
