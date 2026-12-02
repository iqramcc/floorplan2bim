"""Door/window correspondence, hosting correctness and abstention analysis.

Pure functions over saved artifacts: predicted openings (``ifc_payload.json``, or
``features.json`` + ``scene.json`` when no payload exists), GT openings (``gt_features.json``)
and the wall centreline segments of both sides (``tier2_walls``).

Matching: class-agnostic one-to-one assignment of predicted to GT openings maximising IoU (a
small bonus prefers equal class).  A pair is a *geometric match* when IoU >= ``IOU_MIN`` or the
centre distance is within ``max(CENTRE_MIN_PX, 0.5 * GT long side)``.  A match is *class correct*
when door/window agree.  Precision/recall use class-correct matches only; the strict operating
point additionally needs IoU >= 0.5.

Hosting: the host of an opening is the wall centreline segment of its own side that is most
parallel to the opening, whose centreline passes through the opening centre.  A predicted host
must also lie near the wall(s) listed in the payload's ``host_wall_ids``; an opening without
listed hosts has no predicted host.  A matched pair is *host correct* when the predicted host
segment and the GT host segment are one-to-one assigned, or at least gate-compatible, wall
correspondences (reported separately).  Hosting is scene-level (payload ``host_wall_ids``), not
the IFC relationship (see compliance for that).

Abstention: ``requires_review`` mirrors ``ifc._opening_requires_review`` (the exporter skips such
openings).  Each abstained prediction is classified as corresponding to a real GT opening (the
abstention discarded real content) or spurious (the abstention was right).  The exporter can also
skip an opening that has no nearby wall; that second cause is not modelled here.
"""
from __future__ import annotations
import math
import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely.geometry import shape, Polygon, Point
from shapely.ops import unary_union

IOU_MIN = 0.10
CENTRE_MIN_PX = 8.0
STRICT_IOU = 0.50
HOST_ANGLE_DEG = 20.0


def requires_review(entry):
    """Mirror of ``ifc._opening_requires_review`` (kept in sync by a unit test)."""
    return (entry.get('repair_status') == 'unattached'
            or entry.get('support_status') == 'unresolved'
            or bool(entry.get('needs_review') or entry.get('review_required')
                    or entry.get('constraint_issues')))


def _poly(vertices):
    p = Polygon(vertices)
    return p if p.is_valid else p.buffer(0)


def predicted_openings(payload=None, features=None, scene=None):
    """Predicted openings as dicts: kind, polygon, abstained, host_polygons (+ source)."""
    out = []
    if payload is not None:
        walls = {w.get('scene_id'): (shape(w['host_geometry']) if w.get('host_geometry') else _poly(w['polygon'])) for w in payload.get('walls', []) if w.get('scene_id')}
        for kind, key in (('door', 'doors'), ('window', 'windows')):
            for e in payload.get(key, []):
                out.append({'kind': kind, 'polygon': _poly(e['polygon']), 'abstained': requires_review(e),
                            'host_polygons': [walls[i] for i in e.get('host_wall_ids', []) if i in walls],
                            'issues': list(e.get('constraint_issues', [])), 'reason': e.get('repair_reason') or e.get('shape_fit_reason'),
                            'source': 'payload'})
        return out
    scene = scene or {}
    by_source = {}
    for kind, key in (('door', 'doors'), ('window', 'windows')):
        for e in scene.get(key, []):
            by_source[(kind, e.get('evidence', {}).get('source_id'))] = e
    walls = {w['id']: shape(w['geometry']) for w in scene.get('walls', [])}
    for f in features or []:
        if f['class_id'] not in (8, 9):
            continue
        kind = 'door' if f['class_id'] == 8 else 'window'
        s = by_source.get((kind, f.get('source_id')), {})
        entry = {'repair_status': f.get('repair_status'), 'support_status': s.get('support_status'),
                 'needs_review': s.get('needs_review'), 'review_required': f.get('review_required'),
                 'constraint_issues': s.get('validation_issues') or []}
        out.append({'kind': kind, 'polygon': _poly(f['geometry']['coordinates'][0]), 'abstained': requires_review(entry),
                    'host_polygons': [walls[i] for i in s.get('host_wall_ids', []) if i in walls],
                    'issues': entry['constraint_issues'], 'reason': None, 'source': 'features+scene (approximate flags)'})
    return out


def gt_openings(truth):
    """GT openings: footprints grouped by (class, source_id); duplicates of one group are one opening."""
    groups = {}
    for i, f in enumerate(truth):
        if f['class_id'] in (8, 9):
            groups.setdefault((f['class_id'], f.get('source_id', f'feature:{i}')), []).append(shape(f['geometry']))
    return [{'kind': 'door' if c == 8 else 'window', 'polygon': unary_union(parts), 'source_id': s} for (c, s), parts in groups.items()]


def _axis(polygon):
    rect = polygon.minimum_rotated_rectangle
    coords = list(rect.exterior.coords)[:4]
    e = [(np.array(coords[(k + 1) % 4]) - np.array(coords[k])) for k in range(4)]
    long_edge = max(e[:2], key=lambda v: np.hypot(*v))
    long_len = float(np.hypot(*long_edge))
    short_len = float(min(np.hypot(*e[0]), np.hypot(*e[1])))
    u = long_edge / long_len if long_len else np.array([1., 0.])
    c = polygon.centroid
    return np.array([c.x, c.y]), u, long_len, short_len


def match_openings(pred, gt):
    """Class-agnostic one-to-one geometric matching. Returns list of dicts (pred, gt, iou, centre_distance)."""
    if not pred or not gt:
        return []
    iou = np.zeros((len(gt), len(pred)))
    near = np.zeros_like(iou, bool)
    dist = np.zeros_like(iou)
    for i, g in enumerate(gt):
        c, _, long_len, _ = _axis(g['polygon'])
        for j, p in enumerate(pred):
            u = g['polygon'].union(p['polygon']).area
            iou[i, j] = g['polygon'].intersection(p['polygon']).area / u if u else 0.
            pc = np.array([p['polygon'].centroid.x, p['polygon'].centroid.y])
            dist[i, j] = float(np.hypot(*(c - pc)))
            near[i, j] = dist[i, j] <= max(CENTRE_MIN_PX, .5 * long_len)
    ok = (iou >= IOU_MIN) | near
    bonus = np.array([[.01 * (g['kind'] == p['kind']) for p in pred] for g in gt])
    weight = np.where(ok, iou + bonus + 1e-3 * np.clip(1 - dist / 200., 0, 1) + 1e-6, 0.)
    rows, cols = linear_sum_assignment(-weight)
    return [{'gt': int(i), 'pred': int(j), 'iou': float(iou[i, j]), 'centre_distance_px': float(dist[i, j])}
            for i, j in zip(rows, cols) if weight[i, j] > 0]


def host_segment(polygon, segments, allowed=None):
    """Index of the wall centreline segment hosting an opening, or None."""
    if not segments:
        return None
    c, u, long_len, short_len = _axis(polygon)
    if allowed is not None and not allowed:
        return None
    allowed_union = unary_union(allowed) if allowed else None
    if allowed_union is not None and allowed_union.distance(Point(*c)) > max(long_len, 1.) :
        return None
    best, best_score = None, math.inf
    for k, s in enumerate(segments):
        v = np.array(s['p1']) - np.array(s['p0'])
        length = np.hypot(*v)
        if length <= 0:
            continue
        v = v / length
        diff = abs(math.degrees(math.acos(float(np.clip(abs(v @ u), 0, 1)))))
        if diff > HOST_ANGLE_DEG:
            continue
        q = c - np.array(s['p0'])
        t, d = float(q @ v), abs(float(q @ np.array([-v[1], v[0]])))
        if d > max(s['thickness'], short_len) * .75 + 1. or not (-.5 * long_len <= t <= length + .5 * long_len):
            continue
        score = d + (0 if 0 <= t <= length else min(abs(t), abs(t - length)))
        if score < best_score:
            best, best_score = k, score
    return best


def evaluate(pred_openings, truth_openings, pred_segments, gt_segments, wall_match=None):
    """Correspondence, hosting and abstention metrics (plan level, all flat-numeric friendly)."""
    from src.eval import tier2_walls
    pairs = match_openings(pred_openings, truth_openings)
    by_gt = {m['gt']: m for m in pairs}
    by_pred = {m['pred']: m for m in pairs}
    if wall_match is None:
        wall_match = tier2_walls.match_segments(gt_segments, pred_segments)
    result = {'method': ('class-agnostic one-to-one match; IoU>=%.2f or centre within max(%gpx, half GT long side); '
                         'class-correct matches counted for precision/recall' % (IOU_MIN, CENTRE_MIN_PX))}

    def pr(kind, strict):
        pk = [j for j, p in enumerate(pred_openings) if kind is None or p['kind'] == kind]
        gk = [i for i, g in enumerate(truth_openings) if kind is None or g['kind'] == kind]
        hit = [m for m in pairs if m['pred'] in pk and m['gt'] in gk and pred_openings[m['pred']]['kind'] == truth_openings[m['gt']]['kind']
               and (not strict or m['iou'] >= STRICT_IOU)]
        return {'predicted': len(pk), 'gt': len(gk), 'matched': len(hit),
                'precision': len(hit) / len(pk) if pk else (0. if gk else None),
                'recall': len(hit) / len(gk) if gk else None}
    for name, kind in (('openings', None), ('doors', 'door'), ('windows', 'window')):
        result[name] = pr(kind, False)
        result[name]['strict_iou50'] = pr(kind, True)
    geometric = [m for m in pairs]
    result['openings']['geometric_matches_any_class'] = len(geometric)
    result['openings']['class_agreement_among_matches'] = (
        sum(pred_openings[m['pred']]['kind'] == truth_openings[m['gt']]['kind'] for m in geometric) / len(geometric)) if geometric else None
    result['openings']['matched_iou_mean'] = float(np.mean([m['iou'] for m in geometric])) if geometric else None
    result['openings']['matched_centre_distance_px'] = float(np.mean([m['centre_distance_px'] for m in geometric])) if geometric else None
    # hosting correctness
    correct_assigned = correct_gated = with_gt_host = with_pred_host = listed_but_no_parallel = 0
    for m in pairs:
        g, p = truth_openings[m['gt']], pred_openings[m['pred']]
        gh = host_segment(g['polygon'], gt_segments)
        ph = host_segment(p['polygon'], pred_segments, p['host_polygons'])
        if gh is None:
            continue
        with_gt_host += 1
        if ph is None:
            listed_but_no_parallel += bool(p['host_polygons'])
            continue
        with_pred_host += 1
        correct_assigned += (gh, ph) in wall_match['assigned']
        correct_gated += (gh, ph) in wall_match['gated']
    result['hosting'] = {'matched_with_gt_host': with_gt_host, 'matched_with_pred_host': with_pred_host,
                         'host_correct_assigned': correct_assigned, 'host_correct_gated': correct_gated,
                         'host_rate_assigned': correct_assigned / with_gt_host if with_gt_host else None,
                         'host_rate_gated': correct_gated / with_gt_host if with_gt_host else None,
                         'pred_host_present_rate': with_pred_host / with_gt_host if with_gt_host else None,
                         'host_rate_assigned_given_pred_host': correct_assigned / with_pred_host if with_pred_host else None,
                         'host_rate_gated_given_pred_host': correct_gated / with_pred_host if with_pred_host else None,
                         'pred_host_listed_but_no_parallel_wall': listed_but_no_parallel,
                         'scope': 'scene-level host_wall_ids vs GT wall segment; not the IFC relationship'}
    # abstention analysis
    abstained = [j for j, p in enumerate(pred_openings) if p['abstained']]
    accepted = [j for j, p in enumerate(pred_openings) if not p['abstained']]
    real = [j for j in abstained if j in by_pred]
    hit_acc = [j for j in accepted if j in by_pred and pred_openings[j]['kind'] == truth_openings[by_pred[j]['gt']]['kind']]
    hit_all = [m for m in pairs if pred_openings[m['pred']]['kind'] == truth_openings[m['gt']]['kind']]
    result['abstention'] = {
        'predicted': len(pred_openings), 'abstained': len(abstained), 'accepted': len(accepted),
        'abstained_matching_real_gt_opening': len(real), 'abstained_spurious': len(abstained) - len(real),
        'abstained_real_fraction': len(real) / len(abstained) if abstained else None,
        'abstained_spurious_fraction': (len(abstained) - len(real)) / len(abstained) if abstained else None,
        'abstained_correct_class_real': sum(pred_openings[j]['kind'] == truth_openings[by_pred[j]['gt']]['kind'] for j in real),
        'accepted_precision': len(hit_acc) / len(accepted) if accepted else None,
        'recall_all_predicted': len(hit_all) / len(truth_openings) if truth_openings else None,
        'recall_accepted_only': len(hit_acc) / len(truth_openings) if truth_openings else None,
        'gt_openings_lost_to_abstention': len(hit_all) - len(hit_acc),
        'abstained_flagged_without_review_reason': sum(1 for j in abstained if not pred_openings[j]['issues']),
        'scope': 'flags mirror ifc._opening_requires_review; "no nearby wall" skips are not modelled'}
    return result
