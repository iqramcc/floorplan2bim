"""Per-plan failure taxonomy over saved evaluation artifacts (pure functions + a thin collector).

A plan/pathway can carry several categories.  Categories are diagnostic labels derived from saved
files; they are not causal attributions.  Nothing here runs the network or touches the test split.

Categories
  gt_parse:<kind>            strict GT parser rejected the annotation (no GT metrics possible)
  prediction_failure         inference/vectorisation failed
  export_failure:<kind>      IFC export raised (actual failures are retained, never dropped)
  ifc_express_fail / ids_fail / ids_extended_fail / project_check_fail:<name>   validation findings
  openings_omitted_by_abstention  exporter skipped openings flagged unresolved/unattached
  openings_omitted_other     supplied openings missing from the IFC without a review flag
  semantic_misclassification matched room (IoU >= 0.5, class-agnostic) with the wrong room class
  missed_rooms / spurious_rooms   GT rooms without a match / predicted rooms without a match
  wall_recall_low / opening_recall_low   (optional, from the wall/opening report)
"""
from __future__ import annotations
import collections
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely.geometry import shape
from shapely.ops import unary_union
from src.eval.tier2_vec import ROOMS

ROOM_IOU = 0.5
WALL_RECALL_LOW = 0.5
OPENING_RECALL_LOW = 0.5


def _label(c):
    try:
        from src.config import INDEX_TO_LABEL
        return INDEX_TO_LABEL.get(int(c), str(c))
    except Exception:
        return str(c)


def gt_error_kind(message):
    m = (message or '').lower()
    if 'invalid/degenerate' in m or 'degenerate' in m or 'invalid polygon' in m:
        return 'invalid_or_degenerate_polygon'
    if 'outside native bounds' in m or 'outside' in m:
        return 'polygon_outside_native_bounds'
    if 'unsupported' in m or 'transform' in m:
        return 'unsupported_annotation'
    if 'strict vector raster' in m:
        return 'raster_mismatch'
    return 'other'


def export_error_kind(message):
    m = (message or '').lower()
    if 'invalid wall host' in m:
        return 'invalid_wall_host_geometry'
    if 'window' in m and 'level' in m:
        return 'window_levels'
    return (message or 'unknown').split(':')[0].strip().lower().replace(' ', '_') or 'unknown'


def _room_instances(features, grouped):
    groups = collections.defaultdict(list)
    for i, f in enumerate(features):
        if f['class_id'] in ROOMS:
            key = (f['class_id'], f.get('source_id', f'feature:{i}')) if grouped else (f['class_id'], i)
            groups[key].append(shape(f['geometry']))
    out = []
    for (c, _), parts in groups.items():
        g = unary_union(parts)
        for p in ([g] if g.geom_type == 'Polygon' else list(getattr(g, 'geoms', []))):
            if p.geom_type == 'Polygon' and p.area > 0:
                out.append((int(c), p))
    return out


def room_semantic_confusion(prediction, truth, threshold=ROOM_IOU):
    """Class-agnostic one-to-one room matching; classify matches as correct/misclassified."""
    gt, pred = _room_instances(truth, True), _room_instances(prediction, False)
    if not gt or not pred:
        return {'gt_rooms': len(gt), 'pred_rooms': len(pred), 'matched': 0, 'correct_class': 0, 'misclassified': 0,
                'missed': len(gt), 'spurious': len(pred), 'confusions': {}}
    iou = np.zeros((len(gt), len(pred)))
    for i, (_, g) in enumerate(gt):
        for j, (_, p) in enumerate(pred):
            u = g.union(p).area
            iou[i, j] = g.intersection(p).area / u if u else 0.
    rows, cols = linear_sum_assignment(-iou)
    pairs = [(i, j) for i, j in zip(rows, cols) if iou[i, j] >= threshold]
    confusions = collections.Counter()
    wrong = 0
    for i, j in pairs:
        if gt[i][0] != pred[j][0]:
            wrong += 1
            confusions[f'{_label(gt[i][0])}->{_label(pred[j][0])}'] += 1
    return {'gt_rooms': len(gt), 'pred_rooms': len(pred), 'matched': len(pairs), 'correct_class': len(pairs) - wrong,
            'misclassified': wrong, 'missed': len(gt) - len(pairs), 'spurious': len(pred) - len(pairs),
            'confusions': dict(confusions)}


def classify(record, prediction=None, truth=None, payload=None, wall_opening=None):
    """Categories and details for one plan/pathway record (a runner ``result.json`` dict)."""
    categories, details = [], {}
    gt_error = record.get('gt_error')
    if gt_error:
        categories.append(f'gt_parse:{gt_error_kind(gt_error)}')
        details['gt_error'] = gt_error
    if record.get('export_error'):
        categories.append(f'export_failure:{export_error_kind(record["export_error"])}')
        details['export_error'] = record['export_error']
    elif record.get('status') == 'failure':
        categories.append('prediction_failure')
        details['error'] = record.get('error')
    compliance = record.get('compliance') or {}
    if not record.get('export_error') and compliance:
        if compliance.get('express_pass') is False:
            categories.append('ifc_express_fail')
        if compliance.get('ids_pass') is False:
            categories.append('ids_fail')
        if compliance.get('ids_extended_pass') is False:
            categories.append('ids_extended_fail')
        for name, check in (compliance.get('project_checks') or {}).items():
            if not check.get('pass', True):
                categories.append(f'project_check_fail:{name}')
        omitted = sum((compliance.get('omitted_counts') or {}).get(k, 0) for k in ('doors', 'windows'))
        if omitted:
            flagged = 0
            if payload is not None:
                from src.eval.tier2_openings import requires_review
                flagged = sum(requires_review(e) for k in ('doors', 'windows') for e in payload.get(k, []))
            details['openings_omitted'] = omitted
            details['openings_flagged_for_review'] = flagged
            if flagged:
                categories.append('openings_omitted_by_abstention')
            if omitted > flagged:
                categories.append('openings_omitted_other')
    if prediction is not None and truth is not None:
        semantic = room_semantic_confusion(prediction, truth)
        details['rooms'] = semantic
        if semantic['misclassified']:
            categories.append('semantic_misclassification')
        if semantic['missed']:
            categories.append('missed_rooms')
        if semantic['spurious']:
            categories.append('spurious_rooms')
    if wall_opening:
        recall = (wall_opening.get('tier2_walls') or {}).get('length_recall')
        if recall is not None and recall < WALL_RECALL_LOW:
            categories.append('wall_recall_low')
        orecall = ((wall_opening.get('tier3_openings') or {}).get('openings') or {}).get('recall')
        if orecall is not None and orecall < OPENING_RECALL_LOW:
            categories.append('opening_recall_low')
        details['wall_length_recall'] = recall
        details['opening_recall'] = orecall
    return {'categories': categories or ['none_detected'], 'details': details}


def collect(run_dir, pathways=('full',), wall_opening_dir=None):
    """Classify every plan of a saved run; verifies nothing beyond reading (see report.py for seals)."""
    from src.eval.artifacts import read_json
    root = Path(run_dir)
    manifest = read_json(root / 'run.json')
    plans, counts, confusion = [], collections.Counter(), collections.Counter()
    for sample in manifest['samples']:
        sdir = root / 'samples' / sample['artifact_id']
        truth = read_json(sdir / 'gt_features.json') if (sdir / 'gt_features.json').exists() else None
        for pathway in pathways:
            folder = sdir / pathway.replace(':', '_')
            if not (folder / 'result.json').exists():
                plans.append({'sample_id': sample['sample_id'], 'pathway': pathway, 'categories': ['missing_artifact'], 'details': {}})
                counts['missing_artifact'] += 1
                continue
            record = read_json(folder / 'result.json')
            prediction = read_json(folder / 'features.json') if (folder / 'features.json').exists() else None
            payload = read_json(folder / 'ifc_payload.json') if (folder / 'ifc_payload.json').exists() else None
            extra = None
            if wall_opening_dir:
                f = Path(wall_opening_dir) / 'plans' / sample['artifact_id'] / f'{pathway.replace(":", "_")}.json'
                extra = read_json(f) if f.exists() else None
            result = classify(record, prediction, truth, payload, extra)
            plans.append({'sample_id': sample['sample_id'], 'pathway': pathway, 'status': record.get('status'), **result})
            for c in result['categories']:
                counts[c.split(':')[0] if c.startswith(('gt_parse', 'export_failure', 'project_check_fail')) else c] += 1
                if c.startswith(('gt_parse', 'export_failure', 'project_check_fail')):
                    counts[c] += 1
            confusion.update(result['details'].get('rooms', {}).get('confusions', {}))
    return {'scope': 'diagnostic taxonomy over saved artifacts; categories are labels, not causes',
            'run': str(root), 'pathways': list(pathways), 'plan_pathways': len(plans),
            'category_counts': dict(sorted(counts.items())), 'room_confusions_gt_to_pred': dict(confusion.most_common()),
            'plans': plans}
