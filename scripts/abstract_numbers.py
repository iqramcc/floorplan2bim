#!/usr/bin/env python3
"""Derive every number quoted in docs/ABSTRACT_SUBMISSION_FORMAL.md from a saved run.

Reads ``summary.json`` and ``per_plan.csv`` of an evaluation run (default
``results/val-pilot-78``) and writes ``abstract_numbers.json`` next to them, so each
abstract number has a file behind it. Pure function over saved artifacts; no recomputation
of metrics. Counts that are not in ``summary.json`` ("65 plans", "N of 65 pass IFC") are
derived from ``per_plan.csv`` here.
"""
from pathlib import Path
import argparse
import csv
import json
import math

ROOT = Path(__file__).resolve().parents[1]

ROOM_COUNT = 'tier3.room_count_absolute_error'
ROOM_PRECISION = 'tier2.rooms.precision_iou50'
ROOM_MATCHED_IOU = 'tier2.rooms.matched_iou_gt_denominator'
WALL_DISTANCE = 'tier2.wall_skeleton_diagnostic.symmetric_centerline_chamfer_px'


def metric(summary, pathway, name):
    entry = summary['pathways'][pathway]['metrics'][name]
    return {'mean': entry['mean'], 'ci95_mean': entry['ci95_mean'], 'n': entry['n'],
            'attempted_denominator': entry['attempted_denominator'], 'missing': entry['missing']}


def truthy(value):
    return str(value).strip().lower() == 'true'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', default='results/val-pilot-78')
    args = parser.parse_args()
    run = ROOT / args.run
    summary = json.loads((run / 'summary.json').read_text())
    rows = list(csv.DictReader((run / 'per_plan.csv').open()))
    full = [r for r in rows if r['pathway'] == 'full']
    raw = [r for r in rows if r['pathway'] == 'raw']
    gt_ok = {r['sample_id'] for r in raw if not r['gt_error']}
    full_gt = [r for r in full if r['sample_id'] in gt_ok]
    full_gt_ok = [r for r in full_gt if r['status'] == 'ok']
    full_gt_failed = [r['sample_id'] for r in full_gt if r['status'] != 'ok']

    def count(rows_, column):
        return sum(1 for r in rows_ if truthy(r.get(column, '')))

    omitted = {k: sum(int(float(r[f'compliance.omitted_counts.{k}'] or 0)) for r in full_gt_ok)
               for k in ('doors', 'windows')}
    supplied = {k: sum(int(float(r[f'compliance.supplied_counts.{k}'] or 0)) for r in full_gt_ok)
                for k in ('doors', 'windows')}
    result = {
        'source_run': args.run,
        'git_sha': summary['metadata']['provenance']['git_sha'],
        'run_key': summary['metadata']['run_key'],
        'selected_plans': len({r['sample_id'] for r in rows}),
        'plans_with_usable_gt': len(gt_ok),
        'plans_with_unusable_gt': len({r['sample_id'] for r in raw}) - len(gt_ok),
        'gt_errors': sorted({r['gt_error'] for r in raw if r['gt_error']}),
        'full_pathway_on_usable_gt': {
            'attempted': len(full_gt),
            'export_ok': len(full_gt_ok),
            'export_failed': full_gt_failed,
            'express_pass': count(full_gt_ok, 'compliance.express_pass'),
            'ids_pass': count(full_gt_ok, 'compliance.ids_pass'),
            'opening_export_complete': count(full_gt_ok, 'compliance.opening_export_complete'),
            'plans_with_omitted_openings': sum(
                1 for r in full_gt_ok if truthy(r['compliance.opening_export_complete']) is False),
            'omitted_openings_total': omitted,
            'supplied_openings_total': supplied,
        },
        'abstract_metrics': {
            name: {'raw': metric(summary, 'raw', name), 'full': metric(summary, 'full', name)}
            for name in (ROOM_COUNT, ROOM_PRECISION, ROOM_MATCHED_IOU, WALL_DISTANCE)
        },
    }
    for entry in result['abstract_metrics'].values():
        for side in ('raw', 'full'):
            if any(isinstance(v, float) and math.isnan(v) for v in (entry[side]['mean'],)):
                entry[side]['mean'] = None
    out = run / 'abstract_numbers.json'
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps(result, indent=2, sort_keys=True))
    print(f'wrote {out.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
