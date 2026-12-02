#!/usr/bin/env python3
"""Why does an exported IFC omit doors/windows that the reconstructed scene contains?

Classifies every opening in each plan's saved ``ifc_payload.json`` (full pathway) by the
exporter's own skip rule (``ifc._opening_requires_review``) and cross-checks the counts
against ``export.log`` warnings and ``compliance.omitted_counts`` in ``per_plan.csv``.
Pure function over saved artifacts. Writes ``ifc_omission_breakdown.json`` into the run's
results directory.
"""
from pathlib import Path
import argparse
import collections
import csv
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ifc import _opening_requires_review  # the exact rule the exporter applies


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--artifacts', default='outputs/val-evaluation/subset-78')
    parser.add_argument('--results', default='results/val-pilot-78')
    args = parser.parse_args()
    artifacts, results = ROOT / args.artifacts, ROOT / args.results

    # per-plan omitted counts as reported by the compliance check
    omitted_reported = collections.Counter()
    for row in csv.DictReader((results / 'per_plan.csv').open()):
        if row['pathway'] == 'full' and row['status'] == 'ok':
            for kind in ('doors', 'windows'):
                omitted_reported[kind] += int(float(row[f'compliance.omitted_counts.{kind}'] or 0))

    totals, flagged = collections.Counter(), collections.Counter()
    reasons, log_skips = collections.Counter(), 0
    plans = 0
    for payload_path in sorted((artifacts / 'samples').glob('*/full/ifc_payload.json')):
        plans += 1
        payload = json.loads(payload_path.read_text())
        for kind in ('doors', 'windows'):
            for entry in payload.get(kind, []):
                totals[kind] += 1
                if _opening_requires_review(entry):
                    flagged[kind] += 1
                    reasons[(entry.get('repair_reason') or 'unspecified')[:100]] += 1
        log = (payload_path.parent / 'export.log').read_text()
        log_skips += log.count('has unresolved geometry or host support. Skipping.')
        if 'Could not find a nearby wall' in log:
            reasons['NO_HOST_WALL (exporter)'] += log.count('Could not find a nearby wall')
    result = {
        'artifacts': args.artifacts,
        'plans_with_payload': plans,
        'openings_in_payload': dict(totals),
        'openings_skipped_by_review_rule': dict(flagged),
        'share_skipped': {k: flagged[k] / totals[k] for k in totals},
        'export_log_skip_warnings': log_skips,
        'skip_reasons': dict(reasons.most_common()),
        'compliance_omitted_total_usable_gt_plans': dict(omitted_reported),
        'note': ('Skip rule is the exporter\'s own abstention on openings the cleanup stage could '
                 'not attach to a supported wall; it is by design, not an export defect. Payload '
                 'totals and compliance omitted totals both cover every successful full export '
                 '(including the 13 plans without usable GT), so the two must be equal; '
                 'scripts/abstract_numbers.py reports the usable-GT subset only.'),
        'skipped_equals_compliance_omitted': dict(flagged) == dict(omitted_reported),
    }
    out = results / 'ifc_omission_breakdown.json'
    out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
