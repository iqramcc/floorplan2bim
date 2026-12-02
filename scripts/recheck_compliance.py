#!/usr/bin/env python3
"""Re-run EXPRESS, IDS (v2) and project checks on the saved IFC files of an existing run.

    .venv/bin/python scripts/recheck_compliance.py --run outputs/val-evaluation/subset-78 \
        --pathways full --output results/val-subset78-wall-opening/compliance_full.json

Reads only model.ifc / ifc_payload.json written earlier; verifies the run's saved checksums first;
writes a separate JSON (the run directory is not modified). No network inference.
"""
import argparse
import collections
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.eval import compliance  # noqa: E402
from src.eval.artifacts import read_json, write_json  # noqa: E402
from src.eval.artifact_metrics import _integrity  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--run', default='outputs/val-evaluation/subset-78')
    ap.add_argument('--pathways', nargs='+', default=['full'])
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    root = ROOT / args.run
    manifest = read_json(root / 'run.json')
    plans, skipped = [], []
    for sample in manifest['samples']:
        for pathway in args.pathways:
            folder = root / 'samples' / sample['artifact_id'] / pathway.replace(':', '_')
            if not (folder / 'model.ifc').exists() or not (folder / 'ifc_payload.json').exists():
                skipped.append({'sample_id': sample['sample_id'], 'pathway': pathway, 'reason': 'no exported IFC'})
                continue
            if _integrity(folder)[1]:
                skipped.append({'sample_id': sample['sample_id'], 'pathway': pathway, 'reason': 'checksum mismatch'})
                continue
            r = compliance.evaluate(folder / 'model.ifc', read_json(folder / 'ifc_payload.json'))
            plans.append({'sample_id': sample['sample_id'], 'pathway': pathway,
                          **{k: r[k] for k in ('express_pass', 'ids_pass', 'ids_extended_pass', 'project_checks_pass', 'payload_checks_pass', 'exported_host_pass')},
                          'failed_project_checks': [k for k, v in r['project_checks'].items() if not v['pass']],
                          'failed_payload_checks': [k for k, v in r['payload_checks'].items() if not v['pass']],
                          'failed_ids_specifications': [s['name'] for s in r.get('ids_specifications', []) if not s['pass']]})
    keys = ('express_pass', 'ids_pass', 'ids_extended_pass', 'project_checks_pass', 'payload_checks_pass', 'exported_host_pass')
    summary = {p: {k: {'passed': sum(x[k] is True for x in plans if x['pathway'] == p), 'n': sum(x['pathway'] == p for x in plans)} for k in keys} for p in args.pathways}
    failures = collections.Counter(c for x in plans for c in x['failed_project_checks'] + x['failed_payload_checks'] + x['failed_ids_specifications'])
    write_json(args.output, {'scope': 'project checks over saved exports; not a BIM certificate', 'run': args.run, 'summary': summary,
                             'failing_check_counts': dict(failures), 'skipped': skipped, 'plans': plans})
    print(summary, dict(failures))


if __name__ == '__main__':
    main()
