"""Wall-correspondence and opening-correspondence metrics from saved pathway artifacts.

``evaluate_folder`` reads only files already written by the runner (features.json, scene.json,
ifc_payload.json) plus GT features.  It never runs the network and has no test-split option.

Post-hoc CLI over an existing run (writes to a separate report directory, never touches the run):

    python -m src.eval.artifact_metrics --run outputs/val-evaluation/subset-78 --report-output results/val-subset78-wall-opening
"""
from __future__ import annotations
import argparse
from pathlib import Path
from src.eval.artifacts import read_json, write_json
from src.eval.dataset import sha256
from src.eval import tier2_walls, tier2_openings


def evaluate_folder(folder, truth, size, gt_segments=None):
    folder = Path(folder)
    features = read_json(folder / 'features.json')
    scene = read_json(folder / 'scene.json') if (folder / 'scene.json').exists() else None
    payload = read_json(folder / 'ifc_payload.json') if (folder / 'ifc_payload.json').exists() else None
    if gt_segments is None:
        gt_segments = tier2_walls.decompose_features(truth, size)
    pred_segments = tier2_walls.decompose_features(features, size)
    wall_metrics, wall_match = tier2_walls.evaluate_segments(gt_segments, pred_segments)
    wall_metrics['method'] = 'centreline segment correspondence (see src/eval/README.md)'
    pred_openings = tier2_openings.predicted_openings(payload=payload, features=features, scene=scene)
    opening_metrics = tier2_openings.evaluate(pred_openings, tier2_openings.gt_openings(truth), pred_segments, gt_segments, wall_match)
    opening_metrics['prediction_source'] = pred_openings[0]['source'] if pred_openings else ('payload' if payload else 'features+scene')
    return {'tier2_walls': wall_metrics, 'tier3_openings': opening_metrics}


def _integrity(folder):
    record = read_json(Path(folder) / 'result.json')
    bad = [r for r, c in record.get('artifact_sha256', {}).items() if not (Path(folder) / r).is_file() or sha256(Path(folder) / r) != c]
    bad += [r for r, c in record.get('shared_artifact_sha256', {}).items() if not (Path(folder).parent / r).is_file() or sha256(Path(folder).parent / r) != c]
    return record, bad


def rescore_run(run_dir, report_output, pathways=None):
    """Recompute the new metrics for every plan of a saved run; verifies artifact checksums first."""
    from src.eval import report
    from PIL import Image
    root = Path(run_dir)
    manifest = read_json(root / 'run.json')
    pathways = pathways or manifest['pathways']
    records, skipped = [], []
    for sample in manifest['samples']:
        sdir = root / 'samples' / sample['artifact_id']
        if not (sdir / 'gt_features.json').exists():
            skipped.append({'sample_id': sample['sample_id'], 'reason': 'no usable GT (gt_features.json absent)'})
            continue
        truth = read_json(sdir / 'gt_features.json')
        with Image.open(sdir / 'gt_mask.png') as im:
            size = im.size
        gt_segments = tier2_walls.decompose_features(truth, size)
        for pathway in pathways:
            folder = sdir / pathway.replace(':', '_')
            if not (folder / 'features.json').exists():
                skipped.append({'sample_id': sample['sample_id'], 'pathway': pathway, 'reason': 'no features.json'})
                continue
            record, bad = _integrity(folder)
            if bad:
                skipped.append({'sample_id': sample['sample_id'], 'pathway': pathway, 'reason': 'artifact checksum mismatch', 'files': bad})
                continue
            metrics = evaluate_folder(folder, truth, size, gt_segments)
            write_json(Path(report_output) / 'plans' / sample['artifact_id'] / f"{pathway.replace(':', '_')}.json",
                       {'sample_id': sample['sample_id'], 'pathway': pathway, **metrics})
            records.append({'sample_id': sample['sample_id'], 'cohort': sample.get('cohort') or 'unknown', 'pathway': pathway,
                            'status': 'ok', 'gt_available': True, 'metrics': metrics, 'compliance': {}})
    summary = report.summarize(records, {'source_run': str(root), 'scope': 'diagnostic: held-out-validation subset; checkpoint selected on validation; never the official test split', 'skipped': skipped})
    write_json(Path(report_output) / 'summary.json', summary)
    return summary, records, skipped


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--run', required=True)
    ap.add_argument('--report-output', required=True)
    ap.add_argument('--pathways', nargs='+')
    args = ap.parse_args()
    summary, records, skipped = rescore_run(args.run, args.report_output, args.pathways)
    print(f'{len(records)} plan-pathways scored, {len(skipped)} skipped')


if __name__ == '__main__':
    main()
