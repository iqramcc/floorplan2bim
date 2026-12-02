#!/usr/bin/env python3
"""Classify per-plan failures of a saved evaluation run into a JSON file.

    .venv/bin/python scripts/failure_taxonomy.py --run outputs/val-evaluation/subset-78 \
        --output results/val-subset78-wall-opening/failure_taxonomy.json [--pathways raw full] \
        [--wall-opening-report results/val-subset78-wall-opening]

Pure function over saved artifacts (result.json, features.json, gt_features.json, ifc_payload.json).
No network inference; there is no test-split option.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.eval.artifacts import write_json  # noqa: E402
from src.eval.failure_taxonomy import collect  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--run', default='outputs/val-evaluation/subset-78')
    ap.add_argument('--output', required=True)
    ap.add_argument('--pathways', nargs='+', default=['full'])
    ap.add_argument('--wall-opening-report', help='directory written by python -m src.eval.artifact_metrics')
    args = ap.parse_args()
    result = collect(ROOT / args.run, args.pathways, args.wall_opening_report)
    write_json(args.output, result)
    print(f"{result['plan_pathways']} plan-pathways -> {args.output}")
    for key, value in result['category_counts'].items():
        print(f'  {key}: {value}')


if __name__ == '__main__':
    main()
