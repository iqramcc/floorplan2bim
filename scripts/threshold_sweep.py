#!/usr/bin/env python3
"""Sensitivity sweep of the hand-set cleanup tolerances on frozen validation predictions.

    .venv/bin/python scripts/threshold_sweep.py --run subset-78 --limit 3 --names room_partition.FILL_T --scales 0.5 1 1.5
    .venv/bin/python scripts/threshold_sweep.py --run subset-78            # full sweep (all thresholds x 5 scales)
    .venv/bin/python scripts/threshold_sweep.py --list                      # registered thresholds

Inputs are the frozen per-plan artifacts of ``outputs/val-evaluation/<run>`` (raw vectorised
network predictions ``full/input_features.json`` -- the same input ``src.eval.pathways.apply``
saved -- and ``gt_features.json``). Only plans with usable vector GT from the OFFICIAL VALIDATION
split are used; the ten development plans are excluded; any plan not listed in
data/cubicasa5k/val.txt (or listed in test.txt) aborts the run. There is no test option.

For each (threshold, scale) a fresh process is started with ``FP_THRESHOLDS`` set (module constants
are read at import), the full cleanup + scene is rebuilt per plan and scored with the existing
``src.eval.runner.evaluate_saved``: room count absolute error (tier3), room precision at IoU 0.5
(tier2.rooms) and the sampled wall-skeleton symmetric Chamfer (tier2.wall_skeleton_diagnostic).
Results: ``outputs/threshold_sweep/<run>/summary.json`` and ``summary.csv`` (means over plans, with
the plan count and the change against the 1.0x configuration).
"""
from __future__ import annotations
import argparse, csv, json, multiprocessing as mp, os, subprocess, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEFAULT_SCALES = (.5, .75, 1., 1.25, 1.5)
METRICS = {
    'room_count_abs_error': ('tier3', 'room_count_absolute_error'),
    'room_precision_iou50': ('tier2', 'rooms', 'precision_iou50'),
    'wall_chamfer_px': ('tier2', 'wall_skeleton_diagnostic', 'symmetric_centerline_chamfer_px'),
}
_STATE = {}


def dig(obj, path):
    for key in path:
        if not isinstance(obj, dict) or key not in obj:
            return None
        obj = obj[key]
    return obj


def usable_plans(run_dir: Path, limit=0, ids=None):
    """Validation plans with usable GT, development plans excluded; test leakage aborts."""
    val = {x.strip().strip('/') for x in (ROOT/'data/cubicasa5k/val.txt').read_text().splitlines() if x.strip()}
    test = {x.strip().strip('/') for x in (ROOT/'data/cubicasa5k/test.txt').read_text().splitlines() if x.strip()}
    dev = set(json.loads((ROOT/'outputs/geometry_validation/manifest.json').read_text())['ids'])
    plans = []
    for sample in sorted((run_dir/'samples').iterdir()):
        result_file = sample/'full'/'result.json'
        if not (sample/'gt_features.json').exists() or not result_file.exists() or not (sample/'full'/'input_features.json').exists():
            continue
        info = json.loads(result_file.read_text())
        plan_id = info['sample_id'].replace('__', '/', 1)
        if info.get('cohort') != 'held_out_validation':
            continue
        if plan_id in test or plan_id not in val:
            raise SystemExit(f'refusing: {plan_id} is not an official-validation plan')
        if plan_id in dev:
            continue
        plans.append({'id': plan_id, 'folder': str(sample)})
    if ids:
        plans = [p for p in plans if p['id'] in set(ids)]
    return plans[:limit] if limit else plans


def score_plan(plan):
    """Clean, build the scene and evaluate one plan under the current environment."""
    from cleanup import clean_features
    from src.eval.pathways import stage_environment
    from src.eval.runner import evaluate_saved
    from src.scene_model import build_scene
    from src.eval import tier2_vec
    folder = Path(plan['folder'])
    raw = json.loads((folder/'full'/'input_features.json').read_text())
    size = tuple(json.loads((folder/'full'/'scene.json').read_text())['image_size'])
    gt = json.loads((folder/'gt_features.json').read_text())
    try:
        with stage_environment('full'):
            features = clean_features(raw, image_size=size)
        scene = build_scene(features, size)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/'features.json').write_text(json.dumps(features))
            (Path(tmp)/'scene.json').write_text(json.dumps(scene, default=str))
            metrics = evaluate_saved(Path(tmp), gt, size, tier2_vec.wall_skeleton(gt, size))
    except Exception as exc:
        return {'id': plan['id'], 'error': f'{type(exc).__name__}: {exc}'[:200]}
    return {'id': plan['id'], **{name: dig(metrics, path) for name, path in METRICS.items()}}


def worker(args):
    """Score all plans in this process tree; the environment was set by the parent."""
    import src.thresholds as thresholds
    thresholds.load_all()
    thresholds.validate_environment()
    plans = json.loads(Path(args.plans).read_text())
    with mp.get_context('fork').Pool(args.workers) as pool:
        rows = pool.map(score_plan, plans, chunksize=1)
    Path(args.out).write_text(json.dumps(rows))


def aggregate(rows):
    out = {'plans': len(rows), 'failed': sum('error' in r for r in rows)}
    for name in METRICS:
        values = [r[name] for r in rows if r.get(name) is not None]
        out[name] = sum(values)/len(values) if values else None
        out[name + '_n'] = len(values)
    return out


def run_config(plans_file, config, workers, tmp):
    env = {k: v for k, v in os.environ.items() if not k.startswith('FP_THRESHOLD')}
    for key in ('FP_WALL_FIT', 'FP_ROOM_FIT', 'FP_OPENING_FIT'):
        env.pop(key, None)
    env.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    if config:
        env['FP_THRESHOLDS'] = json.dumps(config)
    out = Path(tmp)/f'rows-{abs(hash(json.dumps(config, sort_keys=True)))}.json'
    cmd = [sys.executable, str(Path(__file__).resolve()), '--worker', '--plans', str(plans_file),
           '--out', str(out), '--workers', str(workers)]
    subprocess.run(cmd, env=env, check=True, cwd=ROOT)
    return json.loads(out.read_text())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', help='directory name under outputs/val-evaluation (e.g. subset-78)')
    ap.add_argument('--root', default='outputs/val-evaluation')
    ap.add_argument('--names', nargs='*', help='thresholds to sweep (default: all registered)')
    ap.add_argument('--scales', nargs='*', type=float, default=list(DEFAULT_SCALES))
    ap.add_argument('--limit', type=int, default=0, help='first N usable plans only')
    ap.add_argument('--ids', nargs='*', help='restrict to these plan ids (category/number)')
    ap.add_argument('--workers', type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument('--out', help='default outputs/threshold_sweep/<run>')
    ap.add_argument('--list', action='store_true', help='print registered thresholds and exit')
    ap.add_argument('--markdown', action='store_true', help='print the thresholds as a markdown table and exit')
    ap.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    ap.add_argument('--plans', help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        return worker(args)
    import src.thresholds as thresholds
    rows = thresholds.table()
    if args.markdown:
        print('| Name | Default | Location | Role | Scaled value capped at |\n|---|---|---|---|---|')
        for name, default, file, line, role in rows:
            cap = thresholds.REGISTRY[name].get('high')
            print(f'| `{name}` | {default} | `{file}:{line}` | {role.replace("|", "/")} | {cap if cap is not None else ""} |')
        return
    if args.list:
        for name, default, file, line, role in rows:
            print(f'{name:48s} {default!s:8s} {file}:{line}  {role}')
        return
    if not args.run:
        ap.error('--run is required')
    registered = {r[0] for r in rows}
    names = args.names or sorted(registered)
    unknown = sorted(set(names)-registered)
    if unknown:
        ap.error(f'unknown thresholds: {unknown}')
    plans = usable_plans(ROOT/args.root/args.run, args.limit, args.ids)
    if not plans:
        raise SystemExit('no usable validation plans found')
    out_dir = Path(args.out) if args.out else ROOT/'outputs/threshold_sweep'/args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    plans_file = out_dir/'plans.json'
    plans_file.write_text(json.dumps(plans))
    configs = [('baseline', 1., {})] + [(n, s, {n: s}) for n in names for s in args.scales if s != 1.]
    results, started = [], time.time()
    with tempfile.TemporaryDirectory() as tmp:
        for name, scale, config in configs:
            rows_ = run_config(plans_file, config, args.workers, tmp)
            results.append({'threshold': name, 'scale': scale, **aggregate(rows_),
                            'errors': [r for r in rows_ if 'error' in r][:5]})
            r = results[-1]
            print(f"{name:48s} x{scale:<5} rooms|err|={r['room_count_abs_error']} prec50={r['room_precision_iou50']} "
                  f"chamfer={r['wall_chamfer_px']} failed={r['failed']}", flush=True)
    base = results[0]
    for r in results:
        for m in METRICS:
            r[m + '_delta'] = None if r[m] is None or base[m] is None else r[m]-base[m]
    summary = {'run': args.run, 'plans': [p['id'] for p in plans], 'scales': args.scales,
               'seconds': round(time.time()-started, 1), 'results': results,
               'scope': 'official validation, development plans excluded; diagnostics, not accuracy claims'}
    (out_dir/'summary.json').write_text(json.dumps(summary, indent=1))
    with open(out_dir/'summary.csv', 'w', newline='') as fh:
        cols = ['threshold', 'scale', 'plans', 'failed'] + [c for m in METRICS for c in (m, m + '_delta')]
        writer = csv.DictWriter(fh, cols, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(results)
    print('wrote', out_dir/'summary.json')


if __name__ == '__main__':
    main()
