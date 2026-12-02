#!/usr/bin/env python3
"""Hash-snapshot ``cleanup.clean_features`` on saved inputs (identity gate for refactors).

Run once BEFORE a change, once after; compare with ``--compare``:

    .venv/bin/python scripts/snapshot_cleanup.py --out $SCRATCH/before --store
    .venv/bin/python scripts/snapshot_cleanup.py --out $SCRATCH/after --compare $SCRATCH/before

For every ``<root>/samples/<id>/<pathway>/input_features.json`` (pathways full, oracle,
ablate_wall, ablate_room) the saved input is cleaned with the same environment that
``src/eval/pathways.py`` uses, and the SHA-256 of the canonical JSON of (a) the final
features and (b) each audited stage is stored.  ``--store`` additionally keeps the output
features (gz) so a later run can verify that a change only removed zero-area material.
Nothing is written under results/.
"""
from __future__ import annotations
import argparse, concurrent.futures as cf, gzip, hashlib, json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEFAULT_ROOTS = ['outputs/val-evaluation/subset-78', 'outputs/val-evaluation/ablations-20',
                 'outputs/hackathon/evaluation-v2', 'outputs/hackathon/subset-20pct-v2',
                 'outputs/hackathon/pilot', 'outputs/hackathon/pilot-v2', 'outputs/hackathon/bundles-7']
PATHWAYS = {'full': 'full', 'oracle': 'oracle', 'ablate_wall': 'ablate:wall', 'ablate_room': 'ablate:room'}


def canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()


def digest(obj) -> str:
    return hashlib.sha256(canon(obj)).hexdigest()


def discover(roots, pathways):
    items = []
    for root in roots:
        base = Path(root) if Path(root).is_absolute() else ROOT / root
        for path in sorted(base.glob('samples/*/*/input_features.json')):
            folder = path.parent
            if folder.name not in pathways or not (folder / 'scene.json').exists():
                continue
            items.append((str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path), folder.name))
    return items


def run_one(job):
    rel, pathway, store_dir, extra_env = job
    path = ROOT / rel
    for key in ('FP_OPENING_FIT', 'FP_THRESHOLDS'):  # never inherit a caller's switches
        os.environ.pop(key, None)
    for key, value in extra_env.items():
        os.environ[key] = value
    from cleanup import clean_features
    from src.eval.pathways import stage_environment
    raw = json.loads(path.read_text())
    size = tuple(json.loads((path.parent / 'scene.json').read_text())['image_size'])
    stages = {}
    t = time.time()
    try:
        with stage_environment(PATHWAYS[pathway]):
            for key, value in extra_env.items():  # stage_environment clears FP_WALL/ROOM only
                os.environ[key] = value
            out = clean_features(raw, image_size=size,
                                 audit=lambda stage, snap: stages.__setitem__(stage, digest(snap)))
    except Exception as exc:  # recorded, identity then requires the same failure
        return rel, {'pathway': pathway, 'error': f'{type(exc).__name__}: {exc}'[:300]}
    rec = {'pathway': pathway, 'size': list(size), 'sha256': digest(out), 'stages': stages,
           'n': len(out), 'seconds': round(time.time() - t, 3)}
    if store_dir:
        target = Path(store_dir) / 'features' / (rel.replace('/', '__') + '.json.gz')
        target.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(target, 'wt') as fh:
            json.dump(out, fh)
    return rel, rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True, help='directory for snapshot.json (+ features/ with --store)')
    ap.add_argument('--roots', nargs='*', default=DEFAULT_ROOTS)
    ap.add_argument('--pathways', nargs='*', default=list(PATHWAYS))
    ap.add_argument('--limit', type=int, default=0, help='first N inputs only (debug)')
    ap.add_argument('--workers', type=int, default=min(12, os.cpu_count() or 1))
    ap.add_argument('--store', action='store_true', help='also keep output features (gz)')
    ap.add_argument('--compare', help='earlier snapshot directory; exit 1 on any difference')
    ap.add_argument('--env', nargs='*', default=[], help='KEY=VALUE overrides for the run')
    args = ap.parse_args()
    extra = dict(e.split('=', 1) for e in args.env)
    items = discover(args.roots, set(args.pathways))
    if args.limit:
        items = items[:args.limit]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(rel, pw, str(out) if args.store else None, extra) for rel, pw in items]
    result = {}
    with cf.ProcessPoolExecutor(args.workers) as pool:
        for rel, rec in pool.map(run_one, jobs, chunksize=4):
            result[rel] = rec
    (out / 'snapshot.json').write_text(json.dumps(result, indent=1, sort_keys=True))
    errors = sum('error' in r for r in result.values())
    print(f'{len(result)} inputs hashed ({errors} raised) -> {out / "snapshot.json"}')
    if args.compare:
        before = json.loads((Path(args.compare) / 'snapshot.json').read_text())
        key = lambda r: r.get('sha256', r.get('error'))
        diff = [k for k in sorted(set(before) | set(result)) if key(before.get(k, {})) != key(result.get(k, {}))]
        stage_diff = [k for k in sorted(set(before) & set(result)) if before[k].get('stages') != result[k].get('stages')]
        print(f'identical final hashes: {len(result) - len(diff)}/{len(result)}; differing: {len(diff)}; '
              f'stage-hash differences: {len(stage_diff)}')
        for k in diff[:20]:
            print('  differs:', k)
        sys.exit(1 if diff else 0)


if __name__ == '__main__':
    main()
