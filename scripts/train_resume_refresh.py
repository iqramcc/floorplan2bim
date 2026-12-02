"""Prepare a long-running training run for `--resume` when unrelated source files drifted.

`src.train --resume` refuses to continue if ANY file under src/ (plus cleanup.py, ifc.py,
mapping.json) differs from the hashes in the run's manifest.json. On a shared checkout
other people keep editing geometry/eval code while a multi-hour training run is live, so a
plain resume would be refused even though nothing that affects training changed.

This tool checks that every TRAINING-RELEVANT file (model, train, config, losses, dataset,
provenance, rasterizer, LMDB builder, monitor, taxonomy inputs) is byte-identical to the
manifest; if so it backs the manifest up and rewrites only the other hashes, recording the
originals under `source_sha256_at_launch`. If a training-relevant file differs it refuses.

    python -m scripts.train_resume_refresh checkpoints/web3/deeplabv3plus_seed8964          # dry run
    python -m scripts.train_resume_refresh checkpoints/web3/deeplabv3plus_seed8964 --apply
"""
from __future__ import annotations
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAINING_RELEVANT = (
    'src/__init__.py', 'src/config.py', 'src/model.py', 'src/train.py', 'src/losses.py',
    'src/dataset.py', 'src/provenance.py', 'src/svg_to_mask.py', 'src/build_lmdb.py',
    'src/cubicasa.py', 'src/training_monitor.py', 'src/download_model.py',
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('run', type=Path)
    p.add_argument('--apply', action='store_true')
    a = p.parse_args(argv)
    path = (a.run / 'manifest.json') if a.run.is_dir() else a.run
    manifest = json.loads(path.read_text())
    saved = manifest['source_sha256']
    live = {str(f.relative_to(ROOT)): sha(f) for f in sorted((ROOT / 'src').rglob('*.py'))}
    for name in ('cleanup.py', 'ifc.py', 'mapping.json'):
        live[name] = sha(ROOT / name)
    drift = sorted(k for k in set(saved) | set(live) if saved.get(k) != live.get(k))
    relevant = [k for k in drift if k in TRAINING_RELEVANT]
    print(f'{len(drift)} drifted/added/removed files; training-relevant: {relevant or "none"}')
    for k in drift:
        print('  ', 'TRAINING' if k in TRAINING_RELEVANT else 'other   ', k)
    if relevant:
        print('REFUSING: training-relevant source changed; resume would not be the same recipe.')
        return 1
    if not a.apply:
        print('dry run; pass --apply to rewrite the manifest (backup kept next to it)')
        return 0
    shutil.copy2(path, path.with_name(path.name + '.pre-refresh'))
    manifest.setdefault('source_sha256_at_launch', saved)
    manifest['source_sha256'] = live
    path.write_text(json.dumps(manifest, indent=2, allow_nan=False))
    print(f'manifest updated: {path}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
