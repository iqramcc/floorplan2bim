"""Configurable real HRNet train/checkpoint/resume/evaluate smoke test.

Run from repo root: OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m scripts.smoke_hrnet
Requires local CubiCasa5K and cached ImageNet weights; all outputs are temporary.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
# Run in a separate process to let FP_* configure every imported module consistently.
if '--worker' not in sys.argv:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    parser.add_argument('--input-size', type=int, default=64)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--web', action='store_true')
    parser.add_argument('--benchmark', action='store_true')
    args = parser.parse_args()
    from src.config import HRNET_LOCAL_CANDIDATES
    if not any(p.is_file() for p in HRNET_LOCAL_CANDIDATES):
        raise SystemExit('Run make weights before this offline smoke test')
    with tempfile.TemporaryDirectory() as tmp:
        env = {**os.environ, 'FP_DATASET': 'legacy', 'FP_CACHE_DIR': tmp+'/cache',
               'FP_CKPT_DIR': tmp+'/run', 'FP_INPUT_SIZE': str(args.input_size), 'FP_BATCH_SIZE': str(args.batch_size),
               'FP_NUM_WORKERS': str(args.workers), 'FP_EPOCHS': '1', 'FP_CKPT_EVERY': '1', 'FP_DEVICE': args.device,
               'SMOKE_WEB': '1' if args.web else '0', 'SMOKE_BENCHMARK': '1' if args.benchmark else '0'}
        subprocess.run([sys.executable, '-m', 'scripts.smoke_hrnet', '--worker'], env=env, check=True)
else:
    from src import config as c
    from src.build_lmdb import _write_lmdb
    from src.cubicasa import list_split
    from src.provenance import data_contract
    manifest = {'contract': data_contract(), 'purpose': 'temporary real HRNet smoke only'}
    for split in ('train', 'val'):
        entries = _write_lmdb(c.CACHE_DIR/f'{split}.lmdb', list_split(split, strict=True)[:max(2,c.BATCH_SIZE) if split == 'train' else 2], manifest['contract'])
        manifest[split] = entries
        manifest[f'{split}_count'] = len(entries)
    c.MANIFEST_PATH.write_text(json.dumps(manifest))
    if os.environ.get('SMOKE_BENCHMARK') == '1':
        subprocess.run([sys.executable,'-m','src.benchmark'], check=True)
    for command in (
        ['src.train'], ['src.train', '--resume'],
        ['src.evaluate', '--ckpt', str(c.CKPT_DIR/'best.pt'), '--split', 'val', '--out', str(c.CKPT_DIR/'eval.json')],
    ):
        subprocess.run([sys.executable, '-m', *command], check=True)
    history = json.loads((c.CKPT_DIR/'history.json').read_text())
    assert history[-1]['train']['optimizer_steps'] > 0, history
    result = json.loads((c.CKPT_DIR/'eval.json').read_text())
    assert result['sample_count'] == 2 and result['resolution'] == [c.INPUT_SIZE,c.INPUT_SIZE]
    print('REAL HRNET TRAIN / CHECKPOINT / RESUME / EVALUATE SMOKE PASSED')

    if os.environ.get('SMOKE_WEB') == '1':
        from fastapi.testclient import TestClient
        from web2.backend import app
        with TestClient(app) as client:
            status = client.get('/status').json()
            assert status['model_loaded'], status
            assert status['input_size'] == c.INPUT_SIZE, status
            sample = list_split('val', strict=True)[0][1]
            with sample.open('rb') as f:
                response = client.post('/predict', files={'image': ('plan.png', f, 'image/png')})
            assert response.status_code == 200, response.text
            assert response.json()['inference']['mode'] == 'whole_image'
            print('REAL CHECKPOINT WEB LOAD + IMAGE PREDICTION PASSED')
