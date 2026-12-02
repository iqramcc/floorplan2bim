"""Evaluate one frozen checkpoint on a cached split at training resolution.

This is a segmentation baseline, not the planned native-resolution BIM benchmark.
"""
import argparse
import json
import math
from pathlib import Path
import torch
from src import config as cfg
from src.provenance import validate_cache, sha256
from src.model import check_arch_settings, build_model
from src.train import _make_loader, evaluate


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ckpt', type=Path, required=True)
    ap.add_argument('--split', choices=['val', 'test'], default='val')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    cache = validate_cache()
    if args.out.exists():
        raise SystemExit(f'Refusing to overwrite {args.out}')
    state = torch.load(args.ckpt, map_location='cpu', weights_only=True)
    manifest = state.get('manifest')
    if not manifest or manifest['data_contract'] != cache['contract']:
        raise ValueError('Checkpoint taxonomy/data contract mismatch or missing manifest')
    arch = check_arch_settings(manifest)
    if json.loads(json.dumps(cfg.INPUT_SIZE)) != manifest['settings']['INPUT_SIZE']:
        raise ValueError('Checkpoint/config mismatch: INPUT_SIZE')
    model = build_model(arch, pretrained=False).to(cfg.DEVICE)
    model.load_state_dict(state['model'])
    loader = _make_loader(cfg.CACHE_DIR / f'{args.split}.lmdb', augment=False, shuffle=False)
    miou, per_class, losses = evaluate(model, loader)
    result = {'split': args.split, 'sample_count': len(loader.dataset),
              'resolution': [cfg.INPUT_SIZE, cfg.INPUT_SIZE],
              'metric': 'pooled fused-class mIoU, includes background, absent unions excluded',
              'miou': miou, 'per_class_iou': {cfg.INDEX_TO_LABEL[i]: v if math.isfinite(v) else None
                                            for i, v in enumerate(per_class)},
              'checkpoint_sha256': sha256(args.ckpt), 'epoch': state['epoch'],
              'cache_manifest_sha256': sha256(cfg.MANIFEST_PATH),
              'training_manifest': manifest}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(f'{args.split} mIoU={miou:.5f}; saved {args.out}')


if __name__ == '__main__':
    main()
