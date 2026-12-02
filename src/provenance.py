"""Portable data contracts and source snapshots for reproducible experiments."""
from __future__ import annotations
import hashlib
import json
import platform
import subprocess
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
from src import config as cfg


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def data_contract(dataset=None) -> dict:
    dataset = dataset or cfg.DATASET
    result = {
        'dataset': dataset, 'taxonomy': cfg.TAXONOMY_VERSION,
        'labels': cfg.INDEX_TO_LABEL, 'mapping': cfg.SVG_SUBTYPE_TO_FUSE,
        'rasterizer_sha256': sha256(Path(__file__).with_name('svg_to_mask.py')),
        'builder_sha256': sha256(Path(__file__).with_name('build_lmdb.py')),
        'canvas': 'top-left-white-pad-max-png-svg-v1',
    }
    if dataset == 'cubicasa5k':
        result['split_sha256'] = {s: sha256(p) for s, p in cfg.CUBICASA_SPLITS.items()}
    # Normalize integer JSON keys before comparing saved and live contracts.
    return json.loads(json.dumps(result))


def validate_cache(dataset=None) -> dict:
    dataset = dataset or cfg.DATASET
    if not cfg.MANIFEST_PATH.is_file():
        raise RuntimeError('Missing cache manifest. Run make cache first.')
    manifest = json.loads(cfg.MANIFEST_PATH.read_text())
    if manifest.get('contract') != data_contract(dataset):
        raise RuntimeError('Stale cache/taxonomy/splits. Rebuild with python -m src.build_lmdb --force.')
    import lmdb
    import pickle
    for split in ('train', 'val', 'test') if dataset == 'cubicasa5k' else ('train', 'val'):
        if dataset == 'cubicasa5k' and manifest.get(f'{split}_count') != {'train': 4200, 'val': 400, 'test': 400}[split]:
            raise RuntimeError(f'{split}: incomplete official partition')
        path = cfg.CACHE_DIR / f'{split}.lmdb'
        with lmdb.open(str(path), subdir=False, readonly=True, lock=False) as env:
            with env.begin() as txn:
                raw = txn.get(b'__contract__')
                if raw is None or raw.decode() != digest(manifest['contract']):
                    raise RuntimeError(f'{path}: data contract mismatch')
                if pickle.loads(txn.get(b'__len__')) != manifest[f'{split}_count']:
                    raise RuntimeError(f'{path}: sample count mismatch')
    return manifest


def run_manifest() -> dict:
    settings = {k: getattr(cfg, k) for k in (
        'BACKBONE', 'BACKBONE_OUT_INDICES', 'DECODER_DIM', 'USE_ATTENTION', 'ATTN_STRIDE',
        'NUM_ROOM_CLASSES', 'NUM_BD_CLASSES', 'INPUT_SIZE', 'SEED', 'BATCH_SIZE',
        'EPOCHS', 'LR', 'LR_MIN', 'WEIGHT_DECAY', 'LOSS_TYPE', 'ROOM_CLASS_WEIGHTS',
        'BD_CLASS_WEIGHTS', 'TASK_WEIGHTING', 'TASK_WEIGHT_ROOM', 'TASK_WEIGHT_BD',
        'USE_AMP', 'AMP_INIT_SCALE', 'GRAD_CLIP', 'CKPT_EVERY', 'NUM_WORKERS',
    )}
    if cfg.MODEL_ARCH != 'hrnet':
        # Default HRNet manifests stay byte-compatible with pre-G10 runs (no new keys).
        settings['MODEL_ARCH'] = cfg.MODEL_ARCH
        for k in ('DLV3_BACKBONE', 'DLV3_OUT_INDICES', 'DLV3_OUTPUT_STRIDE', 'DLV3_ASPP_RATES',
                  'DLV3_ASPP_DIM', 'DLV3_LOWLEVEL_DIM'):
            settings[k] = getattr(cfg, k)
    source = {str(p.relative_to(cfg.REPO_ROOT)): sha256(p)
              for p in sorted((cfg.REPO_ROOT / 'src').rglob('*.py'))}
    for name in ('cleanup.py', 'ifc.py', 'mapping.json'):
        source[name] = sha256(cfg.REPO_ROOT / name)
    try:
        git_sha = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=cfg.REPO_ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        git_sha = None
    packages = {}
    for name in ('torch', 'torchvision', 'timm', 'numpy', 'Pillow', 'lmdb', 'ifcopenshell'):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    candidates = cfg.HRNET_LOCAL_CANDIDATES if cfg.MODEL_ARCH == 'hrnet' else cfg.DLV3_LOCAL_CANDIDATES
    weights = next((p for p in candidates if p.is_file()), None)
    return json.loads(json.dumps({
        'settings': settings, 'data_contract': data_contract(), 'source_sha256': source,
        'git_sha': git_sha, 'python': platform.python_version(), 'platform': platform.platform(),
        'packages': packages, 'device': str(cfg.DEVICE),
        'pretrained_sha256': sha256(weights) if weights else None,
        'cache_manifest_sha256': sha256(cfg.MANIFEST_PATH),
    }))
