"""Inspect the local training environment without downloads or mutations."""
import argparse
import json
import platform
import shutil
import torch
from src import config as cfg
from src.cubicasa import validate_splits
from src.provenance import validate_cache


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--require-cuda', action='store_true')
    p.add_argument('--require-cache', action='store_true')
    args = p.parse_args()
    info = {'python': platform.python_version(), 'machine': platform.machine(),
            'torch': str(torch.__version__), 'cuda_available': torch.cuda.is_available(),
            'device': str(cfg.DEVICE), 'git_lfs_installed': shutil.which('git-lfs') is not None,
            'cache_dir': str(cfg.CACHE_DIR), 'run_dir': str(cfg.CKPT_DIR),
            'free_disk_GiB': round(shutil.disk_usage(cfg.REPO_ROOT).free / 1024**3, 1),
            'pretrained_present': any(p.is_file() for p in cfg.HRNET_LOCAL_CANDIDATES)}
    if cfg.DATASET == 'cubicasa5k':
        info['split_counts'] = {s: len(rows) for s, rows in validate_splits().items()}
    if torch.cuda.is_available():
        info['gpu_name'] = torch.cuda.get_device_name(0)
        info['gpu_memory_GiB'] = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1)
    if args.require_cache:
        validate_cache()
        info['cache'] = 'verified'
    print(json.dumps(info, indent=2))
    if args.require_cuda and not torch.cuda.is_available():
        raise SystemExit('CUDA is unavailable. Check the JetPack/PyTorch combination before training.')


if __name__ == '__main__':
    main()
