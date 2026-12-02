"""One-command dataset -> preflight -> HRNet training on NVIDIA CUDA GPUs."""
from __future__ import annotations
import argparse
import datetime
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
from src.training_monitor import emit


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, default=None)
    p.add_argument('--data-root', type=Path)
    p.add_argument('--cache-dir', type=Path)
    p.add_argument('--batch-size', type=int)
    p.add_argument('--workers', type=int)
    p.add_argument('--epochs', type=int)
    p.add_argument('--seed', type=int)
    p.add_argument('--install-deps', action='store_true', help='Install extras with torch/torchvision versions constrained')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--prepare-only', action='store_true', help='Download/audit/cache/weights; no CUDA or training needed')
    p.add_argument('--check-only', action='store_true', help='Check the NVIDIA runtime and exit before downloads')
    p.add_argument('--dry-run', action='store_true', help='Print commands without importing torch or modifying files')
    args = p.parse_args(argv)
    for name in ('batch_size', 'epochs'):
        if getattr(args, name) is not None and getattr(args, name) < 1:
            p.error(f'--{name.replace("_", "-")} must be positive')
    if args.workers is not None and args.workers < 0:
        p.error('--workers must be nonnegative')
    if args.resume and args.prepare_only:
        p.error('--resume and --prepare-only cannot be combined')
    if args.check_only and args.prepare_only:
        p.error('--check-only and --prepare-only cannot be combined')
    return args


def configure(args):
    env = dict(os.environ)
    run = (args.run or Path(env.get('FP_CKPT_DIR', 'checkpoints/hrnet_seed8964'))).expanduser().resolve()
    saved = run.with_name(run.name + '.launch.json')
    if args.resume:
        if not saved.is_file():
            raise ValueError(f'Missing launch configuration {saved}; resume older runs with python -m src.train --resume')
        previous = json.loads(saved.read_text())
        env.update(previous['environment'])
    for name, key, default in (
        ('data_root','FP_CUBICASA_ROOT', str(ROOT/'data/cubicasa5k')),
        ('cache_dir','FP_CACHE_DIR', str(ROOT/'cache/coarse11-v2')),
        ('batch_size','FP_BATCH_SIZE','4'), ('workers','FP_NUM_WORKERS','2'),
        ('epochs','FP_EPOCHS','80'), ('seed','FP_SEED','8964'),
    ):
        value = getattr(args, name)
        if isinstance(value, Path):
            value = value.expanduser().resolve()
        if value is not None:
            if args.resume and env.get(key) != str(value):
                raise ValueError(f'Resume cannot change {key}; start a new run')
            env[key] = str(value)
        env.setdefault(key, default)
    env.update(FP_CKPT_DIR=str(run), FP_DATASET='cubicasa5k')
    # Explicit configuration beats auto-detection; never silently train on CPU.
    if not args.prepare_only:
        env['FP_DEVICE'] = 'cuda'
    return env, run, saved


def commands(args):
    if args.check_only:
        return []
    if args.resume:
        return [['src.doctor','--require-cache','--require-cuda'], ['src.train','--resume']]
    result = [['scripts.download_cubicasa'], ['src.doctor'], ['src.build_lmdb','--dataset','cubicasa5k'],
              ['src.download_model']]
    if not args.prepare_only:
        result += [['src.doctor','--require-cache','--require-cuda'],
                   ['src.sanity_checks','--check','svg'], ['src.sanity_checks','--check','shapes'],
                   ['src.benchmark'], ['src.sanity_checks','--check','overfit'], ['src.train']]
    return result


def main():
    args = parse_args()
    env, run, saved = configure(args)
    # Dashboard telemetry/control belongs to this invocation, not the saved recipe.
    if os.environ.get('FP_MONITOR_DIR'):
        env['FP_MONITOR_DIR'] = os.environ['FP_MONITOR_DIR']
    plan = commands(args)
    if args.dry_run:
        print(json.dumps({k:v for k,v in env.items() if k.startswith('FP_')}, indent=2))
        for command in plan:
            print(sys.executable, '-m', *command)
        return
    if not args.resume and not args.check_only and not args.prepare_only and run.exists() and any(run.iterdir()):
        raise SystemExit(f'Run directory is nonempty: {run}; use --resume or a new --run')
    os.chdir(ROOT)
    log_dir = ROOT/'logs'/run.name
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    with (log_dir/f'{stamp}.log').open('w') as log:
        def execute(command):
            emit('pipeline', state='running', command=' '.join(map(str,command)))
            print('Running:', ' '.join(map(str, command)), flush=True)
            with subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
                try:
                    for line in process.stdout:
                        print(line, end='', flush=True)
                        log.write(line)
                        log.flush()
                    if process.wait():
                        raise subprocess.CalledProcessError(process.returncode, command)
                except KeyboardInterrupt:
                    process.terminate()
                    process.wait()
                    raise
        print(f'Python: {sys.executable}; architecture: {platform.machine()}; run: {run}')
        emit('pipeline', state='running', stage='Runtime check', stage_index=0, stage_count=len(plan))
        # Check NVIDIA packages before pip; never replace a working vendor build.
        import torch
        import torchvision
        if not args.prepare_only:
            if not torch.cuda.is_available():
                raise SystemExit('CUDA unavailable. Desktop RTX: install the CUDA PyTorch/torchvision pair in docs/RTX3080.md and check the NVIDIA driver. Jetson: see docs/JETSON.md.')
            from torchvision.ops import nms
            nms(torch.tensor([[0.,0.,1.,1.]], device='cuda'), torch.ones(1, device='cuda'), 0.5)
            if not hasattr(torch, 'amp') or not hasattr(torch.amp, 'GradScaler'):
                raise SystemExit('This trainer requires torch.amp.GradScaler (PyTorch >=2.3); install a compatible CUDA torch/torchvision pair.')
        if args.check_only:
            print(json.dumps({'torch': str(torch.__version__), 'torchvision': str(torchvision.__version__),
                              'cuda': torch.version.cuda, 'GPU': torch.cuda.get_device_name(0),
                              'vram_GiB': torch.cuda.get_device_properties(0).total_memory / 1024**3}, indent=2))
            return
        if args.install_deps:
            with tempfile.TemporaryDirectory() as temp:
                constraints = Path(temp)/'vendor-torch.txt'
                constraints.write_text(f'torch=={torch.__version__}\ntorchvision=={torchvision.__version__}\n')
                execute([sys.executable,'-m','pip','install','-r','requirements-training.txt','-c',str(constraints)])
        execute([sys.executable,'-c','import timm, lmdb, PIL, safetensors, huggingface_hub, tqdm'])
        # A separate file preserves configuration without polluting a fresh run directory.
        run.parent.mkdir(parents=True, exist_ok=True)
        import fcntl
        with run.with_name(run.name+'.lock').open('w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not args.resume:
                saved.write_text(json.dumps({'environment': {k:v for k,v in env.items() if k.startswith('FP_') and k != 'FP_MONITOR_DIR'},
                                             'python': sys.executable}, indent=2))
            (log_dir/f'{stamp}-packages.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'], text=True))
            for stage_index, command in enumerate(plan,1):
                emit('pipeline', state='running', stage=' '.join(command), stage_index=stage_index, stage_count=len(plan))
                # Serialize cache preparation across launchers using the same directory.
                if command[0] == 'src.build_lmdb':
                    cache = Path(env['FP_CACHE_DIR'])
                    cache.mkdir(parents=True, exist_ok=True)
                    with (cache/'.build.lock').open('w') as cache_lock:
                        fcntl.flock(cache_lock, fcntl.LOCK_EX)
                        # Interrupted preparation may leave all three LMDB paths
                        # but no manifest. Rebuild that unpublished cache rather
                        # than treating its file presence as a complete dataset.
                        build_command = command + (['--force'] if not (cache/'manifest.json').is_file() else [])
                        execute([sys.executable,'-m',*build_command])
                else:
                    execute([sys.executable,'-m',*command])
        if not args.prepare_only:
            print(f'Training finished. Start GUI: FP_CKPT_DIR={run} {sys.executable} web2/run.py')
        emit('pipeline', state='completed', stage='Preparation complete' if args.prepare_only else 'Training process finished')


if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        if not isinstance(exc,SystemExit) or exc.code not in (None,0):
            emit('pipeline', state='failed', error=str(exc))
        raise
