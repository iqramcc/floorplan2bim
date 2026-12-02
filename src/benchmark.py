"""Measure real training steps on this machine without writing model weights."""
import argparse
import json
import time
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from src import config as c
from src.dataset import LmdbFloorplanDataset
from src.model import build_model
from src.train import _compute_loss, _seed_everything
from src.provenance import validate_cache


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--steps', type=int, default=5)
    p.add_argument('--warmup', type=int, default=2)
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    if a.steps < 1 or a.warmup < 0:
        p.error('steps must be positive and warmup nonnegative')
    validate_cache()
    _seed_everything(c.SEED)
    c.setup_cudnn()
    loader = DataLoader(LmdbFloorplanDataset(c.TRAIN_LMDB, augment=True), batch_size=c.BATCH_SIZE,
                        num_workers=c.NUM_WORKERS, pin_memory=c.PIN_MEMORY, drop_last=True)
    if not len(loader):
        raise ValueError('No full batches to benchmark')
    model = build_model().to(c.DEVICE).train()
    opt = torch.optim.AdamW(model.parameters(), lr=c.LR, weight_decay=c.WEIGHT_DECAY)
    scaler = torch.amp.GradScaler(device=c.DEVICE.type, init_scale=c.AMP_INIT_SCALE) if c.amp_enabled() else None
    iterator = iter(loader)
    timings = []
    updates = 0
    skipped = 0
    if c.DEVICE.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    for step in range(a.warmup + a.steps):
        if c.DEVICE.type == 'cuda':
            torch.cuda.synchronize()
        start = time.perf_counter()
        try:
            x, room, bd, _ = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            x, room, bd, _ = next(iterator)
        x, room, bd = [v.to(c.DEVICE, non_blocking=True) for v in (x, room, bd)]
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=c.DEVICE.type, enabled=c.amp_enabled()):
            b, r = model(x)
            loss, _ = _compute_loss(b, r, bd, room)
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite benchmark loss')
        if scaler:
            old_scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            if c.GRAD_CLIP is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), c.GRAD_CLIP)
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() < old_scale:
                skipped += 1
            else:
                updates += 1
        else:
            loss.backward()
            if c.GRAD_CLIP is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), c.GRAD_CLIP)
            opt.step()
            updates += 1
        if c.DEVICE.type == 'cuda':
            torch.cuda.synchronize()
        if step >= a.warmup:
            timings.append(time.perf_counter()-start)
    if updates == 0:
        raise FloatingPointError('Benchmark completed no optimizer updates; reduce FP_AMP_INIT_SCALE')
    result = {'optimizer_steps': updates, 'amp_skipped_steps': skipped, 'device': str(c.DEVICE), 'batch_size': c.BATCH_SIZE, 'input_size': c.INPUT_SIZE,
              'workers': c.NUM_WORKERS, 'amp': c.amp_enabled(),
              'gpu_name': torch.cuda.get_device_name(c.DEVICE) if c.DEVICE.type == 'cuda' else None,
              'total_cuda_GiB': torch.cuda.get_device_properties(c.DEVICE).total_memory/1024**3 if c.DEVICE.type == 'cuda' else None,
              'free_cuda_GiB_at_end': torch.cuda.mem_get_info(c.DEVICE)[0]/1024**3 if c.DEVICE.type == 'cuda' else None,
              'peak_cuda_reserved_GiB': torch.cuda.max_memory_reserved()/1024**3 if c.DEVICE.type == 'cuda' else None, 'seconds_per_step': sum(timings)/len(timings),
              'train_epoch_seconds_estimate': len(loader)*sum(timings)/len(timings),
              'peak_cuda_allocated_GiB': torch.cuda.max_memory_allocated()/1024**3 if c.DEVICE.type == 'cuda' else None,
              'note': 'Short measured training sample; validation/checkpoint time and long-run thermals excluded'}
    out = a.out or c.CKPT_DIR.with_name(c.CKPT_DIR.name+'.benchmark.json')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    try:
        main()
    except torch.cuda.OutOfMemoryError:
        raise SystemExit('CUDA out of memory. Reduce FP_BATCH_SIZE/--batch-size and rerun before starting the main run.')
