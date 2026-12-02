"""Train the FloorplanNet on the LMDB-cached train/val splits.

Usage:
    python -m src.train

Reads everything from src.config. Saves best-by-val-mIoU checkpoint to
checkpoints/best.pt and the latest to checkpoints/last.pt.
"""
from __future__ import annotations
import json
import math
import time
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config import (
    TRAIN_LMDB, VAL_LMDB, CKPT_DIR,
    BATCH_SIZE, EPOCHS, LR, WEIGHT_DECAY, LR_MIN, LOG_EVERY, GRAD_CLIP,
    NUM_WORKERS, PIN_MEMORY, PERSISTENT_WORK,
    LOSS_TYPE, NUM_FUSE_CLASSES, DEVICE, SEED,
    ROOM_CLASS_WEIGHTS, BD_CLASS_WEIGHTS,
    TASK_WEIGHTING, TASK_WEIGHT_ROOM, TASK_WEIGHT_BD,
    CKPT_EVERY, AMP_INIT_SCALE, MODEL_ARCH,
    setup_cudnn, amp_enabled,
)
from src.dataset import LmdbFloorplanDataset
from src.provenance import validate_cache, run_manifest
from src.model import FloorplanNet, build_model, fuse_logits
from src.losses import (
    balanced_entropy, cross_two_tasks_weight, plain_ce,
    focal_loss, lovasz_softmax,
)
from src import training_monitor as monitor

from src.svg_to_mask import fuse_to_room_and_boundary  # noqa: F401  (keeps API obvious)

_ROOM_W = torch.tensor(ROOM_CLASS_WEIGHTS, dtype=torch.float32)
_BD_W   = torch.tensor(BD_CLASS_WEIGHTS,   dtype=torch.float32)


# ──────────────────────────────────────────────────────────────────────────────
# helpers
# ──────────────────────────────────────────────────────────────────────────────

def _seed_everything(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_loader(lmdb_path: Path, *, augment: bool, shuffle: bool) -> DataLoader:
    ds = LmdbFloorplanDataset(lmdb_path, augment=augment)
    return DataLoader(
        ds,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        persistent_workers=False,  # recreate worker seeds each epoch; resumable RNG stream
        drop_last=shuffle,           # drop the last incomplete batch in train
    )


def _fuse_target(room_t: torch.Tensor, bd_t: torch.Tensor) -> torch.Tensor:
    """Recombine room + boundary GTs into the 11-class GT for IoU computation."""
    out = room_t.clone()
    out[room_t == 7] = 10                      # Undefined room → fuse 10
    out[bd_t   == 1] = 7                       # Wall
    out[bd_t   == 2] = 8                       # Door
    out[bd_t   == 3] = 9                       # Window
    return out


def _confusion(pred: torch.Tensor, target: torch.Tensor, n_cls: int) -> torch.Tensor:
    """Returns [n_cls, n_cls] int64 confusion matrix on the input device."""
    mask = (target >= 0) & (target < n_cls)
    idx = n_cls * target[mask].to(torch.int64) + pred[mask].to(torch.int64)
    binc = torch.bincount(idx, minlength=n_cls * n_cls)
    return binc.reshape(n_cls, n_cls)


def _miou_from_confusion(cm: torch.Tensor) -> tuple[float, list[float]]:
    cm = cm.to(torch.float64)
    tp = torch.diagonal(cm)
    fp = cm.sum(dim=0) - tp
    fn = cm.sum(dim=1) - tp
    union = tp + fp + fn
    iou = torch.where(union > 0, tp / union, torch.full_like(tp, float("nan")))
    miou = float(torch.nanmean(iou).item())
    return miou, [float(v.item()) for v in iou]


# ──────────────────────────────────────────────────────────────────────────────
# loss
# ──────────────────────────────────────────────────────────────────────────────

def _compute_loss(
    bd_logits: torch.Tensor, room_logits: torch.Tensor,
    bd_target: torch.Tensor, room_target: torch.Tensor,
) -> tuple[torch.Tensor, dict]:
    if LOSS_TYPE == "focal+lovasz":
        rw = _ROOM_W.to(room_logits.device)
        bw = _BD_W.to(bd_logits.device)
        loss_room = (
            0.5 * focal_loss(room_logits, room_target, gamma=2.0, weight=rw)
            + 0.5 * lovasz_softmax(room_logits, room_target)
        )
        loss_bd = (
            0.5 * focal_loss(bd_logits, bd_target, gamma=2.0, weight=bw)
            + 0.5 * lovasz_softmax(bd_logits, bd_target)
        )
    elif LOSS_TYPE == "balanced":
        loss_room = balanced_entropy(room_logits, room_target)
        loss_bd   = balanced_entropy(bd_logits,   bd_target)
    else:
        loss_room = plain_ce(room_logits, room_target)
        loss_bd   = plain_ce(bd_logits,   bd_target)

    # Task balance. The legacy "pixel_ratio" mode (cross_two_tasks_weight) derives
    # w_room = p_bd / (p_room + p_bd) from raw pixel counts. Interior room pixels
    # massively outnumber thin wall/door/window pixels, so w_room collapses to
    # ~0.03–0.20 — starving the head that owns 7 of the 11 output classes while the
    # 3-class boundary head soaks up the rest of the gradient. (The DeepFloorplan
    # original this claims to port computes both sums over one-hot tensors, where
    # they are equal by construction and the weights are always 0.5 — so the port
    # silently changed the semantics.) Default is now a fixed split; the old
    # behaviour is kept behind config for ablation.
    if TASK_WEIGHTING == "pixel_ratio":
        w_room, w_bd = cross_two_tasks_weight(room_target, bd_target)
    else:
        w_room = torch.tensor(TASK_WEIGHT_ROOM, device=room_logits.device)
        w_bd   = torch.tensor(TASK_WEIGHT_BD,   device=bd_logits.device)
    loss = w_room * loss_room + w_bd * loss_bd
    parts = {
        "loss":  float(loss.detach().item()),
        "room":  float(loss_room.detach().item()),
        "bd":    float(loss_bd.detach().item()),
        "w_room": float(w_room.item()),
        "w_bd":   float(w_bd.item()),
    }
    return loss, parts


# ──────────────────────────────────────────────────────────────────────────────
# train / eval loops
# ──────────────────────────────────────────────────────────────────────────────

def train_one_epoch(
    model, loader, optimizer, scaler, *, epoch: int,
) -> dict:
    model.train()
    t0 = time.time()
    accum = {"loss": 0.0, "room": 0.0, "bd": 0.0}
    n_batches = 0
    optimizer_steps = 0
    amp_skipped_steps = 0
    for step, (img, room_t, bd_t, _ids) in enumerate(loader):
        img    = img.to(DEVICE, non_blocking=True)
        room_t = room_t.to(DEVICE, non_blocking=True)
        bd_t   = bd_t.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=DEVICE.type, enabled=amp_enabled()):
            bd_logits, room_logits = model(img)
            loss, parts = _compute_loss(bd_logits, room_logits, bd_t, room_t)

        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss at epoch {epoch}, step {step}")
        if scaler is not None:
            old_scale = scaler.get_scale()
            scaler.scale(loss).backward()
            if GRAD_CLIP is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() < old_scale:
                amp_skipped_steps += 1
            else:
                optimizer_steps += 1
        else:
            loss.backward()
            if GRAD_CLIP is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            optimizer_steps += 1

        for k in accum:
            accum[k] += parts[k]
        n_batches += 1

        elapsed = time.time() - t0
        if monitor.directory() is not None:
            monitor.emit(phase='training', epoch=epoch+1, total_epochs=EPOCHS,
                         batch=step+1, batches=len(loader), batch_loss=parts['loss'],
                         train_loss=accum['loss']/n_batches,
                         seconds_per_batch=elapsed/n_batches,
                         optimizer_steps=optimizer_steps, amp_skipped_steps=amp_skipped_steps,
                         gpu_allocated_gib=torch.cuda.memory_allocated()/1024**3 if DEVICE.type=='cuda' else None)
        if step % LOG_EVERY == 0:
            print(
                f"  ep{epoch:03d} step {step:4d}/{len(loader)}  "
                f"loss={parts['loss']:.4f}  room={parts['room']:.4f}  bd={parts['bd']:.4f}  "
                f"w_r={parts['w_room']:.2f}  w_b={parts['w_bd']:.2f}  "
                f"({elapsed:.1f}s)"
            )
    if optimizer_steps == 0:
        raise FloatingPointError("No optimizer updates completed; reduce FP_AMP_INIT_SCALE and rerun preflight")
    return {**{k: v / max(n_batches, 1) for k, v in accum.items()},
            "optimizer_steps": optimizer_steps, "amp_skipped_steps": amp_skipped_steps}


@torch.no_grad()
def evaluate(model, loader) -> tuple[float, list[float], dict]:
    model.eval()
    cm = torch.zeros(NUM_FUSE_CLASSES, NUM_FUSE_CLASSES, dtype=torch.int64, device=DEVICE)
    accum = {"loss": 0.0, "room": 0.0, "bd": 0.0}
    n_batches = 0
    monitor.emit(phase='validation', batch=0, batches=len(loader))
    for step, (img, room_t, bd_t, _ids) in enumerate(loader):
        img    = img.to(DEVICE, non_blocking=True)
        room_t = room_t.to(DEVICE, non_blocking=True)
        bd_t   = bd_t.to(DEVICE, non_blocking=True)
        with torch.autocast(device_type=DEVICE.type, enabled=amp_enabled()):
            bd_logits, room_logits = model(img)
            _, parts = _compute_loss(bd_logits, room_logits, bd_t, room_t)
        pred_fuse = fuse_logits(bd_logits, room_logits)
        gt_fuse   = _fuse_target(room_t, bd_t)
        if step == 0:
            monitor.preview(img[0], pred_fuse[0], gt_fuse[0], _ids[0])
        cm += _confusion(pred_fuse, gt_fuse, NUM_FUSE_CLASSES)
        for k in accum:
            accum[k] += parts[k]
        n_batches += 1
        monitor.emit(phase='validation', batch=step+1, batches=len(loader))
    miou, per_cls = _miou_from_confusion(cm)
    losses = {k: v / max(n_batches, 1) for k, v in accum.items()}
    return miou, per_cls, losses


# ──────────────────────────────────────────────────────────────────────────────
# main
# ──────────────────────────────────────────────────────────────────────────────

def _parse_args():
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resume", action="store_true",
                   help="Continue from checkpoints/last.pt (optimizer+scheduler+scaler).")
    return p.parse_args()


def main(args=None) -> None:
    if args is None:
        args = _parse_args()
    validate_cache()
    resume_path = CKPT_DIR / "last.pt"
    if args.resume and not resume_path.is_file():
        raise SystemExit(f"Cannot resume: {resume_path} does not exist")
    if not args.resume and CKPT_DIR.exists() and any(CKPT_DIR.iterdir()):
        raise SystemExit(f"Run directory is not empty: {CKPT_DIR}. Set FP_CKPT_DIR to a new run.")
    if BATCH_SIZE <= 0 or EPOCHS <= 0 or NUM_WORKERS < 0 or CKPT_EVERY < 0:
        raise ValueError("Invalid batch/epoch/worker/checkpoint settings")
    setup_cudnn()
    _seed_everything(SEED)

    print(f"Device:    {DEVICE}")
    print(f"AMP:       {amp_enabled()}")
    print(f"Batch:     {BATCH_SIZE}")
    print(f"Epochs:    {EPOCHS}")
    print(f"Workers:   {NUM_WORKERS}")
    print(f"Train LMDB: {TRAIN_LMDB}")
    print(f"Val   LMDB: {VAL_LMDB}")

    train_loader = _make_loader(TRAIN_LMDB, augment=True,  shuffle=True)
    val_loader   = _make_loader(VAL_LMDB,   augment=False, shuffle=False)
    print(f"Train samples: {len(train_loader.dataset)}  ({len(train_loader)} batches)")
    print(f"Val   samples: {len(val_loader.dataset)}  ({len(val_loader)} batches)")

    if len(train_loader) == 0 or len(val_loader) == 0:
        raise ValueError("Empty loader: reduce FP_BATCH_SIZE or rebuild the cache")
    print("Building model…", flush=True)
    # Default (hrnet) goes through FloorplanNet exactly as before; FP_MODEL selects another net.
    if MODEL_ARCH == "hrnet":
        model = FloorplanNet(pretrained=not args.resume).to(DEVICE)
    else:
        model = build_model(MODEL_ARCH, pretrained=not args.resume).to(DEVICE)
    print(f"Arch:      {MODEL_ARCH}  params={sum(p.numel() for p in model.parameters())/1e6:.1f}M")
    print("Model ready.", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS, eta_min=LR_MIN,
    )
    scaler = torch.amp.GradScaler(device=DEVICE.type, init_scale=AMP_INIT_SCALE) if amp_enabled() else None

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = run_manifest()
    manifest_path = CKPT_DIR / "manifest.json"
    if args.resume:
        old_manifest = json.loads(manifest_path.read_text())
        for key in ("settings", "data_contract", "source_sha256", "packages", "cache_manifest_sha256"):
            if old_manifest.get(key) != manifest[key]:
                raise ValueError(f"Resume mismatch in {key}; use the original recipe/code/cache")
        manifest = old_manifest
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False))
    best_miou = -math.inf
    start_epoch = 0
    history: list[dict] = []

    # Resume is OPT-IN. It used to fire automatically whenever last.pt existed, which
    # meant editing config.py (LR, loss type, class weights) and re-running silently
    # continued the previous run with the old optimizer and scheduler state — the
    # config change appeared to do nothing. Now you must ask for it.
    resume_path = CKPT_DIR / "last.pt"
    if resume_path.is_file() and not args.resume:
        raise SystemExit(
            f"{resume_path} exists but --resume was not passed.\n"
            f"  • To continue that run:      python -m src.train --resume\n"
            f"  • To start a fresh run:      move or delete {CKPT_DIR}/ first\n"
            f"Refusing to guess, because silently resuming hides config changes."
        )
    if resume_path.is_file() and args.resume:
        ckpt = torch.load(resume_path, map_location=DEVICE)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if scaler is not None and ckpt.get("scaler") is not None:
            scaler.load_state_dict(ckpt["scaler"])   # else AMP loss scale restarts at 65536
        start_epoch = ckpt["epoch"]
        print(f"Resumed from {resume_path}  (epoch {start_epoch}/{EPOCHS})")
        best_path = CKPT_DIR / "best.pt"
        if best_path.is_file():
            best_miou = torch.load(best_path, map_location="cpu")["val_miou"]
        history = ckpt.get("history", [])
        best_miou = ckpt.get("best_miou", best_miou)
        rng = ckpt.get("rng")
        if rng:
            random.setstate(rng["python"])
            np_state = rng["numpy"]
            np.random.set_state((np_state[0], np.array(np_state[1], dtype=np.uint32), *np_state[2:]))
            torch.set_rng_state(rng["torch"].cpu())
            if torch.cuda.is_available() and rng["cuda"]:
                torch.cuda.set_rng_state_all([v.cpu() for v in rng["cuda"]])

    for epoch in range(start_epoch, EPOCHS):
        monitor.emit(phase='training', epoch=epoch+1, total_epochs=EPOCHS,
                     batch=0, batches=len(train_loader), lr=optimizer.param_groups[0]['lr'])
        print(f"\n=== Epoch {epoch+1}/{EPOCHS}  lr={optimizer.param_groups[0]['lr']:.2e} ===", flush=True)
        train_stats = train_one_epoch(model, train_loader, optimizer, scaler, epoch=epoch)
        val_miou, per_cls, val_losses = evaluate(model, val_loader)
        if not math.isfinite(val_miou):
            raise FloatingPointError("Non-finite validation mIoU")
        scheduler.step()

        per_cls_str = ", ".join(f"{i}:{v:.3f}" if not math.isnan(v) else f"{i}:nan"
                                for i, v in enumerate(per_cls))
        print(
            f"epoch {epoch+1}: train_loss={train_stats['loss']:.4f}  "
            f"val_loss={val_losses['loss']:.4f}  val_mIoU={val_miou:.4f}\n"
            f"  per-class IoU: {per_cls_str}"
        )

        record = {
            "epoch": epoch + 1,
            "train": train_stats,
            "val_loss": val_losses,
            "val_miou": val_miou,
            # NaN marks a class absent from the split. Emit null, not a bare NaN
            # literal — the latter is valid Python but invalid JSON, so pandas/jq
            # and the analysis notebook choke on history.json.
            "per_class_iou": [None if math.isnan(v) else v for v in per_cls],
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(record)

        improved = val_miou > best_miou
        best_miou = max(best_miou, val_miou)
        np_rng = np.random.get_state()
        common = {"model": model.state_dict(), "epoch": epoch + 1,
                  "val_miou": val_miou, "per_class_iou": record["per_class_iou"],
                  "manifest": manifest}
        # Atomic replacement avoids turning an interrupted write into last.pt.
        def save_atomic(payload, name):
            tmp = CKPT_DIR / (name + ".tmp")
            torch.save(payload, tmp)
            tmp.replace(CKPT_DIR / name)
        if CKPT_EVERY and (epoch + 1) % CKPT_EVERY == 0:
            save_atomic(common, f"epoch_{epoch + 1:03d}.pt")
        if improved:
            save_atomic(common, "best.pt")
            print(f"  new best ({best_miou:.4f})")
        save_atomic({**common, "optimizer": optimizer.state_dict(),
                     "scheduler": scheduler.state_dict(),
                     "scaler": scaler.state_dict() if scaler is not None else None,
                     "best_miou": best_miou, "history": history,
                     "rng": {"python": random.getstate(),
                             "numpy": [np_rng[0], np_rng[1].tolist(), *np_rng[2:]],
                             "torch": torch.get_rng_state(),
                             "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}},
                    "last.pt")
        history_tmp = CKPT_DIR / "history.json.tmp"
        history_tmp.write_text(json.dumps(history, indent=2, allow_nan=False))
        history_tmp.replace(CKPT_DIR / "history.json")
        monitor.emit(phase='epoch_complete', epoch=epoch+1, total_epochs=EPOCHS,
                     val_miou=val_miou, best_miou=best_miou, val_loss=val_losses['loss'],
                     last_checkpoint=str(CKPT_DIR/'last.pt'))
        if monitor.stop_requested() and epoch+1 < EPOCHS:
            monitor.emit(phase='paused')
            print('Paused after saving the completed epoch. Resume with --resume.', flush=True)
            return

    monitor.emit(phase='completed', epoch=EPOCHS, total_epochs=EPOCHS, best_miou=best_miou)
    print(f"\nDone. Best val mIoU = {best_miou:.4f}")


if __name__ == "__main__":
    main()
