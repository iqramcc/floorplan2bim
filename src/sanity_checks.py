"""Pre-flight checks. Run after build_lmdb.py before kicking off real training.

  python -m src.sanity_checks --check svg     # rasterise + visualise one mask
  python -m src.sanity_checks --check shapes  # forward pass shapes
  python -m src.sanity_checks --check overfit # 50-step single-batch overfit
  python -m src.sanity_checks --check all
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.config import (
    INPUT_SIZE, NUM_BD_CLASSES, NUM_ROOM_CLASSES, NUM_FUSE_CLASSES,
    TRAIN_LMDB, IMAGES_DIR, SVG_DIR, CACHE_DIR, DEVICE, BATCH_SIZE, DATASET,
    setup_cudnn, amp_enabled,
)
from src.dataset import LmdbFloorplanDataset
from src.model import build_model, fuse_logits
from src.train import _compute_loss, _seed_everything
from src.config import SEED, AMP_INIT_SCALE
from src.svg_to_mask import svg_to_mask


PALETTE_RGB = {
    0: (229, 231, 235), 1: (252, 165, 165), 2: (147, 197, 253),
    3: (134, 239, 172), 4: (196, 181, 253), 5: (253, 186, 116),
    6: (110, 231, 183), 7: (55, 65, 81),    8: (167, 139, 250),
    9: (240, 171, 252), 10: (209, 213, 219),
}


def _colorize(mask: np.ndarray) -> Image.Image:
    rgb = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    for k, c in PALETTE_RGB.items():
        rgb[mask == k] = c
    return Image.fromarray(rgb)


# ──────────────────────────────────────────────────────────────────────────────
# checks
# ──────────────────────────────────────────────────────────────────────────────

def check_svg(fp_id: str | None = None) -> None:
    """Rasterise one SVG, save side-by-side with the source PNG."""
    if DATASET == "cubicasa5k":
        from src.cubicasa import list_split
        rows = list_split("train", strict=True)
        matches = [r for r in rows if fp_id is None or r[0] == fp_id]
        if not matches:
            raise ValueError(f"Unknown training sample {fp_id}")
        fp_id, png, svg = matches[0]
    else:
        fp_id = fp_id or "fp_0001"
        svg = SVG_DIR / f"{fp_id}.svg"
        png = IMAGES_DIR / f"{fp_id}.png"
    if not svg.exists() or not png.exists():
        raise SystemExit(f"missing {svg} or {png}")
    img = Image.open(png).convert("RGB")
    # match build_lmdb's padding contract so the visualisation matches training
    from src.svg_to_mask import svg_size
    sw, sh = svg_size(svg)
    cw, ch = max(img.width, sw), max(img.height, sh)
    canvas_img = Image.new("RGB", (cw, ch), (255, 255, 255))
    canvas_img.paste(img, (0, 0))
    mask = svg_to_mask(str(svg), cw, ch)
    rgb = _colorize(mask)
    sbs = Image.new("RGB", (cw * 2, ch), (255, 255, 255))
    sbs.paste(canvas_img, (0, 0))
    sbs.paste(rgb, (cw, 0))
    sbs.thumbnail((1800, 1400))
    out = CACHE_DIR / f"sanity_svg_{fp_id}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    sbs.save(out)
    unique, counts = np.unique(mask, return_counts=True)
    print(f"[svg] {fp_id} canvas={cw}x{ch}  classes seen: " +
          ", ".join(f"{u}:{c}" for u, c in zip(unique, counts)))
    print(f"[svg] saved {out}")


def check_shapes() -> None:
    """One forward pass to confirm head shapes."""
    setup_cudnn()
    model = build_model(pretrained=False).to(DEVICE).eval()
    x = torch.randn(2, 3, INPUT_SIZE, INPUT_SIZE, device=DEVICE)
    with torch.no_grad(), torch.autocast(device_type=DEVICE.type, enabled=amp_enabled()):
        bd, room = model(x)
    assert bd.shape   == (2, NUM_BD_CLASSES,   INPUT_SIZE, INPUT_SIZE), bd.shape
    assert room.shape == (2, NUM_ROOM_CLASSES, INPUT_SIZE, INPUT_SIZE), room.shape
    fused = fuse_logits(bd, room)
    assert fused.shape == (2, INPUT_SIZE, INPUT_SIZE), fused.shape
    assert int(fused.max()) <= NUM_FUSE_CLASSES - 1
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[shapes] OK. bd={tuple(bd.shape)}  room={tuple(room.shape)}  fused={tuple(fused.shape)}  "
          f"params={n_params/1e6:.1f}M  device={DEVICE}")


def check_overfit(steps: int = 50, lr: float = 5e-4) -> None:
    """Pull one batch from train LMDB and overfit it. Loss should drop steeply."""
    setup_cudnn()
    _seed_everything(SEED)
    if steps < 2:
        raise ValueError("Use at least two overfit steps")
    if not TRAIN_LMDB.exists():
        raise SystemExit(f"missing {TRAIN_LMDB} — run `python -m src.build_lmdb` first")

    ds = LmdbFloorplanDataset(TRAIN_LMDB, augment=False)
    loader = DataLoader(ds, batch_size=min(BATCH_SIZE, 2), shuffle=False, num_workers=0)
    img, room_t, bd_t, _ids = next(iter(loader))
    img    = img.to(DEVICE)
    room_t = room_t.to(DEVICE)
    bd_t   = bd_t.to(DEVICE)

    model = build_model(pretrained=True).to(DEVICE).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    print(f"[overfit] batch image={tuple(img.shape)}  room_t={tuple(room_t.shape)}  bd_t={tuple(bd_t.shape)}")
    scaler = torch.amp.GradScaler(device=DEVICE.type, init_scale=AMP_INIT_SCALE) if amp_enabled() else None
    losses = []
    for s in range(steps):
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=DEVICE.type, enabled=amp_enabled()):
            bd_logits, room_logits = model(img)
            loss, parts = _compute_loss(bd_logits, room_logits, bd_t, room_t)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite overfit loss")
        if scaler:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()
        losses.append(parts["loss"])
        if s % 5 == 0 or s == steps - 1:
            print(f"  step {s:3d} loss={parts['loss']:.4f} room={parts['room']:.4f} bd={parts['bd']:.4f}")
    width = min(5, max(1, steps // 4))
    first, last = np.mean(losses[:width]), np.mean(losses[-width:])
    if last >= 0.8 * first:
        raise RuntimeError(f"Overfit gate failed: {first:.4f} -> {last:.4f}; need >=20% reduction")
    print(f"[overfit] PASS: {first:.4f} -> {last:.4f}; this is a plumbing check, not a research metric")



# ──────────────────────────────────────────────────────────────────────────────
# entry
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", choices=["svg", "shapes", "overfit", "all"], default="all")
    parser.add_argument("--fp-id", default=None)
    parser.add_argument("--overfit-steps", type=int, default=50)
    args = parser.parse_args()

    if args.check in ("svg", "all"):
        check_svg(args.fp_id)
    if args.check in ("shapes", "all"):
        check_shapes()
    if args.check in ("overfit", "all"):
        check_overfit(steps=args.overfit_steps)


if __name__ == "__main__":
    main()
