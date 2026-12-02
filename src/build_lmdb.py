"""Pre-build LMDB datasets from PNG + SVG pairs.

Why
---
SVG → mask rasterisation is the slow step (XML parse + many polygon fills per
file). We do it once at build time and cache the (PNG bytes, mask PNG bytes,
metadata) into LMDB so every training read is just a memory-map → PNG decode.

Padding contract
----------------
The PNG and the SVG do not always share dimensions. SVG polygon coordinates
are in PNG-pixel space, but the SVG's own (width, height) and the PNG's pixel
dims can differ. To make every sample self-consistent on a single canvas:

    canvas_w = max(png_w, svg_decl_w)
    canvas_h = max(png_h, svg_decl_h)

The PNG is pasted top-left into a white canvas of (canvas_w, canvas_h) and the
mask is rasterised at the same canvas size. Both align pixel-for-pixel. The
original PNG size is recorded in the per-sample metadata so a downstream
pipeline can crop predicted outputs back to the input image's native size.

Outputs
-------
    cache/train.lmdb
    cache/val.lmdb
    cache/manifest.json   # per-sample dim info + split

Idempotent: skips work if LMDBs already exist; pass --force to rebuild.
"""
from __future__ import annotations
import argparse
import io
import json
import pickle
import random
from pathlib import Path

import lmdb
import numpy as np
from PIL import Image
from tqdm import tqdm

from src.config import (
    IMAGES_DIR, SVG_DIR, CACHE_DIR, TRAIN_LMDB, VAL_LMDB, TEST_LMDB, MANIFEST_PATH,
    TRAIN_TOTAL, TRAIN_COUNT, VAL_COUNT, SEED, DATASET, CUBICASA_ROOT, _env_int,
)
from src.svg_to_mask import svg_to_mask, svg_size
from src.provenance import data_contract, digest


def _cache_matches_config(train_total: int, train_count: int, val_count: int, seed: int = SEED) -> bool:
    """Return True iff the existing manifest matches the requested split sizes.

    Without this check, changing TRAIN_TOTAL/TRAIN_COUNT/VAL_COUNT in config.py
    silently keeps using the stale cache because train.lmdb / val.lmdb still
    exist — training then runs on the old (smaller) split and the user thinks
    the config change took effect.
    """
    if not MANIFEST_PATH.exists():
        return False
    try:
        with open(MANIFEST_PATH) as f:
            existing = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False
    return (
        existing.get("contract") == data_contract("legacy")
        and existing.get("seed") == seed
        and existing.get("train_total") == train_total
        and existing.get("train_count") == train_count
        and existing.get("val_count")   == val_count
    )

PAD_FILL_RGB = (255, 255, 255)   # white background for padded image area
PAD_FILL_MASK = 0                # background class for padded mask area


def _list_pairs() -> list[tuple[str, Path, Path]]:
    """All (fp_id, png_path, svg_path) where both files exist, sorted by fp_id."""
    out: list[tuple[str, Path, Path]] = []
    for png in sorted(IMAGES_DIR.glob("*.png")):
        fp_id = png.stem
        svg = SVG_DIR / f"{fp_id}.svg"
        if svg.exists():
            out.append((fp_id, png, svg))
    return out


def _pad_image_and_mask(
    png_path: Path, svg_path: Path
) -> tuple[bytes, bytes, dict]:
    """Read PNG, rasterise SVG, pad both onto a shared canvas. Return PNG bytes."""
    img = Image.open(png_path).convert("RGB")
    png_w, png_h = img.size
    svg_w, svg_h = svg_size(svg_path)

    canvas_w = max(png_w, svg_w)
    canvas_h = max(png_h, svg_h)

    # Pad image (white)
    if (canvas_w, canvas_h) != (png_w, png_h):
        canvas_img = Image.new("RGB", (canvas_w, canvas_h), PAD_FILL_RGB)
        canvas_img.paste(img, (0, 0))
    else:
        canvas_img = img

    # Rasterise mask at canvas size — SVG coordinates map directly into this space
    mask = svg_to_mask(str(svg_path), canvas_w, canvas_h)
    if mask.shape != (canvas_h, canvas_w):  # belt-and-braces
        raise RuntimeError(
            f"mask shape {mask.shape} != (canvas_h={canvas_h}, canvas_w={canvas_w})"
        )

    # Encode both as PNG bytes (mask: lossless 8-bit grayscale; image: lossless RGB)
    img_buf = io.BytesIO()
    canvas_img.save(img_buf, format="PNG", optimize=True)

    mask_buf = io.BytesIO()
    Image.fromarray(mask, mode="L").save(mask_buf, format="PNG", optimize=True)

    meta = {
        "png_w": png_w, "png_h": png_h,
        "svg_w": svg_w, "svg_h": svg_h,
        "canvas_w": canvas_w, "canvas_h": canvas_h,
        "pad_right":  canvas_w - png_w,
        "pad_bottom": canvas_h - png_h,
    }
    return img_buf.getvalue(), mask_buf.getvalue(), meta


def _write_lmdb(out_path: Path, samples: list[tuple[str, Path, Path]], contract=None) -> list[dict]:
    """Write samples to an LMDB. Returns per-sample manifest entries."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        # Remove the file so we never half-write
        # LMDB also creates a -lock sibling
        for ext in ("", "-lock"):
            p = Path(str(out_path) + ext)
            if p.exists():
                p.unlink()

    # Map size is a hard up-front cap (LMDB only grows lazily *within* it), so it
    # must cover the largest split we ever build. CubiCasa5K's train split is 4200
    # samples of ~1 MB, which blows straight through the old 4 GB ceiling. The file
    # is sparse on Linux, so an over-large cap costs no real disk.
    map_size = _env_int("FP_LMDB_MAP_GB", 96) * 1024 ** 3
    env = lmdb.open(str(out_path), map_size=map_size, subdir=False,
                    meminit=False, map_async=True)

    entries: list[dict] = []
    try:
        with env.begin(write=True) as txn:
            for i, (fp_id, png_path, svg_path) in enumerate(tqdm(samples, desc=out_path.stem)):
                img_bytes, mask_bytes, meta = _pad_image_and_mask(png_path, svg_path)
                key = f"{i:08d}".encode("ascii")
                payload = pickle.dumps(
                    {"image_png": img_bytes, "mask_png": mask_bytes,
                     "fp_id": fp_id, "meta": meta},
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
                txn.put(key, payload)
                entries.append({"index": i, "fp_id": fp_id, **meta})
            txn.put(b"__len__", pickle.dumps(len(samples)))
            if contract is not None:
                txn.put(b"__contract__", digest(contract).encode())
    finally:
        env.sync()
        env.close()
    return entries


def _build_cubicasa(force: bool) -> None:
    """Build train/val/test LMDBs from CubiCasa5K's *official* split files.

    No shuffling and no seed: the partition is whatever train.txt/val.txt/test.txt
    say, so a reviewer who downloads the same Zenodo archive reproduces it exactly.
    """
    from src.cubicasa import SPLITS, list_split

    from src.cubicasa import validate_splits
    from src.audit_labels import collect, report
    splits = validate_splits()
    contract = data_contract("cubicasa5k")
    targets = {"train": TRAIN_LMDB, "val": VAL_LMDB, "test": TEST_LMDB}
    if not force and all(p.exists() for p in targets.values()):
        from src.provenance import validate_cache
        validate_cache("cubicasa5k")
        print(f"Verified cache at {CACHE_DIR}; pass --force to rebuild.")
        return
    tokens, types = collect([svg for entries in splits.values() for _, _, svg in entries])
    if report(tokens, types):
        raise SystemExit("Label audit failed; fix the explicit mapping before caching.")
    print(f"[build] CubiCasa5K root: {CUBICASA_ROOT}")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    # A partial rebuild must never remain advertised as a complete cache.
    MANIFEST_PATH.unlink(missing_ok=True)
    manifest = {"dataset": "cubicasa5k", "root": str(CUBICASA_ROOT),
                "contract": contract, "split_source": "official train.txt/val.txt/test.txt"}
    for split in SPLITS:
        samples = splits[split]
        if not samples:
            raise SystemExit(f"No usable samples for split {split!r} under {CUBICASA_ROOT}")
        print(f"[build] {split}: {len(samples)} samples")
        entries = _write_lmdb(targets[split], samples, contract)
        manifest[split] = entries
        manifest[f"{split}_count"] = len(entries)
        manifest[f"{split}_lmdb"] = str(targets[split])

    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)
    for split in SPLITS:
        print(f"Wrote {targets[split]} ({manifest[f'{split}_count']})")
    print(f"Wrote {MANIFEST_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true",
                        help="Rebuild even if cache files exist.")
    parser.add_argument("--dataset", default=DATASET, choices=["cubicasa5k", "legacy"],
                        help="Which corpus to cache (default from config.DATASET).")
    parser.add_argument("--train-total", type=int, default=TRAIN_TOTAL)
    parser.add_argument("--train-count", type=int, default=TRAIN_COUNT)
    parser.add_argument("--val-count",   type=int, default=VAL_COUNT)
    parser.add_argument("--seed",        type=int, default=SEED)
    args = parser.parse_args()

    if args.dataset == "cubicasa5k":
        _build_cubicasa(args.force)
        return

    if not args.force and TRAIN_LMDB.exists() and VAL_LMDB.exists():
        if _cache_matches_config(args.train_total, args.train_count, args.val_count, args.seed):
            print(f"Cache at {CACHE_DIR} matches current config; pass --force to rebuild.")
            return
        print(
            f"Cache at {CACHE_DIR} was built for a different split "
            f"(see {MANIFEST_PATH.name}) — rebuilding to match current config "
            f"(train_total={args.train_total}, train_count={args.train_count}, "
            f"val_count={args.val_count})."
        )

    if args.train_count + args.val_count != args.train_total:
        raise SystemExit(
            f"--train-count + --val-count must equal --train-total "
            f"({args.train_count} + {args.val_count} != {args.train_total})"
        )

    pairs = _list_pairs()
    if len(pairs) < args.train_total:
        raise SystemExit(
            f"Found only {len(pairs)} (png,svg) pairs but need {args.train_total}."
        )
    pairs = pairs[: args.train_total]

    rng = random.Random(args.seed)
    indices = list(range(args.train_total))
    rng.shuffle(indices)
    train_idx = sorted(indices[: args.train_count])
    val_idx   = sorted(indices[args.train_count:])

    train_samples = [pairs[i] for i in train_idx]
    val_samples   = [pairs[i] for i in val_idx]

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.unlink(missing_ok=True)
    train_entries = _write_lmdb(TRAIN_LMDB, train_samples, data_contract("legacy"))
    val_entries   = _write_lmdb(VAL_LMDB,   val_samples, data_contract("legacy"))

    manifest = {
        "dataset": "legacy",
        "contract": data_contract("legacy"),
        "seed": args.seed,
        "train_total": args.train_total,
        "train_count": args.train_count,
        "val_count":   args.val_count,
        "train_lmdb":  str(TRAIN_LMDB),
        "val_lmdb":    str(VAL_LMDB),
        "train": train_entries,
        "val":   val_entries,
    }
    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nWrote {TRAIN_LMDB} ({len(train_entries)})")
    print(f"Wrote {VAL_LMDB} ({len(val_entries)})")
    print(f"Wrote {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
