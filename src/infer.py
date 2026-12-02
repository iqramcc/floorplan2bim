"""Run inference on the test set and write 11-class masks to submission/masks/.

Usage:
    python -m src.infer                        # resize-based (original)
    python -m src.infer --sliding              # sliding-window (better quality)
    python -m src.infer --sliding --vectorize  # sliding-window + GeoJSON output

For each test PNG the pipeline is:
    1. Tile the image into overlapping INFER_INPUT_SIZE × INFER_INPUT_SIZE windows.
    2. Preprocess each crop, forward through the segmentation net (HRNet or DeepLabV3+).
    3. Accumulate bd_logits / room_logits in CPU tensors, averaged over overlaps.
    4. Fuse boundary + room logits → 11-class prediction.
    5. Save as 8-bit grayscale PNG to submission/masks/<fp_id>.png
    6. (--vectorize) Trace per-class contours, simplify, save as GeoJSON.
"""
from __future__ import annotations
import argparse
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF
from tqdm import tqdm

from src.config import (
    TEST_IMAGES_DIR, MASKS_OUT_DIR, CKPT_DIR,
    INFER_INPUT_SIZE, IMAGENET_MEAN, IMAGENET_STD,
    DEVICE, setup_cudnn,
    NUM_BD_CLASSES, NUM_ROOM_CLASSES, INDEX_TO_LABEL,
    SLIDE_STRIDE, VECTORIZE_EPS, VECTORIZE_MIN_AREA,
)
from src.model import fuse_logits, load_checkpoint_model
from src.vectorize_pipeline import vectorize_floorplan, save_pipeline_outputs


# ──────────────────────────────────────────────────────────────────────────────
# preprocessing
# ──────────────────────────────────────────────────────────────────────────────

def _preprocess(img: Image.Image, input_size: int = INFER_INPUT_SIZE) -> torch.Tensor:
    """PIL RGB image (any size) → [1, 3, INFER_INPUT_SIZE, INFER_INPUT_SIZE] on DEVICE."""
    img_resized = img.resize((input_size, input_size), Image.BILINEAR)
    t = TF.to_tensor(img_resized)
    t = TF.normalize(t, list(IMAGENET_MEAN), list(IMAGENET_STD))
    return t.unsqueeze(0).to(DEVICE, non_blocking=True)


# ──────────────────────────────────────────────────────────────────────────────
# sliding-window logit accumulation
# ──────────────────────────────────────────────────────────────────────────────

def _tile_starts(total: int, window: int, stride: int) -> list[int]:
    """Return left-edge positions so every pixel is covered at least once.

    The last tile is anchored at ``max(0, total - window)`` so it always fits;
    its overlap with the previous tile is whatever falls out of the geometry
    and is generally not equal to ``stride``. The blend window in
    ``_sliding_window_logits`` makes that asymmetry harmless because edge
    contributions get tiny weights anyway.
    """
    if total <= window:
        return [0]
    starts: list[int] = list(range(0, total - window, stride))
    last = total - window
    if not starts or starts[-1] != last:
        starts.append(last)
    return starts


@lru_cache(maxsize=8)
def _blend_window(size: int, edge_frac: float = 0.25) -> torch.Tensor:
    """``[1, 1, size, size]`` raised-cosine taper, flat in the centre.

    Predictions near a tile's edge lack receptive-field context (the model
    can't see beyond the crop), so they're systematically less reliable than
    centre predictions. Multiplying each tile's contribution by this window
    before accumulating means: in overlap regions the confident centres of
    one tile dominate over the unreliable edges of its neighbours, and the
    irregular overlap of the last tile (anchored at ``H - window``, see
    ``_tile_starts``) stops being a special case — its edge contributions
    are weighted near zero anyway.

    A tiny floor (``1e-3``) keeps the eventual divide-by-weight finite at
    the very corners.
    """
    n = size
    taper_n = max(1, int(round(edge_frac * n)))
    w = torch.ones(n, dtype=torch.float32)
    if taper_n > 1:
        # raised-cosine ramp from ~0 up to 1 over ``taper_n`` samples
        ramp = 0.5 * (1 - torch.cos(torch.linspace(0.0, math.pi, taper_n + 2)[1:-1]))
        w[:taper_n] = ramp
        w[-taper_n:] = ramp.flip(0)
    w = w.clamp_(min=1e-3)
    return torch.outer(w, w).unsqueeze(0).unsqueeze(0)      # [1, 1, n, n]


@torch.no_grad()
def _sliding_window_logits(
    model: torch.nn.Module,
    img: Image.Image,
    window: int = INFER_INPUT_SIZE,
    stride: int = SLIDE_STRIDE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tile *img* with overlapping windows; return weighted-blended logits.

    Each tile contributes to the accumulator scaled by a 2D raised-cosine
    window that is flat in the centre and rolls off to ~0 at the edges.
    This kills tile-boundary seams that uniform averaging would produce,
    and it makes the last (irregularly-overlapping) tile a non-special
    case. Accumulators live on CPU so large images don't OOM the GPU.

    Returns:
        bd_acc   – [1, NUM_BD_CLASSES,   H, W]  float32, CPU
        room_acc – [1, NUM_ROOM_CLASSES, H, W]  float32, CPU
    """
    W, H = img.size

    bd_acc   = torch.zeros(1, NUM_BD_CLASSES,   H, W, dtype=torch.float32)
    room_acc = torch.zeros(1, NUM_ROOM_CLASSES, H, W, dtype=torch.float32)
    weight   = torch.zeros(1, 1,                H, W, dtype=torch.float32)

    blend = _blend_window(window)                          # [1, 1, window, window]

    for y0 in _tile_starts(H, window, stride):
        for x0 in _tile_starts(W, window, stride):
            crop = img.crop((x0, y0, x0 + window, y0 + window))
            x = _preprocess(crop)                          # [1, 3, window, window] on DEVICE
            bd_logits, room_logits = model(x)              # [1, C, window, window] on DEVICE

            bd_w   = bd_logits.cpu()   * blend
            room_w = room_logits.cpu() * blend

            bd_acc  [:, :, y0:y0 + window, x0:x0 + window] += bd_w
            room_acc[:, :, y0:y0 + window, x0:x0 + window] += room_w
            weight  [:, :, y0:y0 + window, x0:x0 + window] += blend

    weight.clamp_(min=1e-6)
    bd_acc   /= weight
    room_acc /= weight
    return bd_acc, room_acc


# ──────────────────────────────────────────────────────────────────────────────
# vectorization
# ──────────────────────────────────────────────────────────────────────────────

def vectorize_mask(
    mask: np.ndarray,
    simplify_eps: float = VECTORIZE_EPS,
    min_area: int = VECTORIZE_MIN_AREA,
    min_area_by_class: dict[int, float] | None = None,
) -> list[dict]:
    """Convert a [H, W] integer class mask to a list of GeoJSON-style features.

    Each feature contains:
        class_id    – integer in [0..10]
        class_label – human-readable name from INDEX_TO_LABEL
        geometry    – GeoJSON Polygon (coordinates in pixel space, origin top-left)
        area_px     – contour area in pixels (useful for filtering downstream)

    Args:
        mask        – uint8/int numpy array [H, W] with values in [0..10]
        simplify_eps – simplification as a percentage of perimeter, capped at
                       0.5 native pixels with topology preservation
        min_area    – discard contours with area < this value (pixels²)
        min_area_by_class – optional class-specific native-area overrides

    Returns:
        List of feature dicts, sorted by area descending (largest rooms first).
    """
    # Share the hole-aware polygonizer without applying morphology or repair.
    from src.vectorize_pipeline import mask_to_features
    return mask_to_features(mask, simplify_eps=simplify_eps, min_area=min_area, min_area_by_class=min_area_by_class)


def save_geojson(features: list[dict], path: Path, image_size: tuple[int, int]) -> None:
    """Write features as a GeoJSON FeatureCollection (pixel CRS)."""
    W, H = image_size
    collection = {
        "type": "FeatureCollection",
        "metadata": {
            "crs":    "pixel",
            "width":  W,
            "height": H,
            "classes": INDEX_TO_LABEL,
        },
        "features": [
            {
                "type":       "Feature",
                "geometry":   f["geometry"],
                "properties": {
                    "class_id":    f["class_id"],
                    "class_label": f["class_label"],
                    "area_px":     f["area_px"],
                },
            }
            for f in features
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(collection, separators=(",", ":")))


# ──────────────────────────────────────────────────────────────────────────────
# single-image inference (resize path — original behaviour)
# ──────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def predict_one(model: torch.nn.Module, png_path: Path, out_dir: Path, *,
                vectorize: bool = False, simplify_eps: float = VECTORIZE_EPS,
                min_area: int = VECTORIZE_MIN_AREA) -> None:
    """Resize → infer → nearest-upsample back (original single-pass approach)."""
    img = Image.open(png_path).convert("RGB")
    W, H = img.size
    x = _preprocess(img)

    bd_logits, room_logits = model(x)               # both [1,C,S,S]
    fused = fuse_logits(bd_logits, room_logits)      # [1, S, S]

    fused = fused.unsqueeze(1).float()
    fused = F.interpolate(fused, size=(H, W), mode="nearest")
    out = fused.squeeze().to(torch.uint8).cpu().numpy()
    assert out.shape == (H, W), f"got {out.shape} expected {(H, W)}"

    out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out, mode="L").save(out_dir / f"{png_path.stem}.png", optimize=True)
    if vectorize:
        features = vectorize_mask(out, simplify_eps=simplify_eps, min_area=min_area)
        save_geojson(features, out_dir / f"{png_path.stem}.geojson", (W, H))


# ──────────────────────────────────────────────────────────────────────────────
# single-image inference (sliding-window path)
# ──────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def predict_one_sliding(
    model: torch.nn.Module,
    png_path: Path,
    out_dir: Path,
    stride: int = SLIDE_STRIDE,
    vectorize: bool = False,
    simplify_eps: float = VECTORIZE_EPS,
    min_area: int = VECTORIZE_MIN_AREA,
    pipeline: bool = False,
    id_tolerance: float = 4.0,
) -> None:
    """Sliding-window inference with optional vectorization.

    Steps:
        1. Tile the native-resolution image with overlapping 512×512 windows.
        2. Average bd/room logits over all overlapping tiles.
        3. Fuse → 11-class integer mask → save as PNG.
        4. (vectorize=True) Trace contours per class → simplify → save as GeoJSON.
        5. (pipeline=True) Run the full vectorize_floorplan linker:
           morphology → polygonize → regularize → tolerance-based IDs → clean
           raster. Writes ``<stem>.geojson`` and ``<stem>.clean.png``.
    """
    img = Image.open(png_path).convert("RGB")
    W, H = img.size

    # accumulate averaged logits on CPU
    bd_acc, room_acc = _sliding_window_logits(model, img, window=INFER_INPUT_SIZE, stride=stride)

    # fuse on GPU (move only the final maps)
    fused = fuse_logits(bd_acc.to(DEVICE), room_acc.to(DEVICE))   # [1, H, W]
    mask_np = fused.squeeze().to(torch.uint8).cpu().numpy()        # [H, W]
    assert mask_np.shape == (H, W), f"got {mask_np.shape} expected {(H, W)}"

    out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask_np, mode="L").save(out_dir / f"{png_path.stem}.png", optimize=True)

    if pipeline:
        result = vectorize_floorplan(
            mask_np,
            simplify_eps=simplify_eps,
            min_area=min_area,
            id_tolerance=id_tolerance,
        )
        save_pipeline_outputs(result, out_dir, png_path.stem)
    elif vectorize:
        features = vectorize_mask(mask_np, simplify_eps=simplify_eps, min_area=min_area)
        save_geojson(features, out_dir / f"{png_path.stem}.geojson", image_size=(W, H))


# ──────────────────────────────────────────────────────────────────────────────
# entry point
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt",         type=Path,  default=CKPT_DIR / "best.pt")
    parser.add_argument("--test-dir",     type=Path,  default=TEST_IMAGES_DIR)
    parser.add_argument("--out-dir",      type=Path,  default=MASKS_OUT_DIR)
    parser.add_argument("--sliding",      action="store_true",
                        help="Use sliding-window inference instead of single-pass resize.")
    parser.add_argument("--stride",       type=int,   default=SLIDE_STRIDE,
                        help="Tile stride in pixels (default: %(default)s, i.e. 75%% overlap).")
    parser.add_argument("--vectorize",    action="store_true",
                        help="Also save per-class polygons as GeoJSON (requires opencv).")
    parser.add_argument("--pipeline",     action="store_true",
                        help="Run the full vectorize_floorplan linker (morphology + "
                             "regularize + tolerance-based IDs + clean raster).")
    parser.add_argument("--id-tolerance", type=float, default=4.0,
                        help="Grid size in px for tolerance-based feature IDs (default: %(default)s).")
    parser.add_argument("--simplify-eps", type=float, default=VECTORIZE_EPS,
                        help="Douglas-Peucker epsilon as %% of arc length (default: %(default)s).")
    parser.add_argument("--min-area",     type=int,   default=VECTORIZE_MIN_AREA,
                        help="Minimum polygon area in pixels (default: %(default)s).")
    args = parser.parse_args()

    setup_cudnn()
    if not args.ckpt.exists():
        raise SystemExit(f"checkpoint not found: {args.ckpt}")
    if not args.test_dir.exists():
        raise SystemExit(f"test dir not found: {args.test_dir}")

    print(f"Device: {DEVICE}")
    print(f"Loading {args.ckpt}")
    state = torch.load(args.ckpt, map_location=DEVICE)
    model = load_checkpoint_model(state, DEVICE)     # architecture comes from the manifest
    model.eval()

    pngs = sorted(args.test_dir.glob("*.png"))
    if not pngs:
        raise SystemExit(f"No PNG files in {args.test_dir}; provide a flat image directory")
    mode = "sliding-window" if args.sliding or args.pipeline else "resize"
    print(f"Predicting {len(pngs)} test images [{mode}] → {args.out_dir}")
    if args.sliding:
        print(f"  window={INFER_INPUT_SIZE}  stride={args.stride}  vectorize={args.vectorize}")

    for p in tqdm(pngs):
        if args.sliding or args.pipeline:
            predict_one_sliding(
                model, p, args.out_dir,
                stride=args.stride,
                vectorize=args.vectorize,
                simplify_eps=args.simplify_eps,
                min_area=args.min_area,
                pipeline=args.pipeline,
                id_tolerance=args.id_tolerance,
            )
        else:
            predict_one(model, p, args.out_dir, vectorize=args.vectorize,
                        simplify_eps=args.simplify_eps, min_area=args.min_area)

    print("Done.")


if __name__ == "__main__":
    main()
