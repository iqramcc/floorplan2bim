"""LMDB-backed PyTorch dataset for floor-plan segmentation.

Yields (image, room_gt, boundary_gt, fp_id) where:
    image:       FloatTensor [3, H, W], ImageNet-normalised
    room_gt:     LongTensor  [H, W] in [0..7]   (8-class room head)
    boundary_gt: LongTensor  [H, W] in [0..3]   (4-class boundary head)
    fp_id:       str (only used for inspection / logging)

Augmentations are joint over (image, mask) and only applied when augment=True.
LMDB env is opened lazily after worker fork — opening before fork breaks
DataLoader workers silently (the env file descriptor isn't shareable).
"""
from __future__ import annotations
import io
import pickle
from pathlib import Path

import lmdb
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

from src.config import (
    INPUT_SIZE, IMAGENET_MEAN, IMAGENET_STD,
)
from src.svg_to_mask import fuse_to_room_and_boundary


# k → PIL transpose op for the k*90° rotation used in joint augmentation.
# Pillow ≥ 9.1 exposes these under Image.Transpose; older releases put them on Image.
_T = getattr(Image, "Transpose", Image)
_ROTATE_OPS = {1: _T.ROTATE_90, 2: _T.ROTATE_180, 3: _T.ROTATE_270}


def _open_env(path: Path) -> lmdb.Environment:
    return lmdb.open(
        str(path),
        subdir=False,
        readonly=True,
        lock=False,
        readahead=False,
        meminit=False,
        max_readers=128,
    )


def _peek_length(path: Path) -> int:
    env = _open_env(path)
    try:
        with env.begin() as txn:
            raw = txn.get(b"__len__")
            if raw is None:
                raise RuntimeError(f"LMDB at {path} missing __len__ key")
            return pickle.loads(raw)
    finally:
        env.close()


class LmdbFloorplanDataset(Dataset):
    def __init__(self, lmdb_path: Path | str, augment: bool):
        self.lmdb_path = Path(lmdb_path)
        if not self.lmdb_path.exists():
            raise FileNotFoundError(self.lmdb_path)
        self.augment = augment
        self._length = _peek_length(self.lmdb_path)
        self._env: lmdb.Environment | None = None  # opened lazily after fork

    def __len__(self) -> int:
        return self._length

    def _ensure_env(self) -> lmdb.Environment:
        if self._env is None:
            self._env = _open_env(self.lmdb_path)
        return self._env

    def __getitem__(self, i: int):
        env = self._ensure_env()
        key = f"{i:08d}".encode("ascii")
        with env.begin() as txn:
            raw = txn.get(key)
        if raw is None:
            raise KeyError(f"index {i} not in LMDB {self.lmdb_path}")
        rec = pickle.loads(raw)

        image = Image.open(io.BytesIO(rec["image_png"])).convert("RGB")
        mask  = Image.open(io.BytesIO(rec["mask_png"])).convert("L")
        fp_id = rec["fp_id"]

        # joint geometric augmentation
        if self.augment:
            image, mask = self._augment_joint(image, mask)

        # resize to INPUT_SIZE
        image = image.resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR)
        mask  = mask.resize((INPUT_SIZE, INPUT_SIZE), Image.NEAREST)

        # image-only colour augmentation (after resize is fine; ColorJitter is per-pixel)
        if self.augment:
            image = self._color_jitter(image)

        # to tensors
        img_t = TF.to_tensor(image)  # [3,H,W] float in [0,1]
        img_t = TF.normalize(img_t, list(IMAGENET_MEAN), list(IMAGENET_STD))

        mask_np = np.asarray(mask, dtype=np.uint8)
        room_np, bd_np = fuse_to_room_and_boundary(mask_np)
        room_t = torch.from_numpy(room_np).long()       # [H,W]
        bd_t   = torch.from_numpy(bd_np).long()         # [H,W]

        return img_t, room_t, bd_t, fp_id

    # ── augmentations ────────────────────────────────────────────────────────
    def _augment_joint(self, image: Image.Image, mask: Image.Image) -> tuple[Image.Image, Image.Image]:
        # horizontal flip
        if torch.rand(1).item() < 0.5:
            image = TF.hflip(image)
            mask  = TF.hflip(mask)

        # vertical flip (floor plans are reasonably symmetric across y too)
        if torch.rand(1).item() < 0.5:
            image = TF.vflip(image)
            mask  = TF.vflip(mask)

        # 0/90/180/270 rotation (axis-aligned data — we keep right angles)
        #
        # Use PIL's transpose, NOT TF.rotate: TF.rotate defaults to expand=False,
        # which keeps the *input* canvas shape and therefore hard-crops everything
        # outside the original W×H box when the canvas is non-square. On a 1200×600
        # plan that discards half the labelled pixels, and the lost region is refilled
        # with fill=0 — which is the Background class, not an ignore label — so the
        # model gets actively supervised to call real rooms "Background" on ~50% of
        # samples. transpose() is exact, lossless, and swaps W/H for 90°/270°
        # (harmless: we resize to a square INPUT_SIZE immediately after).
        k = int(torch.randint(0, 4, (1,)).item())
        if k:
            op = _ROTATE_OPS[k]
            image = image.transpose(op)
            mask  = mask.transpose(op)
        return image, mask

    def _color_jitter(self, image: Image.Image) -> Image.Image:
        # mild — floor plans are mostly white/grey; aggressive jitter is harmful
        if torch.rand(1).item() < 0.5:
            image = TF.adjust_brightness(image, brightness_factor=float(0.8 + 0.4 * torch.rand(1).item()))
        if torch.rand(1).item() < 0.5:
            image = TF.adjust_contrast(image, contrast_factor=float(0.8 + 0.4 * torch.rand(1).item()))
        return image
