"""HRNet-W32 backbone + DeepFloorplan-style two-task head with non-local context.

Architecture
------------
1. HRNet-W32 (timm, pretrained, features_only=True) yields four feature maps
   at strides /4, /8, /16, /32; channels are read from timm feature_info.
2. Up-sample F2/F3/F4 to /4, concat with F1 → reduce to DECODER_DIM via 1x1 conv.
3. Two parallel branches at /4 res:
       boundary_feat = Conv-BN-ReLU(DECODER_DIM)
       room_feat     = Conv-BN-ReLU(DECODER_DIM)
4. NonLocalContext(boundary_feat, room_feat) → context-enhanced room_feat (/4)
   - Direct port of DeepFloorplan net.py:_non_local_context with PyTorch-isms.
5. Two 1x1 heads:
       boundary_logits  (NUM_BD_CLASSES   = 4 channels)
       room_logits      (NUM_ROOM_CLASSES = 8 channels)
6. Both bilinearly upsampled to full input resolution.

Inference fusion (in fuse_logits):
    room_pred  = argmax(room_logits)   ∈ [0..7]   → map 7 → 10 (Undefined)
    bd_pred    = argmax(boundary_logits) ∈ [0..3]
    out = room_pred  (with class 7→10)
    out[bd_pred == 1] = 7   # Wall
    out[bd_pred == 2] = 8   # Door
    out[bd_pred == 3] = 9   # Window
"""
from __future__ import annotations
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

import timm

from src.config import (
    BACKBONE, DECODER_DIM, NUM_BD_CLASSES, NUM_ROOM_CLASSES,
    USE_ATTENTION, ATTN_STRIDE, ROOM_INDEX_TO_FUSE, BD_INDEX_TO_FUSE,
    HRNET_LOCAL_CANDIDATES, BACKBONE_OUT_INDICES,
    MODEL_ARCH, DLV3_BACKBONE, DLV3_OUT_INDICES, DLV3_OUTPUT_STRIDE, DLV3_ASPP_RATES,
    DLV3_ASPP_DIM, DLV3_LOWLEVEL_DIM, DLV3_HF_REPO_ID, DLV3_LOCAL_DIR, DLV3_LOCAL_CANDIDATES,
)


# ──────────────────────────────────────────────────────────────────────────────
# pretrained-weight loader (uses local file if present, else falls back to HF)
# ──────────────────────────────────────────────────────────────────────────────

def _load_state_from_file(path: Path) -> dict[str, torch.Tensor]:
    """Load a state_dict from .safetensors or .bin/.pth."""
    suffix = path.suffix.lower()
    if suffix == ".safetensors":
        from safetensors.torch import load_file
        return load_file(str(path))
    return torch.load(str(path), map_location="cpu", weights_only=True)


def _build_backbone(name: str, pretrained: bool) -> nn.Module:
    """Build the timm backbone in features_only mode.

    If a local pretrained checkpoint exists in `pretrained/hrnet_w32/`, load
    from it and silently drop classifier-head keys (`downsamp_modules`,
    `final_layer`, `classifier`, …) that don't exist in the features-only
    model. Otherwise download once via `src.download_model` (verbose, with a
    progress bar), cache to that directory, and load from disk.

    We deliberately avoid timm's `pretrained=True` fallback because it can
    silently hang for minutes on a slow / blocked network — the user just sees
    "stuck at initialized" with no progress indicator.
    """
    # Always create the model with pretrained=False; we own the weight loading.
    #
    # out_indices matters a lot here. timm's HRNet emits 5 feature levels; index 0
    # is the raw stem (conv1→bn1→act1) at stride 2, which carries edge filters and
    # no semantics. The historical (0,1,2,3) therefore fed a stem conv into the
    # decoder AND dropped index 4 — the /32, 1024-channel stage that is the only one
    # whose receptive field spans the whole plan. Room-type classification is exactly
    # a global-layout task, so that drop hurt the head that owns 7 of 11 classes.
    # (0,1,2,3) also forced the decoder to run at /2 instead of /4, i.e. 4x the
    # pixels — which is why BATCH_SIZE had to be so small.
    model = timm.create_model(
        name, pretrained=False, features_only=True,
        out_indices=BACKBONE_OUT_INDICES,
    )

    if not pretrained:
        return model

    local_path: Path | None = next(
        (p for p in HRNET_LOCAL_CANDIDATES if p.exists() and p.stat().st_size > 0),
        None,
    )

    if local_path is None:
        # Fetch now — verbose, errors loudly if the network is unreachable.
        from src.download_model import download
        print(
            f"[model] no local checkpoint at {HRNET_LOCAL_CANDIDATES[0].parent} — "
            f"downloading from HuggingFace once and caching there…"
        )
        local_path = download(force=False)

    state = _load_state_from_file(local_path)
    model_keys = set(model.state_dict().keys())
    filtered = {k: v for k, v in state.items() if k in model_keys}
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    # `missing` may contain BN num_batches_tracked or anything truly absent
    # — both expected when adapting a classifier checkpoint to a feature net.
    # `unexpected` should be empty after filtering.
    if unexpected:
        print(f"[model] WARN: unexpected keys after filtering: {unexpected[:5]}…")
    print(
        f"[model] loaded backbone from {local_path}  "
        f"(matched {len(filtered)}/{len(state)} keys, "
        f"{len(missing)} missing in checkpoint)"
    )
    return model


# ──────────────────────────────────────────────────────────────────────────────
# building blocks
# ──────────────────────────────────────────────────────────────────────────────

class ConvBNReLU(nn.Module):
    def __init__(self, in_c: int, out_c: int, k: int = 3, p: int | None = None):
        super().__init__()
        if p is None:
            p = k // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, k, padding=p, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


# ──────────────────────────────────────────────────────────────────────────────
# directional context block (port of DeepFloorplan _non_local_context)
# ──────────────────────────────────────────────────────────────────────────────

class NonLocalContext(nn.Module):
    """Boundary-attention-gated directional context aggregation.

    Given two feature maps tensor1 (boundary) and tensor2 (room), both [N,C,H,W]:
      1. attention map a from boundary feat: 2 conv → 1x1 conv → sigmoid → [N,1,H,W]
      2. squeezed room signal x = conv(C → 1) of room feat,  then x ← a * x
      3. sum 4 directional contexts of x with FIXED kernels (not learned):
           - horizontal (kernel hs × 1, all-ones)
           - vertical   (kernel 1  × vs, all-ones)
           - main diag  (kernel hs × vs, eye)
           - anti diag  (kernel hs × vs, eye flipped horizontally)
         where hs ≈ H/stride, vs ≈ W/stride, both forced odd.
      4. c = a * (h + v + d1 + d2)            (double attention, suppresses bleed)
      5. expand c back to C via 1x1 conv → concat with original room_feat → conv
    """
    def __init__(self, channels: int, *, stride: int = 4):
        super().__init__()
        self.channels = channels
        self.stride = stride

        # attention branch (operates on boundary feat)
        self.fa1 = ConvBNReLU(channels, channels)
        self.fa2 = ConvBNReLU(channels, channels)
        self.fa_out = nn.Conv2d(channels, 1, kernel_size=1)

        # squeeze room feat to single channel
        self.fx1 = ConvBNReLU(channels, channels)
        self.fx_out = nn.Conv2d(channels, 1, kernel_size=1)

        # expand context back to C
        self.expand = nn.Conv2d(1, channels, kernel_size=1)

        # post-concat refinement
        self.refine = ConvBNReLU(channels * 2, channels)

    @staticmethod
    def _odd(n: int) -> int:
        return n if n % 2 == 1 else n + 1

    def _kernel_sizes(self, h: int, w: int) -> tuple[int, int]:
        hs = max(self.stride - 1, h // self.stride)
        vs = max(self.stride - 1, w // self.stride)
        return self._odd(hs), self._odd(vs)

    def _make_kernels(self, hs: int, vs: int, device, dtype):
        # ones kernels (h: [1,1,hs,1], v: [1,1,1,vs])
        ones_h = torch.ones((1, 1, hs, 1), device=device, dtype=dtype)
        ones_v = torch.ones((1, 1, 1, vs), device=device, dtype=dtype)

        # diag kernels: pad eye(min(hs,vs)) to (hs, vs) then anti-diag = flip(diag, dim=-1)
        m = min(hs, vs)
        eye = torch.zeros((hs, vs), device=device, dtype=dtype)
        # place an `m`-long eye centred along the shorter axis
        offs_h = (hs - m) // 2
        offs_v = (vs - m) // 2
        for i in range(m):
            eye[offs_h + i, offs_v + i] = 1.0
        diag1 = eye.unsqueeze(0).unsqueeze(0)                     # [1,1,hs,vs]
        diag2 = torch.flip(diag1, dims=[-1])                       # anti-diagonal
        return ones_h, ones_v, diag1, diag2

    def forward(self, tensor1: torch.Tensor, tensor2: torch.Tensor) -> torch.Tensor:
        assert tensor1.shape == tensor2.shape, \
            f"shape mismatch {tensor1.shape} vs {tensor2.shape}"
        n, c, h, w = tensor1.shape

        # attention from boundary
        a = self.fa1(tensor1)
        a = self.fa2(a)
        a = self.fa_out(a)                  # [N,1,H,W]
        a = torch.sigmoid(a)

        # squeezed room signal
        x = self.fx1(tensor2)
        x = self.fx_out(x)                  # [N,1,H,W]
        x = a * x                           # pre-attention

        hs, vs = self._kernel_sizes(h, w)
        ones_h, ones_v, diag1, diag2 = self._make_kernels(hs, vs, x.device, x.dtype)

        ph, pv = hs // 2, vs // 2
        h_ctx = F.conv2d(x, ones_h, padding=(ph, 0))
        v_ctx = F.conv2d(x, ones_v, padding=(0, pv))
        d1    = F.conv2d(x, diag1,  padding=(ph, pv))
        d2    = F.conv2d(x, diag2,  padding=(ph, pv))

        c1 = a * (h_ctx + v_ctx + d1 + d2)        # double attention
        c1 = self.expand(c1)                      # [N,C,H,W]

        out = self.refine(torch.cat([tensor2, c1], dim=1))
        return out


# ──────────────────────────────────────────────────────────────────────────────
# full model
# ──────────────────────────────────────────────────────────────────────────────

class FloorplanNet(nn.Module):
    def __init__(self, backbone: str = BACKBONE, pretrained: bool = True):
        super().__init__()
        self.backbone = _build_backbone(backbone, pretrained=pretrained)
        ch = self.backbone.feature_info.channels()
        if len(ch) != 4:
            raise RuntimeError(
                f"Expected 4 feature scales from {backbone}, got {len(ch)}: {ch}"
            )

        # 1x1 reductions to a common dim, then a 3x3 conv after concat
        self.reduce = nn.ModuleList([
            ConvBNReLU(c, DECODER_DIM, k=1) for c in ch
        ])
        self.fuse = ConvBNReLU(DECODER_DIM * 4, DECODER_DIM, k=3)

        # branch features
        self.bd_branch   = ConvBNReLU(DECODER_DIM, DECODER_DIM, k=3)
        self.room_branch = ConvBNReLU(DECODER_DIM, DECODER_DIM, k=3)

        if USE_ATTENTION:
            self.context = NonLocalContext(DECODER_DIM, stride=ATTN_STRIDE)
        else:
            self.context = None

        # heads
        self.bd_head   = nn.Conv2d(DECODER_DIM, NUM_BD_CLASSES,   kernel_size=1)
        self.room_head = nn.Conv2d(DECODER_DIM, NUM_ROOM_CLASSES, kernel_size=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (boundary_logits, room_logits), both [N,C,H,W] at INPUT_SIZE res."""
        H, W = x.shape[-2:]
        feats = self.backbone(x)                         # list of 4 maps

        # upsample everything to /4 (size of feats[0]) and reduce to DECODER_DIM
        target_size = feats[0].shape[-2:]
        ups = []
        for r, f in zip(self.reduce, feats):
            f = r(f)
            if f.shape[-2:] != target_size:
                f = F.interpolate(f, size=target_size, mode="bilinear", align_corners=False)
            ups.append(f)
        fused = self.fuse(torch.cat(ups, dim=1))         # [N, DEC, H/4, W/4]

        bd_feat   = self.bd_branch(fused)
        room_feat = self.room_branch(fused)
        if self.context is not None:
            room_feat = self.context(bd_feat, room_feat)

        bd_logits   = self.bd_head(bd_feat)               # [N, 4, H/4, W/4]
        room_logits = self.room_head(room_feat)           # [N, 8, H/4, W/4]

        # upsample logits to full input resolution
        bd_logits   = F.interpolate(bd_logits,   size=(H, W), mode="bilinear", align_corners=False)
        room_logits = F.interpolate(room_logits, size=(H, W), mode="bilinear", align_corners=False)
        return bd_logits, room_logits


# ──────────────────────────────────────────────────────────────────────────────
# inference-time fusion to 11-class output
# ──────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def fuse_logits(bd_logits: torch.Tensor, room_logits: torch.Tensor) -> torch.Tensor:
    """Returns LongTensor [N, H, W] of fused 11-class predictions in [0..10]."""
    room_pred = room_logits.argmax(dim=1)              # [N,H,W] in [0..7]
    bd_pred   = bd_logits.argmax(dim=1)                # [N,H,W] in [0..3]

    out = room_pred.clone()
    # remap room class 7 → fused 10 (Undefined)
    for r_idx, fuse_idx in ROOM_INDEX_TO_FUSE.items():
        if r_idx != fuse_idx:
            out[room_pred == r_idx] = fuse_idx

    # overlay boundary classes (Wall/Door/Window overwrite room)
    for bd_idx, fuse_idx in BD_INDEX_TO_FUSE.items():
        out[bd_pred == bd_idx] = fuse_idx
    return out


# ──────────────────────────────────────────────────────────────────────────────
# second architecture (gap G10): DeepLabV3+ with the SAME two-task head
# ──────────────────────────────────────────────────────────────────────────────

def _build_dlv3_backbone(pretrained: bool) -> nn.Module:
    """timm ResNet-50, output stride 16, features at /4 (layer1) and /16 (layer4)."""
    model = timm.create_model(
        DLV3_BACKBONE, pretrained=False, features_only=True,
        out_indices=DLV3_OUT_INDICES, output_stride=DLV3_OUTPUT_STRIDE,
    )
    if not pretrained:
        return model
    local_path = next((p for p in DLV3_LOCAL_CANDIDATES if p.exists() and p.stat().st_size > 0), None)
    if local_path is None:
        from huggingface_hub import hf_hub_download
        print(f"[model] no local checkpoint at {DLV3_LOCAL_DIR} — downloading {DLV3_HF_REPO_ID} once…")
        DLV3_LOCAL_DIR.mkdir(parents=True, exist_ok=True)
        local_path = Path(hf_hub_download(
            repo_id=DLV3_HF_REPO_ID, filename="model.safetensors", local_dir=str(DLV3_LOCAL_DIR)))
    state = _load_state_from_file(local_path)
    model_keys = set(model.state_dict().keys())
    filtered = {k: v for k, v in state.items() if k in model_keys}
    if len(filtered) < 0.9 * len(model_keys):
        raise RuntimeError(f"pretrained weights match only {len(filtered)}/{len(model_keys)} backbone keys")
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    if unexpected:
        print(f"[model] WARN: unexpected keys after filtering: {unexpected[:5]}…")
    print(f"[model] loaded backbone from {local_path}  "
          f"(matched {len(filtered)}/{len(state)} keys, {len(missing)} missing in checkpoint)")
    return model


class ASPP(nn.Module):
    """Atrous spatial pyramid pooling (1x1 + three dilated 3x3 + image pooling)."""
    def __init__(self, in_c: int, out_c: int, rates: tuple[int, ...]):
        super().__init__()
        self.branches = nn.ModuleList(
            [ConvBNReLU(in_c, out_c, k=1)] +
            [nn.Sequential(
                nn.Conv2d(in_c, out_c, 3, padding=r, dilation=r, bias=False),
                nn.BatchNorm2d(out_c), nn.ReLU(inplace=True)) for r in rates]
        )
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), ConvBNReLU(in_c, out_c, k=1))
        self.project = ConvBNReLU(out_c * (len(rates) + 2), out_c, k=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outs = [b(x) for b in self.branches]
        pooled = F.interpolate(self.pool(x), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.project(torch.cat(outs + [pooled], dim=1))


class DeepLabV3PlusNet(nn.Module):
    """ResNet-50 (OS16) + ASPP + low-level skip decoder → identical two-task head.

    Output contract is the same as FloorplanNet: forward(x) -> (boundary_logits
    [N,4,H,W], room_logits [N,8,H,W]) at input resolution. From the /4 fused feature
    onward (bd_branch, room_branch, NonLocalContext, 1x1 heads) the layers are the same
    as FloorplanNet's, so the comparison isolates the encoder/decoder family.
    """
    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.backbone = _build_dlv3_backbone(pretrained)
        low_c, high_c = self.backbone.feature_info.channels()
        self.aspp = ASPP(high_c, DLV3_ASPP_DIM, DLV3_ASPP_RATES)
        self.low_reduce = ConvBNReLU(low_c, DLV3_LOWLEVEL_DIM, k=1)
        self.fuse = nn.Sequential(
            ConvBNReLU(DLV3_ASPP_DIM + DLV3_LOWLEVEL_DIM, DECODER_DIM, k=3),
            ConvBNReLU(DECODER_DIM, DECODER_DIM, k=3),
        )
        self.bd_branch   = ConvBNReLU(DECODER_DIM, DECODER_DIM, k=3)
        self.room_branch = ConvBNReLU(DECODER_DIM, DECODER_DIM, k=3)
        self.context = NonLocalContext(DECODER_DIM, stride=ATTN_STRIDE) if USE_ATTENTION else None
        self.bd_head   = nn.Conv2d(DECODER_DIM, NUM_BD_CLASSES,   kernel_size=1)
        self.room_head = nn.Conv2d(DECODER_DIM, NUM_ROOM_CLASSES, kernel_size=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        H, W = x.shape[-2:]
        low, high = self.backbone(x)                     # /4 and /16
        high = self.aspp(high)
        high = F.interpolate(high, size=low.shape[-2:], mode="bilinear", align_corners=False)
        fused = self.fuse(torch.cat([high, self.low_reduce(low)], dim=1))   # [N, DEC, H/4, W/4]

        bd_feat   = self.bd_branch(fused)
        room_feat = self.room_branch(fused)
        if self.context is not None:
            room_feat = self.context(bd_feat, room_feat)
        bd_logits   = F.interpolate(self.bd_head(bd_feat),     size=(H, W), mode="bilinear", align_corners=False)
        room_logits = F.interpolate(self.room_head(room_feat), size=(H, W), mode="bilinear", align_corners=False)
        return bd_logits, room_logits


# ──────────────────────────────────────────────────────────────────────────────
# architecture selection / checkpoint round-trip
# ──────────────────────────────────────────────────────────────────────────────

# Config keys that define each architecture; these are recorded in the run manifest
# and compared at load time so a checkpoint can never be loaded into a different net.
_COMMON_ARCH_KEYS = ("DECODER_DIM", "USE_ATTENTION", "ATTN_STRIDE", "NUM_ROOM_CLASSES", "NUM_BD_CLASSES")
ARCH_KEYS = {
    "hrnet": ("BACKBONE", "BACKBONE_OUT_INDICES") + _COMMON_ARCH_KEYS,
    "deeplabv3plus": ("DLV3_BACKBONE", "DLV3_OUT_INDICES", "DLV3_OUTPUT_STRIDE", "DLV3_ASPP_RATES",
                      "DLV3_ASPP_DIM", "DLV3_LOWLEVEL_DIM") + _COMMON_ARCH_KEYS,
}


def build_model(arch: str | None = None, pretrained: bool = True) -> nn.Module:
    """Construct the segmentation network for *arch* (default: config.MODEL_ARCH)."""
    arch = arch or MODEL_ARCH
    if arch == "hrnet":
        return FloorplanNet(pretrained=pretrained)
    if arch == "deeplabv3plus":
        return DeepLabV3PlusNet(pretrained=pretrained)
    raise ValueError(f"unknown architecture {arch!r}")


def checkpoint_arch(manifest: dict | None) -> str:
    """Architecture recorded in a checkpoint manifest; pre-G10 manifests are HRNet."""
    return ((manifest or {}).get("settings", {}) or {}).get("MODEL_ARCH", "hrnet")


def check_arch_settings(manifest: dict) -> str:
    """Raise ValueError if the manifest's architecture settings differ from config."""
    import json
    from src import config as cfg
    arch = checkpoint_arch(manifest)
    if arch not in ARCH_KEYS:
        raise ValueError(f"Checkpoint architecture unknown: {arch}")
    saved = manifest.get("settings", {})
    for key in ARCH_KEYS[arch]:
        if saved.get(key) != json.loads(json.dumps(getattr(cfg, key))):
            raise ValueError(f"Checkpoint architecture differs: {key}")
    return arch


def load_checkpoint_model(state: dict, device=None) -> nn.Module:
    """Build the right network for a loaded checkpoint dict and load its weights."""
    arch = check_arch_settings(state.get("manifest", {})) if state.get("manifest") else "hrnet"
    model = build_model(arch, pretrained=False)
    model.load_state_dict(state["model"])
    return model.to(device) if device is not None else model
