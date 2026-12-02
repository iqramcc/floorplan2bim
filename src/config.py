"""All knobs in one place. Edit here, not in scripts.

Knobs that differ between machines (paths, batch size, workers, epochs) can be
overridden with FP_* environment variables so the same checkout trains unmodified
on a laptop and on a cluster node. Everything else is edited here.
"""
from __future__ import annotations
import os
from pathlib import Path
import torch


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _env_path(name: str, default: Path) -> Path:
    v = os.environ.get(name)
    return Path(v).expanduser().resolve() if v else default

# ─── repo paths ─────────────────────────────────────────────────────────────
REPO_ROOT       = Path(__file__).resolve().parents[1]

# ── dataset selection ───────────────────────────────────────────────────────
# "cubicasa5k" — public CC-BY-NC-SA dataset, official 4200/400/400 split. Use this
#                for anything reportable: it is citable and reviewers can rebuild it.
# "legacy"     — the flat competition export (problem1_floorplan/). Kept so old
#                runs remain reproducible; it is a relabelled CubiCasa5K subset.
DATASET         = os.environ.get("FP_DATASET", "cubicasa5k")

# CubiCasa5K layout (as shipped by Zenodo 10.5281/zenodo.2613548):
#   <root>/<category>/<id>/{F1_scaled.png, F1_original.png, model.svg}
#   <root>/{train,val,test}.txt   — one "/category/id/" per line
CUBICASA_ROOT   = _env_path("FP_CUBICASA_ROOT", REPO_ROOT / "data" / "cubicasa5k")
CUBICASA_IMAGE_NAME = "F1_scaled.png"     # the SVG's coordinate space matches this
CUBICASA_SVG_NAME   = "model.svg"
CUBICASA_SPLITS = {
    "train": CUBICASA_ROOT / "train.txt",
    "val":   CUBICASA_ROOT / "val.txt",
    "test":  CUBICASA_ROOT / "test.txt",
}

# Legacy flat competition export
DATA_ROOT       = _env_path("FP_DATA_ROOT", REPO_ROOT / "problem1_floorplan" / "hackathon_dataset_1")
IMAGES_DIR      = DATA_ROOT / "train" / "images"
SVG_DIR         = DATA_ROOT / "train" / "annotations"
TEST_IMAGES_DIR = DATA_ROOT / "test"  / "images"

CACHE_DIR       = _env_path("FP_CACHE_DIR", REPO_ROOT / "cache")
CKPT_DIR        = _env_path("FP_CKPT_DIR", REPO_ROOT / "checkpoints")
SUBMISSION_DIR  = REPO_ROOT / "submission"
MASKS_OUT_DIR   = SUBMISSION_DIR / "masks"

TRAIN_LMDB      = CACHE_DIR / "train.lmdb"
VAL_LMDB        = CACHE_DIR / "val.lmdb"
TEST_LMDB       = CACHE_DIR / "test.lmdb"
MANIFEST_PATH   = CACHE_DIR / "manifest.json"

# ─── data split ─────────────────────────────────────────────────────────────
# Dataset has 2500 PNGs and 2499 SVGs (fp_2600.png has no annotation, so
# _list_pairs skips it). Use all 2499 valid pairs.
TRAIN_TOTAL     = 2499        # use first N (image,svg) pairs sorted by fp ID
TRAIN_COUNT     = 2249
VAL_COUNT       = 250         # TRAIN_COUNT + VAL_COUNT == TRAIN_TOTAL
INPUT_SIZE      = _env_int("FP_INPUT_SIZE", 512)   # train/eval at this square size
NUM_WORKERS     = _env_int("FP_NUM_WORKERS", 4)
SEED            = _env_int("FP_SEED", 8964)

# ─── classes ────────────────────────────────────────────────────────────────
# Custom coarse 11-class research output; see docs/TAXONOMY.md
NUM_FUSE_CLASSES = 11
INDEX_TO_LABEL = {
    0: "Background", 1: "LivingRoom", 2: "Bedroom", 3: "Kitchen",
    4: "Bath", 5: "Entry", 6: "Outdoor", 7: "Wall",
    8: "Door", 9: "Window", 10: "Undefined",
}

# Internal model heads (DeepFloorplan-style two-task split)
# Room head: 8 channels — bg(0), Living(1), Bed(2), Kitchen(3), Bath(4),
#                         Entry(5), Outdoor(6), Undefined(7)
NUM_ROOM_CLASSES = 8
ROOM_INDEX_TO_FUSE = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 10}

# Boundary head: 4 channels — bg(0), Wall(1), Door(2), Window(3)
NUM_BD_CLASSES = 4
BD_INDEX_TO_FUSE = {1: 7, 2: 8, 3: 9}    # bd 0 leaves room class untouched

# SVG class subtype → final 11-class index (from problem statement)
SVG_SUBTYPE_TO_FUSE = {
    "LivingRoom": 1, "Living": 1,
    "Bedroom":    2,
    "Kitchen":    3,
    "Bathroom":   4, "Bath": 4, "Sauna": 4, "WC": 4,
    "Entry":      5, "Lobby": 5, "DraughtLobby": 5, "Hallway": 5,
    "Balcony":    6, "Outdoor": 6,
    # Wall, Door, Window are typed by their first word, not subtype:
    "External":   7,    # Wall External
    # Doors/Windows mapped by parent type below
    "Undefined":  10, "Laundry": 10, "Closet": 10, "ClosetRoom": 10,
    "UserDefined": 10,
}

# Research taxonomy v2: preserve the 11 numeric IDs, make coverage explicit.
# Undefined is a heterogeneous residual class, NOT evidence of annotation loss.
# See docs/TAXONOMY.md; never guess that e.g. a garage is a bedroom.
TAXONOMY_VERSION = "cubicasa-coarse11-v2"
SVG_SUBTYPE_TO_FUSE.update({
    "Hall": 5,
    **{token: 10 for token in (
        "Room", "Storage", "Utility", "Dining", "TechnicalRoom", "Garage",
        "DressingRoom", "Den", "CarPort", "Alcove", "Office", "Elevated",
        "Attic", "RecreationRoom", "Basement", "Library", "SwimmingPool",
        "RetailSpace", "Elevator", "OpenToBelow", "Garbage", "ExerciseRoom", "Bar",
    )},
})

# ─── model ──────────────────────────────────────────────────────────────────
BACKBONE        = "hrnet_w32"        # timm name; pretrained on ImageNet
# Which timm feature levels to take. HRNet emits 5; index 0 is the stride-2 stem
# conv (edge filters, no semantics) and index 4 is the /32 stage that carries
# whole-plan context. (1,2,3,4) → strides /4,/8,/16,/32, channels 128/256/512/1024.
# The legacy (0,1,2,3) fed the stem in and threw the global stage away.
BACKBONE_OUT_INDICES = (1, 2, 3, 4)
USE_ATTENTION   = True
ATTN_STRIDE     = 4                  # non-local kernel = (H/W)/ATTN_STRIDE, made odd
DECODER_DIM     = 256                # common channel after fusing HRNet streams

# ─── model architecture selection (gap G10: controlled second model) ────────
# "hrnet"         — HRNet-W32 multi-stream encoder + two-task head (the reference).
# "deeplabv3plus" — ResNet-50 (output stride 16) + ASPP + low-level skip decoder,
#                   feeding the IDENTICAL two-task head (boundary/room branches, non-local
#                   context, 1x1 heads). Same data, loss, optimizer, schedule, seed.
# Default stays "hrnet": unset FP_MODEL reproduces the pre-existing behaviour exactly.
MODEL_ARCH      = os.environ.get("FP_MODEL", "hrnet").strip().lower()
if MODEL_ARCH not in ("hrnet", "deeplabv3plus"):
    raise ValueError(f"FP_MODEL must be 'hrnet' or 'deeplabv3plus', got {MODEL_ARCH!r}")
DLV3_BACKBONE        = "resnet50"            # timm name
DLV3_OUT_INDICES     = (1, 4)                # layer1 (/4, 256ch) and layer4 (/16 with OS16, 2048ch)
DLV3_OUTPUT_STRIDE   = 16
DLV3_ASPP_RATES      = (6, 12, 18)
DLV3_ASPP_DIM        = 256
DLV3_LOWLEVEL_DIM    = 48
DLV3_HF_REPO_ID      = "timm/resnet50.tv_in1k"
DLV3_LOCAL_DIR       = REPO_ROOT / "pretrained" / "resnet50"
DLV3_LOCAL_CANDIDATES = (
    DLV3_LOCAL_DIR / "model.safetensors",
    DLV3_LOCAL_DIR / "pytorch_model.bin",
)

# Pretrained backbone weights — downloaded once, cached in repo
PRETRAINED_DIR        = REPO_ROOT / "pretrained"
HRNET_HF_REPO_ID      = "timm/hrnet_w32.ms_in1k"
HRNET_LOCAL_DIR       = PRETRAINED_DIR / "hrnet_w32"
HRNET_LOCAL_CANDIDATES = (
    HRNET_LOCAL_DIR / "model.safetensors",
    HRNET_LOCAL_DIR / "pytorch_model.bin",
)

# ─── training ───────────────────────────────────────────────────────────────
# Conservative desktop default, consistent with the dashboard. Measure the real
# optimizer-step benchmark on the target GPU before increasing batch size.
BATCH_SIZE      = _env_int("FP_BATCH_SIZE", 4)
EPOCHS          = _env_int("FP_EPOCHS", 80)
LR              = _env_float("FP_LR", 1e-4)
WEIGHT_DECAY    = 1e-4
LR_MIN          = 1e-6               # cosine floor
LOSS_TYPE       = "focal+lovasz"     # "focal+lovasz" | "balanced" | "ce"

# Per-class weights for focal loss.
# Room head: bg(0), Living(1), Bed(2), Kitchen(3), Bath(4), Entry(5), Outdoor(6), Undefined(7)
ROOM_CLASS_WEIGHTS = (0.5, 1.5, 4.0, 4.0, 5.0, 5.0, 6.0, 2.0)
# Boundary head: bg(0), Wall(1), Door(2), Window(3)
BD_CLASS_WEIGHTS   = (0.3, 2.0, 4.0, 3.0)

# How to balance the two task losses.
#   "fixed"       — constant TASK_WEIGHT_ROOM / TASK_WEIGHT_BD (default, correct)
#   "pixel_ratio" — legacy cross_two_tasks_weight(); collapses w_room to ~0.03–0.20
#                   because interior pixels swamp thin boundary pixels. Kept only so
#                   the failure can be reproduced as an ablation.
TASK_WEIGHTING    = "fixed"
TASK_WEIGHT_ROOM  = 0.5
TASK_WEIGHT_BD    = 0.5

# Keep a permanent checkpoint every N epochs (on top of best.pt / last.pt).
# The evaluation framework sweeps these to build the neural-quality axis, so this
# must be > 0 for the downstream compliance analysis to have anything to chew on.
CKPT_EVERY      = _env_int("FP_CKPT_EVERY", 5)

AMP_INIT_SCALE  = _env_float("FP_AMP_INIT_SCALE", 1024.0)
USE_AMP         = True               # auto-disabled on CPU
GRAD_CLIP       = 1.0                # max grad norm; None to disable
LOG_EVERY       = 20                 # steps between train-log lines

# ─── inference ──────────────────────────────────────────────────────────────
INFER_INPUT_SIZE = INPUT_SIZE        # resize test image to this, then upsample mask back
SLIDE_STRIDE     = 384               # step between sliding-window tiles (75 % overlap at 512)
VECTORIZE_EPS    = 1.0               # Douglas-Peucker epsilon as % of contour arc length
VECTORIZE_MIN_AREA = 100             # discard polygons smaller than this many pixels

# ─── runtime ────────────────────────────────────────────────────────────────
DEVICE          = torch.device(os.environ.get("FP_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
PIN_MEMORY      = DEVICE.type == "cuda"
PERSISTENT_WORK = NUM_WORKERS > 0

# ─── normalisation (ImageNet stats — matches timm pretrained models) ───────
IMAGENET_MEAN   = (0.485, 0.456, 0.406)
IMAGENET_STD    = (0.229, 0.224, 0.225)


def setup_cudnn() -> None:
    """Call once at start of train/infer for the perf knobs we want."""
    if DEVICE.type == "cuda":
        torch.backends.cudnn.benchmark = True


def amp_enabled() -> bool:
    return USE_AMP and DEVICE.type == "cuda"
