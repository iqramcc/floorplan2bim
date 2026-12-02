#!/usr/bin/env bash
# Gap G10: controlled second segmentation model (DeepLabV3+, ResNet-50) on the SAME
# recipe as scripts/train_rtx3080.sh (HRNet): official CubiCasa5K split, coarse11-v2 LMDBs,
# 512px, batch 4, 2 workers, 80 epochs, seed 8964, AdamW 1e-4 cosine, focal+lovasz, AMP.
# Only FP_MODEL (and the run name) differ. Resume: add --resume (same env is restored).
set -euo pipefail
REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
export FP_MODEL=deeplabv3plus
export FP_DEVICE=cuda
export FP_INPUT_SIZE=512
export FP_NUM_WORKERS=2
export FP_BATCH_SIZE=4
export FP_AMP_INIT_SCALE=1024
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1   # trainer stdout is piped by train_pipeline; without this step logs are block-buffered
exec "${PYTHON:-$REPO_DIR/.venv/bin/python}" -m scripts.train_pipeline \
  --run checkpoints/web3/deeplabv3plus_seed8964 --batch-size 4 --workers 2 --epochs 80 --seed 8964 "$@"
