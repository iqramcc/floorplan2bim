#!/usr/bin/env bash
# Desktop profile: the shared pipeline benchmarks before starting full training.
set -euo pipefail
REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export FP_DEVICE=cuda
export FP_INPUT_SIZE=512
export FP_NUM_WORKERS=2
export FP_BATCH_SIZE=4
export FP_AMP_INIT_SCALE=1024
exec bash "$REPO_DIR/scripts/train_dashboard.sh" --run hrnet_rtx3080_seed8964 --batch-size 4 --workers 2 "$@"
