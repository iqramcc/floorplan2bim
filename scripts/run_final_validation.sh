#!/usr/bin/env bash
# One sequential job: final validation run (all pathways), then the checkpoint sweep.
# Official validation only (dev plans excluded by the runner); the test split is never touched.
set -u
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=.venv/bin/python
CK=checkpoints/web3/hrnet_rtx3080_seed8964
echo "start $(date -u +%FT%TZ) git=$(git rev-parse HEAD)"
$PY -m src.eval.runner run --dataset val \
  --pathways raw full oracle ablate:wall ablate:room ablate:opening \
  --output outputs/val-evaluation/final-v2 --report-output results/val-final-v2
echo "main done rc=$? $(date -u +%FT%TZ)"
for e in 005 010 015 020 025 030 035 040 045 050 055 060 065 070 075 080; do
  $PY -m src.eval.runner run --dataset val --limit 100 --pathways raw full \
    --checkpoint $CK/epoch_$e.pt \
    --output outputs/val-evaluation/sweep/epoch_$e --report-output results/val-sweep/epoch_$e
  echo "sweep epoch_$e rc=$? $(date -u +%FT%TZ)"
done
echo "all done $(date -u +%FT%TZ)"
