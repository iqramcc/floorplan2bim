# Active segmentation implementation

Run modules from the repository root. See [training commands](../docs/TRAINING.md),
[repository map](../docs/REPOSITORY_AUDIT.md), and [taxonomy](../docs/TAXONOMY.md).

`model.py` combines timm HRNet-W32 feature levels 1–4 with a two-task decoder and
boundary-guided directional context. `train.py` uses focal + Lovasz losses, fixed
0.5/0.5 task weights, AdamW and a cosine schedule. The official CubiCasa5K partitions
feed padded PNG/mask LMDBs. Checkpoints and cache contracts are versioned.

Full forward/backward/optimizer execution has been smoke-tested on CPU at 64px.
The full 512px Jetson preflight and research training run remain outstanding.
[Historical implementation notes](../docs/LEGACY_SEGMENTATION.md) are archived.
