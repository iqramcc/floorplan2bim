# HRNet training workflow

For the current RTX 3080 desktop workflow, use [RTX3080.md](RTX3080.md).
The older AGX-specific instructions remain in [JETSON.md](JETSON.md).
For actual CPU/CUDA/web/browser test evidence, see [TEST_RESULTS.md](TEST_RESULTS.md).

Run all commands from the repository root. The active implementation is `src/`;
`submission/src/` is an archived competition snapshot. Do not train from it.

## Environment

Local x86 environment: `.venv/bin/python`, Python 3.14, torch 2.9.1+cu128. CUDA was
not available to the audit session. `requirements.txt` records the local stack;
it is not a Jetson environment specification.

On Jetson, first identify JetPack, Python, CUDA, and architecture. Install a matched
NVIDIA PyTorch build and torchvision using the [Jetson installation guide](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/index.html)
and [compatibility matrix](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform-release-notes/pytorch-jetson-rel.html).
Then install extras into that environment:

```bash
python -m pip install -r requirements-training.txt
python -m pip freeze > jetson-environment.txt
make doctor PYTHON=python
python -m src.doctor --require-cuda
```

The extras' version ranges are a starting point, not a verified Jetson lockfile.
Do not install the x86 lock on top of a working NVIDIA torch build. Archive the
resolved environment with each experiment. Optional IFC tests require
`requirements-research.txt`. No SSH connection or Jetson setup was supplied here.

## Data and preparation

Use the [official CubiCasa5K release](https://zenodo.org/records/2613548), extracted
so `data/cubicasa5k/train.txt` and category folders exist. Point another disk at it
with `FP_CUBICASA_ROOT`. Do not re-split. `doctor` requires 4200/400/400 unique,
disjoint samples with both image and SVG present. It checks partition consistency;
the recorded split hashes identify the exact lists, rather than independently
certifying that arbitrary lists are the official release.

```bash
export FP_CUBICASA_ROOT=/path/to/cubicasa5k
export FP_CACHE_DIR=/path/to/cache/coarse11-v2
make audit PYTHON=python
make cache PYTHON=python
make weights PYTHON=python
make preview PYTHON=python
make shapes PYTHON=python
make overfit PYTHON=python
```

Inspect previews of multiple training plans (different sizes, categories, angles):
`python -m src.sanity_checks --check svg --fp-id high_quality_architectural__6044`.
IDs appear in cache manifests. The preview uses the same padded canvas as caching.
The overfit gate uses the production loss and requires at least 20% reduction
between early and late loss windows. Inspect individual head losses too. Passing
this check does not establish generalization or native-resolution geometry quality.

Cache builds audit vocabulary, refuse incomplete official partitions, and embed
hashes of the mapping, rasterizer, builder, and split lists. Training verifies the
manifest and each LMDB contract/count. After changing preprocessing, rebuild with:
`python -m src.build_lmdb --dataset cubicasa5k --force`.
`--force` replaces caches, so use a distinct cache directory for taxonomy ablations.
Image/SVG contents are not individually hashed; preserve the downloaded archive and
its official checksum for stronger source-data provenance.

## Training and resume

```bash
export FP_BATCH_SIZE=4
export FP_NUM_WORKERS=2
export FP_INPUT_SIZE=512
export FP_EPOCHS=80
export FP_SEED=8964
make train PYTHON=python RUN=checkpoints/hrnet_seed8964
# After an interruption, with the identical environment/settings/source/cache:
make resume PYTHON=python RUN=checkpoints/hrnet_seed8964
```

Batch 4 is a conservative starting point, not a measured Orin optimum. Benchmark
actual step time, memory, and temperature; then choose and freeze the batch size
for the main experiment. Epoch 80 is a baseline budget, not proof of convergence.
Use validation curves to choose a budget before test evaluation. Repeat final
comparisons with at least three independent seeds when feasible.

`make train` requires CUDA and a verified cache; Python entry points also permit
explicit CPU smoke tests. `FP_DEVICE=cpu` forces CPU. Fresh training refuses a
nonempty run directory. `--resume` requires `last.pt` and matching recipe, package,
source, and cache metadata. It does not silently start over or extend a schedule.
Checkpoint writes are atomic. `last.pt` includes optimizer, scheduler, AMP scaler,
history and RNG state. Worker processes restart each epoch so seed progression can
be restored. CUDA kernels are not forced deterministic: do not promise bitwise
identity across hardware. Resume comparisons were tested on CPU.

Each run writes `manifest.json`, `history.json`, `best.pt`, `last.pt`, and
`epoch_NNN.pt` every `FP_CKPT_EVERY` epochs (default 5). Manifest source hashes capture
uncommitted edits as well as a git SHA; a SHA alone would miss this working tree.
Keeper checkpoints carry the same manifest. Save a source snapshot too.

## Evaluation

```bash
make eval-val PYTHON=python CKPT=checkpoints/hrnet_seed8964/best.pt OUT=results/hrnet-val.json
# Only after model selection, repair tuning, and protocol are frozen:
make eval-test PYTHON=python CKPT=checkpoints/hrnet_seed8964/best.pt OUT=results/hrnet-test.json
```

This evaluator reports **pooled 11-class segmentation mIoU at training resolution**,
including background and excluding zero-union classes, with per-class values,
checkpoint hash, and sample count. It refuses output overwrite and incompatible
checkpoint taxonomy/architecture. It is not the planned native-resolution,
per-sample, bootstrap-CI or IFC evaluation framework. No paper result exists yet.

## Tests and known limits

`make test PYTHON=python` checks label splitting, lossless rotation, fail-closed
vocabulary audit, cache mismatch rejection, exact CPU epoch-boundary resume with a
tiny test model, whole-image vector output, and synthetic IFC2X3 schema/EXPRESS validity. Real HRNet was also
smoke-tested separately on CPU at 64px; repeat the full 512px gates on Jetson.

Do not use `src.infer --pipeline` for the paper: it selects a sliding-window path
that differs from whole-image training. The standard inference CLI expects a flat
PNG directory, whereas evaluation above consumes official cached splits. The
planned native-coordinate evaluator must explicitly reverse padding and resizing.
Full-corpus caches and an 80-epoch model were not produced in this session.

`make smoke PYTHON=python` runs a real HRNet CPU epoch, checkpoint save/load, resume
load and validation CLI on two train/two val images at 64px in temporary storage.
It needs local data and ImageNet weights; it never creates reportable results.
