# floorplan2bim

Code and per-plan results for the paper

> M. Pradeep, M. Ikram CC, Nizamuddin, M. Aseel. **Beyond mIoU: A Hybrid Neural–Symbolic Pipeline and Geometric Evaluation for Floor Plan to BIM Reconstruction.** IRIS 27 (International Research Conference on Computer Vision), IIT Madras.

A segmentation network (DeepFloorplan-style, HRNet-W32 encoder) labels each pixel of a floor plan with a room type or wall/door/window. The predictions are vectorised, cleaned by hand-set geometric rules (walls, openings, rooms), and exported to IFC2X3. The evaluation scores the raw network output and the cleaned output against the CubiCasa5K vector annotations, and checks the exported IFC files.

This repository was exported from our private development repository at its `freeze-v1` tag. The code that produced the paper's test results is the first commit here, also tagged `freeze-v1`. Later commits add only results, documentation and this README.

## Layout

| Path | Contents |
|---|---|
| `src/` | network, training, vectorisation, symbolic stages, scene model; `src/eval/` is the evaluation (see `src/eval/README.md`) |
| `cleanup.py`, `ifc.py` | symbolic cleanup entry point and IFC2X3 exporter |
| `web2/` | scene validation used by the evaluation, plus a small web editor |
| `web3/` | training dashboard |
| `mapping.json`, `docs/TAXONOMY.md` | coarse label grouping of the CubiCasa5K room labels |
| `docs/THRESHOLDS.md`, `src/thresholds.py` | registered hand-set thresholds |
| `specs/` | IDS file used for IFC validation |
| `docs/development_plans.json` | the ten validation plans used to set thresholds (excluded from all held-out results) |
| `results/` | per-plan CSVs and summaries: held-out validation (`val-final-v3`), official test (`test-freeze-v1`), second model (`val-dlv3-final`), checkpoint sweep (`val-sweep`) |
| `outputs/threshold_sweep/final-v3/` | threshold-sensitivity summary |
| `checkpoints/web3/hrnet_rtx3080_seed8964/` | training history and configuration of the reference model (weights not included) |

## Setup

Python 3.12 or newer.

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128   # or /whl/cpu
pip install -r requirements.txt
pip install ifctester==0.8.5 pytest fastapi python-multipart
```

## Data: CubiCasa5K

The dataset is not included. Download it from Zenodo (https://doi.org/10.5281/zenodo.2613548) into `data/cubicasa5k`:

```bash
python -m scripts.download_cubicasa --root data/cubicasa5k
```

CubiCasa5K is by Kalervo et al. (SCIA 2019) and is licensed under CC BY-NC-SA 4.0. Please cite their paper and follow the licence. We use the official train/val/test split lists unchanged.

The evaluation runner reads the development-plan list from `outputs/geometry_validation/manifest.json`, which is not tracked. Create it from the tracked copy:

```bash
mkdir -p outputs/geometry_validation
python -c "import json; d=json.load(open('docs/development_plans.json')); json.dump({'ids': d['ids']}, open('outputs/geometry_validation/manifest.json','w'), indent=1)"
```

## Training

Model weights are not distributed. To train the reference model:

```bash
make cache PYTHON=python          # builds the LMDB cache from data/cubicasa5k
make train PYTHON=python RUN=checkpoints/web3/hrnet_rtx3080_seed8964
```

The exact training configuration of the paper's model (seed 8964, 80 epochs) is recorded in `checkpoints/web3/hrnet_rtx3080_seed8964/manifest.json`; `history.json` holds the per-epoch validation mIoU.

## Evaluation

Held-out validation, all pathways (raw, full, three ablations, oracle reference):

```bash
python -m src.eval.runner run --dataset val \
  --pathways raw full oracle ablate:wall ablate:room ablate:opening \
  --checkpoint checkpoints/web3/hrnet_rtx3080_seed8964/best.pt \
  --output outputs/val-evaluation/final --report-output results/val-final
```

`scripts/run_final_validation.sh` also runs the checkpoint sweep. The official test split is gated: the runner refuses it unless `FP_TEST_GATE=freeze-v1` is set and the checked-out commit is the `freeze-v1` tag with no edits to the frozen paths. The paper's test run was made once, at that tag.

## Tests

```bash
python -m pytest -q tests
```

Three tests (`test_opening_ablation.py`, `test_wall_hairline.py`, `test_wall_slivers.py`) need fixture files built from CubiCasa5K plans (`tests/data/*.json`); they are not distributed with the dataset-derived material and fail without them. All other tests run without the dataset.

## Notes on the saved results

- Absolute local paths in the run summaries were shortened to repository-relative paths; nothing else was changed.
- Summaries record the git commit of the development repository that produced them (`ac284e0` for the final validation run, the `freeze-v1` commit `cab1d85` for the runs after the freeze).

## Licence

Code: please contact the authors until a licence file is added. Data and anything derived from it: CC BY-NC-SA 4.0, as for CubiCasa5K.
