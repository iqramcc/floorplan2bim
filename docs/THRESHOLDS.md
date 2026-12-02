# Hand-set geometric thresholds

Every tolerance that decides what the cleanup stages keep, snap or reject. They are declared
in the stage modules with `NAME = thresholds.value('module.NAME', default, role)`
(`src/thresholds.py`); with nothing set `value` returns the default object itself, so production
behaviour is unchanged (identity-checked, see below). They are heuristics chosen on ten
development plans plus inspection, not calibrated; `scripts/threshold_sweep.py` measures how
sensitive validation metrics are to each.

## Overriding

```bash
FP_THRESHOLDS='{"room_partition.FILL_T": 1.25, "wall_graph_fit.EDGE_TOL_FRAC": 0.75}'   # name -> scale
FP_THRESHOLD_SCALE_ROOM_PARTITION_FILL_T=1.25      # one variable per threshold (name upper-cased, '.' -> '_')
```

The value is `default * scale` (integers are rounded; entries with a cap are clipped, e.g. a
coverage share never exceeds 1). The JSON form wins if both name one threshold. Module constants
are read at import, so set the variable before the first import (a fresh process per
configuration). `src.thresholds.validate_environment()` rejects unknown names after
`load_all()`; `scripts/threshold_sweep.py` does that for you. `python scripts/threshold_sweep.py
--list` prints the registry, `--markdown` regenerates the table below.

## Sensitivity sweep

```bash
.venv/bin/python scripts/threshold_sweep.py --run subset-78 --limit 3 \
    --names room_partition.FILL_T wall_graph_fit.EDGE_TOL_FRAC --scales 0.5 1 1.5   # smoke test, 3 plans
.venv/bin/python scripts/threshold_sweep.py --run subset-78                         # full: every threshold x 0.5/0.75/1.25/1.5 (+1x baseline)
```

Frozen inputs: `outputs/val-evaluation/<run>/samples/*/full/input_features.json` (the raw
vectorised prediction that `src.eval.pathways.apply` saved) and `gt_features.json`. Only plans
with usable GT, cohort `held_out_validation`, official **validation** ids (checked against
`val.txt`/`test.txt`; a test id aborts) and not among the ten development plans
(`outputs/geometry_validation/manifest.json`). One fresh process per configuration; each plan is
cleaned, turned into a scene and scored by `src.eval.runner.evaluate_saved`. Reported means:
room-count absolute error (`tier3.room_count_absolute_error`), room precision at IoU 0.5
(`tier2.rooms.precision_iou50`) and sampled wall-skeleton symmetric Chamfer
(`tier2.wall_skeleton_diagnostic.symmetric_centerline_chamfer_px`), plus the delta from the
unmodified baseline. Output: `outputs/threshold_sweep/<run>/summary.{json,csv}`. The 1.0x baseline
reproduces the numbers in the saved `result.json` files exactly (checked on three plans).
These are diagnostics on a checkpoint selected on validation, not accuracy claims.

## Registered thresholds

| Name | Default | Location | Role | Scaled value capped at |
|---|---|---|---|---|
| `cleanup.MIN_AREA_DOOR` | 80 | `cleanup.py:38` | smallest door component kept (px^2) |  |
| `cleanup.MIN_AREA_WALL` | 60 | `cleanup.py:37` | smallest wall component kept (px^2) |  |
| `cleanup.MIN_AREA_WINDOW` | 80 | `cleanup.py:39` | smallest window component kept (px^2) |  |
| `cleanup.WALL_CORNER_REACH` | 1.6 | `cleanup.py:50` | x wall thickness: search distance for extending a wall end to a perpendicular wall |  |
| `cleanup.WALL_GRID_SNAP_TOL` | 0.75 | `cleanup.py:43` | px: a supported wall run may be snapped to the global wall grid only within this envelope |  |
| `opening_constraints.CROSS_SIZE_FRAC` | 0.12 | `src/opening_constraints.py:27` | x min(image side): a prediction wider across than max(6 t, this) is a room-sized blob, not an opening |  |
| `opening_constraints.GAP_ENDPOINT_FRAC` | 0.55 | `src/opening_constraints.py:31` | x predicted span: how far the predicted ends may sit from the flank-bounded gap ends |  |
| `opening_constraints.GAP_MAX_FRAC` | 0.4 | `src/opening_constraints.py:29` | x max(image side): longest wall gap that a flank pair may bound as one opening |  |
| `opening_constraints.HOST_COVERAGE` | 0.65 | `src/opening_constraints.py:33` | share of the predicted span a single host wall must cover to host it alone | 1.0 |
| `opening_constraints.JAMB_REACH_FRAC` | 0.12 | `src/opening_constraints.py:15` | x opening length: how far a jamb face may sit from the predicted opening end |  |
| `opening_constraints.MAX_THICKNESS_FRAC` | 0.08 | `src/opening_constraints.py:25` | x min(image side): thickest opening that may be regularised |  |
| `opening_constraints.SOURCE_BOUNDARY_PX` | 2.25 | `src/opening_constraints.py:21` | model px: Hausdorff bound between a regularised rectangle and the prediction |  |
| `opening_constraints.SOURCE_COVERAGE` | 0.88 | `src/opening_constraints.py:17` | share of the predicted opening that a regularised rectangle must cover | 1.0 |
| `opening_constraints.SOURCE_IOU` | 0.8 | `src/opening_constraints.py:19` | IoU between a regularised rectangle and the predicted opening | 1.0 |
| `opening_constraints.SOURCE_SOLIDITY` | 0.55 | `src/opening_constraints.py:23` | area / minimum-rotated-rectangle area a prediction needs to be regularised to a rectangle | 1.0 |
| `room_partition.BLOB_CONTACT` | 0.3 | `src/room_partition.py:53` | ... and with less wall contact (share of perimeter) than this |  |
| `room_partition.BLOB_FRACTION` | 0.18 | `src/room_partition.py:49` | share of the cell evidence: an irregular blob is smaller than this ... |  |
| `room_partition.BLOB_SOLIDITY` | 0.8 | `src/room_partition.py:51` | ... less convex than this ... | 1.0 |
| `room_partition.CLOSE_GAP` | 0.6 | `src/room_partition.py:43` | x t: wall gaps up to 2x this are bridged when forming cells |  |
| `room_partition.FILL_T` | 2.0 | `src/room_partition.py:59` | x t: unlabelled space farther than this from a piece stays empty |  |
| `room_partition.FREE_EPS_MODEL_PX` | 1.5 | `src/room_partition.py:69` | model px: lower bound of that Douglas-Peucker distance (mask is a 512 px grid upscaled by nearest) |  |
| `room_partition.FREE_EPS_T` | 0.5 | `src/room_partition.py:67` | x t: Douglas-Peucker distance for outline facing no wall and no other room |  |
| `room_partition.FREE_MAX` | 0.3 | `src/room_partition.py:61` | a gap is filled only if its free (unbounded) edge share is below this |  |
| `room_partition.HOLE_T2` | 6.25 | `src/room_partition.py:74` | t^2: cell islands (columns) smaller than this are filled |  |
| `room_partition.INTERFACE_AREA` | 0.05 | `src/room_partition.py:65` | share: interface simplification backs off if a room area would move more than this |  |
| `room_partition.INTERFACE_T` | 1.5 | `src/room_partition.py:63` | x t: Visvalingam tolerance for edges shared by two rooms |  |
| `room_partition.ISLAND_CONTACT` | 0.08 | `src/room_partition.py:57` | wall-contact share of perimeter below which a region has ~no wall contact |  |
| `room_partition.ISLAND_FRACTION` | 0.35 | `src/room_partition.py:55` | share of the cell evidence: a region with ~no wall contact is an island if smaller than this |  |
| `room_partition.MIN_CELL_T2` | 4.0 | `src/room_partition.py:72` | t^2: cells smaller than this are cavities between wall pieces |  |
| `room_partition.THIN_R` | 1.0 | `src/room_partition.py:45` | x t: a room piece must hold a disc of this radius, else it is weak |  |
| `room_partition.TINY_T2` | 9.0 | `src/room_partition.py:47` | t^2: room pieces smaller than this are weak |  |
| `wall_graph_fit.AXIS_SNAP_DEG` | 3.0 | `src/wall_graph_fit.py:42` | deg: runs this close to 0/90 are made exactly axis-aligned |  |
| `wall_graph_fit.EDGE_TOL_FRAC` | 0.5 | `src/wall_graph_fit.py:38` | x local thickness: how far a fitted run edge may move from the source edge (clamped 1-4 px) |  |
| `wall_graph_fit.HOLE_FILL_T2` | 3.0 | `src/wall_graph_fit.py:40` | t^2: closed holes smaller than this are mask artefacts and filled |  |
| `wall_graph_fit.MIN_RUN_T` | 1.5 | `src/wall_graph_fit.py:44` | x thickness: shorter runs are not fitted |  |
| `wall_graph_fit.RDP_EPS_T` | 0.3 | `src/wall_graph_fit.py:50` | x local thickness: Douglas-Peucker epsilon that splits a skeleton branch into straight pieces (min 1.5 px) |  |
| `wall_graph_fit.RUN_INSIDE_MIN` | 0.75 | `src/wall_graph_fit.py:46` | share of a fitted run rectangle that must lie inside the source wall | 1.0 |
| `wall_graph_fit.RUN_OUTSIDE_MAX` | 0.03 | `src/wall_graph_fit.py:48` | share of a fitted run rectangle allowed beyond the edge-tolerance zone |  |
| `wall_runs.FALLBACK_EDGE_TOL_FRAC` | 0.2 | `src/wall_runs.py:15` | x thickness: edge tolerance of the fallback run fitter (used only when the graph fit abstains) |  |
| `wall_runs.SUPPORTED_SNAP_COVERAGE` | 0.85 | `src/wall_runs.py:13` | share of the fitted run that a proposed alignment must still cover | 1.0 |
| `wall_runs.SUPPORTED_SNAP_TOL` | 0.75 | `src/wall_runs.py:11` | px: a proposed local wall alignment must stay inside this buffer of the fitted run |  |
| `wall_slivers.MAX_AREA` | 1.0 | `src/wall_slivers.py:33` | px^2: only polygons below this area are removed as slivers (bounds what a removal can move) |  |
| `wall_slivers.MIN_WIDTH` | 0.01 | `src/wall_slivers.py:30` | px: a wall polygon whose minimum rotated rectangle is narrower is float residue, not a wall (same value as the compliance payload check) |  |

## Not parametrised (and why)

- **Numerical epsilons**: `geometry_constraints._EPS` (1e-7), `host_support.PIXEL_CONTACT_TOLERANCE` (1e-5),
  `wall_graph_fit.HAIRLINE_*` (1e-6 px / 1e-2 px^2), the 1/64 px output grid. (The two `wall_slivers.*` limits are registered because the sweep may scale them, but they too are float-noise bounds: real walls are >= ~1 px wide and hundreds of px^2.) They are not modelling choices.
- **Graph-fit internals** (`src/wall_graph_fit.py`): collinear-merge angles (4 deg at a junction, 10 deg at a
  bend), junction/spur contraction lengths (1.5 t, 2 t), width-consistency gates (`max(1.5, .35 t)`, 90% of
  sections within `max(1, .3 t)`), transverse sampling `STEP` (.5 px), `_line_hit` minimum angle (8 deg).
- **Fallback fitter** (`src/wall_runs.py`, used only when the graph fit abstains) apart from the three registered
  values: inline fills/ratios (.88, .85, .65, .2, ...).
- **Legacy room regulariser** constants in `cleanup.py` (`_GRID_*`, `_ROOM_*`, `_MIN_EDGE_LEN`, `_COLLINEAR_EPS`,
  `_RECTILINEAR_TOL_DEG`, `_ROOM_SIMPLIFY_EPS_FRAC`, `_WINDOW/DOOR_WALL_MAX_DIST`, `_WALL_*_TOLERANCE_DEG`) and the
  `_split_wall_polygon` limits: used only by `FP_ROOM_FIT=baseline`, or dead.
- **Evaluation-side** thresholds (`tier2_walls.PARAMS`, IoU/centre gates in `tier2_openings`) belong to the
  metrics, not the pipeline, and are owned by `src/eval`.
- **Vectorisation** areas (`src/infer.py`, `scripts`/`pathways.vectorize`) precede cleanup and are frozen in the
  sweep inputs.

## Identity gate

`scripts/snapshot_cleanup.py` hashes `cleanup.clean_features` (final features and every audited stage) for all saved
inputs under `outputs/` (full, oracle, ablate pathways; 1,518 inputs) and compares two snapshots. The registry
(defaults) and the `FP_OPENING_FIT` switch were introduced with 1,518/1,518 identical final hashes. The only
intentional change since is the wall hairline repair (`docs/GEOMETRY_CONTRACT.md`, v10): 45 inputs differ, exactly
the 45 saved payloads that failed export with `Invalid wall host geometry`. `tests/test_thresholds.py` pins every
default.
