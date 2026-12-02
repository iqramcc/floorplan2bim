"""FastAPI backend — FloorplanNet inference via checkpoints/best.pt.

Endpoints:
    POST /predict     upload PNG → 11-class mask heatmap + vectorized polygons
    POST /export-ifc  canonical JSON → IFC2X3 file (also cached for /latest.ifc)
    GET  /latest.ifc  most recently generated IFC (used by the viewer)
    GET  /viewer      IFC viewer page
    GET  /status      checkpoint load status
    GET  /            serve frontend
"""
from __future__ import annotations

import base64
import io
import json
import os
import sys
import tempfile
import threading
import warnings
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from fastapi import Body, FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.config import DEVICE, CKPT_DIR, setup_cudnn, INDEX_TO_LABEL
from src import config as cfg
from src.model import FloorplanNet, check_arch_settings, build_model, fuse_logits
from src.infer import _sliding_window_logits, _preprocess, vectorize_mask, INFER_INPUT_SIZE, SLIDE_STRIDE
from cleanup import clean_features
from src.scene_model import build_scene, feature_entity_id

# IFC pipeline lives at the repo root
try:
    from ifc import BIMPipeline
    _IFC_IMPORT_ERROR: str | None = None
    print("[IFC] BIMPipeline imported OK — /export-ifc is live.")
except Exception as _exc:  # ifcopenshell / shapely missing
    BIMPipeline = None  # type: ignore[assignment]
    _IFC_IMPORT_ERROR = f"{type(_exc).__name__}: {_exc}"
    print(f"[IFC] BIMPipeline import FAILED: {_IFC_IMPORT_ERROR}")
    print("[IFC] /export-ifc will return 503. Install with:  "
          "pip install ifcopenshell shapely")

# ──────────────────────────────────────────────────────────────────────────────
# Class → RGBA for heatmap (background is transparent)
# ──────────────────────────────────────────────────────────────────────────────
_CLASS_RGBA: dict[int, tuple[int, int, int, int]] = {
    0:  (200, 200, 200,   0),   # Background  — transparent (hidden)
    1:  (141, 211, 199, 210),   # LivingRoom
    2:  (179, 222, 105, 210),   # Bedroom
    3:  (253, 180,  98, 210),   # Kitchen
    4:  (252, 205, 229, 210),   # Bath
    5:  (128, 177, 211, 210),   # Entry
    6:  (144, 238, 144, 210),   # Balcony
    7:  (192,  57,  43, 240),   # Wall
    8:  (200, 118,  74, 230),   # Door
    9:  (160, 212, 232, 230),   # Window
    10: (169, 169, 169, 180),   # Undefined
}

# Class → hex for polygon fill/stroke
_CLASS_HEX: dict[int, str] = {
    0:  "#c8c8c8",
    1:  "#8dd3c7",
    2:  "#b3de69",
    3:  "#fdb462",
    4:  "#fccde5",
    5:  "#80b1d3",
    6:  "#90EE90",
    7:  "#C0392B",
    8:  "#c8764a",
    9:  "#a0d4e8",
    10: "#A9A9A9",
}

# Which classes render as "elements" (walls/doors/windows) vs "rooms"
_ELEMENT_CLASSES = {7, 8, 9}
_ROOM_CLASSES    = {1, 2, 3, 4, 5, 6, 10}
_SKIP_CLASSES    = {0}   # background — too large and featureless

FRONTEND_DIR = Path(__file__).parent / "frontend"
CKPT_PATH = Path(os.environ.get("FP_CHECKPOINT", CKPT_DIR / "best.pt")).expanduser().resolve()
_MODEL_INPUT_SIZE = INFER_INPUT_SIZE
_MODEL_ERROR = "Model has not loaded"
_MODEL_EPOCH = None
_INFERENCE_LOCK = threading.Lock()
_MAX_IMAGE_PIXELS = 16_000_000
_MAX_UPLOAD_BYTES = 25 * 1024**2

model: FloorplanNet | None = None


def _load_model() -> None:
    global model, _MODEL_ERROR, _MODEL_INPUT_SIZE, _MODEL_EPOCH
    model = None
    try:
        if not CKPT_PATH.is_file():
            raise FileNotFoundError(f"No trained checkpoint at {CKPT_PATH}. Set FP_CKPT_DIR or pass --checkpoint.")
        setup_cudnn()
        state = torch.load(CKPT_PATH, map_location="cpu", weights_only=True)
        manifest = state.get("manifest", {})
        contract = manifest.get("data_contract", {})
        if contract.get("taxonomy") != cfg.TAXONOMY_VERSION or contract.get("labels") != {str(k):v for k,v in INDEX_TO_LABEL.items()}:
            raise ValueError("Checkpoint taxonomy missing or incompatible; use a checkpoint from the current trainer.")
        arch = check_arch_settings(manifest)      # hrnet (default / pre-G10 manifests) or deeplabv3plus
        _MODEL_INPUT_SIZE = int(manifest["settings"]["INPUT_SIZE"])
        m = (FloorplanNet(pretrained=False) if arch == "hrnet" else build_model(arch, pretrained=False)).to(DEVICE)
        m.load_state_dict(state["model"])
        model = m.eval()
        _MODEL_EPOCH = state.get("epoch")
        _MODEL_ERROR = None
        print(f"Model ready: {CKPT_PATH}, epoch={_MODEL_EPOCH}, input={_MODEL_INPUT_SIZE}, device={DEVICE}")
    except Exception as exc:
        _MODEL_ERROR = str(exc)
        print(f"Model unavailable: {_MODEL_ERROR}")


@asynccontextmanager
async def lifespan(app):
    _load_model()
    yield


app = FastAPI(title="FloorplanNet Segmentation", lifespan=lifespan)


# ──────────────────────────────────────────────────────────────────────────────
# helpers
# ──────────────────────────────────────────────────────────────────────────────

def _build_heatmap(mask: np.ndarray) -> str:
    """[H, W] uint8 class mask → base64 RGBA PNG."""
    H, W = mask.shape
    rgba = np.zeros((H, W, 4), dtype=np.uint8)
    for cls_id, color in _CLASS_RGBA.items():
        m = mask == cls_id
        if m.any():
            rgba[m] = color
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG", optimize=False)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _features_to_entries(features: list[dict], scene: dict | None = None) -> tuple[list[dict], list[dict]]:
    """Split vectorized GeoJSON features into elements / rooms for the frontend."""
    elements: list[dict] = []
    rooms:    list[dict] = []

    from src.polygon_parts import solid_parts
    entities = {e["id"]: e for group in ("rooms", "walls", "doors", "windows")
                for e in (scene or {}).get(group, [])}
    solid_features = []
    for feat in features:
        if feat["class_id"] in _SKIP_CLASSES:
            continue
        for part in solid_parts(feat["geometry"]):
            solid_features.append({**feat, "scene_id": feature_entity_id(feat), "area_px": float(part.area),
                "geometry": {"type": "Polygon", "coordinates": [list(map(list, part.exterior.coords))]}})

    for idx, feat in enumerate(solid_features):
        cls = feat["class_id"]
        if cls in _SKIP_CLASSES:
            continue

        coords = feat["geometry"]["coordinates"][0]
        # GeoJSON closes the ring (first == last); strip closing point for fabric.js
        if len(coords) > 1 and coords[0] == coords[-1]:
            coords = coords[:-1]

        if cls == 7:
            poly_type = "wall"
        elif cls == 8:
            poly_type = "door"
        elif cls == 9:
            poly_type = "window"
        else:
            poly_type = "room"

        entity = entities.get(feat["scene_id"], {})
        entry = {
            "scene_id": feat["scene_id"],
            "semantic_class_id": cls,
            "source_semantic_class_id": cls,
            "host_wall_ids": entity.get("host_wall_ids", []),
            "support_status": entity.get("support_status"),
            "boundary_kind": entity.get("boundary_kind"),
            "id":       idx,
            "vertices": coords,          # [[x, y], ...] in native image pixels
            "type":     poly_type,
            "class":    cls,
            "label":    feat["class_label"],
            "color":    _CLASS_HEX.get(cls, "#888888"),
            "area_px":  feat["area_px"],
            "repair_status": feat.get("repair_status"),
            **{key: feat[key] for key in ('opening_host','host_geometry','constraint_issues',
                'review_required','needs_review','source_id','wall_run_id','repair_reason',
                'shape_fit_status','shape_fit_reason') if key in feat},
        }

        if entity.get("needs_review"):
            entry["needs_review"] = True
        entry["constraint_issues"] = sorted(set(entry.get("constraint_issues", []) + entity.get("validation_issues", [])))
        if cls in _ELEMENT_CLASSES:
            elements.append(entry)
        else:
            rooms.append(entry)

    return elements, rooms


# ──────────────────────────────────────────────────────────────────────────────
# routes
# ──────────────────────────────────────────────────────────────────────────────

@app.post("/predict")
def predict(
    image: UploadFile = File(...),
    sliding: bool = Form(False),
    stride: int = Form(SLIDE_STRIDE, gt=0),
    min_area: int = Form(100, ge=0),
    repair: bool = Form(False),
):
    if model is None:
        return JSONResponse({"error": _MODEL_ERROR}, status_code=503)
    if sliding and stride > _MODEL_INPUT_SIZE:
        return JSONResponse({"error": "Tile stride must not exceed checkpoint input size"}, status_code=422)
    raw = image.file.read(_MAX_UPLOAD_BYTES + 1)
    if len(raw) > _MAX_UPLOAD_BYTES:
        return JSONResponse({"error": "Image exceeds 25 MiB upload limit"}, status_code=413)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            source = Image.open(io.BytesIO(raw))
            W,H = source.size
            if W*H > _MAX_IMAGE_PIXELS:
                return JSONResponse({"error": "Image exceeds 16 megapixels; resize it before upload"}, status_code=413)
            pil = source.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning):
        return JSONResponse({"error": "Upload a valid PNG/JPEG image"}, status_code=400)
    import torch.nn.functional as F
    # Synchronous route runs off the event loop; serialize GPU work to bound memory.
    try:
        with _INFERENCE_LOCK, torch.inference_mode():
            if sliding:
                bd, room = _sliding_window_logits(model, pil, window=_MODEL_INPUT_SIZE, stride=stride)
                fused = fuse_logits(bd, room)  # accumulate/fuse native tiles on CPU
            else:
                bd, room = model(_preprocess(pil, input_size=_MODEL_INPUT_SIZE))
                # Match training/evaluation fusion; avoid allocating 12 native-res logit planes on GPU.
                fused = fuse_logits(bd, room)
                fused = F.interpolate(fused[:,None].float(), size=(H,W), mode="nearest")[:,0]
            mask = fused[0].to(torch.uint8).cpu().numpy()
        # Keep thin structural predictions at the checkpoint's sampling scale.
        # Room filtering remains controlled by the requested min_area.
        pixel_area = 1. if sliding else W*H / float(_MODEL_INPUT_SIZE**2)
        opening_min_area = min(min_area, max(4., 12.*pixel_area))
        wall_min_area = min(min_area, max(4., 16.*pixel_area))
        features = vectorize_mask(mask, min_area=min_area,
                                  min_area_by_class={7: wall_min_area, 8: opening_min_area, 9: opening_min_area})
        before = len(features)
        if repair:
            features = clean_features(features, image_size=(W,H))
        scene = build_scene(features, (W,H))
        elements, rooms = _features_to_entries(features, scene)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return JSONResponse({"error": "GPU memory exhausted. Try whole-image mode or a smaller image."}, status_code=503)
    return {"elements": elements, "rooms": rooms, "scene": scene, "orig_size": [W,H],
            "heatmap_b64": _build_heatmap(mask),
            "inference": {"mode": "sliding" if sliding else "whole_image", "input_size": _MODEL_INPUT_SIZE,
                          "repair": repair, "opening_min_area_px": opening_min_area, "wall_min_area_px": wall_min_area, "pipeline_version": "geometry-v11",
                          "geometry": {
                              "shape_regularized_openings": sum(f.get("shape_fit_status") == "source_rectangle" for f in features),
                              "accepted_openings": sum(e["support_status"] == "accepted" for e in scene["doors"] + scene["windows"]),
                              "unresolved_openings": sum(e["support_status"] == "unresolved" for e in scene["doors"] + scene["windows"]),
                              "wall_runs": sum(f.get('repair_status') == 'straight' for f in features),
                              "irregular_walls": sum(f.get('repair_status') == 'retained_irregular' for f in features),
                              "aligned_openings": sum(str(f.get('repair_status', '')).startswith('aligned') for f in features),
                              "gap_fitted_openings": sum(f.get('repair_status') == 'aligned_gap' for f in features),
                              "review_features": sum(bool(f.get('needs_review') or f.get('review_required')) for f in features),
                              "constraint_issues": sorted({issue for f in features for issue in f.get('constraint_issues', [])}),
                              "unattached_openings": sum(f.get('repair_status') == 'unattached' for f in features)},
                          "features_before": before, "features_after": len(features)}}


def _dataset_plans(split: str) -> dict[str, Path]:
    """Expose only plan images named in the selected official split."""
    if split not in {"train", "val", "test"}:
        raise HTTPException(400, "Unknown dataset split")
    root = cfg.CUBICASA_ROOT.resolve()
    manifest = root / f"{split}.txt"
    if not manifest.is_file():
        raise HTTPException(503, "CubiCasa dataset not found. Configure FP_CUBICASA_ROOT.")
    plans = {}
    for line in manifest.read_text().splitlines():
        plan_id = line.strip().strip("/")
        parts = Path(plan_id).parts
        if len(parts) != 2 or parts[0] not in {"colorful", "high_quality", "high_quality_architectural"}:
            continue
        path = (root / plan_id / "F1_scaled.png").resolve()
        if path.is_relative_to(root) and path.is_file():
            plans[plan_id] = path
    return plans


@app.get("/dataset/images")
def dataset_images(split: str = "val"):
    plans = _dataset_plans(split)
    return {"split": split, "images": [{"id": key, "label": key} for key in plans]}


@app.get("/dataset/image")
def dataset_image(id: str, split: str = "val"):
    path = _dataset_plans(split).get(id)
    if path is None:
        raise HTTPException(404, "Plan image not found in this split")
    return FileResponse(path, media_type="image/png")


@app.get("/status")
def status():
    return {"model_loaded": model is not None, "checkpoint": str(CKPT_PATH),
            "exists": CKPT_PATH.exists(), "device": str(DEVICE), "input_size": _MODEL_INPUT_SIZE,
            "epoch": _MODEL_EPOCH, "model_error": _MODEL_ERROR, "pipeline_version": "geometry-v11",
            "ifc_ready": BIMPipeline is not None, "ifc_error": _IFC_IMPORT_ERROR}


# ──────────────────────────────────────────────────────────────────────────────
# IFC export + viewer
# ──────────────────────────────────────────────────────────────────────────────

# In-memory cache of the most recently generated IFC, served to the viewer.
_LATEST_IFC: bytes | None = None


def validate_payload(payload):
    """Validate editor geometry before calling the IFC generator."""
    import math
    from shapely.geometry import Polygon
    height = payload.get("image_height")
    if not isinstance(height,(int,float)) or not math.isfinite(height) or height <= 0:
        raise ValueError("image_height must be a positive finite number")
    clean = {"image_height": height}
    allowed = {"rooms": {"LivingRoom","Bedroom","Kitchen","Bath","Entry","Lobby","Balcony","Outdoor","Undefined"},
               "walls": {"Wall","External","Internal"}}
    for kind in ("rooms","walls","doors","windows"):
        entries = payload.get(kind, [])
        if not isinstance(entries,list) or len(entries)>10000:
            raise ValueError(f"{kind} must be an array with at most 10000 elements")
        clean[kind] = []
        for entry in entries:
            if not isinstance(entry,dict):
                raise ValueError(f"Invalid {kind} entry")
            if kind == 'windows':
                from src.opening_heights import window_levels
                window_levels(entry)
            pts = entry.get("polygon")
            if not isinstance(pts,list) or not 3 <= len(pts) <= 10000:
                raise ValueError(f"{kind} polygon requires 3–10000 vertices")
            if any(not isinstance(p,(list,tuple)) or len(p)!=2 or
                   any(not isinstance(v,(float,int)) or not math.isfinite(v) for v in p) for p in pts):
                raise ValueError("Polygon coordinates must be finite pairs")
            polygon = Polygon(pts)
            if not polygon.is_valid or polygon.area <= 0:
                raise ValueError("Polygon is self-intersecting or has zero area; edit its vertices first")
            if kind in allowed and entry.get("type") not in allowed[kind]:
                raise ValueError(f"Unsupported {kind} type: {entry.get('type')}")
            if 'host_geometry' in entry:
                from shapely.geometry import shape
                host = entry['host_geometry']
                if kind != 'walls' or not isinstance(host, dict) or host.get('type') not in {'Polygon','MultiPolygon'}:
                    raise ValueError('host_geometry must be a wall polygon or multipolygon')
                coordinates = host.get('coordinates', [])
                def coordinate_count(value):
                    if not isinstance(value, (list, tuple)) or not value:
                        raise ValueError('Invalid host coordinates')
                    if isinstance(value[0], (float,int)):
                        if len(value) != 2 or any(not isinstance(v,(float,int)) or not math.isfinite(v) for v in value):
                            raise ValueError('Host coordinates must be finite pairs')
                        return 1
                    return sum(coordinate_count(v) for v in value)
                if coordinate_count(coordinates) > 20000:
                    raise ValueError('Host geometry has too many vertices')
                host_polygon = shape(host)
                if not host_polygon.is_valid or host_polygon.is_empty or host_polygon.area <= 0:
                    raise ValueError('Invalid wall host geometry')
            if 'opening_host' in entry:
                host = entry['opening_host']
                if kind not in {'doors','windows'} or not isinstance(host,dict):
                    raise ValueError('Invalid opening host metadata')
                if 'fitted_to_gap' in host and not isinstance(host['fitted_to_gap'],bool):
                    raise ValueError('fitted_to_gap must be boolean')
                if 'thickness_px' in host and (not isinstance(host['thickness_px'],(int,float))
                        or not math.isfinite(host['thickness_px']) or host['thickness_px'] <= 0):
                    raise ValueError('Host thickness must be positive and finite')
            clean[kind].append(entry)
    if not sum(len(clean[k]) for k in ("rooms","walls","doors","windows")):
        raise ValueError("Payload has no rooms/walls/doors/windows")
    from src.editor_validation import revalidate_edited_openings
    return revalidate_edited_openings(clean)


@app.post("/export-ifc")
def export_ifc(payload: dict = Body(...)):
    """Take a canonical floorplan JSON and return an IFC2X3 file.

    Body is the JSON produced by the frontend Export button:
        { image_height, rooms[{type,polygon}], walls[{type,polygon}],
          doors[{polygon}], windows[{polygon}] }
    """
    global _LATEST_IFC

    if BIMPipeline is None:
        return JSONResponse(
            {"error": f"IFC pipeline unavailable: {_IFC_IMPORT_ERROR}. "
                      f"Install ifcopenshell + shapely on the server."},
            status_code=503,
        )

    try:
        payload = validate_payload(payload)
    except (TypeError, ValueError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    counts = {k: len(payload[k]) for k in ("rooms", "walls", "doors", "windows")}
    print(f"[IFC] /export-ifc payload counts={counts} image_height={payload.get('image_height')}")

    # Run the pipeline against a temp file pair, then read the bytes back.
    with tempfile.TemporaryDirectory(prefix="ifc_export_") as td:
        in_path  = os.path.join(td, "input.json")
        out_path = os.path.join(td, "output.ifc")
        try:
            with open(in_path, "w", encoding="utf-8") as f:
                json.dump(payload, f)
            BIMPipeline(scale=0.01, default_wall_height=3.0).run(in_path, out_path)
            if not os.path.exists(out_path):
                raise RuntimeError(
                    "Pipeline finished but no IFC was written. "
                    "Likely all polygons were filtered out — check room/wall types."
                )
            with open(out_path, "rb") as f:
                ifc_bytes = f.read()
            import ifcopenshell
            exported = ifcopenshell.open(out_path)
            actual = {k: len(exported.by_type(t)) for k,t in
                      (("rooms","IfcSpace"),("walls","IfcWall"),("doors","IfcDoor"),("windows","IfcWindow"))}
            if not sum(actual.values()):
                raise ValueError("Export contains no supported elements")
            export_warnings = [f"{k}: {counts[k]} supplied, {actual[k]} exported"
                               for k in ("rooms", "doors", "windows") if actual[k] != counts[k]]
            print(f"[IFC] generated {len(ifc_bytes)} bytes; {actual}")
        except Exception as exc:
            import traceback
            tb = traceback.format_exc()
            print(tb)
            return JSONResponse(
                {
                    "error": f"IFC generation failed: {type(exc).__name__}: {exc}",
                    "counts": counts,
                },
                status_code=500,
            )

    _LATEST_IFC = ifc_bytes
    return Response(
        content=ifc_bytes,
        media_type="application/x-step",
        headers={"Content-Disposition": 'attachment; filename="floorplan.ifc"',
                 "X-IFC-Warnings": "; ".join(export_warnings)},
    )


@app.get("/latest.ifc")
async def latest_ifc():
    if _LATEST_IFC is None:
        return JSONResponse(
            {"error": "No IFC generated yet. Click Export first."},
            status_code=404,
        )
    return Response(
        content=_LATEST_IFC,
        media_type="application/x-step",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/viewer")
async def viewer():
    return FileResponse(
        FRONTEND_DIR / "viewer.html",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


@app.get("/")
async def root():
    return FileResponse(
        FRONTEND_DIR / "index.html",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
