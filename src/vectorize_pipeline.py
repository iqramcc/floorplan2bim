"""Raster mask -> regularized vector polygons -> clean raster.

Orchestrator that links the raster output of ``src.infer`` into a single,
deterministic vectorization pipeline:

    raster mask (HxW uint8 in [0..10])
        |
        v
    1. per-class morphological cleanup (despeckle + bridge 1-px gaps)
        |
        v
    2. polygonization (per-class contours -> GeoJSON-style features)
        |
        v
    3. regularization (cleanup.clean_features: walls -> rectangles, doors/
       windows -> aligned to parent wall, rooms -> Manhattan-snapped, etc.)
        |
        v
    4. tolerance-based stable IDs (snap-to-grid hash of canonicalised vertices)
        |
        v
    5. (optional) re-rasterize the cleaned vectors back to an 11-class PNG

The "tolerance-based identifier" is a content-addressable ID assigned to each
cleaned feature. Two polygons whose canonicalised vertices snap to the same
grid (size = ``id_tolerance``) get the same ID — useful for deduplicating
near-duplicates produced by the regularization step (e.g. two wall slices that
collapsed onto the same rectangle), and for keeping IDs stable across reruns.

The module degrades gracefully:
    * shapely is required (already in requirements.txt),
    * cv2 is required,
    * scikit-image / rasterio / cleanup.py are optional — if missing the
      corresponding step is skipped with a clear warning.
"""
from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
from PIL import Image

try:
    from shapely.geometry import Polygon as _ShPolygon
    from shapely.geometry import shape as _shape_from_geojson
    _HAS_SHAPELY = True
except Exception:                                    # pragma: no cover
    _HAS_SHAPELY = False

try:
    from skimage import measure as _skmeasure
    _HAS_SKIMAGE = True
except Exception:                                    # pragma: no cover
    _HAS_SKIMAGE = False

try:
    from src.config import INDEX_TO_LABEL, VECTORIZE_EPS, VECTORIZE_MIN_AREA
except Exception:                                    # pragma: no cover - allow standalone
    INDEX_TO_LABEL = {i: f"class_{i}" for i in range(11)}
    VECTORIZE_EPS = 1.0
    VECTORIZE_MIN_AREA = 100


# ── class-id constants (must match src.config.INDEX_TO_LABEL) ────────────────
_CLS_BG     = 0
_CLS_WALL   = 7
_CLS_DOOR   = 8
_CLS_WINDOW = 9
_CLS_ROOMS  = (1, 2, 3, 4, 5, 6, 10)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Morphological cleanup
# ─────────────────────────────────────────────────────────────────────────────

# Per-class kernel sizes for `cv2.morphologyEx` close. Walls are 1-7 px thin so
# we stay at 3x3 to bridge gaps without eating thickness; rooms tolerate larger
# closes; openings sit between the two.
_CLOSE_KERNEL = {
    _CLS_WALL:   3,
    _CLS_DOOR:   3,
    _CLS_WINDOW: 3,
    1: 5, 2: 5, 3: 5, 4: 5, 5: 5, 6: 5, 10: 5,
}
# Min connected-component area per class, in px^2. Anything smaller is dropped
# before contouring — kills speckle that would otherwise become a tiny polygon.
_MIN_COMPONENT_AREA = {
    _CLS_WALL:   16,
    _CLS_DOOR:   24,
    _CLS_WINDOW: 24,
    1: 64, 2: 64, 3: 64, 4: 64, 5: 64, 6: 64, 10: 32,
}


def _despeckle_binary(binary: np.ndarray, min_area: int) -> np.ndarray:
    """Drop connected components whose pixel count is below ``min_area``."""
    if min_area <= 1:
        return binary
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n <= 1:
        return binary
    keep = np.zeros(n, dtype=bool)
    keep[0] = True                              # background label
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            keep[i] = True
    out = keep[labels].astype(np.uint8)
    return (out & binary).astype(np.uint8)


def morphological_cleanup(mask: np.ndarray) -> np.ndarray:
    """Per-class despeckle + small close. Returns a same-shape uint8 mask.

    Done per binary slice so labels never bleed into each other. Foreground
    classes are processed in z-order (rooms -> walls -> doors -> windows) so the
    output mask preserves the original's painter ordering.
    """
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2D, got {mask.shape}")

    out = np.zeros_like(mask)
    z_order = list(_CLS_ROOMS) + [_CLS_WALL, _CLS_DOOR, _CLS_WINDOW]
    for cls in z_order:
        binary = (mask == cls).astype(np.uint8)
        if binary.sum() == 0:
            continue
        ksize = _CLOSE_KERNEL.get(cls, 3)
        if ksize > 1:
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize))
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        binary = _despeckle_binary(binary, _MIN_COMPONENT_AREA.get(cls, 0))
        out[binary.astype(bool)] = cls
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 2. Polygonization
# ─────────────────────────────────────────────────────────────────────────────

def mask_to_features(
    mask: np.ndarray,
    simplify_eps: float = VECTORIZE_EPS,
    min_area: int = VECTORIZE_MIN_AREA,
    min_area_by_class: dict[int, float] | None = None,
) -> list[dict]:
    """Multi-class raster -> list of GeoJSON-style polygon features.

    Shared with ``src.infer.vectorize_mask``; no morphology is applied here.
    Polygonization:

        * uses ``cv2.RETR_CCOMP`` and writes inner contours as ``holes`` so
          rooms with internal cutouts (e.g. a column) survive the trip,
        * sorts by area descending,
        * always returns a closed ring per ring.
    """
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2D, got {mask.shape}")

    features: list[dict] = []
    for class_id, class_label in INDEX_TO_LABEL.items():
        if class_id == _CLS_BG:
            continue
        threshold = (min_area_by_class or {}).get(class_id, min_area)
        binary = (mask == class_id).astype(np.uint8)
        if binary.sum() == 0:
            continue

        contours, hierarchy = cv2.findContours(
            binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE,
        )
        if not contours:
            continue
        hierarchy = hierarchy[0] if hierarchy is not None else []

        # Group children (holes) under their parent outer contour.
        outer_to_holes: dict[int, list[int]] = {}
        for i, h in enumerate(hierarchy):
            parent = h[3]
            if parent == -1:
                outer_to_holes.setdefault(i, [])
            else:
                outer_to_holes.setdefault(parent, []).append(i)

        for outer_idx, hole_idxs in outer_to_holes.items():
            outer = contours[outer_idx]
            area = cv2.contourArea(outer)
            for h_idx in hole_idxs:
                area -= cv2.contourArea(contours[h_idx])
            if area < threshold:
                continue

            # Simplify the entire polygon, not its rings independently. Limit
            # displacement in native pixels: perimeter-scaled tolerances alone
            # erase narrow openings on large connected wall components.
            outer_ring = _simplify_ring(outer, 0)
            if outer_ring is None:
                continue
            holes = [_simplify_ring(contours[i], 0) for i in hole_idxs]
            polygon = _ShPolygon(outer_ring, [h for h in holes if h is not None])
            if not polygon.is_valid:
                polygon = polygon.buffer(0)
            tolerance = min(0.5, max(0.0, simplify_eps / 100.0 * polygon.length))
            polygon = polygon.simplify(tolerance, preserve_topology=True)
            parts = polygon.geoms if polygon.geom_type == "MultiPolygon" else [polygon]
            for part in parts:
                if part.is_empty or part.area < threshold:
                    continue
                features.append({
                    "class_id": class_id,
                    "class_label": class_label,
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [list(map(list, part.exterior.coords)),
                                        *[list(map(list, h.coords)) for h in part.interiors]],
                    },
                    "area_px": float(part.area),
                    **({"vectorize_min_area_px": threshold} if min_area_by_class is not None else {}),
                })

    features.sort(key=lambda f: f["area_px"], reverse=True)
    return features


def _simplify_ring(contour: np.ndarray, eps_pct: float) -> list[list[float]] | None:
    """Douglas-Peucker simplify a cv2 contour, return a closed ring or None.

    ``eps_pct`` is the DP epsilon expressed as a percentage of arc length —
    matches ``src.infer.vectorize_mask``.
    """
    arc = cv2.arcLength(contour, closed=True)
    if arc <= 0:
        return None
    epsilon = (eps_pct / 100.0) * arc
    approx = cv2.approxPolyDP(contour, epsilon, closed=True)
    if len(approx) < 3:
        return None
    coords = approx.squeeze(axis=1).tolist()
    if coords[0] != coords[-1]:
        coords.append(coords[0])
    return coords


# ─────────────────────────────────────────────────────────────────────────────
# 3. Regularization (delegates to cleanup.clean_features when available)
# ─────────────────────────────────────────────────────────────────────────────

def regularize_features(
    features: list[dict],
    image_size: tuple[int, int],
) -> list[dict]:
    """Run the project's polygon regularizer on ``features``.

    Tries the root-level ``cleanup.clean_features`` (current location after the
    recent move). Returns ``features`` unchanged if the module isn't importable.
    """
    try:
        from cleanup import clean_features
    except Exception:
        try:
            from src.cleanup import clean_features          # type: ignore
        except Exception:
            warnings.warn(
                "cleanup.clean_features not importable — skipping regularization.",
                RuntimeWarning,
            )
            return features
    return clean_features(features, image_size)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Tolerance-based stable identifier
# ─────────────────────────────────────────────────────────────────────────────

def tolerance_identifier(geometry: dict, tol: float) -> str:
    """Stable 12-hex ID for a GeoJSON Polygon, robust to small jitter.

    The ring is rotated to start at its lexicographically smallest grid-snapped
    vertex, then both rings (outer + holes) are snapped to a ``tol``-sized
    grid and hashed. Two polygons whose vertices land in the same grid bucket
    therefore get the same ID — i.e. ``tol`` defines an equivalence class.

    Implementation note: only Polygon geometries are supported here (matches
    what ``mask_to_features`` produces). MultiPolygon would need to be split
    upstream.
    """
    if geometry.get("type") != "Polygon":
        raise ValueError(f"tolerance_identifier expects Polygon, got {geometry.get('type')!r}")

    rings = geometry.get("coordinates", [])
    if not rings:
        return "0" * 12

    canon_rings: list[tuple[tuple[int, int], ...]] = []
    for ring in rings:
        snapped = [
            (int(round(x / tol)), int(round(y / tol)))
            for x, y in ring
        ]
        if len(snapped) > 1 and snapped[0] == snapped[-1]:
            snapped = snapped[:-1]                  # open the ring for canonicalisation
        if not snapped:
            continue
        # Rotate so the lex-smallest vertex is first — invariant under starting point.
        start = min(range(len(snapped)), key=lambda i: snapped[i])
        rotated = tuple(snapped[start:] + snapped[:start])
        canon_rings.append(rotated)

    if not canon_rings:
        return "0" * 12

    # Outer ring first, holes sorted (so order of holes doesn't matter).
    outer = canon_rings[0]
    holes = tuple(sorted(canon_rings[1:]))
    payload = (outer, holes)
    h = hashlib.blake2b(repr(payload).encode("utf-8"), digest_size=6)
    return h.hexdigest()                            # 12 hex chars


def assign_ids_and_dedupe(
    features: list[dict],
    id_tolerance: float = 4.0,
) -> list[dict]:
    """In-place: stamp each feature with ``feature_id`` and drop duplicates.

    For features that share an ID, only the largest-area one is kept (matches
    the convention that ``mask_to_features`` already orders by area). The
    surviving feature carries an ``id_collisions`` count so callers can flag
    suspicious duplication downstream.
    """
    if id_tolerance <= 0:
        raise ValueError("id_tolerance must be positive")

    seen: dict[str, dict] = {}
    for f in features:
        fid = tolerance_identifier(f["geometry"], id_tolerance)
        keep = seen.get(fid)
        if keep is None:
            f["feature_id"] = fid
            f["id_collisions"] = 0
            seen[fid] = f
        else:
            keep["id_collisions"] = keep.get("id_collisions", 0) + 1
            # Prefer larger area, then earlier index (stable order).
            if f.get("area_px", 0.0) > keep.get("area_px", 0.0):
                f["feature_id"] = fid
                f["id_collisions"] = keep["id_collisions"]
                seen[fid] = f

    return list(seen.values())


# ─────────────────────────────────────────────────────────────────────────────
# 5. Re-rasterize cleaned vectors back to an 11-class PNG
# ─────────────────────────────────────────────────────────────────────────────

def rasterize_features(
    features: Sequence[dict],
    image_size: tuple[int, int],
) -> np.ndarray:
    """Vector polygons -> 11-class uint8 raster of shape (H, W).

    Z-order matches ``svg_to_mask``: rooms first, then walls, then doors, then
    windows. Inside a class, larger polygons are drawn first so smaller pieces
    overwrite — keeps tiny doors visible inside larger wall regions.
    """
    W, H = image_size
    canvas = np.zeros((H, W), dtype=np.uint8)

    z_buckets: dict[int, list[dict]] = {cls: [] for cls in (*_CLS_ROOMS, _CLS_WALL, _CLS_DOOR, _CLS_WINDOW)}
    for f in features:
        cid = f.get("class_id")
        if cid in z_buckets:
            z_buckets[cid].append(f)

    z_order = list(_CLS_ROOMS) + [_CLS_WALL, _CLS_DOOR, _CLS_WINDOW]
    for cls in z_order:
        bucket = sorted(z_buckets[cls], key=lambda f: f.get("area_px", 0.0), reverse=True)
        for f in bucket:
            rings = f["geometry"].get("coordinates", [])
            if not rings:
                continue
            outer = _ring_to_int_array(rings[0])
            if outer is None:
                continue
            coverage = np.zeros((H, W), dtype=np.uint8)
            cv2.fillPoly(coverage, [outer], color=1)
            for hole in rings[1:]:
                hole_arr = _ring_to_int_array(hole)
                if hole_arr is not None:
                    cv2.fillPoly(coverage, [hole_arr], color=0)
            canvas[coverage.astype(bool)] = int(cls)
    return canvas


def _ring_to_int_array(ring: list) -> np.ndarray | None:
    if len(ring) < 3:
        return None
    arr = np.asarray(ring, dtype=np.float32)
    if arr.shape[-1] != 2:
        return None
    return np.round(arr).astype(np.int32).reshape(-1, 1, 2)


# ─────────────────────────────────────────────────────────────────────────────
# Logit-driven path — preferred when soft probabilities are available
# ─────────────────────────────────────────────────────────────────────────────
#
# The argmax mask discards everything the model knows about its own confidence.
# A wall pixel with P(wall)=0.51 ends up indistinguishable from one with
# P(wall)=0.99, and the polygon edge ends up stair-stepped along pixel grid
# lines regardless of where the soft decision boundary actually lies.
#
# When the per-class probabilities are available, the polygon for class ``c``
# is defined directly as the level set ``P(class=c) == iso_level`` extracted
# at sub-pixel resolution by ``skimage.measure.find_contours``. The single
# tolerance — ``logit_tol`` — is the maximum deviation, *in probability*, that
# a simplified chord may have from ``iso_level`` along its length. There is no
# DP epsilon as a percentage of arc length, no morphology kernel sized
# per-class, no Manhattan snap. The polygon's regularity comes from the
# logit field itself: a chord survives precisely when the model agrees the
# iso-boundary lies within ``logit_tol`` of that chord.


def _bilinear_sample(field: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """Bilinear sample a 2D field at sub-pixel ``(y, x)`` coordinates."""
    H, W = field.shape
    y0 = np.clip(np.floor(ys), 0, H - 1).astype(np.int64)
    x0 = np.clip(np.floor(xs), 0, W - 1).astype(np.int64)
    y1 = np.clip(y0 + 1, 0, H - 1)
    x1 = np.clip(x0 + 1, 0, W - 1)
    wy = ys - y0
    wx = xs - x0
    return (
        field[y0, x0] * (1.0 - wy) * (1.0 - wx)
        + field[y0, x1] * (1.0 - wy) * wx
        + field[y1, x0] * wy        * (1.0 - wx)
        + field[y1, x1] * wy        * wx
    )


def _logit_tol_simplify(
    ring_yx: np.ndarray,
    prob: np.ndarray,
    iso_level: float,
    logit_tol: float,
) -> np.ndarray:
    """Streaming chord-deviation simplifier in probability space.

    Walk the ring once. We hold an "anchor" vertex; the chord from anchor to
    each candidate is accepted as long as the probability sampled along it
    stays within ``logit_tol`` of ``iso_level``. As soon as that band would
    be exceeded, the previous candidate is committed as the new anchor.
    """
    n = len(ring_yx)
    if n < 4:
        return ring_yx
    keep = [0]
    anchor = 0
    i = 1
    while i < n:
        y0, x0 = ring_yx[anchor]
        y1, x1 = ring_yx[i]
        steps = max(2, int(np.hypot(y1 - y0, x1 - x0) * 2))
        ys = np.linspace(y0, y1, steps)
        xs = np.linspace(x0, x1, steps)
        samples = _bilinear_sample(prob, ys, xs)
        if float(np.max(np.abs(samples - iso_level))) <= logit_tol:
            i += 1
        else:
            keep.append(i - 1)
            anchor = i - 1
            i = anchor + 1
    if keep[-1] != n - 1:
        keep.append(n - 1)
    out = ring_yx[keep]
    # Drop any consecutive duplicates that survived rounding.
    keep_mask = np.ones(len(out), dtype=bool)
    for k in range(1, len(out)):
        if np.allclose(out[k], out[k - 1]):
            keep_mask[k] = False
    return out[keep_mask]


def _polygon_area_xy(ring_xy: np.ndarray) -> float:
    """Absolute shoelace area of an [N, 2] ``(x, y)`` ring."""
    if len(ring_xy) < 3:
        return 0.0
    x = ring_xy[:, 0]
    y = ring_xy[:, 1]
    return 0.5 * float(abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))


def mask_to_features_from_probs(
    probs: np.ndarray,
    *,
    iso_level: float = 0.5,
    logit_tol: float = 0.05,
    min_area: int = VECTORIZE_MIN_AREA,
) -> list[dict]:
    """Per-class probability stack ``[C, H, W]`` -> GeoJSON polygon features.

    Each foreground class is contoured by marching squares on its probability
    slice at ``iso_level``; each ring is then collapsed by
    ``_logit_tol_simplify`` so the surviving vertices are exactly those needed
    to keep the chord within ``logit_tol`` of the model's iso-probability
    curve.
    """
    if not _HAS_SKIMAGE:
        raise ImportError(
            "mask_to_features_from_probs requires scikit-image. "
            "Install with: pip install scikit-image"
        )
    if probs.ndim != 3:
        raise ValueError(f"probs must be [C, H, W], got shape {probs.shape}")

    n_classes = probs.shape[0]
    features: list[dict] = []

    for class_id, class_label in INDEX_TO_LABEL.items():
        if class_id == _CLS_BG or class_id >= n_classes:
            continue
        prob = np.ascontiguousarray(probs[class_id], dtype=np.float32)
        if float(prob.max()) < iso_level:
            continue

        rings = _skmeasure.find_contours(prob, level=iso_level)
        for ring_yx in rings:
            if len(ring_yx) < 4:
                continue
            # Close so the simplifier sees the wrap.
            if not np.allclose(ring_yx[0], ring_yx[-1]):
                ring_yx = np.vstack([ring_yx, ring_yx[:1]])

            simplified = _logit_tol_simplify(ring_yx, prob, iso_level, logit_tol)
            if len(simplified) < 4:
                continue

            # skimage gives (row, col) i.e. (y, x); GeoJSON wants (x, y).
            ring_xy = simplified[:, ::-1].astype(float)
            area = _polygon_area_xy(ring_xy)
            if area < min_area:
                continue

            coords = ring_xy.tolist()
            if coords[0] != coords[-1]:
                coords.append(coords[0])

            features.append({
                "class_id":    class_id,
                "class_label": class_label,
                "geometry": {
                    "type":        "Polygon",
                    "coordinates": [coords],
                },
                "area_px": float(area),
            })

    features.sort(key=lambda f: f["area_px"], reverse=True)
    return features


def _softmax_np(x: np.ndarray, axis: int = 0) -> np.ndarray:
    m = x.max(axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=axis, keepdims=True)


def probs_from_logits(bd_logits, room_logits) -> np.ndarray:
    """Soften and compose ``(bd, room)`` heads into an ``[11, H, W]`` stack.

    Mirrors the argmax composition in ``src.model.fuse_logits`` but in
    probability space. Walls/doors/windows take their probability from the
    boundary head directly; rooms are scaled by the boundary head's
    "background" probability, since walls/doors/windows would overwrite a
    room pixel under argmax. Each pixel's 11-channel slice sums to 1.

    Accepts numpy arrays or torch tensors of shape ``[C, H, W]`` or
    ``[1, C, H, W]``.
    """
    def _np(t):
        if hasattr(t, "detach"):
            return t.detach().cpu().numpy()
        return np.asarray(t)

    bd = _np(bd_logits)
    rm = _np(room_logits)
    if bd.ndim == 4:
        bd = bd[0]
    if rm.ndim == 4:
        rm = rm[0]
    if bd.ndim != 3 or rm.ndim != 3:
        raise ValueError(
            f"expected [C,H,W] or [1,C,H,W]; got bd={bd.shape}, room={rm.shape}"
        )

    bd_p = _softmax_np(bd.astype(np.float32), axis=0)   # [4, H, W]: bg, wall, door, window
    rm_p = _softmax_np(rm.astype(np.float32), axis=0)   # [8, H, W]: rooms 0..6 + undefined(7→10)

    H, W = bd_p.shape[-2:]
    out = np.zeros((11, H, W), dtype=np.float32)
    bd_bg = bd_p[0]
    out[0]  = bd_bg * rm_p[0]
    out[1]  = bd_bg * rm_p[1]
    out[2]  = bd_bg * rm_p[2]
    out[3]  = bd_bg * rm_p[3]
    out[4]  = bd_bg * rm_p[4]
    out[5]  = bd_bg * rm_p[5]
    out[6]  = bd_bg * rm_p[6]
    out[7]  = bd_p[1]
    out[8]  = bd_p[2]
    out[9]  = bd_p[3]
    out[10] = bd_bg * rm_p[7]
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Linker — the public entry point
# ─────────────────────────────────────────────────────────────────────────────

def vectorize_floorplan(
    mask: np.ndarray,
    *,
    probs: np.ndarray | None = None,
    iso_level: float = 0.5,
    logit_tol: float = 0.05,
    simplify_eps: float = VECTORIZE_EPS,
    min_area: int = VECTORIZE_MIN_AREA,
    id_tolerance: float = 4.0,
    apply_morphology: bool = True,
    regularize: bool = True,
    rebuild_raster: bool = True,
) -> dict:
    """End-to-end raster -> vectors (and back to clean raster).

    Two paths:

    * **Logit-driven** (``probs is not None``) — the polygon for class ``c`` is
      the level set ``probs[c] == iso_level`` extracted by marching squares,
      then collapsed so each surviving chord stays within ``logit_tol`` of
      ``iso_level``. No morphology, no DP-by-arc-length, no Manhattan snap;
      the only knob is a tolerance defined directly on the model's logits.
    * **Mask-only** (``probs is None``) — kept for back-compat: per-class
      morphology + ``cv2.findContours`` + Douglas-Peucker, optionally followed
      by ``cleanup.clean_features``.

    Args:
        mask:             ``[H, W]`` uint8 class mask in [0..10].
        probs:            optional ``[11, H, W]`` softmax stack. When given,
                          the logit-driven path is used and the morphology /
                          regularize / DP knobs are ignored.
        iso_level:        iso-probability level for marching squares (logit path).
        logit_tol:        max allowed deviation from ``iso_level`` along a
                          simplified chord (logit path).
        simplify_eps:     Douglas-Peucker epsilon as %% of arc length (mask path).
        min_area:         drop polygons whose pixel area is below this.
        id_tolerance:     grid size (px) for tolerance-based ID buckets.
        apply_morphology: per-class despeckle + close before contouring (mask path).
        regularize:       run ``cleanup.clean_features`` on the polygons (mask path).
        rebuild_raster:   include a ``clean_mask`` raster of the cleaned polygons.

    Returns:
        ``{"features": [...], "geojson": {...}, "clean_mask": ndarray | None,
           "image_size": (W, H), "stats": {...}}``
    """
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2D HxW, got shape {mask.shape}")
    H, W = mask.shape
    image_size = (W, H)

    if probs is not None:
        if probs.shape[-2:] != (H, W):
            raise ValueError(
                f"probs spatial dims {probs.shape[-2:]} must match mask {(H, W)}"
            )
        features = mask_to_features_from_probs(
            probs, iso_level=iso_level, logit_tol=logit_tol, min_area=min_area,
        )
        n_raw = n_reg = len(features)
        morph_applied = False
        reg_applied = False
    else:
        src_mask = morphological_cleanup(mask) if apply_morphology else mask
        features = mask_to_features(src_mask, simplify_eps=simplify_eps, min_area=min_area)
        n_raw = len(features)
        if regularize:
            features = regularize_features(features, image_size)
        n_reg = len(features)
        morph_applied = bool(apply_morphology)
        reg_applied = bool(regularize)

    features = assign_ids_and_dedupe(features, id_tolerance=id_tolerance)
    n_unique = len(features)

    clean_mask = rasterize_features(features, image_size) if rebuild_raster else None

    geojson = {
        "type": "FeatureCollection",
        "metadata": {
            "crs":          "pixel",
            "width":        W,
            "height":       H,
            "classes":      INDEX_TO_LABEL,
            "id_tolerance": id_tolerance,
            "iso_level":    iso_level if probs is not None else None,
            "logit_tol":    logit_tol if probs is not None else None,
        },
        "features": [
            {
                "type":       "Feature",
                "id":         f.get("feature_id"),
                "geometry":   f["geometry"],
                "properties": {
                    "class_id":      f["class_id"],
                    "class_label":   f["class_label"],
                    "area_px":       f["area_px"],
                    "feature_id":    f.get("feature_id"),
                    "id_collisions": f.get("id_collisions", 0),
                },
            }
            for f in features
        ],
    }

    return {
        "features":   features,
        "geojson":    geojson,
        "clean_mask": clean_mask,
        "image_size": image_size,
        "stats": {
            "raw_polygons":         n_raw,
            "after_regularize":     n_reg,
            "after_dedup":          n_unique,
            "id_tolerance_px":      id_tolerance,
            "morphology_applied":   morph_applied,
            "regularize_applied":   reg_applied,
            "logit_path":           probs is not None,
            "iso_level":            iso_level if probs is not None else None,
            "logit_tol":            logit_tol if probs is not None else None,
        },
    }


def save_pipeline_outputs(
    result: dict,
    out_dir: Path,
    stem: str,
    write_clean_mask: bool = True,
    write_geojson: bool = True,
) -> dict[str, Path]:
    """Persist whatever ``vectorize_floorplan`` produced to disk.

    Returns the paths it wrote, keyed by kind (``geojson`` / ``clean_mask``).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    if write_geojson:
        geojson_path = out_dir / f"{stem}.geojson"
        geojson_path.write_text(json.dumps(result["geojson"], separators=(",", ":")))
        written["geojson"] = geojson_path

    if write_clean_mask and result.get("clean_mask") is not None:
        mask_path = out_dir / f"{stem}.clean.png"
        Image.fromarray(result["clean_mask"], mode="L").save(mask_path, optimize=True)
        written["clean_mask"] = mask_path

    return written
