"""SVG → 11-class uint8 segmentation mask at the image's native resolution.

Z-order (later overwrites earlier):
    0 background → rooms (1..6, 10) → walls (7) → doors (8) → windows (9)

We only consider polygons that semantically belong to a typed group:
    Space *, Wall, Wall External, Door *, Window *

Sub-groups carrying annotations (Dimension, TextLabel, Visual, DimensionMark, ...)
contain decorative arrow polygons in *relative* coordinates and MUST be skipped,
otherwise they corrupt the mask.

Doors and windows are nested inside Wall groups in the source SVG. We process
each typed group independently in the right z-order, so a Door's polygons are
not double-rasterised as wall pixels.
"""
from __future__ import annotations
import xml.etree.ElementTree as ET
from typing import Iterable
import numpy as np
from PIL import Image, ImageDraw

from src.config import SVG_SUBTYPE_TO_FUSE

SVG_NS = "{http://www.w3.org/2000/svg}"

# First word of class attribute → semantic type
TYPED_FIRST_WORDS = {"Space", "Wall", "Door", "Window", "FixedFurniture"}

# Sub-groups whose polygons are decorative / annotation — never rasterise
SKIP_CLASS_TOKENS = {
    "Dimension", "DimensionMark", "Visual",
    "SpaceDimensionsLabel", "TextLabel", "NameLabel", "DimensionMeasureLabel",
    "Direction", "Name",
    # Door internals (Panel*, Threshold) are rendered via the parent Door pass,
    # see _collect_polygons_for_typed below.
}


# ──────────────────────────────────────────────────────────────────────────────
# helpers
# ──────────────────────────────────────────────────────────────────────────────

def _parse_points(points_str: str) -> list[tuple[float, float]]:
    """Parse SVG `points` attribute → [(x, y), ...]. Tolerant to ',' or whitespace."""
    if not points_str:
        return []
    toks = points_str.replace(",", " ").split()
    pts: list[tuple[float, float]] = []
    for i in range(0, len(toks) - 1, 2):
        try:
            pts.append((float(toks[i]), float(toks[i + 1])))
        except ValueError:
            continue
    return pts


def _first_word(class_attr: str) -> str:
    return class_attr.strip().split()[0] if class_attr else ""


def _second_word(class_attr: str) -> str:
    parts = class_attr.strip().split()
    return parts[1] if len(parts) >= 2 else ""


def _is_skip_subgroup(class_attr: str) -> bool:
    if not class_attr:
        return False
    parts = class_attr.split()
    return any(tok in SKIP_CLASS_TOKENS for tok in parts)


def _collect_polygons_for_typed(
    elem: ET.Element,
    *,
    descend_into_typed: bool,
) -> list[list[tuple[float, float]]]:
    """Collect polygon point-lists belonging to this typed element.

    Walk the subtree of `elem`. For any nested <g> whose class begins with a
    typed first-word (Space/Wall/Door/Window/FixedFurniture):
      - if `descend_into_typed=False`, skip it entirely — it represents a
        different entity that will be processed separately.
      - if `descend_into_typed=True`, recurse into it. Used by Door/Window so
        we collect their inner Threshold/Panel polygons.

    Always skip sub-groups whose class contains a SKIP_CLASS_TOKEN (Dimension,
    TextLabel, ...) — those are decorative annotations in *relative* coords.
    """
    polys: list[list[tuple[float, float]]] = []

    def visit(e: ET.Element) -> None:
        for child in e:
            tag = child.tag
            if tag == SVG_NS + "polygon":
                pts = _parse_points(child.get("points", ""))
                if len(pts) >= 3:
                    polys.append(pts)
            elif tag == SVG_NS + "g":
                cls = child.get("class", "") or ""
                if _is_skip_subgroup(cls):
                    continue
                fw = _first_word(cls)
                if fw in TYPED_FIRST_WORDS and not descend_into_typed:
                    continue
                visit(child)

    visit(elem)
    return polys


def _draw_polys(
    draw: ImageDraw.ImageDraw,
    polygons: Iterable[list[tuple[float, float]]],
    fill_value: int,
) -> None:
    for pts in polygons:
        if len(pts) < 3:
            continue
        # PIL accepts a flat list or a list of tuples; tuples is fine.
        draw.polygon(pts, fill=fill_value, outline=fill_value)


# ──────────────────────────────────────────────────────────────────────────────
# public API
# ──────────────────────────────────────────────────────────────────────────────

def svg_to_mask(svg_path: str, width: int, height: int) -> np.ndarray:
    """Rasterize one SVG annotation into an 11-class uint8 mask of (height, width).

    The width/height MUST match the matching PNG's pixel dims (the SVG's units
    are pixel coordinates per the problem spec — no rescaling is applied).
    """
    tree = ET.parse(svg_path)
    root = tree.getroot()

    # Bucket typed top-level groups
    rooms:   list[tuple[int, list[list[tuple[float, float]]]]] = []
    walls:   list[list[list[tuple[float, float]]]] = []
    doors:   list[list[list[tuple[float, float]]]] = []
    windows: list[list[list[tuple[float, float]]]] = []

    for g in root.iter(SVG_NS + "g"):
        cls = g.get("class", "") or ""
        if _is_skip_subgroup(cls):
            continue
        fw = _first_word(cls)
        if fw == "Space":
            sub = _second_word(cls)
            fuse_idx = SVG_SUBTYPE_TO_FUSE.get(sub, 10)  # fall back to Undefined
            rooms.append((fuse_idx, _collect_polygons_for_typed(g, descend_into_typed=False)))
        elif fw == "Wall":
            # Wall and Wall External both → 7. Don't descend into nested Door/Window.
            walls.append(_collect_polygons_for_typed(g, descend_into_typed=False))
        elif fw == "Door":
            doors.append(_collect_polygons_for_typed(g, descend_into_typed=True))
        elif fw == "Window":
            windows.append(_collect_polygons_for_typed(g, descend_into_typed=True))
        # FixedFurniture and any other type: ignored

    # Rasterise in z-order using 8-bit single-channel image
    mask_img = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask_img)

    for fuse_idx, polys in rooms:
        _draw_polys(draw, polys, fill_value=fuse_idx)
    for polys in walls:
        _draw_polys(draw, polys, fill_value=7)
    for polys in doors:
        _draw_polys(draw, polys, fill_value=8)
    for polys in windows:
        _draw_polys(draw, polys, fill_value=9)

    return np.asarray(mask_img, dtype=np.uint8)


def svg_size(svg_path: str) -> tuple[int, int]:
    """Return (width, height) declared on the <svg> root, rounded to int.

    Used as a fallback when we don't have the matching PNG. For training we
    always pass the PNG's actual size, since SVG width/height may carry a
    fractional pixel rounding mismatch (~1px in some files).
    """
    tree = ET.parse(svg_path)
    root = tree.getroot()
    w = float(root.get("width", "0"))
    h = float(root.get("height", "0"))
    return (int(round(w)), int(round(h)))


def fuse_to_room_and_boundary(
    fuse_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Split a fused 11-class mask into (room_gt, boundary_gt) for two-task training.

    room_gt:     uint8 in [0..7]  (Undefined index 10 collapses to room class 7)
    boundary_gt: uint8 in [0..3]  (Wall→1, Door→2, Window→3, else 0)
    """
    room = fuse_mask.copy()
    # Map fuse 10 (Undefined) → room class 7
    room[room == 10] = 7
    # Wall/Door/Window pixels in the fused mask are NOT room pixels — set bg(0)
    room[(fuse_mask == 7) | (fuse_mask == 8) | (fuse_mask == 9)] = 0

    boundary = np.zeros_like(fuse_mask, dtype=np.uint8)
    boundary[fuse_mask == 7] = 1
    boundary[fuse_mask == 8] = 2
    boundary[fuse_mask == 9] = 3
    return room.astype(np.uint8), boundary
