"""Noise cleanup for vectorized floorplan polygons.

Pipeline applied to features produced by ``src.infer.vectorize_mask``:

    1. Filter tiny components using the existing class thresholds.
    2. Decompose connected wall networks into supported straight runs; retain
       significant residual branches and protect cutouts.
    3. Apply bounded local wall alignment and corner adjustments.
    4. Fit doors/windows as rectangles aligned to a suitable nearby wall run.
       Retain unattached openings as rectangles and flag them for review.
    5. Regularize room boundaries against the wall grid. Rooms with holes
       bypass ring-only repair.

These are geometric heuristics, not a confidence-calibrated constraint solver.

Coordinates are pixel space, origin top-left.
"""
from __future__ import annotations

import math
from typing import Iterable

import cv2
import numpy as np

from src import thresholds

# ── Class IDs (must match src.config.INDEX_TO_LABEL) ─────────────────────────
_CLS_BG       = 0
_CLS_WALL     = 7
_CLS_DOOR     = 8
_CLS_WINDOW   = 9
_CLS_ROOM_SET = {1, 2, 3, 4, 5, 6, 10}

# ── Tunables ─────────────────────────────────────────────────────────────────
_MIN_AREA = {           # min component area in px² before cleanup
    _CLS_WALL:   thresholds.value('cleanup.MIN_AREA_WALL', 60, 'smallest wall component kept (px^2)'),
    _CLS_DOOR:   thresholds.value('cleanup.MIN_AREA_DOOR', 80, 'smallest door component kept (px^2)'),
    _CLS_WINDOW: thresholds.value('cleanup.MIN_AREA_WINDOW', 80, 'smallest window component kept (px^2)'),
}
# Live-path tolerances below are registered in src/thresholds.py; the remaining
# underscore constants only serve the FP_ROOM_FIT=baseline regulariser.
WALL_GRID_SNAP_TOL = thresholds.value('cleanup.WALL_GRID_SNAP_TOL', .75,
    'px: a supported wall run may be snapped to the global wall grid only within this envelope')
_WALL_AXIS_TOLERANCE_DEG = 10.0   # walls off-axis by less are forced axis-aligned
_DOOR_AXIS_TOLERANCE_DEG = 10.0   # same idea for doors (inclined doors allowed)
_WALL_MANHATTAN_TOL      = 6.0    # cluster all wall coords within this many px
_GRID_CLUSTER_TOL        = 4.0    # cluster wall coords within this many px (room grid)
_GRID_SNAP_TOL           = 8.0    # wall/window/door vertex snap tolerance
_WALL_CORNER_REACH       = thresholds.value('cleanup.WALL_CORNER_REACH', 1.6,
    'x wall thickness: search distance for extending a wall end to a perpendicular wall')
_RECTILINEAR_TOL_DEG     = 8.0    # if every edge is within this of H/V, force rectilinear
_ROOM_SNAP_TOL           = 12.0   # rooms snap with a slightly looser tol
_ROOM_WALL_SNAP_TOL      = 14.0   # shapely snap distance: room edges → wall boundary
_ROOM_WALL_BUFFER        = 0.5    # px — small inflate on wall union before snap (numerics)
_WINDOW_WALL_MAX_DIST    = 20.0   # px — drop windows farther than this from any wall
_DOOR_WALL_MAX_DIST      = 25.0   # px — drop doors farther than this from any wall
_MIN_EDGE_LEN            = 6.0    # collapse room edges shorter than this
_COLLINEAR_EPS           = 1.5    # px perpendicular distance for collinearity test
_ROOM_SIMPLIFY_EPS_FRAC  = 0.015  # Douglas-Peucker epsilon as fraction of perimeter


# ── Geometry helpers ─────────────────────────────────────────────────────────
def _ring(coords: list) -> list:
    if len(coords) > 1 and coords[0] == coords[-1]:
        return coords[:-1]
    return coords


def _close(coords: list) -> list:
    if not coords:
        return coords
    if coords[0] != coords[-1]:
        return coords + [coords[0]]
    return coords


def _polygon_area(pts) -> float:
    n = len(pts)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(s) * 0.5


def _bbox(pts):
    arr = np.asarray(pts, dtype=np.float32)
    return (
        float(arr[:, 0].min()),
        float(arr[:, 1].min()),
        float(arr[:, 0].max()),
        float(arr[:, 1].max()),
    )


def _axis_aligned_rect(pts):
    x_min, y_min, x_max, y_max = _bbox(pts)
    return [
        [x_min, y_min],
        [x_max, y_min],
        [x_max, y_max],
        [x_min, y_max],
    ]


def _rotated_rect(pts):
    contour = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
    rect = cv2.minAreaRect(contour)
    box = cv2.boxPoints(rect).astype(float)
    return box.tolist()


def _min_area_rect_angle(pts):
    """Return ((cx, cy), (w, h), angle_deg) with angle of the long side from horizontal."""
    contour = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
    (cx, cy), (w, h), angle = cv2.minAreaRect(contour)
    if w < h:
        angle += 90.0
        w, h = h, w
    angle = angle % 180.0
    return (cx, cy), (w, h), angle


def _angle_off_axis(angle_deg: float) -> float:
    """Smallest distance (deg) from `angle_deg` to either 0° or 90°."""
    a = angle_deg % 90.0
    return min(a, 90.0 - a)


# ── Rectification ────────────────────────────────────────────────────────────
def _rectify_thin_box(pts, axis_tol_deg: float, force_axis: bool = False):
    """Reduce a noisy thin polygon to a clean rectangle.

    Returns (rect_pts, is_axis_aligned).
    """
    _, _, angle = _min_area_rect_angle(pts)
    if force_axis or _angle_off_axis(angle) <= axis_tol_deg:
        return _axis_aligned_rect(pts), True
    return _rotated_rect(pts), False


def _cluster_values(values, tol):
    if not values:
        return []
    s = sorted(values)
    clusters = [[s[0]]]
    for v in s[1:]:
        if v - clusters[-1][-1] <= tol:
            clusters[-1].append(v)
        else:
            clusters.append([v])
    return [sum(c) / len(c) for c in clusters]


def _build_wall_grid(walls):
    """Collect axis-aligned x/y values from rectangular walls."""
    xs, ys = [], []
    for w in walls:
        x_min, y_min, x_max, y_max = _bbox(w)
        bbox_area = max((x_max - x_min) * (y_max - y_min), 1.0)
        # Treat the wall as axis-aligned only if the polygon fills its bbox tightly.
        if _polygon_area(w) / bbox_area > 0.85:
            xs += [x_min, x_max]
            ys += [y_min, y_max]
    return _cluster_values(xs, _GRID_CLUSTER_TOL), _cluster_values(ys, _GRID_CLUSTER_TOL)


def _is_axis_aligned_rect(w, area_ratio_min=0.85):
    x_min, y_min, x_max, y_max = _bbox(w)
    bbox_area = max((x_max - x_min) * (y_max - y_min), 1.0)
    return _polygon_area(w) / bbox_area > area_ratio_min


def _manhattan_snap_walls(walls, tol=_WALL_MANHATTAN_TOL):
    """Cluster x and y coords across *all* axis-aligned walls and snap each
    wall's vertices to the cluster centres. Mirrors cubi's points_to_manhantan
    so connected walls share exact coordinates.

    Inclined (non-axis-aligned) walls are returned unchanged.
    """
    xs, ys = [], []
    for w in walls:
        if not _is_axis_aligned_rect(w):
            continue
        for x, y in w:
            xs.append(x)
            ys.append(y)
    gx = _cluster_values(xs, tol)
    gy = _cluster_values(ys, tol)
    out = []
    for w in walls:
        if _is_axis_aligned_rect(w):
            out.append([
                [_snap_value(x, gx, tol), _snap_value(y, gy, tol)]
                for x, y in w
            ])
        else:
            out.append([list(p) for p in w])
    return out


def _range_overlap(a_min, a_max, b_min, b_max):
    return (a_min <= b_max) and (b_min <= a_max)


def _close_wall_corners(walls):
    """Extend each axis-aligned wall's short ends so corners meet perpendicular
    walls (cubi fix_wall_corners equivalent, AABB-based).

    For a horizontal wall, each short edge (left, right) is searched for a
    vertical wall whose y-range overlaps the wall and whose x-range contains
    or sits next to that edge. The short edge is then snapped to the *outer*
    edge of that vertical wall so the corner closes flush.
    """
    if not walls:
        return walls

    bboxes = [_bbox(w) for w in walls]
    is_h = [(b[2] - b[0]) >= (b[3] - b[1]) for b in bboxes]
    # Use median wall thickness as a baseline reach for "nearby" perpendiculars.
    thicks = [min(b[2] - b[0], b[3] - b[1]) for b in bboxes]
    base_reach = (sum(thicks) / len(thicks)) * _WALL_CORNER_REACH if thicks else 0.0

    out = [list(w) for w in walls]
    for i, (xi_min, yi_min, xi_max, yi_max) in enumerate(bboxes):
        if not _is_axis_aligned_rect(walls[i]):
            continue
        if is_h[i]:
            # Search vertical walls overlapping in y for snapping x_min, x_max.
            new_x_min, new_x_max = xi_min, xi_max
            for j, (xj_min, yj_min, xj_max, yj_max) in enumerate(bboxes):
                if j == i or is_h[j] or not _is_axis_aligned_rect(walls[j]):
                    continue
                if not _range_overlap(yi_min, yi_max, yj_min, yj_max):
                    continue
                # left end: vertical wall whose x-range straddles xi_min within reach
                if xj_min - base_reach <= xi_min <= xj_max + base_reach:
                    new_x_min = min(new_x_min, xj_min)
                # right end: same for xi_max
                if xj_min - base_reach <= xi_max <= xj_max + base_reach:
                    new_x_max = max(new_x_max, xj_max)
            mid_x = 0.5 * (xi_min + xi_max)
            out[i] = [
                [new_x_min if x < mid_x else new_x_max, y]
                for x, y in out[i]
            ]
        else:
            new_y_min, new_y_max = yi_min, yi_max
            for j, (xj_min, yj_min, xj_max, yj_max) in enumerate(bboxes):
                if j == i or not is_h[j] or not _is_axis_aligned_rect(walls[j]):
                    continue
                if not _range_overlap(xi_min, xi_max, xj_min, xj_max):
                    continue
                if yj_min - base_reach <= yi_min <= yj_max + base_reach:
                    new_y_min = min(new_y_min, yj_min)
                if yj_min - base_reach <= yi_max <= yj_max + base_reach:
                    new_y_max = max(new_y_max, yj_max)
            mid_y = 0.5 * (yi_min + yi_max)
            out[i] = [
                [x, new_y_min if y < mid_y else new_y_max]
                for x, y in out[i]
            ]
    return out


def _snap_value(value, grid, tol):
    if not grid:
        return value
    nearest = min(grid, key=lambda g: abs(g - value))
    return nearest if abs(nearest - value) <= tol else value


def _snap_polygon(pts, gx, gy, tol):
    return [[_snap_value(p[0], gx, tol), _snap_value(p[1], gy, tol)] for p in pts]


def _drop_short_edges(pts, min_len):
    if len(pts) < 4:
        return pts
    out = [list(pts[0])]
    for p in pts[1:]:
        if math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) >= min_len:
            out.append(list(p))
    if len(out) >= 4:
        if math.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) < min_len:
            out.pop()
    return out


def _drop_collinear(pts, eps=_COLLINEAR_EPS):
    if len(pts) < 4:
        return pts
    n = len(pts)
    keep = []
    for i in range(n):
        p0 = pts[(i - 1) % n]
        p1 = pts[i]
        p2 = pts[(i + 1) % n]
        ax, ay = p1[0] - p0[0], p1[1] - p0[1]
        bx, by = p2[0] - p1[0], p2[1] - p1[1]
        cross = abs(ax * by - ay * bx)
        seg = max(math.hypot(ax, ay), math.hypot(bx, by), 1.0)
        if cross / seg > eps:
            keep.append(p1)
    return keep if len(keep) >= 3 else pts


def _simplify_polygon(pts, eps_frac=_ROOM_SIMPLIFY_EPS_FRAC):
    """Douglas-Peucker simplification — kills jaggies and curvy noise while
    keeping straight edges (at any angle) intact."""
    if len(pts) < 4:
        return pts
    contour = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
    perimeter = float(cv2.arcLength(contour, closed=True))
    eps = max(eps_frac * perimeter, 1.0)
    approx = cv2.approxPolyDP(contour, eps, closed=True).reshape(-1, 2)
    return approx.tolist() if len(approx) >= 3 else pts


def _is_rectilinear(pts, tol_deg=_RECTILINEAR_TOL_DEG):
    """True iff every edge of the ring is within tol_deg of horizontal/vertical."""
    n = len(pts)
    if n < 4:
        return False
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        dx, dy = x2 - x1, y2 - y1
        if dx == 0 and dy == 0:
            continue
        ang = math.degrees(math.atan2(abs(dy), abs(dx)))
        if min(ang, 90.0 - ang) > tol_deg:
            return False
    return True


def _force_rectilinear(pts):
    """Force every edge to be purely horizontal or vertical by averaging the
    off-axis coordinate of each edge's two endpoints (two-pass relaxation).

    Caller must already know the polygon is *close to* rectilinear; this just
    locks it in. Ports the spirit of cubi's grid-cell rooms — every edge is
    on the wall grid by construction.
    """
    n = len(pts)
    if n < 4:
        return pts
    out = [list(p) for p in pts]
    is_horiz = []
    for i in range(n):
        x1, y1 = out[i]
        x2, y2 = out[(i + 1) % n]
        is_horiz.append(abs(x2 - x1) >= abs(y2 - y1))
    for _ in range(2):
        for i in range(n):
            j = (i + 1) % n
            if is_horiz[i]:
                avg = 0.5 * (out[i][1] + out[j][1])
                out[i][1] = out[j][1] = avg
            else:
                avg = 0.5 * (out[i][0] + out[j][0])
                out[i][0] = out[j][0] = avg
    return out


def _snap_room_to_wall_envelope(pts, wall_polys, tol=_ROOM_WALL_SNAP_TOL):
    """Snap room vertices/edges onto the wall boundary using shapely.ops.snap.

    Works for inclined walls too: shapely snaps to the nearest segment of the
    wall union's boundary regardless of orientation. Returns ``pts`` unchanged
    if shapely isn't available, the room is invalid, or no walls were given.

    The wall union is buffered by a tiny amount before snap to absorb numerical
    quirks at shared corners (cubi's points_to_manhantan already gave us exact
    shared coords, so the buffer mostly matters for inclined walls).
    """
    if not wall_polys or len(pts) < 3:
        return pts
    try:
        from shapely.geometry import Polygon as _ShPoly
        from shapely.ops import snap as _shsnap, unary_union
    except Exception:
        return pts

    room = _ShPoly(pts)
    if not room.is_valid:
        try:
            room = room.buffer(0)
        except Exception:
            return pts
    if room.is_empty or room.geom_type != "Polygon":
        return pts

    wall_geoms = []
    for w in wall_polys:
        if len(w) < 3:
            continue
        g = _ShPoly(w)
        if not g.is_valid:
            try:
                g = g.buffer(0)
            except Exception:
                continue
        if not g.is_empty:
            wall_geoms.append(g)
    if not wall_geoms:
        return pts

    walls_union = unary_union(wall_geoms)
    if _ROOM_WALL_BUFFER > 0:
        walls_union = walls_union.buffer(_ROOM_WALL_BUFFER, join_style=2)

    target = walls_union.boundary
    snapped = _shsnap(room, target, tol)
    if snapped.is_empty or not snapped.is_valid:
        return pts
    if snapped.geom_type == "MultiPolygon":
        snapped = max(snapped.geoms, key=lambda g: g.area)
    if snapped.geom_type != "Polygon":
        return pts
    if snapped.area < 0.5 * room.area:
        return pts                 # snap collapsed the room — bail out

    coords = list(snapped.exterior.coords)
    if len(coords) > 1 and coords[0] == coords[-1]:
        coords = coords[:-1]
    return [[float(x), float(y)] for x, y in coords]


def _regularize_room(pts, gx, gy, wall_polys=None):
    """Simplify → snap-to-grid → snap-to-wall-envelope → (force rectilinear if
    every edge is axis-aligned) → drop short edges → drop collinear.

    The wall-envelope snap (via ``_snap_room_to_wall_envelope``) is what lets
    rooms actually sit on inclined walls — grid snap alone only handles H/V.
    Force-rectilinear runs *after* envelope snap and only when the resulting
    polygon is already close to axis-aligned, so genuinely inclined edges
    (e.g. a room against a 30° wall) are preserved.
    """
    simplified = _simplify_polygon(pts)
    snapped = _snap_polygon(simplified, gx, gy, _ROOM_SNAP_TOL)
    snapped = _snap_room_to_wall_envelope(snapped, wall_polys or [])
    if _is_rectilinear(snapped):
        forced = _force_rectilinear(snapped)
        snapped = _snap_polygon(forced, gx, gy, _ROOM_SNAP_TOL)
    short_dropped = _drop_short_edges(snapped, _MIN_EDGE_LEN)
    cleaned = _drop_collinear(short_dropped)
    if len(cleaned) < 3:
        return _axis_aligned_rect(pts)
    return cleaned


# ── Snapping openings to walls ───────────────────────────────────────────────
def _polygon_segments(pts):
    n = len(pts)
    return [(pts[i][0], pts[i][1], pts[(i + 1) % n][0], pts[(i + 1) % n][1]) for i in range(n)]


def _point_to_segment_dist(px, py, x1, y1, x2, y2):
    dx, dy = x2 - x1, y2 - y1
    if dx == 0 and dy == 0:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def _polygon_to_polygon_dist(p, q):
    d = math.inf
    for x1, y1, x2, y2 in _polygon_segments(p):
        for vx, vy in q:
            d = min(d, _point_to_segment_dist(vx, vy, x1, y1, x2, y2))
    for x1, y1, x2, y2 in _polygon_segments(q):
        for vx, vy in p:
            d = min(d, _point_to_segment_dist(vx, vy, x1, y1, x2, y2))
    return d


def _snap_opening_to_wall(opening_pts, walls, max_dist, axis_aligned: bool):
    """Translate (and, when axis-aligned, conform) an opening onto its nearest wall."""
    if not walls:
        return opening_pts, False

    best = None
    for w in walls:
        d = _polygon_to_polygon_dist(opening_pts, w)
        if best is None or d < best[0]:
            best = (d, w)
    if best is None or best[0] > max_dist:
        return opening_pts, False

    wall = best[1]
    wx_min, wy_min, wx_max, wy_max = _bbox(wall)
    ww, wh = wx_max - wx_min, wy_max - wy_min
    ox_min, oy_min, ox_max, oy_max = _bbox(opening_pts)

    if ww >= wh:
        # Horizontal wall.
        if axis_aligned:
            # Map each y to whichever wall side it's closer to → opening height
            # equals the wall thickness exactly.
            return [
                [x, wy_min if abs(y - oy_min) <= abs(y - oy_max) else wy_max]
                for x, y in opening_pts
            ], True
        # Inclined opening: keep shape, translate so centre y matches wall centre y.
        dy = 0.5 * (wy_min + wy_max) - 0.5 * (oy_min + oy_max)
        return [[x, y + dy] for x, y in opening_pts], True

    # Vertical wall.
    if axis_aligned:
        return [
            [wx_min if abs(x - ox_min) <= abs(x - ox_max) else wx_max, y]
            for x, y in opening_pts
        ], True
    dx = 0.5 * (wx_min + wx_max) - 0.5 * (ox_min + ox_max)
    return [[x + dx, y] for x, y in opening_pts], True


# ── Wall splitting (curved / non-rectangular walls → multiple rectangles) ───
_WALL_FILL_RATIO_OK   = 0.80   # ≥ this and the wall is treated as a single rect
_WALL_MAX_PIECES      = 10     # safety cap on slice count
_WALL_MIN_PIECE_LEN   = 6.0    # px — drop slices shorter than this


def _split_wall_polygon(pts):
    """Slice a curved / L-shaped wall polygon into N straight rectangles.

    If the polygon's minimum-area rotated rectangle fits tightly
    (fill ratio ≥ _WALL_FILL_RATIO_OK), the wall is returned as a single
    rectangle. Otherwise it is sliced perpendicular to its long axis with
    shapely and each slice is replaced by its own minimum rotated rectangle —
    so a curved or kinked wall becomes a chain of small linear walls
    (matches the "if it looks curved, replicate as small wall pieces" rule).
    """
    try:
        from shapely.geometry import Polygon as _ShPoly, box as _shbox
        from shapely.affinity import rotate as _shrotate
    except Exception:
        return [pts]                # shapely not available → no-op

    shp = _ShPoly(pts)
    if not shp.is_valid:
        try:
            shp = shp.buffer(0)
        except Exception:
            return [pts]
    if shp.is_empty or shp.area <= 1.0:
        return [pts]

    mrr = shp.minimum_rotated_rectangle
    if mrr.is_empty or mrr.area <= 1.0:
        return [pts]

    fill = shp.area / mrr.area
    rect_pts = list(mrr.exterior.coords)[:-1]
    edge_lens = [
        math.hypot(rect_pts[(i + 1) % 4][0] - rect_pts[i][0],
                   rect_pts[(i + 1) % 4][1] - rect_pts[i][1])
        for i in range(4)
    ]
    short_len = min(edge_lens)
    long_len  = max(edge_lens)

    # Single clean rectangle — no slicing needed.
    if fill >= _WALL_FILL_RATIO_OK or short_len < 1e-3 or long_len < 1e-3:
        return [rect_pts]

    # Number of slices: roughly long/short × 0.7, clamped.
    n_slices = max(2, min(_WALL_MAX_PIECES, int(round(long_len / max(short_len * 1.5, 1.0)))))

    # Long-edge angle gives the wall axis.
    long_idx = max(range(4), key=lambda i: edge_lens[i])
    p1, p2 = rect_pts[long_idx], rect_pts[(long_idx + 1) % 4]
    angle_deg = math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0]))
    cx, cy = shp.centroid.x, shp.centroid.y

    # Rotate so the long axis is horizontal, slice with vertical slabs.
    rot = _shrotate(shp, -angle_deg, origin=(cx, cy))
    minx, miny, maxx, maxy = rot.bounds
    span = maxx - minx
    if span <= 0:
        return [rect_pts]

    pieces: list[list] = []
    for i in range(n_slices):
        x1 = minx + (i        / n_slices) * span
        x2 = minx + ((i + 1)  / n_slices) * span
        slab  = _shbox(x1, miny - 1.0, x2, maxy + 1.0)
        chunk = rot.intersection(slab)
        if chunk.is_empty or chunk.area < 1.0:
            continue
        chunk = _shrotate(chunk, angle_deg, origin=(cx, cy))
        for piece in (chunk.geoms if hasattr(chunk, "geoms") else [chunk]):
            if piece.is_empty or piece.area < 1.0:
                continue
            sub = piece.minimum_rotated_rectangle
            if sub.is_empty or sub.area <= 0:
                continue
            sub_pts = list(sub.exterior.coords)[:-1]
            # Reject degenerate stubs.
            sub_long = max(
                math.hypot(sub_pts[(j + 1) % 4][0] - sub_pts[j][0],
                           sub_pts[(j + 1) % 4][1] - sub_pts[j][1])
                for j in range(4)
            )
            if sub_long < _WALL_MIN_PIECE_LEN:
                continue
            pieces.append([list(p) for p in sub_pts])

    return pieces if pieces else [rect_pts]


# ── Opening alignment (windows / doors follow the parent wall's axis) ────────
def _align_opening_to_parent_wall(opening_pts, walls, max_dist):
    """Build the opening as a rectangle aligned with its nearest wall.

    The opening's narrow side is set to the wall's thickness, its long side
    is preserved from the prediction, and its centre is projected onto the
    wall's centerline. Works for both axis-aligned and inclined walls — so
    a window on a 30° wall comes out as a 30° rectangle, not axis-aligned.

    Returns ``(rect_pts, attached)``. ``attached`` is False if no wall is
    within ``max_dist`` of the opening.
    """
    fallback = _rotated_rect(opening_pts)
    if not walls:
        return fallback, False

    _, (op_long, op_short), op_angle = _min_area_rect_angle(opening_pts)
    best_w, best_d = None, math.inf
    for w in walls:
        _, (long_side, short_side), angle = _min_area_rect_angle(w)
        if short_side <= 0 or long_side < 2 * short_side:
            continue
        fill_ratio = _polygon_area(w) / max(long_side * short_side, 1)
        if fill_ratio < (.65 if long_side >= 5*short_side else .85):
            continue  # never use a broad residual network as an opening host
        if short_side > max(2*op_short, .4*op_long):
            continue  # avoid stretching a thin opening onto a thick nearby stub
        d = _polygon_to_polygon_dist(opening_pts, w)
        angular = abs((angle - op_angle + 90) % 180 - 90)
        if op_long > 1.5 * max(op_short, 1) and angular > 65:
            continue
        if d > max_dist:
            continue
        score = d + angular / 90 * max(op_long, 1)
        if score < best_d:
            best_d, best_w = score, w
    if best_w is None:
        return fallback, False

    # Wall principal axis + thickness from minAreaRect.
    wc = np.asarray(best_w, dtype=np.float32).reshape(-1, 1, 2)
    (wcx, wcy), (ww, wh), wangle = cv2.minAreaRect(wc)
    if ww < wh:
        wangle += 90.0
        ww, wh = wh, ww
    wall_thick = float(wh)
    axis_rad   = math.radians(wangle % 180.0)
    ax, ay     = math.cos(axis_rad), math.sin(axis_rad)
    nx, ny     = -ay, ax

    # Opening length: long side of its own minAreaRect.
    oc = np.asarray(opening_pts, dtype=np.float32).reshape(-1, 1, 2)
    (ocx, ocy), (ow, oh), _ = cv2.minAreaRect(oc)
    op_len = float(max(ow, oh))
    if op_len < 1e-3 or wall_thick < 1e-3:
        return opening_pts, False

    # Project opening centroid onto the wall's centerline.
    proj   = (ocx - wcx) * ax + (ocy - wcy) * ay
    new_cx = wcx + proj * ax
    new_cy = wcy + proj * ay

    hl, ht = op_len * 0.5, wall_thick * 0.5
    return [
        [new_cx - hl * ax - ht * nx, new_cy - hl * ay - ht * ny],
        [new_cx + hl * ax - ht * nx, new_cy + hl * ay - ht * ny],
        [new_cx + hl * ax + ht * nx, new_cy + hl * ay + ht * ny],
        [new_cx - hl * ax + ht * nx, new_cy - hl * ay + ht * ny],
    ], True


# ── Public entry point ───────────────────────────────────────────────────────
def clean_features(features: list[dict], image_size: tuple[int, int], *, audit=None) -> list[dict]:
    """Return a cleaned-up copy of ``features`` (same dict shape as input).

    Args:
        features:    list of dicts as produced by ``src.infer.vectorize_mask``.
        image_size:  (W, H) in pixels — currently used only for sanity bounds.

    Output is sorted by area descending (matches vectorize_mask convention).
    Optional ``audit(stage, features)`` receives deep-copied stage snapshots.
    This observer does not change cleanup decisions or the returned schema.
    """
    features = [{**f, 'source_geometry': f.get('source_geometry', f['geometry']),
                 'source_id': f.get('source_id', f.get('audit_source_id', f'feature:{i}'))}
                for i, f in enumerate(features)]
    walls, doors, windows, rooms, others = [], [], [], [], []
    def record(stage, buckets, transformed=()):
        if audit is None:
            return
        from copy import deepcopy
        snapshot = []
        for name, bucket in buckets:
            for f, pts in bucket:
                item = deepcopy(f)
                if name in transformed and f.get('repair_status') != 'cell_partition':
                    item['geometry'] = {'type': 'Polygon', 'coordinates': [
                        _close([[float(x), float(y)] for x, y in pts])]}
                    item['area_px'] = float(_polygon_area(pts))
                    if item['class_id'] == _CLS_WALL:
                        _, (long_side, short_side), _ = _min_area_rect_angle(pts)
                        straight = len(pts) == 4 and _polygon_area(pts) / max(long_side*short_side, 1) > .95
                        item['repair_status'] = 'straight' if straight else 'retained_irregular'
                snapshot.append(item)
        snapshot.sort(key=lambda f: f.get('area_px', 0), reverse=True)
        audit(stage, snapshot)

    # ── Step 1: split + drop tiny ─────────────────────────────────────────────
    for f in features:
        cls = f["class_id"]
        if cls in _CLS_ROOM_SET:
            f = {**f, 'source_geometry': f.get('source_geometry', f['geometry'])}
        if cls == _CLS_BG:
            continue
        coords = _ring(f["geometry"]["coordinates"][0])
        if len(coords) < 3:
            continue
        area = float(f.get("area_px") or _polygon_area(coords))
        min_a = _MIN_AREA.get(cls)
        if cls in (_CLS_WALL, _CLS_DOOR, _CLS_WINDOW) and "vectorize_min_area_px" in f:
            min_a = min(min_a, max(0., float(f["vectorize_min_area_px"])))
        if min_a is not None and area < min_a:
            continue
        # Rectangle fitting and ring-only snapping cannot preserve cutouts.
        # Abstain for these features instead of filling correctly predicted space.
        if cls != _CLS_WALL and len(f["geometry"]["coordinates"]) > 1:
            others.append((f, coords))
            continue
        if cls == _CLS_WALL:
            walls.append((f, coords))
        elif cls == _CLS_DOOR:
            doors.append((f, coords))
        elif cls == _CLS_WINDOW:
            windows.append((f, coords))
        elif cls in _CLS_ROOM_SET:
            f = {**f, 'source_geometry': f.get('source_geometry', f['geometry'])}
            rooms.append((f, coords))
        else:
            others.append((f, coords))

    rest = [('doors', doors), ('windows', windows), ('rooms', rooms), ('others', others)]
    record('filter_small_or_invalid', [('walls', walls), *rest])
    # ── Step 2: fit supported local runs, then guard local adjustments ──
    from src.wall_runs import supported_snap
    from src.wall_graph_fit import fit_walls  # graph fit, baseline fallback; FP_WALL_FIT=baseline to disable
    cleaned_walls = []
    for f, pts in walls:
        cleaned_walls.extend((f, piece) for piece in fit_walls(f['geometry'], image_size[1]))
    record('wall_split_and_rectify', [('walls', cleaned_walls), *rest], ('walls',))

    # Guard each proposed run edit independently. One rejected adjustment must
    # not revert the entire connected network to a jagged unsplit polygon.
    def accept_supported(proposals):
        return [(f, proposed if len(original)==4 and supported_snap(original, proposed) else original)
                for (f, original), proposed in zip(cleaned_walls, proposals)]
    cleaned_walls = accept_supported(_manhattan_snap_walls([w for _, w in cleaned_walls], tol=WALL_GRID_SNAP_TOL))
    record('wall_grid_snap', [('walls', cleaned_walls), *rest], ('walls',))
    cleaned_walls = accept_supported(_close_wall_corners([w for _, w in cleaned_walls]))
    record('wall_corner_extension', [('walls', cleaned_walls), *rest], ('walls',))
    # Runs already have parallel edges; do not independently snap their four
    # vertices again, which can collapse narrow walls or change their thickness.
    record('wall_grid_resnap', [('walls', cleaned_walls), *rest], ('walls',))

    wall_polys = [w for _, w in cleaned_walls]
    gx, gy = _build_wall_grid(wall_polys)

    # Fit openings against original predictions and locally reconstructed runs.
    from src import opening_constraints
    from src.opening_constraints import repair_openings
    wall_features = []
    for i, (f, pts) in enumerate(cleaned_walls):
        wall_features.append({**f, 'wall_run_id': f'wall:{i}', 'geometry': {
            'type': 'Polygon', 'coordinates': [_close([[float(x), float(y)] for x,y in pts])]}})
    cleaned_walls = [(f, _ring(f['geometry']['coordinates'][0])) for f in wall_features]
    if opening_constraints.enabled():
        repaired_openings = repair_openings([f for f,_ in windows+doors], wall_features, image_size)
    else:  # FP_OPENING_FIT=baseline: raw openings, no host/gap fit
        repaired_openings = [opening_constraints.retain_unfitted(f) for f,_ in windows+doors]
    cleaned_windows = [(f, _ring(f['geometry']['coordinates'][0])) for f in repaired_openings if f['class_id']==_CLS_WINDOW]
    cleaned_doors = [(f, _ring(f['geometry']['coordinates'][0])) for f in repaired_openings if f['class_id']==_CLS_DOOR]
    record('window_host_and_gap_fit', [('walls', cleaned_walls), ('doors', doors),
        ('windows', cleaned_windows), ('rooms', rooms), ('others', others)], ('walls','windows'))
    record('door_host_and_gap_fit', [('walls', cleaned_walls), ('doors', cleaned_doors),
        ('windows', cleaned_windows), ('rooms', rooms), ('others', others)], ('walls','windows','doors'))

    # ── Step 5: rooms ────────────────────────────────────────────────────────
    from src import room_partition
    cleaned_rooms = []
    if room_partition.enabled():
        # Rebuild rooms as cells of the cleaned wall network labelled from the
        # predictions (see src/room_partition.py). Holes and labels come from
        # the raw predictions, so rooms with cutouts no longer bypass cleanup.
        from shapely.geometry import Polygon as _Poly
        def solid(points):
            p = _Poly(points)
            return p if p.is_valid else p.buffer(0)
        room_inputs = [f for f in features if f['class_id'] in _CLS_ROOM_SET and len(_ring(f['geometry']['coordinates'][0])) >= 3]
        others = [(f, c) for f, c in others if f['class_id'] not in _CLS_ROOM_SET]
        t_wall = room_partition.wall_thickness([solid(w) for w in wall_polys if len(w) >= 3], 0.)
        for f in room_partition.partition_rooms(
                room_inputs, [solid(w) for w in wall_polys if len(w) >= 3],
                [solid(o) for _, o in cleaned_doors+cleaned_windows if len(o) >= 3],
                image_size, t_wall=t_wall or None):
            cleaned_rooms.append((f, _ring(f['geometry']['coordinates'][0])))
    else:
        for f, pts in rooms:
            original_area = _polygon_area(pts)
            reg = _regularize_room(pts, gx, gy, wall_polys=wall_polys)
            # Revert unsupported room edits instead of filling its bounding box.
            from shapely.geometry import Polygon
            original, proposed = Polygon(pts), Polygon(reg)
            if (not proposed.is_valid or proposed.area < .8*original_area
                    or proposed.area > 1.2*original_area
                    or proposed.difference(original.buffer(2)).area > .05*original_area):
                reg = pts
            cleaned_rooms.append((f, reg))
    record('room_regularization', [('walls', cleaned_walls), ('doors', cleaned_doors),
        ('windows', cleaned_windows), ('rooms', cleaned_rooms), ('others', others)],
        ('walls', 'windows', 'doors', 'rooms'))

    # ── Step 6: rebuild output features ──────────────────────────────────────
    out: list[dict] = []
    for bucket in (cleaned_walls, cleaned_doors, cleaned_windows, cleaned_rooms):
        for f, pts in bucket:
            new_f = dict(f)
            if f.get('repair_status') == 'cell_partition':
                out.append(new_f)  # exact geometry (with holes) from the partition
                continue
            new_f["geometry"] = {
                "type": "Polygon",
                "coordinates": [_close([[float(p[0]), float(p[1])] for p in pts])],
            }
            new_f["area_px"] = float(_polygon_area(pts))
            if f['class_id'] == _CLS_WALL:
                _, (long_side, short_side), _ = _min_area_rect_angle(pts)
                straight = len(pts) == 4 and _polygon_area(pts) / max(long_side*short_side, 1) > .95
                new_f['repair_status'] = 'straight' if straight else 'retained_irregular'
            out.append(new_f)
    for f, _ in others:
        out.append(f)

    from src.geometry_constraints import enforce_planar_constraints
    out = enforce_planar_constraints(out, image_size)
    from src.room_constraints import regularize_room_boundaries
    out = regularize_room_boundaries(out, image_size)
    # Zero-width wall residue (src/wall_slivers.py) is dropped last: every earlier stage, including
    # room-boundary regularisation, sees it exactly as before, so nothing else changes.
    from src.wall_slivers import drop_wall_slivers
    out = drop_wall_slivers(out)
    if audit is not None:
        from copy import deepcopy
        audit('planar_constraints', deepcopy(out))
    return out
