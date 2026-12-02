"""GeoDataFrame-based floorplan regularization.

Takes a GeoDataFrame of raw, messy floorplan polygons (walls / rooms / windows /
doors) and returns a cleaned-up GeoDataFrame whose geometry obeys the rules a
real architectural drawing would:

    1. Walls / windows / doors are clean rectangles (axis-aligned *or* rotated).
       A wall whose minimum rotated rectangle does not fit tightly is treated
       as curved and replaced by a chain of small straight rectangles.
    2. Room boundaries consist of straight line segments only. Jaggies are
       removed with Douglas-Peucker; near-axis-aligned rooms are forced fully
       rectilinear; non-orthogonal straight edges (e.g. a 30 degree wall) are
       preserved.
    3. Rooms are snapped onto the wall envelope using ``shapely.ops.snap``, so
       a room edge sitting near a wall ends up flush against it without gaps
       or tiny overlaps.

Input:  GeoDataFrame with columns ``class_name`` ("wall" | "room" | "window" |
        "door") and ``geometry`` (shapely Polygons, pixel space, origin TL).
Output: same schema, with regularised geometry and any features that fail
        sanity (windows/doors with no nearby wall, sub-threshold areas) dropped.
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import geopandas as gpd
import pandas as pd
from shapely.affinity import rotate as sh_rotate
from shapely.geometry import (
    LineString,
    MultiPolygon,
    Polygon,
    box as sh_box,
)
from shapely.ops import snap as sh_snap, unary_union


# ── Tunables (px space) ──────────────────────────────────────────────────────
MIN_AREA = {"wall": 60.0, "window": 80.0, "door": 80.0}

WALL_AXIS_TOL_DEG       = 10.0   # walls within this of H/V are forced axis-aligned
WALL_FILL_RATIO_OK      = 0.80   # mrr fill ratio above which wall stays as one piece
WALL_MAX_PIECES         = 10     # cap on pieces produced by curved-wall slicing
WALL_MIN_PIECE_LEN_PX   = 6.0    # drop slices shorter than this

WALL_MANHATTAN_TOL_PX   = 6.0    # cluster wall coords within this for Manhattan snap
WALL_CORNER_REACH       = 1.6    # x wall thickness — search radius for corner snap
GRID_CLUSTER_TOL_PX     = 4.0    # cluster spacing when building the room snap grid

OPENING_GRID_SNAP_PX    = 8.0    # window/door endpoints snap to grid within this
WINDOW_WALL_MAX_DIST_PX = 20.0   # drop windows farther than this from any wall
DOOR_WALL_MAX_DIST_PX   = 25.0

ROOM_SIMPLIFY_EPS_FRAC  = 0.015  # Douglas-Peucker tolerance as fraction of perimeter
ROOM_GRID_SNAP_PX       = 12.0   # snap room vertices to wall grid within this
ROOM_WALL_SNAP_PX       = 14.0   # shapely snap distance: room boundary -> wall boundary
ROOM_WALL_BUFFER_PX     = 0.5    # tiny inflate on wall union before snap (numerics)
ROOM_MIN_EDGE_LEN_PX    = 6.0
ROOM_COLLINEAR_EPS_PX   = 1.5
ROOM_RECTILINEAR_TOL_DEG = 8.0


# ── Geometry helpers ─────────────────────────────────────────────────────────
def _ring(poly: Polygon) -> list[tuple[float, float]]:
    """Open ring (no duplicated last vertex)."""
    coords = list(poly.exterior.coords)
    if len(coords) > 1 and coords[0] == coords[-1]:
        coords = coords[:-1]
    return coords


def _angle_off_axis(deg: float) -> float:
    """Smallest angular distance (deg) between ``deg`` and either 0 or 90 deg."""
    a = deg % 90.0
    return min(a, 90.0 - a)


def _mrr_long_axis(poly: Polygon) -> tuple[float, float, float, float]:
    """(cx, cy, long_len, angle_deg) of the polygon's minimum rotated rectangle.

    Angle is the orientation of the long side, measured from +x, in [0, 180).
    """
    mrr = poly.minimum_rotated_rectangle
    coords = list(mrr.exterior.coords)[:-1]      # 4 unique corners, CCW or CW
    edge_lens = [
        math.hypot(coords[(i + 1) % 4][0] - coords[i][0],
                   coords[(i + 1) % 4][1] - coords[i][1])
        for i in range(4)
    ]
    long_idx = max(range(4), key=lambda i: edge_lens[i])
    p1, p2 = coords[long_idx], coords[(long_idx + 1) % 4]
    angle = math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0])) % 180.0
    cx, cy = poly.centroid.x, poly.centroid.y
    return cx, cy, edge_lens[long_idx], angle


def _axis_aligned_rect_poly(poly: Polygon) -> Polygon:
    minx, miny, maxx, maxy = poly.bounds
    return sh_box(minx, miny, maxx, maxy)


def _cluster_values(values: Iterable[float], tol: float) -> list[float]:
    """1-D agglomerative clustering: merge consecutive sorted values within ``tol``,
    return cluster centroids. Used to build the wall grid."""
    vals = sorted(values)
    if not vals:
        return []
    clusters = [[vals[0]]]
    for v in vals[1:]:
        if v - clusters[-1][-1] <= tol:
            clusters[-1].append(v)
        else:
            clusters.append([v])
    return [sum(c) / len(c) for c in clusters]


def _snap_value(v: float, grid: list[float], tol: float) -> float:
    if not grid:
        return v
    nearest = min(grid, key=lambda g: abs(g - v))
    return nearest if abs(nearest - v) <= tol else v


# ── Walls ────────────────────────────────────────────────────────────────────
def _split_curved_wall(poly: Polygon) -> list[Polygon]:
    """If the wall fits its MRR tightly, keep it as one rectangle.
    Otherwise rotate so the long axis is horizontal, slice into N vertical
    slabs, and replace each slice with its own MRR. Curved or kinked walls
    therefore become a chain of small straight rectangles.
    """
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty or poly.area <= 1.0:
        return []

    mrr = poly.minimum_rotated_rectangle
    if mrr.is_empty or mrr.area <= 1.0:
        return [poly]

    fill = poly.area / mrr.area
    cx, cy, long_len, angle = _mrr_long_axis(poly)
    short_len = mrr.area / max(long_len, 1e-6)

    # Single clean rectangle.
    if fill >= WALL_FILL_RATIO_OK or short_len < 1e-3 or long_len < 1e-3:
        return [mrr]

    # Pieces ~ aspect ratio / 1.5, clamped.
    n = max(2, min(WALL_MAX_PIECES, int(round(long_len / max(short_len * 1.5, 1.0)))))

    rot = sh_rotate(poly, -angle, origin=(cx, cy))
    minx, miny, maxx, maxy = rot.bounds
    span = maxx - minx
    if span <= 0:
        return [mrr]

    pieces: list[Polygon] = []
    for i in range(n):
        slab = sh_box(
            minx + (i / n) * span, miny - 1.0,
            minx + ((i + 1) / n) * span, maxy + 1.0,
        )
        chunk = rot.intersection(slab)
        if chunk.is_empty or chunk.area < 1.0:
            continue
        chunk = sh_rotate(chunk, angle, origin=(cx, cy))
        for sub in (chunk.geoms if isinstance(chunk, MultiPolygon) else [chunk]):
            if sub.is_empty or sub.area < 1.0:
                continue
            sub_mrr = sub.minimum_rotated_rectangle
            _, _, sub_long, _ = _mrr_long_axis(sub_mrr)
            if sub_long < WALL_MIN_PIECE_LEN_PX:
                continue
            pieces.append(sub_mrr)
    return pieces or [mrr]


def _rectify_wall(poly: Polygon) -> Polygon:
    """MRR, then snap to axis-aligned if within WALL_AXIS_TOL_DEG of H/V."""
    _, _, _, angle = _mrr_long_axis(poly)
    if _angle_off_axis(angle) <= WALL_AXIS_TOL_DEG:
        return _axis_aligned_rect_poly(poly)
    return poly.minimum_rotated_rectangle


def _is_axis_aligned_rect(poly: Polygon, fill_min: float = 0.85) -> bool:
    minx, miny, maxx, maxy = poly.bounds
    bbox_area = max((maxx - minx) * (maxy - miny), 1.0)
    return poly.area / bbox_area > fill_min


def _manhattan_snap_walls(walls: list[Polygon]) -> list[Polygon]:
    """Cluster the x and y coordinates of every axis-aligned wall together and
    snap each wall's vertices to the cluster centres. Connected walls then
    share *exact* coordinates instead of approximately-equal ones — this is
    what kills the hair-thin gaps at T-junctions. Inclined walls are left
    untouched (they don't share an axis with anyone)."""
    xs, ys = [], []
    for w in walls:
        if not _is_axis_aligned_rect(w):
            continue
        for x, y in _ring(w):
            xs.append(x)
            ys.append(y)
    gx = _cluster_values(xs, WALL_MANHATTAN_TOL_PX)
    gy = _cluster_values(ys, WALL_MANHATTAN_TOL_PX)

    out = []
    for w in walls:
        if _is_axis_aligned_rect(w):
            snapped = [
                (_snap_value(x, gx, WALL_MANHATTAN_TOL_PX),
                 _snap_value(y, gy, WALL_MANHATTAN_TOL_PX))
                for x, y in _ring(w)
            ]
            out.append(Polygon(snapped))
        else:
            out.append(w)
    return out


def _close_wall_corners(walls: list[Polygon]) -> list[Polygon]:
    """Extend each axis-aligned wall's short ends so they land flush on any
    perpendicular wall whose extent overlaps the end. The reach is set to a
    multiple of the median wall thickness — far enough to bridge predicted
    gaps but short enough to ignore unrelated walls.
    """
    if not walls:
        return walls

    bboxes = [w.bounds for w in walls]
    is_h = [(b[2] - b[0]) >= (b[3] - b[1]) for b in bboxes]      # long horizontally
    thicks = [min(b[2] - b[0], b[3] - b[1]) for b in bboxes]
    reach = (sum(thicks) / len(thicks)) * WALL_CORNER_REACH if thicks else 0.0

    out: list[Polygon] = []
    for i, (xi_min, yi_min, xi_max, yi_max) in enumerate(bboxes):
        if not _is_axis_aligned_rect(walls[i]):
            out.append(walls[i])
            continue

        new_x_min, new_x_max = xi_min, xi_max
        new_y_min, new_y_max = yi_min, yi_max

        for j, (xj_min, yj_min, xj_max, yj_max) in enumerate(bboxes):
            if j == i or not _is_axis_aligned_rect(walls[j]):
                continue
            if is_h[i]:
                # Extend left/right to vertical walls overlapping in y.
                if is_h[j]:
                    continue
                if not (yi_min <= yj_max and yj_min <= yi_max):
                    continue
                if xj_min - reach <= xi_min <= xj_max + reach:
                    new_x_min = min(new_x_min, xj_min)
                if xj_min - reach <= xi_max <= xj_max + reach:
                    new_x_max = max(new_x_max, xj_max)
            else:
                # Extend top/bottom to horizontal walls overlapping in x.
                if not is_h[j]:
                    continue
                if not (xi_min <= xj_max and xj_min <= xi_max):
                    continue
                if yj_min - reach <= yi_min <= yj_max + reach:
                    new_y_min = min(new_y_min, yj_min)
                if yj_min - reach <= yi_max <= yj_max + reach:
                    new_y_max = max(new_y_max, yj_max)

        out.append(sh_box(new_x_min, new_y_min, new_x_max, new_y_max))
    return out


def regularize_walls(walls_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Clean walls end to end: drop tiny → split curved → rectify → Manhattan
    snap → close corners → Manhattan snap once more (lock the grid)."""
    if walls_gdf.empty:
        return walls_gdf.copy()

    rows = []
    for _, row in walls_gdf.iterrows():
        if not isinstance(row.geometry, Polygon) or row.geometry.area < MIN_AREA["wall"]:
            continue
        for piece in _split_curved_wall(row.geometry):
            rect = _rectify_wall(piece)
            if rect.is_empty:
                continue
            new_row = row.copy()
            new_row.geometry = rect
            rows.append(new_row)

    if not rows:
        return walls_gdf.iloc[0:0].copy()

    out = gpd.GeoDataFrame(rows, columns=walls_gdf.columns, crs=walls_gdf.crs)
    geoms = list(out.geometry)
    geoms = _manhattan_snap_walls(geoms)
    geoms = _close_wall_corners(geoms)
    geoms = _manhattan_snap_walls(geoms)
    out.geometry = geoms
    return out


# ── Openings (windows / doors) ───────────────────────────────────────────────
def _align_opening_to_wall(
    opening: Polygon, walls: list[Polygon], max_dist: float,
) -> Polygon | None:
    """Build a rectangle whose long side equals the opening's predicted length,
    short side equals the parent wall's thickness, and orientation matches the
    parent wall. Centre is the projection of the opening's centroid onto the
    wall's centerline — guarantees the opening sits exactly on the wall.

    Returns ``None`` if no wall is within ``max_dist`` of the opening, in which
    case the opening should be dropped (it was likely a false positive).
    """
    if not walls:
        return None

    # Nearest wall by polygon-to-polygon distance.
    best, best_d = None, math.inf
    for w in walls:
        d = opening.distance(w)
        if d < best_d:
            best, best_d = w, d
    if best is None or best_d > max_dist:
        return None

    wcx, wcy, wall_long, wall_angle = _mrr_long_axis(best)
    wall_thick = best.area / max(wall_long, 1e-6)

    _, _, op_long, _ = _mrr_long_axis(opening)
    if op_long < 1e-3 or wall_thick < 1e-3:
        return None

    rad = math.radians(wall_angle)
    ax, ay = math.cos(rad), math.sin(rad)         # along-wall axis
    nx, ny = -ay, ax                              # perpendicular

    ocx, ocy = opening.centroid.x, opening.centroid.y
    proj = (ocx - wcx) * ax + (ocy - wcy) * ay    # signed dist along wall
    cx, cy = wcx + proj * ax, wcy + proj * ay

    hl, ht = op_long / 2, wall_thick / 2
    return Polygon([
        (cx - hl * ax - ht * nx, cy - hl * ay - ht * ny),
        (cx + hl * ax - ht * nx, cy + hl * ay - ht * ny),
        (cx + hl * ax + ht * nx, cy + hl * ay + ht * ny),
        (cx - hl * ax + ht * nx, cy - hl * ay + ht * ny),
    ])


def _build_wall_grid(walls: list[Polygon]) -> tuple[list[float], list[float]]:
    """X and Y coordinate grids drawn from axis-aligned walls only — used to
    snap room/opening vertices to common gridlines."""
    xs, ys = [], []
    for w in walls:
        if not _is_axis_aligned_rect(w):
            continue
        minx, miny, maxx, maxy = w.bounds
        xs += [minx, maxx]
        ys += [miny, maxy]
    return (
        _cluster_values(xs, GRID_CLUSTER_TOL_PX),
        _cluster_values(ys, GRID_CLUSTER_TOL_PX),
    )


def _snap_polygon_to_grid(poly: Polygon, gx, gy, tol: float) -> Polygon:
    snapped = [
        (_snap_value(x, gx, tol), _snap_value(y, gy, tol))
        for x, y in _ring(poly)
    ]
    return Polygon(snapped)


def regularize_openings(
    gdf: gpd.GeoDataFrame, walls: list[Polygon], max_dist: float,
    min_area: float,
) -> gpd.GeoDataFrame:
    if gdf.empty:
        return gdf.copy()
    gx, gy = _build_wall_grid(walls)

    rows = []
    for _, row in gdf.iterrows():
        if not isinstance(row.geometry, Polygon) or row.geometry.area < min_area:
            continue
        rect = _align_opening_to_wall(row.geometry, walls, max_dist)
        if rect is None or rect.is_empty:
            continue
        rect = _snap_polygon_to_grid(rect, gx, gy, OPENING_GRID_SNAP_PX)
        new_row = row.copy()
        new_row.geometry = rect
        rows.append(new_row)

    if not rows:
        return gdf.iloc[0:0].copy()
    return gpd.GeoDataFrame(rows, columns=gdf.columns, crs=gdf.crs)


# ── Rooms ────────────────────────────────────────────────────────────────────
def _drop_short_edges(coords: list[tuple[float, float]], min_len: float) -> list:
    if len(coords) < 4:
        return coords
    out = [coords[0]]
    for p in coords[1:]:
        if math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) >= min_len:
            out.append(p)
    if len(out) >= 4 and math.hypot(out[0][0] - out[-1][0],
                                    out[0][1] - out[-1][1]) < min_len:
        out.pop()
    return out


def _drop_collinear(coords: list[tuple[float, float]], eps: float) -> list:
    if len(coords) < 4:
        return coords
    n = len(coords)
    keep = []
    for i in range(n):
        p0, p1, p2 = coords[(i - 1) % n], coords[i], coords[(i + 1) % n]
        ax, ay = p1[0] - p0[0], p1[1] - p0[1]
        bx, by = p2[0] - p1[0], p2[1] - p1[1]
        cross = abs(ax * by - ay * bx)
        seg = max(math.hypot(ax, ay), math.hypot(bx, by), 1.0)
        if cross / seg > eps:                # not collinear -> keep vertex
            keep.append(p1)
    return keep if len(keep) >= 3 else coords


def _is_rectilinear(coords: list[tuple[float, float]], tol_deg: float) -> bool:
    """True iff every edge is within tol_deg of horizontal or vertical."""
    n = len(coords)
    if n < 4:
        return False
    for i in range(n):
        x1, y1 = coords[i]
        x2, y2 = coords[(i + 1) % n]
        dx, dy = x2 - x1, y2 - y1
        if dx == 0 and dy == 0:
            continue
        ang = math.degrees(math.atan2(abs(dy), abs(dx)))
        if min(ang, 90.0 - ang) > tol_deg:
            return False
    return True


def _force_rectilinear(coords: list[tuple[float, float]]) -> list:
    """Two-pass relaxation: for each edge, average the off-axis coordinate of
    its two endpoints. Two passes converges for typical room shapes. We only
    call this once we already know the polygon is *near* rectilinear, so we
    don't accidentally squash inclined edges.
    """
    n = len(coords)
    if n < 4:
        return coords
    out = [list(p) for p in coords]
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
    return [tuple(p) for p in out]


def _snap_room_to_walls(room: Polygon, walls_union) -> Polygon:
    """Snap room boundary onto the wall envelope's boundary using shapely.

    shapely.ops.snap moves any vertex of ``room`` within ``ROOM_WALL_SNAP_PX``
    of the target boundary onto it. This works for inclined walls too — the
    target is the union's full boundary, not an axis-aligned grid. The buffer
    on the wall union absorbs floating-point quirks at T-junctions.
    """
    if walls_union is None or walls_union.is_empty:
        return room
    target = walls_union.boundary
    snapped = sh_snap(room, target, ROOM_WALL_SNAP_PX)
    if snapped.is_empty or not snapped.is_valid:
        return room
    if isinstance(snapped, MultiPolygon):
        snapped = max(snapped.geoms, key=lambda g: g.area)
    if not isinstance(snapped, Polygon):
        return room
    if snapped.area < 0.5 * room.area:        # snap collapsed the shape
        return room
    return snapped


def _regularize_room_geom(
    poly: Polygon, gx, gy, walls_union,
) -> Polygon:
    """Simplify (Douglas-Peucker) → grid snap → wall-envelope snap →
    optionally force rectilinear → drop short edges + collinear vertices.

    DP-simplify uses an epsilon proportional to perimeter (1.5%) so big rooms
    tolerate more deviation than tiny ones — empirically this kills jaggies
    without eating real corners.
    """
    if poly.area < 1.0:
        return poly
    eps = max(ROOM_SIMPLIFY_EPS_FRAC * poly.length, 1.0)
    simp = poly.simplify(eps, preserve_topology=True)
    if not isinstance(simp, Polygon) or simp.is_empty:
        simp = poly

    coords = _ring(simp)
    coords = [
        (_snap_value(x, gx, ROOM_GRID_SNAP_PX),
         _snap_value(y, gy, ROOM_GRID_SNAP_PX))
        for x, y in coords
    ]
    snapped = Polygon(coords) if len(coords) >= 3 else simp
    if not snapped.is_valid:
        snapped = snapped.buffer(0)
        if not isinstance(snapped, Polygon):
            return _axis_aligned_rect_poly(poly)

    snapped = _snap_room_to_walls(snapped, walls_union)
    coords = _ring(snapped)

    if _is_rectilinear(coords, ROOM_RECTILINEAR_TOL_DEG):
        coords = _force_rectilinear(coords)
        coords = [
            (_snap_value(x, gx, ROOM_GRID_SNAP_PX),
             _snap_value(y, gy, ROOM_GRID_SNAP_PX))
            for x, y in coords
        ]

    coords = _drop_short_edges(coords, ROOM_MIN_EDGE_LEN_PX)
    coords = _drop_collinear(coords, ROOM_COLLINEAR_EPS_PX)
    if len(coords) < 3:
        return _axis_aligned_rect_poly(poly)

    out = Polygon(coords)
    if not out.is_valid:
        out = out.buffer(0)
    if not isinstance(out, Polygon) or out.is_empty:
        return _axis_aligned_rect_poly(poly)
    if out.area < 0.5 * poly.area:                 # too aggressive — fall back
        return _axis_aligned_rect_poly(poly)
    return out


def regularize_rooms(
    rooms_gdf: gpd.GeoDataFrame, walls: list[Polygon],
) -> gpd.GeoDataFrame:
    if rooms_gdf.empty:
        return rooms_gdf.copy()

    gx, gy = _build_wall_grid(walls)
    walls_union = unary_union(walls) if walls else None
    if walls_union is not None and not walls_union.is_empty and ROOM_WALL_BUFFER_PX > 0:
        walls_union = walls_union.buffer(ROOM_WALL_BUFFER_PX, join_style=2)

    rows = []
    for _, row in rooms_gdf.iterrows():
        if not isinstance(row.geometry, Polygon) or row.geometry.is_empty:
            continue
        new_row = row.copy()
        new_row.geometry = _regularize_room_geom(row.geometry, gx, gy, walls_union)
        rows.append(new_row)

    return gpd.GeoDataFrame(rows, columns=rooms_gdf.columns, crs=rooms_gdf.crs)


# ── Public entry point ───────────────────────────────────────────────────────
def regularize_floorplan(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Regularize a floorplan GeoDataFrame.

    Expects a ``class_name`` column with values from {"wall", "room", "window",
    "door"} (rows with other class names are passed through unchanged) and a
    ``geometry`` column of shapely Polygons.

    Order matters: walls are cleaned first because rooms snap to them and
    openings (windows/doors) inherit their orientation from the parent wall.
    """
    if "class_name" not in gdf.columns:
        raise ValueError("Input GeoDataFrame must have a 'class_name' column.")
    if "geometry" not in gdf.columns:
        raise ValueError("Input GeoDataFrame must have a 'geometry' column.")

    is_wall   = gdf["class_name"] == "wall"
    is_room   = gdf["class_name"] == "room"
    is_window = gdf["class_name"] == "window"
    is_door   = gdf["class_name"] == "door"
    is_other  = ~(is_wall | is_room | is_window | is_door)

    # 1. Walls — drives everything downstream.
    walls = regularize_walls(gdf[is_wall])
    wall_polys = [g for g in walls.geometry if isinstance(g, Polygon) and not g.is_empty]

    # 2. Openings — orientation + thickness inherited from parent wall.
    windows = regularize_openings(
        gdf[is_window], wall_polys, WINDOW_WALL_MAX_DIST_PX, MIN_AREA["window"],
    )
    doors = regularize_openings(
        gdf[is_door], wall_polys, DOOR_WALL_MAX_DIST_PX, MIN_AREA["door"],
    )

    # 3. Rooms — snap to wall envelope.
    rooms = regularize_rooms(gdf[is_room], wall_polys)

    # 4. Pass-through anything we don't know how to clean (annotations, etc.).
    others = gdf[is_other].copy()

    out = pd.concat([walls, doors, windows, rooms, others], ignore_index=True)
    out = gpd.GeoDataFrame(out, geometry="geometry", crs=gdf.crs)
    out["area_px"] = out.geometry.area
    out = out.sort_values("area_px", ascending=False).reset_index(drop=True)
    return out
