"""Wall-cell room partition: a room is a cell of the wall network, not a blob.

Predicted room polygons carry label noise at their edges: a thin "Bedroom" strip
along a window inside an Undefined region, a "Living" blob floating in a hall,
background pixels leaving a ragged gap to the wall, and ~40 vertices per room.
This stage rebuilds rooms from structure plus evidence:

1. Cells. The cleaned walls and the door/window rectangles that touch a wall are
   closed (small gaps bridged) and subtracted from the image. Each connected free
   region is a cell whose boundary is the straight wall geometry. A cell can leak
   to the outside through a missed wall, so nothing below relies on a cell being
   closed: unlabelled space is only filled where piece and wall bound it.
2. Evidence. Each predicted room polygon is intersected with each cell.
3. Clean-up per cell. A label piece is weak if it is thinner than two wall
   thicknesses, tiny, an island with no wall contact, or a small irregular blob.
   Weak pieces are absorbed into the neighbour they share most boundary with (or
   dissolve into the unlabelled remainder). Strong pieces survive, so a genuine
   open-plan living/kitchen split is kept. Unlabelled gaps that a piece and a wall
   bound, within FILL_T wall thicknesses of the piece, go to the nearest piece
   (Voronoi on the piece boundaries); anything else stays empty. A cell without
   evidence is dropped.
4. Polygonise. A cell's regions are simplified together (coverage simplification)
   so shared edges stay shared, then cut back so they never overlap a wall. Edges
   shared by two rooms carry the model's label uncertainty and are straightened
   much harder than the wall side.

Everything is in native pixels. FP_ROOM_FIT=baseline disables the stage.
"""
import logging
import os

import numpy as np
import shapely
from shapely import STRtree
from shapely.geometry import MultiPoint, Polygon, box, mapping, shape
from shapely.ops import unary_union, voronoi_diagram

from src import thresholds

log = logging.getLogger(__name__)

GRID = 1/64             # exact in float32 and float64
CLOSE_GAP = thresholds.value('room_partition.CLOSE_GAP', .6,
    'x t: wall gaps up to 2x this are bridged when forming cells')
THIN_R = thresholds.value('room_partition.THIN_R', 1.0,
    'x t: a room piece must hold a disc of this radius, else it is weak')
TINY_T2 = thresholds.value('room_partition.TINY_T2', 9.,
    't^2: room pieces smaller than this are weak')
BLOB_FRACTION = thresholds.value('room_partition.BLOB_FRACTION', .18,
    'share of the cell evidence: an irregular blob is smaller than this ...')
BLOB_SOLIDITY = thresholds.value('room_partition.BLOB_SOLIDITY', .8,
    '... less convex than this ...', high=1.)
BLOB_CONTACT = thresholds.value('room_partition.BLOB_CONTACT', .3,
    '... and with less wall contact (share of perimeter) than this')
ISLAND_FRACTION = thresholds.value('room_partition.ISLAND_FRACTION', .35,
    'share of the cell evidence: a region with ~no wall contact is an island if smaller than this')
ISLAND_CONTACT = thresholds.value('room_partition.ISLAND_CONTACT', .08,
    'wall-contact share of perimeter below which a region has ~no wall contact')
FILL_T = thresholds.value('room_partition.FILL_T', 2.,
    'x t: unlabelled space farther than this from a piece stays empty')
FREE_MAX = thresholds.value('room_partition.FREE_MAX', .3,
    'a gap is filled only if its free (unbounded) edge share is below this')
INTERFACE_T = thresholds.value('room_partition.INTERFACE_T', 1.5,
    'x t: Visvalingam tolerance for edges shared by two rooms')
INTERFACE_AREA = thresholds.value('room_partition.INTERFACE_AREA', .05,
    'share: interface simplification backs off if a room area would move more than this')
FREE_EPS_T = thresholds.value('room_partition.FREE_EPS_T', .5,
    'x t: Douglas-Peucker distance for outline facing no wall and no other room')
FREE_EPS_MODEL_PX = thresholds.value('room_partition.FREE_EPS_MODEL_PX', 1.5,
    'model px: lower bound of that Douglas-Peucker distance (mask is a 512 px grid upscaled by nearest)')
MODEL_INPUT = 512
MIN_CELL_T2 = thresholds.value('room_partition.MIN_CELL_T2', 4.,
    't^2: cells smaller than this are cavities between wall pieces')
HOLE_T2 = thresholds.value('room_partition.HOLE_T2', 6.25,
    't^2: cell islands (columns) smaller than this are filled')


def enabled():
    return os.environ.get('FP_ROOM_FIT', 'partition') != 'baseline'


def _polys(g, min_area=0.):
    if g is None or g.is_empty:
        return []
    if g.geom_type == 'Polygon':
        return [g] if g.area > min_area else []
    return [p for part in getattr(g, 'geoms', []) for p in _polys(part, min_area)]


def _snap(g):
    return shapely.set_precision(g, GRID) if not g.is_empty else g


def _shared(a, b, tol=1.):
    return a.boundary.intersection(b.buffer(tol)).length


def wall_thickness(wall_polys, fallback):
    """Area-weighted median short side of the rectangular wall runs, so long
    structural walls outweigh stubs and window-frame slivers."""
    sides, weights = [], []
    for p in wall_polys:
        rect = np.asarray(p.minimum_rotated_rectangle.exterior.coords)[:4]
        edges = np.linalg.norm(np.roll(rect, -1, axis=0)-rect, axis=1)
        if len(p.exterior.coords) <= 6 and edges.min() > 1:
            sides.append(edges.min())
            weights.append(p.area)
    if not sides:
        return fallback
    order = np.argsort(sides)
    cum = np.cumsum(np.asarray(weights)[order])
    return float(np.asarray(sides)[order][np.searchsorted(cum, cum[-1]/2)])


def _cells(closed, frame, t):
    """Connected free regions of the frame; the flag marks those touching its border."""
    out = []
    minx, miny, maxx, maxy = frame.bounds
    for cell in _polys(frame.difference(closed)):
        holes = [h for h in cell.interiors if Polygon(h).area >= HOLE_T2*t*t]
        cell = Polygon(cell.exterior, holes)
        if cell.area < MIN_CELL_T2*t*t:
            continue
        x0, y0, x1, y1 = cell.bounds
        touches = x0 <= minx+.5 or y0 <= miny+.5 or x1 >= maxx-.5 or y1 >= maxy-.5
        out.append((cell, touches))
    return out


def _absorb_weak(pieces, near_walls, t):
    """pieces: list of [class_id, geometry]. Merge or dissolve weak pieces."""
    evidence = sum(g.area for _, g in pieces)

    def weak(g):
        if g.buffer(-THIN_R*t).is_empty or g.area < TINY_T2*t*t:
            return True
        contact = g.boundary.intersection(near_walls).length/max(g.boundary.length, 1e-9)
        blob = (g.area < BLOB_FRACTION*evidence and g.area/g.convex_hull.area < BLOB_SOLIDITY
                and contact < BLOB_CONTACT)
        island = g.area < ISLAND_FRACTION*evidence and contact < ISLAND_CONTACT
        return blob or island
    while len(pieces) > 1:
        flagged = [i for i, (_, g) in enumerate(pieces) if weak(g)]
        if not flagged:
            break
        i = min(flagged, key=lambda i: pieces[i][1].area)
        _, g = pieces[i]
        length, j = max((_shared(g, q), j) for j, (_, q) in enumerate(pieces) if j != i)
        if length > 1e-6:
            pieces[j][1] = unary_union([pieces[j][1], g])
        pieces.pop(i)  # else: dissolves into the remainder, filled below if bounded
    return pieces


def _fill_remainder(pieces, cell, near_walls, t):
    """Give unlabelled gaps bounded by a piece and a wall to the nearest piece."""
    near = unary_union([g for _, g in pieces])
    remainder = cell.intersection(near.buffer(FILL_T*t, join_style=2)).difference(near)
    bounded = near.buffer(1.).union(near_walls)
    parts = [p for p in _polys(remainder, .5)
             if p.boundary.difference(bounded).length <= FREE_MAX*p.boundary.length]
    if not parts:
        return pieces
    if len(pieces) == 1:
        pieces[0][1] = unary_union([pieces[0][1], *parts])
        return pieces
    step = max(1.5, t/3)
    points, owner = [], []
    for i, (_, g) in enumerate(pieces):
        coords = shapely.get_coordinates(shapely.segmentize(g.boundary, step))
        for c in np.unique(np.round(coords, 3), axis=0):
            points.append(tuple(c))
            owner.append(i)
    gaps = unary_union(parts)
    try:
        cells = voronoi_diagram(MultiPoint(points), envelope=cell.buffer(2*t).envelope)
        tree = STRtree([shapely.Point(p) for p in points])
        owned = [[] for _ in pieces]
        for v in cells.geoms:
            hit = tree.query(v, predicate='contains')
            if len(hit):
                owned[owner[int(hit[0])]].append(v)
        for i, vs in enumerate(owned):
            if vs:
                pieces[i][1] = unary_union([pieces[i][1], gaps.intersection(unary_union(vs))])
    except Exception:
        log.exception('Voronoi fill failed; giving each gap to its longest neighbour')
        for part in parts:
            j = max(range(len(pieces)), key=lambda j: _shared(part, pieces[j][1]))
            pieces[j][1] = unary_union([pieces[j][1], part])
    return pieces


def _straighten_free(geoms, closed, eps):
    """Douglas-Peucker the runs of each outline that touch neither a wall nor
    another room. Wall-contact and shared vertices are pinned, so exact wall
    edges and shared interfaces are untouched. A change that moves more than
    INTERFACE_AREA of a room's area, or breaks validity, is skipped."""
    shapely.prepare(closed)
    out = []
    for i, g in enumerate(geoms):
        if g.geom_type != 'Polygon' or g.is_empty:
            out.append(g)
            continue
        others = unary_union([h.boundary for j, h in enumerate(geoms) if j != i]) if len(geoms) > 1 else None
        rings = []
        for ring in [g.exterior, *g.interiors]:
            c = np.asarray(ring.coords)[:-1]
            pts = shapely.points(c)
            fixed = shapely.dwithin(pts, closed, 1.)
            if others is not None and not others.is_empty:
                fixed |= shapely.dwithin(pts, others, 1e-6)
            if not fixed.any():
                rings.append(np.asarray(Polygon(c).simplify(eps, preserve_topology=True).exterior.coords)[:-1]
                             if Polygon(c).is_valid else c)
                continue
            start = int(np.flatnonzero(fixed)[0])
            c, fixed = np.roll(c, -start, axis=0), np.roll(fixed, -start)
            anchors = list(np.flatnonzero(fixed))+[len(c)]
            kept = []
            for a, b in zip(anchors[:-1], anchors[1:]):
                run = np.vstack([c[a:b], c[b % len(c)]])
                kept.extend(np.asarray(shapely.LineString(run).simplify(eps).coords)[:-1])
            rings.append(np.asarray(kept))
        try:
            new = Polygon(rings[0], [r for r in rings[1:] if len(r) >= 3])
        except ValueError:
            out.append(g)
            continue
        ok = (new.is_valid and not new.is_empty and len(new.interiors) == len(g.interiors)
              and new.symmetric_difference(g).area <= INTERFACE_AREA*g.area)
        out.append(_snap(new) if ok else g)
    return out


def _polygonise(regions, t, eps, closed, model_px):
    """Simplify one cell's regions together so shared edges stay shared, then
    cut back what simplification pushed into a wall.

    Edges shared by two regions have no wall to preserve and carry the model's
    label uncertainty, so they are simplified hard. Coverage simplification is
    Visvalingam-Whyatt (tolerance is sqrt of an area), so a long shallow zigzag
    needs a tolerance of about a wall thickness; it is backed off whenever it would
    move more than INTERFACE_AREA of a region's area.
    """
    geoms = [_snap(g) for _, g in regions]
    if len(geoms) > 1:
        arr = np.array(geoms, dtype=object)
        if shapely.coverage_is_valid(arr).all():
            for scale in (1., .5, .25):
                trial = shapely.coverage_simplify(arr, max(2., scale*INTERFACE_T*t), simplify_boundary=False)
                if all(a.symmetric_difference(b).area <= INTERFACE_AREA*a.area for a, b in zip(arr, trial)):
                    arr = trial
                    break
            geoms = list(shapely.coverage_simplify(arr, eps, simplify_boundary=True))
        else:
            geoms = [g.simplify(eps, preserve_topology=True) for g in geoms]
    else:
        geoms = [geoms[0].simplify(eps, preserve_topology=True)]
    geoms = _straighten_free(geoms, closed, max(1., FREE_EPS_T*t, FREE_EPS_MODEL_PX*model_px))
    return [g.difference(closed) for g in geoms]


def partition_rooms(rooms, walls, openings, image_size, *, t_wall=None):
    """Rebuild rooms as wall cells labelled from the predicted rooms.

    rooms:    feature dicts with class_id, class_label and a (hole-aware) geometry
    walls:    cleaned wall polygons; openings: cleaned door/window polygons
    Returns new room feature dicts: disjoint, never overlapping a wall.
    """
    W, H = image_size
    frame = box(0, 0, W, H)
    wall_union = unary_union(walls) if walls else Polygon()
    t = float(np.clip(t_wall or wall_thickness(walls, .012*max(W, H)), 3., 40.))
    supported = [o for o in openings if not wall_union.is_empty and o.buffer(1.5).intersects(wall_union)]
    obstacles = unary_union([wall_union, *supported])
    gap = CLOSE_GAP*t
    try:
        closed = unary_union([obstacles, obstacles.buffer(gap, join_style=2).buffer(-gap, join_style=2)])
    except shapely.errors.GEOSException:
        # Rare topology failure on near-degenerate obstacle geometry (seen on one oracle plan
        # after the wall hairline fix): retry on the 1/64 px grid instead of aborting cleanup.
        obstacles = shapely.set_precision(shapely.make_valid(obstacles), GRID)
        closed = unary_union([obstacles, obstacles.buffer(gap, join_style=2).buffer(-gap, join_style=2)])
    near_walls = closed.buffer(1.5)

    raw, provenance = [], []
    for f in rooms:
        geom = shape(f['geometry'])
        geom = geom if geom.is_valid else geom.buffer(0)
        if not geom.is_empty:
            raw.append((f['class_id'], f['class_label'], geom))
            provenance.append({k: f[k] for k in ('source_id', 'audit_source_id') if k in f})
    if not raw:
        return []
    tree = STRtree([g for _, _, g in raw])
    labels = {c: name for c, name, _ in raw}

    out = []
    taken = Polygon()
    for cell, touches_border in _cells(closed, frame, t):
        by_class = {}
        for i in tree.query(cell):
            c, _, geom = raw[int(i)]
            by_class.setdefault(c, []).append(cell.intersection(geom))
        pieces = [[c, part] for c, gs in by_class.items() for part in _polys(unary_union(gs), 1.)]
        if not pieces:
            continue  # no evidence that this cell is a room
        pieces = _absorb_weak(pieces, near_walls, t)
        pieces = _fill_remainder(pieces, cell, near_walls, t)
        merged = {}
        for c, p in pieces:
            merged.setdefault(c, []).append(p)
        regions = [(c, part) for c, gs in merged.items() for part in _polys(unary_union(gs), 1.)
                   if part.area >= MIN_CELL_T2*t*t or len(merged) == 1]
        if not regions:
            continue
        geoms = _polygonise(regions, t, max(1., .1*t), closed, max(W, H)/MODEL_INPUT)
        for (c, _), geom in zip(regions, geoms):
            for part in _polys(geom.difference(taken), 1.):
                taken = taken.union(part)
                overlap = [(part.intersection(g).area, n, k) for n, (k, _, g) in enumerate(raw)
                           if g.intersects(part)]
                same = [g for k, _, g in raw if k == c and g.intersects(part)]
                predicted = part.intersection(unary_union(same)).area if same else 0.
                # Credit the output to the raw polygon it mostly came from (same
                # label first), so provenance and audit can follow each source.
                best = max(overlap, key=lambda o: (o[2] == c, o[0]))[1] if overlap else None
                out.append({
                    'class_id': c, 'class_label': labels[c], 'geometry': mapping(part),
                    'area_px': float(part.area),
                    'source_geometry': mapping(unary_union(same)) if same else mapping(part),
                    'repair_status': 'cell_partition',
                    **(provenance[best] if best is not None else {}),
                    'room_partition': {'touches_border': touches_border,
                                       'predicted_area_px': float(predicted),
                                       'filled_px': float(part.area-predicted)}})
    return out
