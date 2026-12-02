"""Zero-width wall residue: detection and removal.

Subtracting one float-noisy footprint from another (`source.difference(covered)` in the
wall fitters, `geom.difference(occupied)` in the planar ownership stage, opening cuts) leaves strips
whose width is float error, e.g. a wall edge at x=2539.0000045 against a neighbour's at
x=2539, 16 px long: area ~7e-5 px^2, width ~5e-6 px. Such a strip is not a wall. It is
valid geometry, so no validity gate catches it, but it exports as a degenerate IfcWall
extrusion (profile area ~1e-9 m^2) and fails the `walls_nondegenerate` compliance checks.

A polygon is a sliver when the short edge of its minimum rotated rectangle is below
``MIN_WIDTH`` (1e-2 px) *and* its area is below ``MAX_AREA`` (1 px^2, = 1e-4 m^2 at the
export scale). Fitted run edges lie on a 1/64 px grid and real walls are >= ~1 px wide with
tens to thousands of px^2 (smallest kept wall component: 60 px^2), so both bounds sit orders
of magnitude from any wall. The widest residue seen (val plans, 262 polygons) is 3e-3 px, the
largest 0.12 px^2 (a 45 px long strip). Removing a sliver changes the wall area by less than
``MAX_AREA`` px^2 per polygon.

The filter is applied once, as the very last step of `cleanup.clean_features`
(`drop_wall_slivers`), not inside the fitters or the planar stage. Dropping a residue earlier
shifts list indices (`wall_run_id`, `opening_host.wall_indices`) and perturbs the room partition
and room-boundary regularisation, which read the walls as obstacles (measured on saved plans:
up to ~800 px^2 of room area in baseline-fit plans, 325 px^2 with a planar-stage filter).
Filtering last leaves every other record byte-identical; with no sliver present the output
list is returned unchanged.
"""
from shapely.geometry import shape

from src import thresholds

MIN_WIDTH = thresholds.value('wall_slivers.MIN_WIDTH', 1e-2,
                             'px: a wall polygon whose minimum rotated rectangle is narrower is float residue, '
                             'not a wall (same value as the compliance payload check)')
MAX_AREA = thresholds.value('wall_slivers.MAX_AREA', 1.,
                            'px^2: only polygons below this area are removed as slivers (bounds what a removal can move)')


def short_edge(polygon):
    """Short edge of the minimum rotated rectangle (0 for a point/line-like polygon)."""
    rect = polygon.minimum_rotated_rectangle
    if rect.geom_type != 'Polygon':
        return 0.
    c = list(rect.exterior.coords)
    return min(((c[k+1][0]-c[k][0])**2 + (c[k+1][1]-c[k][1])**2)**.5 for k in range(2))


def is_sliver(polygon):
    """True for a zero-width remainder: area < MAX_AREA and short edge < MIN_WIDTH."""
    if polygon.is_empty:
        return True
    if polygon.area >= MAX_AREA:  # cheap exit: real walls never get here
        return False
    return short_edge(polygon) < MIN_WIDTH


WALL = 7


def _is_sliver_feature(feature):
    if feature.get('class_id') != WALL:
        return False
    geometry = shape(feature['geometry'])
    parts = list(geometry.geoms) if hasattr(geometry, 'geoms') else [geometry]
    return all(is_sliver(part) for part in parts)


def drop_wall_slivers(features):
    """Return `features` without wall records that are zero-width residue (same list if none)."""
    kept = [f for f in features if not _is_sliver_feature(f)]
    return features if len(kept) == len(features) else kept
