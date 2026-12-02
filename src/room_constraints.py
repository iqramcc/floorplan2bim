"""Bounded room-boundary simplification with explicit geometric evidence guards.

This changes polygon detail only. It never changes room labels or invents a
rectangle from a room bounding box. Obstacles and neighbouring room interiors
are protected, including Undefined spaces.
"""
from copy import deepcopy

from shapely.geometry import mapping, shape
from shapely import union_all
from shapely.ops import unary_union

ROOMS = {1, 2, 3, 4, 5, 6, 10}
STRUCTURES = {7, 8, 9}


def _vertices(poly):
    return sum(len(r.coords)-1 for r in [poly.exterior, *poly.interiors])


def regularize_room_boundaries(features, image_size, *, max_deviation_px=None):
    """Return copied features, simplifying only supported room boundaries.

    Default displacement budget is 1 pixel at 512px and at most 2 pixels. Each
    accepted edit preserves component/hole count, changes at most 3% of area,
    stays within that Hausdorff bound, and does not increase obstacle overlap.
    Existing conflicts remain visible for the reconciliation/review stage.
    """
    output = deepcopy(features)
    base = min(2., max(.5, max(image_size)/512.))
    if max_deviation_px is not None:
        base = max(0., float(max_deviation_px))
    geoms = []
    for feature in output:
        try:
            geom = shape(feature['geometry'])
        except (ValueError, KeyError, TypeError):
            geom = None
        geoms.append(geom)
    original_geoms = list(geoms)
    protected = [i for i, f in enumerate(output) if f['class_id'] in ROOMS | STRUCTURES
                 and geoms[i] is not None and geoms[i].is_valid]
    for i, feature in enumerate(output):
        original = geoms[i]
        if (feature['class_id'] not in ROOMS or original is None or not original.is_valid
                or original.geom_type != 'Polygon' or original.area <= 0):
            continue
        budget = min(base, .03 * original.area**.5)
        if budget <= 0:
            continue
        # Use both original and already simplified neighbours. The former is
        # semantic evidence; the latter prevents order-dependent collisions.
        neighbours = [g for j in protected if j != i for g in (original_geoms[j], geoms[j])]
        # Rotated runs can meet at numerically indistinguishable edges. Use
        # a micro-pixel overlay grid to node those intersections robustly.
        obstacles = union_all(neighbours, grid_size=1e-6) if neighbours else None
        before_count = _vertices(original)
        best = original
        for fraction in (1., .75, .5, .25):
            proposal = original.simplify(budget*fraction, preserve_topology=True)
            if obstacles is not None and not obstacles.is_empty:
                # Remove only NEW incursion. Do not hide pre-existing conflicts.
                intrusion = proposal.difference(original).intersection(obstacles)
                if not intrusion.is_empty:
                    proposal = proposal.difference(intrusion)
            if (proposal.geom_type != 'Polygon' or not proposal.is_valid
                    or proposal.is_empty or len(proposal.interiors) != len(original.interiors)):
                continue
            if _vertices(proposal) >= _vertices(best):
                continue
            deviation = original.boundary.hausdorff_distance(proposal.boundary)
            changed = original.symmetric_difference(proposal).area
            if deviation > budget+1e-7 or changed > .03*original.area:
                continue
            # Original mask support is retained as an independent check when
            # supplied. Do not worsen agreement by more than the same 3% budget.
            source = feature.get('source_geometry')
            if source:
                support = shape(source)
                if support.is_valid and (proposal.symmetric_difference(support).area
                        - original.symmetric_difference(support).area > .03*original.area):
                    continue
            best = proposal
        if best is not original:
            feature['geometry'] = mapping(best)
            feature['area_px'] = float(best.area)
            feature['boundary_regularization'] = {
                'vertices_before': before_count, 'vertices_after': _vertices(best),
                'max_displacement_px': float(original.boundary.hausdorff_distance(best.boundary)),
                'changed_area_px': float(original.symmetric_difference(best).area),
                'budget_px': float(budget),
            }
            geoms[i] = best
    return output
