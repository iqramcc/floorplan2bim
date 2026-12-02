"""Conservative planar ownership after local geometric repairs.

Only supported openings cut visible wall footprints. Original wall envelopes are
kept for 3-D export, where openings have heights and must leave lintels/sills.
Ambiguous conflicts stay visible and receive explicit review issues.
"""
from copy import deepcopy

from shapely.geometry import GeometryCollection, mapping, shape
from shapely.ops import unary_union

WALL = 7
OPENINGS = {8, 9}
ROOMS = {1, 2, 3, 4, 5, 6, 10}
_EPS = 1e-7


def _issue(feature, issue):
    issues = feature.setdefault('constraint_issues', [])
    if issue not in issues:
        issues.append(issue)
    feature['needs_review'] = True
    feature['review_required'] = True


def _parts(geometry):
    if geometry.geom_type == 'Polygon':
        if geometry.area > _EPS:
            yield geometry
    elif hasattr(geometry, 'geoms'):
        for part in geometry.geoms:
            yield from _parts(part)


def _emit(feature, geometry):
    parts = list(_parts(geometry))
    for i, part in enumerate(parts):
        result = deepcopy(feature)
        result['geometry'] = mapping(part)
        result['area_px'] = float(part.area)
        if len(parts) > 1:
            result['constraint_part'] = i
        yield result


def _restore_supported_rooms(records):
    """Undo ambiguous room regularization using disjoint neural footprints.

    Reverting one room can expose a conflict with another regularized neighbour,
    so propagate until stable. Never choose a class by area or iteration order.
    """
    room_indices = [i for i, (f, _) in enumerate(records) if f['class_id'] in ROOMS]
    source = {}
    for i in room_indices:
        feature, _ = records[i]
        if not feature.get('source_geometry'):
            continue
        try:
            geom = shape(feature['source_geometry'])
        except (TypeError, ValueError):
            continue
        if geom.is_valid and not geom.is_empty and geom.geom_type in {'Polygon', 'MultiPolygon'}:
            source[i] = geom
    reverted = set()
    for _ in range(len(room_indices)):
        pending = set()
        for pos, i in enumerate(room_indices):
            for j in room_indices[:pos]:
                if records[i][1].intersection(records[j][1]).area <= _EPS:
                    continue
                if i in source and j in source and source[i].intersection(source[j]).area <= _EPS:
                    pending.update((i, j))
        pending -= reverted
        if not pending:
            break
        for i in pending:
            feature, proposed = records[i]
            feature['room_repair_status'] = 'reverted_to_semantic_support'
            feature['room_repair_reverted_px'] = float(proposed.symmetric_difference(source[i]).area)
            records[i] = (feature, source[i])
        reverted.update(pending)
    return records


def _restore_conflicting_openings(records):
    """Reject fits that consume another opening's disjoint semantic support.

    A fitted doorway cannot erase a window classification. Revert ambiguous
    fits to their neural footprints and request review rather than assigning
    overlapping pixels by class priority or cutting a malformed rectangle.
    """
    indices = [i for i, (f, _) in enumerate(records) if f['class_id'] in OPENINGS]
    source = {}
    for i in indices:
        raw = records[i][0].get('source_geometry')
        if raw:
            geom = shape(raw)
            if geom.is_valid and not geom.is_empty and geom.geom_type in {'Polygon', 'MultiPolygon'}:
                source[i] = geom
    reverted = set()
    for _ in indices:
        pending = set()
        for pos, i in enumerate(indices):
            for j in indices[:pos]:
                if records[i][1].intersection(records[j][1]).area <= 1.:
                    continue
                if i in source and j in source and source[i].intersection(source[j]).area <= _EPS:
                    pending.update((i, j))
        pending -= reverted
        if not pending:
            break
        for i in pending:
            feature, fitted = records[i]
            if not fitted.equals(source[i]):
                feature['repair_status'] = 'unattached'
                feature['repair_reason'] = 'Fitted opening conflicts with another semantic opening; original support retained'
                feature['opening_repair_reverted_px'] = float(fitted.symmetric_difference(source[i]).area)
                feature.pop('opening_host', None)
                if feature.get('shape_fit_status') in {'source_rectangle', 'host_rectangle'}:
                    feature['shape_fit_status'] = 'rejected_conflict'
                    feature['shape_fit_reason'] = 'Shape fit reverted to preserve another opening'
                _issue(feature, 'opening_fit_reverted')
            records[i] = (feature, source[i])
        reverted.update(pending)
    return records


def enforce_planar_constraints(features, image_size):
    """Return copied polygon features with bounded, explicit overlap resolution.

    Structural footprints take precedence over room interiors. Supported opening
    rectangles take precedence over wall material, but conflicting openings are
    flagged and left intact rather than arbitrarily choosing a semantic class.
    Coincident wall material is owned by the first wall; fully redundant wall
    records survive in ``merged_features`` metadata on that owner. Invalid or
    completely occluded nonduplicate geometry remains visible for review.
    """
    width, height = image_size
    records, unhandled = [], []
    for original in features:
        feature = deepcopy(original)
        try:
            geom = shape(feature['geometry'])
        except (KeyError, TypeError, ValueError):
            _issue(feature, 'invalid_geometry')
            unhandled.append(feature)
            continue
        if not geom.is_valid or geom.is_empty or geom.geom_type not in {'Polygon', 'MultiPolygon'}:
            _issue(feature, 'invalid_geometry')
            unhandled.append(feature)
            continue
        minx, miny, maxx, maxy = geom.bounds
        if minx < 0 or miny < 0 or maxx > width or maxy > height:
            _issue(feature, 'outside_image_bounds')
        records.append((feature, geom))

    records = _restore_supported_rooms(records)
    records = _restore_conflicting_openings(records)
    openings = [(f, g) for f, g in records if f['class_id'] in OPENINGS]
    conflicts = set()
    for i, (feature, geom) in enumerate(openings):
        for j in range(i):
            other, other_geom = openings[j]
            if geom.intersection(other_geom).area > 1.0:
                # Sub-pixel corner contact is not evidence to reject two full
                # otherwise supported apertures (native pixel area tolerance).
                _issue(feature, 'opening_overlap')
                _issue(other, 'opening_overlap')
                conflicts.update((i, j))
    accepted_cuts = []
    for i, (feature, geom) in enumerate(openings):
        status = feature.get('repair_status', '')
        if status in {'aligned', 'aligned_gap'} and i not in conflicts:
            accepted_cuts.append(geom)
        elif status not in {'aligned', 'aligned_gap'}:
            _issue(feature, 'unattached_opening')
            # Unresolved openings retain their original semantic footprint.
            # A repaired wall must not overwrite those observed pixels merely
            # because a reliable jamb pair could not be inferred. This does
            # not certify a host: export still requires an accepted assignment.
            source = feature.get('source_geometry')
            if source is not None:
                original = shape(source)
                if original.is_valid and original.equals(geom):
                    accepted_cuts.append(original)
                    feature['planar_ownership'] = 'original_opening_support'
                elif feature.get('shape_fit_status') == 'source_rectangle' and i not in conflicts:
                    from src.opening_constraints import source_rectangle_supported
                    if source_rectangle_supported(original, geom, image_size):
                        # A bounded outline fit owns its 2D semantic footprint;
                        # this does not establish a host or permit an IFC void.
                        accepted_cuts.append(geom)
                        feature['planar_ownership'] = 'regularized_opening_support'
    cuts = unary_union(accepted_cuts) if accepted_cuts else GeometryCollection()

    # Retain individual runs for editing/export; assign shared junction material
    # once instead of unioning an entire floor into a difficult network polygon.
    walls = []
    occupied = GeometryCollection()
    for feature, geom in records:
        if feature['class_id'] != WALL:
            continue
        owned = geom.difference(occupied)
        if owned.area <= _EPS:
            # The geometry really is represented already. Preserve its metadata.
            if walls:
                owner = max(walls, key=lambda pair: pair[1].intersection(geom).area)[0]
                owner.setdefault('merged_features', []).append(deepcopy(feature))
            continue
        feature['host_geometry'] = deepcopy(feature.get('host_geometry', feature['geometry']))
        visible = owned.difference(cuts)
        if visible.area <= _EPS:
            # A wholly removed wall may be a false host, not a valid portal.
            _issue(feature, 'wall_fully_covered_by_opening')
            visible = owned
        if geom.difference(owned).area > _EPS:
            feature['overlap_resolved_px'] = float(geom.area - owned.area)
        walls.append((feature, visible))
        occupied = unary_union([occupied, owned])

    wall_union = unary_union([g for _, g in walls]) if walls else GeometryCollection()
    for feature, geom in openings:
        for wall_feature, wall_geom in walls:
            if geom.intersection(wall_geom).area <= 1.:
                continue
            _issue(feature, 'unresolved_wall_overlap')
            _issue(wall_feature, 'unresolved_opening_overlap')
            # Retained material contradicts an accepted void. Keep both shapes
            # visible, but invalidate the host claim for scene/IFC consumers.
            if feature.get('repair_status') in {'aligned', 'aligned_gap'}:
                feature['rejected_repair_status'] = feature['repair_status']
                feature['repair_status'] = 'unattached'
                feature['repair_reason'] = 'Opening conflicts with retained wall material'
                if 'opening_host' in feature:
                    feature['rejected_opening_host'] = feature.pop('opening_host')
    occupied_structural = unary_union([wall_union, *[g for _, g in openings]])
    result = []
    for feature, geom in walls + openings:
        result.extend(_emit(feature, geom))
    for feature, geom in records:
        cls = feature['class_id']
        if cls == WALL or cls in OPENINGS:
            continue
        if cls in ROOMS:
            remaining = geom.difference(occupied_structural)
            if remaining.area <= _EPS:
                _issue(feature, 'room_fully_covered_by_structure')
            else:
                removed = geom.area - remaining.area
                if removed > _EPS:
                    feature['overlap_resolved_px'] = float(removed)
                    # Large conflicts are not merely numerical boundary drift.
                    if removed > .2 * geom.area:
                        _issue(feature, 'large_room_structure_conflict')
                geom = remaining
        result.extend(_emit(feature, geom))
    # Room-room ownership is semantically ambiguous: retain both and report it.
    rooms = [(f, shape(f['geometry'])) for f in result if f['class_id'] in ROOMS]
    for i, (feature, geom) in enumerate(rooms):
        for other, other_geom in rooms[:i]:
            if geom.intersection(other_geom).area > _EPS:
                _issue(feature, 'room_overlap')
                _issue(other, 'room_overlap')
    result.extend(unhandled)
    return sorted(result, key=lambda f: f.get('area_px', 0), reverse=True)
