"""Revalidate deliberately edited apertures against the current editor scene."""
from copy import deepcopy
from math import hypot

from shapely.geometry import Polygon, shape

from src.host_support import opening_host_support


def revalidate_edited_openings(payload):
    """Copy canonical payload and reassess edited openings without moving them.

    Only ``manually_edited`` and ``host_changed`` entries are eligible. Unchanged
    unresolved predictions retain their review flags. Acceptance requires a
    near-rectangular footprint, independent current host evidence, and no other
    opening conflict. This is geometric validation, not semantic relabeling.
    """
    result = deepcopy(payload)
    walls, wall_indices = [], []
    for index, entry in enumerate(result.get('walls', [])):
        geom = shape(entry['host_geometry']) if entry.get('host_geometry') else Polygon(entry['polygon'])
        for part in getattr(geom, 'geoms', [geom]):
            if part.geom_type == 'Polygon' and part.is_valid and not part.is_empty:
                if any(part.equals(existing) for existing in walls):
                    continue
                walls.append(part)
                wall_indices.append(index)
    openings = result.get('doors', []) + result.get('windows', [])
    geometries = [Polygon(entry['polygon']) for entry in openings]
    for i, entry in enumerate(openings):
        if entry.get('repair_status') not in {'manually_edited', 'host_changed'}:
            continue
        aperture = geometries[i]
        reason = None
        support = opening_host_support(aperture, walls)
        rectangle = aperture.minimum_rotated_rectangle
        if (not aperture.is_valid or aperture.is_empty or rectangle.area <= 0
                or aperture.area / rectangle.area < .95):
            reason = 'Edited opening must be a supported rectangular aperture'
        elif any(aperture.intersection(other).area > 1. for j, other in enumerate(geometries) if j != i):
            reason = 'Edited opening overlaps another opening'
        elif not support['accepted']:
            reason = 'Edited opening has no covering host or two supported jamb faces'
        elif support['covered_host_indices']:
            host = support['covered_host_indices'][0]
            if any(j != host and aperture.intersection(wall).area > 1.
                   for j, wall in enumerate(walls)):
                reason = 'Edited opening crosses conflicting wall material'
        if reason:
            entry.update(support_status='unresolved', needs_review=True, review_required=True,
                         repair_reason=reason, editor_validation='rejected')
            entry.pop('opening_host', None)
            entry['constraint_issues'] = sorted(set(entry.get('constraint_issues', []) + ['edited_opening_unsupported']))
            continue
        covered = support['covered_host_indices']
        indices = [covered[0]] if covered else list(support['pairs'][0])
        pts = list(rectangle.exterior.coords)[:4]
        edges = [(pts[(j+1)%4][0]-p[0], pts[(j+1)%4][1]-p[1]) for j,p in enumerate(pts)]
        lengths = [hypot(x,y) for x,y in edges]
        longest = max(range(4), key=lambda j:lengths[j])
        axis = [v/lengths[longest] for v in edges[longest]]
        entry.update(repair_status='aligned' if covered else 'aligned_gap',
                     support_status='accepted', needs_review=False, review_required=False,
                     constraint_issues=[], editor_validation='accepted',
                     repair_reason='Edited aperture validated against current wall geometry',
                     opening_host=dict(wall_indices=[wall_indices[j] for j in indices],
                                       axis=axis, thickness_px=min(lengths), fitted_to_gap=not bool(covered)))
    return result
