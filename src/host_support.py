"""Shared geometric evidence required to construct an opening's 3D host.

All coordinates and tolerance use the caller's units. Scene coordinates are
pixels; IFC callers multiply PIXEL_CONTACT_TOLERANCE by their pixel scale.
Point contact with a jagged jamb is not full aperture-face support.
"""
from shapely.geometry import LineString
from shapely.ops import unary_union

PIXEL_CONTACT_TOLERANCE = 1e-5


def opening_host_support(aperture, walls, *, tolerance=PIXEL_CONTACT_TOLERANCE):
    """Validate full coverage or two independently supported transverse faces.

    Returns indices into ``walls``, not persistent entity identifiers. A full
    host covers at least 95% of the aperture. A missing host strip requires
    at least 70% contact along BOTH jamb faces, distinct supporting walls, and
    at most 5% contradictory wall material crossing the aperture footprint.
    """
    result = dict(accepted=False, covered_host_indices=[], pairs=[], face_coverage=[0.,0.],
                  crossing_fraction=0.)
    if aperture.is_empty or not aperture.is_valid or aperture.geom_type!='Polygon' or aperture.area<=0:
        return result
    valid = [(i,w) for i,w in enumerate(walls) if not w.is_empty and w.is_valid]
    covered = [i for i,w in valid if w.intersection(aperture).area >= .95*aperture.area]
    result['covered_host_indices'] = covered
    if covered:
        result['accepted'] = True
        return result
    coordinates = list(aperture.minimum_rotated_rectangle.exterior.coords)[:4]
    edges = [LineString([coordinates[i],coordinates[(i+1)%4]]) for i in range(4)]
    faces = sorted(edges,key=lambda edge:edge.length)[:2]
    supports=[]
    for k,face in enumerate(faces):
        coverage = [(i,min(1.,face.intersection(w.buffer(tolerance)).length/max(face.length,1e-12)))
                    for i,w in valid]
        result['face_coverage'][k] = max((fraction for _,fraction in coverage),default=0.)
        supports.append([i for i,fraction in coverage if fraction>=.7])
    result['pairs'] = [(i,j) for i in supports[0] for j in supports[1] if i!=j]
    result['crossing_fraction'] = unary_union([w for _,w in valid]).intersection(aperture).area/aperture.area
    result['accepted'] = bool(result['pairs']) and result['crossing_fraction']<=.05
    return result
