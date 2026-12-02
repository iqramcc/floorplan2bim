"""Bounded constant-thickness line/arc fitting in native pixel coordinates.

Fit shape models, not every contour vertex. Unsupported branches, cutouts and
nonuniform thickness cause abstention. Circular arcs are polygonal approximations
with <=0.25px chord error, not claims of exact CAD geometry.
"""
import numpy as np
from scipy.optimize import least_squares
from shapely.geometry import LineString, Polygon
from shapely.affinity import rotate


def _samples(poly, count=256):
    return np.array([poly.exterior.interpolate(t, normalized=True).coords[0]
                     for t in np.linspace(0, 1, count, endpoint=False)])


def _accept(source, candidate, thickness):
    if candidate.is_empty or not candidate.is_valid or candidate.area <= 0:
        return False
    tolerance = max(.85, min(3., .22 * thickness))
    overlap = source.intersection(candidate).area
    return (overlap / source.area >= .88 and overlap / candidate.area >= .88
            and candidate.difference(source.buffer(tolerance)).area < .002*source.area
            and source.difference(candidate.buffer(tolerance)).area < .002*source.area
            and source.boundary.hausdorff_distance(candidate.boundary) <= tolerance*1.5)


def fit_line(source):
    """Median transverse sections suppress spikes without inflating thickness."""
    rect = np.asarray(source.minimum_rotated_rectangle.exterior.coords)[:4]
    edges = np.roll(rect, -1, axis=0)-rect
    lengths = np.linalg.norm(edges, axis=1)
    if min(lengths) < 1 or max(lengths) < 3*min(lengths):
        return None
    axis = edges[np.argmax(lengths)]/max(lengths)
    angle = np.degrees(np.arctan2(axis[1], axis[0]))
    origin = (source.centroid.x, source.centroid.y)
    local = rotate(source, -angle, origin=origin)
    x0,y0,x1,y1 = local.bounds
    rows = []
    for x in np.linspace(x0+.06*(x1-x0), x1-.06*(x1-x0), 49):
        section = local.intersection(LineString([(x,y0-1),(x,y1+1)]))
        if section.geom_type != 'LineString' or section.length <= 0:
            return None  # multiple bands or a gap must not be boxed
        _, low, _, high = section.bounds
        rows.append((x, (low+high)/2, high-low))
    rows = np.asarray(rows)
    thickness = float(np.median(rows[:,2]))
    centers = rows[:,1]
    x = rows[:,0]-np.mean(rows[:,0])
    fit = least_squares(lambda b: b[0]*x+b[1]-centers,
                        [0.,np.median(centers)], loss='soft_l1', f_scale=.5)
    slope, center = fit.x
    residual = centers-(slope*x+center)
    if (np.quantile(abs(residual), .9) > max(.65, .12*thickness)
            or np.quantile(abs(rows[:,2]-thickness), .9) > max(1.5,.25*thickness)):
        return None
    base = float(np.mean(rows[:,0]))
    normal = np.array([-slope,1.])/np.sqrt(1+slope*slope)
    points = [np.array([xx, center+slope*(xx-base)])+sign*normal*thickness/2
              for xx,sign in [(x0,-1),(x1,-1),(x1,1),(x0,1)]]
    candidate = rotate(Polygon(points), angle, origin=origin)
    if not _accept(source,candidate,thickness):
        return None
    return candidate, dict(kind='line', thickness_px=thickness,
                          angle_deg=float((angle+np.degrees(np.arctan(slope)))%180))


def fit_arc(source):
    """Robust concentric-boundary fit; caps are excluded from radial fitting."""
    pts = _samples(source)
    origin = pts.mean(axis=0)
    p = pts-origin
    # Algebraic circle is only an initializer for geometric robust fitting.
    a = np.column_stack([2*p[:,0],2*p[:,1],np.ones(len(p))])
    initial = np.linalg.lstsq(a,(p*p).sum(axis=1),rcond=None)[0]
    center = initial[:2]
    # Short arcs have biased algebraic fits when both boundaries are mixed.
    # Their transverse midpoints provide a much better centerline initializer.
    rect = np.asarray(source.minimum_rotated_rectangle.exterior.coords)[:4]
    edges = np.roll(rect,-1,axis=0)-rect
    axis = edges[np.argmax(np.linalg.norm(edges,axis=1))]
    angle = float(np.degrees(np.arctan2(axis[1],axis[0])))
    local = rotate(source,-angle,origin=(0,0))
    x0,y0,x1,y1 = local.bounds
    mids = []
    for x in np.linspace(x0+.15*(x1-x0),x1-.15*(x1-x0),33):
        section = local.intersection(LineString([(x,y0-1),(x,y1+1)]))
        if section.geom_type != 'LineString' or section.length <= 0:
            break
        mids.append([x,(section.bounds[1]+section.bounds[3])/2])
    if len(mids) == 33:
        rad = np.radians(angle)
        mids = np.asarray(mids)@np.array([[np.cos(rad),np.sin(rad)],[-np.sin(rad),np.cos(rad)]])-origin
        matrix = np.column_stack([2*mids[:,0],2*mids[:,1],np.ones(len(mids))])
        seed = np.linalg.lstsq(matrix,(mids*mids).sum(axis=1),rcond=None)[0][:2]
        if np.linalg.norm(seed) < 1e5:
            center = seed
    radius = float(np.median(np.linalg.norm(p-center,axis=1)))
    if radius < 5:
        return None
    tangent = np.roll(p,-1,axis=0)-np.roll(p,1,axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent,axis=1)[:,None],1e-8)
    radial = p-center
    radial /= np.maximum(np.linalg.norm(radial,axis=1)[:,None],1e-8)
    keep = abs((tangent*radial).sum(axis=1)) < .55
    if keep.sum() < .65*len(p):
        return None
    selected = p[keep]
    distances = np.linalg.norm(selected-center,axis=1)
    low, high = np.quantile(distances,[.25,.75])
    if high-low < 1:
        return None
    params = np.array([*center,(low+high)/2,(high-low)/2])
    # Reassign inner/outer boundary membership as the shared center improves.
    for _ in range(5):
        d = np.linalg.norm(selected-params[:2],axis=1)
        side = np.where(d < params[2], -1., 1.)
        result = least_squares(lambda v: np.linalg.norm(selected-v[:2],axis=1)-v[2]-side*v[3],
            params, loss='soft_l1', f_scale=.6, max_nfev=100,
            bounds=([-np.inf,-np.inf,1.,.3],[np.inf,np.inf,1e6,1e4]))
        params = result.x
    center, radius, half = params[:2]+origin,float(params[2]),float(params[3])
    thickness = 2*half
    residual = abs(np.linalg.norm(selected-params[:2],axis=1)-radius)-half
    if radius < 3*thickness or np.quantile(abs(residual),.9) > max(.8,.12*thickness):
        return None
    angles = np.sort(np.mod(np.arctan2(pts[:,1]-center[1],pts[:,0]-center[0]),2*np.pi))
    gaps = np.diff(np.r_[angles,angles[0]+2*np.pi])
    gap = int(np.argmax(gaps))
    start = angles[(gap+1)%len(angles)]
    span = 2*np.pi-gaps[gap]
    if not np.radians(25) <= span <= np.radians(300) or radius*span < 4*thickness:
        return None
    # Must have visible curvature; very shallow arcs should fit as lines.
    if radius*(1-np.cos(span/2)) < max(2., .4*thickness):
        return None
    step = 2*np.arccos(max(-1.,1-.25/(radius+half)))
    ts = np.linspace(start,start+span,max(8,int(np.ceil(span/step))+1))
    directions = np.column_stack([np.cos(ts),np.sin(ts)])
    candidate = Polygon(np.concatenate([center+(radius+half)*directions,
                                         (center+(radius-half)*directions)[::-1]]))
    if not _accept(source,candidate,thickness):
        return None
    return candidate, dict(kind='arc',center_px=center.tolist(),radius_px=radius,
                          thickness_px=thickness,start_rad=float(start),sweep_rad=float(span))


def fit_primitive(source):
    if (source.geom_type != 'Polygon' or not source.is_valid or source.interiors
            or source.area < 8):
        return None
    return fit_line(source) or fit_arc(source)
