"""Native-pixel semantic scores; absent-in-both classes are undefined."""
import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree


def evaluate(prediction, truth, tolerance_px=2):
    p, g = np.asarray(prediction), np.asarray(truth)
    if p.shape != g.shape or p.ndim != 2: raise ValueError('equal native 2D masks required')
    if p.min()<0 or g.min()<0 or p.max()>10 or g.max()>10: raise ValueError('invalid taxonomy')
    ious={}; boundary={}
    for c in range(11):
        a,b=p==c,g==c; union=np.count_nonzero(a|b)
        ious[str(c)]=float(np.count_nonzero(a&b)/union) if union else None
        if not union: boundary[str(c)]=None;continue
        x=a & ~binary_erosion(a,border_value=0);y=b & ~binary_erosion(b,border_value=0)
        if not x.any() or not y.any(): boundary[str(c)]=0.;continue
        xp,yp=np.argwhere(x),np.argwhere(y)
        precision=float((cKDTree(yp).query(xp,distance_upper_bound=tolerance_px+1e-9)[0]<=tolerance_px).mean())
        recall=float((cKDTree(xp).query(yp,distance_upper_bound=tolerance_px+1e-9)[0]<=tolerance_px).mean())
        boundary[str(c)]=2*precision*recall/(precision+recall) if precision+recall else 0.
    return {'miou':float(np.mean([v for v in ious.values() if v is not None])), 'class_iou':ious,
            'boundary_f':float(np.mean([v for v in boundary.values() if v is not None])), 'class_boundary_f':boundary,
            'boundary_tolerance_native_px':tolerance_px, 'absent_class_policy':'exclude absent in both; zero if one side absent'}
