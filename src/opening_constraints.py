"""Fit openings to supported wall axes and explicitly bounded wall gaps.

Pixel tolerances are conservative geometric heuristics, not calibrated scores.
Unresolved predictions remain visible with review metadata.
"""
from copy import deepcopy
import math
import os
import numpy as np
from shapely.geometry import Polygon, LineString, shape, mapping

from src import thresholds

# Hand-set tolerances (px are native pixels; `pixel` below scales them with image size).
JAMB_REACH_FRAC = thresholds.value('opening_constraints.JAMB_REACH_FRAC', .12,
    'x opening length: how far a jamb face may sit from the predicted opening end')
SOURCE_COVERAGE = thresholds.value('opening_constraints.SOURCE_COVERAGE', .88,
    'share of the predicted opening that a regularised rectangle must cover', high=1.)
SOURCE_IOU = thresholds.value('opening_constraints.SOURCE_IOU', .80,
    'IoU between a regularised rectangle and the predicted opening', high=1.)
SOURCE_BOUNDARY_PX = thresholds.value('opening_constraints.SOURCE_BOUNDARY_PX', 2.25,
    'model px: Hausdorff bound between a regularised rectangle and the prediction')
SOURCE_SOLIDITY = thresholds.value('opening_constraints.SOURCE_SOLIDITY', .55,
    'area / minimum-rotated-rectangle area a prediction needs to be regularised to a rectangle', high=1.)
MAX_THICKNESS_FRAC = thresholds.value('opening_constraints.MAX_THICKNESS_FRAC', .08,
    'x min(image side): thickest opening that may be regularised')
CROSS_SIZE_FRAC = thresholds.value('opening_constraints.CROSS_SIZE_FRAC', .12,
    'x min(image side): a prediction wider across than max(6 t, this) is a room-sized blob, not an opening')
GAP_MAX_FRAC = thresholds.value('opening_constraints.GAP_MAX_FRAC', .4,
    'x max(image side): longest wall gap that a flank pair may bound as one opening')
GAP_ENDPOINT_FRAC = thresholds.value('opening_constraints.GAP_ENDPOINT_FRAC', .55,
    'x predicted span: how far the predicted ends may sit from the flank-bounded gap ends')
HOST_COVERAGE = thresholds.value('opening_constraints.HOST_COVERAGE', .65,
    'share of the predicted span a single host wall must cover to host it alone', high=1.)


def enabled():
    """FP_OPENING_FIT=baseline keeps raw openings and skips host/gap fitting (ablation)."""
    return os.environ.get('FP_OPENING_FIT', 'fit') != 'baseline'


def retain_unfitted(feature):
    """Raw opening with explicit abstention metadata, for the opening-fit ablation.

    Geometry is left exactly as predicted. No host is claimed, so the scene model
    and the IFC exporter treat the opening as unattached, as they do when the fit
    itself abstains.
    """
    result = deepcopy(feature)
    result.setdefault('source_geometry', deepcopy(feature['geometry']))
    result.update(shape_fit_status='source_retained', repair_status='unattached',
                  review_required=True, repair_reason='Opening fit disabled (FP_OPENING_FIT=baseline)')
    result.pop('opening_host', None)
    return result


def _descriptor(feature, index):
    polygon = shape(feature['geometry'])
    if not polygon.is_valid:
        polygon = polygon.buffer(0)
    rect = polygon.minimum_rotated_rectangle
    if rect.geom_type != 'Polygon' or rect.area <= 1e-6:
        return None
    points = np.asarray(rect.exterior.coords)[:4]
    edges = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(edges, axis=1)
    long = int(np.argmax(lengths))
    thickness = float(min(lengths))
    if thickness <= .1 or lengths[long] < 2 * thickness or polygon.area / rect.area < .85:
        return None
    axis = edges[long] / lengths[long]
    # Canonical direction makes endpoint comparisons deterministic.
    if axis[0] < -1e-8 or (abs(axis[0]) < 1e-8 and axis[1] < 0):
        axis = -axis
    return dict(index=index, polygon=polygon, points=points, axis=axis,
                normal=np.array([-axis[1], axis[0]]), thickness=thickness)


def _rectangle(axis, normal, low, high, center, thickness):
    return Polygon([axis * t + normal * n for t, n in [
        (low, center-thickness/2), (high, center-thickness/2),
        (high, center+thickness/2), (low, center+thickness/2)]])


def _jamb_candidate(polygon, own_axis, own_lengths, wall_features, image_size):
    """Use actual transverse jamb faces, including perpendicular corner walls.

    A long wall's short end and a corner wall can both bound a gap. Restrict this
    fallback to a thin or compact aperture prediction with evidence at BOTH ends;
    a perpendicular wall through the middle is never a host for the opening.
    """
    long, short = float(max(own_lengths)), float(min(own_lengths))
    if short <= .1 or long < 1.2 * short or polygon.area / max(long*short, 1) < .60:
        return None
    # Short windows can be nearly square in coarse masks. Permit those only
    # at local wall thickness scale; wide area blobs still cannot use jambs.
    if long < 2.5 * short and short > max(8., .04 * min(image_size)):
        return None
    axis = own_axis.copy()
    if axis[0] < -1e-8 or (abs(axis[0]) < 1e-8 and axis[1] < 0): axis = -axis
    normal = np.array([-axis[1], axis[0]])
    points = np.asarray(polygon.exterior.coords)[:-1]
    lo, hi = float(min(points @ axis)), float(max(points @ axis))
    center = float(np.array([polygon.centroid.x, polygon.centroid.y]) @ normal)
    pixel = max(1., max(image_size) / 512.)
    reach = max(2*pixel, JAMB_REACH_FRAC*long)
    band = _rectangle(axis, normal, lo-reach, hi+reach, center, short*.8)
    left, right = [], []
    def supported_endpoint(wall, endpoint, direction):
        # Contour extrema may be isolated stair-step pixels. Move only a small
        # distance into that jamb to the first cross-section with real face
        # support, rather than treating point contact as a complete jamb.
        inset = min(2*pixel, JAMB_REACH_FRAC*long)
        probes = [endpoint + direction * delta for delta in np.linspace(0,inset,17)]
        for t in probes:
            face = LineString([axis*t + normal*(center-short/2),
                               axis*t + normal*(center+short/2)])
            if face.intersection(wall.buffer(1e-5)).length >= .7*short:
                return t
        return None
    for index, feature in enumerate(wall_features):
        wall = shape(feature['geometry'])
        if not wall.is_valid: wall = wall.buffer(0)
        clipped = wall.intersection(band)
        if clipped.is_empty: continue
        for part in getattr(clipped, 'geoms', [clipped]):
            if part.geom_type != 'Polygon' or part.area < .1: continue
            pts = np.asarray(part.exterior.coords)[:-1]
            low, high = float(min(pts @ axis)), float(max(pts @ axis))
            coverage = float(max(pts @ normal)-min(pts @ normal))
            if coverage < .7*short: continue
            if abs(high-lo) <= reach and high < (lo+hi)/2:
                supported = supported_endpoint(wall, high, -1)
                if supported is not None and abs(supported-lo) <= reach:
                    left.append((abs(supported-lo), supported, index))
            if abs(low-hi) <= reach and low > (lo+hi)/2:
                supported = supported_endpoint(wall, low, 1)
                if supported is not None and abs(supported-hi) <= reach:
                    right.append((abs(supported-hi), supported, index))
    if not left or not right: return None
    _, gaplo, li = min(left)
    _, gaphi, ri = min(right)
    if li == ri or gaphi-gaplo < .7*long: return None
    fitted = _rectangle(axis,normal,gaplo,gaphi,center,short)
    # A crossing wall in the proposed aperture contradicts this interpretation.
    middle = _rectangle(axis,normal,gaplo+pixel,gaphi-pixel,center,short*.8)
    if any(shape(f['geometry']).buffer(0).intersection(middle).area > max(1., .015*middle.area)
           for f in wall_features): return None
    return (0, .75+(abs(gaplo-lo)+abs(gaphi-hi))/long, fitted,
            {'axis':axis}, [li,ri], short)


def source_rectangle_supported(source, fitted, image_size):
    """Check source-only outline evidence; this does NOT certify a wall host."""
    if (source.geom_type!='Polygon' or fitted.geom_type!='Polygon' or
            source.interiors or fitted.interiors or not source.is_valid or not fitted.is_valid or
            source.area<=0 or fitted.area<=0):
        return False
    envelope=source.minimum_rotated_rectangle
    pts=np.asarray(envelope.exterior.coords)[:4]
    lengths=np.linalg.norm(np.roll(pts,-1,axis=0)-pts,axis=1)
    length,thickness=float(max(lengths)),float(min(lengths))
    if (thickness<=.1 or length<1.2*thickness or thickness>MAX_THICKNESS_FRAC*min(image_size) or
            source.area/envelope.area<SOURCE_SOLIDITY):
        return False
    if len(fitted.exterior.coords)!=5 or fitted.area/fitted.minimum_rotated_rectangle.area<.999999:
        return False
    overlap=fitted.intersection(source).area
    pixel=max(1.,max(image_size)/512.)
    return (overlap/source.area>=SOURCE_COVERAGE and overlap/fitted.union(source).area>=SOURCE_IOU and
            fitted.boundary.hausdorff_distance(source.boundary)<=SOURCE_BOUNDARY_PX*pixel)


def _source_rectangle(polygon, image_size, wall_shapes, other_openings):
    """Bounded outline regularization, independent of opening host acceptance."""
    if polygon.geom_type != 'Polygon' or polygon.interiors or not polygon.is_valid:
        return None
    rectangle = polygon.minimum_rotated_rectangle
    if rectangle.geom_type != 'Polygon' or rectangle.area <= 0:
        return None
    corners = np.asarray(rectangle.exterior.coords)[:4]
    edges = np.roll(corners,-1,axis=0)-corners
    lengths = np.linalg.norm(edges,axis=1)
    length, thickness = float(max(lengths)),float(min(lengths))
    if thickness<=.1 or length<1.2*thickness or thickness>MAX_THICKNESS_FRAC*min(image_size):
        return None
    if polygon.area/rectangle.area < SOURCE_SOLIDITY:
        return None
    axis = edges[np.argmax(lengths)]/length
    normal = np.array([-axis[1],axis[0]])
    along,across = corners@axis,corners@normal
    lo,hi,low,high = min(along),max(along),min(across),max(across)
    pixel = max(1.,max(image_size)/512.)
    tolerance = SOURCE_BOUNDARY_PX*pixel
    candidates=[]
    from src.primitive_fit import fit_line
    robust_line = fit_line(polygon)
    if robust_line is not None:
        fit = robust_line[0]
        added = fit.difference(polygon)
        if (source_rectangle_supported(polygon,fit,image_size)
                and not any(added.intersection(w).area>max(.5,.05*fit.area) for w in wall_shapes)
                and not any(fit.intersection(other).area>max(1.,polygon.intersection(other).area+.01*other.area)
                            for other in other_openings)):
            overlap=fit.intersection(polygon).area
            candidates.append((overlap/fit.union(polygon).area,overlap/polygon.area,fit))
    # Fit a small set of nearby orientations and offsets so one staircase
    # protrusion does not determine the entire rectangle's axis/thickness.
    source_pts=np.asarray(polygon.exterior.coords)[:-1]
    base_angle=math.atan2(axis[1],axis[0])
    for delta in (-10.,-5.,0.,5.,10.):
        angle=base_angle+math.radians(delta)
        ax=np.array([math.cos(angle),math.sin(angle)])
        no=np.array([-ax[1],ax[0]])
        tang,trans=source_pts@ax,source_pts@no
        lower,upper=min(tang),max(tang)
        mid=(min(trans)+max(trans))/2
        width=max(trans)-min(trans)
        for trim_t in (0., .5*pixel, pixel):
            for trim_n in (0., .5*pixel, pixel, 1.5*pixel):
                if 2*trim_n>=width or 2*trim_t>=upper-lower:
                    continue
                for shift_t in (-.5*pixel,0.,.5*pixel):
                    for shift_n in (-pixel,-.5*pixel,0.,.5*pixel,pixel):
                        fit=_rectangle(ax,no,lower+trim_t+shift_t,upper-trim_t+shift_t,
                                       mid+shift_n,width-2*trim_n)
                        overlap=fit.intersection(polygon).area
                        coverage=overlap/polygon.area
                        iou=overlap/fit.union(polygon).area
                        if coverage<SOURCE_COVERAGE or iou<SOURCE_IOU:
                            continue
                        if fit.boundary.hausdorff_distance(polygon.boundary)>tolerance:
                            continue
                        added=fit.difference(polygon)
                        if any(added.intersection(w).area>max(.5,.05*fit.area) for w in wall_shapes):
                            continue
                        if any(fit.intersection(other).area>max(1.,polygon.intersection(other).area+.01*other.area)
                               for other in other_openings):
                            continue
                        candidates.append((iou,coverage,fit))
    if not candidates:
        return None
    iou,coverage,fit=max(candidates,key=lambda item:item[:2])
    if fit.equals(polygon):
        fit=polygon
    return fit,dict(source_coverage=float(coverage),source_iou=float(iou),
                   boundary_displacement_px=float(fit.boundary.hausdorff_distance(polygon.boundary)),
                   displacement_limit_px=float(tolerance))


def repair_openings(opening_features, wall_features, image_size):
    """Return opening copies aligned to clean wall runs, preserving metadata.

    Prefer a pair of collinear flanks: their facing endpoints bound the opening.
    Otherwise use only the extent actually supported by one straight host.
    Thin predictions cannot rotate across perpendicular walls. Wide/ambiguous
    blobs may shrink to a host thickness when their footprint supports that axis.
    """
    hosts = [d for i, f in enumerate(wall_features) if (d := _descriptor(f, i))]
    output = []
    source_openings = [shape(f['geometry']).buffer(0) for f in opening_features]
    wall_shapes = [shape(f['geometry']).buffer(0) for f in wall_features]
    for opening_index, feature in enumerate(opening_features):
        result = deepcopy(feature)
        result.setdefault('source_geometry', deepcopy(feature['geometry']))
        result['shape_fit_status'] = 'source_retained'
        polygon = shape(feature['geometry'])
        if not polygon.is_valid:
            polygon = polygon.buffer(0)
        if polygon.is_empty or polygon.geom_type != 'Polygon' or polygon.interiors:
            result.update(repair_status='unattached', review_required=True,
                          repair_reason='No simple supported opening footprint')
            output.append(result)
            continue
        # A genuinely curved aperture must not be forced into a chord rectangle.
        # Curve hosting needs curved jamb evidence; keep it explicitly unresolved
        # until that is available, while still regularizing its noisy outline.
        from src.primitive_fit import fit_primitive
        primitive = fit_primitive(polygon)
        if primitive is not None and primitive[1]['kind'] == 'arc':
            fitted, evidence = primitive
            result.update(geometry=mapping(fitted),area_px=float(fitted.area),
                shape_fit_status='source_arc',shape_fit_evidence=evidence,
                repair_status='unattached',review_required=True,
                repair_reason='Circular outline fitted; curved opening host requires review')
            result.pop('opening_host',None)
            output.append(result)
            continue
        points = np.asarray(polygon.exterior.coords)[:-1]
        own = polygon.minimum_rotated_rectangle
        own_points = np.asarray(own.exterior.coords)[:4]
        own_edges = np.roll(own_points, -1, axis=0)-own_points
        own_lengths = np.linalg.norm(own_edges, axis=1)
        own_axis = own_edges[np.argmax(own_lengths)] / max(max(own_lengths), 1e-9)
        candidates = []
        for host in hosts:
            axis, normal, thick = host['axis'], host['normal'], host['thickness']
            along, across = points @ axis, points @ normal
            lo, hi = float(min(along)), float(max(along))
            span = hi-lo
            if span < 2:
                continue
            angle = math.degrees(math.acos(min(1., abs(float(own_axis @ axis)))))
            if max(own_lengths) > 3 * max(min(own_lengths), 1) and angle > 45 + 1e-6:
                continue
            hp = host['points']
            hlow, hhigh = float(min(hp @ axis)), float(max(hp @ axis))
            center = float(np.mean(hp @ normal))
            offset = abs(float(polygon.centroid.x * normal[0] + polygon.centroid.y * normal[1])-center)
            cross_size = float(max(across)-min(across))
            # A room-sized blob is not evidence for a wall opening, even if
            # its footprint happens to cover several possible host axes.
            if cross_size > max(6*thick, CROSS_SIZE_FRAC*min(image_size)):
                continue
            if offset > cross_size/2 + max(3., thick*.75):
                continue
            if thick > max(2.5*cross_size, .6*span):
                continue
            base_score = offset / max(thick, 1) + angle / 90
            # Two supporting flanks can recover the full jamb-to-jamb extent.
            for other in hosts:
                if other['index'] <= host['index']:
                    continue
                if abs(float(other['axis'] @ axis)) < math.cos(math.radians(6)):
                    continue
                if max(thick, other['thickness']) > 1.8 * min(thick, other['thickness']):
                    continue
                op = other['points']
                ocenter = float(np.mean(op @ normal))
                if abs(ocenter-center) > max(2., .35*thick):
                    continue
                olow, ohigh = float(min(op @ axis)), float(max(op @ axis))
                left, right = sorted([(hlow,hhigh),(olow,ohigh)])
                gaplo, gaphi = left[1], right[0]
                gap = gaphi-gaplo
                if gap < 2 or gap > min(3*span, GAP_MAX_FRAC*max(image_size)):
                    continue
                overlap = max(0., min(hi,gaphi)-max(lo,gaplo))
                if overlap < .5 * min(span,gap):
                    continue
                endpoint_tol = max(3*thick, GAP_ENDPOINT_FRAC*span)
                if abs(lo-gaplo) > endpoint_tol or abs(hi-gaphi) > endpoint_tol:
                    continue
                fit_thick = (thick + other['thickness'])/2
                fit_center = (center+ocenter)/2
                fitted = _rectangle(axis,normal,gaplo,gaphi,fit_center,fit_thick)
                score = base_score + (abs(lo-gaplo)+abs(hi-gaphi))/max(span,1)
                candidates.append((0, score, fitted, host, [host['index'],other['index']], fit_thick))
            # A lone nearby end does not establish the missing jamb location.
            overlap = max(0., min(hi,hhigh)-max(lo,hlow))
            if overlap >= HOST_COVERAGE*span:
                fitlo, fithi = max(lo,hlow), min(hi,hhigh)
                fitted = _rectangle(axis,normal,fitlo,fithi,center,thick)
                candidates.append((1,base_score+(span-overlap)/span,fitted,host,[host['index']],thick))
        jamb = _jamb_candidate(polygon, own_axis, own_lengths, wall_features, image_size)
        if jamb is not None:
            candidates.append(jamb)
        from src.host_support import opening_host_support
        supported_candidates = []
        semantic_conflict = False
        for candidate in candidates:
            fit = candidate[2]
            support = opening_host_support(fit, wall_shapes)
            if not support['accepted']:
                continue
            # A rectangle cannot consume another observed aperture merely
            # because the surrounding walls happen to support its long axis.
            conflict = any(index != opening_index and
                polygon.intersection(other).area <= 1. and
                fit.intersection(other).area > max(1., .02*other.area)
                for index,other in enumerate(source_openings))
            if conflict:
                semantic_conflict = True
                continue
            supported_candidates.append((candidate,support))
        if not supported_candidates:
            result.update(repair_status='unattached', review_required=True,
                          repair_reason=('Proposed rectangle conflicts with another opening prediction'
                              if semantic_conflict else 'No complete supported wall faces and exclusive aperture extent'))
            result.pop('opening_host',None)
            regularized = _source_rectangle(polygon,image_size,wall_shapes,
                [g for i,g in enumerate(source_openings) if i!=opening_index])
            if regularized is not None:
                fitted, diagnostics = regularized
                result['geometry'] = mapping(fitted)
                result['area_px'] = float(fitted.area)
                result['shape_fit_status'] = 'source_rectangle'
                result['shape_fit_evidence'] = diagnostics
            if semantic_conflict:
                result['constraint_issues'] = sorted(set(result.get('constraint_issues',[])+['opening_semantic_conflict']))
        else:
            (gap_rank, score, fitted, host, indices, thick),support = min(
                supported_candidates,key=lambda item:(item[0][0],item[0][1]))
            proposed_indices = list(indices)
            if support['covered_host_indices']:
                indices = [next((i for i in support['covered_host_indices'] if i in indices),
                                support['covered_host_indices'][0])]
                gap_rank = 1
            else:
                indices = list(min(support['pairs'],key=lambda pair:(
                    -len(set(pair)&set(proposed_indices)),pair)))
            result['geometry'] = mapping(fitted)
            result['area_px'] = float(fitted.area)
            result['shape_fit_status'] = 'host_rectangle'
            result['repair_status'] = 'aligned_gap' if gap_rank == 0 else 'aligned'
            result['review_required'] = False
            result['opening_host'] = dict(wall_indices=indices, proposed_wall_indices=proposed_indices,
                thickness_px=float(thick),axis=host['axis'].tolist(),fitted_to_gap=gap_rank == 0)
        # A compact unsupported window near a larger doorway is ambiguous,
        # not proof that the window label is wrong. Preserve it for review.
        if feature.get('class_id') == 9 and result['repair_status'] == 'unattached':
            pixel = max(1.,max(image_size)/512.)
            compact = max(own_lengths) <= 2.5*max(min(own_lengths),1.)
            nearby_door = any(f.get('class_id')==8 and polygon.area <= .35*other.area and
                polygon.distance(other)<=max(max(own_lengths),2*pixel)
                for f,other in zip(opening_features,source_openings))
            if compact and nearby_door:
                result['constraint_issues'] = sorted(set(result.get('constraint_issues',[])+['possible_opening_fragment']))
        output.append(result)
    return output
