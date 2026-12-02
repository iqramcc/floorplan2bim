"""Polygon scores and explicitly sampled raster-skeleton wall diagnostics.

No rotated box is substituted for a connected wall network. Skeleton distances
are symmetric nearest sample distances, not correspondence-based wall errors.
"""
from collections import defaultdict
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, convolve, label
from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment
from shapely.geometry import shape, GeometryCollection
from shapely.ops import unary_union
from skimage.morphology import skeletonize
from skimage.measure import euler_number
ROOMS={1,2,3,4,5,6,10}


def union(features, classes):
    return unary_union([shape(f['geometry']) for f in features if f['class_id'] in classes])


def instances(features, classes, group_sources=True):
    groups=defaultdict(list)
    for i,f in enumerate(features):
        if f['class_id'] in classes: groups[(f['class_id'],f.get('source_id',f'feature:{i}') if group_sources else f'feature:{i}')].append(shape(f['geometry']))
    merged=[unary_union(parts) for parts in groups.values()]
    if group_sources:return merged
    return [p for geometry in merged for p in ([geometry] if geometry.geom_type=='Polygon' else list(geometry.geoms)) if p.area>0]


def iou(a,b):
    u=a.union(b).area
    return float(a.intersection(b).area/u) if u else None


def instance_scores(predicted, truth):
    scores=np.array([[iou(p,g) or 0. for g in truth] for p in predicted]).reshape(len(predicted),len(truth))
    r,c=linear_sum_assignment(-scores) if scores.size else (np.array([],int),np.array([],int))
    matched=scores[r,c] if len(r) else np.array([])
    return {'gt_instances':len(truth),'pred_instances':len(predicted),
            'matched_iou_gt_denominator':float(matched.sum()/len(truth)) if truth else None,
            'matched_iou_max_count_denominator':float(matched.sum()/max(len(truth),len(predicted))) if truth or predicted else None,
            'matches_iou50':int((matched>=.5).sum()),
            'precision_iou50':float((matched>=.5).sum()/len(predicted)) if predicted else (0. if truth else None),
            'recall_iou50':float((matched>=.5).sum()/len(truth)) if truth else None,
            'fragments_per_gt':float(np.mean([(scores[:,j]>.01).sum() for j in range(len(truth))])) if truth else None,
            'fragment_overlap_rule':'IoU > 0.01; unmatched GT has zero fragments'}


def raster_union(geometry,size):
    canvas=Image.new('1',size);draw=ImageDraw.Draw(canvas)
    def paint(g):
        if g.geom_type=='Polygon':
            draw.polygon(list(g.exterior.coords),fill=1)
            for ring in g.interiors:draw.polygon(list(ring.coords),fill=0)
        else:
            for part in getattr(g,'geoms',[]):paint(part)
    paint(geometry)
    return np.asarray(canvas,dtype=np.uint8) != 0


def wall_skeleton(features,size,max_samples=4000):
    mask=raster_union(union(features,{7}),size)
    skel=skeletonize(mask);degree=convolve(skel.astype('uint8'),np.ones((3,3),dtype='uint8'),mode='constant')-skel
    yx=np.argwhere(skel); samples=yx[np.linspace(0,len(yx)-1,min(max_samples,len(yx)),dtype=int)] if len(yx) else np.empty((0,2))
    thickness=2*distance_transform_edt(mask)[tuple(samples.T)] if len(samples) else np.empty(0)
    # PCA within an eight-pixel radius, excluding branch neighbourhoods.
    angles=np.full(len(samples),np.nan)
    if len(yx):
        tree=cKDTree(yx); branch_distance=distance_transform_edt(~(skel & (degree>2))) if np.any(skel & (degree>2)) else np.full(mask.shape,np.inf)
        for k,point in enumerate(samples):
            if branch_distance[tuple(point)]<=8:continue
            neighbors=yx[tree.query_ball_point(point,8)]
            if len(neighbors)<5:continue
            values,vectors=np.linalg.eigh(np.cov(neighbors.T))
            if values[-1] <= 3*max(values[0],1e-9):continue
            v=vectors[:,-1];angles[k]=np.arctan2(v[0],v[1]) % np.pi
    return {'points':samples,'thickness':thickness,'angles':angles,
            'graph':{'components_8_connected':int(label(skel,np.ones((3,3)))[1]),
                     'endpoint_pixels':int(np.count_nonzero(skel & (degree==1))),
                     'junction_clusters':int(label(skel & (degree>2),np.ones((3,3)))[1]),
                     'raster_cycles':int(label(mask,np.ones((3,3)))[1]-euler_number(mask,connectivity=2)),
                     'skeleton_pixels':int(skel.sum()),'sample_count':len(samples)}}


def skeleton_comparison(a,b):
    result={'method':'native raster skeleton, <=4000 deterministic samples, nearest-neighbor diagnostics; local PCA radius8px excludes junctions; EDT diameter',
            'prediction_graph':a['graph'],'gt_graph':b['graph']}
    if not len(a['points']) or not len(b['points']):
        return {**result,'symmetric_centerline_chamfer_px':None,'sample_hausdorff_px':None,'nearest_thickness_mae_px':None,'nearest_angle_mae_deg':None,'angle_pairs':0,'missing_wall_side':True,'centerline_precision_2px':0. if len(b['points']) else None,'centerline_recall_2px':0. if len(b['points']) else None}
    distances=[];width_errors=[];angle_errors=[];coverage=[]
    for source,target in ((a,b),(b,a)):
        d,j=cKDTree(target['points']).query(source['points']);distances.extend(d.tolist());coverage.append(float(np.mean(d<=2)))
        width_errors.extend(np.abs(source['thickness']-target['thickness'][j]).tolist())
        delta=np.abs(source['angles']-target['angles'][j]);delta=np.minimum(delta,np.pi-delta)
        angle_errors.extend(np.degrees(delta[np.isfinite(delta)]).tolist())
    return {**result,'symmetric_centerline_chamfer_px':float(np.mean(distances)), 'sample_hausdorff_px':float(np.max(distances)),
            'nearest_thickness_mae_px':float(np.mean(width_errors)), 'nearest_angle_mae_deg':float(np.mean(angle_errors)) if angle_errors else None,
            'angle_pairs':len(angle_errors),'missing_wall_side':False,'centerline_precision_2px':coverage[0],'centerline_recall_2px':coverage[1]}


def evaluate(prediction,truth,size,pred_skeleton=None,gt_skeleton=None):
    from src.eval.gt import visible_features
    visible=visible_features(truth)
    classes={str(c):iou(union(prediction,{c}),union(visible,{c})) for c in range(1,11)}
    return {'class_polygon_iou':classes,'mean_polygon_iou':float(np.mean([x for x in classes.values() if x is not None])) if any(x is not None for x in classes.values()) else None,
            'rooms':instance_scores(instances(prediction,ROOMS,False),instances(truth,ROOMS)),
            'wall_skeleton_diagnostic':skeleton_comparison(pred_skeleton or wall_skeleton(prediction,size),gt_skeleton or wall_skeleton(truth,size)),
            'room_instance_semantics':'GT source_id unions; prediction connected polygon components; class-agnostic matching; GT original footprints before semantic painter order'}
