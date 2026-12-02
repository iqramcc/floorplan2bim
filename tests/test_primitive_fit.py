import numpy as np
import pytest
from shapely.geometry import Polygon, box, mapping, shape
from shapely.affinity import rotate
from shapely.ops import unary_union
from src.primitive_fit import fit_primitive
from src.wall_runs import fit_wall_runs
from src.opening_constraints import repair_openings


def arc(span=90, noisy=True):
    t=np.linspace(.2,.2+np.radians(span),180)
    direction=np.c_[np.cos(t),np.sin(t)]
    noise=np.sin(np.arange(len(t))*2.1)*.8 if noisy else np.zeros(len(t))
    return Polygon(np.r_[direction*(80+noise)[:,None],
                         (direction*(70+noise)[:,None])[::-1]]+[100,100])


def iou(a,b):
    return a.intersection(b).area/a.union(b).area


@pytest.mark.parametrize('angle',[0,7,27,43,72,90])
def test_noisy_band_has_constant_thickness_and_better_shape(angle):
    xs=np.linspace(10,190,181)
    noise=np.sin(np.arange(len(xs))*2.1)*.9
    source=rotate(Polygon(np.r_[np.c_[xs,20+noise],np.c_[xs,30+noise][::-1]]),angle)
    ideal=rotate(box(10,20,190,30),angle)
    result=fit_primitive(source)
    assert result is not None
    fitted,parameters=result
    assert parameters['kind']=='line'
    assert parameters['thickness_px']==pytest.approx(10,abs=.4)
    assert len(fitted.exterior.coords)==5
    assert fitted.area/fitted.minimum_rotated_rectangle.area>.999
    assert iou(fitted,ideal)>iou(source,ideal)


@pytest.mark.parametrize('span',[40,90,160,250])
def test_noisy_arc_is_smooth_constant_width_and_not_a_box(span):
    source=arc(span)
    fitted,params=fit_primitive(source)
    assert params['kind']=='arc'
    assert params['thickness_px']==pytest.approx(10,abs=.5)
    assert iou(fitted,arc(span,False))>iou(source,arc(span,False))
    assert len(fitted.exterior.coords)<80
    wall=unary_union([Polygon(p) for p in fit_wall_runs(mapping(source))])
    assert wall.equals(fitted)


def test_branch_and_hole_are_not_forced_into_primitives():
    assert fit_primitive(box(0,0,100,10).union(box(45,0,55,65))) is None
    assert fit_primitive(box(0,0,100,10).difference(box(10,4,90,5))) is None
    # Open narrow channels must not be filled either.
    assert fit_primitive(box(0,0,100,10).difference(box(0,4,90,5))) is None


def test_curved_window_keeps_curve_and_reports_unresolved_host():
    source=arc()
    feature=dict(class_id=9,class_label='Window',geometry=mapping(source),area_px=source.area)
    result=repair_openings([feature],[],(512,512))[0]
    assert result['shape_fit_status']=='source_arc'
    assert result['repair_status']=='unattached'
    assert result['review_required']
    assert iou(shape(result['geometry']),arc(noisy=False))>iou(source,arc(noisy=False))


def test_cleanup_keeps_arc_fit():
    from cleanup import clean_features
    source=arc()
    result=clean_features([dict(class_id=7,class_label='Wall',geometry=mapping(source),area_px=source.area)],(512,512))
    output=unary_union([shape(f['geometry']) for f in result])
    assert iou(output,arc(noisy=False))>iou(source,arc(noisy=False))


@pytest.mark.parametrize('start,end',[(10,65),(15,105),(10,170)])
def test_rasterized_arc_survives_actual_vectorizer(start,end):
    import cv2
    from src.infer import vectorize_mask
    mask=np.zeros((256,256),np.uint8)
    cv2.ellipse(mask,(128,128),(80,80),0,start,end,7,10)
    feature=next(f for f in vectorize_mask(mask,min_area=1) if f['class_id']==7)
    fitted,params=fit_primitive(shape(feature['geometry']))
    assert params['kind']=='arc'
    assert params['radius_px']==pytest.approx(80,abs=2)
    assert params['thickness_px']==pytest.approx(10,abs=1)
