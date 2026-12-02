import math
import pytest
from shapely.geometry import box, mapping, shape
from shapely.affinity import rotate
from src.opening_constraints import repair_openings


def feature(poly, cls=2):
    return {'class_id': cls, 'geometry': mapping(poly), 'area_px': poly.area}


@pytest.mark.parametrize('angle', [0, 29, 90, -37])
def test_fills_full_gap_with_host_thickness_at_any_angle(angle):
    transform = lambda p: rotate(p, angle, origin=(100,100))
    walls = [feature(transform(box(20,95,80,105))),feature(transform(box(120,95,190,105)))]
    opening = feature(transform(box(85,97,113,103)),8)
    result = repair_openings([opening],walls,(300,300))[0]
    expected = transform(box(80,95,120,105))
    assert result['repair_status'] == 'aligned_gap'
    assert shape(result['geometry']).symmetric_difference(expected).area < 1e-6
    assert result['opening_host']['thickness_px'] == pytest.approx(10)


def test_giant_window_shrinks_to_vertical_host_and_gap():
    walls = [feature(box(100,0,110,50)),feature(box(100,130,110,200))]
    opening = feature(box(60,51,112,129),9)
    result = repair_openings([opening],walls,(300,300))[0]
    assert shape(result['geometry']).equals(box(100,50,110,130))
    assert result['repair_status'] == 'aligned_gap'


def test_unattached_retained_without_invented_jambs():
    opening = feature(box(90,50,120,60),8)
    result = repair_openings([opening],[feature(box(10,50,80,60))],(300,300))[0]
    assert result['repair_status'] == 'unattached'
    assert result['geometry'] == opening['geometry']
    assert result['review_required']


def test_rejects_perpendicular_wall_and_distant_parallel_pair():
    opening = feature(box(80,96,120,104),8)
    walls = [feature(box(95,0,105,200)),feature(box(0,180,80,190)),feature(box(120,180,200,190))]
    result = repair_openings([opening],walls,(300,300))[0]
    assert result['repair_status'] == 'unattached'


def test_single_host_projection_does_not_extend_past_host():
    opening = feature(box(30,48,115,56),9)
    result = repair_openings([opening],[feature(box(0,50,100,60))],(300,300))[0]
    assert shape(result['geometry']).equals(box(30,50,100,60))
    assert result['repair_status'] == 'aligned'


def test_does_not_mutate_inputs():
    opening = feature(box(85,97,113,103),8)
    before = repr(opening)
    repair_openings([opening],[feature(box(20,95,80,105)),feature(box(120,95,190,105))],(300,300))
    assert repr(opening) == before


def test_full_image_blob_is_not_attached_to_arbitrary_wall():
    opening = feature(box(0,0,300,300),9)
    walls = [feature(box(0,95,80,105)),feature(box(120,95,300,105))]
    result = repair_openings([opening],walls,(300,300))[0]
    assert result['repair_status'] == 'unattached'
    assert result['geometry'] == opening['geometry']


@pytest.mark.parametrize('scale,angle', [(1, 0), (4, 0), (2, 29)])
def test_perpendicular_corner_jambs_bound_opening_at_native_scale(scale, angle):
    from shapely.affinity import scale as resize
    transform = lambda p: rotate(resize(p, xfact=scale, yfact=scale, origin=(0,0)), angle, origin=(0,0))
    # Horizontal window spans between vertical walls, not along their long axes.
    walls = [feature(transform(box(20,40,30,150))), feature(transform(box(130,40,140,150)))]
    opening = feature(transform(box(32,40,128,50)),9)
    result = repair_openings([opening],walls,(300*scale,300*scale))[0]
    assert result['repair_status'] == 'aligned_gap'
    assert shape(result['geometry']).symmetric_difference(transform(box(30,40,130,50))).area < 1e-5


def test_corner_jamb_fit_rejects_wall_crossing_aperture():
    walls = [feature(box(20,40,30,150)), feature(box(130,40,140,150)), feature(box(75,0,85,150))]
    opening = feature(box(32,40,128,50),9)
    result = repair_openings([opening],walls,(300,300))[0]
    assert result['repair_status'] == 'unattached'


def test_corner_jamb_fit_requires_substantial_transverse_support():
    walls = [feature(box(20,0,30,42)), feature(box(130,0,140,42))]
    opening = feature(box(32,40,128,50),9)
    result = repair_openings([opening],walls,(300,300))[0]
    assert result['repair_status'] == 'unattached'


def test_real_1107_stair_step_diagonal_door_retains_source_when_wall_intrusion_exceeds_guard():
    """Frozen whole-image prediction from official validation architectural/1107."""
    from shapely import wkt
    door = wkt.loads('POLYGON ((398 455, 394 455, 393 454, 393 452, 385 452, 384 451, 384 449, 381 449, 381 454, 380 455, 372 455, 372 458, 371 459, 367 459, 367 461, 366 462, 363 462, 363 464, 362 465, 358 465, 358 471, 357 472, 354 472, 354 478, 353 479, 349 479, 349 481, 348 482, 345 482, 345 484, 344 485, 340 485, 340 498, 344 498, 345 499, 345 501, 348 501, 349 502, 349 504, 353 504, 353 499, 354 498, 357 498, 357 495, 358 494, 362 494, 362 492, 363 491, 366 491, 366 489, 367 488, 371 488, 371 482, 372 481, 375 481, 375 475, 376 474, 380 474, 380 472, 381 471, 384 471, 384 469, 385 468, 389 468, 389 465, 390 464, 393 464, 393 462, 394 461, 398 461, 398 455))')
    jambs = [
        wkt.loads('POLYGON ((326 518, 327 519, 327 520, 353 520, 353 505, 349 505, 348 504, 348 502, 345 502, 344 501, 344 499, 340 499, 339 498, 339 495, 331 495, 331 498, 330 499, 320 499, 320 518, 326 518))'),
        wkt.loads('POLYGON ((408 438, 407 439, 403 439, 403 441, 402 442, 390 442, 390 444, 389 445, 385 445, 385 451, 393 451, 394 452, 394 454, 398 454, 399 455, 399 458, 402 458, 402 455, 403 454, 409 454, 409 435, 408 435, 408 438))'),
    ]
    result = repair_openings([feature(door,8)],[feature(p,7) for p in jambs],(2287,1710))[0]
    # Both jambs are nearby, but a full rectangle crosses too much wall
    # material. This used to be labelled aligned despite failing scene/IFC.
    assert result["repair_status"] == "unattached"
    assert shape(result["geometry"]).equals(door)
    assert result["review_required"]
    assert 'opening_host' not in result


def test_compact_window_bounded_by_irregular_corner_jambs():
    from shapely.geometry import Polygon
    # Short window's aspect ratio is only 1.5, but both jamb faces support it.
    walls = [feature(Polygon([(20,30),(40,30),(40,50),(20,50),(20,80),(10,80),(10,30)])),
             feature(box(70,30,90,50))]
    opening = feature(box(41,30,69,50),9)
    result = repair_openings([opening],walls,(1000,1000))[0]
    assert result['repair_status'] == 'aligned_gap'
    assert shape(result['geometry']).equals(box(40,30,70,50))


def test_jagged_jamb_extremum_is_replaced_by_supported_face():
    from shapely.geometry import Polygon
    from src.host_support import opening_host_support
    left = Polygon([(20,95),(79,95),(79,99),(80,99),(80,101),(79,101),(79,105),(20,105)])
    right = box(120,95,190,105)
    result = repair_openings([feature(box(82,95,118,105),8)],
                            [feature(left,7),feature(right,7)],(300,300))[0]
    fitted = shape(result['geometry'])
    assert result['repair_status'] == 'aligned_gap'
    assert 78.9 <= fitted.bounds[0] <= 79.0
    assert opening_host_support(fitted,[left,right])['accepted']
    assert fitted.bounds[2] == pytest.approx(120)


def test_rectangular_fit_cannot_consume_another_opening_prediction():
    walls=[feature(box(20,95,80,105),7),feature(box(120,95,190,105),7)]
    window=feature(box(85,95,105,105),9)
    door=feature(box(106,95,118,105),8)
    result=repair_openings([window,door],walls,(300,300))
    assert all(r['repair_status']=='unattached' for r in result)
    assert all(shape(r['geometry']).equals(shape(f['geometry'])) for r,f in zip(result,[window,door]))
    assert 'opening_semantic_conflict' in result[0]['constraint_issues']


def test_unsupported_small_window_next_to_door_flagged_without_relabel_or_deletion():
    window=feature(box(101,0,106,5),9)
    door=feature(box(90,8,120,18),8)
    result=repair_openings([window,door],[],(300,300))
    assert len(result)==2
    assert result[0]['class_id']==9
    assert shape(result[0]['geometry']).equals(shape(window['geometry']))
    assert 'possible_opening_fragment' in result[0]['constraint_issues']


@pytest.mark.parametrize('angle',[0,31])
def test_supported_window_exclusive_rectangle_has_straight_jambs(angle):
    from shapely.geometry import Polygon
    from src.host_support import opening_host_support
    turn=lambda p: rotate(p,angle,origin=(100,100))
    left=turn(Polygon([(20,95),(79,95),(79,99),(80,99),(80,101),(79,101),(79,105),(20,105)]))
    right=turn(box(120,95,190,105))
    opening=feature(turn(box(82,95,118,105)),9)
    fitted=repair_openings([opening],[feature(left,7),feature(right,7)],(300,300))[0]
    polygon=shape(fitted['geometry'])
    assert fitted['repair_status']=='aligned_gap'
    assert polygon.area/polygon.minimum_rotated_rectangle.area==pytest.approx(1)
    assert opening_host_support(polygon,[left,right])['accepted']
    assert shape(fitted['source_geometry']).equals(shape(opening['geometry']))


@pytest.mark.parametrize('angle,scale',[(17,1),(31,1),(47,2),(73,3)])
def test_pixelated_inclined_aperture_regularized_without_claiming_host(angle,scale):
    import cv2
    import numpy as np
    from shapely.geometry import Polygon
    from src.opening_constraints import source_rectangle_supported
    smooth=rotate(box(70,90,170,110),angle,origin=(120,100))
    mask=np.zeros((220,250),np.uint8)
    cv2.fillPoly(mask,[np.rint(np.asarray(smooth.exterior.coords)).astype(np.int32)],1)
    contour=max(cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],key=cv2.contourArea)
    source=Polygon(contour[:,0,:]*scale)
    result=repair_openings([feature(source,8)],[],(512*scale,512*scale))[0]
    fitted=shape(result['geometry'])
    assert len(fitted.exterior.coords)==5
    assert result['shape_fit_status']=='source_rectangle'
    assert result['repair_status']=='unattached' and result['review_required']
    assert 'opening_host' not in result
    assert source_rectangle_supported(source,fitted,(512*scale,512*scale))
    assert shape(result['source_geometry']).equals(source)


@pytest.mark.parametrize('kind',['hole','L','wide_blob'])
def test_shape_regularization_rejects_topology_or_broad_blob(kind):
    from shapely.geometry import Polygon
    if kind=='hole':
        source=Polygon([(20,20),(120,20),(120,40),(20,40)],holes=[[(60,25),(80,25),(80,35),(60,35)]])
    elif kind=='L':source=box(20,20,120,40).union(box(20,40,40,100))
    else:source=box(20,20,120,100)
    result=repair_openings([feature(source,9)],[],(300,300))[0]
    assert shape(result['geometry']).equals(source)
    assert result['shape_fit_status']=='source_retained'
    assert result['repair_status']=='unattached'


def test_real_triangle_inclined_window_regularizes_without_host_certification():
    from shapely import wkt
    source=wkt.loads('POLYGON ((448 28, 446 27, 445 28, 440 29, 438 31, 433 33, 431 35, 429 35, 428 36, 428 38, 426 39, 426 41, 430 42, 431 41, 434 41, 436 39, 438 39, 438 38, 440 36, 441 36, 443 34, 445 34, 446 32, 448 31, 448 28))')
    result=repair_openings([feature(source,9)],[],(708,280))[0]
    assert len(shape(result['geometry']).exterior.coords)==5
    assert result['shape_fit_status']=='source_rectangle'
    assert result['repair_status']=='unattached' and result['review_required']
    assert result['shape_fit_evidence']['source_iou']>=.8
    assert shape(result['source_geometry']).equals(source)


def test_real_triangle_ambiguous_door_stays_visible_for_review():
    from shapely import wkt
    source=wkt.loads('POLYGON ((241 145, 239 143, 236 143, 234 144, 234 146, 232 148, 231 148, 231 150, 228 152, 225 152, 225 154, 227 155, 230 155, 231 153, 233 153, 234 152, 237 152, 237 151, 240 149, 240 146, 241 145))')
    result=repair_openings([feature(source,8)],[],(708,280))[0]
    assert shape(result['geometry']).equals(source)
    assert result['shape_fit_status']=='source_retained'
    assert result['repair_status']=='unattached' and result['review_required']
