import numpy as np
import pytest
from shapely.geometry import Polygon, shape, Point
from shapely.ops import unary_union
from shapely.affinity import rotate
from src.infer import vectorize_mask
from cleanup import clean_features


def feature(cid, polygon):
    return dict(class_id=cid,class_label=str(cid),area_px=polygon.area,geometry=polygon.__geo_interface__)


def rectangle(x,y,w,h):
    return Polygon([(x,y),(x+w,y),(x+w,y+h),(x,y+h)])


def test_noisy_parallel_runs_are_straight_and_gap_is_retained():
    mask=np.zeros((160,320),np.uint8)
    for x in range(20,300):
        jitter=x%3-1
        mask[20+jitter:31+jitter,x]=7
        mask[60+jitter:71+jitter,x]=7
    mask[20:71,290:300]=7
    fs=clean_features(vectorize_mask(mask,min_area=1),(320,160))
    runs=[f for f in fs if f.get('repair_status')=='straight']
    horizontal=[shape(f['geometry']) for f in runs if shape(f['geometry']).bounds[2]-shape(f['geometry']).bounds[0]>200]
    assert len(horizontal)==2
    assert all(len(p.exterior.coords)==5 for p in horizontal)
    union=unary_union([shape(f['geometry']) for f in fs if f['class_id']==7])
    assert not union.covers(Point(150,45))
    assert union.covers(Point(150,25)) and union.covers(Point(150,65))


def test_door_uses_local_wall_thickness_and_parallel_edges():
    wall=rectangle(100,10,8,80)
    door=rotate(rectangle(96,94,8,25),45,origin='centroid')
    fs=clean_features([feature(7,wall),feature(7,rectangle(100,123,8,60)),feature(8,door)],(200,200))
    repaired=next(f for f in fs if f['class_id']==8)
    assert repaired['repair_status']=='aligned_gap'
    p=shape(repaired['geometry']); x0,y0,x1,y1=p.bounds
    assert abs((x1-x0)-8)<1e-4
    assert abs((x0+x1)/2-104)<1e-4
    assert len(p.exterior.coords)==5 and p.is_valid


def test_inclined_wall_and_opening_stay_inclined():
    wall=rotate(rectangle(20,20,100,10),30,origin=(20,20))
    opening=rotate(rectangle(120,20,20,10),30,origin=(20,20))
    fs=clean_features([feature(7,wall),feature(9,opening)],(200,200))
    p=shape(next(f for f in fs if f['class_id']==9)['geometry'])
    points=np.asarray(p.exterior.coords)[:4]
    edges=np.roll(points,-1,axis=0)-points
    assert all(abs(np.dot(edges[i],edges[(i+1)%4]))<1e-3 for i in range(4))
    assert abs(p.area-200)<1e-2
    assert all(abs(v)>1 for v in edges[0])


def test_diagonal_door_prefers_thin_wall_over_nearby_thick_stub():
    wall=rectangle(100,10,7,80)
    stub=rectangle(60,120,35,22)
    door=rotate(rectangle(94,93,7,35),45,origin='centroid')
    fs=clean_features([feature(7,wall),feature(7,rectangle(100,133,7,55)),feature(7,stub),feature(8,door)],(200,200))
    repaired=next(f for f in fs if f['class_id']==8)
    assert repaired['repair_status']=='aligned_gap'
    x0,y0,x1,y1=shape(repaired['geometry']).bounds
    assert abs((x1-x0)-7)<1e-3
    assert y1-y0>30


def test_jagged_t_network_splits_into_supported_straight_branches():
    from src.wall_runs import fit_wall_runs
    mask = np.zeros((180,260), np.uint8)
    for x in range(20,240):
        jitter = x % 3 - 1
        mask[30+jitter:43+jitter,x] = 7
    for y in range(35,155):
        jitter = y % 3 - 1
        mask[y,125+jitter:138+jitter] = 7
    source = unary_union([shape(f['geometry']) for f in vectorize_mask(mask,min_area=1)])
    pieces = [Polygon(p) for p in fit_wall_runs(source.__geo_interface__)]
    rectangles = [p for p in pieces if len(p.exterior.coords)==5 and p.area/p.minimum_rotated_rectangle.area>.99]
    assert len(rectangles)>=2
    union = unary_union(pieces)
    assert union.covers(Point(60,36)) and union.covers(Point(200,36))
    assert union.covers(Point(131,110))
    assert not union.covers(Point(90,80))
    assert union.difference(source.buffer(3)).area<1e-7


def test_noisy_inclined_l_preserves_turn_and_parallel_cutout():
    from src.wall_runs import fit_wall_runs
    mask = np.zeros((180,260), np.uint8)
    for x in range(20,240):
        jitter=x%3-1
        mask[30+jitter:43+jitter,x]=7
        mask[62+jitter:75+jitter,x]=7
    mask[30:75,225:240]=7
    source=unary_union([shape(f['geometry']) for f in vectorize_mask(mask,min_area=1)])
    source=rotate(source,17,origin=(130,80))
    pieces=[Polygon(p) for p in fit_wall_runs(source.__geo_interface__)]
    union=unary_union(pieces)
    gap=rotate(Point(130,53),17,origin=(130,80))
    assert not union.covers(gap)
    assert union.difference(source.buffer(3.5)).area<1e-6
    rectangles=[p for p in pieces if len(p.exterior.coords)==5 and p.area/p.minimum_rotated_rectangle.area>.99]
    assert len(rectangles)>=2
    assert union.intersection(source).area>.8*source.area


def test_subpixel_closed_cutout_is_not_filled_by_rectangle_shortcut():
    from shapely.geometry import box
    from src.wall_runs import fit_wall_runs
    source = Polygon(box(10,10,210,25).exterior.coords,
                     [box(30,17,190,17.5).exterior.coords])
    repaired = unary_union([Polygon(p) for p in fit_wall_runs(source.__geo_interface__)])
    assert repaired.intersection(box(30,17,190,17.5)).area < 1e-7
    assert not repaired.covers(Point(100,17.25))


def test_narrow_open_parallel_channel_not_boxed_by_fast_path():
    from shapely.geometry import box
    from src.wall_runs import fit_wall_runs
    source = box(10,10,210,25).difference(box(10,17,200,17.5))
    repaired = unary_union([Polygon(p) for p in fit_wall_runs(source.__geo_interface__)])
    assert not repaired.covers(Point(100,17.25))


def test_retained_source_junction_stays_connected_to_straight_run():
    from src.wall_runs import fit_wall_runs
    # Frozen validation13812 junction crop; the old residual-buffer subtraction
    # created a 2.2px seam between its straight run and retained corner.
    source=Polygon([(301,425),(300,426),(298,426),(298,433),(300,433),
        (301,434),(301,436),(303,437),(303,438),(301,439),(301,449),
        (303,450),(303,455),(314,455),(314,435),(315,434),(355,434),(355,425)])
    repaired=unary_union([Polygon(p) for p in fit_wall_runs(source.__geo_interface__)])
    assert repaired.geom_type=='Polygon'
    assert repaired.covers(Point(312,430))
    assert repaired.covers(Point(340,430))


def test_mixed_horizontal_diagonal_triangle_has_straight_inclined_run():
    import cv2
    from src.wall_runs import fit_wall_runs
    mask=np.zeros((280,280),np.uint8)
    cv2.polylines(mask,[np.array([[25,25],[245,25],[245,245]],np.int32)],True,7,12)
    source=unary_union([shape(f['geometry']) for f in vectorize_mask(mask,min_area=1) if f['class_id']==7])
    pieces=[Polygon(p) for p in fit_wall_runs(source.__geo_interface__)]
    diagonal=[]
    for p in pieces:
        if len(p.exterior.coords)!=5 or p.area/max(p.minimum_rotated_rectangle.area,1)<.99:
            continue
        coords=np.asarray(p.exterior.coords)[:4]
        edges=np.roll(coords,-1,axis=0)-coords
        edge=max(edges,key=np.linalg.norm)
        angle=abs(np.degrees(np.arctan2(edge[1],edge[0])))%90
        if 35<angle<55 and np.linalg.norm(edge)>180:
            diagonal.append(p)
    assert diagonal
    repaired=unary_union(pieces)
    assert not repaired.covers(Point(160,85))
    assert repaired.geom_type=='Polygon'
    assert repaired.difference(source.buffer(3.1)).area<1e-6


def test_three_pixel_inclined_branches_keep_source_connection():
    import cv2
    from src.wall_runs import fit_wall_runs
    mask=np.zeros((130,140),np.uint8)
    cv2.line(mask,(20,20),(110,110),7,3)
    cv2.line(mask,(70,70),(110,35),7,3)
    source=unary_union([shape(f['geometry']) for f in vectorize_mask(mask,min_area=1) if f['class_id']==7])
    repaired=unary_union([Polygon(p) for p in fit_wall_runs(source.__geo_interface__)])
    assert repaired.geom_type=='Polygon'
    assert repaired.covers(Point(70,70))
    assert repaired.difference(source.buffer(3)).area<1e-6


@pytest.mark.parametrize('angle', [7, 17])
def test_stepped_inclined_crossing_fits_one_run_per_direction(angle):
    from shapely.geometry import box
    from src.wall_runs import fit_wall_runs
    xs = np.arange(0, 241, 2)
    noise = np.round(1.3*np.sin(xs*.15))
    band = Polygon(np.r_[np.c_[xs, noise], np.c_[xs, 12+noise][::-1]])
    source = rotate(band, angle, origin=(0, 0)).union(box(100, -30, 112, 210))
    pieces = [Polygon(p) for p in fit_wall_runs(source.__geo_interface__)]
    assert len(pieces) == 2
    assert all(len(p.exterior.coords) == 5 for p in pieces)
    result = unary_union(pieces)
    assert result.geom_type == 'Polygon'
    assert result.intersection(source).area > .94*source.area
    assert result.difference(source.buffer(3)).area < 1e-6


def test_collinear_merge_preserves_gap_and_distinct_thickness():
    from shapely.geometry import box
    from src.wall_runs import _merge_supported_runs
    # Even a narrow gap may be a real aperture; do not infer a missing wall.
    a, b = box(0, 0, 50, 10), box(52, 0, 100, 10)
    assert len(_merge_supported_runs(a.union(b), [a, b])) == 2
    thick = box(50, -4, 100, 14)
    assert len(_merge_supported_runs(a.union(thick), [a, thick])) == 2


def test_precision_split_does_not_crash_connection_restoration():
    from shapely.geometry import box
    from src.wall_runs import _restore_source_connections
    source = unary_union([box(0, 0, 10, 10), box(20, 0, 30, 10),
                          box(9, 5, 21, 5+1e-8)])
    pieces = _restore_source_connections(source, [source])
    assert len(pieces) == 2
    assert all(Polygon(p).is_valid for p in pieces)
