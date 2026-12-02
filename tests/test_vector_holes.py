import numpy as np
from shapely.geometry import Polygon, Point, shape
from shapely.ops import unary_union

from cleanup import clean_features
from src.infer import vectorize_mask
from src.polygon_parts import solid_parts
from src.vectorize_pipeline import rasterize_features


def test_parallel_walls_keep_undefined_space_through_editor_and_repair():
    from web2.backend import _features_to_entries
    mask = np.zeros((100, 240), dtype=np.uint8)
    mask[10:80, 10:230] = 7
    mask[20:35, 20:220] = 10
    mask[45:70, 20:110] = 1
    mask[45:70, 120:220] = 1
    features = vectorize_mask(mask, min_area=1)
    wall = next(f for f in features if f['class_id'] == 7)
    assert len(wall['geometry']['coordinates']) == 4
    for fs in (features, clean_features(features, (240, 100))):
        walls = unary_union([shape(f['geometry']) for f in fs if f['class_id'] == 7])
        assert not walls.covers(Point(120, 27))
        assert walls.covers(Point(120, 15)) and walls.covers(Point(120, 40))
        elements, _ = _features_to_entries(fs)
        editor_walls = unary_union([Polygon(e['vertices']) for e in elements if e['class'] == 7])
        assert editor_walls.symmetric_difference(walls).area < 1e-6
        assert rasterize_features(fs, (240, 100))[27, 120] == 10


def test_small_hole_survives_long_perimeter_and_nested_island():
    mask = np.zeros((100, 1500), dtype=np.uint8)
    mask[10:90, 10:1490] = 7
    mask[30:60, 30:1460] = 10
    mask[40:50, 100:110] = 7
    features = vectorize_mask(mask, min_area=1)
    walls = unary_union([shape(f['geometry']) for f in features if f['class_id'] == 7])
    assert not walls.covers(Point(500, 45))
    assert walls.covers(Point(105, 45))
    assert walls.covers(Point(500, 15))


def test_solid_parts_preserve_multiple_holes_and_concavity():
    polygon = Polygon([(0,0),(100,0),(100,100),(70,100),(70,70),(0,70)],
                      holes=[[(10,10),(20,10),(20,20),(10,20)],
                             [(40,30),(60,30),(60,50),(40,50)]])
    parts = list(solid_parts(polygon.__geo_interface__))
    assert all(p.is_valid and not p.interiors for p in parts)
    assert unary_union(parts).symmetric_difference(polygon).area < 1e-6


def test_cleanup_does_not_bridge_open_parallel_walls():
    mask = np.zeros((100, 240), dtype=np.uint8)
    mask[10:20, 10:230] = 7
    mask[40:50, 10:230] = 7
    mask[10:50, 220:230] = 7
    mask[20:40, 10:220] = 10
    features = vectorize_mask(mask, min_area=1)
    original = unary_union([shape(f['geometry']) for f in features if f['class_id'] == 7])
    cleaned = clean_features(features, (240,100))
    walls = unary_union([shape(f['geometry']) for f in cleaned if f['class_id'] == 7])
    assert walls.difference(original).area < 1e-6
    assert not walls.covers(Point(120,30))
    assert walls.covers(Point(120,15)) and walls.covers(Point(120,45))
