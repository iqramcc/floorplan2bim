from copy import deepcopy

from shapely.affinity import rotate
from shapely.geometry import Polygon, box, mapping, shape
from shapely.ops import unary_union

from src.geometry_constraints import enforce_planar_constraints


def feature(cls, geom, **meta):
    return dict(class_id=cls, geometry=mapping(geom), area_px=geom.area, **meta)


def test_tilted_opening_cuts_wall_and_retains_export_envelope():
    wall = rotate(box(10, 45, 110, 55), 30, origin=(60, 50))
    opening = rotate(box(45, 45, 65, 55), 30, origin=(60, 50))
    fs = [feature(7, wall, label='Wall'), feature(8, opening, repair_status='aligned')]
    before = deepcopy(fs)
    result = enforce_planar_constraints(fs, (150, 150))
    walls = [f for f in result if f['class_id'] == 7]
    visible = unary_union([shape(f['geometry']) for f in walls])
    assert visible.intersection(opening).area < 1e-7
    assert abs(visible.area + opening.area - wall.area) < 1e-7
    assert all(shape(f['host_geometry']).equals(wall) for f in walls)
    assert all(f['label'] == 'Wall' for f in walls)
    assert fs == before


def test_room_trim_preserves_existing_hole_and_disjoint_material():
    room = Polygon(box(0, 0, 100, 100).exterior.coords,
                   [box(20, 20, 30, 30).exterior.coords])
    wall = box(0, 0, 5, 100)
    result = enforce_planar_constraints([feature(1, room), feature(7, wall)], (100, 100))
    repaired = shape(next(f for f in result if f['class_id'] == 1)['geometry'])
    assert len(repaired.interiors) == 1
    assert repaired.intersection(wall).area == 0
    assert repaired.equals(room.difference(wall))


def test_duplicate_wall_metadata_survives_and_junction_disjoint():
    inputs = [feature(7, box(0, 0, 50, 10), source='first'),
              feature(7, box(0, 0, 50, 10), source='duplicate'),
              feature(7, box(20, 0, 30, 40), source='junction')]
    result = enforce_planar_constraints(inputs, (100, 100))
    geoms = [shape(f['geometry']) for f in result]
    assert all(a.intersection(b).area == 0 for i, a in enumerate(geoms) for b in geoms[:i])
    assert unary_union(geoms).equals(unary_union([shape(f['geometry']) for f in inputs]))
    assert any(any(s['source'] == 'duplicate' for s in f.get('merged_features', [])) for f in result)


def test_conflicting_openings_remain_visible_and_flagged():
    a, b = box(20, 10, 50, 20), box(40, 10, 70, 20)
    result = enforce_planar_constraints([
        feature(8, a, repair_status='aligned'), feature(9, b, repair_status='aligned'),
        feature(7, box(0, 10, 100, 20))], (100, 100))
    openings = [f for f in result if f['class_id'] in {8, 9}]
    assert len(openings) == 2
    assert all('opening_overlap' in f['constraint_issues'] for f in openings)
    assert all('unresolved_wall_overlap' in f['constraint_issues'] for f in openings)
    assert shape(openings[0]['geometry']).area == a.area


def test_fully_occluded_room_is_retained_for_review():
    result = enforce_planar_constraints([feature(1, box(1, 1, 9, 9)),
                                        feature(7, box(0, 0, 10, 10))], (100, 100))
    room = next(f for f in result if f['class_id'] == 1)
    assert 'room_fully_covered_by_structure' in room['constraint_issues']
    assert shape(room['geometry']).area == 64


def test_overlapping_room_repairs_revert_to_disjoint_semantic_evidence():
    left, right = box(0, 0, 45, 100), box(45, 0, 100, 100)
    result = enforce_planar_constraints([
        feature(1, box(0, 0, 55, 100), source_geometry=mapping(left), source_id='left'),
        feature(2, box(35, 0, 100, 100), source_geometry=mapping(right), source_id='right')], (100, 100))
    geoms = {f['source_id']: shape(f['geometry']) for f in result}
    assert geoms['left'].equals(left)
    assert geoms['right'].equals(right)
    assert geoms['left'].intersection(geoms['right']).area == 0
    assert all(f['room_repair_status'] == 'reverted_to_semantic_support' for f in result)


def test_room_reversion_propagates_to_regularized_neighbour_and_keeps_holes():
    original_a = Polygon(box(0, 0, 30, 100).exterior.coords,
                         [box(5, 5, 10, 10).exterior.coords])
    original_b, original_c = box(30, 0, 60, 100), box(60, 0, 100, 100)
    # A/B overlap; restored B then overlaps C's proposed boundary.
    inputs = [feature(1, box(0, 0, 40, 100), source_geometry=mapping(original_a)),
              feature(2, box(35, 0, 45, 100), source_geometry=mapping(original_b)),
              feature(3, box(50, 0, 100, 100), source_geometry=mapping(original_c))]
    result = enforce_planar_constraints(inputs, (100, 100))
    geom = {f['class_id']: shape(f['geometry']) for f in result}
    assert geom[1].equals(original_a)
    assert geom[2].equals(original_b)
    assert geom[3].equals(original_c)
    reverse = enforce_planar_constraints(list(reversed(inputs)), (100, 100))
    assert all(shape(f['geometry']).equals(geom[f['class_id']]) for f in reverse)


def test_ambiguous_original_room_conflict_remains_flagged():
    a, b = box(0, 0, 60, 100), box(50, 0, 100, 100)
    result = enforce_planar_constraints([feature(1, a, source_geometry=mapping(a)),
                                        feature(2, b, source_geometry=mapping(b))], (100, 100))
    assert len(result) == 2
    assert all('room_overlap' in f['constraint_issues'] for f in result)


def test_unresolved_original_opening_is_not_overwritten_by_wall_repair():
    raw_opening=box(40,10,60,20)
    wall=box(0,10,100,20)
    result=enforce_planar_constraints([
        feature(7,wall),feature(8,raw_opening,source_geometry=mapping(raw_opening),repair_status='unattached')],(120,100))
    walls=unary_union([shape(f['geometry']) for f in result if f['class_id']==7])
    opening=next(f for f in result if f['class_id']==8)
    assert walls.intersection(raw_opening).area==0
    assert opening['repair_status']=='unattached' and opening['needs_review']
    assert opening['planar_ownership']=='original_opening_support'
    assert shape(opening['geometry']).equals(raw_opening)


def test_fitted_door_cannot_consume_disjoint_original_window():
    raw_door = Polygon(box(0, 0, 100, 20).exterior.coords,
                       [box(30, 5, 40, 15).exterior.coords])
    raw_window = box(30, 5, 40, 15)
    result = enforce_planar_constraints([
        feature(8, box(0, 0, 100, 20), source_geometry=mapping(raw_door),
                repair_status='aligned_gap', opening_host={'fitted_to_gap': True}),
        feature(9, raw_window, source_geometry=mapping(raw_window), repair_status='unattached')], (100,100))
    door = next(f for f in result if f['class_id'] == 8)
    window = next(f for f in result if f['class_id'] == 9)
    assert shape(door['geometry']).equals(raw_door)
    assert shape(window['geometry']).equals(raw_window)
    assert shape(door['geometry']).intersection(shape(window['geometry'])).area == 0
    assert door['repair_status'] == 'unattached'
    assert 'opening_host' not in door
    assert 'opening_fit_reverted' in door['constraint_issues']
    assert len(shape(door['geometry']).interiors) == 1


def test_retained_wall_conflict_invalidates_opening_host_for_export():
    wall, opening = box(20,20,22,24), box(10,10,40,40)
    result = enforce_planar_constraints([
        feature(7, wall, wall_run_id='wall:1'),
        feature(9, opening, repair_status='aligned_gap',
                opening_host={'fitted_to_gap': True, 'wall_indices': [0,1]})], (100,100))
    retained = next(f for f in result if f['class_id'] == 7)
    rejected = next(f for f in result if f['class_id'] == 9)
    assert shape(retained['geometry']).equals(wall)
    assert shape(rejected['geometry']).equals(opening)
    assert 'wall_fully_covered_by_opening' in retained['constraint_issues']
    assert 'unresolved_opening_overlap' in retained['constraint_issues']
    assert 'unresolved_wall_overlap' in rejected['constraint_issues']
    assert retained['needs_review'] and rejected['needs_review']
    assert rejected['repair_status'] == 'unattached'
    assert 'opening_host' not in rejected
    assert rejected['rejected_opening_host']['fitted_to_gap']


def test_source_rectangle_gets_exclusive_2d_footprint_without_host_acceptance():
    source = Polygon([(20,20),(40,20),(40,20.5),(60,20.5),(60,30),(20,30)])
    fitted = box(20,20,60,30)
    wall = box(0,10,100,20.5)
    result = enforce_planar_constraints([
        feature(7,wall),feature(8,fitted,source_geometry=mapping(source),
            shape_fit_status='source_rectangle',repair_status='unattached',review_required=True)],(150,150))
    door = next(f for f in result if f['class_id']==8)
    walls = unary_union([shape(f['geometry']) for f in result if f['class_id']==7])
    assert walls.intersection(fitted).area < 1e-7
    assert shape(door['geometry']).equals(fitted)
    assert door['repair_status']=='unattached' and door['review_required']
    assert door['planar_ownership']=='regularized_opening_support'
    assert 'opening_host' not in door
