import numpy as np
import pytest
from shapely.geometry import Point, Polygon, box, mapping, shape
from shapely.ops import unary_union

from src.room_partition import enabled, partition_rooms

T = 12.  # wall thickness used by the synthetic plans
SIZE = (700, 500)


def room(cid, label, geom):
    return {'class_id': cid, 'class_label': label, 'geometry': mapping(geom)}


def enclosure(x0, y0, x1, y1, t=T):
    """Four wall rectangles whose inner faces form the box (x0,y0)-(x1,y1)."""
    return [box(x0-t, y0-t, x1+t, y0), box(x0-t, y1, x1+t, y1+t),
            box(x0-t, y0, x0, y1), box(x1, y0, x1+t, y1)]


def vertices(g):
    return sum(len(r.coords)-1 for r in [g.exterior, *g.interiors])


def rooms_of(out, cid=None):
    return [shape(f['geometry']) for f in out if cid is None or f['class_id'] == cid]


def test_bedroom_sliver_along_window_inside_undefined_region_is_removed():
    # The reported failure: a thin Bedroom strip hugging a window inside Undefined.
    walls = enclosure(100, 100, 500, 400)
    window = box(220, 88, 380, 100)
    undefined = box(104, 112, 496, 396).difference(box(220, 100, 380, 124))  # ragged gap under window
    sliver = box(222, 101, 378, 110)
    out = partition_rooms([room(10, 'Undefined', undefined), room(2, 'Bedroom', sliver)],
                          walls, [window], SIZE, t_wall=T)
    assert [f['class_label'] for f in out] == ['Undefined']
    region = shape(out[0]['geometry'])
    assert region.area > .97*box(100, 100, 500, 400).area          # fills wall to wall
    assert vertices(region) <= 8                                   # a clean polygon, not a ragged blob
    assert region.intersection(unary_union(walls+[window])).area < 1


def test_open_plan_split_between_two_large_rooms_is_kept_and_straightened():
    walls = enclosure(100, 100, 600, 400)
    wobble = [(350+4*np.sin(y/9), y) for y in range(100, 401, 4)]
    living = Polygon([(104, 104), *wobble, (104, 396)]).buffer(0)
    kitchen = Polygon([(596, 104), *wobble, (596, 396)]).buffer(0)
    out = partition_rooms([room(1, 'Living', living), room(3, 'Kitchen', kitchen)], walls, [], SIZE, t_wall=T)
    assert sorted(f['class_label'] for f in out) == ['Kitchen', 'Living']
    shapes = rooms_of(out)
    assert shapes[0].intersection(shapes[1]).area < 1               # disjoint
    assert unary_union(shapes).area > .97*box(100, 100, 600, 400).area
    assert all(vertices(g) <= 10 for g in shapes)                   # interface straightened


def test_floating_island_with_no_wall_contact_is_absorbed():
    walls = enclosure(100, 100, 500, 400)
    bedroom = box(104, 104, 496, 396)
    island = Point(300, 250).buffer(35)
    out = partition_rooms([room(2, 'Bedroom', bedroom.difference(island)), room(10, 'Undefined', island)],
                          walls, [], SIZE, t_wall=T)
    assert [f['class_label'] for f in out] == ['Bedroom']
    assert shape(out[0]['geometry']).intersects(Point(300, 250))   # the island is filled in


def test_label_blob_bleeding_from_a_wall_is_absorbed():
    walls = enclosure(100, 100, 500, 400)
    blob = Point(104, 250).buffer(50).intersection(box(104, 104, 500, 396))
    blob = blob.union(Point(130, 200).buffer(14)).union(Point(120, 300).buffer(12))   # irregular
    bedroom = box(104, 104, 496, 396).difference(blob)
    out = partition_rooms([room(2, 'Bedroom', bedroom), room(10, 'Undefined', blob)],
                          walls, [], SIZE, t_wall=T)
    assert [f['class_label'] for f in out] == ['Bedroom']


def test_gap_between_room_and_wall_is_filled_but_unbounded_space_is_not():
    walls = enclosure(100, 100, 500, 400)
    inner = box(120, 120, 480, 380)                                 # leaves a 20px unlabelled gap
    balcony = box(560, 100, 690, 220)                               # outside, no walls around it
    out = partition_rooms([room(1, 'Living', inner), room(6, 'Balcony', balcony)], walls, [], SIZE, t_wall=T)
    living = [shape(f['geometry']) for f in out if f['class_id'] == 1][0]
    assert living.area > .99*box(100, 100, 500, 400).area
    outside = [shape(f['geometry']) for f in out if f['class_id'] == 6][0]
    assert outside.area < 1.03*balcony.area                         # no halo around a free balcony


def test_cell_without_evidence_is_dropped():
    walls = enclosure(100, 100, 300, 300)+enclosure(340, 100, 540, 300)
    out = partition_rooms([room(2, 'Bedroom', box(104, 104, 296, 296))], walls, [], SIZE, t_wall=T)
    assert len(out) == 1 and shape(out[0]['geometry']).centroid.x < 320


def test_door_closes_the_wall_gap_so_neighbouring_rooms_stay_separate():
    walls = [box(88, 88, 512, 100), box(88, 400, 512, 412), box(88, 100, 100, 400), box(500, 100, 512, 400),
             box(294, 100, 306, 220), box(294, 280, 306, 400)]       # shared wall with a gap
    door = box(294, 220, 306, 280)
    out = partition_rooms([room(2, 'Bedroom', box(104, 104, 292, 396)), room(4, 'Bath', box(308, 104, 496, 396))],
                          walls, [door], SIZE, t_wall=T)
    assert sorted(f['class_label'] for f in out) == ['Bath', 'Bedroom']
    bed, bath = [shape(f['geometry']) for f in sorted(out, key=lambda f: f['class_label'])]
    assert bed.intersection(bath).area < 1


def test_missed_wall_leaks_the_cell_but_rooms_do_not_flood_the_outside():
    walls = enclosure(100, 100, 500, 400)
    walls[1] = box(88, 400, 200, 412)                               # south wall missing for 300px
    walls.append(box(400, 400, 512, 412))
    out = partition_rooms([room(1, 'Living', box(110, 110, 490, 390))], walls, [], SIZE, t_wall=T)
    living = shape(out[0]['geometry'])
    assert living.bounds[3] < 400+2*T+1                             # stays near the plan
    assert living.area < 1.3*box(100, 100, 500, 400).area


def test_rooms_never_overlap_walls_or_each_other_and_keep_holes():
    walls = enclosure(100, 100, 500, 400)
    column = box(150, 240, 190, 280)                                # a free-standing 40px column inside Living
    walls.append(column)
    rooms = [room(1, 'Living', box(104, 104, 300, 396)), room(3, 'Kitchen', box(300, 104, 496, 396))]
    out = partition_rooms(rooms, walls, [], SIZE, t_wall=T)
    shapes = rooms_of(out)
    assert unary_union(shapes).intersection(unary_union(walls)).area < 1
    assert sum(g.area for g in shapes) == pytest.approx(unary_union(shapes).area, rel=1e-3)
    assert any(len(g.interiors) for g in shapes)                    # the column is a hole in the room


def test_every_output_is_valid_labelled_and_traceable():
    walls = enclosure(100, 100, 500, 400)
    feature = room(2, 'Bedroom', box(110, 110, 490, 390))
    feature['source_id'] = 'feature:7'
    feature['audit_source_id'] = 'element_00007'
    out = partition_rooms([feature], walls, [], SIZE, t_wall=T)
    assert out and all(shape(f['geometry']).is_valid for f in out)
    assert out[0]['source_id'] == 'feature:7' and out[0]['audit_source_id'] == 'element_00007'
    assert out[0]['repair_status'] == 'cell_partition'


def test_no_rooms_or_no_walls_is_safe():
    assert partition_rooms([], enclosure(100, 100, 500, 400), [], SIZE, t_wall=T) == []
    assert partition_rooms([room(2, 'Bedroom', box(110, 110, 490, 390))], [], [], SIZE)


def test_baseline_switch(monkeypatch):
    monkeypatch.delenv('FP_ROOM_FIT', raising=False)
    assert enabled()
    monkeypatch.setenv('FP_ROOM_FIT', 'baseline')
    assert not enabled()
