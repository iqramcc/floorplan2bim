from copy import deepcopy

from shapely.geometry import Polygon, box, mapping, shape

from src.room_constraints import regularize_room_boundaries


def feature(cls, geom):
    return dict(class_id=cls, geometry=mapping(geom), area_px=geom.area, source_geometry=mapping(geom))


def stair_room():
    top = [(x, 10 + (.35 if x % 2 else 0)) for x in range(10, 91)]
    return Polygon(top + [(90, 90), (10, 90)])


def test_simplifies_jitter_without_relabeling_or_input_mutation():
    room = stair_room()
    features = [feature(10, room)]
    original = deepcopy(features)
    result = regularize_room_boundaries(features, (512, 512))
    assert features == original
    repaired = shape(result[0]['geometry'])
    assert result[0]['class_id'] == 10
    assert len(repaired.exterior.coords) < len(room.exterior.coords)/2
    assert room.boundary.hausdorff_distance(repaired.boundary) <= 1
    assert result[0]['source_geometry'] == original[0]['source_geometry']


def test_neighbour_and_structural_obstacles_cannot_be_invaded():
    room = stair_room()
    neighbour = box(10, 0, 90, 11).difference(room)
    wall = box(0, 0, 10, 100)
    result = regularize_room_boundaries([feature(1, room), feature(2, neighbour), feature(7, wall)], (512, 512))
    repaired = [shape(f['geometry']) for f in result]
    assert repaired[0].intersection(repaired[1]).area < 1e-7
    assert repaired[0].intersection(repaired[2]).area < 1e-7


def test_hole_and_narrow_undefined_corridor_survive():
    room = Polygon([(0,0),(100,0),(100,100),(0,100)],
                   [[(20,20),(21,20),(21,80),(20,80)]])
    corridor = box(20,20,21,80)
    result = regularize_room_boundaries([feature(1, room), feature(10, corridor)], (512, 512))
    assert len(shape(result[0]['geometry']).interiors) == 1
    assert shape(result[1]['geometry']).equals(corridor)
    assert shape(result[0]['geometry']).intersection(corridor).area == 0


def test_concave_room_does_not_become_bounding_rectangle():
    room = Polygon([(0,0),(100,0),(100,20),(20,20),(20,100),(0,100)])
    result = regularize_room_boundaries([feature(1, room)], (512,512))
    assert shape(result[0]['geometry']).equals(room)
