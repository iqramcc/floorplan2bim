from dataclasses import FrozenInstanceError
import json
import pytest
from shapely.geometry import box, Polygon, mapping
from src.scene_model import build_scene, build_scene_model, Room
from src.config import INDEX_TO_LABEL


def feature(cls,polygon,**kw):
    return dict(class_id=cls,geometry=mapping(polygon),**kw)


def test_frozen_taxonomy_and_holes_survive():
    polygon=Polygon([(0,0),(50,0),(50,50),(0,50)],holes=[[(10,10),(10,20),(20,20),(20,10)]])
    result=build_scene([feature(10,polygon)],(100,100))
    room=result['rooms'][0]
    assert room['semantic_class_id']==10 and room['semantic_label']==INDEX_TO_LABEL[10]
    assert room['entity_type']=='Room'
    assert len(room['geometry']['coordinates'])==2
    assert room['area_px']==2400
    json.dumps(result,allow_nan=False)
    model=build_scene_model([feature(10,polygon)],(100,100))
    assert isinstance(model.rooms[0],Room)
    with pytest.raises(FrozenInstanceError): model.rooms[0].id='other'


def test_ids_and_scene_independent_of_feature_order_and_ring_start():
    a=feature(7,box(0,0,30,10),wall_run_id='wall:0',host_geometry=mapping(box(0,0,40,10)))
    b=feature(8,box(30,0,40,10),repair_status='aligned',opening_host={
        'wall_indices':[0],'axis':[1,0],'thickness_px':10})
    c=feature(2,box(0,20,50,50))
    one=build_scene([a,b,c],(100,100));two=build_scene([c,b,a],(100,100))
    assert one==two
    assert one['doors'][0]['host_wall_ids']==[one['walls'][0]['id']]
    assert one['doors'][0]['support_status']=='accepted'
    ring=list(a['geometry']['coordinates'][0])[:-1]; ring=ring[2:]+ring[:2];ring.reverse()
    a['geometry']['coordinates']=[ring+[ring[0]]]
    assert build_scene([a,b,c],(100,100))['walls'][0]['id']==one['walls'][0]['id']


def test_unresolved_opening_never_accepted_and_missing_refs_reported():
    door=feature(8,box(5,0,10,10),repair_status='aligned',opening_host={
        'wall_ids':['does_not_exist'],'axis':[1,0],'thickness_px':10})
    result=build_scene([door],(100,100))['doors'][0]
    assert result['support_status']=='unresolved'
    assert result['needs_review']
    assert 'missing_host_reference' in result['validation_issues']


def test_invalid_polygon_retained_and_flagged_not_repaired():
    bowtie=Polygon([(0,0),(20,20),(0,20),(20,0)])
    result=build_scene([feature(4,bowtie)],(100,100))['rooms'][0]
    assert result['needs_review']
    assert any(x.startswith('invalid_polygon') for x in result['validation_issues'])
    assert result['geometry']['coordinates'][0]==[list(p) for p in bowtie.exterior.coords]


def test_raw_repaired_evidence_is_explicit_without_fabricating_source():
    first=feature(7,box(0,0,20,10),source_geometry=mapping(box(0,0,19,10)),repair_status='straight')
    result=build_scene([first,feature(2,box(20,20,50,50))],(100,100))
    assert result['walls'][0]['evidence']['geometry_changed'] is True
    assert result['rooms'][0]['evidence']['source_available'] is False
    assert result['rooms'][0]['evidence']['geometry_changed'] is None


def test_distant_host_id_cannot_certify_opening():
    wall=feature(7,box(0,0,20,5),wall_run_id='persistent-wall')
    opening=feature(9,box(80,80,90,85),repair_status='aligned',opening_host={
        'wall_ids':['persistent-wall'],'axis':[1,0],'thickness_px':5})
    result=build_scene([wall,opening],(100,100))['windows'][0]
    assert result['support_status']=='unresolved'
    assert 'host_geometry_mismatch' in result['validation_issues']


def test_nonfinite_coordinate_rejected_and_unknown_class_not_guessed():
    with pytest.raises(ValueError,match='finite'):
        build_scene([{'class_id':7,'geometry':{'type':'Polygon','coordinates':[[[0,0],[float('nan'),2],[2,0],[0,0]]]}}],(100,100))
    result=build_scene([feature(99,box(0,0,20,20))],(100,100))
    assert not result['rooms'] and result['validation_issues']


def test_precut_wall_reference_resolves_to_nearby_split_part_not_final_index():
    left=feature(7,box(0,0,20,5),wall_run_id='wall:7',host_geometry=mapping(box(0,0,30,5)))
    far=feature(7,box(80,0,100,5),wall_run_id='wall:7')
    door=feature(8,box(20,0,30,5),repair_status='aligned',opening_host={
        'wall_indices':[7],'axis':[1,0],'thickness_px':5})
    scene=build_scene([door,far,left],(100,100))
    opening=scene['doors'][0]
    assert opening['support_status']=='accepted'
    assert len(opening['host_wall_ids'])==1
    actual=next(w for w in scene['walls'] if w['id']==opening['host_wall_ids'][0])
    assert actual['bounds']==[0.,0.,20.,5.]


def test_invalid_hole_is_flagged_without_filling_it():
    polygon=Polygon([(0,0),(20,0),(20,20),(0,20)],holes=[[(30,30),(40,30),(40,40),(30,40)]])
    room=build_scene([feature(2,polygon)],(100,100))['rooms'][0]
    assert len(room['geometry']['coordinates'])==2
    assert room['needs_review']
    assert any(i.startswith('invalid_polygon') for i in room['validation_issues'])


def test_full_gap_needs_opposite_jambs_or_full_host_envelope():
    wall=feature(7,box(0,0,20,5),wall_run_id='wall:0')
    opening=feature(8,box(20,0,40,5),repair_status='aligned_gap',opening_host={
        'wall_indices':[0],'axis':[1,0],'thickness_px':5})
    first=build_scene([wall,opening],(100,100))['doors'][0]
    assert first['support_status']=='unresolved'
    assert 'incomplete_gap_support' in first['validation_issues']
    wall['host_geometry']=mapping(box(0,0,50,5))
    second=build_scene([wall,opening],(100,100))['doors'][0]
    assert second['support_status']=='accepted'
    wall.pop('host_geometry')
    other=feature(7,box(40,0,60,5),wall_run_id='wall:1')
    opening['opening_host']['wall_indices']=[0,1]
    third=build_scene([wall,opening,other],(100,100))['doors'][0]
    assert third['support_status']=='accepted'


def test_room_name_does_not_certify_enclosure():
    room=build_scene([feature(2,box(0,0,20,20))],(100,100))['rooms'][0]
    assert room['boundary_kind']=='predicted_semantic_region'
    assert room['semantic_label']=='Bedroom'


def test_rectangular_shape_fit_does_not_certify_missing_host():
    door = feature(8, box(20,20,60,30), repair_status='unattached',
                   shape_fit_status='source_rectangle', review_required=True,
                   source_geometry=mapping(Polygon([(20,20),(40,20),(40,21),(60,21),(60,30),(20,30)])))
    obj = build_scene([door], (100,100))['doors'][0]
    assert obj['evidence']['shape_fit_status'] == 'source_rectangle'
    assert obj['evidence']['source_available']
    assert obj['support_status'] == 'unresolved'
    assert obj['needs_review']
    assert len(obj['geometry']['coordinates'][0]) == 5
