import copy
import json
import numpy as np
import pytest
from cleanup import clean_features
from src.repair_audit import audit_mask, delta, render_crop, compare_policies
from src.vectorize_pipeline import rasterize_features


def feature(cid,points,id):
    from shapely.geometry import Polygon
    return dict(class_id=cid,class_label=str(cid),area_px=Polygon(points).area,
                audit_source_id=id,geometry={'type':'Polygon','coordinates':[points+[points[0]]]})


def test_mixed_effect_does_not_hide_damage():
    gt=np.array([[7,8,9,0]],dtype='uint8')
    before=np.array([[0,8,0,0]],dtype='uint8')
    after=np.array([[7,0,8,0]],dtype='uint8')
    result=delta(before,after,gt)
    assert result['outcome']=='mixed'
    assert result['corrected_pixels']==result['introduced_error_pixels']==1
    assert result['changed_pixels']==3 and result['net_correct_pixels']==0


def test_audit_observer_preserves_cleanup_and_input():
    features=[feature(7,[[5,5],[70,5],[70,15],[5,15]],'wall'),
              feature(8,[[25,30],[40,30],[40,40],[25,40]],'door'),
              feature(9,[[80,80],[95,80],[95,90],[80,90]],'window')]
    original=copy.deepcopy(features); snapshots=[]
    expected=clean_features(features,(100,100))
    actual=clean_features(features,(100,100),audit=lambda name,f:snapshots.append((name,f)))
    assert actual==expected and features==original
    assert snapshots[-1][1]==expected and len(snapshots)==9
    orphan = next(f for f in actual if f['audit_source_id']=='window')
    assert orphan['repair_status'] == 'unattached'  # retain evidence for review
    snapshots[0][1][0]['geometry']['coordinates'][0][0][0]=-100
    assert features==original and actual==expected


def test_crop_preserves_painter_order_and_holes():
    room=feature(1,[[0,0],[90,0],[90,90],[0,90]],'room')
    room['geometry']['coordinates'].append([[30,30],[60,30],[60,60],[30,60],[30,30]])
    wall=feature(7,[[40,0],[50,0],[50,90],[40,90]],'wall')
    fs=[wall,room];box=(20,20,70,70)
    assert np.array_equal(render_crop(fs,box),rasterize_features(fs,(100,100))[20:70,20:70])


def test_control_detects_deletion_of_correct_small_opening(tmp_path):
    mask=np.zeros((64,64),dtype='uint8'); mask[10:15,10:15]=8
    result=audit_mask(mask,mask.copy(),tmp_path/'audit')
    assert result['overall']['introduced_error_pixels']>0
    assert result['overall']['corrected_pixels']==0
    assert result['confidence_available'] is False
    assert (tmp_path/'audit'/'edits.jsonl').exists()
    assert json.loads((tmp_path/'audit'/'summary.json').read_text())==result


def test_splits_are_logged_as_one_lineage_edit(tmp_path):
    mask=np.zeros((100,100),dtype='uint8');mask[10:70,10:25]=7;mask[55:70,10:80]=7
    audit_mask(mask,mask,tmp_path/'audit',min_area=1)
    edits=[json.loads(line) for line in (tmp_path/'audit'/'edits.jsonl').read_text().splitlines()]
    split=[e for e in edits if e.get('action')=='split']
    assert split and len(split[0]['before'])==1 and len(split[0]['after'])>1


def test_rejects_wrong_resolution_rgb_and_invalid_probabilities(tmp_path):
    mask=np.zeros((16,16),dtype='uint8')
    with pytest.raises(ValueError):audit_mask(mask,mask[:8],tmp_path/'size')
    with pytest.raises(ValueError):audit_mask(np.zeros((16,16,3),dtype='uint8'),mask,tmp_path/'rgb')
    with pytest.raises(ValueError):audit_mask(mask,mask,tmp_path/'probs',probs=np.ones((11,16,16)))
    assert not (tmp_path/'size').exists()


def test_refuses_overwrite_and_zero_change(tmp_path):
    mask=np.zeros((16,16),dtype='uint8')
    result=audit_mask(mask,mask,tmp_path/'audit')
    assert result['overall']['outcome']=='no_raster_change'
    assert result['element_edit_count']==0
    with pytest.raises(FileExistsError):audit_mask(mask,mask,tmp_path/'audit')


def test_final_raster_matches_existing_pipeline(tmp_path):
    from src.vectorize_pipeline import vectorize_floorplan
    from PIL import Image
    mask=np.zeros((100,100),dtype='uint8')
    mask[15:80,15:80]=1;mask[10:15,10:90]=7;mask[10:85,10:15]=7
    mask[10:20,30:50]=8
    original=mask.copy()
    expected=vectorize_floorplan(mask)['clean_mask']
    result=audit_mask(mask,mask,tmp_path/'audit')
    name=result['stages'][-1]['stage']
    actual=np.asarray(Image.open(tmp_path/'audit'/f'{name}.png'))
    assert np.array_equal(actual,expected) and np.array_equal(mask,original)


def test_policy_diagnostic_null_zero_coverage_and_missing_confidence(tmp_path):
    (tmp_path/'plan').mkdir()
    (tmp_path/'results.json').write_text(json.dumps([{'id':'plan','status':'ok'},{'id':'bad','status':'failed'}]))
    records=[dict(source_id='wall',edit_id='e1',changed_pixels=10,corrected_pixels=0,
                  introduced_error_pixels=10,net_correct_pixels=-10,mean_class_probability=None,dark_pixel_fraction=.5)]
    (tmp_path/'plan'/'edits.jsonl').write_text('\n'.join(json.dumps(r) for r in records))
    compare_policies(tmp_path,tmp_path/'policies.json')
    result=json.loads((tmp_path/'policies.json').read_text())
    assert result['failed_plans']==1
    assert any(r['policy']=='high_class_probability_first' and r['status'].startswith('unavailable') for r in result['rows'])
    assert all(r['harmful_edit_fraction'] is None for r in result['rows'] if r.get('accepted')==0)
