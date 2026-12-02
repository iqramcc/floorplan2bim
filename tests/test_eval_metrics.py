import json
import numpy as np
import pytest
from shapely.geometry import box,mapping
from src.eval import tier1_seg,tier2_vec,report,pathways
from src.eval.artifacts import write_json,seal_record,verified_record


def feature(poly,c=7,source=None):
    f={'class_id':c,'class_label':'Wall' if c==7 else 'LivingRoom','geometry':mapping(poly),'area_px':poly.area}
    if source is not None:f['source_id']=source
    return f


def test_tier1_missing_class_not_ignored():
    gt=np.zeros((20,20),np.uint8);gt[5:10,5:10]=7
    scores=tier1_seg.evaluate(np.zeros_like(gt),gt)
    assert scores['class_iou']['7']==0 and scores['class_boundary_f']['7']==0
    assert scores['class_iou']['8'] is None
    assert tier1_seg.evaluate(gt,gt)['miou']==1


def test_instances_fixed_denominator_and_prediction_fragments():
    gt=[feature(box(0,0,20,10),1,'room')]
    pred=[feature(box(0,0,8,10),1,'room'),feature(box(12,0,20,10),1,'room')]
    p=tier2_vec.instances(pred,{1},False);g=tier2_vec.instances(gt,{1})
    scores=tier2_vec.instance_scores(p,g)
    assert scores['pred_instances']==2 and scores['fragments_per_gt']==2
    assert scores['matched_iou_gt_denominator']==pytest.approx(.4)
    assert tier2_vec.instance_scores([],g)['matched_iou_gt_denominator']==0


def test_connected_wall_skeleton_translation():
    walls=[feature(box(5,5,50,10).union(box(25,5,30,45)))]
    a=tier2_vec.wall_skeleton(walls,(64,64))
    score=tier2_vec.skeleton_comparison(a,a)
    assert score['symmetric_centerline_chamfer_px']==0
    assert score['nearest_thickness_mae_px']==0
    assert score['prediction_graph']['junction_clusters']>=1
    assert score['nearest_angle_mae_deg']==0
    empty=tier2_vec.wall_skeleton([],(64,64))
    assert tier2_vec.skeleton_comparison(a,empty)['missing_wall_side']


def test_environment_restored(monkeypatch):
    monkeypatch.setenv('FP_WALL_FIT','custom')
    import os
    with pathways.stage_environment('ablate:wall'):
        assert os.environ['FP_WALL_FIT']=='baseline'
    assert os.environ['FP_WALL_FIT']=='custom'
    with pytest.raises(RuntimeError):
        with pathways.stage_environment('full'):
            assert 'FP_WALL_FIT' not in os.environ
            raise RuntimeError()
    assert os.environ['FP_WALL_FIT']=='custom'


def test_resume_detects_changed_local_and_shared_artifacts(tmp_path):
    folder=tmp_path/'raw';write_json(folder/'features.json',[]);write_json(tmp_path/'shared.json',{'mask':1})
    from src.eval.dataset import sha256
    seal_record(folder,{'cache_key':'key','shared_artifact_sha256':{'shared.json':sha256(tmp_path/'shared.json')}})
    assert verified_record(folder,'key')
    assert verified_record(folder,'other') is None
    write_json(tmp_path/'shared.json',{'mask':2})
    assert verified_record(folder,'key') is None


def test_report_retains_failures_and_paired_missing():
    records=[{'sample_id':'a','pathway':'raw','status':'ok','metrics':{'score':.2}},
             {'sample_id':'a','pathway':'full','status':'ok','metrics':{'score':.4}},
             {'sample_id':'b','pathway':'raw','status':'failure'}, {'sample_id':'b','pathway':'full','status':'failure'}]
    result=report.summarize(records,repeats=20)
    assert result['pathways']['raw']['attempted']==2
    assert result['pathways']['raw']['metrics']['score']['missing']==1
    assert result['paired_full_minus_raw']['score']['mean']==pytest.approx(.2)
    assert result['paired_full_minus_raw']['score']['missing_pairs']==1


def test_export_preserves_host_envelope():
    from src.scene_model import build_scene
    f=feature(box(0,0,100,10));f['host_geometry']=mapping(box(0,0,100,12))
    payload=pathways.export_payload([f],build_scene([f],(100,100)),(100,100))
    assert payload['walls'][0]['host_geometry']==f['host_geometry']


def test_selection_quarantines_and_namespaces_bundles(tmp_path):
    from src.eval.runner import select_samples
    inventory={'samples':[{'sample_id':'same','status':'parsed','official_splits':[]},{'sample_id':'test','status':'quarantined_official_test'}],
               'bundles':[{'sample_id':'same','status':'diagnostic_only'},{'sample_id':'test','status':'quarantined_official_test'}]}
    path=tmp_path/'inventory.json';write_json(path,inventory)
    samples,selection=select_samples('hackathon',path)
    assert [s['sample_id'] for s in samples]==['same','bundle/same']
    assert len(selection['quarantined_official_test'])==2


def test_audit_raster_mismatch_cannot_become_gt(monkeypatch):
    from src.eval import runner
    def forbidden(*args):raise AssertionError('rejected annotation must not be parsed')
    monkeypatch.setattr(runner,'parse_svg',forbidden)
    with pytest.raises(ValueError,match='raster_mismatch'):
        runner.load_ground_truth({'svg':'rejected.svg','status':'raster_mismatch'},(100,100))


def test_missing_record_keeps_cohort_denominator(tmp_path):
    write_json(tmp_path/'run.json',{'samples':[{'sample_id':'missing','artifact_id':'missing','cohort':'specific'}], 'pathways':['raw'],'run_key':'unused'})
    summary=report.generate(tmp_path,repeats=20)
    assert summary['cohorts']['specific']['pathways']['raw']['attempted']==1
    assert summary['cohorts']['specific']['pathways']['raw']['failures']==1


def test_wall_skeleton_detects_known_shift():
    a=tier2_vec.wall_skeleton([feature(box(10,10,50,14))],(64,64))
    b=tier2_vec.wall_skeleton([feature(box(10,15,50,19))],(64,64))
    score=tier2_vec.skeleton_comparison(a,b)
    assert score['symmetric_centerline_chamfer_px']==pytest.approx(5,abs=.15)
    assert score['centerline_precision_2px']==0
    assert score['centerline_recall_2px']==0


def test_partial_resume_oracle_preserves_raw_full_shared_seals(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from PIL import Image
    import torch
    from src.eval import runner
    from src.eval.artifacts import read_json,fingerprint
    image=tmp_path/'image.png';Image.fromarray(np.zeros((16,16),np.uint8)).save(image)
    checkpoint=tmp_path/'checkpoint.pt';torch.save({'manifest':{'settings':{'INPUT_SIZE':512}}},checkpoint)
    sample={'sample_id':'sample','image':str(image),'status':'parsed','cohort':'test'}
    monkeypatch.setattr(runner,'select_samples',lambda *args:([dict(sample)],{}))
    monkeypatch.setattr(runner,'provenance',lambda config:{'config':config})
    monkeypatch.setattr(runner,'load_ground_truth',lambda *args:[])
    monkeypatch.setattr(runner.tier2_vec,'wall_skeleton',lambda *args:{'stub':True})
    calls=[]
    class FakePredictor:
        input_size=512
        def __init__(self,*args):pass
        def __call__(self,*args):calls.append('predict');return np.zeros((16,16),np.uint8)
    monkeypatch.setattr(runner,'Predictor',FakePredictor)
    monkeypatch.setattr(runner.pathways,'vectorize',lambda *args:[])
    def apply(raw,size,pathway,folder):
        write_json(folder/'features.json',[]);write_json(folder/'scene.json',{});return [],{}
    monkeypatch.setattr(runner.pathways,'apply',apply)
    monkeypatch.setattr(runner.pathways,'export',lambda *args:{})
    monkeypatch.setattr(runner.compliance,'evaluate',lambda *args:{'express_pass':True})
    monkeypatch.setattr(runner,'evaluate_saved',lambda *args:{'metric':1.})
    args=SimpleNamespace(output=str(tmp_path/'run'),dataset='hackathon',inventory=None,no_bundles=False,only_parsed=False,offset=0,limit=None,
                         checkpoint=str(checkpoint),pathways=['raw','full','oracle'],min_area=100,report_output=None,bootstrap_repeats=10)
    runner.run(args)
    folder=tmp_path/'run'/'samples'/fingerprint('sample')[:16]
    originals={p:read_json(folder/p/'result.json') for p in ('raw','full')}
    (folder/'oracle'/'result.json').unlink()
    runner.run(args)
    assert calls==['predict']
    for pathway,record in originals.items():
        assert verified_record(folder/pathway,record['cache_key'])==record
    assert read_json(tmp_path/'run'/'report'/'summary.json')['pathways']['raw']['completed']==1
