"""Sequential artifact-first evaluation; official test is gated on the freeze-v1 tag (check_test_gate).

python -m src.eval.runner run --dataset hackathon --inventory results/hackathon/data-audit/inventory.json --output outputs/hackathon/evaluation --limit 10
python -m src.eval.runner run --dataset val --output outputs/val-evaluation
python -m src.eval.runner report --output outputs/hackathon/evaluation
"""
from __future__ import annotations
import argparse
import contextlib
import io
import time
from pathlib import Path
import numpy as np
from PIL import Image
from src.eval.artifacts import ROOT,read_json,write_json,provenance,fingerprint,verified_record,seal_record
from src.eval.dataset import sha256
from src.eval import pathways, tier1_seg, tier2_vec,tier3_bim,compliance,report,artifact_metrics,tier2_walls
from src.eval.gt import parse_svg,rasterize_features


TEST_GATE_TAG='freeze-v1'
FROZEN_PATHS=['src','cleanup.py','ifc.py','scripts','web2','specs']


def check_test_gate():
    """The official test split runs only at the freeze tag: FP_TEST_GATE must name the tag,
    HEAD must be the tagged commit, and no frozen path may have uncommitted changes."""
    import os,subprocess
    if os.environ.get('FP_TEST_GATE')!=TEST_GATE_TAG:
        raise ValueError(f'official test is gated: set FP_TEST_GATE={TEST_GATE_TAG} (run once, after the freeze)')
    git=lambda *a:subprocess.run(['git',*a],cwd=ROOT,capture_output=True,text=True)
    tagged=git('rev-parse','--verify','-q',TEST_GATE_TAG+'^{commit}').stdout.strip()
    if not tagged or tagged!=git('rev-parse','HEAD').stdout.strip():
        raise ValueError(f'official test is gated: HEAD is not the {TEST_GATE_TAG} tag')
    if git('status','--porcelain','--untracked-files=no','--',*FROZEN_PATHS).stdout.strip():
        raise ValueError('official test is gated: frozen code has uncommitted changes')


def select_samples(dataset,inventory=None,include_bundles=True):
    if dataset=='hackathon':
        data=read_json(inventory)
        samples=[{**s,'cohort':'hackathon_'+('overlap_'+','.join(s.get('official_splits',[])) if s.get('official_splits') else 'no_exact_official_match')} for s in data['samples'] if s['status']!='quarantined_official_test']
        if include_bundles:samples += [{**s,'original_sample_id':s['sample_id'],'sample_id':'bundle/'+s['sample_id'],'svg':None,'cohort':'supplied_bundle_diagnostic'} for s in data.get('bundles',[]) if s['status']!='quarantined_official_test']
        excluded=[s['sample_id'] for s in data['samples']+data.get('bundles',[]) if s['status']=='quarantined_official_test']
        return samples,{'quarantined_official_test':excluded,'inventory_sha256':sha256(inventory),'inventory':str(Path(inventory).resolve()),'claim_scope':'separate hackathon diagnostic table; exact-hash overlap is not proof of independence'}
    from src.cubicasa import list_split
    if dataset=='test':
        check_test_gate()
        dev={x.replace('/','__') for x in read_json(ROOT/'outputs/geometry_validation/manifest.json')['ids']}
        samples=[{'sample_id':sample,'image':str(image),'svg':str(svg),'cohort':'official_test','status':'pending_parse'} for sample,image,svg in list_split('test',strict=True)]
        if dev & {s['sample_id'] for s in samples}:raise ValueError('development plan found in the official test split')
        return samples,{'official_split_sha256':sha256(ROOT/'data/cubicasa5k/test.txt'),'freeze_tag':TEST_GATE_TAG,'claim_scope':'official test split, evaluated once at the freeze-v1 tag; checkpoint and thresholds selected on validation'}
    if dataset!='val':raise ValueError('only hackathon, official val and gated test supported')
    dev=read_json(ROOT/'outputs/geometry_validation/manifest.json')['ids'];excluded={x.replace('/','__') for x in dev}
    samples=[{'sample_id':sample,'image':str(image),'svg':str(svg),'cohort':'held_out_validation','status':'pending_parse'} for sample,image,svg in list_split('val',strict=True) if sample not in excluded]
    return samples,{'excluded_development_ids':dev,'official_split_sha256':sha256(ROOT/'data/cubicasa5k/val.txt'),'claim_scope':'official validation excluding ten development plans; checkpoint selected on validation'}


class Predictor:
    def __init__(self,checkpoint):
        import torch
        import web2.backend as backend
        torch.set_num_threads(2);backend.CKPT_PATH=Path(checkpoint);backend._load_model()
        if backend.model is None:raise RuntimeError(backend._MODEL_ERROR)
        self.backend=backend;self.input_size=backend._MODEL_INPUT_SIZE
    def __call__(self,image):
        import torch
        import torch.nn.functional as F
        from src.infer import _preprocess
        from src.model import fuse_logits
        with Image.open(image) as source:pil=source.convert('RGB')
        with torch.inference_mode():
            bd,room=self.backend.model(_preprocess(pil,input_size=self.input_size))
            fused=fuse_logits(bd,room)
            mask=F.interpolate(fused[:,None].float(),size=(pil.height,pil.width),mode='nearest')[0,0].to(torch.uint8).cpu().numpy()
        return mask


def load_ground_truth(sample,size):
    if not sample.get('svg'):raise ValueError('no supported vector annotations supplied')
    if sample.get('status') not in {'parsed','pending_parse'}:
        raise ValueError(sample.get('error') or f'audit GT gate: {sample.get("status")}')
    features=parse_svg(sample['svg'],*size)
    from src.svg_to_mask import svg_to_mask
    vector,legacy=rasterize_features(features,*size),svg_to_mask(str(sample['svg']),*size)
    # Unrepaired plans must match the independent raster path exactly. Repaired
    # (self-intersecting) polygons may differ only by the raster disagreement recorded when each polygon was repaired.
    repairs={f['source_id']:f['gt_repair'] for f in features if 'gt_repair' in f}
    allowance=sum(r['raster_symdiff_px'] for r in repairs.values())
    difference=int((vector!=legacy).sum())
    if difference>allowance:
        raise ValueError('strict vector raster does not equal independent native raster path')
    return features


def bundle_diagnostics(sample,folder,size,network_mask=None):
    """Supplied artifacts are unverified predictions, never annotation ground truth."""
    source=Path(sample['directory']);result={'scope':'supplied output diagnostics, not accuracy','files':{p.name:sha256(p) for p in source.iterdir() if p.is_file()}}
    try:
        mask=np.asarray(Image.open(source/'mask_raw.png'))
        result['mask']={'shape':list(mask.shape),'unique_values':np.unique(mask).tolist(),'matches_image_dimensions':mask.shape==(size[1],size[0])}
        if network_mask is not None and mask.shape==network_mask.shape and mask.ndim==2 and mask.max()<=10:
            result['network_vs_supplied_mask_agreement_not_accuracy']=tier1_seg.evaluate(network_mask,mask)
    except Exception as exc:result['mask_error']=f'{type(exc).__name__}: {exc}'
    try:
        payload=read_json(source/'polygons.json')
        result['provided_polygon_counts']={k:len(payload.get(k,[])) for k in ('rooms','walls','doors','windows')}
        result['supplied_ifc_validation']=compliance.evaluate(source/'model.ifc',payload)
    except Exception as exc:result['ifc_error']=f'{type(exc).__name__}: {exc}'
    write_json(folder/'supplied_bundle_diagnostics.json',result)


def evaluate_saved(folder,gt,size,gt_skeleton=None):
    features=read_json(folder/'features.json');scene=read_json(folder/'scene.json')
    metrics={'tier3':tier3_bim.evaluate(features,gt,scene)}
    if gt is not None:
        # Geometry rasterization is a distinct postvectorization segmentation score.
        rendered=np.zeros((size[1],size[0]),np.uint8)
        for c in (1,2,3,4,5,6,10,7,8,9):rendered[tier2_vec.raster_union(tier2_vec.union(features,{c}),size)]=c
        truth=rasterize_features(gt,*size)
        metrics['tier1_geometry_raster']=tier1_seg.evaluate(rendered,truth)
        metrics['tier2']=tier2_vec.evaluate(features,gt,size,gt_skeleton=gt_skeleton)
    return metrics


def run(args):
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    samples,selection=select_samples(args.dataset,args.inventory,not args.no_bundles)
    if args.only_parsed:samples=[s for s in samples if s['status']=='parsed']
    total_selected_before_limit=len(samples)
    samples=samples[args.offset:args.offset+args.limit if args.limit else None]
    for s in samples:s['artifact_id']=fingerprint(s['sample_id'])[:16]
    if len({s['sample_id'] for s in samples})!=len(samples):raise ValueError('duplicate sample IDs')
    checkpoint=Path(args.checkpoint).resolve()
    import torch
    torch.set_num_threads(2)
    checkpoint_state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    checkpoint_manifest=checkpoint_state.get('manifest',{})
    checkpoint_input_size=int(checkpoint_manifest['settings']['INPUT_SIZE'])
    checkpoint_epoch=checkpoint_state.get('epoch')
    del checkpoint_state
    config={'dataset':args.dataset,'pathways':args.pathways,'checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),
            'checkpoint_manifest':checkpoint_manifest,'checkpoint_epoch':checkpoint_epoch,'checkpoint_input_size':checkpoint_input_size,
            'min_area':args.min_area,'inference':'whole_image nearest labels to native PNG canvas','ifc_scale_assumption_m_per_px':.01,'wall_height_assumption_m':3.,
            'coordinate_contract':'native PNG pixels, no SVG padding','boundary_tolerance_px':2,'wall_skeleton_max_samples':4000}
    identity=provenance(config);run_key=fingerprint(identity)
    manifest={'provenance':identity,'run_key':run_key,'samples':samples,'pathways':args.pathways,'selection':selection,
              'selected_before_offset_limit':total_selected_before_limit,'offset':args.offset,'limit':args.limit,'only_parsed':args.only_parsed}
    if (output/'run.json').exists():
        old=read_json(output/'run.json')
        if fingerprint(old)!=fingerprint(manifest):raise ValueError('run provenance/selection changed; use a new output directory (never mix source versions)')
    write_json(output/'run.json',manifest)
    predictor=None;run_start=time.monotonic()
    for index,sample in enumerate(samples):
        sample_start=time.monotonic();sample_folder=output/'samples'/sample['artifact_id'];sample_folder.mkdir(parents=True,exist_ok=True)
        input_hashes={k:sha256(sample[k]) for k in ('image','svg') if sample.get(k) and Path(sample[k]).is_file()}
        if sample.get('directory'):
            input_hashes['bundle_files']={p.name:sha256(p) for p in Path(sample['directory']).iterdir() if p.is_file()}
        key=fingerprint({'run_key':run_key,'sample':sample,'input_hashes':input_hashes})
        existing={p:verified_record(sample_folder/p.replace(':','_'),fingerprint([key,p])) for p in args.pathways}
        if all(existing.values()):
            print(f'[{index+1}/{len(samples)}] cached {sample["sample_id"]}',flush=True);continue
        gt=None;gt_error=None;prediction_error=None;mask=None;gt_skeleton=None;gt_segments=None;size=None
        # Existing verified pathways seal these shared files. Preserve them on a
        # partial resume; clear stale GT only when no current-key record survives.
        if not any(existing.values()):
            for name in ('gt_features.json','gt_mask.png','network_metrics.json'):
                (sample_folder/name).unlink(missing_ok=True)
        cached=sample_folder/'prediction.json';mask_path=sample_folder/'network_mask.png'
        if cached.exists() and mask_path.exists() and read_json(cached).get('key')==key and read_json(cached).get('mask_sha256')==sha256(mask_path):
            mask=np.asarray(Image.open(mask_path));input_size=read_json(cached)['input_size']
        try:
            with Image.open(sample['image']) as image:size=image.size
            if size[0]*size[1]>16_000_000:raise ValueError('image exceeds native16M pixel budget')
            try:
                gt=load_ground_truth(sample,size)
                write_json(sample_folder/'gt_features.json',gt)
                Image.fromarray(rasterize_features(gt,*size)).save(sample_folder/'gt_mask.png')
                gt_skeleton=tier2_vec.wall_skeleton(gt,size)
                gt_segments=tier2_walls.decompose_features(gt,size)
            except Exception as exc:gt_error=f'{type(exc).__name__}: {exc}';gt=None
            if any(p!='oracle' and existing[p] is None for p in args.pathways):
                try:
                    if mask is None:
                        if predictor is None:predictor=Predictor(checkpoint)
                        mask=predictor(sample['image']);input_size=predictor.input_size
                        Image.fromarray(mask).save(mask_path)
                        write_json(cached,{'key':key,'mask_sha256':sha256(mask_path),'input_size':input_size,'input_sha256':input_hashes,'run_key':run_key})
                except Exception as exc:prediction_error=f'{type(exc).__name__}: {exc}'
            if gt is not None and mask is not None:
                write_json(sample_folder/'network_metrics.json',tier1_seg.evaluate(mask,rasterize_features(gt,*size)))
            if sample.get('directory') and not (any(existing.values()) and (sample_folder/'supplied_bundle_diagnostics.json').exists()):
                bundle_diagnostics(sample,sample_folder,size,mask)
        except Exception as exc:prediction_error=f'{type(exc).__name__}: {exc}';gt_error=prediction_error
        for pathway in args.pathways:
            if existing[pathway]:continue
            folder=sample_folder/pathway.replace(':','_');folder.mkdir(exist_ok=True)
            record={'sample_id':sample['sample_id'],'cohort':sample['cohort'],'pathway':pathway,'cache_key':fingerprint([key,pathway]),
                    'run_key':run_key,'input_sha256':input_hashes,'gt_available':gt is not None,'gt_error':gt_error,'status':'ok','metrics':{},'timings':{}}
            try:
                if pathway=='oracle' and gt is None:
                    record.update(status='unavailable',error=gt_error)
                else:
                    if pathway!='oracle' and prediction_error:raise RuntimeError(prediction_error)
                    if size is None:raise RuntimeError('image dimensions unavailable')
                    source_mask=rasterize_features(gt,*size) if pathway=='oracle' else np.asarray(Image.open(sample_folder/'network_mask.png'))
                    source_size=input_size if pathway!='oracle' else checkpoint_input_size
                    before=time.monotonic();raw=pathways.vectorize(source_mask,source_size,args.min_area)
                    features,scene=pathways.apply(raw,size,pathway,folder);record['timings']['vectorize_cleanup_scene_s']=time.monotonic()-before
                    before=time.monotonic();record['metrics']=evaluate_saved(folder,gt,size,gt_skeleton);record['timings']['metrics_s']=time.monotonic()-before
                    if gt is not None and (sample_folder/'network_metrics.json').exists() and pathway!='oracle':record['metrics']['tier1_network']=read_json(sample_folder/'network_metrics.json')
                    before=time.monotonic()
                    try:
                        with (folder/'export.log').open('w') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                            payload=pathways.export(features,scene,size,folder)
                            record['compliance']=compliance.evaluate(folder/'model.ifc',payload)
                    except Exception as exc:
                        record['export_error']=f'{type(exc).__name__}: {exc}';record['compliance']={'express_pass':False,'ids_pass':False,'exported_host_pass':False,'opening_export_complete':False,'supplied_openings_host_complete':False,'ids_extended_pass':False,'project_checks_pass':False,'payload_checks_pass':False}
                        record['status']='failure'
                    record['timings']['ifc_export_validation_s']=time.monotonic()-before
                    if gt is not None:
                        # Pure functions over the artifacts just written (works from features/scene when no payload exists).
                        before=time.monotonic()
                        try:record['metrics'].update(artifact_metrics.evaluate_folder(folder,gt,size,gt_segments))
                        except Exception as exc:record['wall_opening_metrics_error']=f'{type(exc).__name__}: {exc}'
                        record['timings']['wall_opening_metrics_s']=time.monotonic()-before
            except Exception as exc:record.update(status='failure',error=f'{type(exc).__name__}: {exc}')
            # Include external mask/GT provenance explicitly; seal local pathway artifacts.
            record['shared_artifact_sha256']={p.name:sha256(p) for p in sample_folder.iterdir() if p.is_file()}
            seal_record(folder,record)
            print(f'[{index+1}/{len(samples)}] {sample["sample_id"]} {pathway}: {record["status"]} {record.get("error",record.get("export_error",""))} timings={record["timings"]}',flush=True)
        print(f'plan_s={time.monotonic()-sample_start:.2f} run_s={time.monotonic()-run_start:.2f}',flush=True)
    report.generate(output,args.report_output,args.bootstrap_repeats)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['run','report'])
    parser.add_argument('--output',required=True);parser.add_argument('--report-output');parser.add_argument('--dataset',choices=['hackathon','val','test'],default='hackathon')
    parser.add_argument('--inventory',default='results/hackathon/data-audit/inventory.json')
    parser.add_argument('--checkpoint',default='checkpoints/web3/hrnet_rtx3080_seed8964/best.pt')
    parser.add_argument('--pathways',nargs='+',choices=pathways.PATHWAYS,default=['raw','full','oracle'])
    parser.add_argument('--limit',type=int);parser.add_argument('--offset',type=int,default=0);parser.add_argument('--only-parsed',action='store_true');parser.add_argument('--no-bundles',action='store_true')
    parser.add_argument('--min-area',type=float,default=100);parser.add_argument('--bootstrap-repeats',type=int,default=2000)
    args=parser.parse_args()
    if args.limit is not None and args.limit<1:parser.error('--limit must be positive')
    if args.offset<0:parser.error('--offset must be nonnegative')
    if args.command=='report':report.generate(args.output,args.report_output,args.bootstrap_repeats)
    else:run(args)

if __name__=='__main__':main()
