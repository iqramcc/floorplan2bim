"""Observe the existing mask cleanup path; GT labels never drive repair decisions.

Outcomes are raster fidelity diagnostics, not validated host/topology labels.
Compound cleanup operations are explicitly recorded as compound edits.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from cleanup import clean_features
from src.vectorize_pipeline import (
    morphological_cleanup, mask_to_features, rasterize_features, assign_ids_and_dedupe,
)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def validate_mask(mask):
    if mask.ndim != 2 or not np.issubdtype(mask.dtype, np.integer):
        raise ValueError('Expected a 2D integer class-index mask, not an RGB visualization')
    if mask.size == 0 or mask.min() < 0 or mask.max() > 10:
        raise ValueError('Mask class IDs must be 0..10')


def delta(before, after, gt):
    """Classify fixes and introduced errors separately, including mixed edits."""
    changed = before != after
    fixed = int(np.count_nonzero(changed & (before != gt) & (after == gt)))
    harmed = int(np.count_nonzero(changed & (before == gt) & (after != gt)))
    count = int(changed.sum())
    outcome = ('no_raster_change' if not count else 'mixed' if fixed and harmed else
               'improved' if fixed else 'harmed' if harmed else 'changed_but_still_wrong')
    return dict(changed_pixels=count, corrected_pixels=fixed, introduced_error_pixels=harmed,
                net_correct_pixels=fixed-harmed, outcome=outcome)


def metrics(mask, gt):
    cm = np.bincount((gt.astype(np.int64)*11+mask).ravel(), minlength=121).reshape(11,11)
    union = cm.sum(0)+cm.sum(1)-cm.diagonal()
    ious = [float(cm[i,i]/union[i]) if union[i] else None for i in range(11)]
    return dict(pixel_accuracy=float(np.mean(mask == gt)),
                miou_present_classes=float(np.mean([v for v in ious if v is not None])),
                class_iou=ious, confusion=cm.tolist(),
                foreground_pixels=int(np.count_nonzero(mask)),
                components_8_connected={str(c): int(cv2.connectedComponents((mask==c).astype('uint8'))[0]-1) for c in (7,8,9)})


def feature_stats(features):
    from shapely.geometry import shape
    invalid = 0
    for f in features:
        try:
            g = shape(f['geometry'])
            invalid += int(not g.is_valid or g.is_empty or g.area <= 0)
        except Exception:
            invalid += 1
    return dict(count=len(features), invalid_or_empty=invalid,
                class_counts=dict(Counter(str(f['class_id']) for f in features)))


def preview(out, original, gt, final):
    """Scientific mask comparison; resizing here is for display only."""
    from PIL import ImageDraw
    palette=np.array([[245,245,245],[166,206,227],[178,223,138],[251,154,153],
        [253,191,111],[202,178,214],[255,255,153],[45,45,45],[40,170,70],[45,110,230],[150,150,150]],dtype='uint8')
    damage=np.full((*gt.shape,3),245,dtype='uint8')
    damage[(original==gt)&(final!=gt)]=[210,40,40]
    damage[(original!=gt)&(final==gt)]=[30,160,70]
    damage[(original!=final)&(original!=gt)&(final!=gt)]=[240,170,30]
    panel=Image.new('RGB',(960,520),'white');draw=ImageDraw.Draw(panel)
    for i,(label,a) in enumerate([('Prediction',palette[original]),('GT raster',palette[gt]),
                                 ('Final reconstructed mask',palette[final]),('Red: damage; green: fix; amber: still wrong',damage)]):
        tile=Image.fromarray(a);tile.thumbnail((470,225),Image.Resampling.NEAREST)
        x=(i%2)*480;y=(i//2)*260
        draw.text((x+5,y+5),label,fill='black');panel.paste(tile,(x+5,y+27))
    panel.save(out/'comparison.png')


def groups(features):
    result = defaultdict(list)
    for f in features:
        result[f['audit_source_id']].append(f)
    return result


def bounds(features, width, height):
    pts = [p for f in features for ring in f['geometry']['coordinates'] for p in ring]
    if not pts:
        return (0,0,0,0)
    a=np.asarray(pts)
    return (max(0,int(np.floor(a[:,0].min()))-2), max(0,int(np.floor(a[:,1].min()))-2),
            min(width,int(np.ceil(a[:,0].max()))+3), min(height,int(np.ceil(a[:,1].max()))+3))


def render_crop(features, box):
    x0,y0,x1,y1=box
    local=[]
    for f in features:
        allpts=np.asarray([p for r in f['geometry']['coordinates'] for p in r])
        if not len(allpts) or allpts[:,0].max()<x0 or allpts[:,0].min()>=x1 or allpts[:,1].max()<y0 or allpts[:,1].min()>=y1:
            continue
        item=dict(f)
        item['geometry']={'type':'Polygon','coordinates':[
            [[x-x0,y-y0] for x,y in r] for r in f['geometry']['coordinates']]}
        local.append(item)
    return rasterize_features(local,(x1-x0,y1-y0))


def audit_mask(mask, gt, output, *, image=None, probs=None, min_area=100, simplify_eps=1., id_tolerance=4.):
    validate_mask(mask); validate_mask(gt)
    if mask.shape!=gt.shape:
        raise ValueError('Prediction/GT dimensions differ; implicit resizing is forbidden')
    if image is not None and image.shape!=mask.shape:
        raise ValueError('Source image must be native-size grayscale')
    if probs is not None:
        if probs.shape!=(11,*mask.shape) or not np.isfinite(probs).all() or probs.min()<0 or probs.max()>1 or not np.allclose(probs.sum(0),1,atol=1e-4):
            raise ValueError('Probabilities must be finite normalized [11,H,W] native-size values')
    out=Path(output); out.mkdir(parents=True,exist_ok=False)
    h,w=mask.shape
    stages=[]; edits=[]
    def save_stage(name, raster, features=None):
        Image.fromarray(raster.astype('uint8')).save(out/f'{name}.png')
        entry=dict(stage=name,metrics=metrics(raster,gt))
        if features is not None:
            write_json(out/f'{name}.json',{'coordinates':'native pixels, top-left origin','image_size':[w,h], 'features':features})
            entry['features']=feature_stats(features)
        stages.append(entry)
    save_stage('00_prediction',mask)
    Image.fromarray(gt.astype('uint8')).save(out/'ground_truth.png')
    morph=morphological_cleanup(mask)
    save_stage('01_morphology',morph)
    edits.append(dict(stage='morphology',unit='whole-stage compound operation',**delta(mask,morph,gt)))
    raw=mask_to_features(morph,simplify_eps=simplify_eps,min_area=min_area)
    for i,f in enumerate(raw): f['audit_source_id']=f'element_{i:05d}'
    before=copy.deepcopy(raw)
    before_mask=rasterize_features(before,(w,h))
    save_stage('02_polygonization',before_mask,before)
    edits.append(dict(stage='polygonization',unit='whole-stage compound operation',**delta(morph,before_mask,gt)))
    def observe(stage, after):
        nonlocal before,before_mask
        bg,ag=groups(before),groups(after)
        for source_id in sorted(bg.keys()|ag.keys()):
            old,new=bg.get(source_id,[]),ag.get(source_id,[])
            if [f['geometry'] for f in old]==[f['geometry'] for f in new]:
                continue
            box=bounds(old+new,w,h); x0,y0,x1,y1=box
            # Fixed incoming stage context; other edits in this stage are not applied.
            candidate=[f for f in before if f['audit_source_id']!=source_id]+new
            candidate.sort(key=lambda f:f.get('area_px',0),reverse=True)
            cid=(old or new)[0]['class_id']
            if x1<=x0 or y1<=y0:
                effect=dict(changed_pixels=0,corrected_pixels=0,introduced_error_pixels=0,net_correct_pixels=0,outcome='outside_canvas')
                conf=ink=None
            else:
                b=before_mask[y0:y1,x0:x1]; a=render_crop(candidate,box)
                effect=delta(b,a,gt[y0:y1,x0:x1]); changed=b!=a
                conf=float(probs[cid,y0:y1,x0:x1][changed].mean()) if probs is not None and changed.any() else None
                ink=float((image[y0:y1,x0:x1][changed]<170).mean()) if image is not None and changed.any() else None
            edits.append(dict(stage=stage,unit='one source element; compound operations may produce multiple pieces',
                source_id=source_id,class_id=cid,action='delete' if not new else 'split' if len(new)>len(old) else 'reshape',
                before=old,after=new,roi=list(box),mean_class_probability=conf,dark_pixel_fraction=ink,**effect))
        after_mask=rasterize_features(after,(w,h))
        save_stage(f'{len(stages):02d}_{stage}',after_mask,after)
        stages[-1]['delta_from_previous']=delta(before_mask,after_mask,gt)
        before,before_mask=copy.deepcopy(after),after_mask
    cleaned=clean_features(raw,(w,h),audit=observe)
    if cleaned!=before:
        raise AssertionError('Observer final snapshot differs from actual cleanup output')
    final=assign_ids_and_dedupe(copy.deepcopy(cleaned),id_tolerance)
    observe('id_deduplication',final)
    element_edits=[e for e in edits if 'source_id' in e]
    summary=dict(schema_version=1,image_size=[w,h],
        scope='Mask-only pipeline, raster fidelity outcomes. No audited object/host/connectivity GT.',
        settings=dict(min_area=min_area,simplify_eps_percent=simplify_eps,id_tolerance=id_tolerance),
        stages=stages,overall=delta(mask,before_mask,gt),edit_outcomes=dict(Counter(e['outcome'] for e in element_edits)),
        element_edit_count=len(element_edits),
        missing_metrics=['correct opening-host identity','GT room connectivity','human correction time'],
        confidence_available=probs is not None,
        caution='Individual edit effects use frozen stage context; they do not sum to sequential pipeline effects.')
    write_json(out/'summary.json',summary)
    preview(out,mask,gt,before_mask)
    with (out/'edits.jsonl').open('w') as f:
        for i,e in enumerate(edits): f.write(json.dumps(dict(edit_id=f'edit_{i:05d}',**e),allow_nan=False)+'\n')
    return summary


def compare_policies(run_dir, output, seed=20261001):
    """Offline isolated-edit ranking only, never a sequential-policy result."""
    results=json.loads((run_dir/'results.json').read_text()); edits=[]
    for r in results:
        if r['status']!='ok': continue
        for line in (run_dir/r['id']/'edits.jsonl').read_text().splitlines():
            e=json.loads(line)
            if 'source_id' in e and e['changed_pixels']>0:
                edits.append(dict(sample_id=r['id'],**e))
    policies={
        'random':lambda e: hashlib.sha256(f"{seed}:{e['sample_id']}:{e['edit_id']}".encode()).hexdigest(),
        'small_edit_first':lambda e:e['changed_pixels'],
        'high_image_support_first':lambda e:-e['dark_pixel_fraction'],
        'high_class_probability_first':lambda e:-e['mean_class_probability'],
        'oracle_net_correct_pixels':lambda e:-e['net_correct_pixels'],
    }
    rows=[]
    for name,key in policies.items():
        required={'high_image_support_first':'dark_pixel_fraction','high_class_probability_first':'mean_class_probability'}.get(name)
        if required and any(e[required] is None for e in edits):
            rows.append(dict(policy=name,status=f'unavailable: missing {required}'));continue
        order=sorted(edits,key=lambda e:(key(e),e['sample_id'],e['edit_id']))
        for fraction in (0.,.25,.5,.75,1.):
            n=int(len(order)*fraction); kept=order[:n]
            rows.append(dict(policy=name,status='ok',requested_coverage=fraction,accepted=n,total=len(order),
                realized_coverage=n/len(order) if order else None,
                harmful_edit_fraction=sum(e['introduced_error_pixels']>0 for e in kept)/n if n else None,
                sum_isolated_corrected_pixels=sum(e['corrected_pixels'] for e in kept),
                sum_isolated_introduced_error_pixels=sum(e['introduced_error_pixels'] for e in kept)))
    if output.exists():raise FileExistsError(output)
    write_json(output,dict(scope='Descriptive isolated-edit ranking on observed plans. No calibration, held-out evaluation, or joint repair execution. Pixel effects can overlap and must not be interpreted as sequential gains.',
        requested_plans=len(results),failed_plans=sum(r['status']!='ok' for r in results),
        eligible_edits=len(edits),rows=rows))


def prepare(args):
    from src.cubicasa import list_split
    from src import config
    triples=list_split('val',strict=True)
    if not 1<=args.count<=len(triples): raise ValueError('Count must be within validation split size')
    buckets=defaultdict(list)
    for row in triples: buckets[row[0].split('__')[0]].append(row)
    for rows in buckets.values(): rows.sort(key=lambda r: hashlib.sha256(f'{args.seed}:{r[0]}'.encode()).hexdigest())
    chosen=[]
    while len(chosen)<args.count:
        for category in sorted(buckets):
            if buckets[category] and len(chosen)<args.count: chosen.append(buckets[category].pop())
    samples=[]
    for id,png,svg in chosen:
        with Image.open(png) as im: size=list(im.size)
        samples.append(dict(id=id,image=str(png.resolve()),svg=str(svg.resolve()),image_size=size,
            image_sha256=digest(png),svg_sha256=digest(svg),human_audit_status='pending'))
    if args.out.exists(): raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    write_json(args.out,dict(schema_version=1,split='val',seed=args.seed,taxonomy=config.TAXONOMY_VERSION,
        selection='Deterministic balanced sampling across dataset quality categories; not style/complexity annotation.',
        split_sha256=digest(config.CUBICASA_SPLITS['val']),samples=samples))
    print(f'Selected {len(samples)} validation plans: {args.out}')


def run(args):
    from src.svg_to_mask import svg_to_mask
    from src import config
    from src.cubicasa import list_split
    manifest=json.loads(args.manifest.read_text())
    if manifest['split']!='val' or manifest['taxonomy']!=config.TAXONOMY_VERSION:
        raise ValueError('Pilot requires validation split and matching taxonomy')
    if manifest['split_sha256']!=digest(config.CUBICASA_SPLITS['val']): raise ValueError('Split changed')
    if args.limit is not None and args.limit<1: raise ValueError('Limit must be positive')
    samples=manifest['samples'][:args.limit] if args.limit else manifest['samples']
    official={id:(png.resolve(),svg.resolve()) for id,png,svg in list_split('val',strict=True)}
    if len({s['id'] for s in samples})!=len(samples): raise ValueError('Duplicate manifest sample IDs')
    for s in samples:
        if s['id'] not in official or (Path(s['image']).resolve(),Path(s['svg']).resolve())!=official[s['id']]:
            raise ValueError('Manifest sample is not the official validation image/SVG pair')
    args.out.mkdir(parents=True,exist_ok=False)
    write_json(args.out/'run.json',dict(mode='ground_truth_control' if args.gt_control else 'external_predictions',
        manifest_sha256=digest(args.manifest),prediction_directory=str(args.predictions) if args.predictions else None,
        code_sha256={p:digest(p) for p in ['cleanup.py','src/repair_audit.py','src/vectorize_pipeline.py','src/svg_to_mask.py','src/config.py']},
        requested_samples=len(samples),note='No model accuracy inference from ground-truth controls. Test split is untouched.'))
    results=[]
    for sample in samples:
        id=sample['id']
        try:
            for key in ('image','svg'):
                if digest(sample[key])!=sample[key+'_sha256']: raise ValueError(f'{key} hash changed')
            image=np.asarray(Image.open(sample['image']).convert('L'))
            h,w=image.shape
            if [w,h]!=sample['image_size']: raise ValueError('Manifest size mismatch')
            gt=svg_to_mask(sample['svg'],w,h)
            pred_path=args.predictions/f'{id}.png' if args.predictions else None
            pred=np.asarray(Image.open(pred_path)) if pred_path else gt.copy()
            prob_path=args.predictions/f'{id}.probs.npy' if args.predictions else None
            probs=np.load(prob_path,allow_pickle=False) if prob_path and prob_path.exists() else None
            result=audit_mask(pred,gt,args.out/id,image=image,probs=probs)
            results.append(dict(id=id,status='ok',prediction_sha256=digest(pred_path) if pred_path else None,
                probabilities_sha256=digest(prob_path) if probs is not None else None,
                overall=result['overall'],edit_outcomes=result['edit_outcomes'],element_edit_count=result['element_edit_count']))
        except Exception as e:
            results.append(dict(id=id,status='failed',error=f'{type(e).__name__}: {e}'))
        write_json(args.out/'results.json',results)
        print(id,results[-1]['status'],flush=True)
    write_json(args.out/'aggregate.json',dict(requested=len(samples),completed=sum(r['status']=='ok' for r in results),
        failed=sum(r['status']=='failed' for r in results),
        outcomes=dict(sum((Counter(r.get('edit_outcomes',{})) for r in results),Counter())),
        interpretation='Raster diagnostic only; no learned selector comparison or audited structural outcomes.'))
    if any(r['status']=='failed' for r in results): raise SystemExit(1)


def main():
    ap=argparse.ArgumentParser(description=__doc__); sub=ap.add_subparsers(dest='command',required=True)
    prep=sub.add_parser('prepare'); prep.add_argument('--count',type=int,default=50); prep.add_argument('--seed',type=int,default=20261001); prep.add_argument('--out',type=Path,required=True); prep.set_defaults(func=prepare)
    audit=sub.add_parser('run'); audit.add_argument('--manifest',type=Path,required=True); audit.add_argument('--out',type=Path,required=True); audit.add_argument('--limit',type=int)
    mode=audit.add_mutually_exclusive_group(required=True);mode.add_argument('--gt-control',action='store_true');mode.add_argument('--predictions',type=Path)
    audit.set_defaults(func=run)
    policies=sub.add_parser('policies');policies.add_argument('--run',type=Path,required=True);policies.add_argument('--out',type=Path,required=True)
    policies.set_defaults(func=lambda args:compare_policies(args.run,args.out))
    args=ap.parse_args();args.func(args)


if __name__=='__main__': main()
