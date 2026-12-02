#!/usr/bin/env python3
"""Freeze validation predictions once, then compare cleanup versions on identical inputs.

Run: .venv/bin/python scripts/geometry_validation.py --capture --tag baseline
     .venv/bin/python scripts/geometry_validation.py --tag after
Uses validation split only; overlap metrics are geometry diagnostics, not accuracy.
"""
from __future__ import annotations
import argparse, base64, importlib.util, io, json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import shape
from shapely.ops import unary_union
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'outputs/geometry_validation'
PALETTE=[(200,200,200,0),(141,211,199,210),(179,222,105,210),(253,180,98,210),(252,205,229,210),(128,177,211,210),(144,238,144,210),(192,57,43,240),(200,118,74,230),(160,212,232,230),(169,169,169,180)]

def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path); module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module);return module

def metrics(features,raw):
    valid=[(f,shape(f['geometry'])) for f in features]
    invalid=sum(not p.is_valid for _,p in valid)
    valid=[(f,p.buffer(0)) for f,p in valid if not p.is_empty]
    result={'invalid':invalid,'count':len(features),'counts':{str(c):sum(f['class_id']==c for f in features) for c in range(1,11)}}
    totals={};pairs={}
    for i,(f,p) in enumerate(valid):
        for g,q in valid[i+1:]:
            a=p.intersection(q).area
            if a<=.01:continue
            key='-'.join(map(str,sorted([f['class_id'],g['class_id']])))
            totals[key]=totals.get(key,0)+a;pairs[key]=pairs.get(key,0)+1
    result.update(overlap_area=totals,overlap_pairs=pairs)
    opens=[]
    for f,p in valid:
        c=f['class_id']
        if c not in (8,9):continue
        candidates=[shape(g['geometry']).buffer(0) for g in raw if g['class_id']==c]
        q=max(candidates,key=lambda q:p.intersection(q).area/max(p.union(q).area,1)) if candidates else None
        opens.append({'class':c,'area':p.area,'bounds':list(p.bounds),'rectangularity':p.area/max(p.minimum_rotated_rectangle.area,1),'expansion_ratio':p.area/max(q.area,1) if q is not None else None,'status':f.get('repair_status')})
    result['openings']=opens
    raw_unions={c:unary_union([shape(f['geometry']).buffer(0) for f in raw if f['class_id']==c]) for c in range(1,11)}
    result['class_area_outside_raw']={str(c):unary_union([p for f,p in valid if f['class_id']==c]).difference(raw_unions[c]).area for c in range(1,11)}
    result['raw_components_without_output_overlap']={str(c):sum(not any(f['class_id']==c and p.intersection(shape(g['geometry']).buffer(0)).area>.01 for f,p in valid) for g in raw if g['class_id']==c) for c in (7,8,9)}
    return result

def render(source,features,target):
    im=Image.open(source).convert('RGBA');layer=Image.new('RGBA',im.size);d=ImageDraw.Draw(layer)
    for f in features:
        c=f['class_id']
        if c not in (7,8,9):continue
        p=shape(f['geometry']);parts=list(p.geoms) if hasattr(p,'geoms') else [p]
        for part in parts:
            color=PALETTE[c][:3];pts=list(part.exterior.coords);d.polygon(pts,fill=(*color,85));d.line(pts,fill=(*color,255),width=2)
            for ring in part.interiors:d.polygon(list(ring.coords),fill=(0,0,0,0));d.line(list(ring.coords),fill=(*color,255),width=2)
    Image.alpha_composite(im,layer).convert('RGB').save(target)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--capture',action='store_true');ap.add_argument('--tag',default='after');args=ap.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    manifest=OUT/'manifest.json'
    if not manifest.exists():
        all_ids=[x.strip('/') for x in (ROOT/'data/cubicasa5k/val.txt').read_text().splitlines() if x.strip()]
        ids=[]
        for category in ('high_quality_architectural','colorful','high_quality'):
            subset=[x for x in all_ids if x.startswith(category+'/')];ids+=subset[:2]+[subset[len(subset)//2]]
        for extra in ('high_quality/13847','colorful/9395'):
            if extra not in ids:ids.append(extra)
        manifest.write_text(json.dumps({'split':'val','ids':ids,'min_area':100,'inference_mode':'whole_image'},indent=2))
    info=json.loads(manifest.read_text());ids=info['ids']
    if args.tag=='baseline':
        load_module('src.wall_runs',OUT/'baseline_code/wall_runs.py');clean=load_module('baseline_cleanup',OUT/'baseline_code/cleanup.py').clean_features
    else:
        from cleanup import clean_features as clean
    if args.capture:
        import requests
        (OUT/'model_status.json').write_text(json.dumps(requests.get('http://127.0.0.1:8001/status').json(),indent=2))
    report={}
    for plan in ids:
        folder=OUT/plan.replace('/','_');folder.mkdir(exist_ok=True);source=ROOT/'data/cubicasa5k'/plan/'F1_scaled.png';raw_path=folder/'raw_features.json'
        if not raw_path.exists():
            if not args.capture:raise RuntimeError('Missing frozen prediction; use --capture')
            with source.open('rb') as f:response=requests.post('http://127.0.0.1:8001/predict',files={'image':('plan.png',f,'image/png')},data={'repair':'false','min_area':'100'},timeout=180)
            response.raise_for_status();payload=response.json();rgba=np.asarray(Image.open(io.BytesIO(base64.b64decode(payload.pop('heatmap_b64')))).convert('RGBA'));mask=np.zeros(rgba.shape[:2],np.uint8)
            matched=np.zeros(mask.shape,bool)
            for c,color in enumerate(PALETTE):m=np.all(rgba==color,axis=-1);mask[m]=c;matched|=m
            if not matched.all():raise RuntimeError('Unknown heatmap colors')
            Image.fromarray(mask).save(folder/'mask.png');Image.open(source).save(folder/'source.png');(folder/'inference.json').write_text(json.dumps(payload))
            from src.infer import vectorize_mask
            raw=vectorize_mask(mask,min_area=100);raw_path.write_text(json.dumps(raw));render(source,raw,folder/'raw.png')
        raw=json.loads(raw_path.read_text());size=Image.open(source).size;features=clean(raw,image_size=size);(folder/f'{args.tag}_features.json').write_text(json.dumps(features));render(source,features,folder/f'{args.tag}.png');report[plan]=metrics(features,raw)
        print(plan,report[plan]['overlap_area'],flush=True)
    (OUT/f'{args.tag}_metrics.json').write_text(json.dumps(report,indent=2))
    thumbs=[]
    for plan in ids:
        folder=OUT/plan.replace('/','_');row=Image.new('RGB',(1500,550),'white');d=ImageDraw.Draw(row)
        for col,(label,path) in enumerate([('source',folder/'source.png'),('baseline',folder/'baseline.png'),(args.tag,folder/f'{args.tag}.png')]):
            if path.exists():im=Image.open(path);im.thumbnail((495,510));row.paste(im,(col*500,35));d.text((col*500+5,5),plan+' '+label,fill='black')
        row.save(folder/f'comparison_{args.tag}.png');thumbs.append(row)
    contact=Image.new('RGB',(1500,550*len(thumbs)),'white')
    for i,row in enumerate(thumbs):contact.paste(row,(0,i*550))
    contact.save(OUT/f'contact_{args.tag}.jpg')
if __name__=='__main__':main()
