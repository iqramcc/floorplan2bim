"""Plan-level bootstrap summaries with explicit missing/failure denominators."""
from collections import defaultdict
import csv
from pathlib import Path
import numpy as np
from src.eval.artifacts import read_json, write_json, verified_record, fingerprint


def flatten(value,prefix=''):
    result={}
    if isinstance(value,dict):
        for key,item in value.items():result.update(flatten(item,f'{prefix}.{key}' if prefix else key))
    elif isinstance(value,(float,int)) and not isinstance(value,bool):result[prefix]=value
    return result


def interval(values,seed=8964,repeats=2000):
    values=np.asarray(values,float)
    if not len(values):return None
    rng=np.random.default_rng(seed)
    # Bound memory for future checkpoint sweeps.
    means=np.concatenate([rng.choice(values,(min(128,repeats-start),len(values)),replace=True).mean(axis=1) for start in range(0,repeats,128)])
    return {'mean':float(values.mean()),'median':float(np.median(values)), 'ci95_mean':[float(x) for x in np.percentile(means,[2.5,97.5])],'n':len(values)}


def summarize(records,metadata=None,repeats=2000):
    grouped=defaultdict(list)
    for row in records:grouped[row['pathway']].append(row)
    result={'metadata':metadata or {},'bootstrap':{'unit':'plan','seed':8964,'replicates':repeats,'ci':'percentile 95%, mean; paired complete cases for differences'},'pathways':{},'paired_full_minus_raw':{}}
    for pathway,rows in grouped.items():
        metrics=defaultdict(list)
        for row in rows:
            for key,value in flatten(row.get('metrics',{})).items():
                if np.isfinite(value):metrics[key].append(value)
        compliance=[row.get('compliance',{}) for row in rows]
        result['pathways'][pathway]={'attempted':len(rows),'completed':sum(r['status']=='ok' for r in rows),
            'failures':sum(r['status']=='failure' for r in rows),'unavailable':sum(r['status']=='unavailable' for r in rows),
            'gt_evaluable':sum(r.get('gt_available',False) for r in rows),
            'metrics':{key:{**interval(v,repeats=repeats),'attempted_denominator':len(rows),'missing':len(rows)-len(v)} for key,v in metrics.items()},
            'compliance_fixed_denominator':{key:{'passed':sum(c.get(key) is True for c in compliance),'denominator':len(rows),'rate':sum(c.get(key) is True for c in compliance)/len(rows)} for key in ('express_pass','ids_pass','exported_host_pass','opening_export_complete','supplied_openings_host_complete','ids_extended_pass','project_checks_pass','payload_checks_pass')}}
    raw={r['sample_id']:r for r in grouped.get('raw',[])};full={r['sample_id']:r for r in grouped.get('full',[])}
    differences=defaultdict(list)
    for sample in sorted(raw.keys() & full.keys()):
        a,b=flatten(raw[sample].get('metrics',{})),flatten(full[sample].get('metrics',{}))
        for key in a.keys() & b.keys():
            if np.isfinite(a[key]) and np.isfinite(b[key]):differences[key].append(b[key]-a[key])
    result['paired_full_minus_raw']={key:{**interval(v,repeats=repeats),'paired_selected_denominator':len(raw.keys() | full.keys()),'missing_pairs':len(raw.keys() | full.keys())-len(v)} for key,v in differences.items()}
    return result


def generate(run_dir,output=None,repeats=2000):
    root=Path(run_dir);manifest=read_json(root/'run.json');records=[]
    for sample in manifest['samples']:
        for pathway in manifest['pathways']:
            path=root/'samples'/sample['artifact_id']/pathway.replace(':','_')/'result.json'
            if path.exists():
                record=read_json(path)
                key=fingerprint({'run_key':manifest['run_key'],'sample':sample,'input_hashes':record.get('input_sha256',{})})
                checked=verified_record(path.parent,fingerprint([key,pathway]))
                if checked and checked.get('run_key')==manifest['run_key']:records.append(checked)
                else:records.append({'sample_id':sample['sample_id'],'cohort':sample.get('cohort') or 'unknown','pathway':pathway,'status':'failure','error':'artifact/provenance integrity failure'})
            else:records.append({'sample_id':sample['sample_id'],'cohort':sample.get('cohort') or 'unknown','pathway':pathway,'status':'failure','error':'missing artifact record'})
    summary=summarize(records,manifest,repeats)
    summary['cohorts']={cohort:summarize([r for r in records if r.get('cohort')==cohort],{'cohort':cohort},repeats) for cohort in sorted({r.get('cohort','unknown') for r in records})}
    out=Path(output or root/'report');out.mkdir(parents=True,exist_ok=True)
    write_json(out/'summary.json',summary)
    flat=[{'sample_id':r['sample_id'],'cohort':r.get('cohort'),'pathway':r['pathway'],'status':r['status'],'error':r.get('error',''),'gt_error':r.get('gt_error',''),'export_error':r.get('export_error',''),'run_key':r.get('run_key'),'cache_key':r.get('cache_key'),**flatten(r.get('metrics',{})),**{'compliance.'+k:v for k,v in r.get('compliance',{}).items() if isinstance(v,(bool,int,float,str))},**{'compliance.'+k:v for k,v in flatten(r.get('compliance',{})).items()}} for r in records]
    fields=['sample_id','pathway','status','error']+sorted(set().union(*(row.keys() for row in flat))-{'sample_id','pathway','status','error'})
    with (out/'per_plan.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(flat)
    write_json(out/'failures.json',[r for r in records if r['status']!='ok' or r.get('gt_error') or r.get('export_error')])
    return summary
