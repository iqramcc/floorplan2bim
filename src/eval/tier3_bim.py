"""Structure diagnostics, separated from IFC validity and GT object matching."""
from src.eval.tier2_vec import instances, instance_scores, union, ROOMS


def evaluate(prediction,truth,scene):
    result={'scene_issues':scene.get('validation_issues',[])}
    for key,c in [('doors',8),('windows',9)]:
        entries=scene.get(key,[])
        result[key]={'predicted':len(entries),'accepted':sum(e.get('support_status')=='accepted' for e in entries),
                     'exactly_one_scene_host':sum(len(e.get('host_wall_ids',[]))==1 for e in entries)}
        if truth is not None:result[key]['placement']=instance_scores(instances(prediction,{c},False),instances(truth,{c}))
    if truth is not None:
        p,g=union(prediction,ROOMS).area,union(truth,ROOMS).area
        result['room_area_relative_absolute_error']=abs(p-g)/g if g else None
        result['room_count_absolute_error']=abs(len(instances(prediction,ROOMS,False))-len(instances(truth,ROOMS)))
    return result
