"""Production vectorization/cleanup/scene/export adapters; serial environment scope."""
from contextlib import contextmanager
import copy
import os
from pathlib import Path
from src.eval.artifacts import write_json
PATHWAYS=('raw','full','oracle','ablate:wall','ablate:room','ablate:opening')


@contextmanager
def stage_environment(pathway):
    keys=('FP_WALL_FIT','FP_ROOM_FIT','FP_OPENING_FIT')
    old={key:os.environ.get(key) for key in keys}
    try:
        # Full is deterministic even if caller shell has legacy ablation switches.
        for key in keys:os.environ.pop(key,None)
        if pathway=='ablate:wall':os.environ['FP_WALL_FIT']='baseline'
        if pathway=='ablate:room':os.environ['FP_ROOM_FIT']='baseline'
        if pathway=='ablate:opening':os.environ['FP_OPENING_FIT']='baseline'
        yield
    finally:
        for key,value in old.items():
            if value is None:os.environ.pop(key,None)
            else:os.environ[key]=value


def vectorize(mask,input_size=512,min_area=100):
    from src.infer import vectorize_mask
    height,width=mask.shape;pixel_area=width*height/float(input_size**2)
    return vectorize_mask(mask,min_area=min_area,min_area_by_class={7:min(min_area,max(4.,16*pixel_area)),8:min(min_area,max(4.,12*pixel_area)),9:min(min_area,max(4.,12*pixel_area))})


def apply(raw,size,pathway,folder):
    if pathway not in PATHWAYS:raise ValueError(pathway)
    from cleanup import clean_features
    from src.scene_model import build_scene
    folder=Path(folder);write_json(folder/'input_features.json',raw)
    with stage_environment(pathway):
        features=copy.deepcopy(raw) if pathway=='raw' else clean_features(raw,image_size=size,audit=lambda stage,snapshot:write_json(folder/'stages'/f'{stage}.json',snapshot))
    write_json(folder/'features.json',features)
    scene=build_scene(features,size);write_json(folder/'scene.json',scene)
    return features,scene


def export_payload(features,scene,size):
    # Reuse editor adapter to retain wall host envelopes and scene support metadata.
    from web2.backend import _features_to_entries, validate_payload
    elements,rooms=_features_to_entries(features,scene)
    payload={'image_height':size[1], 'rooms':[], 'walls':[], 'doors':[], 'windows':[]}
    for entry in elements+rooms:
        kind={'wall':'walls','door':'doors','window':'windows','room':'rooms'}[entry['type']]
        payload[kind].append({**entry,'polygon':entry['vertices'],'type':entry['label']})
    return validate_payload(payload)


def export(features,scene,size,folder):
    from ifc import BIMPipeline
    folder=Path(folder);payload=export_payload(features,scene,size)
    write_json(folder/'ifc_payload.json',payload)
    BIMPipeline(scale=.01,default_wall_height=3.).run(str(folder/'ifc_payload.json'),str(folder/'model.ifc'))
    return payload
