import numpy as np
import pytest
from src.eval.gt import GTError, affine, parse_svg, rasterize_features
from src.svg_to_mask import svg_to_mask


def svg(tmp_path,body,attrs='width="100" height="100" viewBox="0 0 100 100"'):
    path=tmp_path/'model.svg';path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" {attrs}>{body}</svg>');return path


def test_nested_semantics_and_decorative_exclusion(tmp_path):
    path=svg(tmp_path,'''<g class="Space Bedroom"><polygon points="0,0 90,0 90,90 0,90"/></g>
    <g class="Wall"><polygon points="10,10 80,10 80,20 10,20"/>
      <g class="Door Swing"><g class="Threshold"><polygon points="20,10 30,10 30,20 20,20"/></g>
      <g class="Panel Right"><path d="M0 0 q10 0 10 10Z"/></g></g>
      <g class="Window Regular"><polygon points="40,10 50,10 50,20 40,20"/></g>
      <g class="Dimension"><g class="Wall"><polygon points="300,300 400,300 400,400"/></g></g></g>''')
    features=parse_svg(path,100,100)
    assert [f['class_id'] for f in features]==[2,7,8,9]
    mask=rasterize_features(features,100,100)
    assert mask[15,25]==8 and mask[15,45]==9 and mask[15,60]==7
    assert np.array_equal(mask,svg_to_mask(str(path),100,100))


def test_transform_applied_once_and_polygon_transform(tmp_path):
    path=svg(tmp_path,'''<g transform="translate(10,20)"><g class="Wall" transform="scale(2)">
      <polygon transform="translate(1,2)" points="0,0 10,0 10,5 0,5"/></g></g>''')
    coords=parse_svg(path,100,100)[0]['geometry']['coordinates'][0]
    assert coords[0]==(12.,24.) and coords[2]==(32.,34.)
    assert np.allclose(affine('rotate(90, 10, 10)') @ [10,0,1],[20,10,1])


@pytest.mark.parametrize('body,match',[
 ('<g class="Space Moon"><polygon points="0,0 10,0 10,10"/></g>','unknown room'),
 ('<g class="Wall"><polygon points="0,0 10,0 10"/></g>','complete points'),
 ('<g class="Wall"><polygon points="0,0 200,0 200,10"/></g>','outside native'),
 ('<g class="Wall"><polygon points="0,0 10,0 20,0"/></g>','invalid/degenerate'),
 ('<g class="Wall"><path d="M0 0 L10 0 L10 10Z"/></g>','unsupported semantic'),
 ('<g class="Wall" transform="scale(0)"><polygon points="0,0 10,0 10,10"/></g>','singular'),
 ('<g class="Wall"/>','no semantic'),
])
def test_strict_failures(tmp_path,body,match):
    with pytest.raises(GTError,match=match):parse_svg(svg(tmp_path,body),100,100)


BOWTIE='<g class="Wall"><polygon points="10,10 40,40 40,10 10,40"/></g>'


def test_bowtie_is_rejected_when_repair_disabled(tmp_path):
    with pytest.raises(GTError,match='invalid/degenerate'):parse_svg(svg(tmp_path,BOWTIE),100,100,repair_invalid=False)


def test_bowtie_repair_matches_training_mask_and_is_recorded(tmp_path):
    path=svg(tmp_path,BOWTIE)
    features=parse_svg(path,100,100)
    assert len(features)==2 and {f['source_id'] for f in features}=={'svg-group-0'}  # one wall, two lobes
    assert all(f['gt_repair']['method']=='make_valid' for f in features)
    assert all(len(f['geometry']['coordinates'])==1 for f in features)  # simple footprints only
    repaired=rasterize_features(features,100,100)
    legacy=svg_to_mask(str(path),100,100)
    band=(repaired!=legacy).sum()
    assert band<=features[0]['gt_repair']['edge_band_px']  # only edge pixels may differ
    assert repaired[25,12]==7 and repaired[25,38]==7 and repaired[12,25]==0  # even-odd: the waist stays empty


def test_valid_polygons_are_untouched_by_repair_path(tmp_path):
    features=parse_svg(svg(tmp_path,'<g class="Wall"><polygon points="10,10 80,10 80,20 10,20"/></g>'),100,100)
    assert len(features)==1 and 'gt_repair' not in features[0]


def test_viewbox_and_dimension_contract(tmp_path):
    body='<g class="Wall"><polygon points="0,0 10,0 10,10"/></g>'
    with pytest.raises(GTError,match='viewBox'):parse_svg(svg(tmp_path,body,'width="100" height="100" viewBox="10 0 100 100"'),100,100)
    assert parse_svg(svg(tmp_path,body),50,100)  # root extent is not PNG canvas
    with pytest.raises(GTError,match='invalid SVG width'):parse_svg(svg(tmp_path,body,'width="0" height="100"'),100,100)
    assert parse_svg(svg(tmp_path,body,'width="100.4" height="100.4" viewBox="0 0 100.4 100.4"'),100,100)


def test_visible_features_apply_occlusion_and_keep_source_ids():
    from shapely.geometry import box, mapping, shape
    from src.eval.gt import visible_features
    features=[{'class_id':2,'source_id':'room','geometry':mapping(box(0,0,10,10))},
              {'class_id':7,'source_id':'wall','geometry':mapping(box(0,0,10,2))},
              {'class_id':8,'source_id':'door','geometry':mapping(box(4,0,6,2))}]
    result=visible_features(features)
    assert sum(shape(f['geometry']).area for f in result if f['class_id']==2)==80
    assert sum(shape(f['geometry']).area for f in result if f['class_id']==7)==16
    assert {f['source_id'] for f in result}=={'room','wall','door'}


def test_reject_nested_viewport(tmp_path):
    with pytest.raises(GTError,match='nested SVG'):
        parse_svg(svg(tmp_path,'<svg x="10"><g class="Wall"><polygon points="0,0 10,0 10,10"/></g></svg>'),100,100)


def test_duplicate_svg_ids_are_distinct_instances_with_grouped_parts(tmp_path):
    path=svg(tmp_path,'''<g class="Wall" id="Wall"><polygon points="0,0 90,0 90,10 0,10"/>
      <g class="Door Swing" id="Door"><polygon points="10,0 15,0 15,10 10,10"/>
        <g class="Threshold"><polygon points="15,0 20,0 20,10 15,10"/></g></g>
      <g class="Door Swing" id="Door"><polygon points="40,0 50,0 50,10 40,10"/></g>
      <g class="Window Regular" id="Window"><polygon points="60,0 65,0 65,10 60,10"/></g>
      <g class="Window Regular" id="Window"><polygon points="70,0 75,0 75,10 70,10"/></g></g>
      <g class="Wall" id="Wall"><polygon points="0,20 90,20 90,30 0,30"/></g>''')
    features=parse_svg(path,100,100)
    doors=[f for f in features if f['class_id']==8]
    assert len(doors)==3 and doors[0]['source_id']==doors[1]['source_id']
    assert doors[0]['source_id']!=doors[2]['source_id']
    for cls in (7,8,9):
        group=[f for f in features if f['class_id']==cls]
        assert len({f['source_id'] for f in group})==2
        assert len({f['original_svg_id'] for f in group})==1
    assert features==parse_svg(path,100,100)


def test_runner_accepts_repaired_gt_but_still_rejects_raster_mismatch(tmp_path, monkeypatch):
    from src.eval import runner
    sample={'svg':svg(tmp_path,BOWTIE),'status':'parsed'}
    assert runner.load_ground_truth(sample,(100,100))  # repaired bow-tie: raster paths differ only at edges
    # An unrepaired plan must still match the independent raster path exactly.
    plain={'svg':svg(tmp_path,'<g class="Wall"><polygon points="10,10 80,10 80,20 10,20"/></g>'),'status':'parsed'}
    monkeypatch.setattr('src.svg_to_mask.svg_to_mask',lambda *a,**k:np.zeros((100,100),dtype=np.uint8))
    with pytest.raises(ValueError,match='strict vector raster'):
        runner.load_ground_truth(plain,(100,100))
