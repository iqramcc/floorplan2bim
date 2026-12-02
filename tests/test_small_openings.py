import numpy as np
import pytest
from src.infer import vectorize_mask
from cleanup import clean_features


@pytest.mark.parametrize('scale', [1, 2])
def test_small_door_survives_both_filters_at_model_sampling_scale(scale):
    mask = np.zeros((512*scale, 512*scale), dtype=np.uint8)
    mask[20*scale:24*scale, 20*scale:40*scale] = 8
    mask[50*scale:54*scale, 20*scale:40*scale] = 2
    mask[90*scale:92*scale, 20*scale:22*scale] = 9
    area = 12*scale**2
    raw = vectorize_mask(mask, min_area=100*scale**2, min_area_by_class={8:area, 9:area})
    assert [f['class_id'] for f in raw] == [8]
    repaired = clean_features(raw, (512*scale,512*scale))
    assert len(repaired) == 1 and repaired[0]['class_id'] == 8
    assert repaired[0]['repair_status'] == 'unattached'


def test_explicit_legacy_scalar_filter_remains_available():
    mask = np.zeros((100,100), dtype=np.uint8)
    mask[20:24,20:40] = 8
    assert not vectorize_mask(mask, min_area=100)
    assert len(vectorize_mask(mask,min_area=100,min_area_by_class={8:12})) == 1


def test_small_predicted_wall_jamb_is_not_dropped_again_by_cleanup():
    mask = np.zeros((280,708),dtype=np.uint8)
    mask[30:34,30:50] = 7
    limits = {7:16*708*280/512**2}
    raw = vectorize_mask(mask,min_area=100,min_area_by_class=limits)
    assert len(raw)==1 and raw[0]['area_px']<60
    repaired = clean_features(raw,(708,280))
    assert repaired and all(f['class_id']==7 for f in repaired)
