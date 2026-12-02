"""FP_OPENING_FIT=baseline: raw openings, no host/gap fitting, everything else unchanged."""
import copy

import pytest
from shapely.geometry import Polygon, shape

import src.opening_constraints as oc
from cleanup import clean_features

SIZE = (300, 120)


def feature(cid, points, source_id):
    return dict(class_id=cid, class_label=str(cid), area_px=Polygon(points).area, source_id=source_id,
                geometry={'type': 'Polygon', 'coordinates': [[list(p) for p in points] + [list(points[0])]]})


def rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def plan():
    return [feature(7, rect(10, 50, 100, 62), 'wall-a'),
            feature(7, rect(120, 50, 210, 62), 'wall-b'),
            feature(8, rect(101, 49, 119, 63), 'door'),       # noisy door in the gap
            feature(9, rect(230, 40, 262, 70), 'orphan-window')]


def run(monkeypatch, mode):
    if mode is None:
        monkeypatch.delenv('FP_OPENING_FIT', raising=False)
    else:
        monkeypatch.setenv('FP_OPENING_FIT', mode)
    features = plan()
    original = copy.deepcopy(features)
    out = clean_features(features, SIZE)
    assert features == original
    return out


def by_source(features, cls):
    return {f['source_id']: f for f in features if f['class_id'] == cls}


def test_switch(monkeypatch):
    monkeypatch.delenv('FP_OPENING_FIT', raising=False)
    assert oc.enabled()
    monkeypatch.setenv('FP_OPENING_FIT', 'baseline')
    assert not oc.enabled()
    monkeypatch.setenv('FP_OPENING_FIT', 'fit')
    assert oc.enabled()


def test_default_fits_door_to_the_wall_gap(monkeypatch):
    door = by_source(run(monkeypatch, None), 8)['door']
    assert door['repair_status'] in ('aligned', 'aligned_gap')
    assert door['shape_fit_status'] == 'host_rectangle'


def test_baseline_skips_repair_stage_entirely(monkeypatch):
    monkeypatch.setattr(oc, 'repair_openings', lambda *a, **k: pytest.fail('opening fit must be skipped'))
    run(monkeypatch, 'baseline')


def test_baseline_keeps_raw_openings_without_a_host(monkeypatch):
    out = run(monkeypatch, 'baseline')
    for cls, name, points in ((8, 'door', rect(101, 49, 119, 63)), (9, 'orphan-window', rect(230, 40, 262, 70))):
        item = by_source(out, cls)[name]
        assert item['repair_status'] == 'unattached' and item['review_required']
        assert 'opening_host' not in item
        assert item['shape_fit_status'] == 'source_retained'
        assert shape(item['geometry']).symmetric_difference(Polygon(points)).area < 1e-6
        assert item['source_geometry'] == plan()[2 if cls == 8 else 3]['geometry']


def test_baseline_changes_only_opening_stage_for_walls_and_rooms(monkeypatch):
    fit = run(monkeypatch, None)
    raw = run(monkeypatch, 'baseline')
    key = lambda f: (f['class_id'], f['source_id'])
    # Wall material is cut by accepted openings only in the fitted pathway, so compare the
    # pre-cut host envelopes, which are produced before opening fitting.
    fit_hosts = sorted((key(f), f['host_geometry']) for f in fit if f['class_id'] == 7)
    raw_hosts = sorted((key(f), f['host_geometry']) for f in raw if f['class_id'] == 7)
    assert fit_hosts == raw_hosts
    assert sorted(f['source_id'] for f in raw if f['class_id'] in (8, 9)) == ['door', 'orphan-window']


def test_default_and_explicit_fit_are_identical(monkeypatch):
    assert run(monkeypatch, None) == run(monkeypatch, 'fit')


# --- identity gate on a real plan -------------------------------------------------------------
import json as _json
from pathlib import Path as _Path

_IDENTITY = _json.loads((_Path(__file__).parent/'data'/'identity_plan.json').read_text())


def _close(a, b, tol=1e-6):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k], tol) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_close(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return abs(a-b) <= tol
    return a == b


def test_default_output_is_identical_to_the_pre_change_reference(monkeypatch):
    """`expected_before_changes` was produced by cleanup.py before FP_OPENING_FIT, the threshold
    registry and the wall hairline repair existed (val plan without any of those defects)."""
    monkeypatch.delenv('FP_OPENING_FIT', raising=False)
    monkeypatch.delenv('FP_THRESHOLDS', raising=False)
    out = clean_features(copy.deepcopy(_IDENTITY['input']), tuple(_IDENTITY['image_size']))
    assert len(out) == len(_IDENTITY['expected_before_changes'])
    assert _close(out, _IDENTITY['expected_before_changes'])


def test_baseline_on_a_real_plan_keeps_raw_openings_and_all_other_stages(monkeypatch):
    monkeypatch.delenv('FP_OPENING_FIT', raising=False)
    fit = clean_features(copy.deepcopy(_IDENTITY['input']), tuple(_IDENTITY['image_size']))
    monkeypatch.setenv('FP_OPENING_FIT', 'baseline')
    raw = clean_features(copy.deepcopy(_IDENTITY['input']), tuple(_IDENTITY['image_size']))
    openings = [f for f in raw if f['class_id'] in (8, 9)]
    assert openings and all(f['repair_status'] == 'unattached' and 'opening_host' not in f for f in openings)
    for f in openings:
        assert shape(f['geometry']).symmetric_difference(shape(f['source_geometry'])).area < 1e-6
    hosts = lambda out: sorted(_json.dumps(f['host_geometry'], sort_keys=True) for f in out if f['class_id'] == 7)
    assert hosts(fit) == hosts(raw)                       # wall envelopes come from stages before opening fitting


def test_eval_pathway_sets_and_clears_only_the_opening_switch(monkeypatch):
    import os
    from src.eval.pathways import PATHWAYS, stage_environment
    assert 'ablate:opening' in PATHWAYS
    monkeypatch.setenv('FP_OPENING_FIT', 'baseline')  # caller's legacy shell value must not leak into full
    with stage_environment('full'):
        assert 'FP_OPENING_FIT' not in os.environ
    with stage_environment('ablate:opening'):
        assert os.environ['FP_OPENING_FIT'] == 'baseline'
        assert 'FP_WALL_FIT' not in os.environ and 'FP_ROOM_FIT' not in os.environ
    assert os.environ['FP_OPENING_FIT'] == 'baseline'  # restored afterwards
