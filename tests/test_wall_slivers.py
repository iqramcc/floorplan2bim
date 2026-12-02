"""Zero-width wall residue (geometry-v11): dropped as the last step of clean_features.

Real CubiCasa5K val plans, full pathway inputs:
  * 6379 - slivers from planar ownership (`geom.difference(occupied)` between runs whose edges differ by ~5e-6 px)
  * 5734 - a sliver from the fallback wall fitter (the graph fit abstains on the big component) that
           reached the exported IFC as a degenerate IfcWall extrusion
"""
import copy
import json
from pathlib import Path

import pytest
from shapely.geometry import MultiPolygon, Polygon, box, mapping, shape
from shapely.ops import unary_union

import src.wall_graph_fit as wgf
import src.wall_slivers as ws
from cleanup import clean_features
from src.eval import compliance
from src.geometry_constraints import enforce_planar_constraints
from src.wall_slivers import drop_wall_slivers

DATA = Path(__file__).parent/'data'
PLANAR = json.loads((DATA/'sliver_planar_6379.json').read_text())
FALLBACK = json.loads((DATA/'sliver_fallback_5734.json').read_text())


def wall_polys(features):
    return [shape(f['geometry']) for f in features if f['class_id'] == 7]


def slivers(features):
    return [p for p in wall_polys(features) if p.area < 1. and ws.short_edge(p) < compliance.MIN_PAYLOAD_SHORT_EDGE_PX]


def run(fixture):
    return clean_features(copy.deepcopy(fixture['input']), tuple(fixture['image_size']))


@pytest.fixture
def no_removal(monkeypatch):
    """The pre-v11 behaviour: nothing is ever classed as a sliver."""
    monkeypatch.setattr(ws, 'is_sliver', lambda polygon: False)


# ---- the predicate ---------------------------------------------------------------------------------

@pytest.mark.parametrize('polygon', [
    box(0, 0, 16, 4.5e-6),                                              # strip between two almost-aligned walls
    box(0, 0, 4.5e-6, 16),
    Polygon([(0, 0), (10, 0), (10, 0)]),                                # no area at all
    Polygon([(0, 0), (30, 1e-3), (30, 1.5e-3)]),                          # tilted needle
    box(0, 0, 45, 2.7e-3),                                              # 45 px long, 0.12 px^2 (real plan a0bb8bb8)
    box(0, 0, 100, 5e-5),                                               # 100 px long, 5e-3 px^2
    box(0, 0, 45, 2.7e-3),                                              # 45 px long, 0.12 px^2 (real plan a0bb8bb8)
])
def test_zero_width_polygons_are_slivers(polygon):
    assert ws.is_sliver(polygon)


@pytest.mark.parametrize('polygon', [
    box(0, 0, 100, 1),                                                  # a 1 px wall (thinnest real wall)
    box(0, 0, 100, 0.5),
    box(0, 0, 4, 4),
    box(0, 0, 0.2, 0.2),                                                # 0.04 px^2, 0.2 px wide: small but 2-D
])
def test_real_walls_are_not_slivers(polygon):
    assert not ws.is_sliver(polygon)


def test_a_long_thin_strip_over_the_area_bound_is_kept():
    # Width alone is not enough: removal must stay bounded to MAX_AREA px^2 per polygon.
    strip = box(0, 0, 5000, 5e-3)
    assert strip.area > ws.MAX_AREA and not ws.is_sliver(strip)
    assert not ws.is_sliver(box(0, 0, 100, 0.5))                           # and a 50 px^2 half-pixel wall is a wall


def test_empty_polygon_is_a_sliver():
    assert ws.is_sliver(Polygon())


def test_thresholds_are_registered_and_not_looser_than_the_compliance_gate():
    from src import thresholds
    registry = thresholds.load_all()
    assert registry['wall_slivers.MIN_WIDTH']['default'] == 1e-2
    assert registry['wall_slivers.MAX_AREA']['default'] == 1.
    assert ws.MIN_WIDTH >= compliance.MIN_PAYLOAD_SHORT_EDGE_PX
    assert ws.MAX_AREA > 100*compliance.MIN_EXTENT


# ---- final filter -----------------------------------------------------------------------------------

def _wall(poly, **extra):
    return {'class_id': 7, 'class_label': 'Wall', 'geometry': mapping(poly), 'area_px': poly.area, **extra}


def _room(poly):
    return {'class_id': 1, 'class_label': 'LivingRoom', 'geometry': mapping(poly), 'area_px': poly.area}


def test_planar_stage_still_emits_the_residue_between_overlapping_runs():
    """Documents the source: the ownership stage leaves the strip; it is dropped last, in clean_features."""
    first = box(2539, 3104, 2686, 3124)
    second = box(2538.9999955, 3104, 2631, 3124)            # inside `first` except a 4.5e-6 px strip on its left edge
    out = enforce_planar_constraints([_wall(first), _wall(second)], (4000, 4000))
    assert sorted(round(shape(f['geometry']).area, 6) for f in out) == [9e-05, round(first.area, 6)]
    assert [f['class_id'] for f in drop_wall_slivers(out)] == [7]


def test_drop_wall_slivers_removes_only_residue_walls():
    walls = [_wall(box(0, 0, 100, 10)), _wall(box(0, 0, 16, 4.5e-6)), _wall(box(100, 0, 200, 10))]
    other = [_room(box(0, 10, 200, 100)), _room(box(0, 0, 50, 1e-5))]   # only walls are filtered
    out = drop_wall_slivers(walls + other)
    assert [f['class_id'] for f in out] == [7, 7, 1, 1]
    assert out[:2] == [walls[0], walls[2]] and out[2:] == other


def test_drop_wall_slivers_returns_the_same_list_without_residue():
    feats = [_wall(box(0, 0, 100, 10)), _wall(box(100, 0, 200, 10)), _room(box(0, 10, 200, 100))]
    assert drop_wall_slivers(feats) is feats


def test_drop_wall_slivers_handles_multipolygons():
    residue = MultiPolygon([box(0, 0, 16, 4.5e-6), box(30, 0, 46, 4.5e-6)])
    real = MultiPolygon([box(0, 0, 16, 4.5e-6), box(30, 0, 60, 10)])
    out = drop_wall_slivers([_wall(residue), _wall(real)])
    assert len(out) == 1 and shape(out[0]['geometry']).equals(real)


def test_real_plan_6379_has_no_wall_slivers():
    assert not slivers(run(PLANAR))


def test_real_plan_6379_reproduces_the_defect_without_the_filter(no_removal):
    found = slivers(run(PLANAR))
    assert found and all(p.area < 1e-3 for p in found)


def test_real_plan_6379_only_the_residue_is_removed(monkeypatch):
    kept = run(PLANAR)
    monkeypatch.setattr(ws, 'is_sliver', lambda polygon: False)
    raw = run(PLANAR)
    removed = [p for p in wall_polys(raw) if ws.short_edge(p) < ws.MIN_WIDTH and p.area < ws.MAX_AREA]
    assert removed and len(raw) - len(kept) == len(removed)
    union = lambda feats: unary_union(wall_polys(feats))
    assert union(raw).symmetric_difference(union(kept)).area < 1e-3
    for cls in (1, 2, 3, 4, 5, 6, 8, 9, 10):                # every other class is byte-identical
        pick = lambda feats: [f for f in feats if f['class_id'] == cls]
        assert pick(raw) == pick(kept)
    kept_keys = [json.dumps(f, sort_keys=True) for f in kept]
    raw_keys = [json.dumps(f, sort_keys=True) for f in raw if not (f['class_id'] == 7 and shape(f['geometry']) in removed)]
    assert kept_keys == raw_keys                          # walls too: only the residue records are gone


# ---- fallback fitter + export ---------------------------------------------------------------------

def test_fallback_fitter_residue_is_dropped_last_not_in_the_fitter():
    """The wall fitters are deliberately untouched: removing the residue there would renumber
    `wall_run_id`/`opening_host` and perturb the room partition (see src/wall_slivers.py)."""
    geometry = FALLBACK['input'][FALLBACK['wall_feature_index']]['geometry']
    height = FALLBACK['image_size'][1]
    assert wgf.fit_wall_network(geometry, image_height=height) is None       # the graph fit abstains: baseline path
    rings = wgf.fit_walls(geometry, height)
    assert len([r for r in rings if Polygon(r).area < 1e-3]) == 1            # the residue is born here ...
    out = run(FALLBACK)
    assert not slivers(out)                                                  # ... and gone from the pipeline output
    walls = wall_polys(out)
    assert len(walls) >= len(rings) - 1


def test_real_plan_5734_only_the_residue_is_removed(monkeypatch):
    kept = run(FALLBACK)
    monkeypatch.setattr(ws, 'is_sliver', lambda polygon: False)
    raw = run(FALLBACK)
    removed = [p for p in wall_polys(raw) if ws.short_edge(p) < ws.MIN_WIDTH and p.area < ws.MAX_AREA]
    assert len(removed) == 1 and len(raw) - len(kept) == 1
    # every remaining record is byte-identical, including wall_run_id and opening_host indices
    kept_keys = [json.dumps(f, sort_keys=True) for f in kept]
    raw_keys = [json.dumps(f, sort_keys=True) for f in raw if not (f['class_id'] == 7 and shape(f['geometry']) in removed)]
    assert kept_keys == raw_keys


def test_real_plan_5734_exports_a_valid_ifc_without_degenerate_walls(tmp_path):
    from src.eval.pathways import export, apply
    size = tuple(FALLBACK['image_size'])
    features, scene = apply(copy.deepcopy(FALLBACK['input']), size, 'full', tmp_path)
    export(features, scene, size, tmp_path)
    payload = json.loads((tmp_path/'ifc_payload.json').read_text())
    result = compliance.evaluate(tmp_path/'model.ifc', payload)
    assert result['payload_checks']['payload_walls_nondegenerate']['failed'] == 0
    assert result['project_checks']['walls_nondegenerate']['failed'] == 0
    assert result['express_pass'], result['express_errors'][:3]
    assert result['payload_checks_pass'] and result['project_checks_pass']


def test_real_plan_5734_the_old_pipeline_exported_the_degenerate_wall(tmp_path, no_removal):
    from src.eval.pathways import export, apply
    size = tuple(FALLBACK['image_size'])
    features, scene = apply(copy.deepcopy(FALLBACK['input']), size, 'full', tmp_path)
    export(features, scene, size, tmp_path)
    payload = json.loads((tmp_path/'ifc_payload.json').read_text())
    result = compliance.evaluate(tmp_path/'model.ifc', payload)
    assert result['payload_checks']['payload_walls_nondegenerate']['failed'] >= 1
    assert result['project_checks']['walls_nondegenerate']['failed'] >= 1
