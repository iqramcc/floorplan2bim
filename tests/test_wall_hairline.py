"""Zero-width spikes in wall host envelopes (real CubiCasa val plan 5679, full pathway input)."""
import json
from pathlib import Path

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon, shape
from shapely.ops import unary_union

import src.wall_graph_fit as wgf
from cleanup import clean_features

FIXTURE = json.loads((Path(__file__).parent/'data'/'spike_wall_5679.json').read_text())
HEIGHT = 942      # image height of that plan; the exporter maps y -> (H - y) * 0.01


def metres(ring, height=HEIGHT):
    return Polygon([(x*.01, (height-y)*.01) for x, y in ring])


def pieces(monkeypatch=None, repair=True):
    if monkeypatch is not None and not repair:
        monkeypatch.setattr(wgf, 'remove_hairlines', lambda geometry, height=None: geometry)
    return wgf.fit_walls(FIXTURE['geometry'], HEIGHT)


def union(rings):
    return unary_union([Polygon(r).buffer(0) for r in rings])


def test_fixture_reproduces_the_defect_without_the_repair(monkeypatch):
    broken = [r for r in pieces(monkeypatch, repair=False) if not metres(r).is_valid]
    assert broken, 'the real plan should expose a pixel-valid, metre-invalid remainder'
    assert all(Polygon(r).is_valid for r in broken)


def test_repaired_pieces_are_valid_in_pixels_and_metres():
    for ring in pieces():
        assert Polygon(ring).is_valid and metres(ring).is_valid
        # no zero-width strips or near-coincident vertex pairs remain
        assert shapely.minimum_clearance(Polygon(ring)) >= 1e-3
        n = len(ring)
        assert min(np.hypot(*np.subtract(ring[i], ring[(i+1) % n])) for i in range(n)) > 1e-3


def test_repair_only_removes_zero_area_material(monkeypatch):
    before = union(pieces(monkeypatch, repair=False))
    monkeypatch.undo()
    after = union(pieces())
    assert before.symmetric_difference(after).area < 1e-5          # px^2, on ~26,000 px^2 of wall
    assert abs(before.area-after.area) < 1e-5
    assert before.intersection(after).area/before.union(after).area > 1-1e-9


def test_geometry_valid_in_metres_is_returned_untouched():
    clean = Polygon([(0, 0), (10, 0), (10, 5), (0, 5)])
    assert wgf.remove_hairlines(clean, 100) is clean
    # near-duplicate vertices that stay valid after the transform are not a defect either
    nearly = Polygon([(0, 0), (10, 0), (10+1e-9, 0), (10, 5), (0, 5)])
    assert wgf.remove_hairlines(nearly, 100) is nearly


def test_spike_vertices_are_dropped_by_despike():
    ring = [(0, 0), (10, 0), (10, 20), (10+4e-9, 20), (10+4e-9, 5), (20, 5), (20, 30), (0, 30)]
    fixed, changed = wgf._despike_ring(ring)
    assert changed and len(fixed) == len(ring)-2
    assert abs(Polygon(fixed).area-Polygon(ring).area) < 1e-6
    assert wgf._despike_ring([(0, 0), (4, 0), (4, 4), (0, 4)]) == ([(0, 0), (4, 0), (4, 4), (0, 4)], False)


def test_repair_that_would_move_area_is_refused(monkeypatch):
    monkeypatch.setattr(wgf, 'HAIRLINE_AREA', 0.)
    pieces_ = pieces()
    assert any(not metres(r).is_valid for r in pieces_)   # nothing repaired; exporter snap remains the net


def test_clean_features_emits_export_valid_wall_envelopes():
    feature = {'class_id': 7, 'class_label': 'Wall', 'geometry': FIXTURE['geometry'],
               'area_px': float(shape(FIXTURE['geometry']).area)}
    out = clean_features([feature], image_size=(980, HEIGHT))
    walls = [f for f in out if f['class_id'] == 7]
    assert walls
    for wall in walls:
        host = shape(wall.get('host_geometry', wall['geometry']))
        assert host.is_valid and shapely.transform(host, lambda xy: np.column_stack(
            [xy[:, 0]*.01, (HEIGHT-xy[:, 1])*.01])).is_valid
