import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import src.thresholds as thresholds

ROOT = Path(__file__).resolve().parents[1]

# Production defaults at the time the registry was introduced (identity-verified against a
# before/after hash snapshot of clean_features on 1,518 saved inputs). Changing one of these
# on purpose is fine; do it knowingly and re-run scripts/snapshot_cleanup.py.
EXPECTED_DEFAULTS = {
    'cleanup.MIN_AREA_WALL': 60, 'cleanup.MIN_AREA_DOOR': 80, 'cleanup.MIN_AREA_WINDOW': 80,
    'cleanup.WALL_GRID_SNAP_TOL': .75, 'cleanup.WALL_CORNER_REACH': 1.6,
    'wall_runs.SUPPORTED_SNAP_TOL': .75, 'wall_runs.SUPPORTED_SNAP_COVERAGE': .85,
    'wall_runs.FALLBACK_EDGE_TOL_FRAC': .2,
    'wall_graph_fit.EDGE_TOL_FRAC': .5, 'wall_graph_fit.HOLE_FILL_T2': 3., 'wall_graph_fit.AXIS_SNAP_DEG': 3.,
    'wall_graph_fit.MIN_RUN_T': 1.5, 'wall_graph_fit.RUN_INSIDE_MIN': .75,
    'wall_graph_fit.RUN_OUTSIDE_MAX': .03, 'wall_graph_fit.RDP_EPS_T': .3,
    'opening_constraints.JAMB_REACH_FRAC': .12, 'opening_constraints.SOURCE_COVERAGE': .88,
    'opening_constraints.SOURCE_IOU': .80, 'opening_constraints.SOURCE_BOUNDARY_PX': 2.25,
    'opening_constraints.SOURCE_SOLIDITY': .55, 'opening_constraints.MAX_THICKNESS_FRAC': .08,
    'opening_constraints.CROSS_SIZE_FRAC': .12, 'opening_constraints.GAP_MAX_FRAC': .4,
    'opening_constraints.GAP_ENDPOINT_FRAC': .55, 'opening_constraints.HOST_COVERAGE': .65,
    'room_partition.CLOSE_GAP': .6, 'room_partition.THIN_R': 1., 'room_partition.TINY_T2': 9.,
    'room_partition.BLOB_FRACTION': .18, 'room_partition.BLOB_SOLIDITY': .8, 'room_partition.BLOB_CONTACT': .3,
    'room_partition.ISLAND_FRACTION': .35, 'room_partition.ISLAND_CONTACT': .08, 'room_partition.FILL_T': 2.,
    'room_partition.FREE_MAX': .3, 'room_partition.INTERFACE_T': 1.5, 'room_partition.INTERFACE_AREA': .05,
    'room_partition.FREE_EPS_T': .5, 'room_partition.FREE_EPS_MODEL_PX': 1.5,
    'room_partition.MIN_CELL_T2': 4., 'room_partition.HOLE_T2': 6.25,
    'wall_slivers.MIN_WIDTH': 1e-2, 'wall_slivers.MAX_AREA': 1.,
}


def probe(env_extra, code):
    env = {k: v for k, v in os.environ.items() if not k.startswith('FP_THRESHOLD')}
    env.update(env_extra)
    out = subprocess.run([sys.executable, '-c', code], env=env, cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-800:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_registry_has_every_expected_default_unchanged():
    registry = thresholds.load_all()
    assert set(EXPECTED_DEFAULTS) <= set(registry)
    for name, default in EXPECTED_DEFAULTS.items():
        assert registry[name]['default'] == default and type(registry[name]['default']) is type(default), name


def test_unset_environment_returns_the_default_object(monkeypatch):
    monkeypatch.delenv('FP_THRESHOLDS', raising=False)
    sentinel = .123456789
    assert thresholds.value('test.SENTINEL', sentinel, 'x') is sentinel
    monkeypatch.setenv('FP_THRESHOLDS', json.dumps({'test.SENTINEL': 1.0}))
    assert thresholds.value('test.SENTINEL', sentinel, 'x') is sentinel


def test_json_and_per_variable_scales_and_cap(monkeypatch):
    monkeypatch.setenv('FP_THRESHOLDS', json.dumps({'test.A': 1.5}))
    assert thresholds.value('test.A', 2., 'x') == 3.
    assert thresholds.value('test.A', 2., 'x', high=2.5) == 2.5
    monkeypatch.delenv('FP_THRESHOLDS')
    monkeypatch.setenv('FP_THRESHOLD_SCALE_TEST_B', '0.5')
    assert thresholds.value('test.B', 60, 'x') == 30 and isinstance(thresholds.value('test.B', 60, 'x'), int)
    monkeypatch.setenv('FP_THRESHOLDS', json.dumps({'test.B': 2}))      # JSON wins
    assert thresholds.value('test.B', 60, 'x') == 120


def test_unknown_names_are_rejected(monkeypatch):
    thresholds.load_all()
    monkeypatch.setenv('FP_THRESHOLDS', json.dumps({'room_partition.FILL_TT': 1.2}))
    with pytest.raises(ValueError, match='unknown threshold'):
        thresholds.validate_environment()
    monkeypatch.setenv('FP_THRESHOLDS', json.dumps({'room_partition.FILL_T': 1.2}))
    thresholds.validate_environment()


def test_scale_reaches_the_stage_modules_at_import():
    got = probe({'FP_THRESHOLDS': json.dumps({'room_partition.FILL_T': 1.25, 'cleanup.MIN_AREA_WALL': .5,
                                              'opening_constraints.SOURCE_IOU': 1.5})},
                "import json, cleanup, src.room_partition as r, src.opening_constraints as o;"
                "print(json.dumps([r.FILL_T, cleanup._MIN_AREA[7], o.SOURCE_IOU]))")
    assert got == [2.5, 30, 1.0]


def test_defaults_in_the_modules_match_the_registry():
    got = probe({}, "import json, src.thresholds as t; t.load_all();"
                    "print(json.dumps({k: v['default'] for k, v in t.REGISTRY.items()}))")
    for name, default in EXPECTED_DEFAULTS.items():
        assert got[name] == default


def test_documentation_table_lists_each_threshold_with_a_line():
    rows = {r[0]: r for r in thresholds.table()}
    assert set(EXPECTED_DEFAULTS) <= set(rows)
    assert all(rows[n][3] for n in EXPECTED_DEFAULTS)
