import cv2
import numpy as np
import pytest
from shapely.geometry import Point, Polygon, shape
from shapely.ops import unary_union

from src.infer import vectorize_mask
from src.wall_graph_fit import fit_wall_network, fit_walls
from src.wall_runs import fit_wall_runs


def band(p0, p1, t, amp, rng):
    """A wall band whose two edges jitter independently (heatmap-like noise)."""
    p0, p1 = np.array(p0, float), np.array(p1, float)
    length = np.hypot(*(p1-p0))
    d = (p1-p0)/length
    n = np.array([-d[1], d[0]])
    k = int(length/3)+2
    s = np.linspace(0, length, k)

    def jitter():
        return np.convolve(rng.normal(0, 1, k+8), np.ones(5)/5, 'same')[4:k+4]*amp*2.2
    a = [p0+d*x+n*(-t/2+j) for x, j in zip(s, jitter())]
    b = [p0+d*x+n*(t/2+j) for x, j in zip(s, jitter())]
    return Polygon(a+b[::-1])


def source_of(polygons, size=(420, 520)):
    mask = np.zeros(size, np.uint8)
    for p in polygons:
        cv2.fillPoly(mask, [np.round(np.asarray(p.exterior.coords)).astype(np.int32)], 7)
    walls = [shape(f['geometry']).buffer(0) for f in vectorize_mask(mask, min_area=1) if f['class_id'] == 7]
    return unary_union(walls)


def rects(rings):
    return [Polygon(r) for r in rings if len(r) == 4]


def axis_and_width(p):
    pts = np.asarray(p.exterior.coords)[:4]
    edges = np.roll(pts, -1, axis=0)-pts
    lengths = np.linalg.norm(edges, axis=1)
    long_edge = edges[np.argmax(lengths)]
    return np.degrees(np.arctan2(long_edge[1], long_edge[0])) % 180, min(lengths)


def test_noisy_wall_with_t_branches_becomes_four_parallel_rectangles():
    rng = np.random.default_rng(1)
    source = source_of([band((60, 20), (60, 390), 10, 1.3, rng)]
                       + [band((60, y), (210, y), 9, 1.0, rng) for y in (60, 200, 360)])
    out = fit_wall_network(source.__geo_interface__)
    assert out is not None and len(out) == 4 and all(len(r) == 4 for r in out)
    long_wall = max(rects(out), key=lambda p: p.area)
    angle, width = axis_and_width(long_wall)
    assert abs(angle-90) < .5 and 9 <= width <= 11.5      # one run through all junctions
    assert long_wall.bounds[3]-long_wall.bounds[1] > 360   # reaches both free ends
    # Branches butt the through wall instead of overlapping it.
    union = unary_union(rects(out))
    assert union.area == pytest.approx(sum(p.area for p in rects(out)), rel=.01)


@pytest.mark.parametrize('degrees', [7, 15, 30])
def test_inclined_wall_crossing_wall_stays_one_straight_run(degrees):
    rng = np.random.default_rng(2)
    theta = np.radians(degrees)
    start = np.array([60., 120.])
    end = start+400*np.array([np.cos(theta), np.sin(theta)])
    centre = (start+end)/2
    source = source_of([band(start, end, 10, 1.2, rng),
                        band(centre-[0, 130], centre+[0, 130], 10, 1.0, rng)])
    out = fit_wall_network(source.__geo_interface__)
    assert out is not None and len(out) == 2 and all(len(r) == 4 for r in out)
    inclined = max(rects(out), key=lambda p: axis_and_width(p)[0] != 90 and p.area)
    angle, width = axis_and_width(inclined)
    assert abs(angle-degrees) < 1.5 and 9 <= width <= 11.5


def test_bay_of_inclined_segments_gives_one_run_per_segment():
    rng = np.random.default_rng(3)
    spine = [(40, 330), (40, 190), (130, 110), (270, 110), (350, 190), (350, 330)]
    source = source_of([band(a, b, 11, .9, rng) for a, b in zip(spine, spine[1:])])
    out = fit_wall_network(source.__geo_interface__)
    assert out is not None and len(out) == 5 and all(len(r) == 4 for r in out)
    angles = sorted(round(axis_and_width(p)[0]) for p in rects(out))
    assert any(abs(a-42) < 4 for a in angles) and any(abs(a-138) < 4 for a in angles)


def test_thickness_is_not_biased_by_rasterization():
    wall = Polygon([(100, 10), (108, 10), (108, 90), (100, 90)])
    out = fit_wall_network(wall.__geo_interface__)
    assert len(out) == 1
    p = Polygon(out[0])
    assert p.bounds[2]-p.bounds[0] == pytest.approx(8, abs=.1)
    assert p.bounds[3]-p.bounds[1] == pytest.approx(80, abs=1.5)


def test_door_gap_between_collinear_walls_is_not_bridged():
    rng = np.random.default_rng(4)
    source = source_of([band((20, 100), (150, 100), 10, .6, rng), band((190, 100), (320, 100), 10, .6, rng)])
    out = fit_walls(source.__geo_interface__)
    union = unary_union([Polygon(r) for r in out])
    assert not union.intersects(Point(170, 100))
    assert union.covers(Point(80, 100)) and union.covers(Point(260, 100))


def test_open_channel_between_parallel_walls_is_not_bridged():
    mask = np.zeros((100, 240), np.uint8)
    mask[10:20, 10:230] = 7
    mask[40:50, 10:230] = 7
    mask[10:50, 220:230] = 7
    source = unary_union([shape(f['geometry']).buffer(0) for f in vectorize_mask(mask, min_area=1)
                          if f['class_id'] == 7])
    union = unary_union([Polygon(r) for r in fit_walls(source.__geo_interface__)])
    assert not union.intersects(Point(100, 30))
    assert union.difference(source.buffer(1)).area < 1


def test_small_closed_hole_in_wall_is_an_artefact_but_large_hole_is_kept():
    rng = np.random.default_rng(5)
    wall = band((40, 100), (440, 100), 12, .5, rng)
    small = Polygon(wall.exterior, [Point(240, 100).buffer(2.5).exterior.coords])
    out = fit_wall_network(small.__geo_interface__)
    assert out is not None and len(out) == 1 and len(out[0]) == 4
    room = Polygon([(0, 0), (200, 0), (200, 150), (0, 150)]).difference(
        Polygon([(14, 14), (186, 14), (186, 136), (14, 136)]))
    union = unary_union([Polygon(r) for r in fit_wall_network(room.__geo_interface__)])
    assert not union.intersects(Point(100, 75))     # the room interior stays empty


def test_compact_block_abstains_and_falls_back_to_baseline():
    pillar = Polygon([(10, 10), (50, 10), (50, 45), (10, 45)])
    assert fit_wall_network(pillar.__geo_interface__) is None
    assert fit_walls(pillar.__geo_interface__) == fit_wall_runs(pillar.__geo_interface__)


def test_baseline_switch_reproduces_previous_fitter(monkeypatch):
    rng = np.random.default_rng(6)
    source = source_of([band((60, 20), (60, 300), 10, 1.0, rng), band((60, 100), (200, 100), 9, 1.0, rng)])
    monkeypatch.setenv('FP_WALL_FIT', 'baseline')
    assert fit_walls(source.__geo_interface__) == fit_wall_runs(source.__geo_interface__)


def test_unexpected_failure_uses_baseline(monkeypatch):
    import src.wall_graph_fit as module
    monkeypatch.setattr(module, 'fit_wall_network', lambda geometry: 1/0)
    wall = Polygon([(10, 10), (200, 10), (200, 20), (10, 20)])
    assert fit_walls(wall.__geo_interface__) == fit_wall_runs(wall.__geo_interface__)


def test_corners_are_on_a_float32_safe_grid():
    rng = np.random.default_rng(7)
    source = source_of([band((60, 20), (60, 300), 10, 1.0, rng), band((60, 100), (200, 100), 9, 1.0, rng)])
    for ring in fit_wall_network(source.__geo_interface__):
        coords = np.asarray(ring)
        assert np.array_equal(coords*64, np.round(coords*64))
        assert np.array_equal(coords, coords.astype(np.float32).astype(float))
