"""Synthetic-case tests for wall correspondence, graph diagnostics, opening correspondence,
abstention analysis, project checks and the failure taxonomy."""
import json
import math
import numpy as np
import pytest
from shapely.affinity import rotate
from shapely.geometry import box, mapping
from src.eval import tier2_walls as W, tier2_openings as O

SIZE = (320, 320)


def feat(poly, c=7, source=None):
    f = {'class_id': c, 'geometry': mapping(poly), 'area_px': poly.area}
    if source:
        f['source_id'] = source
    return f


def wall_metrics(gt_polys, pred_polys, gt_open=(), pred_open=(), **kw):
    gt = [feat(p) for p in gt_polys] + [feat(p, 8) for p in gt_open]
    pred = [feat(p) for p in pred_polys] + [feat(p, 8) for p in pred_open]
    return W.evaluate(pred, gt, SIZE, **kw)


L_WALLS = [box(20, 20, 220, 30), box(20, 20, 30, 200)]


# ------------------------------------------------------------------ segments
def test_decomposition_of_l_shape_gives_two_segments_with_thickness():
    segments = W.centreline_segments(L_WALLS, SIZE)
    assert len(segments) == 2
    assert all(abs(s['thickness'] - 10) <= 1.1 for s in segments)
    off_axis = sorted(min(a, 180 - a) for a in (math.degrees(s['angle']) % 180 for s in segments)) 
    assert off_axis[0] == pytest.approx(0, abs=2) and 88 <= max(math.degrees(s['angle']) % 180 for s in segments) <= 92 or off_axis[1] == pytest.approx(90, abs=2)
    assert all(150 < s['length'] < 200 for s in segments)


def test_identical_walls_perfect_scores():
    m = wall_metrics(L_WALLS, L_WALLS)
    assert m['length_precision'] == pytest.approx(1) and m['length_recall'] == pytest.approx(1) and m['length_f1'] == pytest.approx(1)
    assert m['matched_centreline_distance_px'] == pytest.approx(0, abs=1e-9)
    assert m['matched_thickness_mae_px'] == 0 and m['matched_angle_mae_deg'] == 0
    assert m['graph']['components_abs_error'] == 0 and m['graph']['junctions_abs_error'] == 0


def test_translation_and_thickness_error_are_measured():
    shifted = [box(20, 24, 220, 34), box(20, 20, 30, 200)]       # horizontal wall 4 px lower
    thicker = [box(20, 20, 220, 36), box(20, 20, 30, 200)]       # horizontal wall 16 px thick
    m = wall_metrics(L_WALLS, shifted)
    assert m['length_recall'] > .95
    assert 1.5 < m['matched_centreline_distance_px'] < 3                  # ~2 px mean over the two walls (4 and 0)
    t = wall_metrics(L_WALLS, thicker)
    assert 2 < t['matched_thickness_mae_px'] < 5 and t['matched_thickness_bias_px'] > 0


def test_missing_and_spurious_walls_change_recall_and_precision_separately():
    missing = wall_metrics(L_WALLS, L_WALLS[:1])
    assert missing['length_precision'] == pytest.approx(1, abs=.05)
    assert .4 < missing['length_recall'] < .6
    spurious = wall_metrics(L_WALLS, L_WALLS + [box(100, 250, 300, 260)])
    assert spurious['length_recall'] == pytest.approx(1, abs=.02)
    assert .5 < spurious['length_precision'] < .75
    assert spurious['length_f1'] < 1


def test_angle_error_on_rotated_wall():
    gt = [rotate(box(40, 150, 240, 160), 0, origin=(140, 155))]
    pred = [rotate(box(40, 150, 240, 160), 4, origin=(140, 155))]
    m = wall_metrics(gt, pred)
    assert m['matched_angle_mae_deg'] == pytest.approx(4, abs=1.5)
    assert m['matched_segments'] == 1
    assert wall_metrics(gt, [rotate(box(40, 150, 240, 160), 30, origin=(140, 155))])['matched_segments'] == 0


def test_perpendicular_walls_do_not_match():
    m = wall_metrics([box(20, 20, 220, 30)], [box(20, 20, 30, 220)])
    assert m['matched_segments'] == 0 and m['length_precision'] == 0 and m['length_recall'] == 0


def test_one_to_one_penalises_fragmentation_but_coverage_does_not():
    gt = [box(20, 100, 220, 110)]
    pred = [box(20, 100, 100, 110), box(140, 100, 220, 110)]            # 40 px gap, no opening: stays split
    m = wall_metrics(gt, pred)
    assert m['pred_segments'] == 2 and m['matched_segments'] == 1
    assert m['length_recall'] < .6 < m['coverage_recall_gated']        # gated coverage ~0.8
    assert m['coverage_precision_gated'] == pytest.approx(1, abs=.02)


def test_opening_bridging_merges_wall_split_by_door_gap():
    gt = [box(20, 100, 220, 110)]
    pred = [box(20, 100, 100, 110), box(140, 100, 220, 110)]
    door = [box(100, 100, 140, 110)]
    bridged = wall_metrics(gt, pred, pred_open=door)
    assert bridged['pred_segments'] == 1 and bridged['length_recall'] > .95
    off = W.decompose_features([feat(p) for p in pred] + [feat(door[0], 8)], SIZE, bridge_openings=False)
    assert len(off) == 2
    door_only_gap = W.decompose_features([feat(p) for p in pred] + [feat(box(100, 100, 120, 110), 8)], SIZE)
    assert len(door_only_gap) == 2          # an opening covering half the gap does not bridge it


def test_empty_cases_are_none_not_zero_or_error():
    none = W.evaluate([], [feat(L_WALLS[0])], SIZE)
    # same convention as instance_scores: no prediction with GT present scores 0; nothing to compare is None
    assert none['length_recall'] == 0 and none['length_precision'] == 0 and none['length_f1'] == 0 and none['pred_segments'] == 0
    assert none['matched_centreline_distance_px'] is None
    no_gt = W.evaluate([feat(L_WALLS[0])], [], SIZE)
    assert no_gt['length_recall'] is None and no_gt['length_precision'] == 0 and no_gt['length_f1'] is None
    assert W.evaluate([], [], SIZE)['length_f1'] is None


# ------------------------------------------------------------------ graph
RING = [box(20, 20, 220, 30), box(20, 20, 30, 200), box(215, 20, 225, 200), box(20, 190, 225, 200)]
TEE = [box(20, 100, 220, 110), box(115, 20, 125, 100)]
CROSS = [box(20, 100, 220, 110), box(115, 20, 125, 200)]


def graph(polys):
    segments = W.centreline_segments(polys, SIZE)
    return W.segment_graph(segments, 4.)


def test_graph_counts_on_known_topologies():
    ring, tee, cross = graph(RING), graph(TEE), graph(CROSS)
    assert (ring['components'], ring['cycles'], ring['junctions'], ring['dead_ends']) == (1, 1, 0, 0)
    assert (tee['components'], tee['cycles'], tee['junctions'], tee['dead_ends']) == (1, 0, 1, 3)
    assert (cross['components'], cross['cycles'], cross['junctions'], cross['dead_ends']) == (1, 0, 1, 4)
    assert graph([box(20, 20, 100, 30), box(150, 150, 250, 160)])['components'] == 2


def test_graph_errors_between_ring_and_broken_ring():
    broken = [box(20, 20, 220, 30), box(20, 20, 30, 200), box(20, 190, 225, 200)]      # right wall missing
    m = wall_metrics(RING, broken)
    assert m['graph']['cycles_gt'] == 1 and m['graph']['cycles_pred'] == 0 and m['graph']['cycles_signed_error'] == -1
    assert m['graph']['components_abs_error'] == 0


def test_junction_matching_precision_recall():
    m = wall_metrics(TEE, TEE)
    assert m['graph']['junctions_matched'] == 1 and m['graph']['junction_precision'] == 1 and m['graph']['junction_recall'] == 1
    far = wall_metrics(TEE, [box(20, 100, 220, 110), box(185, 20, 195, 100)])             # stem moved 70 px
    assert far['graph']['junctions_matched'] == 0 and far['graph']['junction_recall'] == 0


# ------------------------------------------------------------------ openings
def op(poly, kind='door', **flags):
    return {'kind': kind, 'polygon': poly, 'abstained': O.requires_review(flags), 'host_polygons': flags.get('hosts', []),
            'issues': flags.get('constraint_issues', []), 'reason': None, 'source': 'test'}


def gtop(poly, kind='door'):
    return {'kind': kind, 'polygon': poly, 'source_id': 'x'}


HOST = [box(20, 100, 220, 110)]
HOST_SEGS = W.centreline_segments(HOST, SIZE)


def opening_metrics(pred, gt, pred_segments=None, gt_segments=None):
    return O.evaluate(pred, gt, HOST_SEGS if pred_segments is None else pred_segments, HOST_SEGS if gt_segments is None else gt_segments)


def test_opening_matching_precision_recall_and_class():
    gt = [gtop(box(60, 100, 90, 110)), gtop(box(150, 100, 190, 110), 'window')]
    pred = [op(box(62, 100, 92, 110)), op(box(150, 100, 190, 110), 'door')]       # second has wrong class
    m = opening_metrics(pred, gt)
    assert m['openings']['geometric_matches_any_class'] == 2
    assert m['openings']['class_agreement_among_matches'] == .5
    assert m['doors']['precision'] == .5 and m['doors']['recall'] == 1
    assert m['windows']['recall'] == 0
    assert m['openings']['strict_iou50']['matched'] == 1


def test_opening_unmatched_and_one_to_one():
    gt = [gtop(box(60, 100, 90, 110))]
    pred = [op(box(60, 100, 90, 110)), op(box(62, 100, 92, 110))]                 # duplicate prediction
    m = opening_metrics(pred, gt)
    assert m['openings']['matched'] == 1 and m['openings']['precision'] == .5 and m['openings']['recall'] == 1
    far = opening_metrics([op(box(180, 100, 210, 110))], gt)
    assert far['openings']['matched'] == 0 and far['openings']['recall'] == 0


def test_centre_distance_allows_match_without_overlap():
    gt = [gtop(box(60, 100, 120, 110))]
    near = [op(box(122, 100, 130, 110))]                                          # IoU 0 but centre 38 px: inside half long side? 60/2=30 -> no
    assert opening_metrics(near, gt)['openings']['matched'] == 0
    closer = [op(box(105, 100, 131, 110))]                                        # centre ~ 28 px
    assert opening_metrics(closer, gt)['openings']['matched'] == 1


def test_hosting_correct_wrong_and_missing():
    # two parallel walls; GT door in the upper one
    walls = [box(20, 100, 220, 110), box(20, 160, 220, 170)]
    segs = W.centreline_segments(walls, SIZE)
    gt = [gtop(box(60, 100, 90, 110))]
    upper = op(box(60, 100, 90, 110), hosts=[walls[0]])
    lower = op(box(60, 100, 90, 110), hosts=[walls[1]])
    assert opening_metrics([upper], gt, segs, segs)['hosting']['host_rate_assigned'] == 1
    assert opening_metrics([lower], gt, segs, segs)['hosting']['pred_host_present_rate'] == 0      # listed host too far from the door
    none = op(box(60, 100, 90, 110), hosts=[], support_status='unresolved')
    h = opening_metrics([none], gt, segs, segs)['hosting']
    assert h['matched_with_gt_host'] == 1 and h['matched_with_pred_host'] == 0 and h['host_rate_assigned'] == 0


def test_abstention_real_vs_spurious_and_recall_loss():
    gt = [gtop(box(60, 100, 90, 110)), gtop(box(150, 100, 190, 110), 'window')]
    accepted_hit = op(box(60, 100, 90, 110), hosts=HOST)
    flagged_real = op(box(150, 100, 190, 110), 'window', support_status='unresolved')
    flagged_spurious = op(box(200, 100, 215, 110), constraint_issues=['unattached_opening'])
    flagged_spurious2 = op(box(30, 300, 60, 310), repair_status='unattached')
    m = opening_metrics([accepted_hit, flagged_real, flagged_spurious, flagged_spurious2], gt)['abstention']
    assert m['abstained'] == 3 and m['accepted'] == 1
    assert m['abstained_matching_real_gt_opening'] == 1 and m['abstained_spurious'] == 2
    assert m['abstained_real_fraction'] == pytest.approx(1 / 3)
    assert m['recall_all_predicted'] == 1 and m['recall_accepted_only'] == .5 and m['gt_openings_lost_to_abstention'] == 1
    assert m['accepted_precision'] == 1


def test_abstention_none_when_nothing_abstained():
    m = opening_metrics([op(box(60, 100, 90, 110))], [gtop(box(60, 100, 90, 110))])['abstention']
    assert m['abstained'] == 0 and m['abstained_real_fraction'] is None


def test_requires_review_mirrors_exporter():
    ifc = pytest.importorskip('ifc')
    cases = [{}, {'repair_status': 'unattached'}, {'support_status': 'unresolved'}, {'needs_review': True},
             {'review_required': True}, {'constraint_issues': ['x']}, {'support_status': 'accepted', 'review_required': False}]
    for entry in cases:
        assert O.requires_review(entry) == ifc._opening_requires_review(entry)


def test_gt_openings_group_duplicate_footprints():
    p = box(0, 0, 30, 10)
    openings = O.gt_openings([feat(p, 8, 'g1'), feat(p, 8, 'g1'), feat(p, 8, 'g1'), feat(box(50, 0, 70, 10), 9, 'g2')])
    assert [o['kind'] for o in openings] == ['door', 'window'] and len(openings) == 2


def test_predicted_openings_from_payload_resolve_hosts():
    wall = box(20, 100, 220, 110)
    payload = {'walls': [{'scene_id': 'w1', 'polygon': list(wall.exterior.coords)}],
               'doors': [{'polygon': list(box(60, 100, 90, 110).exterior.coords), 'host_wall_ids': ['w1'], 'support_status': 'accepted'},
                         {'polygon': list(box(150, 100, 180, 110).exterior.coords), 'host_wall_ids': [], 'support_status': 'unresolved'}],
               'windows': []}
    openings = O.predicted_openings(payload=payload)
    assert [o['abstained'] for o in openings] == [False, True]
    assert len(openings[0]['host_polygons']) == 1 and openings[1]['host_polygons'] == []


# ------------------------------------------------------------------ project checks
def _export(tmp_path, walls, doors=(), windows=()):
    from ifc import BIMPipeline
    import ifcopenshell
    payload = {'image_height': 200, 'walls': walls, 'doors': list(doors), 'windows': list(windows),
               'rooms': [{'polygon': list(box(10, 55, 110, 100).exterior.coords), 'type': 'LivingRoom', 'label': 'LivingRoom'}]}
    source, target = tmp_path / 'p.json', tmp_path / 'm.ifc'
    source.write_text(json.dumps(payload))
    BIMPipeline().run(source, target)
    return ifcopenshell.open(str(target)), target, payload


def test_project_checks_pass_on_clean_export_and_fail_on_degenerate_geometry(tmp_path):
    pytest.importorskip('ifcopenshell')
    from src.eval import compliance
    walls = [{'polygon': list(box(10, 45, 110, 55).exterior.coords), 'type': 'Internal'}]
    door = {'polygon': list(box(40, 45, 60, 55).exterior.coords), 'repair_status': 'aligned'}
    model, path, payload = _export(tmp_path, walls, [door])
    result = compliance.evaluate(path, payload)
    assert result['project_checks_pass'] is True and result['payload_checks_pass'] is True
    assert result['ids_pass'] is True and result['ids_extended_pass'] is True
    assert set(result['project_checks']) >= {'walls_nondegenerate', 'openings_positive_extents', 'spaces_named_and_classed',
                                              'elements_in_storey', 'fillings_exactly_one_wall_host', 'opening_elements_void_one_wall'}
    # break the model in memory: zero-depth wall extrusion and unnamed space
    wall = model.by_type('IfcWall')[0]
    wall.Representation.Representations[0].Items[0].Depth = 0.
    assert model.by_type('IfcSpace')
    model.by_type('IfcSpace')[0].Name = None
    checks = compliance.ifc_project_checks(model)
    assert checks['walls_nondegenerate']['pass'] is False and checks['walls_nondegenerate']['failed'] == 1
    assert checks['spaces_named_and_classed']['pass'] is False


def test_openings_without_filling_or_wall_host_are_reported(tmp_path):
    pytest.importorskip('ifcopenshell')
    import ifcopenshell.api
    from src.eval import compliance
    walls = [{'polygon': list(box(10, 45, 110, 55).exterior.coords), 'type': 'Internal'}]
    door = {'polygon': list(box(40, 45, 60, 55).exterior.coords), 'repair_status': 'aligned'}
    model, path, payload = _export(tmp_path, walls, [door])
    opening = model.by_type('IfcOpeningElement')[0]
    for rel in list(opening.VoidsElements):
        model.remove(rel)
    checks = compliance.ifc_project_checks(model)
    assert checks['opening_elements_void_one_wall']['pass'] is False


def test_payload_checks_flag_degenerate_polygons():
    from src.eval import compliance
    bad = {'walls': [{'polygon': [[0, 0], [10, 0], [20, 0], [0, 0]]}, {'polygon': list(box(0, 0, 10, 5).exterior.coords)}],
           'doors': [{'polygon': [[0, 0], [1, 1], [2, 2], [0, 0]]}], 'windows': [], 'rooms': [{'polygon': list(box(0, 0, 9, 9).exterior.coords)}]}
    r = compliance.payload_checks(bad)
    assert r['payload_walls_nondegenerate']['failed'] == 1 and r['payload_openings_positive_extent']['failed'] == 1
    assert r['payload_rooms_classed']['failed'] == 1


def test_ids_file_is_valid_and_keeps_legacy_specifications():
    ifctester = pytest.importorskip('ifctester')
    from ifctester import ids
    from src.eval.artifacts import ROOT
    from src.eval import compliance
    document = ids.open(str(ROOT / 'specs/floorplan.ids'), validate=True)
    names = {s.name for s in document.specifications}
    assert compliance.LEGACY_IDS_SPECIFICATIONS <= names and len(names) > len(compliance.LEGACY_IDS_SPECIFICATIONS)


# ------------------------------------------------------------------ failure taxonomy
def test_room_semantic_confusion_counts():
    from src.eval import failure_taxonomy as T
    gt = [feat(box(0, 0, 50, 50), 1, 'a'), feat(box(60, 0, 110, 50), 2, 'b'), feat(box(120, 0, 170, 50), 3, 'c')]
    pred = [feat(box(0, 0, 50, 50), 1), feat(box(60, 0, 110, 50), 3), feat(box(200, 0, 240, 50), 4)]
    r = T.room_semantic_confusion(pred, gt)
    assert (r['matched'], r['correct_class'], r['misclassified'], r['missed'], r['spurious']) == (2, 1, 1, 1, 1)
    assert list(r['confusions'].values()) == [1] and '->' in list(r['confusions'])[0]


def test_classify_categories():
    from src.eval import failure_taxonomy as T
    assert T.classify({'gt_error': 'GTError: invalid/degenerate polygon: svg-group-3', 'status': 'ok'})['categories'] == ['gt_parse:invalid_or_degenerate_polygon']
    c = T.classify({'status': 'failure', 'export_error': 'ValueError: Invalid wall host geometry', 'compliance': {'express_pass': False}})['categories']
    assert c == ['export_failure:invalid_wall_host_geometry']
    assert T.classify({'status': 'failure', 'error': 'RuntimeError: x'})['categories'] == ['prediction_failure']
    payload = {'doors': [{'support_status': 'unresolved'}, {}], 'windows': []}
    r = T.classify({'status': 'ok', 'compliance': {'express_pass': True, 'ids_pass': False, 'omitted_counts': {'doors': 1, 'windows': 0},
                                                   'project_checks': {'walls_nondegenerate': {'pass': False}}}}, payload=payload)
    assert set(r['categories']) == {'ids_fail', 'project_check_fail:walls_nondegenerate', 'openings_omitted_by_abstention'}
    unflagged = T.classify({'status': 'ok', 'compliance': {'omitted_counts': {'doors': 2, 'windows': 0}}}, payload={'doors': [{'support_status': 'unresolved'}, {}, {}], 'windows': []})
    assert set(unflagged['categories']) == {'openings_omitted_by_abstention', 'openings_omitted_other'}
    assert T.classify({'status': 'ok', 'compliance': {}})['categories'] == ['none_detected']
    low = T.classify({'status': 'ok'}, wall_opening={'tier2_walls': {'length_recall': .2}, 'tier3_openings': {'openings': {'recall': .1}}})['categories']
    assert set(low) == {'wall_recall_low', 'opening_recall_low'}
    mis = T.classify({'status': 'ok'}, prediction=[feat(box(0, 0, 50, 50), 3)], truth=[feat(box(0, 0, 50, 50), 1, 'a')])['categories']
    assert mis == ['semantic_misclassification']


def test_collect_reads_saved_run(tmp_path):
    from src.eval import failure_taxonomy as T
    from src.eval.artifacts import write_json
    write_json(tmp_path / 'run.json', {'samples': [{'sample_id': 'p/1', 'artifact_id': 'a1'}, {'sample_id': 'p/2', 'artifact_id': 'a2'}]})
    for aid, rec in (('a1', {'status': 'ok', 'gt_error': 'GTError: polygon outside native bounds: g'}), ('a2', {'status': 'ok', 'compliance': {}})):
        write_json(tmp_path / 'samples' / aid / 'full' / 'result.json', rec)
    out = T.collect(tmp_path, ['full', 'raw'])
    assert out['category_counts']['gt_parse:polygon_outside_native_bounds'] == 1
    assert out['category_counts']['missing_artifact'] == 2 and out['plan_pathways'] == 4


# ------------------------------------------------------------------ artifact wiring
def test_evaluate_folder_from_features_only_and_runner_imports(tmp_path):
    from src.eval import artifact_metrics, runner  # noqa: F401  (runner must import with the new wiring)
    from src.eval.artifacts import write_json
    walls = [box(20, 100, 220, 110)]
    door = box(100, 100, 130, 110)
    gt = [feat(walls[0]), feat(door, 8, 'g')]
    features = [feat(box(20, 100, 100, 110)), feat(box(130, 100, 220, 110)),
                {**feat(box(100, 100, 130, 110), 8, 'feature:2'), 'repair_status': 'aligned_gap', 'review_required': False}]
    write_json(tmp_path / 'features.json', features)
    result = artifact_metrics.evaluate_folder(tmp_path, gt, SIZE)
    assert result['tier2_walls']['pred_segments'] == 1 and result['tier2_walls']['length_recall'] > .95
    assert result['tier3_openings']['openings']['recall'] == 1 and result['tier3_openings']['abstention']['abstained'] == 0
    assert result['tier3_openings']['prediction_source'].startswith('features+scene')


def test_flatten_keeps_new_metrics_numeric_for_the_report():
    from src.eval import report
    flat = report.flatten({'tier2_walls': {'length_f1': .5, 'graph': {'cycles_abs_error': 2, 'junction_precision': None}},
                           'tier3_openings': {'hosting': {'host_rate_gated': .25, 'scope': 'text'}}})
    assert flat == {'tier2_walls.length_f1': .5, 'tier2_walls.graph.cycles_abs_error': 2, 'tier3_openings.hosting.host_rate_gated': .25}


def test_hosting_conditional_rates_and_missing_parallel_wall():
    perpendicular = [box(20, 100, 30, 200), box(100, 100, 110, 200)]               # opening spans the gap between two vertical walls
    segs = W.centreline_segments(perpendicular, SIZE)
    gt_segs = W.centreline_segments([box(20, 100, 110, 110).union(perpendicular[0]).union(perpendicular[1])], SIZE)
    gt = [gtop(box(30, 100, 100, 110))]
    pred = op(box(30, 100, 100, 110), hosts=perpendicular)
    h = opening_metrics([pred], gt, segs, gt_segs)['hosting']
    assert h['matched_with_gt_host'] == 1 and h['matched_with_pred_host'] == 0 and h['pred_host_listed_but_no_parallel_wall'] == 1
    assert h['host_rate_assigned_given_pred_host'] is None
