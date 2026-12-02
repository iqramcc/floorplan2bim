from copy import deepcopy

from shapely.geometry import box

from src.editor_validation import revalidate_edited_openings


def entry(poly, **meta):
    return dict(polygon=list(poly.exterior.coords), **meta)


def payload(walls, aperture, **meta):
    return dict(image_height=100, rooms=[], walls=[entry(w,type='Wall') for w in walls],
                doors=[entry(aperture,repair_status='manually_edited',needs_review=True,**meta)], windows=[])


def test_corrected_edit_accepts_without_changing_shape_or_input():
    data = payload([box(0,40,30,50), box(60,40,100,50)], box(30,40,60,50),
                   constraint_issues=['opening_fit_reverted'])
    before = deepcopy(data)
    result = revalidate_edited_openings(data)
    assert data == before
    door = result['doors'][0]
    assert door['polygon'] == before['doors'][0]['polygon']
    assert door['repair_status'] == 'aligned_gap'
    assert door['support_status'] == 'accepted'
    assert not door['needs_review'] and not door['review_required']
    assert not door['constraint_issues']
    assert door['opening_host']['fitted_to_gap']


def test_missing_host_rejects():
    door = revalidate_edited_openings(payload([],box(30,40,60,50)))['doors'][0]
    assert door['needs_review'] and door['support_status'] == 'unresolved'
    assert 'opening_host' not in door


def test_crossing_current_wall_rejects_gap():
    data = payload([box(0,40,30,50),box(60,40,100,50),box(43,20,47,70)],box(30,40,60,50))
    door = revalidate_edited_openings(data)['doors'][0]
    assert door['support_status'] == 'unresolved'


def test_unchanged_unresolved_prediction_not_reaccepted():
    data = payload([box(0,40,100,50)],box(30,40,60,50))
    data['doors'][0]['repair_status'] = 'unattached'
    assert revalidate_edited_openings(data) == data


def test_covered_host_accepts_but_duplicate_opening_rejects():
    data = payload([box(0,40,100,50)],box(30,40,60,50))
    door = revalidate_edited_openings(data)['doors'][0]
    assert door['repair_status'] == 'aligned'
    assert not door['opening_host']['fitted_to_gap']
    data['windows'] = [entry(box(40,40,60,50),repair_status='unattached')]
    assert revalidate_edited_openings(data)['doors'][0]['support_status'] == 'unresolved'
