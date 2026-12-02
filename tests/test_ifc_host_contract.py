import json

import ifcopenshell
import ifcopenshell.geom
import ifcopenshell.util.shape
import pytest
from shapely.affinity import rotate
from shapely.geometry import box, mapping

from ifc import BIMPipeline


def entry(poly, **metadata):
    return dict(polygon=list(poly.exterior.coords), **metadata)


def export(tmp_path, walls, windows=(), doors=(), image_height=200):
    source, target = tmp_path/'input.json', tmp_path/'model.ifc'
    source.write_text(json.dumps(dict(image_height=image_height, walls=walls, windows=windows, doors=doors)))
    BIMPipeline().run(source, target)
    return ifcopenshell.open(target)


def volume(entity):
    mesh = ifcopenshell.geom.create_shape(ifcopenshell.geom.settings(), entity)
    return ifcopenshell.util.shape.get_volume(mesh.geometry)


def test_explicit_window_levels_preserve_sill_and_header_volume(tmp_path):
    from ifcopenshell.util.element import get_psets
    host=box(10,45,110,55)
    window=entry(box(45,45,65,55),repair_status='aligned',sill_height_m=.6,head_height_m=2.4)
    model=export(tmp_path,[entry(host,type='Internal')],[window])
    assert volume(model.by_type('IfcWall')[0])==pytest.approx(.264,abs=1e-6)
    aperture=model.by_type('IfcOpeningElement')[0].Representation.Representations[0].Items[0]
    assert aperture.Position.Location.Coordinates[2]==.6
    assert aperture.Depth==pytest.approx(1.8)
    filling=model.by_type('IfcWindow')[0]
    assert filling.OverallHeight==pytest.approx(1.8)
    properties=get_psets(filling)['Reconstruction_WindowLevels']
    assert properties['SillSource']=='User supplied'
    assert properties['WallAboveHeight']==pytest.approx(.6)


@pytest.mark.parametrize('sill,head',[(2.4,2.1),(-.1,2.1),(.9,3.1),(float('nan'),2.1)])
def test_invalid_window_levels_rejected(tmp_path,sill,head):
    with pytest.raises(ValueError,match='Window'):
        export(tmp_path,[entry(box(10,45,110,55),type='Internal')],
               [entry(box(45,45,65,55),sill_height_m=sill,head_height_m=head)])


@pytest.mark.parametrize('angle', [0, 30])
def test_cut_display_wall_restores_host_with_window_sill_and_lintel(tmp_path, angle):
    host = rotate(box(10, 45, 110, 55), angle, origin=(60, 50))
    window = rotate(box(45, 45, 65, 55), angle, origin=(60, 50))
    pieces = [rotate(p, angle, origin=(60, 50)) for p in
              box(10, 45, 110, 55).difference(box(45, 45, 65, 55)).geoms]
    walls = [entry(p, type='Internal', host_geometry=mapping(host)) for p in pieces]
    model = export(tmp_path, walls, [entry(window, repair_status='aligned')])
    exported = model.by_type('IfcWall')
    assert len(exported) == 1
    assert len(model.by_type('IfcRelVoidsElement')) == 1
    assert len(model.by_type('IfcRelFillsElement')) == 1
    # Host 1m x .1m x 3m minus .2m x .1m x 1.2m window.
    assert volume(exported[0]) == pytest.approx(.276, abs=1e-6)
    opening = model.by_type('IfcOpeningElement')[0]
    solid = opening.Representation.Representations[0].Items[0]
    assert solid.Position.Location.Coordinates[2] == .9
    assert solid.Depth == 1.2


@pytest.mark.parametrize('angle', [0, 30])
def test_evidenced_gap_reconstructs_lintel_before_door_void(tmp_path, angle):
    def turn(poly):
        return rotate(poly, angle, origin=(60, 50))
    walls = [entry(turn(box(10, 45, 45, 55)), type='Internal'),
             entry(turn(box(65, 45, 110, 55)), type='Internal')]
    door = entry(turn(box(45, 45, 65, 55)), repair_status='aligned_gap',
                 opening_host=dict(fitted_to_gap=True))
    model = export(tmp_path, walls, doors=[door])
    assert len(model.by_type('IfcWall')) == 1
    assert len(model.by_type('IfcRelVoidsElement')) == 1
    assert volume(model.by_type('IfcWall')[0]) == pytest.approx(.258, abs=1e-6)


def test_host_selection_uses_coverage_not_first_touch():
    pipeline = BIMPipeline()
    gap = box(.4, .45, .6, .55)
    walls = [dict(geom=box(.4, .1, .5, .5), id='perpendicular'),
             dict(geom=box(0, .45, 1, .55), id='correct')]
    assert pipeline._select_opening_host(gap, walls)['id'] == 'correct'


def test_invalidated_host_metadata_does_not_rebuild_gap(tmp_path):
    walls = [entry(box(10, 45, 45, 55), type='Internal'),
             entry(box(65, 45, 110, 55), type='Internal')]
    # The editor retains provenance but removes opening_host after wall edits.
    model = export(tmp_path, walls, doors=[entry(box(45, 45, 65, 55), repair_status='aligned_gap')])
    assert len(model.by_type('IfcRelVoidsElement')) == 0
    assert sum(volume(w) for w in model.by_type('IfcWall')) == pytest.approx(.24, abs=1e-6)


@pytest.mark.parametrize('angle', [0, 30])
def test_perpendicular_jamb_gap_has_its_own_lintel_host(tmp_path, angle):
    def turn(poly):
        return rotate(poly, angle, origin=(60, 50))
    walls = [entry(turn(box(35, 20, 45, 80)), type='Internal'),
             entry(turn(box(75, 20, 85, 80)), type='Internal')]
    door = entry(turn(box(45, 45, 75, 55)), repair_status='aligned_gap',
                 opening_host=dict(fitted_to_gap=True))
    model = export(tmp_path, walls, doors=[door])
    assert len(model.by_type('IfcRelVoidsElement')) == 1
    assert len(model.by_type('IfcDoor')) == 1
    # Two jamb walls plus the .3m aperture strip above door-head height.
    assert sum(volume(w) for w in model.by_type('IfcWall')) == pytest.approx(.387, abs=1e-6)
    relation = model.by_type('IfcRelVoidsElement')[0]
    assert volume(relation.RelatingBuildingElement) == pytest.approx(.027, abs=1e-6)


def test_partial_jamb_overlap_cannot_host_opening():
    pipeline = BIMPipeline()
    aperture = box(.4, .45, .6, .55)
    assert pipeline._select_opening_host(aperture, [dict(geom=box(.4, .1, .5, .5))]) is None


@pytest.mark.parametrize('metadata', [
    {'support_status': 'unresolved'},
    {'needs_review': True, 'constraint_issues': ['unresolved_wall_overlap']},
])
def test_unresolved_fit_cannot_cut_ifc_host(tmp_path, metadata):
    wall = entry(box(10,45,110,55), type='Internal')
    door = entry(box(45,45,65,55), repair_status='aligned', **metadata)
    model = export(tmp_path, [wall], doors=[door])
    assert not model.by_type('IfcDoor')
    assert not model.by_type('IfcOpeningElement')
    assert volume(model.by_type('IfcWall')[0]) == pytest.approx(.3, abs=1e-6)


def test_point_contact_jambs_cannot_certify_lintel(tmp_path):
    from src.host_support import opening_host_support
    from shapely.geometry import Polygon
    # Triangular jagged ends touch the rectangle at isolated points only.
    gap=box(45,45,75,55)
    left=Polygon([(10,45),(40,45),(45,50),(40,55),(10,55)])
    right=Polygon([(75,50),(80,45),(110,45),(110,55),(80,55)])
    assert not opening_host_support(gap,[left,right])['accepted']
    door=entry(gap,repair_status='aligned_gap',opening_host={'fitted_to_gap':True})
    model=export(tmp_path,[entry(left,type='Wall'),entry(right,type='Wall')],doors=[door])
    assert not model.by_type('IfcOpeningElement')


@pytest.mark.parametrize('scale',[.001,.01,.1])
def test_support_decision_independent_of_ifc_unit_scale(scale):
    from shapely.affinity import scale as resize
    from src.host_support import opening_host_support,PIXEL_CONTACT_TOLERANCE
    gap=box(45,45,75,55)
    walls=[box(10,45,45,55),box(75,45,110,55)]
    expected=opening_host_support(gap,walls)
    actual=opening_host_support(resize(gap,xfact=scale,yfact=scale,origin=(0,0)),
        [resize(w,xfact=scale,yfact=scale,origin=(0,0)) for w in walls],
        tolerance=PIXEL_CONTACT_TOLERANCE*scale)
    assert expected['accepted']==actual['accepted']
    assert actual['face_coverage']==pytest.approx(expected['face_coverage'])


def test_generic_wall_does_not_invent_external_classification(tmp_path):
    import ifcopenshell.util.element
    model=export(tmp_path,[entry(box(10,45,110,55),type='Wall')])
    walls=model.by_type('IfcWall')
    assert len(walls)==1
    properties=ifcopenshell.util.element.get_psets(walls[0])
    assert not any('IsExternal' in values for values in properties.values())


# Wall envelope from validation plan high_quality_architectural/5679 (full pathway).
# Valid in pixels, but it holds a ~545 px long zero-width spike (x=951 vs 950.9999999960563)
# and a near-coincident vertex pair, so it self-touches after the pixel->metre transform.
PINCHED_WALL = [
    (933.0, 188.0), (933.0, 204.0), (931.0, 205.0), (930.0, 207.0), (925.0, 207.0), (924.0, 208.0),
    (910.0, 208.0), (909.0, 207.0), (906.0, 207.0), (905.0, 208.0), (900.0, 208.0), (900.0, 209.0),
    (902.0, 210.0), (902.0, 211.0), (900.0, 212.0), (900.0, 237.0), (928.0, 237.0), (929.0, 239.0),
    (930.9999999960563, 239.99999999802816), (930.9999999960563, 222.10000000000002),
    (950.9999999960563, 222.10000000000002), (950.9999999960563, 767.0000000019718), (951.0, 767.0),
    (951.0, 236.0), (953.0, 235.0), (953.0, 210.0), (951.0, 209.0), (951.0, 203.0), (949.0, 202.0),
    (949.0, 183.0), (947.0, 182.0), (947.0, 135.0), (946.9999999897454, 134.99999999487272),
    (946.9999999897454, 222.1), (934.9999999897454, 222.1), (934.9999999897454, 187.00000000512728),
    (933.0, 188.0)]


def test_float_noise_pinched_wall_exports_with_area_preserved(tmp_path):
    from shapely.geometry import Polygon
    from shapely.ops import transform
    pixels = Polygon(PINCHED_WALL)
    assert pixels.is_valid
    assert not transform(lambda x, y, z=None: (x*.01, (942-y)*.01), pixels).is_valid  # the failure
    wall = dict(polygon=PINCHED_WALL, host_geometry=mapping(pixels), type='Wall')
    model = export(tmp_path, [wall], image_height=942)
    volumes = sum(volume(w) for w in model.by_type('IfcWall'))
    assert volumes == pytest.approx(pixels.area*.01**2*3.0, rel=1e-4)


def test_genuinely_invalid_wall_is_still_rejected(tmp_path):
    bowtie = [(10, 10), (60, 60), (60, 10), (10, 60), (10, 10)]  # area changes under any repair
    wall = dict(polygon=bowtie, type='Wall')
    with pytest.raises(ValueError, match='Invalid wall host geometry'):
        export(tmp_path, [wall])
