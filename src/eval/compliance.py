"""Independent EXPRESS, project IDS, and opening-host/completeness checks."""
from pathlib import Path
from src.eval.artifacts import ROOT

# The original minimal IDS (v1.0); ``ids_pass`` keeps this meaning so earlier reports stay comparable.
LEGACY_IDS_SPECIFICATIONS = frozenset({'IFCPROJECT names', 'IFCBUILDING names', 'IFCBUILDINGSTOREY names',
                                       'IFCWALL names', 'IFCSPACE names', 'IFCDOOR names', 'IFCWINDOW names'})
MIN_EXTENT = 1e-6            # IFC bodies: profile area (m^2) and extrusion depth (m) must exceed this
MIN_PAYLOAD_SHORT_EDGE_PX = 1e-2  # payload polygons: minimum rotated rectangle short edge, in pixels


def _profile_area(solid):
    """Area of an extruded arbitrary closed polyline profile, or None when not that shape."""
    profile = getattr(solid, 'SweptArea', None)
    curve = getattr(profile, 'OuterCurve', None)
    if curve is None or not curve.is_a('IfcPolyline'):
        return None
    pts = [tuple(p.Coordinates[:2]) for p in curve.Points]
    return abs(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]))) / 2.


def _extrusions(element):
    rep = getattr(element, 'Representation', None)
    return [i for r in getattr(rep, 'Representations', ()) for i in r.Items if i.is_a('IfcExtrudedAreaSolid')]


def ifc_project_checks(model):
    """Project checks on the exported IFC (not a BIM certificate; schema/IDS are separate).

    * walls non-degenerate: every IfcWall has an extruded body with positive profile area and depth
    * openings positive extents: every IfcDoor/IfcWindow/IfcOpeningElement body likewise, and any
      Overall height/width that is set is positive
    * spaces named and classed: IfcSpace has a non-empty Name and ObjectType
    * elements contained: walls/doors/windows are contained in a storey and spaces aggregated into one
    """
    def body_failures(entities):
        bad = []
        for e in entities:
            solids = _extrusions(e)
            area = [_profile_area(s) for s in solids]
            ok = bool(solids) and all(a is not None and a > MIN_EXTENT for a in area) and all(s.Depth > MIN_EXTENT for s in solids)
            for attr in ('OverallHeight', 'OverallWidth'):
                v = getattr(e, attr, None)
                ok = ok and (v is None or v > 0)
            if not ok:
                bad.append(e.GlobalId)
        return bad
    walls, fillings = model.by_type('IfcWall'), model.by_type('IfcDoor') + model.by_type('IfcWindow')
    openings, spaces = model.by_type('IfcOpeningElement'), model.by_type('IfcSpace')
    wall_bad, opening_bad = body_failures(walls), body_failures(fillings + openings)
    space_bad = [s.GlobalId for s in spaces if not (s.Name and str(s.Name).strip()) or not (s.ObjectType and str(s.ObjectType).strip())]
    def contained(e):
        if e.is_a('IfcSpace'):
            return any(r.RelatingObject.is_a('IfcBuildingStorey') for r in getattr(e, 'Decomposes', ()))
        return any(r.RelatingStructure.is_a('IfcBuildingStorey') for r in getattr(e, 'ContainedInStructure', ()))
    contained_bad = [e.GlobalId for e in walls + fillings + spaces if not contained(e)]
    void_bad = [o.GlobalId for o in openings if len(getattr(o, 'VoidsElements', ())) != 1]
    checks = {'opening_elements_void_one_wall': {'checked': len(openings), 'failed': len(void_bad), 'pass': not void_bad, 'failed_ids': void_bad[:20]},
              'walls_nondegenerate': {'checked': len(walls), 'failed': len(wall_bad), 'pass': not wall_bad, 'failed_ids': wall_bad[:20]},
              'openings_positive_extents': {'checked': len(fillings) + len(openings), 'failed': len(opening_bad), 'pass': not opening_bad, 'failed_ids': opening_bad[:20]},
              'spaces_named_and_classed': {'checked': len(spaces), 'failed': len(space_bad), 'pass': not space_bad, 'failed_ids': space_bad[:20]},
              'elements_in_storey': {'checked': len(walls) + len(fillings) + len(spaces), 'failed': len(contained_bad), 'pass': not contained_bad, 'failed_ids': contained_bad[:20]}}
    return checks


def payload_checks(payload):
    """Checks on the saved IFC input payload (what the exporter was asked to build)."""
    from shapely.geometry import Polygon
    def poly_ok(vertices):
        try:
            p = Polygon(vertices)
        except Exception:
            return False
        if not p.is_valid or p.area <= MIN_EXTENT:
            return False
        r = p.minimum_rotated_rectangle
        edges = [(r.exterior.coords[k + 1][0] - r.exterior.coords[k][0], r.exterior.coords[k + 1][1] - r.exterior.coords[k][1]) for k in range(2)]
        return min((e[0] ** 2 + e[1] ** 2) ** .5 for e in edges) >= MIN_PAYLOAD_SHORT_EDGE_PX
    result = {}
    for key, name in (('walls', 'payload_walls_nondegenerate'), ('doors', 'payload_openings_positive_extent'), ('windows', 'payload_openings_positive_extent'), ('rooms', 'payload_rooms_valid')):
        entries = payload.get(key, [])
        bad = sum(not poly_ok(e.get('polygon') or e.get('vertices') or []) for e in entries)
        prior = result.get(name, {'checked': 0, 'failed': 0})
        result[name] = {'checked': prior['checked'] + len(entries), 'failed': prior['failed'] + bad}
    unnamed = sum(not (r.get('label') or r.get('type')) for r in payload.get('rooms', []))
    result['payload_rooms_classed'] = {'checked': len(payload.get('rooms', [])), 'failed': unnamed}
    for v in result.values():
        v['pass'] = v['failed'] == 0
    return result


def evaluate(path,payload,ids_path=None):
    import ifcopenshell
    import ifcopenshell.validate
    model=ifcopenshell.open(str(path))
    logger=ifcopenshell.validate.json_logger()
    ifcopenshell.validate.validate(model,logger,express_rules=True)
    statements=[{k:str(v) for k,v in s.items()} for s in logger.statements]
    errors=[s for s in statements if s.get('level') in {'error','critical'}]
    result={'schema':model.schema,'express_pass':not errors,'express_errors':errors,'express_messages':statements,
            'ids_scope':'project minimal attributes; not general BIM quality certification'}
    try:
        from ifctester import ids
        specification=ids.open(str(ids_path or ROOT/'specs/floorplan.ids'))
        specification.validate(model)
        result['ids_pass']=bool(all(s.status for s in specification.specifications if s.name in LEGACY_IDS_SPECIFICATIONS))
        result['ids_extended_pass']=bool(all(s.status for s in specification.specifications))
        result['ids_specifications']=[{'name':s.name,'pass':bool(s.status),'applicable_entities':len(s.applicable_entities),
                                      'failed_entities':len(s.failed_entities)} for s in specification.specifications]
    except Exception as exc:
        result.update(ids_pass=False,ids_error=f'{type(exc).__name__}: {exc}')
    actual={k:len(model.by_type(t)) for k,t in [('rooms','IfcSpace'),('walls','IfcWall'),('doors','IfcDoor'),('windows','IfcWindow')]}
    supplied={k:len(payload.get(k,[])) for k in actual}
    result.update(supplied_counts=supplied,exported_counts=actual,
                  omitted_counts={k:max(0,supplied[k]-actual[k]) for k in actual},
                  # Walls may split into multiple solids; equality is only descriptive.
                  opening_export_complete=all(actual[k]==supplied[k] for k in ('doors','windows')))
    failures=[]; hosted=0
    for filling in model.by_type('IfcDoor')+model.by_type('IfcWindow'):
        links=list(getattr(filling,'FillsVoids',()))
        walls=[]
        if len(links)==1:
            opening=links[0].RelatingOpeningElement
            walls=[rel.RelatingBuildingElement for rel in getattr(opening,'VoidsElements',()) if rel.RelatingBuildingElement.is_a('IfcWall')]
        if len(links)==1 and len(walls)==1:hosted+=1
        else:failures.append({'global_id':filling.GlobalId,'fills_links':len(links),'wall_hosts':len(walls)})
    total=actual['doors']+actual['windows']; expected=supplied['doors']+supplied['windows']
    result.update(exported_openings_exactly_one_wall=hosted, exported_opening_host_failures=failures,
                  exported_host_pass=not failures, exported_host_pass_denominator=total,
                  supplied_openings_host_complete=(hosted==expected and total==expected), supplied_openings_denominator=expected)
    checks, pchecks = ifc_project_checks(model), payload_checks(payload)
    checks['fillings_exactly_one_wall_host'] = {'checked': total, 'failed': len(failures), 'pass': not failures, 'failed_ids': [f['global_id'] for f in failures[:20]]}
    result.update(project_checks=checks, payload_checks=pchecks,
                  project_checks_pass=all(c['pass'] for c in checks.values()),
                  payload_checks_pass=all(c['pass'] for c in pchecks.values()),
                  project_checks_scope='project-specific checks over exported IFC; not a BIM validation certificate')
    return result
