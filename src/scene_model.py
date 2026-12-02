"""Typed, immutable scene adapter for the frozen trained semantic taxonomy.

This adapter validates and reports geometry; it never relabels predictions or
repairs invalid polygons silently. IDs are content-derived and independent of
feature ordering. Pixel coordinates, including polygon holes, stay lossless.
"""
from dataclasses import dataclass, asdict, field, replace
import hashlib
import json
import math
from typing import Literal
from shapely.geometry import shape, mapping, LineString
from shapely.ops import unary_union
from shapely.validation import explain_validity
from src.config import INDEX_TO_LABEL
from src.host_support import opening_host_support


def _freeze(value):
    if isinstance(value, dict):
        return tuple((k, _freeze(v)) for k,v in sorted(value.items()))
    if isinstance(value, (list,tuple)):
        return tuple(_freeze(v) for v in value)
    return value


def _canonical_ring(ring):
    pts = [tuple(float(v) for v in p[:2]) for p in ring]
    if pts and pts[0] == pts[-1]:
        pts.pop()
    if not pts:
        return ()
    candidates = []
    for order in (pts, list(reversed(pts))):
        minimum = min(order)
        first = min((i for i,p in enumerate(order) if p==minimum),
                    key=lambda i: tuple(order[i:]+order[:i]))
        candidates.append(tuple(order[first:]+order[:first]))
    return min(candidates)


def _canonical_geometry(geometry):
    typ = geometry.get('type')
    coords = geometry.get('coordinates', [])
    def poly(rings):
        return (_canonical_ring(rings[0]), tuple(sorted(_canonical_ring(r) for r in rings[1:]))) if rings else ()
    if typ == 'Polygon':
        return typ, poly(coords)
    if typ == 'MultiPolygon':
        return typ, tuple(sorted(poly(p) for p in coords))
    return typ, _freeze(coords)


def _id(cls, geometry):
    payload = json.dumps([cls,_canonical_geometry(geometry)], separators=(',',':'),allow_nan=False)
    return f'{INDEX_TO_LABEL.get(cls,"unknown").lower()}_{hashlib.sha256(payload.encode()).hexdigest()[:20]}'


def feature_entity_id(feature):
    """Stable scene ID before any editor-only decomposition into solid pieces."""
    return _id(feature['class_id'],feature['geometry'])


@dataclass(frozen=True)
class PolygonGeometry:
    type: str
    coordinates: tuple


@dataclass(frozen=True)
class Evidence:
    source_id: str | None
    source_geometry: PolygonGeometry | None
    repaired_geometry: PolygonGeometry
    repair_status: str
    geometry_changed: bool | None
    source_available: bool
    shape_fit_status: str | None = None


@dataclass(frozen=True)
class Entity:
    id: str
    semantic_class_id: int
    semantic_label: str
    geometry: PolygonGeometry
    bounds: tuple[float,float,float,float] | None
    area_px: float
    evidence: Evidence
    validation_issues: tuple[str,...]
    needs_review: bool
    entity_type: str = field(init=False, default='Entity')


@dataclass(frozen=True)
class Room(Entity):
    boundary_kind: str = field(init=False, default='predicted_semantic_region')
    entity_type: str = field(init=False, default='Room')


@dataclass(frozen=True)
class Wall(Entity):
    entity_type: str = field(init=False, default='Wall')


@dataclass(frozen=True)
class Opening(Entity):
    host_wall_ids: tuple[str,...] = ()
    axis: tuple[float,float] | None = None
    thickness_px: float | None = None
    support_status: Literal['accepted','unresolved'] = 'unresolved'


@dataclass(frozen=True)
class Door(Opening):
    entity_type: str = field(init=False, default='Door')


@dataclass(frozen=True)
class Window(Opening):
    entity_type: str = field(init=False, default='Window')


@dataclass(frozen=True)
class PlanScene:
    image_size: tuple[int,int]
    rooms: tuple[Room,...]
    walls: tuple[Wall,...]
    doors: tuple[Door,...]
    windows: tuple[Window,...]
    validation_issues: tuple[str,...] = ()
    schema_version: str = '1.0'
    taxonomy: tuple = field(default_factory=lambda: tuple(sorted(INDEX_TO_LABEL.items())))

    def to_dict(self):
        # JSON roundtrip converts immutable tuples into ordinary arrays.
        return json.loads(json.dumps(asdict(self),allow_nan=False))


def _geom(geometry):
    return PolygonGeometry(str(geometry.get('type','Unknown')), _freeze(geometry.get('coordinates',())))


def build_scene_model(features, image_size):
    width,height = image_size
    if width <= 0 or height <= 0:
        raise ValueError('image_size must contain positive dimensions')
    entities, aliases, scene_issues, opening_sources, wall_envelopes = {}, {}, [], {}, {}
    for feature in features:
        cls = feature.get('class_id')
        if cls == 0:
            continue
        if cls not in INDEX_TO_LABEL:
            scene_issues.append(f'Unknown semantic class {cls!r}; feature is not assigned a guessed class')
            continue
        geometry = feature.get('geometry',{})
        try:
            identity = _id(cls,geometry)
        except (ValueError,TypeError):
            raise ValueError('Scene geometry must contain finite JSON coordinates') from None
        issues = [str(i) for i in feature.get('constraint_issues',[])]
        bounds, area, polygon = None, 0., None
        try:
            polygon = shape(geometry)
            if polygon.geom_type not in ('Polygon','MultiPolygon'):
                issues.append('non_polygon_geometry')
            elif polygon.is_empty:
                issues.append('empty_geometry')
            else:
                bounds = tuple(float(x) for x in polygon.bounds)
                area = float(polygon.area)
                if not polygon.is_valid:
                    issues.append('invalid_polygon: '+explain_validity(polygon))
                if bounds[0]<0 or bounds[1]<0 or bounds[2]>width or bounds[3]>height:
                    issues.append('outside_image_bounds')
        except (ValueError,TypeError,KeyError):
            issues.append('unreadable_geometry')
        source = feature.get('source_geometry')
        changed = None
        if source is not None and polygon is not None:
            try:
                changed = not polygon.equals(shape(source))
            except (ValueError,TypeError,KeyError):
                issues.append('invalid_source_geometry')
        status = str(feature.get('repair_status','unreported'))
        evidence = Evidence(str(feature['source_id']) if 'source_id' in feature else None,
            _geom(source) if source is not None else None,_geom(geometry),status,changed,source is not None,feature.get("shape_fit_status"))
        needs_review = bool(issues or feature.get('needs_review') or feature.get('review_required') or
                            status in ('retained_irregular','unattached'))
        ctor = {7:Wall,8:Door,9:Window}.get(cls,Room)
        entity = ctor(identity,cls,INDEX_TO_LABEL[cls],_geom(geometry),bounds,area,evidence,
                      tuple(sorted(set(issues))),needs_review)
        if identity in entities:
            scene_issues.append(f'duplicate_geometry:{identity}')
        else:
            entities[identity] = entity
        if cls==7:
            wall_envelopes[identity] = feature.get('host_geometry',geometry)
            merged_aliases = [m.get('wall_run_id') for m in feature.get('merged_features',[])]
            for alias in (feature.get('wall_run_id'),feature.get('id'),identity,*merged_aliases):
                if alias is not None:
                    aliases.setdefault(str(alias),set()).add(identity)
        elif cls in (8,9):
            opening_sources[identity] = feature
    for identity,feature in opening_sources.items():
        entity = entities[identity]
        host = feature.get('opening_host') or {}
        # Legacy wall indices refer to pre-cut run IDs, never final list positions.
        refs = host.get('wall_ids',host.get('host_wall_ids',host.get('wall_run_ids')))
        if refs is None:
            refs = [f'wall:{i}' for i in host.get('wall_indices',[])]
        resolved = set()
        missing = False
        for ref in refs:
            matches = aliases.get(str(ref),set())
            resolved.update(matches)
            missing |= not bool(matches)
        issues = list(entity.validation_issues)
        if missing:
            issues.append('missing_host_reference')
        axis = host.get('axis')
        thickness = host.get('thickness_px')
        valid_axis = (isinstance(axis,(list,tuple)) and len(axis)==2 and
            all(isinstance(v,(int,float)) and math.isfinite(v) for v in axis) and
            abs(math.hypot(*axis)-1)<.01)
        valid_thickness = isinstance(thickness,(float,int)) and math.isfinite(thickness) and thickness>0
        if resolved and valid_thickness:
            opening_polygon = shape(feature['geometry'])
            nearby = {wall_id for wall_id in resolved
                      if shape(asdict(entities[wall_id].geometry)).distance(opening_polygon)
                      <= max(1.,float(thickness)*.25)}
            if not nearby:
                issues.append('host_geometry_mismatch')
            if any(not (aliases.get(str(ref),set()) & nearby) for ref in refs):
                missing = True
                issues.append('host_geometry_mismatch')
            resolved = nearby
        opening_dimensions_valid = True
        if valid_axis and valid_thickness:
            aperture = shape(feature['geometry'])
            if aperture.geom_type != 'Polygon' or not aperture.is_valid:
                opening_dimensions_valid = False
            else:
                nx,ny = -axis[1],axis[0]
                projections = [x*nx+y*ny for x,y in aperture.exterior.coords]
                opening_dimensions_valid = abs(max(projections)-min(projections)-thickness) <= max(.5,.1*thickness)
            if not opening_dimensions_valid:
                issues.append('opening_axis_thickness_mismatch')
        gap_supported = True
        if entity.evidence.repair_status in ('aligned','aligned_gap') and resolved and valid_axis and valid_thickness:
            opening_polygon = shape(feature['geometry'])
            host_ids = sorted(resolved)
            envelopes = [shape(wall_envelopes[w]) for w in host_ids]
            support = opening_host_support(opening_polygon,envelopes)
            gap_supported = support['accepted']
            if entity.evidence.repair_status != 'aligned_gap':
                gap_supported = bool(support['covered_host_indices'])
            if not gap_supported:
                issues.append('incomplete_gap_support' if entity.evidence.repair_status=='aligned_gap'
                              else 'incomplete_host_coverage')
        accepted = (entity.evidence.repair_status in ('aligned','aligned_gap') and bool(resolved)
                    and not missing and valid_axis and valid_thickness and opening_dimensions_valid and gap_supported and not entity.needs_review)
        if not accepted:
            issues.append('unresolved_opening')
        entities[identity] = replace(entity,host_wall_ids=tuple(sorted(resolved)),
            axis=tuple(axis) if valid_axis else None,thickness_px=float(thickness) if valid_thickness else None,
            support_status='accepted' if accepted else 'unresolved',
            validation_issues=tuple(sorted(set(issues))),needs_review=not accepted or entity.needs_review)
    def group(kind):
        return tuple(sorted((e for e in entities.values() if isinstance(e,kind)),key=lambda e:e.id))
    return PlanScene((int(width),int(height)),group(Room),group(Wall),group(Door),group(Window),
                     tuple(sorted(set(scene_issues))))


def build_scene(features, image_size):
    """Return the canonical scene as a JSON-serializable dictionary."""
    return build_scene_model(features,image_size).to_dict()
