"""Strict CubiCasa polygon annotations in native image pixels.

SVG viewport dimensions describe the drawing extent, not the PNG canvas.
CubiCasa coordinates are already native pixels: never resize or translate them. Nonidentity
viewBox mappings are rejected; affine element transforms are applied once.
Door Panel paths are drawing symbols, not aperture footprints. Other nonpolygon
semantic shapes are unsupported and fail explicitly.

Self-intersecting polygons (bow-ties, touching rings) are the only geometry that is
repaired, and only when ``repair_invalid`` is true (the default). The repair is
``shapely.make_valid``, which yields the even-odd region -- the same region PIL's
``ImageDraw.polygon`` fills when the training masks and ``rasterize_features`` draw the
original ring. It is accepted only if the PIL rasters of original and repaired parts differ
by no more than a one-pixel band along the polygon perimeter; otherwise, and for every other
defect (out-of-bounds, zero area, holes after repair), the whole plan fails as before.
Repaired features carry a ``gt_repair`` record.
"""
from __future__ import annotations
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image, ImageDraw
import shapely
from shapely.geometry import Polygon, mapping
from shapely.validation import make_valid
from src.config import INDEX_TO_LABEL, SVG_SUBTYPE_TO_FUSE
from src.svg_to_mask import SKIP_CLASS_TOKENS, TYPED_FIRST_WORDS

class GTError(ValueError):
    """Annotation cannot safely be interpreted under the coordinate contract."""

REPAIR_BAND_PX = 1.0  # raster disagreement allowed per pixel of perimeter, plus 4 px


def _fill(rings, width, height):
    canvas = Image.new('L', (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    for ring in rings:
        draw.polygon([tuple(p) for p in ring], fill=1)
    return np.array(canvas, dtype=bool)


def repair_self_intersection(points, width: int, height: int, source_id: str):
    """Return ([simple Polygon parts], repair record) for a self-intersecting ring."""
    original = Polygon(points)
    fixed = make_valid(original)
    parts = [g for g in shapely.get_parts(shapely.get_parts(fixed))
             if g.geom_type == 'Polygon' and g.area > 1e-9]
    if not parts:
        raise GTError(f'invalid/degenerate polygon: {source_id}')
    if any(len(g.interiors) for g in parts):
        raise GTError(f'invalid polygon repair would create holes: {source_id}')
    difference = int((_fill([points], width, height)
                      ^ _fill([list(g.exterior.coords) for g in parts], width, height)).sum())
    band = original.length * REPAIR_BAND_PX + 4
    if difference > band:
        raise GTError(f'invalid polygon repair changes raster beyond edge band: {source_id}')
    return parts, {'method': 'make_valid', 'parts': len(parts), 'raster_symdiff_px': difference,
                   'edge_band_px': round(band, 3), 'validity': 'self-intersection'}

_NUMBER = r'[-+]?(?:\d*\.\d+|\d+\.?\d*)(?:[eE][-+]?\d+)?'

def _numbers(value: str) -> list[float]:
    rest = re.sub(_NUMBER, '', value)
    if rest.replace(',', '').strip():
        raise GTError(f'invalid numeric list: {value[:100]}')
    values = [float(x) for x in re.findall(_NUMBER, value)]
    if not all(math.isfinite(x) for x in values):
        raise GTError('nonfinite coordinates')
    return values

def affine(value: str) -> np.ndarray:
    result = np.eye(3)
    matches = list(re.finditer(r'([A-Za-z]+)\s*\(([^)]*)\)', value))
    if re.sub(r'([A-Za-z]+)\s*\(([^)]*)\)', '', value).replace(',', '').strip():
        raise GTError(f'unsupported transform: {value}')
    for match in matches:
        name, args = match.group(1), _numbers(match.group(2))
        m = np.eye(3)
        if name == 'matrix' and len(args) == 6:
            a,b,c,d,e,f = args; m = np.array([[a,c,e],[b,d,f],[0,0,1.]])
        elif name == 'translate' and len(args) in (1,2):
            m[:2,2] = [args[0], args[1] if len(args)==2 else 0]
        elif name == 'scale' and len(args) in (1,2):
            m[0,0],m[1,1] = args[0],args[-1]
        elif name == 'rotate' and len(args) in (1,3):
            t = math.radians(args[0]); m[:2,:2] = [[math.cos(t),-math.sin(t)],[math.sin(t),math.cos(t)]]
            if len(args)==3:
                origin=np.array(args[1:]);m[:2,2]=origin-m[:2,:2]@origin
        elif name in ('skewX','skewY') and len(args)==1:
            m[0 if name=='skewX' else 1,1 if name=='skewX' else 0]=math.tan(math.radians(args[0]))
        else:
            raise GTError(f'unsupported transform: {match.group(0)}')
        result = result @ m
    if not np.isfinite(result).all() or abs(np.linalg.det(result)) < 1e-12:
        raise GTError('singular/nonfinite transform')
    return result

def parse_svg(svg_path: str | Path, width: int, height: int, repair_invalid: bool = True) -> list[dict]:
    """Return cleanup-compatible features; fail the entire plan on unsafe GT."""
    if width <= 0 or height <= 0:
        raise GTError('positive native dimensions required')
    root = ET.parse(svg_path).getroot()
    declared=[]
    for key, actual in [('width',width),('height',height)]:
        value=root.get(key,'').removesuffix('px'); values=_numbers(value)
        if len(values)!=1 or values[0]<=0:
            raise GTError(f'invalid SVG {key}: {value}')
        declared.append(values[0])
    if root.get('viewBox'):
        vb=_numbers(root.get('viewBox',''))
        if len(vb)!=4 or not np.allclose(vb,[0,0,*declared],atol=1e-6,rtol=0):
            raise GTError('nonidentity viewBox mapping unsupported')
    features=[]; owners=[]
    def walk(elem, matrix, owner=None, panel=False):
        tag=elem.tag.rsplit('}',1)[-1]; tokens=elem.get('class','').split()
        if tag=='svg' and elem is not root:
            raise GTError('nested SVG viewport unsupported')
        if set(tokens)&SKIP_CLASS_TOKENS or tag in ('defs','metadata'):
            return
        if tokens and tokens[0]=='FixedFurniture':
            return
        matrix=matrix @ affine(elem.get('transform',''))
        if elem.get('clip-path') or elem.get('mask'):
            raise GTError('clipping/masking unsupported')
        if tokens and tokens[0] in TYPED_FIRST_WORDS:
            kind=tokens[0]
            if kind=='Space':
                if len(tokens)<2 or tokens[1] not in SVG_SUBTYPE_TO_FUSE or SVG_SUBTYPE_TO_FUSE[tokens[1]] not in (1,2,3,4,5,6,10):
                    raise GTError(f'unknown room class: {tokens}')
                cid=SVG_SUBTYPE_TO_FUSE[tokens[1]]
            else:
                cid={'Wall':7,'Door':8,'Window':9}[kind]
            # Source SVG IDs are frequently repeated ('Door', 'Wall', etc.).
            # Traversal ordinal identifies the semantic ELEMENT; all its polygons
            # share that identity, while the original ID remains provenance only.
            owner={'class_id':cid,'source_id':f'svg-group-{len(owners)}',
                   'original_svg_id':elem.get('id'),'count':0};owners.append(owner)
            panel=False
        panel=panel or bool(tokens and tokens[0]=='Panel' and owner and owner['class_id']==8)
        if owner and tag=='polygon':
            nums=_numbers(elem.get('points',''))
            if len(nums)<6 or len(nums)%2:
                raise GTError('polygon requires at least three complete points')
            points=np.array(nums).reshape(-1,2)
            points=(matrix @ np.column_stack([points,np.ones(len(points))]).T).T[:,:2]
            # At most one pixel for fractional viewport rounding, no clipping.
            if (points[:,0]<-1).any() or (points[:,0]>width+1).any() or (points[:,1]<-1).any() or (points[:,1]>height+1).any():
                raise GTError(f'polygon outside native bounds: {owner["source_id"]}')
            poly=Polygon(points)
            repair=None
            if not poly.is_valid or poly.area<=1e-9:
                if not repair_invalid:
                    raise GTError(f'invalid/degenerate polygon: {owner["source_id"]}')
                parts,repair=repair_self_intersection(points,width,height,owner['source_id'])
            else:
                parts=[poly]
            owner['count']+=1
            for part in parts:
                feature={'class_id':owner['class_id'],'class_label':INDEX_TO_LABEL[owner['class_id']], 'label':INDEX_TO_LABEL[owner['class_id']], 'source_geometry_kind':'annotation_footprint_before_semantic_z_order', 'source_id':owner['source_id'], 'original_svg_id':owner['original_svg_id'], 'geometry':mapping(part)}
                if repair: feature['gt_repair']=repair
                features.append(feature)
        elif owner and tag in ('path','rect','circle','ellipse','polyline','use'):
            if not (panel and tag=='path'):
                raise GTError(f'unsupported semantic {tag}: {owner["source_id"]}')
        for child in elem:
            walk(child,matrix,owner,panel)
    walk(root,np.eye(3))
    if not features:
        raise GTError('no semantic polygons')
    empty=[o['source_id'] for o in owners if o['count']==0]
    if empty:
        raise GTError(f'typed groups without polygon footprints: {empty[:5]}')
    return features

def rasterize_features(features: list[dict], width: int, height: int) -> np.ndarray:
    canvas=Image.new('L',(width,height),0);draw=ImageDraw.Draw(canvas)
    order=lambda f: {7:1,8:2,9:3}.get(f['class_id'],0)
    for feature in sorted(features,key=order):
        geom=feature['geometry']
        if geom['type']!='Polygon' or len(geom['coordinates'])!=1:
            raise GTError('GT rasterizer expects simple polygon footprints')
        draw.polygon([tuple(p) for p in geom['coordinates'][0]],fill=feature['class_id'])
    return np.array(canvas)

# Explicit alias for callers using the naming in the evaluation design.
load_vector_gt = parse_svg


def visible_features(features: list[dict]) -> list[dict]:
    """Visible semantic polygons after painter order, for polygon-IoU metrics.

    Original footprints remain the structural/instance annotation. This separate
    view removes wall-under-opening and room-under-wall occlusion without changing
    source IDs. Later source polygons win ties, exactly as rasterize_features.
    """
    from shapely.geometry import GeometryCollection, shape
    covered=GeometryCollection();result=[]
    order=lambda f: {7:1,8:2,9:3}.get(f['class_id'],0)
    for feature in reversed(sorted(features,key=order)):
        geometry=shape(feature['geometry'])
        visible=geometry.difference(covered)
        covered=covered.union(geometry)
        parts=[visible] if visible.geom_type=='Polygon' else list(getattr(visible,'geoms',[]))
        for part in parts:
            if part.geom_type=='Polygon' and part.area>0:
                result.append({**feature,'geometry':mapping(part),'source_geometry_kind':'semantic_visible_after_z_order'})
    return list(reversed(result))
