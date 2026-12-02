"""Fit individual straight wall runs without boxing a connected wall network."""
import cv2
import numpy as np
from shapely.geometry import Polygon, Point, LineString, shape
from shapely import intersects_xy, set_precision
from shapely.affinity import rotate
from shapely.ops import unary_union
from src.polygon_parts import solid_parts
from src import thresholds

SUPPORTED_SNAP_TOL = thresholds.value('wall_runs.SUPPORTED_SNAP_TOL', .75,
    'px: a proposed local wall alignment must stay inside this buffer of the fitted run')
SUPPORTED_SNAP_COVERAGE = thresholds.value('wall_runs.SUPPORTED_SNAP_COVERAGE', .85,
    'share of the fitted run that a proposed alignment must still cover', high=1.)
FALLBACK_EDGE_TOL_FRAC = thresholds.value('wall_runs.FALLBACK_EDGE_TOL_FRAC', .2,
    'x thickness: edge tolerance of the fallback run fitter (used only when the graph fit abstains)')


def _parts(g):
    if g.is_empty:
        return []
    if g.geom_type == 'Polygon':
        return [g]
    return [p for p in g.geoms if p.geom_type == 'Polygon' and not p.is_empty]


def _fit_axis_runs(geometry, *, extra_runs=()):
    """Return fitted runs plus significant unsupported residuals.

    Fits can move an edge within 20% of local thickness (0.75--3 pixels).
    This is a geometric tolerance, not a claim of calibrated confidence.
    Closed cutouts and open parallel-wall gaps remain protected by support.
    """
    source = shape(geometry)
    if not source.is_valid:
        source = source.buffer(0)
    protected_voids = unary_union([Polygon(ring) for part in _parts(source) for ring in part.interiors])
    rect = source.minimum_rotated_rectangle
    # Raster rounding may erase subpixel open channels. Protect long voids
    # with source wall material on both transverse sides before raster fitting.
    voids=list(_parts(protected_voids))
    for void in _parts(rect.difference(source)):
        vr=void.minimum_rotated_rectangle
        vp=np.asarray(vr.exterior.coords)[:4]
        ve=np.roll(vp,-1,axis=0)-vp
        vl=np.linalg.norm(ve,axis=1)
        long_index=int(np.argmax(vl))
        if min(vl)<=1e-8 or min(vl)>2. or max(vl)<max(5.,4*min(vl)):
            continue
        axis=ve[long_index]/vl[long_index]
        normal=np.array([-axis[1],axis[0]])
        center=np.array([void.representative_point().x,void.representative_point().y])
        reach=min(vl)/2+.5
        if all(source.covers(Point(center+sign*reach*normal)) for sign in (-1,1)):
            voids.append(void)
    protected_voids=unary_union(voids)
    coords = list(rect.exterior.coords)[:-1]
    lengths = [np.linalg.norm(np.subtract(coords[i], coords[(i+1)%4])) for i in range(4)]
    if (source.geom_type == 'Polygon' and not source.interiors and protected_voids.is_empty
            and source.length <= 1.3 * rect.length
            and source.area / max(rect.area, 1) >= .88 and max(lengths) >= 2 * min(lengths)):
        if rect.difference(source.buffer(.75, join_style=2)).area < 1e-6:
            return [coords]

    x0,y0,x1,y1 = source.bounds
    x0,y0 = int(np.floor(x0))-2,int(np.floor(y0))-2
    binary = np.zeros((int(np.ceil(y1))-y0+3,int(np.ceil(x1))-x0+3),np.uint8)
    for p in _parts(source):
        cv2.fillPoly(binary,[np.rint(np.asarray(p.exterior.coords)-[x0,y0]).astype('int32')],1)
        for ring in p.interiors:
            cv2.fillPoly(binary,[np.rint(np.asarray(ring.coords)-[x0,y0]).astype('int32')],0)
    distance = cv2.distanceTransform(binary,cv2.DIST_L2,5)
    maxima = (distance >= cv2.dilate(distance,np.ones((3,3),np.uint8))) & (distance>0)
    thickness = max(2.,float(np.median(distance[maxima])*2-1)) if maxima.any() else 2.
    kernel_length = max(7,int(round(3*thickness)))
    fitted=[p for p in extra_runs if p.intersection(protected_voids).area < 1e-7]
    tolerance = max(.75, min(3., thickness * FALLBACK_EDGE_TOL_FRAC))
    support=source.buffer(tolerance,join_style=2)
    for horizontal in (True,False):
        work=binary if horizontal else binary.T.copy()
        opened=cv2.morphologyEx(work,cv2.MORPH_OPEN,np.ones((1,kernel_length),np.uint8))
        count,labels,stats,_=cv2.connectedComponentsWithStats(opened,8)
        for i in range(1,count):
            x,y,w,h,area=stats[i]
            if w < kernel_length:
                continue
            # A directional component can still contain a T junction or
            # parallel runs joined at one end. Track separate transverse
            # intervals instead of fitting its complete bounding envelope.
            tracks, active = [], []
            for col in range(x,x+w):
                rows=np.flatnonzero(labels[:,col]==i)
                intervals=[]
                if len(rows):
                    for group in np.split(rows,np.flatnonzero(np.diff(rows)>1)+1):
                        intervals.append((float(group[0]),float(group[-1])))
                remaining=list(active)
                next_active=[]
                for low,high in intervals:
                    match=next((track for track in remaining
                        if abs(track[-1][1]-low)<=2*tolerance
                        and abs(track[-1][2]-high)<=2*tolerance),None)
                    if match is None:
                        match=[]
                    else:
                        remaining.remove(match)
                    match.append((col,low,high))
                    next_active.append(match)
                tracks.extend(remaining)
                active=next_active
            tracks.extend(active)
            for track in tracks:
                if len(track)<kernel_length:
                    continue
                left,right=track[0][0],track[-1][0]
                bottom=float(np.median([v[1] for v in track]))
                top=float(np.median([v[2] for v in track]))
                if top-bottom<1 or right-left < 2*(top-bottom):
                    continue
                pts=[[left,bottom],[right,bottom],[right,top],[left,top]]
                if not horizontal:pts=[[v,u] for u,v in pts]
                pts=[[u+x0,v+y0] for u,v in pts]
                candidate=Polygon(pts)
                if candidate.intersection(protected_voids).area>1e-7:
                    continue
                if candidate.difference(support).area>1e-6:
                    continue
                if candidate.intersection(source).area/candidate.area<.85:
                    continue
                if not fitted or candidate.difference(unary_union(fitted)).area > .2*candidate.area:
                    fitted.append(candidate)
    if not fitted:
        return [list(p.exterior.coords)[:-1] for p in solid_parts(source.__geo_interface__)]
    # Keep branches that directional fitting cannot explain. Remove only the
    # thin boundary residuals, rather than deleting unmatched wall structures.
    covered=unary_union(fitted)
    remainder=source.difference(covered)
    for p in _parts(remainder):
        # Trim only unsupported boundary noise, never the source material
        # connecting two runs or joining a retained branch to its fitted run.
        core=p.difference(covered.buffer(max(1.5,tolerance),join_style=2))
        significant=any(part.area >= max(4,thickness*thickness*.25) for part in _parts(core))
        connector=sum(p.distance(run)<1e-6 for run in (_parts(covered) if extra_runs else fitted))>=2 and p.area>.1
        if significant or connector:
            from src.primitive_fit import fit_primitive
            primitive = fit_primitive(p)
            if primitive is not None and primitive[0].intersection(protected_voids).area < 1e-7:
                fitted.append(primitive[0])
                continue
            # Recover thin runs with subpixel drift that directional opening
            # can fragment, without boxing a broad L/U-shaped residual.
            minx,miny,maxx,maxy=p.bounds
            width,height=maxx-minx,maxy-miny
            candidate=p.minimum_rotated_rectangle
            if max(width,height) > 3*max(min(width,height),1) and p.area/candidate.area > .65:
                local_tolerance = max(tolerance, min(3., min(width,height)*.4))
                if (candidate.intersection(protected_voids).area < 1e-7
                        and candidate.difference(p.buffer(local_tolerance,join_style=2)).area < 1.):
                    fitted.append(candidate)
                    continue
            # Keep junction material, but remove pixel staircase detail when
            # the local edit preserves every attachment to the fitted graph.
            simplified=p.simplify(min(2.,tolerance),preserve_topology=True)
            attached=[run for run in fitted if p.distance(run)<1e-6]
            if (simplified.geom_type=='Polygon' and simplified.is_valid
                    and len(simplified.interiors)==len(p.interiors)
                    and simplified.symmetric_difference(p).area <= .05*p.area
                    and simplified.intersection(protected_voids).area < 1e-7
                    and all(simplified.distance(run)<1e-6 for run in attached)):
                p=simplified
            fitted.extend(solid_parts(p.__geo_interface__))
    return [list(p.exterior.coords)[:-1] for p in fitted]


def supported_snap(original, candidate, tolerance=SUPPORTED_SNAP_TOL):
    """Accept a local alignment only inside the run's small support envelope."""
    before,after=Polygon(original),Polygon(candidate)
    return (after.is_valid and after.area>0 and
            after.difference(before.buffer(tolerance,join_style=2)).area<1e-6 and
            before.intersection(after).area >= SUPPORTED_SNAP_COVERAGE*before.area)


def _dominant_axis_angle(source):
    """Estimate a common wall-axis frame from long supported boundary edges.

    A scan can be slightly tilted even when its wall graph is orthogonal.
    Morphological horizontal/vertical filters should operate in that frame,
    not force those edges onto the image axes.
    """
    simplified = source.simplify(min(3., max(.5, source.length*.001)), preserve_topology=True)
    angles, weights = [], []
    for poly in _parts(simplified):
        for ring in [poly.exterior, *poly.interiors]:
            coords = np.asarray(ring.coords)
            for dx,dy in np.diff(coords, axis=0):
                length = float(np.hypot(dx,dy))
                if length < 10.:
                    continue
                angle = (float(np.degrees(np.arctan2(dy,dx)))+45.) % 90.-45.
                angles.append(angle)
                weights.append(length)
    if not angles:
        return 0.
    # Angular distances wrap because perpendicular walls share one frame.
    def distance(a,b):
        return abs((a-b+45.)%90.-45.)
    best = max(angles, key=lambda a:sum(w for b,w in zip(angles,weights) if distance(a,b)<=2.))
    cluster = [(best+((a-best+45.)%90.-45.), w) for a,w in zip(angles,weights) if distance(a,best)<=2.]
    if sum(w for _,w in cluster) < .55*sum(weights):
        return 0.
    ordered = sorted(cluster)
    halfway = sum(w for _,w in ordered)*.5
    total = 0.
    for angle,weight in ordered:
        total += weight
        if total >= halfway:
            return angle if abs(angle) >= 2. else 0.
    return 0.


def _regressed_runs(source):
    """Track transverse source sections in locally observed direction frames.

    Unlike contour-edge bands, a track can span many staircase edges. Fit its
    midpoints robustly and offset by its local median width. Junctions split
    tracks; a later supported merge can reconnect collinear pieces.
    """
    from src.primitive_fit import fit_line
    directions = [0., 90.]
    evidence = []
    for part in _parts(source):
        for ring in [part.simplify(2., preserve_topology=True).exterior,
                     *part.simplify(2., preserve_topology=True).interiors]:
            for edge in np.diff(np.asarray(ring.coords), axis=0):
                length = np.linalg.norm(edge)
                if length >= 20:
                    evidence.append((length, np.degrees(np.arctan2(edge[1], edge[0])) % 180))
    for _, angle in sorted(evidence, reverse=True):
        if all(abs((angle-other+90) % 180-90) > 3 for other in directions):
            directions.append(angle)
        if len(directions) >= 10:
            break
    runs = []
    for angle in directions:
        local = rotate(source, -angle, origin=(0, 0))
        x0, y0, x1, y1 = local.bounds
        active, tracks = [], []
        # Native pixel spacing, bounded for very large uploads.
        count = min(2048, max(2, int(np.ceil(x1-x0))+1))
        for x in np.linspace(x0+1e-5, x1-1e-5, count):
            cut = local.intersection(LineString([(x, y0-1), (x, y1+1)]))
            sections = [cut] if cut.geom_type == 'LineString' else getattr(cut, 'geoms', [])
            remaining, following = list(active), []
            for section in sections:
                if section.geom_type != 'LineString' or section.length < 1:
                    continue
                low, high = section.bounds[1], section.bounds[3]
                width, center = high-low, (high+low)/2
                compatible = [t for t in remaining
                    if abs((t[-1][1]+t[-1][2])/2-center) <= max(1.5, .2*width)
                    and abs(t[-1][2]-t[-1][1]-width) <= max(2., .25*width)]
                track = min(compatible, key=lambda t: abs((t[-1][1]+t[-1][2])/2-center)) if compatible else []
                if compatible:
                    remaining.remove(track)
                track.append((x, low, high))
                following.append(track)
            tracks.extend(remaining)
            active = following
        tracks.extend(active)
        for track in tracks:
            rows = np.asarray(track)
            if len(rows) < 7 or rows[-1, 0]-rows[0, 0] < max(12., 3*np.median(rows[:, 2]-rows[:, 1])):
                continue
            band = Polygon(np.r_[rows[:, :2], rows[::-1, [0, 2]]])
            if not band.is_valid:
                continue
            result = fit_line(band)
            if result is not None:
                candidate = rotate(result[0], angle, origin=(0, 0))
                if not runs or candidate.difference(unary_union(runs)).area > .2*candidate.area:
                    runs.append(candidate)
    return _merge_supported_runs(source, runs)


def _merge_supported_runs(source, runs):
    """Join overlapping/adjacent collinear fits, never bridge a source gap."""
    from src.primitive_fit import fit_line
    runs = list(runs)
    def frame(p):
        pts = np.asarray(p.minimum_rotated_rectangle.exterior.coords)[:4]
        edges = np.roll(pts, -1, axis=0)-pts
        lengths = np.linalg.norm(edges, axis=1)
        axis = edges[np.argmax(lengths)]/max(lengths)
        return axis, min(lengths)
    changed = True
    while changed:
        changed = False
        for i, a in enumerate(runs):
            axis, width = frame(a)
            for j in range(i+1, len(runs)):
                b = runs[j]
                other, bw = frame(b)
                if (abs(np.dot(axis, other)) < np.cos(np.radians(3))
                        or abs(width-bw) > max(1.5, .2*min(width,bw))
                        or a.distance(b) > max(width,bw)*2):
                    continue
                normal = np.array([-axis[1], axis[0]])
                if abs(np.dot(np.array(a.centroid.coords[0])-b.centroid.coords[0], normal)) > .2*min(width,bw):
                    continue
                envelope = a.union(b).convex_hull
                evidence = source.intersection(envelope)
                # A door, channel or missing section is not boundary noise.
                if evidence.geom_type != 'Polygon' or evidence.interiors:
                    continue
                result = fit_line(evidence)
                if result is None:
                    continue
                candidate = result[0]
                if a.union(b).difference(candidate.buffer(.75)).area > .01*(a.area+b.area):
                    continue
                runs[i] = candidate
                runs.pop(j)
                changed = True
                break
            if changed:
                break
    return runs


def _restore_source_connections(source, pieces):
    """Restore only original material connecting newly separated output parts."""
    pieces=[part for p in pieces if not p.is_empty
            for part in _parts(set_precision(p,1e-6))]
    source=set_precision(source,1e-6)
    combined=unary_union(pieces)
    for _ in range(3):
        components=_parts(combined)
        if len(components)<=len(_parts(source)):
            break
        bridges=[]
        for remainder in _parts(source.difference(combined)):
            if sum(remainder.distance(p)<1e-5 for p in components)>=2:
                bridges.extend(solid_parts(remainder.__geo_interface__))
        if not bridges:
            break
        pieces.extend(bridges)
        combined=unary_union(pieces)
    return [list(p.exterior.coords)[:-1] for p in pieces]


def fit_wall_runs(geometry):
    """Combine regressed runs with supported residual branches and junctions."""
    source=shape(geometry)
    if not source.is_valid:
        source=source.buffer(0)
    from src.primitive_fit import fit_primitive
    primitive = fit_primitive(source)
    if primitive is not None:
        return [list(primitive[0].exterior.coords)[:-1]]
    angle=_dominant_axis_angle(source)
    extras=_regressed_runs(source)
    if not angle:
        fitted=_fit_axis_runs(source.__geo_interface__,extra_runs=extras)
        return _restore_source_connections(source,[Polygon(p) for p in fitted])
    origin=(source.centroid.x,source.centroid.y)
    local=rotate(source,-angle,origin=origin)
    local_extras=[rotate(p,-angle,origin=origin) for p in extras]
    fitted=_fit_axis_runs(local.__geo_interface__,extra_runs=local_extras)
    return _restore_source_connections(source,[rotate(Polygon(p),angle,origin=origin) for p in fitted])
