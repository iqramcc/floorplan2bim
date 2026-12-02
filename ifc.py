import json
import csv
import math
import threading
from pathlib import Path
import ifcopenshell
import ifcopenshell.api
import ifcopenshell.api.owner.settings
from shapely.geometry import Polygon, MultiPolygon, LineString, Point, shape
from shapely import set_precision
from shapely.ops import transform
from shapely.ops import unary_union
from src.host_support import opening_host_support, PIXEL_CONTACT_TOLERANCE
from src.opening_heights import window_levels

_EXPORT_LOCK = threading.RLock()
# Float-noise repair of wall envelopes that become self-touching after the pixel->metre
# transform. Measured on 42 failing exports (157 walls): 1e-6 px repairs all with <1e-6
# relative area change; a 1e-4 px grid fails the area guard on 8 of them.
WALL_SNAP_GRID_PX = 1e-6
WALL_SNAP_AREA_TOLERANCE = 1e-6

def _opening_requires_review(entry):
    return (entry.get('repair_status') == 'unattached'
            or entry.get('support_status') == 'unresolved'
            or bool(entry.get('needs_review') or entry.get('review_required')
                    or entry.get('constraint_issues')))


class BIMPipeline:
    def __init__(self, scale=0.01, default_wall_height=3.0):
        self.scale = scale
        self.height = default_wall_height
        _mapping_path = str(Path(__file__).resolve().parent / 'mapping.json')
        self.mapping = self.load_mapping(_mapping_path)

    def load_mapping(self, json_path):
        mapping = {}
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                raw_mapping = json.load(f)
                for k, v in raw_mapping.items():
                    mapping[str(k).strip().lower().replace(" ", "")] = v
        except Exception as e:
            print(f"[ERROR] Failed to load mapping from {json_path}: {e} — no elements will be created!")
        return mapping

    def normalize_label(self, label):
        if not label:
            return ""
        return str(label).strip().lower().replace(" ", "")

    def get_coords(self, polygon, canvas_h):
        return [(v[0] * self.scale, (canvas_h - v[1]) * self.scale) for v in polygon]

    def get_centerline_and_thickness(self, polygon):
        rect = polygon.minimum_rotated_rectangle
        coords = list(rect.exterior.coords)
        
        edges = []
        for i in range(4):
            p1, p2 = coords[i], coords[i+1]
            length = math.hypot(p2[0]-p1[0], p2[1]-p1[1])
            edges.append((length, p1, p2))
            
        edges.sort(key=lambda x: x[0])
        thickness = edges[0][0]
        
        short1, short2 = edges[0], edges[1]
        mid1 = ((short1[1][0] + short1[2][0])/2, (short1[1][1] + short1[2][1])/2)
        mid2 = ((short2[1][0] + short2[2][0])/2, (short2[1][1] + short2[2][1])/2)
        
        dx = mid2[0] - mid1[0]
        dy = mid2[1] - mid1[1]
        angle = math.degrees(math.atan2(dy, dx)) % 180
        
        return LineString([mid1, mid2]), thickness, angle

    def _entry_wall_polygons(self, entry, canvas_h):
        """Host envelope is authoritative only while editor metadata is valid."""
        if entry.get('host_geometry'):
            pixels = shape(entry['host_geometry'])
            geom = transform(lambda x, y, z=None: (x * self.scale, (canvas_h-y)*self.scale), pixels)
        else:
            pixels = Polygon(entry['polygon'], [list(ring) for ring in entry.get('holes', [])])
            geom = Polygon(self.get_coords(entry['polygon'], canvas_h),
                           [self.get_coords(ring, canvas_h) for ring in entry.get('holes', [])])
        if not geom.is_valid or geom.is_empty:
            geom = self._snap_invalid_wall(pixels, canvas_h)
        return [geom] if geom.geom_type == 'Polygon' else list(geom.geoms)

    def _snap_invalid_wall(self, pixels, canvas_h):
        """Last-resort repair of float-noise pinches; refuses to change the wall's area.

        Wall envelopes can be valid in pixels yet self-touch after the metre transform
        (near-coincident vertices, zero-width spikes of ~1e-9 px). Snapping the pixel
        geometry to a 1e-6 px grid removes exactly those. Any repair that changes the area
        by more than WALL_SNAP_AREA_TOLERANCE, or that is still invalid, is rejected so the
        failure stays visible instead of silently deleting wall material.
        """
        if pixels.is_empty or pixels.area <= 0:
            raise ValueError('Invalid wall host geometry')
        snapped = set_precision(pixels, WALL_SNAP_GRID_PX)
        if snapped.is_empty or abs(snapped.area - pixels.area) > WALL_SNAP_AREA_TOLERANCE * pixels.area:
            raise ValueError('Invalid wall host geometry')
        geom = transform(lambda x, y, z=None: (x * self.scale, (canvas_h-y)*self.scale), snapped)
        if not geom.is_valid or geom.is_empty:
            raise ValueError('Invalid wall host geometry')
        return geom

    def _select_opening_host(self, item_poly, walls):
        """Prefer actual coverage and a matching wall axis, never list order."""
        _, _, item_angle = self.get_centerline_and_thickness(item_poly)
        candidates = []
        for wall in walls:
            geom = wall['geom']
            overlap = geom.intersection(item_poly).area
            if overlap < .95 * item_poly.area:
                continue  # a partial jamb intersection cannot host the aperture
            _, _, angle = self.get_centerline_and_thickness(geom)
            angular = abs((angle-item_angle+90) % 180-90)
            candidates.append((overlap/item_poly.area, -angular, wall))
        return max(candidates, key=lambda v: v[:2])[2] if candidates else None

    def preprocess_walls(self, wall_elements, canvas_h, opening_elements=()):
        groups = {}
        prepared = []
        for e, map_info in wall_elements:
            for poly in self._entry_wall_polygons(e, canvas_h):
                # Display parts repeat the same original host envelope.
                if any(info == map_info and previous.equals(poly) for previous, info in prepared):
                    continue
                prepared.append((poly, map_info))

        # A supported jamb-to-jamb gap needs host material for its lintel/sill.
        # Rebuild only the explicit inferred gap, not arbitrary nearby space.
        for opening in opening_elements:
            if (_opening_requires_review(opening) or opening.get('repair_status') != 'aligned_gap'
                    or not opening.get('opening_host', {}).get('fitted_to_gap')):
                continue
            gap = Polygon(self.get_coords(opening['polygon'], canvas_h))
            if not gap.is_valid or gap.area <= 0:
                continue
            _, _, gap_angle = self.get_centerline_and_thickness(gap)
            support = opening_host_support(gap, [poly for poly, _ in prepared],
                tolerance=PIXEL_CONTACT_TOLERANCE*self.scale)
            if support['covered_host_indices']:
                continue  # Existing full envelope already carries the void.
            if not support['accepted']:
                continue
            pairs = support['pairs']
            i, j = pairs[0]
            touching = [i, j]
            parallel = []
            for index in touching:
                _, _, angle = self.get_centerline_and_thickness(prepared[index][0])
                parallel.append(abs((angle-gap_angle+90) % 180-90) <= 6)
            compatible = prepared[i][1] == prepared[j][1]
            if all(parallel) and compatible:
                combined = unary_union([gap, prepared[i][0], prepared[j][0]])
                if combined.geom_type == 'Polygon':
                    info = prepared[i][1]
                    prepared = [p for index, p in enumerate(prepared) if index not in touching]
                    prepared.append((combined, info))
                    continue
            # Perpendicular corner jambs bound an aperture too. A dedicated
            # host strip creates its lintel/sill without merging the corner
            # walls into one large network or modifying their footprints.
            prepared.append((gap, prepared[i][1]))

        for poly, map_info in prepared:
            cline, thickness, angle = self.get_centerline_and_thickness(poly)
            r_thickness = round(thickness, 3)
            r_angle = round(angle) % 180
            rad = math.radians(r_angle)
            nx, ny = -math.sin(rad), math.cos(rad)
            mid = cline.interpolate(0.5, normalized=True)
            offset = round(mid.x * nx + mid.y * ny, 3)
            group_key = (r_thickness, r_angle, offset, map_info.get('Name', 'WALL'))
            groups.setdefault(group_key, []).append((cline, poly, map_info))

        merged_walls_data = []
        for key, walls in groups.items():
            thickness, angle, offset, wall_name = key
            map_info = walls[0][2]
            
            rad = math.radians(angle)
            dx, dy = math.cos(rad), math.sin(rad)
            
            intervals = []
            for cline, poly, _ in walls:
                p1, p2 = cline.coords[0], cline.coords[1]
                t1 = p1[0]*dx + p1[1]*dy
                t2 = p2[0]*dx + p2[1]*dy
                intervals.append((min(t1, t2), max(t1, t2), poly))
                
            intervals.sort(key=lambda x: x[0])
            if not intervals: continue
            
            merged_groups = []
            curr_end = intervals[0][1]
            curr_polys = [intervals[0][2]]
            
            for i in range(1, len(intervals)):
                start, end, poly = intervals[i]
                # overlap tolerance: e.g. 5cm = 0.05m
                if start <= curr_end + 0.05:
                    curr_end = max(curr_end, end)
                    curr_polys.append(poly)
                else:
                    merged_groups.append(curr_polys)
                    curr_end = end
                    curr_polys = [poly]
            merged_groups.append(curr_polys)
            
            for polys in merged_groups:
                merged_poly = unary_union(polys)
                if isinstance(merged_poly, Polygon):
                    merged_walls_data.append({"geom": merged_poly, "thickness": thickness, "map_info": map_info})
                else:
                    for geom in merged_poly.geoms:
                        if isinstance(geom, Polygon):
                            merged_walls_data.append({"geom": geom, "thickness": thickness, "map_info": map_info})
                            
        return merged_walls_data

    def create_profile(self, model, poly):
        ext_coords = list(poly.exterior.coords)
        ext_pts = [model.create_entity("IfcCartesianPoint", Coordinates=(float(c[0]), float(c[1]))) for c in ext_coords]
        ext_curve = model.create_entity("IfcPolyline", Points=ext_pts)
        
        if len(poly.interiors) == 0:
            return model.create_entity("IfcArbitraryClosedProfileDef", ProfileType="AREA", OuterCurve=ext_curve)
        
        inner_curves = []
        for interior in poly.interiors:
            int_coords = list(interior.coords)
            int_pts = [model.create_entity("IfcCartesianPoint", Coordinates=(float(c[0]), float(c[1]))) for c in int_coords]
            inner_curves.append(model.create_entity("IfcPolyline", Points=int_pts))
        return model.create_entity("IfcArbitraryProfileDefWithVoids", ProfileType="AREA", OuterCurve=ext_curve, InnerCurves=inner_curves)

    def create_extrusion(self, model, profile, z_elevation, z_height):
        origin = model.create_entity("IfcAxis2Placement3D", Location=model.create_entity("IfcCartesianPoint", Coordinates=(0., 0., float(z_elevation))))
        return model.create_entity("IfcExtrudedAreaSolid", SweptArea=profile, Position=origin, 
                                   ExtrudedDirection=model.create_entity("IfcDirection", DirectionRatios=(0.,0.,1.)), 
                                   Depth=float(z_height))

    def apply_color(self, model, solid, label):
        lbl = str(label).upper()
        if lbl == "LIVINGROOM":
            r, g, b, t = 0.96, 0.64, 0.64, 0.6
        elif lbl == "BEDROOM":
            r, g, b, t = 0.62, 0.79, 0.98, 0.6
        elif lbl == "KITCHEN":
            r, g, b, t = 0.55, 0.90, 0.64, 0.6
        elif lbl == "BATH":
            r, g, b, t = 0.78, 0.73, 0.96, 0.6
        elif lbl == "ENTRY" or lbl == "LOBBY":
            r, g, b, t = 0.96, 0.76, 0.55, 0.6
        elif lbl == "BALCONY" or lbl == "OUTDOOR":
            r, g, b, t = 0.42, 0.89, 0.71, 0.6
        elif lbl == "WALL":
            r, g, b, t = 0.24, 0.29, 0.36, 0.0
        elif lbl == "WINDOW":
            r, g, b, t = 0.97, 0.69, 0.97, 0.5
        elif lbl == "DOOR":
            r, g, b, t = 0.70, 0.55, 0.97, 0.0
        else:
            r, g, b, t = 0.80, 0.82, 0.83, 0.6
            
        rgb = model.create_entity("IfcColourRgb", Name=lbl, Red=float(r), Green=float(g), Blue=float(b))
        rendering = model.create_entity("IfcSurfaceStyleRendering", SurfaceColour=rgb, Transparency=float(t), ReflectanceMethod="NOTDEFINED")
        style = model.create_entity("IfcSurfaceStyle", Name=lbl+"_Style", Side="BOTH", Styles=[rendering])
        assignment = model.create_entity("IfcPresentationStyleAssignment", Styles=[style])
        model.create_entity("IfcStyledItem", Item=solid, Styles=[assignment])

    def run(self, json_path, output_path):
        # IfcOpenShell owner callbacks are process-global. Serialize and restore
        # them even if export fails, including calls outside the web application.
        settings = ifcopenshell.api.owner.settings
        with _EXPORT_LOCK:
            old_user, old_app = settings.get_user, settings.get_application
            try:
                return self._run(json_path, output_path)
            finally:
                settings.get_user, settings.get_application = old_user, old_app

    def _run(self, json_path, output_path):
        with open(json_path, 'r') as f:
            data = json.load(f)
        for entry in data.get('windows', []):
            window_levels(entry, self.height)

        # 1. CANVAS HEIGHT — prefer the explicit image_height field; fall back
        #    to the maximum y across all polygons so the y-axis flip still works
        #    on legacy inputs that omit it.
        all_polygons = []
        for e in data.get('rooms', []) + data.get('walls', []) + data.get('windows', []) + data.get('doors', []):
            poly = e.get('polygon')
            if poly:
                all_polygons.extend(poly)

        if not all_polygons:
            print("No elements found in JSON.")
            return

        canvas_h = data.get('image_height')
        if canvas_h is None:
            canvas_h = max(v[1] for v in all_polygons)

        # 2. INITIALIZE IFC2X3 MODEL (Hackathon strict requirement)
        model = ifcopenshell.file(schema="IFC2X3")
        
        # IFC2X3 requires an OwnerHistory for the ifcopenshell API to function correctly
        person = model.create_entity("IfcPerson", FamilyName="User")
        org = model.create_entity("IfcOrganization", Name="Org")
        person_org = model.create_entity("IfcPersonAndOrganization", ThePerson=person, TheOrganization=org)
        app = model.create_entity("IfcApplication", ApplicationDeveloper=org, Version="1.0", ApplicationFullName="BIMApp", ApplicationIdentifier="BIMApp")
        
        ifcopenshell.api.owner.settings.get_user = lambda *args: person_org
        ifcopenshell.api.owner.settings.get_application = lambda *args: app

        project = ifcopenshell.api.run("root.create_entity", model, ifc_class="IfcProject", name="BIM Project")
        ifcopenshell.api.run("context.add_context", model, context_type="Model")
        
        # Force the LENGTHUNIT to METRE
        ifcopenshell.api.run("unit.assign_unit", model, length={"is_metric": True, "raw": "METERS"})
        
        site = ifcopenshell.api.run("root.create_entity", model, ifc_class="IfcSite", name="Site")
        building = ifcopenshell.api.run("root.create_entity", model, ifc_class="IfcBuilding", name="Building")
        storey = ifcopenshell.api.run("root.create_entity", model, ifc_class="IfcBuildingStorey", name="L0")

        ifcopenshell.api.run("aggregate.assign_object", model, products=[site], relating_object=project)
        ifcopenshell.api.run("aggregate.assign_object", model, products=[building], relating_object=site)
        ifcopenshell.api.run("aggregate.assign_object", model, products=[storey], relating_object=building)

        contexts = model.by_type("IfcGeometricRepresentationContext")
        context = next((c for c in contexts if c.ContextType == "Model"), contexts[0])

        # 3. PROCESS WALLS — generic taxonomy Wall or explicit user classification
        wall_elements = []
        for e in data.get('walls', []):
            label_raw = e.get('type', '')
            label = self.normalize_label(label_raw)
            if label not in ('wall', 'external', 'internal'):
                print(f"[WARN] Unsupported wall type '{label_raw}', skipping")
                continue
            map_info = self.mapping.get(label)
            if not map_info:
                print(f"[WARN] Mapping not found for wall type: '{label_raw}'")
                continue
            if not e.get('polygon'):
                continue
            wall_elements.append((e, map_info))

        merged_walls = self.preprocess_walls(wall_elements, canvas_h, data.get('windows', []) + data.get('doors', []))
        
        created_walls = []
        for i, wall_data in enumerate(merged_walls):
            poly = wall_data["geom"]
            map_info = wall_data["map_info"]
            
            ifc_class = map_info.get('IfcEntity', 'IfcWall')
            name_attr = map_info.get('Name', 'WALL')
            
            wall_entity = ifcopenshell.api.run("root.create_entity", model, ifc_class=ifc_class, name=f"{name_attr}_{i}")
            ifcopenshell.api.run("spatial.assign_container", model, products=[wall_entity], relating_structure=storey)
            
            # Apply PredefinedType and Psets for walls
            predef_type = map_info.get('PredefinedType')
            if predef_type:
                try: wall_entity.PredefinedType = predef_type
                except: pass
                
            psets = map_info.get('Psets', {})
            if psets:
                for pset_name, props in psets.items():
                    try:
                        pset = ifcopenshell.api.run("pset.add_pset", model, product=wall_entity, name=pset_name)
                        ifcopenshell.api.run("pset.edit_pset", model, pset=pset, properties=props)
                    except Exception as ex:
                        print(f"[WARN] Failed to add Pset {pset_name} to Wall: {ex}")
            
            profile = self.create_profile(model, poly)
            solid = self.create_extrusion(model, profile, z_elevation=0.0, z_height=self.height)
            self.apply_color(model, solid, name_attr)
            
            shape_rep = model.create_entity("IfcShapeRepresentation", ContextOfItems=context, RepresentationIdentifier="Body", RepresentationType="SweptSolid", Items=[solid])
            wall_entity.Representation = model.create_entity("IfcProductDefinitionShape", Representations=[shape_rep])
            wall_entity.ObjectPlacement = model.create_entity("IfcLocalPlacement", PlacementRelTo=storey.ObjectPlacement, RelativePlacement=model.create_entity("IfcAxis2Placement3D", Location=model.create_entity("IfcCartesianPoint", Coordinates=(0.,0.,0.))))
            
            created_walls.append({"entity": wall_entity, "geom": poly})

        # 4. PROCESS WINDOWS AND DOORS — typeless in the canonical schema
        openings = []

        for e in data.get('windows', []):
            if not e.get('polygon'):
                continue
            openings.append((e, self.mapping.get('window')))

        for e in data.get('doors', []):
            if not e.get('polygon'):
                continue
            openings.append((e, self.mapping.get('door')))

        for idx, (e, map_info) in enumerate(openings):
            if not map_info:
                continue
                
            ifc_class = map_info.get('IfcEntity')
            if _opening_requires_review(e):
                print(f"[WARN] Unresolved {ifc_class} has unresolved geometry or host support. Skipping.")
                continue
            item_poly = Polygon(self.get_coords(e['polygon'], canvas_h))
            
            best_wall = self._select_opening_host(item_poly, created_walls)

            if not best_wall:
                print(f"[WARN] Could not find a nearby wall for {ifc_class}. Skipping.")
                continue
            
            is_window = (ifc_class == "IfcWindow")
            sill, head = window_levels(e, self.height) if is_window else (0.,2.1)
            z_elev, z_height = sill, round(head-sill,12)
            
            name_attr = map_info.get('Name', 'Element')
            
            opening = ifcopenshell.api.run("root.create_entity", model, ifc_class="IfcOpeningElement", name=f"Opening_{idx}")
            opening_profile = self.create_profile(model, item_poly)
            opening_solid = self.create_extrusion(model, opening_profile, z_elev, z_height)
            
            opening_rep = model.create_entity("IfcShapeRepresentation", ContextOfItems=context, RepresentationIdentifier="Body", RepresentationType="SweptSolid", Items=[opening_solid])
            opening.Representation = model.create_entity("IfcProductDefinitionShape", Representations=[opening_rep])
            opening.ObjectPlacement = model.create_entity("IfcLocalPlacement", PlacementRelTo=best_wall["entity"].ObjectPlacement, RelativePlacement=model.create_entity("IfcAxis2Placement3D", Location=model.create_entity("IfcCartesianPoint", Coordinates=(0.,0.,0.))))
            
            ifcopenshell.api.run("feature.add_feature", model, feature=opening, element=best_wall["entity"])

            filling = ifcopenshell.api.run("root.create_entity", model, ifc_class=ifc_class, name=f"{name_attr}_{idx}")
            filling.OverallHeight = z_height
            if is_window:
                pset = ifcopenshell.api.run('pset.add_pset',model,product=filling,name='Reconstruction_WindowLevels')
                ifcopenshell.api.run('pset.edit_pset',model,pset=pset,properties={
                    'SillHeight':sill,'HeadHeight':head,'WallAboveHeight':self.height-head,
                    'SillSource':'User supplied' if 'sill_height_m' in e else 'Assumed default',
                    'HeadSource':'User supplied' if 'head_height_m' in e else 'Assumed default',
                    'StructuralLintelDesigned':False})
            ifcopenshell.api.run("spatial.assign_container", model, products=[filling], relating_structure=storey)
            
            filling_profile = self.create_profile(model, item_poly)
            filling_solid = self.create_extrusion(model, filling_profile, z_elev, z_height)
            self.apply_color(model, filling_solid, name_attr)
            
            filling_rep = model.create_entity("IfcShapeRepresentation", ContextOfItems=context, RepresentationIdentifier="Body", RepresentationType="SweptSolid", Items=[filling_solid])
            filling.Representation = model.create_entity("IfcProductDefinitionShape", Representations=[filling_rep])
            filling.ObjectPlacement = model.create_entity("IfcLocalPlacement", PlacementRelTo=opening.ObjectPlacement, RelativePlacement=model.create_entity("IfcAxis2Placement3D", Location=model.create_entity("IfcCartesianPoint", Coordinates=(0.,0.,0.))))
            
            relation = ifcopenshell.api.run("feature.add_filling", model, opening=opening, element=filling)
            if relation.OwnerHistory is None:
                relation.OwnerHistory = project.OwnerHistory

        # 5. PROCESS ROOMS — accept only the canonical room type set
        print("\n[INFO] Processing rooms from JSON...")
        allowed_rooms = {'livingroom', 'bedroom', 'kitchen', 'bath', 'entry',
                         'lobby', 'balcony', 'outdoor', 'undefined'}
        for idx, e in enumerate(data.get('rooms', [])):
            label_raw = e.get('type', '')
            label = self.normalize_label(label_raw)
            if label not in allowed_rooms:
                print(f"[WARN] Unsupported room type '{label_raw}', skipping")
                continue
            map_info = self.mapping.get(label)

            if not map_info:
                print(f"[WARN] Mapping not found for room: '{label_raw}'")
                continue

            ifc_class = map_info.get('IfcEntity', 'IfcSpace')
            name_attr = map_info.get('Name', label_raw)
            print(f"[INFO] Processing room: {label_raw} | IFC class: {ifc_class} | Name: {name_attr}")

            if not e.get('polygon'):
                continue
            poly = Polygon(self.get_coords(e['polygon'], canvas_h))
            element = ifcopenshell.api.run("root.create_entity", model, ifc_class=ifc_class, name=name_attr)
            
            if element.is_a("IfcSpace"):
                element.InteriorOrExteriorSpace = (
                    "EXTERNAL" if label in {"balcony", "outdoor"} else "INTERNAL"
                )
            predef_type = map_info.get('PredefinedType')
            if predef_type:
                try: element.PredefinedType = predef_type
                except: pass
                    
            obj_type = map_info.get('ObjectType')
            if obj_type:
                try: element.ObjectType = obj_type
                except: pass
                
            psets = map_info.get('Psets', {})
            if psets:
                for pset_name, props in psets.items():
                    try:
                        pset = ifcopenshell.api.run("pset.add_pset", model, product=element, name=pset_name)
                        ifcopenshell.api.run("pset.edit_pset", model, pset=pset, properties=props)
                    except Exception as ex:
                        print(f"[WARN] Failed to add Pset {pset_name}: {ex}")
            
            if ifc_class == "IfcSpace":
                ifcopenshell.api.run("aggregate.assign_object", model, products=[element], relating_object=storey)
            else:
                ifcopenshell.api.run("spatial.assign_container", model, products=[element], relating_structure=storey)
            
            profile = self.create_profile(model, poly)
            solid = self.create_extrusion(model, profile, z_elevation=0.0, z_height=self.height)
            self.apply_color(model, solid, name_attr)
            
            shape_rep = model.create_entity("IfcShapeRepresentation", ContextOfItems=context, RepresentationIdentifier="Body", RepresentationType="SweptSolid", Items=[solid])
            element.Representation = model.create_entity("IfcProductDefinitionShape", Representations=[shape_rep])
            element.ObjectPlacement = model.create_entity("IfcLocalPlacement", PlacementRelTo=storey.ObjectPlacement, RelativePlacement=model.create_entity("IfcAxis2Placement3D", Location=model.create_entity("IfcCartesianPoint", Coordinates=(0.,0.,0.))))

        # Some filling API versions omit the mandatory IFC2X3 OwnerHistory.
        for relation in model.by_type("IfcRelFillsElement"):
            if relation.OwnerHistory is None:
                relation.OwnerHistory = project.OwnerHistory
        model.write(output_path)
        print(f"File successfully generated at: {output_path}")

if __name__ == "__main__":
    import argparse
    import os

    parser = argparse.ArgumentParser(
        description="Convert a canonical floorplan JSON into an IFC2X3 file.",
    )
    parser.add_argument("input_json", help="Path to the floorplan JSON file")
    parser.add_argument(
        "output_ifc",
        nargs="?",
        default=None,
        help="Output IFC path (defaults to <input_json basename>.ifc next to the input)",
    )
    parser.add_argument("--scale", type=float, default=0.01,
                        help="Pixel-to-metre scale (default: 0.01)")
    parser.add_argument("--wall-height", type=float, default=3.0,
                        help="Default wall height in metres (default: 3.0)")
    args = parser.parse_args()

    if args.output_ifc is None:
        base, _ = os.path.splitext(args.input_json)
        args.output_ifc = base + ".ifc"

    pipeline = BIMPipeline(scale=args.scale, default_wall_height=args.wall_height)
    pipeline.run(args.input_json, args.output_ifc)
