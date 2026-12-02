"""Convert polygons with holes to solid pieces for the editor/IFC interface."""
from shapely.geometry import LineString, Polygon, shape
from shapely.ops import split


def solid_parts(geometry):
    """Yield polygons whose union is the input, without filling any holes."""
    pending = [shape(geometry)]
    while pending:
        polygon = pending.pop()
        if polygon.is_empty:
            continue
        if polygon.geom_type == "MultiPolygon":
            pending.extend(polygon.geoms)
            continue
        if not polygon.interiors:
            yield polygon
            continue
        # Cut through the interior of a hole, opening it onto each piece's
        # exterior. Unlike bounding boxes, this preserves the exact wall area.
        y = Polygon(polygon.interiors[0]).representative_point().y
        x0, _, x1, _ = polygon.bounds
        pieces = list(split(polygon, LineString([(x0 - 1, y), (x1 + 1, y)])).geoms)
        if len(pieces) < 2:
            raise ValueError("Could not split polygon without filling its holes")
        pending.extend(pieces)
