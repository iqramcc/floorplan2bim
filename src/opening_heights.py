"""Explicit elevation assumptions; these are not inferred from a plan image."""
import math


def window_levels(entry, wall_height=3.0):
    sill = entry.get('sill_height_m', .9)
    head = entry.get('head_height_m', 2.1)
    values = (sill, head, wall_height)
    if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in values):
        raise ValueError('Window sill, head and wall height must be finite metres')
    if not 0 <= sill < head <= wall_height:
        raise ValueError('Window levels require 0 <= sill < head <= wall height')
    return float(sill), float(head)
