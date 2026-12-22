"""USD point sampling and world bounds."""
from __future__ import annotations
from ..numbers import scaled

from ...core.numeric import numeric
import numpy as np

from .usda_blocks import _find_bracket_span
from .usda_text import _mask_usda, attr, numbers
from .usda_xform import _read_axis_token


def _points(kind, body, _clean=False, _masked=None):
    masked = _masked if _masked is not None else _mask_usda(body)
    for key in ('points', 'extent'):
        span = _find_bracket_span(masked, key)
        if span is not None:
            raw_arr = masked[span[0]:span[1]]
            if raw_arr.strip():
                pts = numbers(raw_arr).reshape(-1, 3)
                if key == 'points':
                    return pts
                low, high = pts[0], pts[1]
                break
    else:
        if kind != 'Cube':
            return None
        size = attr(body, 'size', 2., _masked=masked)
        low, high = (scaled(size, -.5),)*3, (scaled(size, .5),)*3
    return np.array(np.meshgrid(*zip(low, high))).reshape(3, -1).T

def _primitive_world_bounds(kind, body, xf, unit, _clean=False, _masked=None):
    """Compute exact world-space (lo, hi) bounds and analytic primitive metadata."""
    masked = _masked if _masked is not None else _mask_usda(body)
    meta = {}
    if kind == 'Sphere':
        r = attr(body, 'radius', None, _masked=masked)
        if r is None:
            span = _find_bracket_span(masked, 'extent')
            if span is not None and masked[span[0]:span[1]].strip():
                pts = numbers(masked[span[0]:span[1]]).reshape(-1, 3)
                r = scaled(max(numeric(622, [0], pts[:2], 9)[6:]), .5)
            else:
                r = 1.0
        return _analytic(kind, xf, unit, r, 0., 'Z')
    if kind in ('Cylinder', 'Capsule', 'Cone'):
        r = attr(body, 'radius', .5 if kind == 'Capsule' else 1.,
                 _masked=masked)
        h = attr(body, 'height', 1. if kind == 'Capsule' else 2.,
                 _masked=masked)
        return _analytic(kind, xf, unit, r, h, _read_axis_token(body, masked))
    pts = _points(kind, body, _clean=True, _masked=masked)
    if pts is None or not len(pts):
        return None, None, meta
    bounds = numeric(606, np.r_[unit, xf.ravel()], pts, 6)
    return bounds[:3], bounds[3:], meta


def measure(kind, axis, radius, height, xf, unit=1., scale=(1., 1., 1.),
            fallback=False):
    code = ('Sphere', 'Cylinder', 'Capsule', 'Cone').index(kind)
    params = [code, axis, radius, height, unit, *scale, fallback]
    return numeric(607, params, xf, 11)


def _analytic(kind, xf, unit, r, h, ax_char):
    axis = 'XYZ'.index(ax_char)
    data = measure(kind, axis, r, h, xf, unit)
    lin = xf[:3, :3]
    meta = dict(primitive_kind=kind, primitive_lin=tuple(lin.ravel()),
                primitive_radius_m=float(data[6]),
                primitive_volume_m3=float(data[8]),
                primitive_base_radius_m=float(data[9]))
    if kind != 'Sphere':
        radial = tuple(tuple(lin[:, i]) for i in range(3) if i != axis)
        meta.update(primitive_axis=ax_char,
                    primitive_height_m=float(data[7]),
                    primitive_base_height_m=float(data[10]),
                    primitive_axis_vec=tuple(lin[:, axis]),
                    primitive_rad_vecs=radial)
    return data[:3], data[3:6], meta


def component_geometry(name, dims):
    """Identify functional submeshes independently of their enclosing asset path."""
    name = name.casefold()
    if min(dims) <= 0:
        return {}
    if 'hinge_pin' in name or 'hinge_axle' in name:
        return {'journal_dims_m': tuple(dims)}
    if 'clear_rear_panel' in name or 'transparent_side_opening_door' in name:
        return {'panel_dims_m': tuple(dims)}
    if 'compression_spring' in name or 'leaf_spring' in name:
        return {'spring_dims_m': tuple(dims)}
    if any(token in name for token in ('ruler_blade', 'ruler_strip', 'cantilever_beam')):
        return {'beam_dims_m': tuple(dims)}
    if 'stationary_rail' in name:
        return {'runner_dims_m': tuple(dims)}
    if 'shaft' in name and max(dims) > 3 * min(dims):
        return {'shaft_dims_m': tuple(dims)}
    if 'slide_edge' in name and dims[2] > min(dims[:2]):
        return {'track_dims_m': tuple(dims)}
    return {}
