"""USD point sampling and world bounds."""
from __future__ import annotations

import math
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
        if kind == 'Cube':
            half = np.repeat(attr(body, 'size', 2.0, _masked=masked) / 2.0, 3)
        elif kind in ('Sphere', 'Capsule', 'Cylinder', 'Cone'):
            default_r = 0.5 if kind == 'Capsule' else 1.0
            default_h = 1.0 if kind == 'Capsule' else 2.0
            r = attr(body, 'radius', default_r, _masked=masked)
            half = np.repeat(r, 3)
            if kind != 'Sphere':
                ax_char = _read_axis_token(body, masked)
                half['XYZ'.index(ax_char)] = (
                    attr(body, 'height', default_h, _masked=masked) / 2.0 + (r if kind == 'Capsule' else 0.0)
                )
        else:
            return None
        low, high = -half, half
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
                r = float(np.max(pts[1] - pts[0]) / 2.0)
            else:
                r = 1.0
        lin = xf[:3, :3]
        center = unit * xf[:3, 3]
        half = unit * r * np.linalg.norm(lin, axis=1)
        det_abs = abs(float(np.linalg.det(lin)))
        r_eq = float(unit * r * (det_abs ** (1.0 / 3.0)))
        meta['primitive_kind'] = 'Sphere'
        meta['primitive_radius_m'] = r_eq
        meta['primitive_volume_m3'] = float((4.0 / 3.0) * math.pi * ((unit * r) ** 3) * det_abs)
        meta['primitive_base_radius_m'] = float(unit * r)
        meta['primitive_lin'] = tuple(float(v) for v in lin.ravel())
        return center - half, center + half, meta
    if kind in ('Cylinder', 'Capsule', 'Cone'):
        default_r = 0.5 if kind == 'Capsule' else 1.0
        default_h = 1.0 if kind == 'Capsule' else 2.0
        r = attr(body, 'radius', default_r, _masked=masked)
        h = attr(body, 'height', default_h, _masked=masked)
        ax_char = _read_axis_token(body, masked)
        ax_idx = 'XYZ'.index(ax_char)
        lin = xf[:3, :3]
        col_norms = np.linalg.norm(lin, axis=0)
        radial_idx = [i for i in range(3) if i != ax_idx]
        r0 = float(unit * r * col_norms[radial_idx[0]])
        r1 = float(unit * r * col_norms[radial_idx[1]])
        h_cyl = float(unit * h * col_norms[ax_idx])
        h_tot = float(unit * (h + (2.0 * r if kind == 'Capsule' else 0.0)) * col_norms[ax_idx])
        det_abs = abs(float(np.linalg.det(lin)))
        if kind == 'Cylinder':
            local_vol = math.pi * (r ** 2) * h
        elif kind == 'Cone':
            local_vol = (math.pi / 3.0) * (r ** 2) * h
        else:
            local_vol = math.pi * (r ** 2) * h + (4.0 / 3.0) * math.pi * (r ** 3)
        meta['primitive_kind'] = kind
        meta['primitive_axis'] = ax_char
        meta['primitive_radius_m'] = float(math.sqrt(r0 * r1))
        meta['primitive_height_m'] = h_tot
        meta['primitive_volume_m3'] = float(local_vol * (unit ** 3) * det_abs)
        meta['primitive_base_radius_m'] = float(unit * r)
        meta['primitive_base_height_m'] = float(unit * h)
        meta['primitive_lin'] = tuple(float(v) for v in lin.ravel())
        meta['primitive_axis_vec'] = tuple(float(v) for v in lin[:, ax_idx])
        meta['primitive_rad_vecs'] = (
            tuple(float(v) for v in lin[:, radial_idx[0]]),
            tuple(float(v) for v in lin[:, radial_idx[1]]),
        )
        # Exact transformed world AABB via analytic support function (rotation-, shear-, and scale-exact).
        center = unit * xf[:3, 3]
        a_par = lin[:, ax_idx]
        a_perp = np.hypot(lin[:, radial_idx[0]], lin[:, radial_idx[1]])
        if kind == 'Cylinder':
            half = unit * (0.5 * h * np.abs(a_par) + r * a_perp)
            return center - half, center + half, meta
        if kind == 'Capsule':
            half = unit * (0.5 * h * np.abs(a_par) + r * np.linalg.norm(lin, axis=1))
            return center - half, center + half, meta
        # Cone: base disk centered at -h/2*u, apex at +h/2*u.
        apex = center + unit * 0.5 * h * a_par
        base_c = center - unit * 0.5 * h * a_par
        lo = np.minimum(apex, base_c - unit * r * a_perp)
        hi = np.maximum(apex, base_c + unit * r * a_perp)
        return lo, hi, meta
    pts = _points(kind, body, _clean=True, _masked=masked)
    if pts is None or not len(pts):
        return None, None, meta
    world = unit * (pts @ xf[:3, :3].T + xf[:3, 3])
    return world.min(axis=0), world.max(axis=0), meta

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
