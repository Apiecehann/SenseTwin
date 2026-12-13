"""Spawn scale and primitive scaling for authored bodies."""
from __future__ import annotations

import math

import numpy as np


def _apply_spawn_geometry(info, spawn, source):
    dims = spawn.get('size') or info.get('dims_m')
    radius = spawn.get('radius')
    height = spawn.get('height')
    if radius and not source:
        dims = (2.0 * radius, 2.0 * radius, height or 2.0 * radius)
    shape = info.get('shape')
    if not shape:
        shape = _infer_spawn_shape(info, radius, height, source)
    scale = spawn.get('scale') or (1.0, 1.0, 1.0)
    return dims, shape, scale


def _infer_spawn_shape(info, radius, height, source):
    if radius and not source:
        return 'solid_cylinder' if height else 'solid_sphere'
    primitive_shapes = {
        ('Sphere',): 'solid_sphere',
        ('Cylinder',): 'solid_cylinder',
    }
    primitives = tuple(info.get('primitives', ()))
    return primitive_shapes.get(primitives, 'solid_block')


def _apply_scaled_parts(info, scale, shape):
    if 'bound_parts' in info:
        parts = []
        for part in info['bound_parts']:
            ends = np.asarray(part['bounds_m'])*scale
            lo, hi = ends.min(axis=0), ends.max(axis=0)
            parts.append(dict(part, bounds_m=(tuple(lo), tuple(hi)),
                              dims_m=tuple(hi-lo)))
        info['bound_parts'] = tuple(parts)
    if 'rail_bounds_m' in info:
        info['rail_bounds_m'] = tuple(
            tuple(zip(*(sorted((a * s, b * s))
                        for a, b, s in zip(lo, hi, scale))))
            for lo, hi in info['rail_bounds_m']
        )
    for prop in ('floor_dims_m', 'shaft_dims_m', 'runner_dims_m',
                 'panel_dims_m', 'track_dims_m', 'spring_dims_m',
                 'beam_dims_m', 'journal_dims_m'):
        if prop in info:
            info[prop] = tuple(v * abs(s)
                               for v, s in zip(info[prop], scale))
    if 'primitive_radius_m' in info and len(scale) == 3:
        _scale_primitive_fields(info, scale, shape)


def _scale_primitive_fields(info, scale, shape):
    s_vec = np.array([abs(float(s)) for s in scale], dtype=np.float64)
    pkind = info.get('primitive_kind')
    if (pkind == 'Sphere' and 'primitive_lin' in info
            and 'primitive_base_radius_m' in info):
        lin_s = (np.diag(s_vec)
                 @ np.asarray(info['primitive_lin'],
                              dtype=np.float64).reshape(3, 3))
        svals = np.linalg.svd(lin_s, compute_uv=False)
        r_eq = (float(info['primitive_base_radius_m'])
                * (float(svals[0] * svals[1] * svals[2]) ** (1.0 / 3.0)))
        info['primitive_radius_m'] = r_eq
        info['primitive_volume_m3'] = float(
            (4.0 / 3.0) * math.pi * (r_eq ** 3))
        return
    if (pkind in ('Cylinder', 'Capsule', 'Cone')
            and 'primitive_axis_vec' in info
            and 'primitive_rad_vecs' in info):
        _scale_axial_primitive(info, scale, s_vec, pkind)
        return
    if shape == 'solid_sphere':
        s_eq = float(s_vec[0] * s_vec[1] * s_vec[2]) ** (1.0 / 3.0)
        info['primitive_radius_m'] = float(info['primitive_radius_m']) * s_eq
    else:
        ax = info.get('primitive_axis', 'Z')
        ax_i = 'XYZ'.index(ax) if ax in 'XYZ' else 2
        rad_axes = [i for i in range(3) if i != ax_i]
        info['primitive_radius_m'] = (float(info['primitive_radius_m'])
                                      * min(float(s_vec[i])
                                            for i in rad_axes))
        if 'primitive_height_m' in info:
            info['primitive_height_m'] = (float(info['primitive_height_m'])
                                          * float(s_vec[ax_i]))


def _scale_axial_primitive(info, scale, s_vec, pkind):
    r_base = float(info['primitive_base_radius_m'])
    h_base = float(info['primitive_base_height_m'])
    ax_norm = float(np.linalg.norm(
        s_vec * np.asarray(info['primitive_axis_vec'], dtype=np.float64)))
    r0 = r_base * float(np.linalg.norm(
        s_vec * np.asarray(info['primitive_rad_vecs'][0], dtype=np.float64)))
    r1 = r_base * float(np.linalg.norm(
        s_vec * np.asarray(info['primitive_rad_vecs'][1], dtype=np.float64)))
    h_cyl = h_base * ax_norm
    info['primitive_radius_m'] = float(math.sqrt(r0 * r1))
    info['primitive_height_m'] = float(
        (h_base + (2.0 * r_base if pkind == 'Capsule' else 0.0)) * ax_norm)
    if 'primitive_lin' in info:
        lin_s = (np.diag(s_vec)
                 @ np.asarray(info['primitive_lin'],
                              dtype=np.float64).reshape(3, 3))
        det_abs = abs(float(np.linalg.det(lin_s)))
        if pkind == 'Cylinder':
            local_vol = math.pi * (r_base ** 2) * h_base
        elif pkind == 'Cone':
            local_vol = (math.pi / 3.0) * (r_base ** 2) * h_base
        else:
            local_vol = (math.pi * (r_base ** 2) * h_base
                         + (4.0 / 3.0) * math.pi * (r_base ** 3))
        info['primitive_volume_m3'] = float(local_vol * det_abs)
    elif pkind == 'Cylinder':
        info['primitive_volume_m3'] = float(math.pi * r0 * r1 * h_cyl)
    elif pkind == 'Cone':
        info['primitive_volume_m3'] = float(
            (math.pi / 3.0) * r0 * r1 * h_cyl)
    else:
        info['primitive_volume_m3'] = float(
            math.pi * r0 * r1 * h_cyl
            + (4.0 / 3.0) * math.pi * ((r0 * r1) ** 1.5))


def _apply_scaled_dims(info, dims, scale, shape, source, spawn):
    if dims and len(dims) == len(scale) == 3:
        scaled = tuple(float(v) * abs(float(s))
                       for v, s in zip(dims, scale))
        if all(math.isfinite(x) and x > 0 for x in scaled):
            info.update(dims_m=scaled, shape=shape)
            if not source or spawn.get('size'):
                info['basis'] = 'config'
        else:
            info.pop('dims_m', None)
            if (all(math.isfinite(x) and x >= 0 for x in scaled)
                    and sum(x > 0 for x in scaled) == 2):
                info['planar_dims_m'] = scaled
    elif 'dims_m' in info and 'shape' not in info:
        info.pop('dims_m', None)


