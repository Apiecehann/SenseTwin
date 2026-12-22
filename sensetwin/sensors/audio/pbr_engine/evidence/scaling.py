"""Spawn scale and primitive scaling for authored bodies."""
from __future__ import annotations
from .numbers import scaled

import math

import numpy as np

from ..core.numeric import numeric
from .usd.usda_bounds import measure


def _apply_spawn_geometry(info, spawn, source):
    dims = spawn.get('size') or info.get('dims_m')
    radius = spawn.get('radius')
    height = spawn.get('height')
    if radius and not source:
        diameter = scaled(radius, 2.)
        dims = (diameter, diameter, height or diameter)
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
            lo, hi, dims = numeric(
                608, scale, part['bounds_m'], 9).reshape(3, 3)
            parts.append(dict(part, bounds_m=(tuple(lo), tuple(hi)),
                              dims_m=tuple(dims)))
        info['bound_parts'] = tuple(parts)
    if 'rail_bounds_m' in info:
        info['rail_bounds_m'] = tuple(
            tuple(map(tuple, numeric(608, scale, box, 9)[:6].reshape(2, 3)))
            for box in info['rail_bounds_m']
        )
    for prop in ('floor_dims_m', 'shaft_dims_m', 'runner_dims_m',
                 'panel_dims_m', 'track_dims_m', 'spring_dims_m',
                 'beam_dims_m', 'journal_dims_m'):
        if prop in info:
            info[prop] = tuple(map(float, numeric(609, scale, info[prop], 3)))
    if 'primitive_radius_m' in info and len(scale) == 3:
        _scale_primitive_fields(info, scale, shape)


def _scale_primitive_fields(info, scale, shape):
    kind = info.get('primitive_kind')
    sphere = {'primitive_lin', 'primitive_base_radius_m'} <= info.keys()
    axial = {'primitive_axis_vec', 'primitive_rad_vecs'} <= info.keys()
    if kind == 'Sphere' and sphere:
        return _rescale(info, scale, kind)
    if kind in ('Cylinder', 'Capsule', 'Cone') and axial:
        return _rescale(info, scale, kind)
    _simple_scale(info, scale, shape)


def _rescale(info, scale, kind):
    xf = np.eye(4)
    fallback = 'primitive_lin' not in info
    if fallback:
        axis = 2
        xf[:3, :3] = np.column_stack((*info['primitive_rad_vecs'],
                                      info['primitive_axis_vec']))
    else:
        axis = 'XYZ'.index(info.get('primitive_axis', 'Z'))
        xf[:3, :3] = np.reshape(info['primitive_lin'], (3, 3))
    data = measure(kind, axis, info['primitive_base_radius_m'],
                   info.get('primitive_base_height_m', 0.), xf,
                   scale=scale, fallback=fallback)
    info['primitive_radius_m'] = float(data[6])
    info['primitive_volume_m3'] = float(data[8])
    if kind != 'Sphere':
        info['primitive_height_m'] = float(data[7])


def _simple_scale(info, scale, shape):
    ax = info.get('primitive_axis', 'Z')
    axis = 'XYZ'.index(ax) if ax in 'XYZ' else 2
    sphere = shape == 'solid_sphere'
    height = info.get('primitive_height_m', 0.)
    data = [*scale, info['primitive_radius_m'], height]
    radius, height = numeric(632, [axis, sphere], data, 2)
    info['primitive_radius_m'] = float(radius)
    if not sphere and 'primitive_height_m' in info:
        info['primitive_height_m'] = float(height)


def _apply_scaled_dims(info, dims, scale, shape, source, spawn):
    if dims and len(dims) == len(scale) == 3:
        scaled = tuple(map(float, numeric(609, scale, dims, 3)))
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


