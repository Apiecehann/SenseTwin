"""Authored asset inventory and scene body resolution."""
from __future__ import annotations

import json
import math
import numpy as np
from ..material.si.catalog import resolve_si_material
from .usd.usda_bounds import component_geometry
from .usd.usda_read import read_asset
from functools import lru_cache
from pathlib import Path

from .materials import material_name
from .numbers import _is_finite_number


def _local_asset(source, directory, asset_root):
    name = str(source).replace('\\', '/')
    candidates = [directory / Path(name)]
    if asset_root:
        root = Path(asset_root)
        for marker in ('/assets/', '/temp/'):
            if marker in name:
                suffix = name.split(marker, 1)[1]
                candidates.extend((root / marker.strip('/') / suffix, root / suffix))
    return next((p for p in candidates if p.is_file()), None)


def _asset_key(name):
    path = str(name).replace('\\', '/')
    for marker in ('/assets/', '/temp/'):
        if marker in path:
            return marker + path.split(marker, 1)[1]
    return path


@lru_cache(maxsize=4)
def _asset_inventory(path, mtime, size):
    assets = json.loads(path.read_bytes())['usd_assets']
    return {_asset_key(name): record for name, record in assets.items()}


def archived_assets(path):
    if not path:
        return {}
    path = Path(path)
    stat = path.stat()
    return _asset_inventory(path.resolve(), stat.st_mtime_ns, stat.st_size)


def _modal_dims_for_shape(body, shape, dims):
    """Convert Cartesian SI bounds to the body's modal coordinate convention."""
    if shape == 'fixed_wall':
        return (dims[0], dims[2], dims[1]), None
    if shape == 'solid_sphere':
        r = body.get('primitive_radius_m')
        rad = float(r) if (_is_finite_number(r) and r > 0) else min(dims) / 2.0
        return (rad, rad, rad), rad
    if shape == 'solid_cylinder':
        if (_is_finite_number(body.get('primitive_radius_m'))
                and body['primitive_radius_m'] > 0
                and _is_finite_number(body.get('primitive_height_m'))
                and body['primitive_height_m'] > 0):
            rad = float(body['primitive_radius_m'])
            h = float(body['primitive_height_m'])
            return (rad, h, rad), rad
        dx, dy, dz = dims
        d_xy, d_yz, d_xz = abs(dx - dy), abs(dy - dz), abs(dx - dz)
        if d_xy <= d_yz and d_xy <= d_xz:
            rad, h = min(dx, dy) / 2.0, dz
        elif d_yz <= d_xz:
            rad, h = min(dy, dz) / 2.0, dx
        else:
            rad, h = min(dx, dz) / 2.0, dy
        return (rad, h, rad), rad
    return dims, None


def scene_bodies(scene, directory, asset_root=None, assets=None):
    """Body envelope axes are Cartesian SI extents, including spawn scale."""
    bodies = {}
    for key, cfg in scene.items():
        if key in {'robot', 'light', 'camera_scene'} or not isinstance(cfg, dict):
            continue
        spawn = cfg.get('spawn')
        if not isinstance(spawn, dict):
            continue
        info = _resolve_body_asset(spawn, directory, asset_root, assets)
        source = spawn.get('usd_path')
        if source:
            info['asset'] = str(source)
            info.setdefault('basis', 'missing_asset')
        mass = spawn.get('mass_props') or {}
        rigid = spawn.get('rigid_props') or {}
        dims, shape, scale = _apply_spawn_geometry(info, spawn, source)
        _apply_scaled_parts(info, scale, shape)
        _apply_scaled_dims(info, dims, scale, shape, source, spawn)
        _apply_rigid_fields(info, mass, rigid)
        _apply_inertia_dims(info)
        _apply_material_names(info, spawn, cfg)
        if info:
            _apply_frame_fields(info, cfg, key)
            bodies[key] = info
    return bodies


def _resolve_body_asset(spawn, directory, asset_root, assets):
    source = spawn.get('usd_path')
    asset = _local_asset(source, directory, asset_root) if source else None
    info = dict(read_asset(asset)) if asset else {}
    archived = (assets or {}).get(_asset_key(source), {})
    _merge_archived_asset(info, asset, archived)
    return info


def _merge_archived_asset(info, asset, archived):
    if not (archived and (not asset or info.get('basis')
                          in ('binary_usd', 'unreadable_usd'))):
        return
    unit = archived.get('meters_per_unit', 1.0)
    kg = archived.get('kilograms_per_unit', 1.0)
    arch_info = {k: archived[k] for k in
                 ('dims_m', 'mass_kg', 'materials', 'density_kg_m3',
                  'bound_parts') if k in archived}
    arch_info['basis'] = ('archived_usda'
                          if archived.get('format') == 'usda' else 'binary_usd')
    if 'kinematic_enabled' in archived:
        arch_info['kinematic'] = archived['kinematic_enabled']
    if 'diagonal_inertia' in archived:
        arch_info['inertia_kg_m2'] = tuple(
            x * kg * (unit ** 2) for x in archived['diagonal_inertia'])
    for part in archived.get('shapes', ()):
        pdims = part.get('dims_m')
        if pdims:
            for prop, value in component_geometry(part['name'], pdims).items():
                arch_info.setdefault(prop, value)
        if (pdims and part['name'].lower() in {'floor', 'base', 'bottom'}
                and 0 < pdims[2] < min(pdims[:2])):
            arch_info.setdefault('floor_dims_m', tuple(pdims))
    arch_info['primitives'] = tuple(
        p['type'] for p in archived.get('shapes', ()))
    for k, v in arch_info.items():
        info.setdefault(k, v)
    if (info.get('basis') in ('binary_usd', 'unreadable_usd')
            and arch_info.get('dims_m')):
        info['basis'] = arch_info['basis']


def _apply_spawn_geometry(info, spawn, source):
    dims = spawn.get('size') or info.get('dims_m')
    radius = spawn.get('radius')
    height = spawn.get('height')
    primitives = info.get('primitives', ())
    shape = 'solid_block'
    if radius and not source:
        dims = (2.0 * radius, 2.0 * radius, height or 2.0 * radius)
        shape = 'solid_cylinder' if height else 'solid_sphere'
    elif primitives == ('Sphere',):
        shape = 'solid_sphere'
    elif primitives == ('Cylinder',):
        shape = 'solid_cylinder'
    scale = spawn.get('scale') or (1.0, 1.0, 1.0)
    return dims, shape, scale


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
            info.pop('shape', None)
            if (all(math.isfinite(x) and x >= 0 for x in scaled)
                    and sum(x > 0 for x in scaled) == 2):
                info['planar_dims_m'] = scaled
    elif 'dims_m' in info and 'shape' not in info:
        info.pop('dims_m', None)


def _apply_rigid_fields(info, mass, rigid):
    for field, value in (('mass_kg', mass.get('mass')),
                         ('density_kg_m3', mass.get('density')),
                         ('kinematic', rigid.get('kinematic_enabled'))):
        if value is not None:
            info[field] = value
    if ('rigid_body_enabled' in rigid
            and rigid['rigid_body_enabled'] is not None):
        info['static'] = not bool(rigid['rigid_body_enabled'])


def _apply_inertia_dims(info):
    if 'dims_m' in info or not info.get('mass_kg') \
            or not info.get('inertia_kg_m2'):
        return
    inertia = info['inertia_kg_m2']
    squares = [6.0 * (sum(inertia) - 2.0 * v) / info['mass_kg']
               for v in inertia]
    if all(math.isfinite(v) and v > 0 for v in squares):
        info.update(dims_m=tuple(math.sqrt(v) for v in squares),
                    shape='solid_block',
                    basis='inertia_equivalent_box')


def _apply_material_names(info, spawn, cfg):
    names = info.get('materials', ())
    ordered_inferred = []
    for mat_raw in names:
        m_res = material_name(mat_raw)
        if m_res and m_res not in ordered_inferred:
            ordered_inferred.append(m_res)
    explicit = None
    for raw_src in (spawn.get('material'), cfg.get('material'),
                    spawn.get('semantic_tags'),
                    spawn.get('visual_material_path')):
        if raw_src:
            cand = material_name(raw_src)
            if cand:
                explicit = cand
                break
    if explicit or len(ordered_inferred) == 1:
        info['material'] = explicit or ordered_inferred[0]
    elif len(ordered_inferred) > 1:
        info['panel_materials'] = tuple(ordered_inferred)


def _apply_frame_fields(info, cfg, key):
    init_state = cfg.get('init_state') or {}
    position = init_state.get('pos')
    if position is not None and len(position) == 3:
        info['center_m'] = tuple(map(float, position))
    rot = init_state.get('rot')
    if (rot is not None and len(rot) == 4
            and all(_is_finite_number(q) for q in rot)):
        info['rot_wxyz'] = tuple(map(float, rot))
    info.setdefault('basis', 'config_without_bounds')
    raw_prim_path = str(cfg.get('prim_path') or key)
    info['prim_path'] = raw_prim_path
    info['prim'] = raw_prim_path.split('/')[-1]


def _infer_solid_mass_kg(body, dims, shape, mat_hint, fallback_mat):
    """Infer mass from density * primitive volume without using liquid density."""
    if _is_finite_number(body.get('density_kg_m3')) and body['density_kg_m3'] > 0:
        density = float(body['density_kg_m3'])
    else:
        chosen = None
        for cand in (body.get('material'), mat_hint, fallback_mat):
            if cand:
                try:
                    prior = resolve_si_material(cand)
                    if not prior.is_liquid:
                        chosen = prior
                        break
                except KeyError:
                    continue
        if chosen is None:
            chosen = resolve_si_material('steel')
        density = chosen.density_kg_m3
    if _is_finite_number(body.get('primitive_volume_m3')) \
            and body['primitive_volume_m3'] > 0:
        return density * float(body['primitive_volume_m3'])
    fraction = {'solid_sphere': math.pi / 6.0,
                'solid_cylinder': math.pi / 4.0}.get(shape, 1.0)
    return density * math.prod(dims) * fraction
