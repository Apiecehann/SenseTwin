"""Body projection helpers for authored scene geometry."""
from __future__ import annotations
from .numbers import radius_from_dims

from .assets import _infer_solid_mass_kg, _modal_dims_for_shape
from .numbers import _is_finite_number
from .warnings import audit_declared_shape, declare_shape


def _project_body_pair(obs, a, b, hints, solid):
    audit_messages: list[str | None] = []
    for prefix, body in [('primary', a), ('secondary', b)]:
        first = prefix == 'primary'
        dims = body.get('dims_m')
        if first and obs.slide_submode == 'spatula':
            blade = next((p for p in body.get('bound_parts', ())
                          if p['name'].casefold() == 'blade'
                          and p.get('dims_m')), None)
            plate_dims = blade['dims_m'] if blade else body.get('blade_dims_m')
            if plate_dims:
                dims = tuple(sorted(plate_dims, reverse=True))
        basis = body.get('basis', 'no_body_evidence')
        if not getattr(obs, prefix + '_geometry_basis'):
            setattr(obs, prefix + '_geometry_basis', basis)
        if dims:
            _apply_body_dims(obs, prefix, dims, first)
        shape, shape_source = declare_shape(body, prefix, assume='solid_block')
        setattr(obs, prefix + '_shape_source', shape_source)
        audit_messages.append(audit_declared_shape(obs, prefix, shape))
        _apply_body_mass(obs, prefix, body, dims, shape, hints, first)
        _apply_body_fixed(obs, prefix, body)
        if solid or obs.mechanism_kind == 'joint_lugre_and_seal':
            _apply_body_material(obs, prefix, body, dims, shape, hints, first)
    return audit_messages


def _apply_body_dims(obs, prefix, dims, first):
    setattr(obs, 'specimen_dims_m' if first else 'support_dims_m', dims)
    setattr(obs, 'char_length_m' if first else 'target_char_length_m',
            max(dims))
    if not first:
        obs.support_length_m = max(dims[:2])


def _apply_body_mass(obs, prefix, body, dims, shape, hints, first):
    if body.get('mass_kg'):
        setattr(obs, 'mass_kg' if first else 'target_mass_kg',
                body['mass_kg'])
        return
    if not dims:
        return
    if not (body.get('basis') == 'config'
            or (_is_finite_number(body.get('density_kg_m3'))
                and body['density_kg_m3'] > 0
                and body.get('primitives') in
                (('Cube',), ('Sphere',), ('Cylinder',)))):
        return
    mat_hint = hints.get('source' if first else 'receiver')
    fallback_mat = getattr(obs, prefix + '_material')
    setattr(obs, 'mass_kg' if first else 'target_mass_kg',
            _infer_solid_mass_kg(body, dims, shape, mat_hint, fallback_mat))


def _apply_body_fixed(obs, prefix, body):
    fixed = body.get('static', False) or body.get('kinematic', False)
    if 'static' in body or 'kinematic' in body:
        setattr(obs, prefix + '_is_static', bool(fixed))


def _apply_body_material(obs, prefix, body, dims, shape, hints, first):
    mat = body.get('material') or hints.get('source' if first else 'receiver')
    if first and obs.slide_submode in {'brush_sweep', 'abrasive', 'soft_wipe'}:
        mat = obs.primary_material
    if mat:
        setattr(obs, prefix + '_material', mat)
        if not first and obs.mechanism_kind == 'planar_guided_slide':
            obs.slide_surface_material = mat
    if not dims or getattr(obs, prefix + '_geometry_basis') == 'collider_floor':
        return
    _apply_body_shape(obs, prefix, body, dims, shape, first)


def _apply_body_shape(obs, prefix, body, dims, shape, first):
    eff_shape = shape
    if first and obs.slide_submode == 'spatula' and min(dims[:2]) > 4*dims[2]:
        eff_shape = 'flat_plate'
    if (eff_shape == 'solid_block' and not first
            and dims[2] < min(dims[:2]) / 4.0):
        eff_shape = 'flat_plate'
    modal_dims, shape_rad = _modal_dims_for_shape(body, eff_shape, dims)
    if eff_shape == 'solid_sphere' and first:
        obs.rolling_radius_m = modal_dims[0]
    setattr(obs, prefix + '_shape', eff_shape)
    setattr(obs, prefix + '_dims_m', modal_dims)
    if (first and obs.mechanism_kind == 'planar_guided_slide'
            and obs.slide_submode in {'spatula', 'stylus', 'ridged_scrape'}):
        obs.primary_radius_m = radius_from_dims(dims)
    if shape_rad is not None:
        setattr(obs, prefix + '_radius_m', shape_rad)

