"""Project authored geometry onto a scene observation."""
from __future__ import annotations

import math
import re
from ..geometry_warnings import (audit_declared_shape, declare_shape,
                                 record_geometry_audit)
from ..si_materials import resolve_si_material

from .assets import _infer_solid_mass_kg, _modal_dims_for_shape
from .materials import material_name
from .numbers import _is_finite_number
from .selectors import contact_pair_names, contact_parameters
from .vessels import _seam_panel_interfaces, funnel_head


def apply_scene_geometry(obs, bodies, entries, hints):
    obs.scene_bodies = bodies
    obs.contact_materials = entries
    names = contact_pair_names(bodies)
    active_children = ("nut", "thread") if obs.joint_submode == "screw_thread" else ()
    for field, value in contact_parameters(entries, names, bodies, receiver_children=active_children).items():
        setattr(obs, field, value)
    a, b = (bodies.get(name, {}) for name in names)
    audit_messages: list[str | None] = []
    solid = obs.mechanism_kind in {
        'planar_guided_slide', 'solid_block_slide_impact',
        'solid_sphere_roll_collide', 'curved_track_roll', 'heavy_disc_precession',
    }
    fluid = obs.mechanism_kind == 'fluid_basin_stir'
    granular = obs.mechanism_kind == 'granular_flow'
    if granular:
        # A scene can contain a source cup and hundreds of separate DEM colliders.
        particles = [
            body for name, body in sorted(bodies.items())
            if re.fullmatch(r'(?:bead|heap|scoop|rake)_\d+', name)
            and body.get('shape') == 'solid_sphere' and body.get('dims_m')
        ]
        if particles:
            particle = particles[0]
            r_col = min(particle['dims_m']) / 2.0
            obs.sim_grain_radius_m = r_col
            if particle.get('mass_kg') is not None:
                obs.sim_grain_mass_kg = particle['mass_kg']
            obs.grain_radius_m = r_col
            if particle.get('mass_kg') is not None:
                obs.grain_mass_kg = particle['mass_kg']
    if fluid:
        if hints.get('liquid'):
            obs.primary_material = resolve_si_material(hints['liquid']).name
    initial_receiver = obs.secondary_material
    if names[1] == 'table' and 'guide_left' in bodies:
        hints = dict(hints, receiver=b.get('material') or obs.table_material or 'wood_medium')

    # Choose active vessel body cleanly by submode before assigning vessel dimensions/thickness.
    active_vessel = a if (fluid and obs.fluid_submode == 'slosh' and a.get('dims_m')) else b

    for prefix, body in [('primary', a), ('secondary', b)]:
        first = prefix == 'primary'
        dims = body.get('dims_m')
        # The loaded plate of a composite tool bends independently of its grip.
        if first and obs.slide_submode == 'spatula':
            blade = next((p for p in body.get('bound_parts', ())
                          if p['name'].casefold() == 'blade' and p.get('dims_m')), None)
            plate_dims = blade['dims_m'] if blade else body.get('blade_dims_m')
            if plate_dims:
                dims = tuple(sorted(plate_dims, reverse=True))
        basis = body.get('basis', 'no_body_evidence')
        if not getattr(obs, prefix + '_geometry_basis'):
            setattr(obs, prefix + '_geometry_basis', basis)
        if dims:
            setattr(obs, 'specimen_dims_m' if first else 'support_dims_m', dims)
            setattr(obs, 'char_length_m' if first else 'target_char_length_m', max(dims))
            if not first:
                obs.support_length_m = max(dims[:2])
        shape, shape_source = declare_shape(
            body, prefix, assume='solid_block')
        setattr(obs, prefix + '_shape_source', shape_source)
        audit_messages.append(
            audit_declared_shape(obs, prefix, shape))
        if body.get('mass_kg'):
            setattr(obs, 'mass_kg' if first else 'target_mass_kg', body['mass_kg'])
        elif dims and (
            body.get('basis') == 'config'
            or (_is_finite_number(body.get('density_kg_m3')) and body['density_kg_m3'] > 0
                and body.get('primitives') in (('Cube',), ('Sphere',), ('Cylinder',)))
        ):
            # A single solid primitive collider without a mass override has a finite
            # elastic inertia even when its rigid pose is prescribed.
            mat_hint = hints.get('source' if first else 'receiver')
            fallback_mat = getattr(obs, prefix + '_material')
            setattr(obs, 'mass_kg' if first else 'target_mass_kg',
                    _infer_solid_mass_kg(body, dims, shape, mat_hint, fallback_mat))
        fixed = body.get('static', False) or body.get('kinematic', False)
        if 'static' in body or 'kinematic' in body:
            setattr(obs, prefix + '_is_static', bool(fixed))
        if solid or obs.mechanism_kind == 'joint_lugre_and_seal':
            mat = body.get('material') or hints.get('source' if first else 'receiver')
            if first and obs.slide_submode in {'brush_sweep', 'abrasive', 'soft_wipe'}:
                mat = obs.primary_material  # The bristles/pad are the active surface.
            if mat:
                setattr(obs, prefix + '_material', mat)
                if not first and obs.mechanism_kind == 'planar_guided_slide':
                    obs.slide_surface_material = mat
            if dims and getattr(obs, prefix + '_geometry_basis') != 'collider_floor':
                eff_shape = shape
                if first and obs.slide_submode == 'spatula' and min(dims[:2]) > 4*dims[2]:
                    eff_shape = 'flat_plate'
                if eff_shape == 'solid_block' and not first and dims[2] < min(dims[:2]) / 4.0:
                    eff_shape = 'flat_plate'
                modal_dims, shape_rad = _modal_dims_for_shape(body, eff_shape, dims)
                if eff_shape == 'solid_sphere' and first:
                    obs.rolling_radius_m = modal_dims[0]
                setattr(obs, prefix + '_shape', eff_shape)
                setattr(obs, prefix + '_dims_m', modal_dims)
                if first and obs.mechanism_kind == 'planar_guided_slide' and obs.slide_submode in {'spatula', 'stylus', 'ridged_scrape'}:
                    # The rounded contact edge is bounded by the blade gauge.
                    obs.primary_radius_m = min(dims) / 2.0
                if shape_rad is not None:
                    setattr(obs, prefix + '_radius_m', shape_rad)

    # Preserve dual-panel seam materials & per-panel contact parameters when support has multiple panels.
    if solid and names[1]:
        pmats, pmus, pkds = _seam_panel_interfaces(entries, names[1], bodies)
        if len(pmats) >= 2:
            obs.seam_panel_materials = pmats
            obs.seam_panel_mu = pmus
            obs.seam_panel_kd = pkds
            obs.secondary_material = pmats[0]
            if obs.mechanism_kind == 'planar_guided_slide':
                obs.slide_surface_material = pmats[0]
            if pmus:
                obs.contact_mu = pmus[0]
            if pkds and pkds[0] is not None and obs.contact_kd is None:
                obs.contact_kd = pkds[0]

    # Assign vessel dimensions and floor thickness from the chosen active vessel consistently.
    if (fluid or granular) and active_vessel.get('dims_m'):
        vdims = active_vessel['dims_m']
        obs.vessel_radius_m = min(vdims[:2]) / 2.0
        obs.vessel_height_m = vdims[2]
        if active_vessel.get('floor_dims_m'):
            obs.vessel_floor_thickness_m = active_vessel['floor_dims_m'][2]

    if obs.bowl_curvature_m is not None and b.get('dims_m'):
        depth = b['dims_m'][2]
        density = resolve_si_material(obs.secondary_material).density_kg_m3
        radius = obs.bowl_curvature_m
        if not all(isinstance(x, (int, float)) and math.isfinite(x) and x > 0
                   for x in (radius, depth, density, obs.target_mass_kg)) or depth > 2*radius:
            raise ValueError("Invalid spherical cap radius, depth, density or mass")
        rim = math.sqrt(depth*(2*radius-depth))
        if rim == 0:
            raise ValueError("Closed sphere has no bowl aperture")
        # A spherical cap of depth h has surface area 2*pi*R*h.
        gauge = min(depth, obs.target_mass_kg/(density*2*math.pi*obs.bowl_curvature_m*depth))
        obs.secondary_shape = 'thin_bowl_shell'
        obs.secondary_radius_m = obs.bowl_curvature_m
        obs.secondary_dims_m = (rim, depth, gauge)
    source_mat = a.get('material') or hints.get('source')
    receiver_mat = b.get('material') or hints.get('receiver')
    if obs.joint_submode == "screw_thread":
        # The screw cap and bulb envelope share a contact port, but have
        # different radiating materials. USD can list both in one assembly.
        for key, body in zip(names, (a, b)):
            matches = {
                material_name(n) for n in body.get("materials", ())
                if key and key.casefold() in n.casefold()
            } - {None}
            if len(matches) == 1:
                if body is a:
                    source_mat = matches.pop()
                else:
                    receiver_mat = matches.pop()
        if receiver_mat:
            obs.secondary_material = receiver_mat
        # An insert and its housing may have different material bindings.
        # The largest bound part carries the bulk of the fixture's vibration.
        parts = [part for part in b.get("bound_parts", ()) if part.get("dims_m")
                 and material_name(part.get("material"))]
        if parts:
            housing = max(parts, key=lambda part: math.prod(part["dims_m"]))
            receiver_mat = material_name(housing["material"])
    if obs.joint_submode == 'hinge':
        leaf = next((part for part in a.get('bound_parts', ())
                     if part.get('on_hinge_link', True) and 'door' in part['name'].lower() and material_name(part['material'])
                     and any(k in part['name'].lower() for k in ('panel', 'leaf', 'transparent'))), None)
        # Some archived inventories retain only a fixed matching acrylic panel.
        proxy_dims = a.get('panel_dims_m')
        leaf_mat = next((material_name(m) for m in a.get('materials', ()) if 'acrylic' in m.lower()), None)
        if leaf or (leaf_mat and proxy_dims):
            source_mat = material_name(leaf['material']) if leaf else leaf_mat
            obs.specimen_dims_m = tuple(sorted(leaf['dims_m'] if leaf else proxy_dims, reverse=True))
            obs.primary_material = source_mat
            obs.primary_dims_m = obs.specimen_dims_m
            obs.primary_shape = 'flat_plate'
            obs.mass_kg = resolve_si_material(source_mat).density_kg_m3*math.prod(obs.specimen_dims_m)
    obs.source_body_material = source_mat or ''
    obs.receiver_body_material = receiver_mat or ''
    if obs.mechanism_kind == 'soft_deform_fracture':
        if receiver_mat:
            obs.secondary_material = receiver_mat
        if a.get('material') and names[0] == 'specimen':
            obs.primary_material = a['material']
    if fluid:
        if obs.fluid_submode == 'slosh':
            obs.secondary_material = source_mat or obs.secondary_material
        else:
            tool_contact = obs.fluid_submode in {'stir', 'wall_stir', 'surface_slap', 'viscous_lift'}
            obs.secondary_material = (source_mat if tool_contact else receiver_mat) or obs.secondary_material
    if fluid and obs.fluid_submode == 'fill':
        fh = funnel_head(bodies)
        if fh is not None:
            obs.jet_fall_m = fh
    if granular and obs.granular_submode != 'water_plunge':
        obs.secondary_material = receiver_mat or obs.secondary_material
    if obs.mechanism_kind == 'solid_sphere_roll_collide' and a.get('shaft_dims_m'):
        length, width, thickness = sorted(a['shaft_dims_m'], reverse=True)
        radius = math.sqrt(width * thickness) / 2.0
        obs.primary_shape = 'solid_cylinder'
        obs.primary_dims_m = (radius, length, radius)
        obs.primary_radius_m = obs.rolling_radius_m = radius
    if obs.joint_submode == 'wood_drawer' and a.get('runner_dims_m'):
        length, width, depth = sorted(a['runner_dims_m'], reverse=True)
        obs.secondary_dims_m = (length, width, depth)
        obs.secondary_shape = 'flat_plate'
        obs.secondary_geometry_basis = a['basis']
        obs.support_length_m = length
    target = bodies.get('target', {})
    if obs.mechanism_kind == 'solid_sphere_roll_collide' and target.get('dims_m'):
        obs.separate_slide_surface = True
        obs.slide_dims_m = b.get('dims_m')
        obs.slide_surface_material = b.get('material') or hints.get('receiver') or obs.secondary_material
        t_dims = target['dims_m']
        t_shape = target.get('shape', 'solid_block')
        t_modal, t_rad = _modal_dims_for_shape(target, t_shape, t_dims)
        obs.secondary_shape = t_shape
        obs.secondary_dims_m = t_modal
        obs.secondary_radius_m = t_rad
        obs.target_char_length_m = max(t_dims)
        obs.secondary_material = target.get('material') or hints.get('target') or initial_receiver
        obs.target_mass_kg = (
            target.get('mass_kg')
            or _infer_solid_mass_kg(target, t_dims, t_shape, hints.get('target'), obs.secondary_material)
        )
        obs.secondary_is_static = bool(target.get('kinematic') or target.get('static'))
        obs.secondary_geometry_basis = target['basis']
        target_params = contact_parameters(entries, (names[0], 'target'), bodies)
        if 'contact_kd' in target_params:
            for event in obs.events:
                if event.event_role == 'target_hit':
                    event.contact_kd = target_params['contact_kd']
    if bodies.get('table', {}).get('dims_m'):
        obs.table_dims_m = bodies['table']['dims_m']
    record_geometry_audit(obs, audit_messages)
    return obs
