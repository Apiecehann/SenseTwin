"""Project authored geometry onto a scene observation."""
from __future__ import annotations
from .numbers import radius_from_dims

from ..core.numeric import numeric

import math
import re
from .warnings import (
    audit_declared_shape,
    declare_shape,
    record_geometry_audit,
)
from ..material.si.catalog import resolve_si_material

from .assets import _infer_solid_mass_kg, _modal_dims_for_shape
from .projection import _project_body_pair
from .materials import material_name
from .numbers import _is_finite_number
from .selectors import contact_pair_names, contact_parameters
from .vessels import _seam_panel_interfaces, funnel_head


def apply_scene_geometry(obs, bodies, entries, hints):
    obs.scene_bodies = bodies
    obs.contact_materials = entries
    names, a, b = _apply_contact_parameters(obs, bodies, entries)
    solid, fluid, granular = _mechanism_flags(obs)
    if granular:
        _project_granular_particles(obs, bodies)
    if fluid and hints.get('liquid'):
        obs.primary_material = resolve_si_material(hints['liquid']).name
    initial_receiver = obs.secondary_material
    if names[1] == 'table' and 'guide_left' in bodies:
        hints = dict(hints, receiver=b.get('material')
                     or obs.table_material or 'wood_medium')
    active_vessel = (a if (fluid and obs.fluid_submode == 'slosh'
                           and a.get('dims_m')) else b)
    audit_messages = _project_body_pair(obs, a, b, hints, solid)
    if solid and names[1]:
        _project_seam_panels(obs, entries, names[1], bodies)
    if (fluid or granular) and active_vessel.get('dims_m'):
        _project_vessel(obs, active_vessel)
    if obs.bowl_curvature_m is not None and b.get('dims_m'):
        _project_bowl(obs, b)
    source_mat, receiver_mat = _initial_body_materials(a, b, hints)
    source_mat, receiver_mat = _project_joint_materials(
        obs, a, b, names, source_mat, receiver_mat)
    obs.source_body_material = source_mat or ''
    obs.receiver_body_material = receiver_mat or ''
    _project_material_roles(obs, a, b, names, hints, source_mat,
                            receiver_mat, fluid, granular)
    if obs.mechanism_kind == 'solid_sphere_roll_collide' and a.get('shaft_dims_m'):
        _project_sphere_shaft(obs, a)
    if obs.joint_submode == 'wood_drawer' and a.get('runner_dims_m'):
        _project_drawer_runner(obs, a)
    if obs.mechanism_kind == 'solid_sphere_roll_collide':
        _project_sphere_target(obs, bodies, names, entries, hints, b,
                               initial_receiver)
    _project_table_dims(obs, bodies)
    record_geometry_audit(obs, audit_messages)


def _apply_contact_parameters(obs, bodies, entries):
    names = contact_pair_names(bodies)
    active_children = (("nut", "thread")
                       if obs.joint_submode == "screw_thread" else ())
    params = contact_parameters(
        entries, names, bodies, receiver_children=active_children)
    for field, value in params.items():
        setattr(obs, field, value)
    a, b = (bodies.get(name, {}) for name in names)
    return names, a, b


def _mechanism_flags(obs):
    solid = obs.mechanism_kind in {
        'planar_guided_slide', 'solid_block_slide_impact',
        'solid_sphere_roll_collide', 'curved_track_roll',
        'heavy_disc_precession',
    }
    fluid = obs.mechanism_kind == 'fluid_basin_stir'
    granular = obs.mechanism_kind == 'granular_flow'
    return solid, fluid, granular


def _project_granular_particles(obs, bodies):
    particles = [
        body for name, body in sorted(bodies.items())
        if re.fullmatch(r'(?:bead|heap|scoop|rake)_\d+', name)
        and body.get('shape') == 'solid_sphere' and body.get('dims_m')
    ]
    if not particles:
        return
    particle = particles[0]
    r_col = radius_from_dims(particle['dims_m'])
    obs.sim_grain_radius_m = r_col
    obs.grain_radius_m = r_col
    if particle.get('mass_kg') is not None:
        obs.sim_grain_mass_kg = particle['mass_kg']
        obs.grain_mass_kg = particle['mass_kg']



def _project_seam_panels(obs, entries, secondary_name, bodies):
    pmats, pmus, pkds = _seam_panel_interfaces(
        entries, secondary_name, bodies)
    if len(pmats) < 2:
        return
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


def _project_vessel(obs, active_vessel):
    vdims = active_vessel['dims_m']
    obs.vessel_radius_m = radius_from_dims(vdims[:2])
    obs.vessel_height_m = vdims[2]
    if active_vessel.get('floor_dims_m'):
        obs.vessel_floor_thickness_m = active_vessel['floor_dims_m'][2]


def _project_bowl(obs, b):
    depth = b['dims_m'][2]
    density = resolve_si_material(obs.secondary_material).density_kg_m3
    radius = obs.bowl_curvature_m
    if not all(isinstance(x, (int, float)) and math.isfinite(x) and x > 0
               for x in (radius, depth, density, obs.target_mass_kg)) \
            or depth > 2*radius:
        raise ValueError(
            "Invalid spherical cap radius, depth, density or mass")
    fields = [radius, depth, density, obs.target_mass_kg]
    rim, gauge = map(float, numeric(625, [0], fields, 2))
    if rim == 0:
        raise ValueError("Closed sphere has no bowl aperture")
    obs.secondary_shape = 'thin_bowl_shell'
    obs.secondary_radius_m = obs.bowl_curvature_m
    obs.secondary_dims_m = (rim, depth, gauge)


def _initial_body_materials(a, b, hints):
    return (a.get('material') or hints.get('source'),
            b.get('material') or hints.get('receiver'))


def _project_joint_materials(obs, a, b, names, source_mat, receiver_mat):
    if obs.joint_submode == "screw_thread":
        source_mat, receiver_mat = _screw_thread_materials(
            obs, a, b, names, source_mat, receiver_mat)
    if obs.joint_submode == 'hinge':
        source_mat = _hinge_source_material(obs, a, source_mat)
    return source_mat, receiver_mat


def _screw_thread_materials(obs, a, b, names, source_mat, receiver_mat):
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
    parts = [part for part in b.get("bound_parts", ()) if part.get("dims_m")
             and material_name(part.get("material"))]
    if parts:
        housing = max(parts, key=lambda part:
                      numeric(627, [1., 0.], part["dims_m"], 1)[0])
        receiver_mat = material_name(housing["material"])
    return source_mat, receiver_mat


def _hinge_source_material(obs, a, source_mat):
    leaf = next((part for part in a.get('bound_parts', ())
                 if part.get('on_hinge_link', True)
                 and 'door' in part['name'].lower()
                 and material_name(part['material'])
                 and any(k in part['name'].lower()
                         for k in ('panel', 'leaf', 'transparent'))), None)
    proxy_dims = a.get('panel_dims_m')
    leaf_mat = next((material_name(m) for m in a.get('materials', ())
                     if 'acrylic' in m.lower()), None)
    if not (leaf or (leaf_mat and proxy_dims)):
        return source_mat
    source_mat = material_name(leaf['material']) if leaf else leaf_mat
    obs.specimen_dims_m = tuple(sorted(
        leaf['dims_m'] if leaf else proxy_dims, reverse=True))
    obs.primary_material = source_mat
    obs.primary_dims_m = obs.specimen_dims_m
    obs.primary_shape = 'flat_plate'
    density = resolve_si_material(source_mat).density_kg_m3
    obs.mass_kg = float(numeric(627, [density, 0.], obs.specimen_dims_m, 1)[0])
    return source_mat


def _project_material_roles(obs, a, b, names, hints, source_mat,
                            receiver_mat, fluid, granular):
    if obs.mechanism_kind == 'soft_deform_fracture':
        if receiver_mat:
            obs.secondary_material = receiver_mat
        if a.get('material') and names[0] == 'specimen':
            obs.primary_material = a['material']
    if fluid:
        _project_fluid_materials(obs, source_mat, receiver_mat)
    if fluid and obs.fluid_submode == 'fill':
        fh = funnel_head(obs.scene_bodies)
        if fh is not None:
            obs.jet_fall_m = fh
    if granular and obs.granular_submode != 'water_plunge':
        obs.secondary_material = receiver_mat or obs.secondary_material


def _project_fluid_materials(obs, source_mat, receiver_mat):
    if obs.fluid_submode == 'slosh':
        obs.secondary_material = source_mat or obs.secondary_material
        return
    tool_contact = obs.fluid_submode in {
        'stir', 'wall_stir', 'surface_slap', 'viscous_lift'}
    obs.secondary_material = (
        source_mat if tool_contact else receiver_mat) or obs.secondary_material


def _project_sphere_shaft(obs, a):
    length, width, thickness = sorted(a['shaft_dims_m'], reverse=True)
    radius = float(numeric(628, [.5], [width, thickness], 1)[0])
    obs.primary_shape = 'solid_cylinder'
    obs.primary_dims_m = (radius, length, radius)
    obs.primary_radius_m = obs.rolling_radius_m = radius


def _project_drawer_runner(obs, a):
    length, width, depth = sorted(a['runner_dims_m'], reverse=True)
    obs.secondary_dims_m = (length, width, depth)
    obs.secondary_shape = 'flat_plate'
    obs.secondary_geometry_basis = a['basis']
    obs.support_length_m = length


def _project_sphere_target(obs, bodies, names, entries, hints, b,
                           initial_receiver):
    target = bodies.get('target', {})
    if not target.get('dims_m'):
        return
    obs.separate_slide_surface = True
    obs.slide_dims_m = b.get('dims_m')
    obs.slide_surface_material = (b.get('material') or hints.get('receiver')
                                  or obs.secondary_material)
    t_dims = target['dims_m']
    t_shape = target.get('shape', 'solid_block')
    t_modal, t_rad = _modal_dims_for_shape(target, t_shape, t_dims)
    obs.secondary_shape = t_shape
    obs.secondary_dims_m = t_modal
    obs.secondary_radius_m = t_rad
    obs.target_char_length_m = max(t_dims)
    obs.secondary_material = (target.get('material') or hints.get('target')
                              or initial_receiver)
    obs.target_mass_kg = (
        target.get('mass_kg')
        or _infer_solid_mass_kg(target, t_dims, t_shape,
                                hints.get('target'), obs.secondary_material))
    obs.secondary_is_static = bool(
        target.get('kinematic') or target.get('static'))
    obs.secondary_geometry_basis = target['basis']
    target_params = contact_parameters(entries, (names[0], 'target'), bodies)
    if 'contact_kd' in target_params:
        for event in obs.events:
            if event.event_role == 'target_hit':
                event.contact_kd = target_params['contact_kd']


def _project_table_dims(obs, bodies):
    if bodies.get('table', {}).get('dims_m'):
        obs.table_dims_m = bodies['table']['dims_m']
