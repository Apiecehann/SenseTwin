"""USD prim scanning and compiled-plan finalization."""
from __future__ import annotations
from ..numbers import converted, scaled

from ...core.numeric import numeric
import re

from .usda_bounds import _primitive_world_bounds, component_geometry
from .usda_text import attr, numbers


def _scan_nodes(scoped_nodes, unit, kg):
    state = {
        'bounds': [], 'declared_materials': [], 'bound_materials': [],
        'properties': {}, 'shapes': [], 'bound_parts': [],
        'prim_metas': [], 'mass_scopes': [], 'joint_links': {},
        'hinge_links': set(),
    }
    for node in scoped_nodes:
        _scan_node(node, unit, kg, state)
    _reconcile_masses(state)
    _assemble_joint_links(state)
    return state


def _scan_node(node, unit, kg, state):
    body = node['body']
    masked = node['body_masked']
    _scan_joint(node, body, masked, unit, kg, state['properties'],
                state['joint_links'], state['hinge_links'])
    if node['kind'] == 'Material':
        state['declared_materials'].append(node['name'])
    bound_mat = _material_binding(masked, state['bound_materials'])
    _scan_body_properties(node, masked, unit, kg, state['mass_scopes'],
                          state['properties'])
    if node['kind'] not in ('Mesh', 'Cube', 'Sphere', 'Capsule',
                            'Cylinder', 'Cone'):
        return
    _scan_primitive(node, body, masked, unit, bound_mat, state)


def _scan_joint(node, body, masked, unit, kg, properties, joint_links,
                hinge_links):
    if node['kind'] == 'PhysicsRevoluteJoint':
        child = re.search(r'rel\s+physics:body1\s*=\s*<([^>]+)>', masked)
        if child:
            hinge_links.add(child[1].rstrip('/'))
    if node['kind'] != 'PhysicsPrismaticJoint':
        return
    child = re.search(r'rel\s+physics:body1\s*=\s*<([^>]+)>', masked)
    if child:
        joint_links[node['name']] = child[1].rstrip('/')
    limits = [attr(body, 'physics:'+key, None, _masked=masked)
              for key in ('lowerLimit', 'upperLimit')]
    if all(v is not None for v in limits) and limits[0] < limits[1]:
        properties.setdefault('joint_limits_m',
                              converted(limits, unit))
    if 'bend' in node['name'].lower():
        _scan_bend_drive(body, masked, kg, properties)


def _scan_bend_drive(body, masked, kg, properties):
    drive_type = _drive_type(body, masked)
    stiffness = attr(body, 'drive:linear:physics:stiffness', _masked=masked)
    damping = attr(body, 'drive:linear:physics:damping', _masked=masked)
    if drive_type == 'acceleration':
        if stiffness is not None and stiffness > 0:
            properties['beam_accel_stiffness_s2'] = stiffness
        if damping is not None:
            properties['beam_accel_damping_s1'] = damping
        return
    if stiffness is not None and stiffness > 0:
        properties['beam_stiffness_n_m'] = scaled(stiffness, kg)
    if damping is not None:
        properties['beam_damping_ns_m'] = scaled(damping, kg)


def _drive_type(body, masked):
    m_dt = re.search(r'\bdrive:linear:physics:type\s*=', masked, re.I)
    if not m_dt:
        return 'force'
    j_dt = m_dt.end()
    while j_dt < len(body) and body[j_dt].isspace():
        j_dt += 1
    m_val = re.match(r'"([^"]+)"', body[j_dt:j_dt + 40])
    return m_val[1].lower() if m_val else 'force'


def _material_binding(masked, bound_materials):
    if 'material:binding' not in masked:
        return None
    bind_m = re.search(r'\brel\s+material:binding\s*=\s*<([^>]+)>', masked)
    bound_mat = bind_m[1].rstrip('/').split('/')[-1] if bind_m else None
    if bound_mat and bound_mat not in bound_materials:
        bound_materials.append(bound_mat)
    return bound_mat


def _scan_body_properties(node, masked, unit, kg, mass_scopes, properties):
    body = node['body']
    val_mass = attr(body, 'physics:mass', _masked=masked)
    if val_mass is not None and val_mass > 0:
        mass_scopes.append((node, scaled(val_mass, kg)))
    val_dens = attr(body, 'physics:density', _masked=masked)
    if val_dens is not None and val_dens > 0:
        density = converted([val_dens], kg, unit, -3)[0]
        properties.setdefault('density_kg_m3', density)
    _scan_flag(node, masked, properties, 'physics:kinematicEnabled',
               'kinematic', inverted=False)
    _scan_flag(node, masked, properties, 'physics:rigidBodyEnabled',
               'static', inverted=True)
    _scan_inertia(node, masked, unit, kg, properties)


def _scan_flag(node, masked, properties, token, field, *, inverted):
    if token not in masked:
        return
    match = re.search(r'\b' + token + r'\s*=\s*(true|false|1|0)\b',
                      masked, re.I)
    if match:
        value = match[1].lower() in ('true', '1')
        properties.setdefault(field, not value if inverted else value)


def _scan_inertia(node, masked, unit, kg, properties):
    if 'physics:diagonalInertia' not in masked:
        return
    inertia = re.search(r'\bphysics:diagonalInertia\s*=\s*\(([^)]+)\)', masked)
    if inertia:
        properties.setdefault(
            'inertia_kg_m2',
            converted(numbers(inertia[1]), kg, unit, 2))


def _scan_primitive(node, body, masked, unit, bound_mat, state):
    properties = state['properties']
    lo, hi, pmeta = _primitive_world_bounds(
        node['kind'], body, node['xf'], unit, _masked=masked)
    if lo is None or hi is None:
        return
    state['bounds'].extend((lo, hi))
    state['shapes'].append(node['kind'])
    if pmeta:
        state['prim_metas'].append(pmeta)
    dims = numeric(622, [0], (lo, hi), 9)[6:]
    if 'bristle' in node['name'].lower():
        properties['bristle_count'] = properties.get('bristle_count', 0) + 1
    if bound_mat:
        state['bound_parts'].append({
            'name': node['name'],
            'material': bound_mat,
            'path': node['path'],
            'bounds_m': (tuple(lo), tuple(hi)),
            'dims_m': tuple(dims),
        })
    for key, value in component_geometry(node['name'], dims).items():
        properties.setdefault(key, value)
    if node['name'].lower().startswith('rail_'):
        properties.setdefault('rail_bounds_m', []).append(
            (tuple(lo), tuple(hi)))
    if (node['name'].lower() in {'floor', 'base', 'bottom'}
            and 0 < dims[2] < min(dims[:2])):
        properties.setdefault('floor_dims_m', tuple(dims))


def _has_ancestor(node, anc_ids):
    cur = node['parent']
    while cur is not None:
        if id(cur) in anc_ids:
            return True
        cur = cur['parent']
    return False


def _reconcile_masses(state):
    mass_scopes = state['mass_scopes']
    if not mass_scopes:
        return
    properties = state['properties']
    scope_ids = {id(n) for n, _ in mass_scopes}
    top_masses = [(n, m) for n, m in mass_scopes
                  if not _has_ancestor(n, scope_ids)]
    if len(top_masses) == 1:
        properties['mass_kg'] = top_masses[0][1]
        return
    masses = [m for _, m in top_masses]
    properties['mass_kg'] = float(numeric(634, [0], masses, 1)[0])
    properties['rigid_body_masses_kg'] = {
        n['name']: m for n, m in top_masses}
    properties['multi_rigid_body'] = True


def _assemble_joint_links(state):
    if not state['joint_links']:
        return
    properties = state['properties']
    by_path = {node['path']: mass for node, mass in state['mass_scopes']}
    properties['joint_links'] = {}
    for joint, path in state['joint_links'].items():
        if path not in by_path:
            continue
        link = {'mass_kg': by_path[path]}
        boxes = [part['bounds_m'] for part in state['bound_parts']
                 if part['path'].startswith(path + '/')]
        if boxes:
            link['dims_m'] = tuple(numeric(622, [0], boxes, 9)[6:])
        properties['joint_links'][joint] = link


def _finalize_scene(state):
    properties = state['properties']
    if 'rail_bounds_m' in properties:
        properties['rail_bounds_m'] = tuple(properties['rail_bounds_m'])
    if state['bounds']:
        lo, hi, dims = numeric(622, [0], state['bounds'], 9).reshape(3, 3)
        properties['dims_m'] = tuple(dims)
        properties['bounds_m'] = (tuple(lo), tuple(hi))
    if len(state['shapes']) == 1 and len(state['prim_metas']) == 1:
        properties.update(state['prim_metas'][0])
    if state['hinge_links']:
        for part in state['bound_parts']:
            part['on_hinge_link'] = any(
                part['path'].startswith(link + '/')
                for link in state['hinge_links'])
    if state['bound_parts']:
        properties['bound_parts'] = tuple(state['bound_parts'])
    return properties
