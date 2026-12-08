"""USD asset reading entry points."""
from __future__ import annotations

import numpy as np
import re
from functools import lru_cache
from pathlib import Path

from .usda_blocks import _parse_usda_tree
from .usda_bounds import _primitive_world_bounds, component_geometry
from .usda_text import _mask_usda, attr, numbers
from .usda_xform import _transform


def read_asset(path, prim_name=None):
    path = Path(path)
    stat = path.stat()
    return dict(_read(path.resolve(), stat.st_mtime_ns, stat.st_size, prim_name))

@lru_cache(maxsize=128)
def _read(path, mtime, size, prim_name=None):
    with path.open('rb') as stream:
        ascii_layer = stream.read(5) == b'#usda'
        if ascii_layer:
            text = stream.read().decode('utf8')
    if not ascii_layer:
        try:
            from pxr import Sdf
        except ImportError:
            return {'basis': 'binary_usd'}
        layer = Sdf.Layer.OpenAsAnonymous(str(path))
        if not layer:
            return {'basis': 'unreadable_usd'}
        text = layer.ExportToString()

    masked_full = _mask_usda(text)
    unit = attr(text, 'metersPerUnit', 0.01, _masked=masked_full)
    kg = attr(text, 'kilogramsPerUnit', 1.0, _masked=masked_full)
    nodes = _parse_usda_tree(text, _masked=masked_full)

    # First compute transforms for every active node.
    for node in nodes:
        body = '\n'.join(node['parts'])
        body_masked = '\n'.join(node['masked_parts'])
        node['body'] = body
        node['body_masked'] = body_masked
        parent = node['parent']
        node['path'] = (parent['path'] if parent else '') + '/' + node['name']
        xf = _transform(body, _masked=body_masked)
        if parent and '!resetXformStack!' not in body:
            xf = parent['xf'] @ xf
        node['xf'] = xf

    # Optional prim-subtree scoping when caller targets a specific prim.
    if prim_name:
        target_nodes = set()
        for node in nodes:
            if node['name'] == prim_name:
                target_nodes.add(id(node))
            elif node['parent'] is not None and id(node['parent']) in target_nodes:
                target_nodes.add(id(node))
        scoped_nodes = [node for node in nodes if id(node) in target_nodes]
    else:
        scoped_nodes = nodes

    # Track independent rigid-body mass scopes (parent overrides don't double-count).
    mass_scopes: list[tuple[dict, float]] = []

    def _has_ancestor(node: dict, anc_ids: set[int]) -> bool:
        cur = node['parent']
        while cur is not None:
            if id(cur) in anc_ids:
                return True
            cur = cur['parent']
        return False

    bounds, declared_materials, bound_materials, properties, shapes = [], [], [], {}, []
    bound_parts: list[dict] = []
    prim_metas: list[dict] = []

    joint_links = {}
    hinge_links = set()
    for node in scoped_nodes:
        body = node['body']
        body_masked = node['body_masked']
        xf = node['xf']

        if node['kind'] == 'PhysicsRevoluteJoint':
            child = re.search(r'rel\s+physics:body1\s*=\s*<([^>]+)>', body_masked)
            if child:
                hinge_links.add(child[1].rstrip('/'))
        if node['kind'] == 'PhysicsPrismaticJoint':
            child = re.search(r'rel\s+physics:body1\s*=\s*<([^>]+)>', body_masked)
            if child:
                joint_links[node['name']] = child[1].rstrip('/')
            limits = [attr(body, 'physics:'+key, None, _masked=body_masked)
                      for key in ('lowerLimit', 'upperLimit')]
            if all(v is not None for v in limits) and limits[0] < limits[1]:
                properties.setdefault('joint_limits_m', tuple(v*unit for v in limits))
        if node['kind'] == 'PhysicsPrismaticJoint' and 'bend' in node['name'].lower():
            m_dt = re.search(r'\bdrive:linear:physics:type\s*=', body_masked, re.I)
            drive_type = 'force'
            if m_dt:
                j_dt = m_dt.end()
                while j_dt < len(body) and body[j_dt].isspace():
                    j_dt += 1
                m_val = re.match(r'"([^"]+)"', body[j_dt:j_dt + 40])
                if m_val:
                    drive_type = m_val[1].lower()
            stiffness = attr(body, 'drive:linear:physics:stiffness', _masked=body_masked)
            damping = attr(body, 'drive:linear:physics:damping', _masked=body_masked)
            if drive_type == 'acceleration':
                if stiffness is not None and stiffness > 0:
                    properties['beam_accel_stiffness_s2'] = stiffness
                if damping is not None:
                    properties['beam_accel_damping_s1'] = damping
            else:
                if stiffness is not None and stiffness > 0:
                    properties['beam_stiffness_n_m'] = stiffness * kg
                if damping is not None:
                    properties['beam_damping_ns_m'] = damping * kg

        if node['kind'] == 'Material':
            declared_materials.append(node['name'])

        bind_m = re.search(r'\brel\s+material:binding\s*=\s*<([^>]+)>', body_masked) if 'material:binding' in body_masked else None
        bound_mat = bind_m[1].rstrip('/').split('/')[-1] if bind_m else None
        if bound_mat and bound_mat not in bound_materials:
            bound_materials.append(bound_mat)

        val_mass = attr(body, 'physics:mass', _masked=body_masked)
        if val_mass is not None and val_mass > 0:
            mass_scopes.append((node, val_mass * kg))

        val_dens = attr(body, 'physics:density', _masked=body_masked)
        if val_dens is not None and val_dens > 0:
            properties.setdefault('density_kg_m3', val_dens * (kg / unit ** 3))

        kin = re.search(r'\bphysics:kinematicEnabled\s*=\s*(true|false|1|0)\b', body_masked, re.I) if 'physics:kinematicEnabled' in body_masked else None
        if kin:
            properties.setdefault('kinematic', kin[1].lower() in ('true', '1'))

        enabled = re.search(r'\bphysics:rigidBodyEnabled\s*=\s*(true|false|1|0)\b', body_masked, re.I) if 'physics:rigidBodyEnabled' in body_masked else None
        if enabled:
            properties.setdefault('static', enabled[1].lower() in ('false', '0'))

        inertia = re.search(r'\bphysics:diagonalInertia\s*=\s*\(([^)]+)\)', body_masked) if 'physics:diagonalInertia' in body_masked else None
        if inertia:
            properties.setdefault('inertia_kg_m2', tuple(numbers(inertia[1]) * kg * unit ** 2))

        if node['kind'] not in ('Mesh', 'Cube', 'Sphere', 'Capsule', 'Cylinder', 'Cone'):
            continue

        lo, hi, pmeta = _primitive_world_bounds(node['kind'], body, xf, unit, _masked=body_masked)
        if lo is not None and hi is not None:
            bounds.extend((lo, hi))
            shapes.append(node['kind'])
            if pmeta:
                prim_metas.append(pmeta)
            dims = hi - lo
            if 'bristle' in node['name'].lower():
                properties['bristle_count'] = properties.get('bristle_count', 0) + 1
            if bound_mat:
                bound_parts.append({
                    'name': node['name'],
                    'material': bound_mat,
                    'path': node['path'],
                    'bounds_m': (tuple(lo), tuple(hi)),
                    'dims_m': tuple(dims),
                })
            for key, value in component_geometry(node['name'], dims).items():
                properties.setdefault(key, value)
            if node['name'].lower().startswith('rail_'):
                properties.setdefault('rail_bounds_m', []).append((tuple(lo), tuple(hi)))
            if node['name'].lower() in {'floor', 'base', 'bottom'}:
                if 0 < dims[2] < min(dims[:2]):
                    properties.setdefault('floor_dims_m', tuple(dims))

    # Reconcile mass across independent rigid-body scopes without silently dropping siblings.
    if mass_scopes:
        scope_ids = {id(n) for n, _ in mass_scopes}
        top_masses = [(n, m) for n, m in mass_scopes if not _has_ancestor(n, scope_ids)]
        if len(top_masses) == 1:
            properties['mass_kg'] = top_masses[0][1]
        else:
            properties['mass_kg'] = sum(m for _, m in top_masses)
            properties['rigid_body_masses_kg'] = {n['name']: m for n, m in top_masses}
            properties['multi_rigid_body'] = True

    if joint_links:
        by_path = {node['path']: mass for node, mass in mass_scopes}
        properties['joint_links'] = {}
        for joint, path in joint_links.items():
            if path not in by_path:
                continue
            link = {'mass_kg': by_path[path]}
            boxes = [part['bounds_m'] for part in bound_parts if part['path'].startswith(path + '/')]
            if boxes:
                link['dims_m'] = tuple(np.max(np.asarray(boxes)[:, 1], axis=0)
                                       - np.min(np.asarray(boxes)[:, 0], axis=0))
            properties['joint_links'][joint] = link

    if 'rail_bounds_m' in properties:
        properties['rail_bounds_m'] = tuple(properties['rail_bounds_m'])

    if bounds:
        arr = np.asarray(bounds, dtype=np.float64)
        properties['dims_m'] = tuple(arr.max(axis=0) - arr.min(axis=0))
        properties['bounds_m'] = (tuple(arr.min(axis=0)), tuple(arr.max(axis=0)))

    if len(shapes) == 1 and len(prim_metas) == 1:
        properties.update(prim_metas[0])

    if hinge_links:
        for part in bound_parts:
            part['on_hinge_link'] = any(part['path'].startswith(link + '/') for link in hinge_links)
    if bound_parts:
        properties['bound_parts'] = tuple(bound_parts)

    materials = tuple(bound_materials) if bound_materials else tuple(declared_materials)
    return dict(
        properties,
        basis='usda' if ascii_layer else 'usd',
        materials=materials,
        primitives=tuple(shapes),
    )
