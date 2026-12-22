"""USD asset reading entry points."""
from __future__ import annotations

import numpy as np
import re
from functools import lru_cache
from pathlib import Path

from .usda_blocks import _parse_usda_tree
from .usda_bounds import _primitive_world_bounds, component_geometry
from .usda_text import _mask_usda, attr, numbers
from .usda_xform import _transform, compose
from .usda_scan import _finalize_scene, _scan_nodes


def read_asset(path, prim_name=None):
    path = Path(path)
    stat = path.stat()
    return dict(_read(path.resolve(), stat.st_mtime_ns, stat.st_size,
                      prim_name))


@lru_cache(maxsize=128)
def _read(path, mtime, size, prim_name=None):
    text, ascii_layer, failure = _load_usda_text(path)
    if failure is not None:
        return failure
    masked_full = _mask_usda(text)
    unit = attr(text, 'metersPerUnit', 0.01, _masked=masked_full)
    kg = attr(text, 'kilogramsPerUnit', 1.0, _masked=masked_full)
    nodes = _parse_usda_tree(text, _masked=masked_full)
    _resolve_node_transforms(nodes)
    scoped_nodes = _scope_nodes(nodes, prim_name)
    state = _scan_nodes(scoped_nodes, unit, kg)
    properties = _finalize_scene(state)
    materials = (tuple(state['bound_materials'])
                 if state['bound_materials']
                 else tuple(state['declared_materials']))
    return dict(
        properties,
        basis='usda' if ascii_layer else 'usd',
        materials=materials,
        primitives=tuple(state['shapes']),
    )


def _load_usda_text(path):
    with path.open('rb') as stream:
        ascii_layer = stream.read(5) == b'#usda'
        text = stream.read().decode('utf8') if ascii_layer else None
    if ascii_layer:
        return text, True, None
    try:
        from pxr import Sdf
    except ImportError:
        return None, False, {'basis': 'binary_usd'}
    layer = Sdf.Layer.OpenAsAnonymous(str(path))
    if not layer:
        return None, False, {'basis': 'unreadable_usd'}
    return layer.ExportToString(), False, None


def _resolve_node_transforms(nodes):
    for node in nodes:
        body = '\n'.join(node['parts'])
        body_masked = '\n'.join(node['masked_parts'])
        node['body'] = body
        node['body_masked'] = body_masked
        parent = node['parent']
        node['path'] = ((parent['path'] if parent else '')
                        + '/' + node['name'])
        xf = _transform(body, _masked=body_masked)
        if parent and '!resetXformStack!' not in body:
            xf = compose(parent['xf'], xf)
        node['xf'] = xf


def _scope_nodes(nodes, prim_name):
    if not prim_name:
        return nodes
    target_nodes = set()
    for node in nodes:
        if node['name'] == prim_name:
            target_nodes.add(id(node))
        elif (node['parent'] is not None
              and id(node['parent']) in target_nodes):
            target_nodes.add(id(node))
    return [node for node in nodes if id(node) in target_nodes]


