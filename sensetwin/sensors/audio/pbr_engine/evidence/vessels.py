"""Receiver vessel, seam and fixture geometry."""
from __future__ import annotations

import math
import numpy as np
import os
from ..material.si.catalog import resolve_si_material
from .usd.usda_read import read_asset
from fnmatch import fnmatchcase
from pathlib import Path
from ..core.numeric import numeric

from .materials import material_name
from .numbers import _is_finite_number
from .selectors import _classify_body_selectors


def receiver_floor_dims(spawn):
    """Read the receiving face of an explicitly scaled rectangular USD collider."""
    scale = spawn.get("scale") or (1.0, 1.0, 1.0)
    if not (isinstance(scale, (list, tuple)) and len(scale) == 3 and all(_is_finite_number(s) for s in scale)):
        scale = (1.0, 1.0, 1.0)
    size = spawn.get("size")
    if isinstance(size, (list, tuple)) and len(size) == 3 and all(_is_finite_number(x) for x in size):
        dims = tuple(numeric(609, scale, size, 3))
        if all(math.isfinite(v) and v > 0 for v in dims):
            return dims
        return None
    source = str(spawn.get("usd_path") or "").replace("\\", "/")
    if not source:
        return None
    path = Path(source)
    # Collector configs can retain the workstation path after deployment.
    if not path.is_file() and "/assets/" in source:
        rel_asset = source.split("/assets/", 1)[1]
        env_root = os.environ.get("SENSETWIN_ASSET_ROOT")
        roots = [Path(env_root) / "assets"] if env_root else []
        roots.append(Path(__file__).resolve().parents[4] / "assets")
        for asset_dir in roots:
            cand = asset_dir / rel_asset
            if cand.is_file():
                path = cand
                break
    if path.suffix.lower() != ".usda" or not path.is_file():
        return None
    asset = read_asset(path)
    raw_dims = asset.get("floor_dims_m") or asset.get("dims_m")
    if raw_dims and len(raw_dims) == 3:
        dims = tuple(numeric(609, scale, raw_dims, 3))
        if all(math.isfinite(v) and v > 0 for v in dims):
            return dims
    return None

def tread_at_point(bounds, point, support_dims):
    """Locate a tread in the staircase's local XY frame at the strike time."""
    if not bounds:
        return None
    span = max(hi for _, hi in bounds) - min(lo for lo, _ in bounds)
    if support_dims:
        errors = [abs(extent - span) for extent in support_dims[:2]]
        if not math.isclose(*errors):
            axis = errors.index(min(errors))
            return next((i for i, (lo, hi) in enumerate(bounds) if lo <= point[axis] < hi), None)
    # Some protocols give only longitudinal bounds. Prefer an in-bounds
    # coordinate away from the centreline over a small lateral offset.
    for coordinate in sorted(point[:2], key=abs, reverse=True):
        for i, (lo, hi) in enumerate(bounds):
            if lo <= coordinate < hi:
                return i
    return None

def seam_panels(body):
    """Two load-bearing panel meshes in material-binding order, in support coordinates."""
    panels = []
    for part in body.get('bound_parts', ()):
        mat = material_name(part.get('material'))
        if mat and part.get('bounds_m') and all(old[0] != mat for old in panels):
            panels.append((mat, np.asarray(part['bounds_m'], dtype=float)))
    return panels[:2]

def _poses(body, state, count):
    origin = body.get("center_m", (0., 0., 0.))
    if state is not None and state.ndim == 2 and state.shape[1] >= 7:
        return np.broadcast_to(state[:, :7], (count, 7))
    return np.broadcast_to((*origin, 0., 0., 0., 0.), (count, 7))


def _side(body, panels, channels, world_points):
    points = channels.get("contact_point_support_m")
    q = (1., 0., 0., 0.)
    state = None
    if points is None:
        points = channels.get("contact_point_world_m", world_points)
        q = body.get("rot_wxyz", q)
        state = channels.get("support_state")
    else:
        body = {}
    if points is None:
        return None
    return _classify_points(body, panels, state, points, q)


def _classify_points(body, panels, state, points, q):
    if not len(points):
        return np.empty(0)
    points = np.atleast_2d(points)
    poses = _poses(body, state, len(points))
    boxes = [bounds.ravel() for _, bounds in panels]
    data = np.column_stack((points, poses))
    result = numeric(618, np.concatenate([*boxes, q]), data, len(points)+1)
    return result[1:] if result[0] else None


def seam_fraction(body, channels, world_points):
    panels = seam_panels(body)
    names = [mat for mat, _ in panels] or body.get('panel_materials', ())
    loads = {material_name(key[:-len('_plate_load_n')]): channels[key]
             for key in channels if key.endswith('_plate_load_n')}
    fraction = None
    if len(panels) == 2:
        fraction = _side(body, panels, channels, world_points)
    if len(names) < 2:
        return fraction
    return _weight(loads, names, fraction)


def _weight(loads, names, fraction):
    if not all(m in loads for m in names[:2]):
        return fraction
    a, b = (loads[m] for m in names[:2])
    fallback = 0. if fraction is None else fraction
    data = np.stack(np.broadcast_arrays(a, b, fallback), axis=-1)
    return _load_fraction(data)


def _load_fraction(data):
    if not data.size:
        return np.empty(data.shape[:-1])
    result = numeric(619, [0], data, data.size // 3)
    return result.reshape(data.shape[:-1])


def _seam_panel_interfaces(entries, support_name, bodies):
    """Extract ordered per-panel (material, mu, kd) interfaces for a multi-material support."""
    if not support_name or support_name not in bodies:
        return (), (), ()
    body = bodies[support_name]
    panel_mats = list(body.get('panel_materials') or ())
    if len(panel_mats) < 2:
        return (), (), ()
    _, child_matches = _classify_body_selectors(entries, support_name, bodies)
    bound_parts = body.get('bound_parts') or ()
    part_to_mat = {
        str(bp.get('name', '')).lower(): material_name(bp.get('material'))
        for bp in bound_parts if bp.get('name') and bp.get('material')
    }
    # Map each resolved panel material to its highest-priority matching child selector (supporting globs).
    mat_props: dict[str, dict] = {}
    for child_seg, _, props in child_matches:
        pat = child_seg.lower()
        matched_mats = []
        if pat in part_to_mat:
            matched_mats.append(part_to_mat[pat])
        elif any(ch in pat for ch in '*?['):
            for pname, pmat in part_to_mat.items():
                if fnmatchcase(pname, pat) and pmat not in matched_mats:
                    matched_mats.append(pmat)
        if not matched_mats:
            cmat = material_name(child_seg)
            if cmat:
                matched_mats.append(cmat)
        for cmat in matched_mats:
            if cmat and cmat not in mat_props:
                mat_props[cmat] = props
    if bound_parts:
        bp_order = []
        for bp in bound_parts:
            bm = material_name(bp.get('material'))
            if bm and bm not in bp_order:
                bp_order.append(bm)
        if len(bp_order) >= 2:
            panel_mats = bp_order
    mus = []
    kds = []
    for pm in panel_mats:
        pr = mat_props.get(pm, {})
        mus.append(float(pr['mu']) if _is_finite_number(pr.get('mu')) else resolve_si_material(pm).mu_dynamic)
        kds.append(float(pr['kd']) if _is_finite_number(pr.get('kd')) else None)
    return tuple(panel_mats), tuple(mus), tuple(kds)

def funnel_head(bodies):
    """Gravitational head from the funnel lip to the receiver rim in metres."""
    panels = [v for k, v in bodies.items() if k.startswith('funnel_') and v.get('dims_m') and v.get('center_m')]
    cup = bodies.get('support', {})
    if panels and cup.get('center_m') and cup.get('dims_m'):
        data = [(*v["center_m"], *v["dims_m"],
                 *(v.get("rot_wxyz") or (1., 0., 0., 0.)))
                for v in (cup, *panels)]
        return float(numeric(620, [0], data, 1)[0])
    return None

def bearing_radius(body, mass, bearing):
    dims = body.get("journal_dims_m")
    if dims:
        minor, middle, _ = sorted(dims)
        return float(numeric(628, [.5], [minor, middle], 1)[0])
    return float(numeric(629, [bearing.density_kg_m3], [mass], 1)[0])
