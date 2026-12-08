"""Receiver vessel, seam and fixture geometry."""
from __future__ import annotations

import math
import numpy as np
import os
from ..material.si.catalog import resolve_si_material
from .usd.usda_read import read_asset
from fnmatch import fnmatchcase
from pathlib import Path
from scipy.spatial.transform import Rotation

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
        dims = tuple(float(x) * abs(float(s)) for x, s in zip(size, scale))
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
        dims = tuple(float(v) * abs(float(s)) for v, s in zip(raw_dims, scale))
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
            axis = int(np.argmin(errors))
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

def seam_fraction(body, channels, world_points):
    panels = seam_panels(body)
    names = [mat for mat, _ in panels] or body.get('panel_materials', ())
    loads = {material_name(key[:-len('_plate_load_n')]): np.maximum(0., channels[key])
             for key in channels if key.endswith('_plate_load_n')}
    fraction = None
    if len(panels) == 2:
        lo, hi = (bounds for _, bounds in panels)
        direction = hi.mean(axis=0)-lo.mean(axis=0)
        direction[2] = 0
        norm = np.linalg.norm(direction)
        if norm:
            direction /= norm
            edge = .5*(np.where(direction >= 0, lo[1], lo[0]) +
                       np.where(direction >= 0, hi[0], hi[1]))
            points = channels.get('contact_point_support_m')
            world_points = channels.get('contact_point_world_m', world_points)
            if points is None and world_points is not None:
                from scipy.spatial.transform import Rotation
                origin = body.get('center_m', (0., 0., 0.))
                q = np.roll(body.get('rot_wxyz', (1., 0., 0., 0.)), -1)
                state = channels.get('support_state')
                if state is not None and state.ndim == 2 and state.shape[1] >= 7:
                    origin = state[:, :3]
                    recorded = state[:, 3:7]  # pose packets store XYZW
                    q = np.where(np.linalg.norm(recorded, axis=1)[:, None] > 0, recorded, q)
                points = Rotation.from_quat(q).inv().apply(world_points-origin)
            if points is not None:
                fraction = ((points-edge) @ direction >= 0.).astype(float)
    if len(names) >= 2 and all(m in loads for m in names[:2]):
        a, b = (loads[m] for m in names[:2])
        fraction = np.divide(b, a+b, out=(np.zeros_like(b) if fraction is None else fraction), where=a+b > 0)
    return fraction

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
        def _world_z_top(body):
            cx, cy, cz = body['center_m']
            dx, dy, dz = body['dims_m']
            hx, hy, hz = dx / 2.0, dy / 2.0, dz / 2.0
            rot = body.get('rot_wxyz')
            if rot is not None:
                w, x, y, z = rot
                norm = math.sqrt(w * w + x * x + y * y + z * z)
                if norm > 0:
                    rmat = Rotation.from_quat([x / norm, y / norm, z / norm, w / norm]).as_matrix()
                    half_z = abs(rmat[2, 0]) * hx + abs(rmat[2, 1]) * hy + abs(rmat[2, 2]) * hz
                    return cz + half_z
            return cz + hz

        lip = max(_world_z_top(v) for v in panels)
        rim = _world_z_top(cup)
        return max(0.0, lip - rim)
    return None

def bearing_radius(body, mass, bearing):
    dims = body.get("journal_dims_m")
    if dims:
        minor, middle, _ = sorted(dims)
        return math.sqrt(minor * middle) / 2.0
    return (3.0 * mass / (4.0 * math.pi * bearing.density_kg_m3)) ** (1.0 / 3.0)
