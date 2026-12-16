"""Ray casting, poses and diagnostic colors shared by optical touch and depth."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import warp as wp

from sensetwin.sim.backends import resolve_symbol


def _turbo_colormap(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    stops = np.array(
        [
            [48, 18, 59],
            [70, 107, 227],
            [40, 188, 235],
            [50, 242, 152],
            [164, 252, 60],
            [238, 207, 58],
            [251, 126, 33],
            [208, 47, 5],
            [122, 4, 3],
        ],
        dtype=np.float32,
    )
    t = x * (len(stops) - 1)
    i0 = np.floor(t).astype(np.int32)
    i1 = np.minimum(i0 + 1, len(stops) - 1)
    f = (t - i0)[..., None]
    rgb = stops[i0] * (1.0 - f) + stops[i1] * f
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _quat_xyzw_to_mat3(q: np.ndarray) -> np.ndarray:
    x, y, z, w = [float(v) for v in q]
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _cast_newton_rays(
    model: Any, state: Any, origins_np: np.ndarray, dirs_np: np.ndarray, device: str = "cuda:0"
) -> np.ndarray:
    """Refit Newton shape BVH to live state and cast N rays; returns float32 hit distance (-1 on miss)."""
    if model.bvh_shapes is None:
        model.bvh_build_shapes(state)
    else:
        model.bvh_refit_shapes(state)
    intersect_ray = resolve_symbol("intersect_ray")[0]
    n = len(origins_np)
    o_wp = wp.array(origins_np.astype(np.float32), dtype=wp.vec3, device=device)
    d_wp = wp.array(dirs_np.astype(np.float32), dtype=wp.vec3, device=device)
    w_wp = wp.zeros(n, dtype=wp.int32, device=device)
    dist_wp = wp.full(n, -1.0, dtype=wp.float32, device=device)
    intersect_ray(model, ray_origins=o_wp, ray_directions=d_wp, ray_worlds=w_wp, out_dist=dist_wp)
    return dist_wp.numpy()
