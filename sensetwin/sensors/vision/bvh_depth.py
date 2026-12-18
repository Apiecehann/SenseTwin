"""Fast Newton 1.6 GPU BVH + USD Visual-Mesh metric ray-distance depth for OVRTX & multi-view RGB-D cameras.

Breaks the OVRTX-vs-Depth deadlock with pixel-exact visual-to-geometry alignment:
  1. Dynamic bodies (robot links, grippers, OpenViTac XenseWS / GelSight housings, cubes, plates) are traced
     through Newton 1.6's GPU shape BVH (`model.bvh_refit_shapes`) using a visibility-filtered Warp kernel
     that skips `ShapeFlags.SITE` markers (e.g. Robotiq `pinch` sphere), non-`VISIBLE` collision proxies
     (`pad`, `silicone_pad`, `*_1` convex hulls), and any USD prim hidden or inheriting `proxy`/`guide` purpose.
  2. Static visual-only USD scenery meshes are extracted per environment: homogeneous environments share one
     env-local `wp.Mesh` prototype (zero extra VRAM), while heterogeneous environments automatically build
     distinct per-env `wp.Mesh` prototypes indexed by `world_id` (zero cross-env leak or wrong cloning!).
  3. Near/far clipping follows USD perspective axial-Z (`z = ray_dist * cos(theta)`), and optionally applies
     calibrated Intel RealSense D405 / D435i / D455 stereo depth physics (`depth_profile`).
"""
from __future__ import annotations

import hashlib
import logging
import math
import re
import threading
from typing import Any

import numpy as np
import warp as wp

from sensetwin.sim.backends import resolve_symbol
from sensetwin.sensors.vision.bvh_ray_cache import (
    DeviceRayCache,
    download_depth,
    launch_depth_epilogue,
    launch_pose_rays,
    ray_cache_key,
    validate_ray_cache,
)
from sensetwin.sensors.vision.lens import LensModel
from sensetwin.sensors.vision.rays import ray_grid

__all__ = ["BvhDepthCaster", "cast_bvh_depth", "get_bvh_caster", "invalidate_bvh_depth"]

_CASTER_SINGLETON: "BvhDepthCaster | None" = None
_DEVICE_RAY_CAST_LOCK = threading.Lock()
_ENV_PATH_RE = re.compile(r"^/World/envs/env_(\d+)(/.*)$")


def _quat_xyzw_to_rotmat(q: np.ndarray) -> np.ndarray:
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n > 1e-12:
        x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def _get_visible_ray_kernel():
    kernel = getattr(_get_visible_ray_kernel, "_kernel", None)
    if kernel is not None:
        return kernel

    from newton._src.core import MAXVAL
    from newton._src.geometry.raycast import (
        GeoType,
        map_ray_to_local,
        ray_intersect_mesh,
        ray_intersect_shape,
    )

    @wp.kernel(enable_backward=False, module="unique", module_options={"fast_math": True})
    def _visible_bvh_ray_kernel(
        bvh_id: wp.uint64,
        bvh_shapes_group_roots: wp.array[wp.int32],
        bvh_shape_enabled: wp.array[wp.uint32],
        shape_render_mask: wp.array[wp.uint8],
        shape_transform_world: wp.array[wp.transform],
        shape_type: wp.array[int],
        shape_scale: wp.array[wp.vec3],
        shape_source_ptr: wp.array[wp.uint64],
        env_static_mesh_ids: wp.array[wp.uint64],
        env_origins: wp.array[wp.vec3],
        has_static_global: wp.int32,
        static_global_id: wp.uint64,
        ray_origin: wp.array[wp.vec3],
        ray_direction: wp.array[wp.vec3],
        ray_world: wp.array[wp.int32],
        out_d: wp.array[float],
    ):
        rayid = wp.tid()
        origin = ray_origin[rayid]
        direction = ray_direction[rayid]
        world_id = ray_world[rayid]
        min_dist = float(MAXVAL)
        found = wp.int32(0)

        # 1. Dynamic / registered Newton visual shapes (filtered by VISIBLE & !SITE & USD visibility/purpose)
        for i in range(2):
            groupid = ray_world[rayid] if i == 0 else bvh_shapes_group_roots.shape[0] - 1
            bvh_root = bvh_shapes_group_roots[groupid]
            if bvh_root < 0:
                continue
            query = wp.bvh_query_ray(bvh_id, origin, direction, bvh_root)
            bvh_shape_id = wp.int32(0)
            while wp.bvh_query_next(query, bvh_shape_id, min_dist):
                shape_id = wp.int32(bvh_shape_enabled[bvh_shape_id])
                if shape_render_mask[shape_id] == wp.uint8(0):
                    continue
                geom_type = shape_type[shape_id]
                if geom_type == GeoType.MESH or geom_type == GeoType.CONVEX_MESH or geom_type == GeoType.HFIELD:
                    geom_to_world = shape_transform_world[shape_id]
                    ray_o_loc, ray_d_loc = map_ray_to_local(
                        geom_to_world, origin, direction, shape_scale[shape_id]
                    )
                    hit_dist, _hn, _u, _v, _face = ray_intersect_mesh(
                        ray_o_loc,
                        ray_d_loc,
                        shape_scale[shape_id],
                        shape_source_ptr[shape_id],
                        False,
                        min_dist,
                    )
                else:
                    hit_dist, _hn = ray_intersect_shape(
                        shape_transform_world[shape_id],
                        shape_scale[shape_id],
                        geom_type,
                        origin,
                        direction,
                        False,
                    )
                if hit_dist >= 0.0 and hit_dist < min_dist:
                    min_dist = hit_dist
                    found = wp.int32(1)

        # 2a. Per-env static USD scenery mesh (homogeneous envs share one wp.Mesh id; heterogeneous envs have their own!)
        if world_id >= 0 and world_id < env_static_mesh_ids.shape[0]:
            loc_id = env_static_mesh_ids[world_id]
            if loc_id != wp.uint64(0):
                env_o = wp.vec3(0.0, 0.0, 0.0)
                if world_id < env_origins.shape[0]:
                    env_o = env_origins[world_id]
                mq_loc = wp.mesh_query_ray(loc_id, origin - env_o, direction, min_dist)
                if mq_loc.result and mq_loc.t >= 0.0 and mq_loc.t < min_dist:
                    min_dist = mq_loc.t
                    found = wp.int32(1)

        # 2b. Global static USD scenery mesh outside /World/envs/env_* (if any)
        if has_static_global != wp.int32(0):
            mq_glb = wp.mesh_query_ray(static_global_id, origin, direction, min_dist)
            if mq_glb.result and mq_glb.t >= 0.0 and mq_glb.t < min_dist:
                min_dist = mq_glb.t
                found = wp.int32(1)

        out_d[rayid] = wp.where(found != 0, min_dist, -1.0)

    _get_visible_ray_kernel._kernel = _visible_bvh_ray_kernel
    return _visible_bvh_ray_kernel


def _unit_cube_tris(size: float) -> tuple[np.ndarray, np.ndarray]:
    hs = 0.5 * float(size)
    verts = np.array(
        [
            [-hs, -hs, -hs], [hs, -hs, -hs], [hs, hs, -hs], [-hs, hs, -hs],
            [-hs, -hs, hs], [hs, -hs, hs], [hs, hs, hs], [-hs, hs, hs],
        ],
        dtype=np.float64,
    )
    tris = np.array(
        [
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [1, 2, 6], [1, 6, 5],
            [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int32,
    )
    return verts, tris


def _cylinder_tris(radius: float, height: float, axis: str = "Z", segs: int = 24) -> tuple[np.ndarray, np.ndarray]:
    ang = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    hh = 0.5 * float(height)
    r = float(radius)
    bot = np.stack([r * ca, r * sa, np.full(segs, -hh)], axis=-1)
    top = np.stack([r * ca, r * sa, np.full(segs, hh)], axis=-1)
    centers = np.array([[0.0, 0.0, -hh], [0.0, 0.0, hh]], dtype=np.float64)
    verts = np.vstack([bot, top, centers])
    if axis == "X":
        verts = verts[:, [2, 0, 1]]
    elif axis == "Y":
        verts = verts[:, [1, 2, 0]]
    tris = []
    cb, ct = 2 * segs, 2 * segs + 1
    for i in range(segs):
        j = (i + 1) % segs
        tris.append([i, j, segs + j])
        tris.append([i, segs + j, segs + i])
        tris.append([cb, j, i])
        tris.append([ct, segs + i, segs + j])
    return verts, np.asarray(tris, dtype=np.int32)


def _sphere_tris(radius: float, stacks: int = 10, slices: int = 18) -> tuple[np.ndarray, np.ndarray]:
    r = float(radius)
    verts = [[0.0, 0.0, r]]
    for i in range(1, stacks):
        phi = math.pi * i / stacks
        sp, cp = math.sin(phi), math.cos(phi)
        for j in range(slices):
            th = 2.0 * math.pi * j / slices
            verts.append([r * sp * math.cos(th), r * sp * math.sin(th), r * cp])
    verts.append([0.0, 0.0, -r])
    tris = []
    for j in range(slices):
        tris.append([0, 1 + j, 1 + (j + 1) % slices])
    for i in range(stacks - 2):
        r0 = 1 + i * slices
        r1 = r0 + slices
        for j in range(slices):
            jn = (j + 1) % slices
            tris.append([r0 + j, r1 + j, r1 + jn])
            tris.append([r0 + j, r1 + jn, r0 + jn])
    south = len(verts) - 1
    rl = 1 + (stacks - 2) * slices
    for j in range(slices):
        tris.append([south, rl + (j + 1) % slices, rl + j])
    return np.asarray(verts, dtype=np.float64), np.asarray(tris, dtype=np.int32)


def _triangulate_usd_gprim(
    prim: Any, *, strict: bool = False,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return local `(verts (V,3) float64, tris (F,3) int32)` for a visible USD Gprim, or `None`."""
    from pxr import UsdGeom

    if prim.IsA(UsdGeom.Mesh):
        mesh = UsdGeom.Mesh(prim)
        pts = mesh.GetPointsAttr().Get()
        counts = mesh.GetFaceVertexCountsAttr().Get()
        idxs = mesh.GetFaceVertexIndicesAttr().Get()
        if not pts or not counts or not idxs:
            if strict:
                raise ValueError(
                    f"USD mesh {prim.GetPath()} has no points or face arrays"
                )
            return None
        verts = np.asarray(pts, dtype=np.float64)
        c_arr = np.asarray(counts, dtype=np.int32)
        i_arr = np.asarray(idxs, dtype=np.int32)
        if np.all(c_arr == 3):
            tris = i_arr.reshape(-1, 3)
        elif np.all(c_arr == 4):
            q = i_arr.reshape(-1, 4)
            tris = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]], axis=0)
        else:
            t_list = []
            off = 0
            for c in c_arr:
                if c >= 3:
                    v0 = i_arr[off]
                    for k in range(1, c - 1):
                        t_list.append((v0, i_arr[off + k], i_arr[off + k + 1]))
                off += int(c)
            if not t_list:
                if strict:
                    raise ValueError(
                        f"USD mesh {prim.GetPath()} has no triangles"
                    )
                return None
            tris = np.asarray(t_list, dtype=np.int32)
        return verts, tris

    if prim.IsA(UsdGeom.Cube):
        sz = UsdGeom.Cube(prim).GetSizeAttr().Get()
        return _unit_cube_tris(2.0 if sz is None else float(sz))

    if prim.IsA(UsdGeom.Cylinder):
        cyl = UsdGeom.Cylinder(prim)
        r = cyl.GetRadiusAttr().Get()
        h = cyl.GetHeightAttr().Get()
        ax = cyl.GetAxisAttr().Get()
        return _cylinder_tris(1.0 if r is None else float(r), 2.0 if h is None else float(h), str(ax or "Z"))

    if prim.IsA(UsdGeom.Sphere):
        r = UsdGeom.Sphere(prim).GetRadiusAttr().Get()
        return _sphere_tris(1.0 if r is None else float(r))

    return None


def _gprim_geom_sig(prim: Any) -> tuple:
    from pxr import UsdGeom

    tname = prim.GetTypeName()
    if prim.IsA(UsdGeom.Cube):
        sz = UsdGeom.Cube(prim).GetSizeAttr().Get()
        return (tname, round(2.0 if sz is None else float(sz), 6))
    if prim.IsA(UsdGeom.Cylinder):
        c = UsdGeom.Cylinder(prim)
        return (
            tname,
            round(float(c.GetRadiusAttr().Get() or 1.0), 6),
            round(float(c.GetHeightAttr().Get() or 2.0), 6),
            str(c.GetAxisAttr().Get() or "Z"),
        )
    if prim.IsA(UsdGeom.Sphere):
        return (tname, round(float(UsdGeom.Sphere(prim).GetRadiusAttr().Get() or 1.0), 6))
    if prim.IsA(UsdGeom.Mesh):
        m = UsdGeom.Mesh(prim)
        ext = m.GetExtentAttr().Get()
        pts = m.GetPointsAttr().Get()
        n_pts = len(pts) if pts else 0
        if ext and len(ext) == 2:
            return (
                tname,
                n_pts,
                tuple(round(float(v), 5) for v in ext[0]),
                tuple(round(float(v), 5) for v in ext[1]),
            )
        return (tname, n_pts)
    return (tname,)


def _simulation_stage() -> Any | None:
    from isaaclab.sim import SimulationContext

    sim = SimulationContext.instance()
    return getattr(sim, "stage", None)


def _current_stage() -> Any | None:
    from isaaclab.sim.utils.stage import get_current_stage

    return get_current_stage()


def _symbol_stage() -> Any | None:
    return resolve_symbol("get_current_stage")[0]()


def _load_stage(loader) -> tuple[Any | None, Exception | None]:
    try:
        return loader(), None
    except Exception as exc:
        return None, exc


def _discover_live_stage() -> tuple[Any | None, Exception | None]:
    error = None
    for loader in (_simulation_stage, _current_stage, _symbol_stage):
        stage, error = _load_stage(loader)
        if stage is not None:
            return stage, error
    return None, error


def _missing_stage(strict: bool, error: Exception | None) -> None:
    if not strict:
        return None
    if error is not None:
        raise RuntimeError("live USD stage discovery failed") from error
    raise RuntimeError(
        "live USD stage is required when USD visuals are enabled"
    )


def _get_live_usd_stage(*, strict: bool = False) -> Any | None:
    stage, error = _discover_live_stage()
    if stage is not None:
        return stage
    return _missing_stage(strict, error)


class BvhDepthCaster:
    """Cache visibility, static USD meshes, calibrated rays and BVH refits."""

    def __init__(self) -> None:
        self._intersect_ray = None
        self._model_id: int | None = None
        self._last_step: int = -1
        self._vis_cache_key: tuple | None = None
        self._shape_render_mask_wp: wp.array | None = None
        self._static_mesh: wp.Mesh | None = None
        self._static_mesh_local: wp.Mesh | None = None
        self._env_static_prototypes: list[
            tuple[wp.Mesh, wp.array, wp.array]
        ] = []
        self._env_static_mesh_ids_wp: wp.array | None = None
        self._static_mesh_global: wp.Mesh | None = None
        self._static_pts_global_wp: wp.array | None = None
        self._static_idx_global_wp: wp.array | None = None
        self._env_origins_wp: wp.array | None = None
        self._ray_cache: dict[
            tuple, tuple[np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        self._device_ray_cache: DeviceRayCache | None = None

    def invalidate_dynamic(self) -> None:
        """Force dynamic Newton BVH refit on the next cast (even within the same physics step after a reset/teleport)."""
        self._last_step = -1

    def invalidate(self) -> None:
        """Rebuild dynamic BVH, visibility and static USD scenery next cast."""
        self._last_step = -1
        self._vis_cache_key = None
        self._shape_render_mask_wp = None
        self._static_mesh = None
        self._static_mesh_local = None
        self._env_static_prototypes = []
        self._env_static_mesh_ids_wp = None
        self._static_mesh_global = None
        self._static_pts_global_wp = None
        self._static_idx_global_wp = None
        self._env_origins_wp = None
        self._device_ray_cache = None

    def _ensure_bvh(self, model, state, step_id: int | None = None) -> None:
        mid = id(model)
        if model.bvh_shapes is None or self._model_id != mid:
            model.bvh_build_shapes(state)
            self._model_id = mid
            self._vis_cache_key = None
            self._last_step = -1 if step_id is None else int(step_id)
        elif step_id is None or int(step_id) != self._last_step:
            model.bvh_refit_shapes(state)
            if step_id is not None:
                self._last_step = int(step_id)

    def _ensure_visibility_and_static_mesh(
        self,
        model,
        stage: Any | None,
        num_envs: int = 1,
        *,
        strict: bool = False,
    ) -> None:
        n_shapes = int(model.shape_body.shape[0])
        stage_id = id(stage) if stage is not None else 0
        E = max(1, int(num_envs))

        shape_labels = [
            str(s) for s in (getattr(model, "shape_label", None) or getattr(model, "shape_key", []) or [])
        ]
        body_labels = [
            str(b) for b in (getattr(model, "body_label", None) or getattr(model, "body_key", []) or [])
        ]
        newton_shape_set = {p for p in shape_labels if p.startswith("/")}
        body_prefixes = tuple(sorted({b for b in body_labels if b.startswith("/")}))

        env_origins = np.zeros((E, 3), dtype=np.float32)
        per_env_entries: list[list[tuple[str, Any, np.ndarray, tuple]]] = [[] for _ in range(E)]
        global_entries: list[tuple[str, Any, np.ndarray, tuple]] = []
        env_hashes: list[str] = [""] * E
        global_hash = ""
        vis_sig = ""

        if stage is not None:
            try:
                from pxr import UsdGeom

                xform_cache = UsdGeom.XformCache()
                for e_idx in range(E):
                    ep = stage.GetPrimAtPath(f"/World/envs/env_{e_idx}")
                    if ep and ep.IsValid():
                        em = xform_cache.GetLocalToWorldTransform(ep)
                        env_origins[e_idx] = (float(em[3][0]), float(em[3][1]), float(em[3][2]))

                # Fast visibility/purpose digest of Newton dynamic shapes
                vis_bits: list[str] = []
                for sid, spath in enumerate(shape_labels):
                    if sid >= n_shapes or not spath.startswith("/"):
                        continue
                    prim = stage.GetPrimAtPath(spath)
                    if prim and prim.IsValid():
                        img = UsdGeom.Imageable(prim)
                        if str(img.ComputeVisibility()) == "invisible" or str(img.ComputePurpose()) in ("guide", "proxy"):
                            vis_bits.append(str(sid))
                vis_sig = hashlib.blake2b(",".join(vis_bits).encode("utf-8"), digest_size=8).hexdigest()

                # Collect visible non-guide/non-proxy static Gprims across ALL environments & global scope
                for prim in stage.Traverse():
                    if not prim.IsA(UsdGeom.Gprim):
                        continue
                    p_str = str(prim.GetPath())
                    if p_str in newton_shape_set:
                        continue
                    if any(p_str == bp or p_str.startswith(bp + "/") for bp in body_prefixes):
                        continue
                    img = UsdGeom.Imageable(prim)
                    if str(img.ComputeVisibility()) == "invisible":
                        continue
                    # Use ComputePurpose() so parent Xform purpose=proxy/guide is properly inherited!
                    if str(img.ComputePurpose()) in ("guide", "proxy"):
                        continue
                    xf_m = xform_cache.GetLocalToWorldTransform(prim)
                    xf = np.array([[float(xf_m[r][c]) for c in range(4)] for r in range(4)], dtype=np.float64)
                    gsig = _gprim_geom_sig(prim)
                    m_env = _ENV_PATH_RE.match(p_str)
                    if m_env is not None:
                        e_idx = int(m_env.group(1))
                        if 0 <= e_idx < E:
                            rel_p = m_env.group(2)
                            xf_loc = xf.copy()
                            xf_loc[3, :3] -= env_origins[e_idx].astype(np.float64)
                            per_env_entries[e_idx].append((rel_p, prim, xf_loc, gsig))
                    else:
                        global_entries.append((p_str, prim, xf, gsig))

                for e_idx in range(E):
                    h = hashlib.blake2b(digest_size=12)
                    for rel_p, _pr, xf_loc, gsig in sorted(per_env_entries[e_idx], key=lambda x: x[0]):
                        h.update(rel_p.encode("utf-8"))
                        h.update(repr(gsig).encode("utf-8"))
                        h.update(np.round(xf_loc, 5).astype(np.float32).tobytes())
                    env_hashes[e_idx] = h.hexdigest()

                hg = hashlib.blake2b(digest_size=12)
                for p_str, _pr, xf, gsig in sorted(global_entries, key=lambda x: x[0]):
                    hg.update(p_str.encode("utf-8"))
                    hg.update(repr(gsig).encode("utf-8"))
                    hg.update(np.round(xf, 5).astype(np.float32).tobytes())
                global_hash = hg.hexdigest()
            except Exception:
                if strict:
                    raise
                env_hashes = [""] * E
                global_hash = ""

        key = (
            id(model),
            n_shapes,
            stage_id,
            E,
            vis_sig,
            tuple(env_hashes),
            global_hash,
            tuple(np.round(env_origins.reshape(-1), 5).tolist()),
        )
        if self._vis_cache_key == key and self._shape_render_mask_wp is not None:
            return

        dev = str(model.device)
        # 1. Shape visibility mask: VISIBLE (bit 0) and NOT SITE (bit 3)
        if hasattr(model, "shape_flags") and model.shape_flags is not None:
            flags = model.shape_flags.numpy()
            mask = ((flags & 1) != 0) & ((flags & 8) == 0)
        else:
            mask = np.ones((n_shapes,), dtype=bool)

        env_prototypes: list[tuple[wp.Mesh, wp.array, wp.array]] = []
        env_mesh_ids = np.zeros((E,), dtype=np.uint64)
        static_mesh_global = None
        static_pts_global_wp = None
        static_idx_global_wp = None

        if stage is not None:
            try:
                from pxr import UsdGeom

                # Cross-check every Newton shape against USD live visibility & inherited purpose
                for sid, spath in enumerate(shape_labels):
                    if sid >= n_shapes or not mask[sid] or not spath.startswith("/"):
                        continue
                    prim = stage.GetPrimAtPath(spath)
                    if prim and prim.IsValid():
                        img = UsdGeom.Imageable(prim)
                        if str(img.ComputeVisibility()) == "invisible":
                            mask[sid] = False
                            continue
                        if str(img.ComputePurpose()) in ("guide", "proxy"):
                            mask[sid] = False

                # Build one wp.Mesh per unique per-env geometry hash (homogeneous clones share 1 prototype!)
                hash_to_mesh_id: dict[str, int] = {}
                for e_idx in range(E):
                    entries = per_env_entries[e_idx]
                    if not entries:
                        env_mesh_ids[e_idx] = 0
                        continue
                    eh = env_hashes[e_idx]
                    if eh in hash_to_mesh_id:
                        env_mesh_ids[e_idx] = hash_to_mesh_id[eh]
                        continue
                    loc_v: list[np.ndarray] = []
                    loc_f: list[np.ndarray] = []
                    loc_off = 0
                    for _rel_p, prim, xf_loc, _gsig in entries:
                        geom = _triangulate_usd_gprim(prim, strict=strict)
                        if geom is None:
                            continue
                        verts_l, tris_l = geom
                        if verts_l.shape[0] == 0 or tris_l.shape[0] == 0:
                            continue
                        # USD Gf.Matrix4d uses row-vector multiplication: p_env = [x, y, z, 1] @ M_loc
                        verts_e = verts_l @ xf_loc[:3, :3] + xf_loc[3:4, :3]
                        loc_v.append(verts_e.astype(np.float32))
                        loc_f.append((tris_l + loc_off).astype(np.int32))
                        loc_off += int(verts_l.shape[0])
                    if loc_v:
                        v_cat = np.concatenate(loc_v, axis=0)
                        f_cat = np.concatenate(loc_f, axis=0).reshape(-1)
                        pts_wp = wp.array(v_cat, dtype=wp.vec3, device=dev)
                        idx_wp = wp.array(f_cat, dtype=wp.int32, device=dev)
                        mesh_obj = wp.Mesh(points=pts_wp, indices=idx_wp)
                        env_prototypes.append((mesh_obj, pts_wp, idx_wp))
                        mid = int(mesh_obj.id)
                        hash_to_mesh_id[eh] = mid
                        env_mesh_ids[e_idx] = mid
                    else:
                        hash_to_mesh_id[eh] = 0
                        env_mesh_ids[e_idx] = 0

                if global_entries:
                    glb_v: list[np.ndarray] = []
                    glb_f: list[np.ndarray] = []
                    glb_off = 0
                    for _p_str, prim, xf, _gsig in global_entries:
                        geom = _triangulate_usd_gprim(prim, strict=strict)
                        if geom is None:
                            continue
                        verts_l, tris_l = geom
                        if verts_l.shape[0] == 0 or tris_l.shape[0] == 0:
                            continue
                        verts_w = verts_l @ xf[:3, :3] + xf[3:4, :3]
                        glb_v.append(verts_w.astype(np.float32))
                        glb_f.append((tris_l + glb_off).astype(np.int32))
                        glb_off += int(verts_l.shape[0])
                    if glb_v:
                        v_cat = np.concatenate(glb_v, axis=0)
                        f_cat = np.concatenate(glb_f, axis=0).reshape(-1)
                        static_pts_global_wp = wp.array(v_cat, dtype=wp.vec3, device=dev)
                        static_idx_global_wp = wp.array(f_cat, dtype=wp.int32, device=dev)
                        static_mesh_global = wp.Mesh(points=static_pts_global_wp, indices=static_idx_global_wp)
            except Exception as exc:
                if strict:
                    raise
                import logging

                logging.getLogger(__name__).warning("bvh_depth USD visual extraction fallback: %s", exc)
                env_prototypes = []
                env_mesh_ids = np.zeros((E,), dtype=np.uint64)
                static_mesh_global = None
                static_pts_global_wp = None
                static_idx_global_wp = None

        self._shape_render_mask_wp = wp.array(mask.astype(np.uint8), dtype=wp.uint8, device=dev)
        self._env_static_prototypes = env_prototypes
        self._env_static_mesh_ids_wp = wp.array(env_mesh_ids, dtype=wp.uint64, device=dev)
        self._static_mesh_local = env_prototypes[0][0] if env_prototypes else None
        self._static_mesh_global = static_mesh_global
        self._static_pts_global_wp = static_pts_global_wp
        self._static_idx_global_wp = static_idx_global_wp
        self._static_mesh = self._static_mesh_local if self._static_mesh_local is not None else static_mesh_global
        self._env_origins_wp = wp.array(env_origins, dtype=wp.vec3, device=dev)
        self._vis_cache_key = key

    def _camera_rays(self, lens: LensModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Use full canonical representation of LensModel (includes mode, size, focal, aperture, cx/cy, distortion, max_angle)
        key = (repr(lens),)
        cached = self._ray_cache.get(key)
        if cached is not None:
            return cached
        grid = ray_grid(lens)
        # Convert rays.py (+Z forward) to OpenGL camera convention (-Z forward, +Y up, +X right)
        o_cam = (np.asarray(grid.origins, dtype=np.float32) * np.array([1.0, 1.0, -1.0], dtype=np.float32)).reshape(-1, 3)
        d_cam = (np.asarray(grid.directions, dtype=np.float32) * np.array([1.0, 1.0, -1.0], dtype=np.float32)).reshape(-1, 3)
        norms = np.linalg.norm(d_cam, axis=-1, keepdims=True)
        d_cam = d_cam / np.maximum(norms, 1e-8)
        inside = np.asarray(grid.inside, dtype=bool)
        self._ray_cache[key] = (o_cam, d_cam, inside)
        return o_cam, d_cam, inside

    def _device_rays(
        self,
        lens: LensModel,
        poses: np.ndarray,
        near_m: float,
        far_m: float,
        model,
        stage,
    ) -> DeviceRayCache:
        o_cam, d_cam, inside = self._camera_rays(lens)
        key = ray_cache_key(
            repr(lens), near_m, far_m, len(poses),
            id(stage) if stage is not None else 0,
            self._vis_cache_key, str(model.device),
        )
        cached = self._device_ray_cache
        if cached is None or cached.key != key:
            cached = DeviceRayCache.build(
                key=key,
                origin_cam=o_cam,
                direction_cam=d_cam,
                inside=inside,
                near_m=near_m,
                env_count=len(poses),
                height=int(lens.height),
                width=int(lens.width),
                device=str(model.device),
            )
            self._device_ray_cache = cached
        return cached

    def _trace(
        self,
        model,
        origins: wp.array,
        directions: wp.array,
        worlds: wp.array,
        distance: wp.array,
        count: int,
        env_count: int,
        stream,
        strict: bool = False,
    ) -> None:
        dev = str(model.device)
        if not self._can_trace(model):
            if strict:
                raise RuntimeError(
                    "visibility-filtered BVH trace is unavailable"
                )
            self._fallback_intersect(model, origins, directions, worlds,
                                     distance, stream)
            return
        env_ids, env_origins = self._trace_env_arrays(
            env_count, dev, strict=strict,
        )
        global_id = self._global_mesh_id()
        wp.launch(
            kernel=_get_visible_ray_kernel(),
            dim=count,
            inputs=[
                model.bvh_shapes.id,
                model.bvh_shapes_group_roots,
                model.bvh_shape_enabled,
                self._shape_render_mask_wp,
                model.bvh_shape_world_transforms,
                model.shape_type,
                model.shape_scale,
                model.shape_source_ptr,
                env_ids,
                env_origins,
                int(global_id != 0),
                wp.uint64(global_id),
                origins,
                directions,
                worlds,
            ],
            outputs=[distance],
            device=dev,
            stream=stream,
        )

    def _trace_env_arrays(
        self, env_count: int, dev: str, *, strict: bool = False,
    ):
        env_ids = _trace_array(
            self._env_static_mesh_ids_wp, wp.uint64, env_count, dev,
            strict, "static scene mesh ids",
        )
        env_origins = _trace_array(
            self._env_origins_wp, wp.vec3, env_count, dev,
            strict, "static scene environment origins",
        )
        return env_ids, env_origins

    def _can_trace(self, model) -> bool:
        return (
            self._shape_render_mask_wp is not None
            and hasattr(model, "bvh_shape_world_transforms")
        )

    def _fallback_intersect(self, model, origins, directions, worlds,
                            distance, stream) -> None:
        if self._intersect_ray is None:
            self._intersect_ray = resolve_symbol("intersect_ray")[0]
        if stream is None:
            self._intersect_ray(model, ray_origins=origins,
                                ray_directions=directions,
                                ray_worlds=worlds, out_dist=distance)
            return
        with wp.ScopedStream(stream, sync_enter=False):
            self._intersect_ray(model, ray_origins=origins,
                                ray_directions=directions,
                                ray_worlds=worlds, out_dist=distance)

    def _global_mesh_id(self) -> int:
        if self._static_mesh_global is None:
            return 0
        return int(self._static_mesh_global.id)

    def _cast_device(self, lens, poses, single, near_m, far_m,
                     model, stage) -> np.ndarray:
        with _DEVICE_RAY_CAST_LOCK:
            cache = self._device_rays(
                lens, poses, near_m, far_m, model, stage,
            )
            validate_ray_cache(cache, len(poses), lens.height * lens.width)
            stream = launch_pose_rays(cache, poses)
            self._trace(
                model, cache.origin_world, cache.direction_world,
                cache.world, cache.distance, cache.distance.shape[0],
                cache.env_count, stream, strict=True,
            )
            launch_depth_epilogue(cache, far_m, stream)
            return download_depth(cache, stream, single)

    def _cast_pinhole(self, lens, poses, single, near_m, far_m,
                      step_id, model, state, stage,
                      use_usd_visuals) -> np.ndarray:
        try:
            self._require_accelerator(model)
            live_stage = _live_stage(
                stage, use_usd_visuals, strict=True,
            )
            self._prepare_cast(model, state, live_stage, len(poses), step_id,
                                strict=True)
            return self._cast_device(lens, poses, single, near_m, far_m,
                                      model, live_stage)
        except Exception as exc:
            raise RuntimeError(
                "BVH Device ray path failed "
                f"(lens={lens.mode}, size={lens.width}x{lens.height}, "
                f"envs={len(poses)}, device={model.device}, "
                f"near={near_m}, far={far_m})"
            ) from exc

    @staticmethod
    def _require_accelerator(model) -> None:
        if str(model.device).split(":", 1)[0].lower() == "cpu":
            raise RuntimeError(
                "pinhole Device rays require an accelerator; "
                "use_device_rays=False explicitly selects the CPU reference"
            )

    def _cast_legacy(self, lens, poses, single, near_m, far_m,
                     model) -> np.ndarray:
        H, W = int(lens.height), int(lens.width)
        o_cam, d_cam, inside = self._camera_rays(lens)
        N = H * W
        cos_theta = np.clip(-d_cam[:, 2], 1e-4, 1.0).astype(np.float32)
        t_near_ray = (max(float(near_m), 0.0) / cos_theta).astype(np.float32)
        origins, directions, worlds = _world_rays_cpu(
            poses, o_cam, d_cam, t_near_ray,
        )
        dev = str(model.device)
        o_wp = wp.array(origins, dtype=wp.vec3, device=dev)
        d_wp = wp.array(directions, dtype=wp.vec3, device=dev)
        w_wp = wp.array(worlds, dtype=wp.int32, device=dev)
        dist_wp = wp.full(len(poses) * N, -1.0, dtype=wp.float32,
                          device=dev)
        self._trace(model, o_wp, d_wp, w_wp, dist_wp, dist_wp.shape[0],
                    len(poses), None)
        raw = dist_wp.numpy().reshape(len(poses), H, W)
        valid = np.isfinite(raw) & (raw >= 0.0)
        depth = np.where(valid, raw + t_near_ray.reshape(1, H, W), 0.0)
        depth = depth.astype(np.float32)
        z_axial = depth * cos_theta.reshape(1, H, W)
        depth[(z_axial > float(far_m)) | (~inside[None, :, :])] = 0.0
        return depth[0] if single else depth

    def cast(
        self,
        lens: LensModel,
        pose_w: np.ndarray,
        *,
        near_m: float = 0.05,
        far_m: float = 5.0,
        step_id: int | None = None,
        model=None,
        state=None,
        stage=None,
        use_usd_visuals: bool = True,
        use_device_rays: bool = True,
    ) -> np.ndarray:
        """Cast calibrated rays; Device failures never select the CPU path."""
        device_rays = lens.mode == "perspective" and use_device_rays
        logging.getLogger(__name__).info(
            "BVH depth path: lens=%s rays=%s",
            lens.mode, "device" if device_rays else "legacy",
        )
        model = _resolve_model(model)
        state = _resolve_state(state)
        poses, single = _normalize_poses(pose_w)
        if not device_rays:
            live_stage = _live_stage(stage, use_usd_visuals)
            self._prepare_cast(model, state, live_stage, len(poses), step_id)
            return self._cast_legacy(lens, poses, single, near_m, far_m,
                                     model)
        return self._cast_pinhole(lens, poses, single, near_m, far_m,
                                  step_id, model, state, stage,
                                  use_usd_visuals)

    def _prepare_cast(self, model, state, stage, env_count, step_id,
                      strict: bool = False) -> None:
        self._ensure_bvh(model, state, step_id=step_id)
        self._ensure_visibility_and_static_mesh(
            model, stage, num_envs=env_count, strict=strict,
        )


def _resolve_model(model):
    if model is not None:
        return model
    from isaaclab_newton.physics import NewtonManager

    model = NewtonManager.get_model()
    if model is None:
        raise RuntimeError("NewtonManager model/state is not initialized")
    return model


def _resolve_state(state):
    if state is not None:
        return state
    from isaaclab_newton.physics import NewtonManager

    state = NewtonManager.get_state_0()
    if state is None:
        raise RuntimeError("NewtonManager model/state is not initialized")
    return state


def _normalize_poses(pose_w: np.ndarray) -> tuple[np.ndarray, bool]:
    poses = np.asarray(pose_w, dtype=np.float32)
    single = poses.ndim == 1
    if single:
        poses = poses[None, :]
    return poses, single


def _live_stage(stage, use_usd_visuals: bool, *, strict: bool = False):
    if stage is not None:
        return stage
    if not use_usd_visuals:
        return None
    return _get_live_usd_stage(strict=strict)


def _trace_array(
    cached, dtype, env_count: int, dev: str, strict: bool, name: str,
):
    if cached is not None:
        return cached
    if strict:
        raise RuntimeError(f"{name} are missing")
    return wp.zeros(max(1, env_count), dtype=dtype, device=dev)


def _world_rays_cpu(poses, o_cam, d_cam, t_near_ray):
    count = len(poses)
    pixels = len(o_cam)
    origins = np.empty((count * pixels, 3), dtype=np.float32)
    directions = np.empty_like(origins)
    worlds = np.repeat(np.arange(count, dtype=np.int32), pixels)
    for env in range(count):
        rotation = _quat_xyzw_to_rotmat(poses[env, 3:7])
        direction = d_cam @ rotation.T
        origin = o_cam @ rotation.T + poses[env, :3][None, :]
        origin = origin + direction * t_near_ray[:, None]
        section = slice(env * pixels, (env + 1) * pixels)
        origins[section] = origin
        directions[section] = direction
    return origins, directions, worlds


def get_bvh_caster() -> BvhDepthCaster:
    global _CASTER_SINGLETON
    if _CASTER_SINGLETON is None:
        _CASTER_SINGLETON = BvhDepthCaster()
    return _CASTER_SINGLETON


def invalidate_bvh_depth(*, dynamic_only: bool = True) -> None:
    """Notify the singleton BVH depth caster that dynamic poses (or static USD visuals) changed."""
    if _CASTER_SINGLETON is None:
        return
    if dynamic_only:
        _CASTER_SINGLETON.invalidate_dynamic()
    else:
        _CASTER_SINGLETON.invalidate()


def cast_bvh_depth(
    lens: LensModel,
    pose_w: np.ndarray,
    *,
    near_m: float = 0.05,
    far_m: float = 5.0,
    step_id: int | None = None,
    model=None,
    state=None,
    stage=None,
    use_usd_visuals: bool = True,
    use_device_rays: bool = True,
) -> np.ndarray:
    """Return `(E, H, W)` visibility- and USD-aligned metric depth in metres."""
    return get_bvh_caster().cast(
        lens,
        pose_w,
        near_m=near_m,
        far_m=far_m,
        step_id=step_id,
        model=model,
        state=state,
        stage=stage,
        use_usd_visuals=use_usd_visuals,
        use_device_rays=use_device_rays,
    )
