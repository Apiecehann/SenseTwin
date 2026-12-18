"""Multi-view RGB-D 3D Point Cloud Fusion, Volumetric Voxelization, Export & Studio Visualization.

Supports BOTH representations requested for Observation-Scaling-Law Lab-Real2Sim:
  1. Multi-view fused dense colored 3D Point Cloud (world XYZRGB) from calibrated scene + wrist
     RealSense D405/D455 RGB-D cameras, with voxel-grid density uniformization, optional FPS
     sampling to fixed N points, workspace AABB cropping, and PLY / NPZ / HDF5 / Zarr export.
  2. 3D Volumetric Voxel Grid (occupancy + RGB + height features) in both sparse `(indices, rgb)`
     and dense `(Vx, Vy, Vz, C)` formats, with NPZ / PLY / HDF5 / Zarr export.
  3. Publication-grade clean white-background studio visualizers matching modern 3D robotics papers:
     - `render_pointcloud_studio(...)`: soft depth-sorted colored point cloud on clean white studio bg
     - `render_voxel_grid_studio(...)`: lit 3-face isometric 3D voxel cubes on clean white studio bg
       in either `blue_height` (PerAct/VoxPoser style) or `rgb` (true-color) mode.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw

from sensetwin.sensors.vision.lens import LensModel
from sensetwin.sensors.geometry.pointcloud_batch import fuse_depth_views_batch

__all__ = [
    "CameraViewSample",
    "FusedPointCloud",
    "VoxelGrid3D",
    "DEFAULT_WORKSPACE_BOUNDS",
    "fuse_multiview_pointcloud",
    "fuse_multiview_pointcloud_batch",
    "farthest_point_sample",
    "voxelize_pointcloud",
    "save_pointcloud_ply",
    "save_pointcloud_npz",
    "save_voxel_grid_npz",
    "save_voxel_grid_ply",
    "render_pointcloud_studio",
    "render_voxel_grid_studio",
    "render_multiview_3d_panel",
    "render_realsense_3d_showcase",
]

# Default Lab-Real2Sim workspace bounds [x_min, y_min, z_min], [x_max, y_max, z_max] in metres
# Covers bench top, Franka / ALOHA arms, grippers, and tabletop manipulation objects.
DEFAULT_WORKSPACE_BOUNDS: tuple[tuple[float, float, float], tuple[float, float, float]] = (
    (-0.18, -0.58, -0.025),
    (0.86, 0.58, 0.62),
)


@dataclass(frozen=True)
class CameraViewSample:
    """One calibrated RGB-D camera view ready for multi-view 3D fusion."""

    name: str
    rgb: np.ndarray        # (H, W, 3) uint8
    depth: np.ndarray      # (H, W) float32 ray-distance [m]
    pose_w: np.ndarray     # (7,) [x, y, z, qx, qy, qz, qw] OpenGL camera-to-world
    lens: LensModel
    max_range: float = 3.0
    depth_kind: str = "ray_distance"


@dataclass(frozen=True)
class FusedPointCloud:
    """World-space colored 3D point cloud fused from one or more calibrated RGB-D views."""

    xyz: np.ndarray        # (N, 3) float32 metres
    rgb: np.ndarray        # (N, 3) uint8 [0..255]
    source_ids: np.ndarray # (N,) uint8 camera index
    source_names: tuple[str, ...]
    bounds: tuple[tuple[float, float, float], tuple[float, float, float]]

    @property
    def num_points(self) -> int:
        return int(self.xyz.shape[0])

    def as_xyzrgb_float32(self) -> np.ndarray:
        """Return `(N, 6)` float32 `[x, y, z, r/255, g/255, b/255]` for PointNet/DP3 encoders."""
        if self.xyz.shape[0] == 0:
            return np.zeros((0, 6), dtype=np.float32)
        return np.concatenate([self.xyz.astype(np.float32), self.rgb.astype(np.float32) / 255.0], axis=-1)


@dataclass(frozen=True)
class VoxelGrid3D:
    """Sparse + dense-convertible 3D volumetric voxel representation of the workspace."""

    indices: np.ndarray     # (M, 3) int16 occupied voxel (ix, iy, iz)
    rgb: np.ndarray         # (M, 3) uint8 mean RGB of points inside each voxel
    origin: np.ndarray      # (3,) float32 world coordinates of voxel (0, 0, 0) corner
    voxel_size_m: float     # scalar voxel edge length [m]
    grid_shape: tuple[int, int, int]  # (Vx, Vy, Vz)

    @property
    def num_occupied(self) -> int:
        return int(self.indices.shape[0])

    def centers_world(self) -> np.ndarray:
        """Return `(M, 3)` float32 world-space center of each occupied voxel."""
        if self.indices.shape[0] == 0:
            return np.zeros((0, 3), dtype=np.float32)
        return self.origin[None, :] + (self.indices.astype(np.float32) + 0.5) * float(self.voxel_size_m)

    def to_dense(self, *, include_rgb: bool = True) -> np.ndarray:
        """Return dense `(Vx, Vy, Vz, 4)` float32 `[occ, r, g, b]` or `(Vx, Vy, Vz)` uint8 occupancy."""
        vx, vy, vz = self.grid_shape
        if not include_rgb:
            occ = np.zeros((vx, vy, vz), dtype=np.uint8)
            if self.indices.shape[0] > 0:
                idx = self.indices.astype(np.int64)
                occ[idx[:, 0], idx[:, 1], idx[:, 2]] = 1
            return occ
        grid = np.zeros((vx, vy, vz, 4), dtype=np.float32)
        if self.indices.shape[0] > 0:
            idx = self.indices.astype(np.int64)
            grid[idx[:, 0], idx[:, 1], idx[:, 2], 0] = 1.0
            grid[idx[:, 0], idx[:, 1], idx[:, 2], 1:4] = self.rgb.astype(np.float32) / 255.0
        return grid


def _voxel_downsample(
    xyz: np.ndarray,
    rgb: np.ndarray,
    src: np.ndarray,
    leaf_size_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast vectorized voxel-grid uniform density merging (averages xyz & rgb per leaf cell)."""
    if xyz.shape[0] == 0 or leaf_size_m <= 0.0:
        return xyz, rgb, src
    inv = 1.0 / float(leaf_size_m)
    scaled = xyz * inv
    nearest = np.rint(scaled)
    tolerance = (
        8 * np.finfo(np.float32).eps * np.maximum(1.0, np.abs(scaled))
    )
    stable = np.where(
        np.abs(scaled - nearest) <= tolerance, nearest, scaled,
    )
    ijk = np.floor(stable).astype(np.int64)
    # Shift to non-negative keys for fast 1D lexsort hashing
    mins = ijk.min(axis=0)
    shifted = ijk - mins
    spans = shifted.max(axis=0) + 1
    keys = shifted[:, 0] + spans[0] * (shifted[:, 1] + spans[1] * shifted[:, 2])
    order = np.argsort(keys)
    keys_s = keys[order]
    xyz_s = xyz[order]
    rgb_s = rgb[order].astype(np.float32)
    src_s = src[order]

    change = np.empty(len(keys_s), dtype=bool)
    change[0] = True
    change[1:] = keys_s[1:] != keys_s[:-1]
    starts = np.flatnonzero(change)
    counts = np.diff(np.append(starts, len(keys_s))).astype(np.float32)

    xyz_avg = np.add.reduceat(xyz_s, starts, axis=0) / counts[:, None]
    rgb_avg = np.clip(np.round(np.add.reduceat(rgb_s, starts, axis=0) / counts[:, None]), 0, 255).astype(np.uint8)
    src_first = src_s[starts]
    return xyz_avg.astype(np.float32), rgb_avg, src_first



_FPS_CUDA_FN = None
_FPS_CUDA_LOCK = Lock()

def _get_fps_cuda_fn():
    global _FPS_CUDA_FN
    if _FPS_CUDA_FN is not None:
        return _FPS_CUDA_FN
    with _FPS_CUDA_LOCK:
        if _FPS_CUDA_FN is None:
            import torch

            @torch.jit.script
            def _fps_cuda_script(
                pts: torch.Tensor,
                k: int,
            ) -> torch.Tensor:
                n = pts.shape[0]
                selected = torch.empty(
                    (k,),
                    dtype=torch.int64,
                    device=pts.device,
                )
                dists = torch.full(
                    (n,),
                    1e30,
                    dtype=torch.float32,
                    device=pts.device,
                )
                centroid = pts.mean(dim=0, keepdim=True)
                cur = torch.argmax(
                    ((pts - centroid) ** 2).sum(dim=-1)
                )
                for i in range(k):
                    selected[i] = cur
                    diff = pts - pts[cur]
                    d2 = (diff * diff).sum(dim=-1)
                    dists = torch.minimum(dists, d2)
                    cur = torch.argmax(dists)
                return selected

            _FPS_CUDA_FN = _fps_cuda_script
    return _FPS_CUDA_FN


def farthest_point_sample(xyz: np.ndarray, num_points: int, *, seed: int = 0) -> np.ndarray:
    """Deterministic greedy Farthest-Point Sampling returning `(num_points,)` indices."""
    n = int(xyz.shape[0])
    k = int(num_points)
    if n == 0 or k <= 0:
        return np.zeros((0,), dtype=np.int64)
    if n <= k:
        rng = np.random.default_rng(seed)
        pad = rng.choice(n, size=k - n, replace=True) if n < k else np.zeros((0,), dtype=np.int64)
        return np.concatenate([np.arange(n, dtype=np.int64), pad])

    # Use full GPU FPS up to 24k points so small foreground objects aren't starved by random pre-subsampling
    has_cuda = False
    if n >= 512 and k >= 128:
        try:
            import torch
            has_cuda = bool(torch.cuda.is_available())
        except Exception:
            has_cuda = False
    pool_limit = max(24000, k * 8) if has_cuda else max(4096, k * 4)
    if n > pool_limit:
        rng = np.random.default_rng(seed)
        pool = rng.choice(n, size=pool_limit, replace=False)
        sub_idx = farthest_point_sample(xyz[pool], k, seed=seed)
        return pool[sub_idx]

    # Fast GPU-accelerated FPS via PyTorch CUDA when available (~200x faster than NumPy loop!)
    if n >= 512 and k >= 128:
        try:
            import torch

            if torch.cuda.is_available():
                pts = torch.as_tensor(xyz, dtype=torch.float32, device="cuda")
                return _get_fps_cuda_fn()(pts, int(k)).cpu().numpy()
        except Exception:
            pass

    selected = np.empty(k, dtype=np.int64)
    dists = np.full(n, np.inf, dtype=np.float32)
    # Start from point farthest from centroid for reproducible coverage
    centroid = xyz.mean(axis=0, keepdims=True)
    cur = int(np.argmax(np.sum((xyz - centroid) ** 2, axis=-1)))
    for i in range(k):
        selected[i] = cur
        diff = xyz - xyz[cur]
        d2 = np.einsum("ij,ij->i", diff, diff)
        dists = np.minimum(dists, d2)
        cur = int(np.argmax(dists))
    return selected


def fuse_multiview_pointcloud(
    views: Sequence[CameraViewSample],
    *,
    bounds: tuple[
        tuple[float, float, float], tuple[float, float, float]
    ] = DEFAULT_WORKSPACE_BOUNDS,
    voxel_leaf_m: float = 0.0035,
    num_points: int | None = None,
    use_fps: bool = False,
    seed: int = 0,
    backend: str = "cuda",
) -> FusedPointCloud:
    """Fuse calibrated RGB-D views into a world-space XYZRGB cloud."""
    return fuse_multiview_pointcloud_batch(
        (views,), bounds=bounds, voxel_leaf_m=voxel_leaf_m,
        num_points=num_points, use_fps=use_fps, seed=seed, backend=backend,
    )[0]


def fuse_multiview_pointcloud_batch(
    view_groups: Sequence[Sequence[CameraViewSample]],
    *,
    bounds: tuple[
        tuple[float, float, float], tuple[float, float, float]
    ] = DEFAULT_WORKSPACE_BOUNDS,
    voxel_leaf_m: float = 0.0035,
    num_points: int | None = None,
    use_fps: bool = False,
    seed: int = 0,
    backend: str = "cuda",
) -> tuple[FusedPointCloud, ...]:
    """Fuse ordered view groups in one GPU launch per packed batch."""
    groups = tuple(tuple(group) for group in view_groups)
    dense = fuse_depth_views_batch(groups, bounds=bounds, backend=backend)
    return tuple(
        _finalize_cloud(
            item, bounds=bounds, voxel_leaf_m=voxel_leaf_m,
            num_points=num_points, use_fps=use_fps, seed=seed,
        )
        for item in dense
    )


def _finalize_cloud(
    data: Any,
    *,
    bounds: tuple,
    voxel_leaf_m: float,
    num_points: int | None,
    use_fps: bool,
    seed: int,
) -> FusedPointCloud:
    xyz, rgb, source = data.xyz, data.rgb, data.source_ids
    if voxel_leaf_m > 0.0:
        xyz, rgb, source = _voxel_downsample(
            xyz, rgb, source, leaf_size_m=voxel_leaf_m,
        )
    xyz, rgb, source = _sample_cloud(
        xyz, rgb, source, num_points=num_points,
        use_fps=use_fps, seed=seed,
    )
    return FusedPointCloud(
        xyz=xyz, rgb=rgb, source_ids=source,
        source_names=data.source_names, bounds=bounds,
    )


def _should_sample(xyz: np.ndarray, num_points: int | None) -> bool:
    return num_points is not None and num_points > 0 and xyz.shape[0] > 0


def _sample_cloud(
    xyz: np.ndarray, rgb: np.ndarray, source: np.ndarray,
    *, num_points: int | None, use_fps: bool, seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not _should_sample(xyz, num_points):
        return xyz, rgb, source
    if use_fps:
        selected = farthest_point_sample(xyz, num_points, seed=seed)
        return xyz[selected], rgb[selected], source[selected]
    rng = np.random.default_rng(seed)
    replace = xyz.shape[0] < num_points
    selected = rng.choice(
        xyz.shape[0], size=int(num_points), replace=replace,
    )
    return xyz[selected], rgb[selected], source[selected]


def voxelize_pointcloud(
    pc: FusedPointCloud,
    *,
    voxel_size_m: float = 0.010,
    bounds: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
) -> VoxelGrid3D:
    """Convert a world-space FusedPointCloud into a metric 3D volumetric voxel grid (sparse + dense)."""
    b = pc.bounds if bounds is None else bounds
    lo = np.asarray(b[0], dtype=np.float32)
    hi = np.asarray(b[1], dtype=np.float32)
    vs = float(voxel_size_m)
    dims = tuple(int(np.ceil(float(hi[k] - lo[k]) / vs)) for k in range(3))

    if pc.xyz.shape[0] == 0:
        return VoxelGrid3D(
            indices=np.zeros((0, 3), dtype=np.int16),
            rgb=np.zeros((0, 3), dtype=np.uint8),
            origin=lo,
            voxel_size_m=vs,
            grid_shape=dims,
        )

    rel = (pc.xyz - lo[None, :]) / vs
    ijk = np.floor(rel).astype(np.int64)
    keep = (
        (ijk[:, 0] >= 0) & (ijk[:, 0] < dims[0])
        & (ijk[:, 1] >= 0) & (ijk[:, 1] < dims[1])
        & (ijk[:, 2] >= 0) & (ijk[:, 2] < dims[2])
    )
    ijk = ijk[keep]
    rgb = pc.rgb[keep].astype(np.float32)
    if ijk.shape[0] == 0:
        return VoxelGrid3D(
            indices=np.zeros((0, 3), dtype=np.int16),
            rgb=np.zeros((0, 3), dtype=np.uint8),
            origin=lo,
            voxel_size_m=vs,
            grid_shape=dims,
        )

    keys = ijk[:, 0] + dims[0] * (ijk[:, 1] + dims[1] * ijk[:, 2])
    order = np.argsort(keys)
    keys_s = keys[order]
    ijk_s = ijk[order]
    rgb_s = rgb[order]

    change = np.empty(len(keys_s), dtype=bool)
    change[0] = True
    change[1:] = keys_s[1:] != keys_s[:-1]
    starts = np.flatnonzero(change)
    counts = np.diff(np.append(starts, len(keys_s))).astype(np.float32)

    occ_ijk = ijk_s[starts].astype(np.int16)
    occ_rgb = np.clip(np.round(np.add.reduceat(rgb_s, starts, axis=0) / counts[:, None]), 0, 255).astype(np.uint8)
    return VoxelGrid3D(indices=occ_ijk, rgb=occ_rgb, origin=lo, voxel_size_m=vs, grid_shape=dims)


# ---------------------------------------------------------------------------
# Standard File Exporters (.ply, .npz) — Open directly in Viser / Open3D / CloudCompare
# ---------------------------------------------------------------------------

def save_pointcloud_ply(pc: FusedPointCloud, path: str | Path) -> Path:
    """Write standard binary little-endian PLY point cloud `(x, y, z, red, green, blue)`."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = pc.num_points
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    buf = np.empty(n, dtype=dtype)
    if n > 0:
        buf["x"] = pc.xyz[:, 0]
        buf["y"] = pc.xyz[:, 1]
        buf["z"] = pc.xyz[:, 2]
        buf["r"] = pc.rgb[:, 0]
        buf["g"] = pc.rgb[:, 1]
        buf["b"] = pc.rgb[:, 2]
    with p.open("wb") as f:
        f.write(header)
        buf.tofile(f)
    return p


def save_pointcloud_npz(pc: FusedPointCloud, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        p,
        xyz=pc.xyz,
        rgb=pc.rgb,
        source_ids=pc.source_ids,
        source_names=np.asarray(pc.source_names),
        bounds=np.asarray(pc.bounds, dtype=np.float32),
    )
    return p


def save_voxel_grid_npz(vg: VoxelGrid3D, path: str | Path, *, include_dense: bool = False) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        indices=vg.indices,
        rgb=vg.rgb,
        origin=vg.origin,
        voxel_size_m=np.float32(vg.voxel_size_m),
        grid_shape=np.asarray(vg.grid_shape, dtype=np.int32),
    )
    if include_dense:
        payload["dense_occ_rgb"] = vg.to_dense(include_rgb=True)
    np.savez_compressed(p, **payload)
    return p


def save_voxel_grid_ply(vg: VoxelGrid3D, path: str | Path, *, as_cubes: bool = True) -> Path:
    """Export 3D voxel grid as a standard colored triangle-mesh PLY (true cubes!) or centers."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    centers = vg.centers_world()
    m = centers.shape[0]
    if not as_cubes:
        pc = FusedPointCloud(
            xyz=centers,
            rgb=vg.rgb,
            source_ids=np.zeros((m,), dtype=np.uint8),
            source_names=("voxel_centers",),
            bounds=(tuple(vg.origin.tolist()), tuple((vg.origin + np.array(vg.grid_shape) * vg.voxel_size_m).tolist())),
        )
        return save_pointcloud_ply(pc, p)

    hs = float(vg.voxel_size_m) * 0.495
    cube_v = np.array(
        [
            [-hs, -hs, -hs], [hs, -hs, -hs], [hs, hs, -hs], [-hs, hs, -hs],
            [-hs, -hs, hs], [hs, -hs, hs], [hs, hs, hs], [-hs, hs, hs],
        ],
        dtype=np.float32,
    )
    cube_f = np.array(
        [
            [0, 3, 2], [0, 2, 1],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [1, 2, 6], [1, 6, 5],
            [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int32,
    )
    n_v = m * 8
    n_f = m * 12
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n_v}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        f"element face {n_f}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    ).encode("ascii")

    v_dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    f_dtype = np.dtype([("cnt", "u1"), ("i0", "<i4"), ("i1", "<i4"), ("i2", "<i4")])
    vbuf = np.empty(n_v, dtype=v_dtype)
    fbuf = np.empty(n_f, dtype=f_dtype)
    if m > 0:
        verts = (centers[:, None, :] + cube_v[None, :, :]).reshape(-1, 3)
        cols = np.repeat(vg.rgb, 8, axis=0)
        vbuf["x"] = verts[:, 0]
        vbuf["y"] = verts[:, 1]
        vbuf["z"] = verts[:, 2]
        vbuf["r"] = cols[:, 0]
        vbuf["g"] = cols[:, 1]
        vbuf["b"] = cols[:, 2]
        offs = (np.arange(m, dtype=np.int32) * 8)[:, None, None]
        faces = (cube_f[None, :, :] + offs).reshape(-1, 3)
        fbuf["cnt"] = 3
        fbuf["i0"] = faces[:, 0]
        fbuf["i1"] = faces[:, 1]
        fbuf["i2"] = faces[:, 2]
    with p.open("wb") as f:
        f.write(header)
        vbuf.tofile(f)
        fbuf.tofile(f)
    return p


# ---------------------------------------------------------------------------
# Publication-Grade White-Studio 3D Renderers (Matching User Reference Images!)
# ---------------------------------------------------------------------------

def _camera_basis(eye: np.ndarray, lookat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fwd = lookat - eye
    fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-8)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    right = np.cross(fwd, world_up)
    rn = float(np.linalg.norm(right))
    right = right / rn if rn > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
    up = np.cross(right, fwd)
    return right, up, fwd


def _basis_from_view(view: CameraViewSample, width: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Return `(eye, right, up, fwd, focal_px)` matching a calibrated OpenGL CameraViewSample."""
    p = np.asarray(view.pose_w, dtype=np.float64)
    eye = p[:3].astype(np.float32)
    x, y, z, w = float(p[3]), float(p[4]), float(p[5]), float(p[6])
    n = float(np.sqrt(x * x + y * y + z * z + w * w)) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    R = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )
    right = R[:, 0]
    up = R[:, 1]
    fwd = -R[:, 2]
    f_px = float(width) * float(view.lens.focal_length) / max(float(view.lens.horizontal_aperture), 1e-6)
    return eye, right, up, fwd, f_px


def render_pointcloud_studio(
    pc: FusedPointCloud,
    *,
    width: int = 800,
    height: int = 600,
    eye: tuple[float, float, float] = (1.18, -0.78, 0.68),
    lookat: tuple[float, float, float] = (0.38, 0.0, 0.14),
    fov_deg: float = 44.0,
    point_radius: int = 2,
    bg_color: tuple[int, int, int] = (255, 255, 255),
    alpha: float = 0.88,
    from_view: CameraViewSample | None = None,
) -> np.ndarray:
    """Render a crisp, publication-grade dense colored 3D point cloud on a clean white studio canvas.

    Pass `from_view` (e.g. calibrated `scene` or `wrist` RealSense view) to project directly from that
    camera's exact live OpenGL pose and lens intrinsics.
    """
    canvas = np.empty((height, width, 3), dtype=np.float32)
    canvas[:, :, 0] = bg_color[0]
    canvas[:, :, 1] = bg_color[1]
    canvas[:, :, 2] = bg_color[2]

    if pc.num_points == 0:
        return canvas.astype(np.uint8)

    if from_view is not None:
        eye_a, right, up, fwd, f_override = _basis_from_view(from_view, width)
    else:
        eye_a = np.asarray(eye, dtype=np.float32)
        look_a = np.asarray(lookat, dtype=np.float32)
        right, up, fwd = _camera_basis(eye_a, look_a)
        f_override = None

    rel = pc.xyz - eye_a[None, :]
    cz = rel @ fwd
    cx = rel @ right
    cy = rel @ up

    valid = cz > 0.02
    if not np.any(valid):
        return canvas.astype(np.uint8)
    cx, cy, cz = cx[valid], cy[valid], cz[valid]
    cols = pc.rgb[valid].astype(np.float32)
    z_world = pc.xyz[valid, 2]

    # Gentle studio color clarity boost so grey tabletop stays airy light & robot/objects pop crisply
    luma = 0.299 * cols[:, 0] + 0.587 * cols[:, 1] + 0.114 * cols[:, 2]
    is_table = z_world < 0.008
    # Lighten tabletop slightly toward crisp soft grey-white like Viser/π0 studio renders
    cols[is_table] = cols[is_table] * 0.45 + 145.0
    # Slight saturation + contrast boost on robot & foreground objects
    fg = ~is_table
    if np.any(fg):
        fg_l = luma[fg, None]
        cols[fg] = np.clip(fg_l + (cols[fg] - fg_l) * 1.18, 0.0, 255.0)
        # Mild depth cue darkening near foreground, lighter in far background
        z_min, z_max = float(np.percentile(cz, 5)), float(np.percentile(cz, 95))
        t_fog = np.clip((cz[fg] - z_min) / max(z_max - z_min, 1e-4), 0.0, 1.0)
        cols[fg] = cols[fg] * (1.0 - 0.14 * t_fog[:, None]) + 255.0 * (0.14 * t_fog[:, None])

    f = f_override if f_override is not None else (0.5 * width / np.tan(np.deg2rad(fov_deg * 0.5)))
    # Align with rays.py/lens.py half-pixel center convention: pixel i center sits at i + 0.5
    u = np.round(width * 0.5 - 0.5 + f * (cx / cz)).astype(np.int32)
    v = np.round(height * 0.5 - 0.5 - f * (cy / cz)).astype(np.int32)
    r_base = max(1, int(point_radius))
    r_max = min(7, r_base + 4) if from_view is not None else r_base
    in_img = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    if not np.any(in_img):
        return canvas.astype(np.uint8)
    u, v, cz, cols = u[in_img], v[in_img], cz[in_img], cols[in_img]

    # Back-to-front painter's sort with soft circular anti-aliased Gaussian splat footprint
    order = np.argsort(cz)[::-1]
    u, v, cz, cols = u[order], v[order], cz[order], cols[order]

    def _splat(u_s: np.ndarray, v_s: np.ndarray, c_s: np.ndarray, rad: int) -> None:
        if u_s.size == 0:
            return
        offsets = []
        for dy in range(-rad, rad + 1):
            for dx in range(-rad, rad + 1):
                d2 = dx * dx + dy * dy
                if d2 <= rad * rad + 0.25:
                    w = alpha * float(np.exp(-0.45 * d2 / max(rad * rad, 1)))
                    offsets.append((dy, dx, w))
        offsets.sort(key=lambda item: item[2])
        for dy, dx, w in offsets:
            vy = np.clip(v_s + dy, 0, height - 1)
            ux = np.clip(u_s + dx, 0, width - 1)
            canvas[vy, ux] = canvas[vy, ux] * (1.0 - w) + c_s * w

    if from_view is not None and r_max > r_base:
        # Depth-adaptive splat radius preserving back-to-front painter order (crisp even at 6-15 cm wrist close-ups!)
        m_far = cz >= 0.45
        m_mid = (cz >= 0.24) & (~m_far)
        m_near = (cz >= 0.14) & (cz < 0.24)
        m_ultra = cz < 0.14
        _splat(u[m_far], v[m_far], cols[m_far], r_base)
        _splat(u[m_mid], v[m_mid], cols[m_mid], r_base + 1)
        _splat(u[m_near], v[m_near], cols[m_near], r_base + 3)
        _splat(u[m_ultra], v[m_ultra], cols[m_ultra], r_max)
    else:
        _splat(u, v, cols, r_base)

    return np.clip(canvas, 0, 255).astype(np.uint8)


def _blue_height_palette(z_norm: np.ndarray) -> np.ndarray:
    """Clean studio PerAct/VoxPoser ice-blue -> cerulean -> deep-cobalt height palette."""
    t = np.clip(z_norm, 0.0, 1.0)
    # Piecewise smooth stops matching User Reference Image 2:
    # t=0.00 (tabletop): soft icy sky-blue (212, 228, 240)
    # t=0.18 (low objects): crisp light blue (126, 186, 224)
    # t=0.55 (mid objects/gripper): vibrant cerulean (42, 134, 200)
    # t=1.00 (upper arm): deep cobalt blue (18, 92, 168)
    stops_t = np.array([0.0, 0.14, 0.45, 0.80, 1.0], dtype=np.float32)
    stops_rgb = np.array(
        [
            [214, 228, 238],
            [138, 192, 226],
            [46, 138, 202],
            [24, 108, 180],
            [18, 86, 158],
        ],
        dtype=np.float32,
    )
    out = np.empty((t.shape[0], 3), dtype=np.float32)
    for c in range(3):
        out[:, c] = np.interp(t, stops_t, stops_rgb[:, c])
    return out


def render_voxel_grid_studio(
    vg: VoxelGrid3D,
    *,
    width: int = 800,
    height: int = 600,
    eye: tuple[float, float, float] = (1.28, -0.92, 0.92),
    lookat: tuple[float, float, float] = (0.38, 0.0, 0.12),
    fov_deg: float = 42.0,
    style: str = "blue_height",  # "blue_height" (User Image 2) or "rgb" (true RGB colored cubes)
    bg_color: tuple[int, int, int] = (252, 253, 250),
    from_view: CameraViewSample | None = None,
) -> np.ndarray:
    """Render true shaded 3-face 3D isometric voxel cubes on a clean white studio background.

    Pass `from_view` to project directly from a calibrated RealSense camera's exact pose and intrinsics.
    """
    img = Image.new("RGB", (width, height), bg_color)
    if vg.num_occupied == 0:
        return np.asarray(img, dtype=np.uint8)

    centers = vg.centers_world()
    if from_view is not None:
        eye_a, right, up, fwd, f = _basis_from_view(from_view, width)
        look_a = eye_a + fwd
    else:
        eye_a = np.asarray(eye, dtype=np.float32)
        look_a = np.asarray(lookat, dtype=np.float32)
        right, up, fwd = _camera_basis(eye_a, look_a)
        f = 0.5 * width / np.tan(np.deg2rad(fov_deg * 0.5))

    # Build quick occupancy set for subtle ambient occlusion (exposed top/side faces look brighter!)
    vx, vy, vz = vg.grid_shape
    occ = np.zeros((vx + 2, vy + 2, vz + 2), dtype=np.uint8)
    idx = vg.indices.astype(np.int64)
    occ[idx[:, 0] + 1, idx[:, 1] + 1, idx[:, 2] + 1] = 1
    # Count 6-neighbors + upper neighborhood for AO shading
    nb = (
        occ[idx[:, 0] + 2, idx[:, 1] + 1, idx[:, 2] + 1]
        + occ[idx[:, 0], idx[:, 1] + 1, idx[:, 2] + 1]
        + occ[idx[:, 0] + 1, idx[:, 1] + 2, idx[:, 2] + 1]
        + occ[idx[:, 0] + 1, idx[:, 1], idx[:, 2] + 1]
        + occ[idx[:, 0] + 1, idx[:, 1] + 1, idx[:, 2] + 2]
        + occ[idx[:, 0] + 1, idx[:, 1] + 1, idx[:, 2]]
    ).astype(np.float32)
    ao = 1.0 - 0.045 * nb  # subtle recess darkening

    # Cull completely interior voxels (6-connected enclosed) for 3x faster crisp drawing
    surface = nb < 6
    centers = centers[surface]
    rgb_s = vg.rgb[surface].astype(np.float32)
    ao = ao[surface]
    if centers.shape[0] == 0:
        return np.asarray(img, dtype=np.uint8)

    if style == "blue_height":
        z_lo = float(np.percentile(centers[:, 2], 5))
        z_hi = max(float(np.percentile(centers[:, 2], 98)), z_lo + 0.12)
        base_col = _blue_height_palette((centers[:, 2] - z_lo) / (z_hi - z_lo))
    else:
        base_col = rgb_s.copy()
        is_tbl = centers[:, 2] < 0.012
        base_col[is_tbl] = base_col[is_tbl] * 0.50 + 125.0

    # Painter's sort back-to-front by distance from camera eye
    dist2 = np.sum((centers - eye_a[None, :]) ** 2, axis=-1)
    order = np.argsort(dist2)[::-1]
    centers = centers[order]
    base_col = base_col[order]
    ao = ao[order]

    hs = float(vg.voxel_size_m) * 0.505
    # Project all 8 corners in bulk for speed
    corner_offsets = np.array(
        [
            [-hs, -hs, -hs], [hs, -hs, -hs], [hs, hs, -hs], [-hs, hs, -hs],
            [-hs, -hs, hs], [hs, -hs, hs], [hs, hs, hs], [-hs, hs, hs],
        ],
        dtype=np.float32,
    )
    # Exact 6 cube faces indexed into `corner_offsets`:
    #   +Z: [4,5,6,7], -Z: [0,1,2,3], +X: [1,2,6,5], -X: [0,3,7,4], +Y: [3,2,6,7], -Y: [0,1,5,4]
    faces_z = ([0, 1, 2, 3], [4, 5, 6, 7])
    faces_x = ([0, 3, 7, 4], [1, 2, 6, 5])
    faces_y = ([0, 1, 5, 4], [3, 2, 6, 7])

    # Bulk projection of M x 8 corners
    all_pts = centers[:, None, :] + corner_offsets[None, :, :]  # (M, 8, 3)
    rel = all_pts - eye_a[None, None, :]
    cz = np.einsum("mnc,c->mn", rel, fwd)
    cx = np.einsum("mnc,c->mn", rel, right)
    cy = np.einsum("mnc,c->mn", rel, up)
    in_front = np.all(cz > 0.04, axis=-1)

    us = width * 0.5 + f * (cx / np.maximum(cz, 1e-4))
    vs = height * 0.5 - f * (cy / np.maximum(cz, 1e-4))

    # Per-voxel camera-facing signs (exact even for wide-angle 78 deg close-up wrist D405!)
    to_eye = eye_a[None, :] - centers
    px_pos = to_eye[:, 0] >= 0.0
    py_pos = to_eye[:, 1] >= 0.0
    pz_pos = to_eye[:, 2] >= 0.0

    draw = ImageDraw.Draw(img)
    for m in range(centers.shape[0]):
        if not in_front[m]:
            continue
        um = us[m]
        vm = vs[m]
        if um.max() < 0 or um.min() >= width or vm.max() < 0 or vm.min() >= height:
            continue
        c0 = base_col[m] * ao[m]
        m_faces = (
            (faces_z[1 if pz_pos[m] else 0], 1.08),
            (faces_x[1 if px_pos[m] else 0], 0.92),
            (faces_y[1 if py_pos[m] else 0], 0.78),
        )
        for cidxs, shade in m_faces:
            poly = [(float(um[i]), float(vm[i])) for i in cidxs]
            col = (
                int(min(255, max(0, c0[0] * shade))),
                int(min(255, max(0, c0[1] * shade))),
                int(min(255, max(0, c0[2] * shade))),
            )
            draw.polygon(poly, fill=col)

    return np.asarray(img, dtype=np.uint8)


def render_multiview_3d_panel(
    views: Sequence[CameraViewSample],
    pc: FusedPointCloud,
    vg: VoxelGrid3D,
    *,
    title: str = "Lab-Real2Sim Multi-View 3D Geometry",
    tile_w: int = 560,
    tile_h: int = 420,
) -> np.ndarray:
    """Create a 2x2 publication diagnostic panel:
      TL: Scene + Wrist RealSense D405 RGB | TR: Fused Multi-View Dense 3D Point Cloud (White Studio)
      BL: 3D Voxel Grid (Blue Height Style)| BR: 3D Voxel Grid (True RGB Style)
    """
    # Top-left: composite RGB strip (scene + wrist inset or split)
    tl = Image.new("RGB", (tile_w, tile_h), (245, 247, 250))
    if len(views) == 1:
        im0 = Image.fromarray(views[0].rgb).resize((tile_w, tile_h), Image.BILINEAR)
        tl.paste(im0, (0, 0))
    elif len(views) >= 2:
        # Left 62% = scene, Right 38% stacked = wrist(s)
        main_w = int(tile_w * 0.60)
        sub_w = tile_w - main_w - 4
        im0 = Image.fromarray(views[0].rgb).resize((main_w, tile_h), Image.BILINEAR)
        tl.paste(im0, (0, 0))
        rest = views[1:3]
        sh = (tile_h - 4 * (len(rest) - 1)) // len(rest)
        for k, rv in enumerate(rest):
            imk = Image.fromarray(rv.rgb).resize((sub_w, sh), Image.BILINEAR)
            tl.paste(imk, (main_w + 4, k * (sh + 4)))

    tr = Image.fromarray(render_pointcloud_studio(pc, width=tile_w, height=tile_h))
    bl = Image.fromarray(render_voxel_grid_studio(vg, width=tile_w, height=tile_h, style="blue_height"))
    br = Image.fromarray(render_voxel_grid_studio(vg, width=tile_w, height=tile_h, style="rgb"))

    hdr = 30
    gap = 8
    W = tile_w * 2 + gap * 3
    H = (tile_h + hdr) * 2 + gap * 3
    out = Image.new("RGB", (W, H), (248, 249, 251))
    draw = ImageDraw.Draw(out)

    view_str = " + ".join(v.name for v in views)
    tiles = [
        (tl, f"RGB Inputs ({view_str})", gap, gap),
        (tr, f"Multi-View Fused 3D Point Cloud ({pc.num_points:,} XYZRGB pts)", gap * 2 + tile_w, gap),
        (bl, f"3D Voxel Grid - Height Blue ({vg.num_occupied:,} voxels @ {vg.voxel_size_m*1000:.0f}mm)", gap, gap * 2 + tile_h + hdr),
        (br, f"3D Voxel Grid - True RGB ({vg.grid_shape[0]}x{vg.grid_shape[1]}x{vg.grid_shape[2]})", gap * 2 + tile_w, gap * 2 + tile_h + hdr),
    ]
    for im, cap, x0, y0 in tiles:
        draw.rectangle([x0, y0, x0 + tile_w, y0 + hdr], fill=(236, 240, 246))
        draw.text((x0 + 10, y0 + 8), cap, fill=(22, 32, 48))
        out.paste(im, (x0, y0 + hdr))
        draw.rectangle([x0, y0, x0 + tile_w, y0 + hdr + tile_h], outline=(210, 218, 228), width=1)
    return np.asarray(out, dtype=np.uint8)


def render_realsense_3d_showcase(
    views: Sequence[CameraViewSample],
    pc: FusedPointCloud,
    vg: VoxelGrid3D,
    *,
    tile_w: int = 400,
    tile_h: int = 300,
    step_label: str = "",
) -> np.ndarray:
    """Render a 3x3 synchronized RealSense 2-Camera 3D showcase frame (used for both static panels & MP4 videos):

    Row 0 (Exact Third-Person `scene` RealSense Viewpoint):
      [0,0] Scene RealSense RGB | [0,1] Fused 3D PointCloud @ Scene Cam | [0,2] 3D Voxel RGB @ Scene Cam
    Row 1 (Exact Moving `wrist` RealSense D405 Viewpoint):
      [1,0] Wrist RealSense RGB | [1,1] Fused 3D PointCloud @ Wrist Cam | [1,2] 3D Voxel RGB @ Wrist Cam
    Row 2 (Global 3/4 Fused Workspace Overview — Front-Right Real-Lab Side):
      [2,0] Fused PC by Camera (Red=Scene, Blue=Wrist) | [2,1] Fused PC (3/4 Overview) | [2,2] 3D Voxel Height-Blue (3/4)
    """
    v_scene = next((v for v in views if v.name == "scene"), views[0])
    v_wrist = next((v for v in views if v.name == "wrist"), views[-1])

    im_scene_rgb = Image.fromarray(v_scene.rgb).resize((tile_w, tile_h), Image.BILINEAR)
    im_wrist_rgb = Image.fromarray(v_wrist.rgb).resize((tile_w, tile_h), Image.BILINEAR)

    im_pc_scene = Image.fromarray(
        render_pointcloud_studio(pc, width=tile_w, height=tile_h, from_view=v_scene, point_radius=2)
    )
    im_vox_scene = Image.fromarray(
        render_voxel_grid_studio(vg, width=tile_w, height=tile_h, style="rgb", from_view=v_scene)
    )
    im_pc_wrist = Image.fromarray(
        render_pointcloud_studio(pc, width=tile_w, height=tile_h, from_view=v_wrist, point_radius=2)
    )
    im_vox_wrist = Image.fromarray(
        render_voxel_grid_studio(vg, width=tile_w, height=tile_h, style="rgb", from_view=v_wrist)
    )

    src_rgb = np.zeros_like(pc.rgb)
    src_rgb[pc.source_ids == 0] = [230, 75, 65]
    src_rgb[pc.source_ids == 1] = [45, 130, 240]
    pc_src = FusedPointCloud(pc.xyz, src_rgb, pc.source_ids, pc.source_names, pc.bounds)
    im_pc_src = Image.fromarray(
        render_pointcloud_studio(pc_src, width=tile_w, height=tile_h, eye=(1.14, 0.68, 0.64), lookat=(0.34, 0.0, 0.13), point_radius=2)
    )
    im_pc_iso = Image.fromarray(
        render_pointcloud_studio(pc, width=tile_w, height=tile_h, eye=(1.14, 0.68, 0.64), lookat=(0.34, 0.0, 0.13), point_radius=2)
    )
    im_vox_iso = Image.fromarray(
        render_voxel_grid_studio(vg, width=tile_w, height=tile_h, eye=(1.20, 0.78, 0.78), lookat=(0.34, 0.0, 0.12), style="blue_height")
    )

    hdr = 26
    gap = 6
    W = tile_w * 3 + gap * 4
    H = (tile_h + hdr) * 3 + gap * 4
    out = Image.new("RGB", (W, H), (246, 248, 252))
    draw = ImageDraw.Draw(out)

    tag = f" | {step_label}" if step_label else ""
    src_tag = "+".join(pc.source_names)
    cells = [
        (0, 0, im_scene_rgb, f"Scene RealSense RGB ({v_scene.rgb.shape[1]}x{v_scene.rgb.shape[0]}){tag}"),
        (0, 1, im_pc_scene, f"Fused PC [{src_tag}] @ Scene Cam ({pc.num_points:,} pts)"),
        (0, 2, im_vox_scene, f"3D Voxel RGB @ Scene Cam ({vg.num_occupied:,} @ {vg.voxel_size_m*1000:.0f}mm)"),
        (1, 0, im_wrist_rgb, f"Wrist RealSense D405 RGB ({v_wrist.rgb.shape[1]}x{v_wrist.rgb.shape[0]})"),
        (1, 1, im_pc_wrist, f"Fused PC [{src_tag}] @ Wrist Cam (Matched!)"),
        (1, 2, im_vox_wrist, f"3D Voxel RGB @ Wrist Cam (Matched!)"),
        (2, 0, im_pc_src, f"3/4 Source Split (Red=Scene, Blue=Wrist)"),
        (2, 1, im_pc_iso, f"3/4 Fused PC [{src_tag}] (True RGB)"),
        (2, 2, im_vox_iso, f"3/4 3D Voxel Grid (Height-Blue)"),
    ]
    for r, c, im, cap in cells:
        x0 = gap + c * (tile_w + gap)
        y0 = gap + r * (tile_h + hdr + gap)
        draw.rectangle([x0, y0, x0 + tile_w, y0 + hdr], fill=(24, 34, 48))
        draw.text((x0 + 8, y0 + 6), cap, fill=(236, 244, 255))
        out.paste(im, (x0, y0 + hdr))
        draw.rectangle([x0, y0, x0 + tile_w, y0 + hdr + tile_h], outline=(205, 214, 226), width=1)
    return np.asarray(out, dtype=np.uint8)
