"""Render the locked Newton felt mesh in lab coordinates, depth-tested against MuJoCo."""

from functools import lru_cache
from pathlib import Path
import hashlib

import numpy as np

MESH = (
    Path(__file__).resolve().parents[4]
    / "assets/models/sim2real_bench/_studio_textures/lab_felt_v5_surface.npz"
)
FELT_SHA = "7f4d989fb740df5f1eef613f93e035f9eea06c8057bbf3dcf52617246a0be073"


@lru_cache(maxsize=1)
def surface():
    """Use the same 1,024 x 1,360 procedural grid, vertex albedo and normals as mesh_kit."""
    import cv2

    with MESH.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != FELT_SHA:
            raise ValueError("Unverified studio mesh")
    with np.load(MESH, allow_pickle=False) as s:
        p = s["pts"].reshape(1024, 1360, 3)
        h = p[:, :, 2].copy()
        if not (
            np.allclose(p[:, :, 0], np.linspace(-0.145, 0.815, 1024)[:, None], atol=1e-6)
            and np.allclose(p[:, :, 1], np.linspace(-0.675, 0.675, 1360)[None, :], atol=1e-6)
            and h.min() >= -0.00031
            and h.max() <= 0
        ):
            raise ValueError("Invalid felt mesh extent")
        # Fixed diffuse key and ambient illumination. No motion or action dependence.
        normal = s["nrms"].reshape(1024, 1360, 3)
        intensity = 1.05 + 0.86 * (normal @ np.array([0.35, -0.35, 0.868907], dtype="f"))
        albedo = s["cols"].reshape(1024, 1360, 3)
        rgb = np.clip(1.055 * (albedo * intensity[:, :, None]) ** (1.0 / 2.4) - 0.055, 0, 1)
    # Approximate pixel footprint for scene and wrist distances.
    return h, tuple(cv2.GaussianBlur(rgb * 255, (0, 0), sigma) for sigma in (0.6, 1.85))


@lru_cache(maxsize=2)
def directions(fov):
    y, x = np.mgrid[:224, :224].astype("f")
    f = 112 / np.tan(np.deg2rad(fov) / 2)
    return np.stack([(x - 111.5) / f, (111.5 - y) / f, -np.ones_like(x)], -1).astype("f")


def bench(camera, fov, mesh):
    import cv2

    height, levels = mesh
    direction = directions(fov) @ camera[:3, :3].astype("f").T
    x, y, z = camera[:3, 3].astype("f")
    r = direction[:, :, 2]
    downward = r < -1e-5
    inv = np.divide(1.0, r, where=downward, out=np.zeros_like(r))
    depth = (-0.00015 - z) * inv

    def uv(t):
        row = (x + 0.145 + t * direction[:, :, 0]) * (1023 / 0.96)
        col = (y + 0.675 + t * direction[:, :, 1]) * (1359 / 1.35)
        return col.astype("f"), row.astype("f")

    # Iterate the shallow height field along each unnormalised pinhole ray.
    for _ in range(2):
        hm = cv2.remap(height, *uv(depth), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        depth = (hm - z) * inv
    u, v = uv(depth)
    keep = downward & (depth > 0) & (u >= 0) & (u <= 1359) & (v >= 0) & (v <= 1023)
    rgb = cv2.remap(levels[int(fov < 65)], u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return np.rint(rgb).astype("u1"), np.where(keep, depth, np.inf)


@lru_cache(maxsize=2)
def fixed(key, fov):
    return bench(np.frombuffer(key, dtype="<f8").reshape(4, 4), fov, surface())


def compose(image, z, camera, fov, near, far):
    if image.shape != (224, 224, 3) or z.shape != (224, 224):
        raise ValueError("Unexpected camera dimensions")
    if fov < 65:
        color, depth = fixed(np.asarray(camera, dtype="<f8").tobytes(), float(fov))
    else:
        color, depth = bench(camera, fov, surface())
    # Z is axial metres before quantisation. A nearer object always wins.
    visible = (depth > near) & (depth < far) & (depth < z)
    image[visible] = color[visible]
    return np.where(visible, depth, z)
