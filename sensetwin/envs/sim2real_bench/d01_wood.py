"""Purchased wood finishes and LZJV cube geometry. Dimensions are in metres."""

from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from pxr import Sdf, UsdGeom, UsdPhysics
from .mesh_kit import MeshAsset, bind_pbr_material

HERE = Path(__file__).resolve().parent
# Median sRGB from 12 x 12-pixel patches on flat faces in the six-colour JD photo.
PAINT = dict(
    red=(195, 43, 30),
    yellow=(226, 212, 19),
    blue=(18, 102, 192),
    green=(43, 152, 95),
    orange=(227, 89, 26),
    violet=(167, 84, 154),
)
WOOD = dict(beech=(210, 162, 105), ash=(204, 178, 133), oak=(178, 127, 80))


def grain_image(rgb, strength):
    rng = np.random.default_rng(714476)
    y, x = np.mgrid[:512, :512] / 512
    noise = rng.normal(size=x.shape)
    streak = gaussian_filter(noise, (22, 0.65), mode="wrap")
    warp = x + 0.016 * np.sin(2 * np.pi * y) + 0.007 * np.sin(4 * np.pi * (x + y))
    rings = np.sin(2 * np.pi * (18 * warp + 0.28 * np.sin(2 * np.pi * 5 * warp)))
    grain = 0.44 * rings + 0.48 * streak / streak.std() + 0.08 * noise
    return Image.fromarray(
        np.uint8(np.clip(np.asarray(rgb) * (1 + strength * grain[..., None]), 0, 255))
    )


def finish(asset, name):
    rgb = (PAINT | WOOD)[name]
    file = HERE / f"d01_grain_{name}.png"
    linear = tuple(((v / 255 + 0.055) / 1.055) ** 2.4 for v in rgb)
    return bind_pbr_material(
        asset.stage,
        f"{asset.mat_root}/{name}",
        linear,
        roughness=0.46 if name in PAINT else 0.61,
        clearcoat=0.14 if name in PAINT else 0.0,
        clearcoat_roughness=0.35,
        texture_file=file,
    )


def convex_copy(asset, visual, name):
    layer = asset.stage.GetRootLayer()
    path = Sdf.Path(f"{asset.root_path}/Collision/{name}")
    Sdf.CopySpec(layer, visual.GetPath(), layer, path)
    mesh = UsdGeom.Mesh(asset.stage.GetPrimAtPath(path))
    mesh.CreateVisibilityAttr("invisible")
    prim = mesh.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
    asset._bind_phys(prim)


def panel(asset, name, center, size, mat, bevel=0.0009):
    asset.add_beveled_box(name, center, size, mat, bevel=bevel)
    asset.add_col_box(name + "_col", center, size)


def generate():
    for name, rgb in (PAINT | WOOD).items():
        grain_image(rgb, 0.028 if name in PAINT else 0.093).save(HERE / f"d01_grain_{name}.png")
    for name in PAINT:
        a = MeshAsset("BeechCube", mass_kg=0.045)
        a.set_friction(0.66, 0.54, 0.01)
        face = a.add_beveled_box("paint", (0, 0, 0.020), (0.040,) * 3, finish(a, name), bevel=0.0008)
        convex_copy(a, face, "chamfered_cube")
        a.stage.GetRootLayer().Export(str(HERE / f"d01_cube_{name}.usdc"))


if __name__ == "__main__":
    generate()
