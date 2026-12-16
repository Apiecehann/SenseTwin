"""Shared wood finishes and geometry helpers for the active cabinet and shelf."""

from pathlib import Path
from pxr import Sdf, UsdGeom, UsdPhysics
from .mesh_kit import bind_pbr_material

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
