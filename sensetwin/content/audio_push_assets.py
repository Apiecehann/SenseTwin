"""Wooden block and non-colliding painted goal (tasks section 21)."""

from pxr import Gf, Usd, UsdGeom, UsdShade
from sensetwin.assets.cache import cache_root
from sensetwin.content.audio_tap_assets import body_asset, write
from sensetwin.content.stage_decor import _material
from sensetwin.content.audio_geometry.push import block_geometry


def build_assets():
    directory = cache_root() / "models/audio-push"
    directory.mkdir(parents=True, exist_ok=True)
    mesh, props = block_geometry()
    block = body_asset("PushBlock", mesh, props, "Wood001", directory)
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/PushGoal")
    stage.SetDefaultPrim(root.GetPrim())
    paint = _material(stage, "/PushGoal/Paint", (0.12, 0.48, 0.36), 0.72, 0.0)
    for i, (position, size) in enumerate((
        ((-0.039, 0, 0), (0.002, 0.080, 0.00015)),
        ((0.039, 0, 0), (0.002, 0.080, 0.00015)),
        ((0, -0.039, 0), (0.076, 0.002, 0.00015)),
        ((0, 0.039, 0), (0.076, 0.002, 0.00015)),
    )):
        bar = UsdGeom.Cube.Define(stage, f"/PushGoal/line_{i}")
        bar.CreateSizeAttr(1.0)
        bar.AddTranslateOp().Set(Gf.Vec3d(*position))
        bar.AddScaleOp().Set(Gf.Vec3f(*size))
        UsdShade.MaterialBindingAPI.Apply(bar.GetPrim()).Bind(paint)
    return block, write(stage, directory / "PushGoal.usda")
