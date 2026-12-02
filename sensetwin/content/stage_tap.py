"""Reusable light primitives for factory scenes."""

from pxr import Gf, UsdGeom, UsdLux


def _area(stage, path, position, target, size, intensity, colour):
    light = UsdLux.RectLight.Define(stage, path)
    light.CreateWidthAttr(size[0])
    light.CreateHeightAttr(size[1])
    light.CreateIntensityAttr(intensity)
    light.CreateColorAttr(Gf.Vec3f(*colour))
    transform = UsdGeom.Xformable(light)
    transform.ClearXformOpOrder()
    transform.AddTranslateOp().Set(Gf.Vec3d(*position))
    direction = Gf.Vec3d(*target) - Gf.Vec3d(*position)
    transform.AddOrientOp().Set(Gf.Quatf(Gf.Rotation(Gf.Vec3d(0, 0, -1), direction).GetQuat()))
