"""Factory workpiece lights used by tapping and placement (tasks sections 18, 19)."""

from isaaclab.sim.utils import get_current_stage
from pxr import Gf, Usd, UsdGeom, UsdLux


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


def light_workpiece(env):
    """Author only lights; the existing room and physical geometry are retained."""
    stage = get_current_stage()
    for world in range(env.num_envs):
        root = f"/World/envs/env_{world}/Scenery"
        for prim in Usd.PrimRange(stage.GetPrimAtPath(root + "/Room")):
            if prim.HasAPI(UsdLux.LightAPI):
                intensity = prim.GetAttribute("inputs:intensity")
                if intensity and intensity.Get() is not None:
                    intensity.Set(float(intensity.Get()) * 0.15)
        target = (0.5, 0.05, 0.04)
        _area(stage, root + "/Key", (0.20, -0.35, 0.85), target,
              (0.5, 0.35), 650.0, (1.0, 0.95, 0.88))
        _area(stage, root + "/Fill", (0.85, 0.45, 0.70), target,
              (0.65, 0.45), 180.0, (0.88, 0.94, 1.0))
        _area(stage, root + "/Edge", (0.65, 0.45, 0.55), target,
              (0.30, 0.06), 650.0, (1.0, 1.0, 1.0))
        _area(stage, root + "/FrontStrip", (0.80, -0.35, 0.24), target,
              (0.12, 0.40), 250.0, (0.94, 0.97, 1.0))
    dome = stage.GetPrimAtPath("/World/Light")
    if dome:
        dome.GetAttribute("inputs:intensity").Set(70.0)
    from sensetwin.envs.scenery import refresh_scenery
    refresh_scenery(env)
