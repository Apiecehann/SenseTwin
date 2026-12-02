"""Task-owned scene lighting adjustments."""

from isaaclab.sim.utils import get_current_stage
from pxr import Gf, Usd, UsdGeom, UsdLux

from sensetwin.content.stage_tap import _area


def light_workpiece(env) -> None:
    """Adjust scene lights while retaining the existing room and collision geometry."""
    stage = get_current_stage()
    for world in range(env.num_envs):
        root = f"/World/envs/env_{world}/Scenery"
        for prim in Usd.PrimRange(stage.GetPrimAtPath(root + "/Room")):
            if prim.HasAPI(UsdLux.LightAPI):
                intensity = prim.GetAttribute("inputs:intensity")
                if intensity and intensity.Get() is not None:
                    intensity.Set(float(intensity.Get()) * 0.15)
        target = (0.5, 0.05, 0.04)
        _area(stage, root + "/Key", (0.20, -0.35, 0.85), target, (0.5, 0.35), 650.0, (1.0, 0.95, 0.88))
        _area(stage, root + "/Fill", (0.85, 0.45, 0.70), target, (0.65, 0.45), 180.0, (0.88, 0.94, 1.0))
        _area(stage, root + "/Edge", (0.65, 0.45, 0.55), target, (0.30, 0.06), 650.0, (1.0, 1.0, 1.0))
        _area(stage, root + "/FrontStrip", (0.80, -0.35, 0.24), target, (0.12, 0.40), 250.0, (0.94, 0.97, 1.0))
    dome = stage.GetPrimAtPath("/World/Light")
    if dome:
        dome.GetAttribute("inputs:intensity").Set(70.0)
    from sensetwin.envs.scenes.scenery import refresh_scenery

    refresh_scenery(env)
