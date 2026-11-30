"""Copied indoor office HDRI and physical workbench presentation (tasks section 53)."""
from pathlib import Path
from isaaclab.sim.utils import get_current_stage
from pxr import Gf, Sdf, UsdGeom, UsdLux
from sensetwin.assets.cache import cache_root
from sensetwin.sim.deps.lab_scenery import tabletop_material, tabletop_uv
from sensetwin.sim.deps.stage_decor import _box


def indoor_office(env):
    root = cache_root()
    hdri = root / 'models/indoor-office/IndoorEnvironmentHDRI003.exr'
    if not hdri.is_file():
        raise FileNotFoundError(hdri)
    stage = get_current_stage()
    existing = stage.GetPrimAtPath('/World/Light')
    if existing:
        existing.SetActive(False)
    dome = UsdLux.DomeLight.Define(stage, '/World/OfficeDome')
    dome.CreateTextureFileAttr(Sdf.AssetPath(str(hdri.resolve())))
    dome.CreateTextureFormatAttr('latlong')
    dome.CreateIntensityAttr(500.)
    for index in range(env.num_envs):
        path = f'/World/envs/env_{index}/Scenery'
        UsdGeom.Xform.Define(stage, path).AddTranslateOp().Set(Gf.Vec3d(*env.scene.env_origins[index].tolist()))
        material = tabletop_material(stage, path + '/Wood', 'Wood002')
        UsdGeom.Imageable(stage.GetPrimAtPath(f'/World/envs/env_{index}/Table')).MakeInvisible()
        mesh = _box(stage, path + '/Workbench', tuple(env.cfg.scene.table.init_state.pos),
                    tuple(env.cfg.scene.table.spawn.size), material)
        tabletop_uv(mesh)
