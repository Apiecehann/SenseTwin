"""Compound collision geometry for daily manipulation (docs/02-tasks §52)."""

import math
from pxr import Gf, UsdGeom, UsdPhysics
from sensetwin.assets.cache import cache_root
from sensetwin.sim.deps.audio_tap_assets import new_stage, write


def cube(stage, root, name, centre, size, colour, yaw=0.):
    shape = UsdGeom.Cube.Define(stage, f'/{root}/{name}')
    shape.CreateSizeAttr(1.)
    shape.AddTranslateOp().Set(Gf.Vec3d(*centre))
    if yaw:
        shape.AddRotateZOp().Set(yaw)
    shape.AddScaleOp().Set(Gf.Vec3f(*size))
    shape.CreateDisplayColorAttr([colour])
    UsdPhysics.CollisionAPI.Apply(shape.GetPrim())


def build_asset(kind):
    if kind in ('charger','power_strip'):
        from sensetwin.sim.deps.charger_assets import build_charger
        return build_charger(kind)
    root = 'AudioSpecimen' if kind == 'mug' else 'AudioSupport'
    stage, prim = new_stage(root)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(.12)
    if kind == 'hook':
        UsdPhysics.RigidBodyAPI(prim).CreateKinematicEnabledAttr(True)
    metal = (.42, .45, .49)
    if kind == 'mug':
        colour = (.13, .48, .58)
        for i in range(32):
            theta = 2 * math.pi * i / 32
            cube(stage, root, f'wall_{i}', (.025 * math.cos(theta), .025 * math.sin(theta), 0),
                 (.004, .0053, .070), colour, math.degrees(theta))
        bottom = UsdGeom.Cylinder.Define(stage, f'/{root}/bottom')
        bottom.CreateRadiusAttr(.026)
        bottom.CreateHeightAttr(.004)
        bottom.AddTranslateOp().Set(Gf.Vec3d(0, 0, -.033))
        bottom.CreateDisplayColorAttr([colour])
        UsdPhysics.CollisionAPI.Apply(bottom.GetPrim())
        for name, centre, size in (
            ('handle_top', (.065, 0, .032), (.080, .009, .006)),
            ('handle_outer', (.102, 0, .010), (.006, .009, .050)),
            ('handle_bottom', (.065, 0, -.012), (.080, .009, .006)),
        ):
            cube(stage, root, name, centre, size, colour)
    elif kind == 'hook':
        for name, centre, size in (
            ('foot', (0, .08, .006), (.09, .07, .012)),
            ('post', (0, .10, .10), (.014, .014, .20)),
            ('arm', (0, .045, .16), (.010, .12, .012)),
            ('tip', (0, -.010, .174), (.010, .010, .028)),
        ):
            cube(stage, root, name, centre, size, metal)
    else:
        raise ValueError(kind)
    directory = cache_root() / 'models/daily-manipulation'
    directory.mkdir(parents=True, exist_ok=True)
    return write(stage, directory / (kind + '.usda'))
