"""Original-resolution pick/place textures and visual obstacle finish (tasks §52)."""
from pathlib import Path
from pxr import Sdf, UsdGeom, UsdShade
from sensetwin.assets.cache import cache_root


def mdl_surface(stage, material, name):
    shader=UsdShade.Shader.Define(stage,str(material.GetPath())+'/DetailShader')
    shader.SetSourceAsset(Sdf.AssetPath(str(Path(__file__).with_name('daily_surface.mdl').resolve())),'mdl')
    shader.SetSourceAssetSubIdentifier(name,'mdl')
    material.CreateSurfaceOutput('mdl').ConnectToSource(shader.ConnectableAPI(),'out')
    return shader


def image_input(shader,name,path,colour_space):
    if not path.is_file():raise FileNotFoundError(path)
    value=shader.CreateInput(name,Sdf.ValueTypeNames.Asset)
    value.Set(Sdf.AssetPath(str(path.resolve())))
    value.GetAttr().SetColorSpace(colour_space)


def pick_product_finish(stage, root, env, tabletop):
    """Keep the existing universal material and collision shapes; add the RTX finish."""
    from sensetwin.sim.deps.lab_scenery import tabletop_uv
    from sensetwin.sim.deps.stage_decor import _box, _material
    directory=cache_root()/'models/audio-tabletops'/env.cfg.tabletop_id
    shader=mdl_surface(stage,tabletop,'DetailSurface')
    for channel,name,space in [('Color','colour','sRGB'),('Roughness','roughness_image','raw'),('NormalGL','normal_image','raw')]:
        image_input(shader,name,directory/f'{env.cfg.tabletop_id}_{channel}.png',space)
    shader.CreateInput('pbr',Sdf.ValueTypeNames.Bool).Set(True)
    plate=stage.GetPrimAtPath(root+'/AudioSupport/Product/Visual/Plate')
    material=UsdShade.MaterialBindingAPI(plate).ComputeBoundMaterial()[0]
    shader=mdl_surface(stage,material,'DetailSurface')
    image_input(shader,'colour',cache_root()/'models/daily-manipulation/products'/f'plate-{env.cfg.plate_pattern}.png','sRGB')
    shader.CreateInput('clearcoat',Sdf.ValueTypeNames.Float).Set(.25)
    wall=_material(stage,root+'/Scenery/Materials/Barrier',(.36,.34,.30),roughness=.72)
    mdl_surface(stage,wall,'BarrierSurface')
    physical=stage.GetPrimAtPath(root+'/DailyBarrier')
    UsdGeom.Imageable(physical).MakeInvisible()
    visual=_box(stage,root+'/Scenery/Barrier',tuple(env.cfg.scene.barrier.init_state.pos),tuple(env.cfg.scene.barrier.spawn.size),wall)
    tabletop_uv(visual,period=1.)
