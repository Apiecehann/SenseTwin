"""Replay recorded towel particles in the Audio textile studio (tasks §52.8)."""
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom


def camera_pose(t,camera):
    """Move closer during the pauses, keeping the same viewing direction."""
    eye=np.array(camera['eye'],float);look=np.array(camera['lookat'],float);direction=eye-look
    for start,end,center,scale in (
        (6.,8.,[.5,.18,.07],.70),
        (14.,16.,[.41,.19,.065],.52),
        (22.,24.,[.38,.185,.045],.43),
    ):
        u=np.clip((t-start)/(end-start),0.,1.);u=u*u*(3-2*u)
        target=np.array(center);eye=(1-u)*eye+u*(target+scale*direction);look=(1-u)*look+u*target
    return np.asarray(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*look),Gf.Vec3d(0,0,1)).GetInverse(),np.float64)[None]


def export_asset(stage,out):
    """Save the rest asset with relative texture paths, independent of the room."""
    asset=Usd.Stage.CreateNew(str((out/'towel.usdc').resolve()))
    root=UsdGeom.Xform.Define(asset,'/World');asset.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageMetersPerUnit(asset,1.);UsdGeom.SetStageUpAxis(asset,'Z')
    for path in ('/World/Towel','/World/Looks'):
        Sdf.CopySpec(stage.GetRootLayer(),path,asset.GetRootLayer(),path)
    UsdGeom.Xformable(asset.GetPrimAtPath('/World/Towel')).ClearXformOpOrder()
    for name in ('Tabletop','Frame'):asset.RemovePrim('/World/Looks/'+name)
    for prim in asset.Traverse():
        for attr in prim.GetAttributes():
            if attr.GetTypeName()==Sdf.ValueTypeNames.Asset:
                value=attr.Get()
                if value:attr.Set(Sdf.AssetPath(Path(value.path).name))
    asset.GetRootLayer().Save()


def compose(cfg,out,motion):
    from sensetwin.assets.cache import cache_root
    from sensetwin.content.stage_decor import _box, _material
    from sensetwin.content.stage_tap import _area
    from sensetwin.content.lab_scenery import tabletop_material, tabletop_uv
    from sensetwin.content.towel_visual import TowelVisual
    stage=Usd.Stage.CreateNew(str((out/(cfg.get('still_prefix','Scene')+'.usdc')).resolve()))
    world=UsdGeom.Xform.Define(stage,'/World');stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage,1.);UsdGeom.SetStageUpAxis(stage,'Z')
    bg=(cache_root()/'models/audio-backgrounds'/cfg['background']/'Scene.usda').resolve()
    if not bg.is_file():raise FileNotFoundError(bg)
    stage.DefinePrim('/World/Room','Xform').GetReferences().AddReference(str(bg))
    wood=tabletop_material(stage,'/World/Looks/Tabletop')
    table=_box(stage,'/World/Bench/Top',(.5,0,-.025),(1.2,1.02,.05),wood);tabletop_uv(table)
    metal=_material(stage,'/World/Looks/Frame',(.045,.055,.065),roughness=.3,metallic=.72)
    for k,(x,y) in enumerate(((.02,-.43),(.98,-.43),(.02,.43),(.98,.43))):
        _box(stage,f'/World/Bench/Leg{k}',(x,y,-.43),(.045,.045,.8),metal)
    for name,pos,size,power,color in (
        ('Key',(.12,-.50,1.15),(.7,.55),450,(1.,.97,.92)),
        ('Fill',(1.,.35,.95),(.65,.55),240,(.93,.97,1.)),
        ('Rim',(.25,.55,.65),(.6,.08),650,(1.,1.,1.)),
    ):
        _area(stage,'/World/Lights/'+name,pos,(.5,0,.12),size,power,color)
    visual=TowelVisual(stage,cfg,motion['rest'],motion['faces'],out)
    UsdGeom.Xform.Define(stage,'/World/Towel').AddTranslateOp().Set(Gf.Vec3d(.5,0,0))
    camera_cfg=cfg.get('camera',{})
    eye=camera_cfg.get('eye',(1.22,-1.02,.94));look=camera_cfg.get('lookat',(.5,.015,.11));fov=camera_cfg.get('fov_deg',46.)
    camera=UsdGeom.Camera.Define(stage,'/World/Camera')
    camera.CreateFocalLengthAttr(1.)
    aperture=2*math.tan(math.radians(fov/2))
    camera.CreateHorizontalApertureAttr(aperture)
    camera.CreateVerticalApertureAttr(aperture*cfg['render_height']/cfg['render_width'])
    camera.CreateClippingRangeAttr(Gf.Vec2f(.005,1000))
    camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*look),Gf.Vec3d(0,0,1)).GetInverse())
    product=stage.DefinePrim('/Render/Scene','RenderProduct')
    product.SetMetadata('apiSchemas',Sdf.TokenListOp.Create(prependedItems=['OmniRtxSettingsCommonAdvancedAPI_1','OmniRtxSettingsPtAPI_1','OmniRtxSettingsPtAdvancedAPI_1']))
    product.CreateRelationship('camera').SetTargets(['/World/Camera'])
    product.CreateRelationship('orderedVars').SetTargets(['/Render/Vars/LdrColor'])
    product.CreateAttribute('resolution',Sdf.ValueTypeNames.Int2).Set(Gf.Vec2i(cfg['render_width'],cfg['render_height']))
    for key,kind,value in (
        ('omni:rtx:rendermode',Sdf.ValueTypeNames.Token,cfg.get('render_mode','PathTracing')),
        ('omni:rtx:pt:samplesPerPixel',Sdf.ValueTypeNames.UInt,cfg.get('render_samples',32)),
        ('omni:rtx:pt:samplesPerIteration',Sdf.ValueTypeNames.Int,8),
        ('omni:rtx:pt:denoising:enabled',Sdf.ValueTypeNames.Bool,True),
        ('omni:rtx:pt:denoising:optix:temporal',Sdf.ValueTypeNames.Bool,False),
        ('omni:rtx:pt:temporalAccumulation',Sdf.ValueTypeNames.Bool,False),
        ('omni:rtx:pt:lightCache:enabled',Sdf.ValueTypeNames.Bool,False),
        ('omni:rtx:pt:radianceCache:enabled',Sdf.ValueTypeNames.Bool,False),
        ('omni:rtx:pt:pixelFilter:filter',Sdf.ValueTypeNames.Token,'gaussian'),
        ('omni:rtx:pt:pixelFilter:radius',Sdf.ValueTypeNames.Float,1.25),
        ('omni:rtx:background:source:type',Sdf.ValueTypeNames.Token,'domeLight'),
        ('omni:rtx:rt:ambientLight:intensity',Sdf.ValueTypeNames.Float,1.),
        ('omni:rtx:waitForEvents',Sdf.ValueTypeNames.TokenArray,['AllLoadingFinished','OnlyOnFirstRequest']),
    ):product.CreateAttribute(key,kind).Set(value)
    stage.DefinePrim('/Render/Vars/LdrColor','RenderVar').CreateAttribute('sourceName',Sdf.ValueTypeNames.String).Set('LdrColor')
    if cfg.get('camera_cuts',False) and 'still_prefix' not in cfg:
        info=dict(eye=eye,lookat=look)
        for i,t in enumerate((8.,16.,24.),1):
            cp=f'/World/Camera{i}';rp=f'/Render/Step{i}'
            Sdf.CopySpec(stage.GetRootLayer(),'/World/Camera',stage.GetRootLayer(),cp)
            mat=camera_pose(t,info)[0]
            stage.GetPrimAtPath(cp).GetAttribute('xformOp:transform').Set(Gf.Matrix4d(*mat.ravel().tolist()))
            Sdf.CopySpec(stage.GetRootLayer(),'/Render/Scene',stage.GetRootLayer(),rp)
            stage.GetPrimAtPath(rp).GetRelationship('camera').SetTargets([cp])
    stage.GetRootLayer().Save()
    if 'still_prefix' not in cfg:export_asset(stage,out)
    return stage,visual,dict(eye=eye,lookat=look,fov_deg=fov,background=str(bg))


def render(cfg,out,preview=False):
    from sensetwin.sim.install.session import boot, RuntimeDepsCfg
    boot(RuntimeDepsCfg(install=False,strict=False,device=cfg['device'],renderers=('ovrtx',)))
    from sensetwin.sim.backends.ovrtx_renderer import device_guard, DEVICE_LOCK
    import sensetwin.sim.backends.ovrtx_renderer as runtime_guard
    runtime_guard.GUARD_STALE_S=1800.
    from sensetwin.sim.backends.ovrtx_lifetime import destroy_renderer
    from sensetwin.sim.backends.ovrtx_step import _BoundedStep
    import ovrtx
    import warp as wp
    import imageio.v2 as imageio
    from PIL import Image
    out=Path(out);motion=np.load(out/'motion.npz');q=motion['positions']
    recorded=json.loads((out/'validation.json').read_text())
    physical=('seed','size_m','grid','density_kg_m2','collision_thickness_m',
              'stretch_stiffness','bend_stiffness','friction','fps','substeps','iterations','duration_s',
              'contact_stiffness','table_contact_stiffness','table_friction',
              'fold_sequence','rest_contact_exclusion_m','grip_radius_m')
    if any(recorded['config'].get(k)!=cfg.get(k) for k in physical):
        raise ValueError('Motion configuration differs from render configuration')
    stage,visual,camera=compose(cfg,out,motion)
    indices=sorted(set(cfg.get('render_indices',[0,round(8*cfg['fps']),round(16*cfg['fps']),len(q)-1])))
    indices=[k for k in indices if 0<=k<len(q)]
    start=time.monotonic();writer=None
    with device_guard(wait_s=1800.):
        renderer=ovrtx.Renderer(ovrtx.RendererConfig(log_file_path=str((out/'rtx.log').resolve()),log_level='warning',read_gpu_transforms=True,keep_system_alive=True))
        try:
            renderer.open_usd(str(Path(stage.GetRootLayer().realPath).resolve()))
            products={'/Render/Scene':'Towel material study'}
            if cfg.get('camera_cuts',False) and 'still_prefix' not in cfg:
                products.update({f'/Render/Step{i}':f'Fold {i} close-up' for i in range(1,4)})
            bounded=_BoundedStep(renderer,str(out/'rtx.log'),products)
            if not preview:
                writer=imageio.get_writer(str(out/'video.partial.mp4'),fps=cfg['fps'],codec='libx264',macro_block_size=1,
                    ffmpeg_params=['-crf','17','-pix_fmt','yuv420p','-threads','2','-movflags','+faststart'])
            for k in (indices if preview else range(len(q))):
                DEVICE_LOCK.touch(exist_ok=True)
                if not visual.bindings:visual.bind(renderer)
                visual.update(q[k])
                which=min(3,k//(8*cfg['fps'])) if len(products)>1 else 0
                active=f'/Render/Step{which}' if which else '/Render/Scene'
                # Replay has no USD time animation: start an independent sensor exposure.
                renderer.reset(time=0.0)
                samples=max(2,math.ceil(cfg.get('render_samples',64)/8))
                if k==0:samples+=4
                for _ in range(samples):
                    outputs=bounded.step(render_products={active},delta_time=1/cfg['fps'])
                for attempt in range(3):
                    frame=outputs[active].frames[-1]
                    mapped=frame.render_vars['LdrColor'].map(device=ovrtx.Device.CPU)
                    rgb=np.from_dlpack(mapped).copy()[...,:3];mapped.unmap();del mapped,frame,outputs
                    if rgb.shape==(cfg['render_height'],cfg['render_width'],3) and rgb.std()>8:break
                    if attempt<2:
                        print('WAIT_GEOMETRY',k,attempt,flush=True)
                        outputs=bounded.step(render_products={active},delta_time=1/cfg['fps'])
                if rgb.shape!=(cfg['render_height'],cfg['render_width'],3) or rgb.std()<=8:
                    Image.fromarray(rgb).save(out/'failed-render.png')
                    raise RuntimeError(f'Invalid render frame {k}: shape={rgb.shape}, mean={rgb.mean():.2f}, std={rgb.std():.2f}')
                if writer:writer.append_data(rgb)
                if k in indices:Image.fromarray(rgb).save(out/f'{cfg.get("still_prefix","frame")}-{k:03}.png')
                if preview or k%30==0:print('RENDER',k,round(time.monotonic()-start,1),flush=True)
            if writer:
                writer.close();writer=None;(out/'video.partial.mp4').replace(out/'video.mp4')
        finally:
            if writer:writer.close()
            visual.close();destroy_renderer(renderer)
    meta=dict(renderer='OVRTX '+cfg.get('render_mode','PathTracing'),samples_per_pixel=cfg.get('render_samples',32),
        temporal_history_reset_each_frame=True,robot=False,size_m=cfg['size_m'],camera=camera,camera_cuts_s=[8,16,24] if cfg.get('camera_cuts') else [],
        resolution=[cfg['render_width'],cfg['render_height']],fps=cfg['fps'],frames=len(q),
        recorded_duration_s=(len(q)-1)/cfg['fps'],playback_speed=1.,physics_stepped_during_render=False,
        motion_sha256=hashlib.sha256((out/'motion.npz').read_bytes()).hexdigest(),render_wall_seconds=time.monotonic()-start)
    if not preview:
        meta['video_sha256']=hashlib.sha256((out/'video.mp4').read_bytes()).hexdigest()
        (out/'presentation.json').write_text(json.dumps(meta,indent=2)+'\n')
