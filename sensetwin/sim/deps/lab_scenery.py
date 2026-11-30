"""Reuse the Audio catalogue room, PBR tabletop and light rig (tasks ?52.7)."""
import numpy as np
from isaaclab.sim.utils import get_current_stage
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade
from sensetwin.assets.cache import cache_root
from sensetwin.sim.deps.stage_decor import _box, _material
from sensetwin.sim.deps.stage_tap import _area

BACKGROUND = '15_Electronics_Lab'
TABLETOP = 'Wood002'


def tabletop_material(stage,path,texture=TABLETOP):
    directory=(cache_root()/'models/audio-tabletops'/texture).resolve()
    colour=directory/f'{texture}_Color.png'
    if not colour.is_file():
        raise FileNotFoundError(colour)
    mat=_material(stage,path,(1.,1.,1.),roughness=.19,image=colour)
    shader=UsdShade.Shader.Get(stage,path+'/Surface')
    uv=UsdShade.Shader.Get(stage,path+'/UVTransform')
    uv.GetInput('scale').Set(Gf.Vec2f(1.,1.))
    for channel,target,output,kind,scale,bias in (
        ('Roughness','roughness','r',Sdf.ValueTypeNames.Float,(.7,.7,.7,1.),(.19,.19,.19,0.)),
        ('NormalGL','normal','rgb',Sdf.ValueTypeNames.Normal3f,(.44,.44,2.,1.),(-.22,-.22,-1.,0.)),
    ):
        source=directory/f'{texture}_{channel}.png'
        if not source.is_file():raise FileNotFoundError(source)
        tex=UsdShade.Shader.Define(stage,path+'/'+channel)
        tex.CreateIdAttr('UsdUVTexture')
        tex.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(str(source))
        tex.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('raw')
        tex.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(),'result')
        tex.CreateInput('scale',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*scale))
        tex.CreateInput('bias',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*bias))
        for axis in ('S','T'):tex.CreateInput('wrap'+axis,Sdf.ValueTypeNames.Token).Set('repeat')
        shader.CreateInput(target,kind).ConnectToSource(tex.ConnectableAPI(),output)
    return mat


def tabletop_uv(mesh,period=.65):
    points=np.asarray(mesh.GetPointsAttr().Get())
    indices=np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    counts=np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    uv=[]
    for face in np.split(indices,np.cumsum(counts)[:-1]):
        tri=points[face[:3]]
        normal=np.cross(tri[1]-tri[0],tri[2]-tri[0])
        axes=[k for k in range(3) if k!=int(np.argmax(abs(normal)))]
        uv.extend(Gf.Vec2f(float(v[0]),float(v[1])) for v in points[face][:,axes]/period+.5)
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,'faceVarying').Set(uv)


def laboratory_workbench(env):
    background=getattr(env.cfg,'background_id',BACKGROUND)
    tabletop=getattr(env.cfg,'tabletop_id',TABLETOP)
    scene=(cache_root()/'models/audio-backgrounds'/background/'Scene.usda').resolve()
    if not scene.is_file():raise FileNotFoundError(scene)
    source=Usd.Stage.Open(str(scene))
    if any(p.HasAPI(UsdPhysics.RigidBodyAPI) or p.HasAPI(UsdPhysics.CollisionAPI) or p.IsA(UsdPhysics.Joint) for p in source.Traverse()):
        raise ValueError('The Audio backdrop must contain visual assets only')
    stage=get_current_stage()
    for world in range(env.num_envs):
        root=f'/World/envs/env_{world}/Scenery'
        origin=env.scene.env_origins[world].tolist()
        UsdGeom.Xform.Define(stage,root).AddTranslateOp().Set(Gf.Vec3d(*origin))
        UsdGeom.Xform.Define(stage,root+'/Room').GetPrim().GetReferences().AddReference(str(scene))
        wood=tabletop_material(stage,root+'/Materials/Tabletop',tabletop)
        if getattr(env.cfg,'approved_products',False) and getattr(env.cfg,'interaction','')=='mug':
            from sensetwin.sim.deps.daily_appearance import mug_product_finish
            mug_product_finish(stage,f'/World/envs/env_{world}',env.cfg.mug_variant)
        frame=_material(stage,root+'/Materials/Frame',(.045,.055,.065),roughness=.3,metallic=.72)
        UsdGeom.Imageable(stage.GetPrimAtPath(f'/World/envs/env_{world}/Table')).MakeInvisible()
        centre=tuple(env.cfg.scene.table.init_state.pos)
        size=tuple(env.cfg.scene.table.spawn.size)
        top=_box(stage,root+'/Bench/Top',centre,size,wood)
        tabletop_uv(top)
        if getattr(env.cfg,'approved_products',False) and getattr(env.cfg,'interaction','')=='pick_place':
            from sensetwin.sim.deps.daily_pick_appearance import pick_product_finish
            pick_product_finish(stage,f'/World/envs/env_{world}',env,wood)
        if getattr(env.cfg,'interaction','')=='cloth_quarter_fold':
            support=stage.GetPrimAtPath(f'/World/envs/env_{world}/AudioSupport')
            if support:UsdGeom.Imageable(support).MakeInvisible()
            board=_box(stage,root+'/Bench/FoldSurface',tuple(env.cfg.scene.support.init_state.pos),
                       tuple(env.cfg.scene.support.spawn.size),wood)
            tabletop_uv(board)
        curtain=getattr(env.cfg,'curtain_id','')
        if curtain:
            from sensetwin.sim.deps.daily_appearance import curtain_mesh
            curtain_mesh(stage,root,tabletop_material(stage,root+'/Materials/Curtain',curtain))
        for i,(dx,dy) in enumerate(((-.49,-.29),(-.49,.29),(.49,-.29),(.49,.29))):
            _box(stage,root+f'/Bench/Leg{i}',(centre[0]+dx,centre[1]+dy,-.42),(.045,.045,.74),frame)
        target=(.50,.10,.10)
        for name,position,size,intensity,colour in (
            ('Key',(.18,-.28,.78),(.60,.45),500,(1.,.97,.92)),
            ('Fill',(.85,.35,.65),(.65,.55),240,(.93,.97,1.)),
            ('Edge',(.35,.45,.40),(.60,.05),800,(1.,1.,1.)),
            ('FrontStrip',(.90,-.42,.38),(.22,.50),500,(.97,.99,1.)),
            ('MetalSoftbox',(.62,-.48,.64),(.60,.45),250,(1.,1.,1.)),
        ):
            _area(stage,root+'/'+name,position,target,size,intensity,colour)
    dome=stage.GetPrimAtPath('/World/Light')
    if dome:dome.SetActive(False)
