"""Rounded charger and perforated power strip, authored from reference (tasks §52)."""
import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade
from sensetwin.assets.cache import cache_root
from sensetwin.sim.deps.audio_tap_assets import new_stage, write

PIN_SIZE = (.004, .007, .022)
PIN_X = (-.012, .012)
PIN_CENTRE_Z = -.0385
PIN_CORNER_RADIUS = .00035
SLOT_SIZE = (.0048, .0078)
SLOT_BEVEL = .00015
SLOT_MOUTH = tuple(size + 2*SLOT_BEVEL for size in SLOT_SIZE)


def finish(stage, prim, colour, metallic=0., roughness=.35):
    path=str(prim.GetPath())+'/Material'
    material=UsdShade.Material.Define(stage,path)
    shader=UsdShade.Shader.Define(stage,path+'/Surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*colour))
    shader.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(metallic)
    shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(roughness)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)


def rounded_box(stage,path,centre,size,radius,colour,*,collision=True,metallic=0.,segments=None,open_top=False,open_bottom=False):
    half=np.asarray(size)/2
    core=half-radius
    points=[];normals=[];faces=[]
    for axis in range(3):
        others=[k for k in range(3) if k!=axis]
        edge=np.array([0.,.15,.5,1.]) if segments is None else np.linspace(0.,1.,segments+1)
        samples=[np.r_[-half[k]+radius*edge,half[k]-radius*edge[::-1]] for k in others]
        n=len(samples[0])
        for sign in (-1.,1.):
            start=len(points)
            a,b=np.meshgrid(*samples,indexing='ij')
            p=np.zeros((n*n,3));p[:,axis]=sign*half[axis]
            p[:,others[0]]=a.ravel();p[:,others[1]]=b.ravel()
            anchor=np.clip(p,-core,core)
            normal=p-anchor;normal/=np.linalg.norm(normal,axis=1)[:,None]
            points.extend(anchor+radius*normal+centre);normals.extend(normal)
            for i in range(n-1):
                for j in range(n-1):
                    if axis==2 and ((open_top and sign==1.) or (open_bottom and sign==-1.)) and i==len(edge)-1 and j==len(edge)-1:
                        continue
                    a=start+n*i+j
                    for face in ((a,a+n,a+n+1),(a,a+n+1,a+1)):
                        if sign!=(1. if axis!=1 else -1.):
                            face=face[::-1]
                        faces.append(face)
    mesh=UsdGeom.Mesh.Define(stage,path)
    mesh.CreatePointsAttr([tuple(p) for p in points])
    mesh.CreateFaceVertexCountsAttr([3]*len(faces))
    mesh.CreateFaceVertexIndicesAttr(np.asarray(faces).flatten().tolist())
    mesh.CreateSubdivisionSchemeAttr('none')
    mesh.CreateNormalsAttr([tuple(n) for n in normals]);mesh.SetNormalsInterpolation('vertex')
    mesh.CreateDisplayColorAttr([colour])
    if collision:
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('convexHull')
    finish(stage,mesh.GetPrim(),colour,metallic=metallic)
    return mesh


def box(stage,root,name,centre,size,colour,*,collision=True,metallic=0.):
    shape=UsdGeom.Cube.Define(stage,f'/{root}/{name}')
    shape.CreateSizeAttr(1.)
    shape.AddTranslateOp().Set(Gf.Vec3d(*centre));shape.AddScaleOp().Set(Gf.Vec3f(*size))
    shape.CreateDisplayColorAttr([colour])
    if collision:UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
    finish(stage,shape.GetPrim(),colour,metallic=metallic)


def build_charger(kind):
    root='AudioSpecimen' if kind=='charger' else 'AudioSupport'
    stage,prim=new_stage(root)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(.10 if kind=='charger' else .4)
    white=(.78,.80,.83);black=(.018,.022,.027);metal=(.52,.55,.58)
    if kind=='charger':
        rounded_box(stage,f'/{root}/adapter',(0,0,0),(.048,.032,.055),.004,white)
        for name,x in zip(('left','right'),PIN_X):
            rounded_box(stage,f'/{root}/pin_{name}',(x,0,PIN_CENTRE_Z),PIN_SIZE,PIN_CORNER_RADIUS,metal,metallic=.85)
    elif kind=='power_strip':
        UsdPhysics.RigidBodyAPI(prim).CreateKinematicEnabledAttr(True)
        rounded_box(stage,f'/{root}/base',(0,0,.004),(.07,.32,.008),.003,black)
        outer_edge=PIN_X[1]+SLOT_SIZE[0]/2
        rail_centre=(.035+outer_edge)/2
        rail_width=.035-outer_edge
        for name,x in (('left',-rail_centre),('right',rail_centre)):
            rounded_box(stage,f'/{root}/{name}',(x,0,.020),(rail_width,.32,.024),.003,black)
        box(stage,root,'centre_web',(0,0,.020),(2*PIN_X[1]-SLOT_SIZE[0],.32,.024),black)
        holes=[(y-SLOT_SIZE[1]/2,y+SLOT_SIZE[1]/2) for y in (-.075,0.,.075)]
        for side,x in zip(('left','right'),PIN_X):
            end=-.16
            for i,(low,high) in enumerate(holes+[(.16,.16)]):
                if low>end:
                    box(stage,root,f'web_{side}_{i}',(x,(low+end)/2,.020),(SLOT_SIZE[0],low-end,.024),black)
                end=high
    else:raise ValueError(kind)
    # Render a continuous product shell over the original contact geometry.
    for p in list(stage.Traverse()):
        if p and p.IsA(UsdGeom.Gprim):
            UsdGeom.Imageable(p).CreateVisibilityAttr('invisible')
    prim.SetCustomDataByKey('preserve_authored_product',True)
    from sensetwin.sim.deps.charger_details import add_product_details
    add_product_details(stage,root,kind)
    directory=cache_root()/'models/daily-manipulation'
    directory.mkdir(parents=True,exist_ok=True)
    return write(stage,directory/(kind+'.usda'))
