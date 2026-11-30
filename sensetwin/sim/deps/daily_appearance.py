"""Visual fabric backdrop beside the workbench; no collision or scene state (§52)."""
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade


def curtain_mesh(stage, root, material):
    # A side panel leaves the room visible and stays beyond the physical workspace.
    x = np.linspace(.55, 1.20, 97)
    z = np.linspace(-.65, 1.25, 9)
    points = [(u, .62+.018*np.cos((u-.55)*2*np.pi/.08), v) for v in z for u in x]
    faces = [(j*len(x)+i, j*len(x)+i+1, (j+1)*len(x)+i+1, (j+1)*len(x)+i)
             for j in range(len(z)-1) for i in range(len(x)-1)]
    mesh = UsdGeom.Mesh.Define(stage,root+'/Curtain')
    mesh.CreatePointsAttr([Gf.Vec3f(*map(float,p)) for p in points])
    mesh.CreateFaceVertexCountsAttr([4]*len(faces))
    mesh.CreateFaceVertexIndicesAttr(np.asarray(faces).ravel().tolist())
    mesh.CreateSubdivisionSchemeAttr('none')
    mesh.CreateDoubleSidedAttr(True)
    uv=[Gf.Vec2f(float((u-.55)/.5),float((v+.65)/.5)) for v in z for u in x]
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,'vertex').Set(uv)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)


def mug_product_finish(stage,root,variant):
    """Walnut grain and ceramic glaze on the approved visual meshes only."""
    from sensetwin.sim.deps.lab_scenery import tabletop_material
    from sensetwin.sim.deps.charger_assets import finish
    material=tabletop_material(stage,root+'/Scenery/Materials/RackWood','Wood026')
    surface=UsdShade.Shader.Get(stage,str(material.GetPath())+'/Surface')
    surface.CreateInput('clearcoat',Sdf.ValueTypeNames.Float).Set(.25)
    surface.CreateInput('clearcoatRoughness',Sdf.ValueTypeNames.Float).Set(.24)
    rack=stage.GetPrimAtPath(root+'/AudioSupport/Product/Visual')
    for prim in list(Usd.PrimRange(rack)):
        if prim.IsA(UsdGeom.Mesh):
            uv=UsdGeom.PrimvarsAPI(prim).GetPrimvar('st')
            if uv and prim.GetName()!='Base':
                # The source grain runs horizontally: align it along each shaft.
                values=np.asarray(uv.Get()).copy();values=values[:,::-1].copy()
                uv.Set(values)
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
        elif prim.IsA(UsdGeom.Sphere):
            finish(stage,prim,(.20,.082,.027),roughness=.34)
    mug=stage.GetPrimAtPath(root+'/AudioSpecimen/Product/Visual')
    for prim in list(Usd.PrimRange(mug)):
        if prim.IsA(UsdShade.Shader) and UsdShade.Shader(prim).GetIdAttr().Get()=='UsdPreviewSurface':
            shader=UsdShade.Shader(prim)
            shader.CreateInput('clearcoat',Sdf.ValueTypeNames.Float).Set(.30)
            shader.CreateInput('clearcoatRoughness',Sdf.ValueTypeNames.Float).Set(.12)
    if variant=='ink':
        from pathlib import Path
        body=stage.GetPrimAtPath(str(mug.GetPath())+'/Body')
        fallback=UsdShade.MaterialBindingAPI(body).ComputeBoundMaterial()[0]
        material=UsdShade.Material.Define(stage,root+'/Scenery/Materials/InkGlaze')
        surface,output,_=fallback.GetSurfaceOutput().GetConnectedSource()
        material.CreateSurfaceOutput().ConnectToSource(surface,output)
        shader=UsdShade.Shader.Define(stage,str(material.GetPath())+'/Shader')
        shader.SetSourceAsset(Sdf.AssetPath(str(Path(__file__).with_name('daily_ink.mdl').resolve())),'mdl')
        shader.SetSourceAssetSubIdentifier('InkGlaze','mdl')
        material.CreateSurfaceOutput('mdl').ConnectToSource(shader.ConnectableAPI(),'out')
        UsdShade.MaterialBindingAPI.Apply(body).Bind(material)
