"""Planar glaze, microfacet roughness and tangent-space relief for turned stoneware."""
import os
import numpy as np
from PIL import Image
from pxr import Gf, Sdf, UsdShade
from scipy.ndimage import gaussian_filter
from .mesh_kit import ASSET_OUT_DIR, bind_pbr_material

def stoneware(asset, dark):
    n = 768
    y,x = np.mgrid[-1:1:complex(n),-1:1:complex(n)]
    radius, angle = np.hypot(x,y), np.arctan2(y,x)
    rng = np.random.default_rng(821 if dark else 822)
    grit = gaussian_filter(rng.normal(size=(n,n)), .68)
    flecks = np.clip((abs(grit)-.64)*4,0,1)
    phase = 2*np.pi*(17*radius + .14*np.sin(6*angle)*radius + .24*np.sin(18*radius))
    rings = np.cos(phase)
    base = np.array((49,47,45) if dark else (221,219,213))
    albedo = (base+(12*rings+9*grit+(15 if dark else -18)*flecks)[...,None])/255
    rough = np.clip(.77+.07*rings+.13*flecks+.03*grit,0,1)
    dy,dx = np.gradient(2.6*rings+1.4*grit)
    normal = np.stack((-dx,dy,np.ones_like(dx)),axis=-1)
    normal /= np.linalg.norm(normal,axis=-1,keepdims=True)
    paths = {}
    ASSET_OUT_DIR.mkdir(parents=True,exist_ok=True)
    for key,data in (("color",albedo),("normal",.5+.5*normal),("roughness",rough)):
        path = ASSET_OUT_DIR/f"tac01_{asset.root_name}_{key}.png"
        tmp = path.with_suffix(f".{os.getpid()}.png")
        Image.fromarray(np.uint8(255*np.clip(data,0,1))).save(tmp)
        os.replace(tmp,path)
        paths[key] = path
    path = asset.mat_root+"/Stoneware"
    mat = bind_pbr_material(asset.stage,path,texture_file=paths["color"],roughness=.77)
    uv = UsdShade.Shader.Get(asset.stage,path+"/UV")
    surface = UsdShade.Shader.Get(asset.stage,path+"/Surface")
    for key,output in (("normal","rgb"),("roughness","r")):
        tex = UsdShade.Shader.Define(asset.stage,path+"/"+key.title()+"Map")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file",Sdf.ValueTypeNames.Asset).Set(str(paths[key]))
        tex.CreateInput("sourceColorSpace",Sdf.ValueTypeNames.Token).Set("raw")
        tex.CreateInput("st",Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(),"result")
        if key=="normal":
            tex.CreateInput("scale",Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2,2,2,1))
            tex.CreateInput("bias",Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1,-1,-1,0))
        kind = Sdf.ValueTypeNames.Normal3f if key=="normal" else Sdf.ValueTypeNames.Float
        surface.CreateInput(key,kind).ConnectToSource(tex.ConnectableAPI(),output)
    return mat
