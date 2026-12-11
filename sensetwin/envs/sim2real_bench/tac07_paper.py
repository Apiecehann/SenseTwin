"""Fine mottled wrap paper, shared by the inside and outside faces."""
from pathlib import Path

from pxr import Gf, Sdf, UsdShade

from .mesh_kit import bind_pbr_material, _write_mesh


def wrapped_paper(asset, name, color):
    path = f"{asset.mat_root}/{name}"
    mat = bind_pbr_material(asset.stage, path, color, roughness=0.91,
                            texture_file=Path(__file__).with_name("tac07_fibers.png"))
    tex = UsdShade.Shader.Get(asset.stage, path + "/ColorTex")
    tex.GetInput("sourceColorSpace").Set("raw")
    tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*color, 1.))
    return mat

def jewelry_insert(tray):
    # Two sloping lips meet in a shallow die cut with closed ends.
    velvet = wrapped_paper(tray,"CreamVelvet",(.74,.67,.53))
    shadow = tray.mat("EVAInCut",(.11,.088,.064),roughness=.99)
    foam = tray.mat("FoamEdge",(.53,.46,.35),roughness=.98)
    tray.add_beveled_box("InsertCore",(0,0,.0071),(.0386,.203,.0086),foam,bevel=.00085)
    tray.add_col_box("InsertCore",(0,0,.0071),(.0386,.203,.0086))
    rows = [(-.101,0.),(-.068,0.),(-.061,.00055),(.061,.00055),(.068,0.),(.101,0.)]
    for side in (-1,1):
        vertices = []
        for y,gap in rows:
            vertices.extend([(side*x,y,z) for x,z in ((.0193,.0114),(.0188,.0138),
                             (gap+.001,.0138),(gap,.0138-.00165*gap/.00055))])
        faces=[(j*4+i,j*4+i+1,j*4+i+5,j*4+i+4) for j in range(len(rows)-1) for i in range(3)]
        if side==1: faces=[face[::-1] for face in faces]
        _write_mesh(tray.stage,tray.root_path+f"/Visual/Velvet{side+1}",vertices,faces,velvet,
                    double_sided=True)
    tray.add_beveled_box("SlitBottom",(0,0,.0116),(.00115,.131,.0004),shadow)
    for side in (-1,1):
        tray.add_col_box(f"PadFace{side+1}",(side*.010,0,.0125),(.0185,.201,.0025))
