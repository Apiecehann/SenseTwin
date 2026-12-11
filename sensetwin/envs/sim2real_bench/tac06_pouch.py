"""Canvas, photographed front print, retained molded slider and 34 mm finger ring."""
import math
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

from .mesh_kit import MeshAsset, _write_mesh, bind_pbr_material


def _canvas(asset, name, photo=False):
    path = f"{asset.mat_root}/{name}"
    filename = "tac06_pouch_print.jpg" if photo else "tac06_weave.png"
    mat = bind_pbr_material(asset.stage, path, (0.024, 0.038, 0.114), roughness=0.94,
                            texture_file=Path(__file__).with_name(filename))
    if not photo:
        color = UsdShade.Shader.Get(asset.stage,path+"/ColorTex")
        # Linear-light ratios from the unprinted yarns on the reference panel.
        color.CreateInput("scale",Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(.53,.26,.33,1.))
    reader = UsdShade.Shader.Get(asset.stage, path + "/UV")
    normal = UsdShade.Shader.Define(asset.stage, path + "/WeaveNormal")
    normal.CreateIdAttr("UsdUVTexture")
    normal.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(Path(__file__).with_name("tac06_weave_normal.png")))
    normal.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
    for axis in ("S", "T"):
        normal.CreateInput("wrap"+axis, Sdf.ValueTypeNames.Token).Set("repeat")
    tiling = UsdShade.Shader.Define(asset.stage, path + "/YarnUV")
    tiling.CreateIdAttr("UsdTransform2d")
    tiling.CreateInput("in", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    tiling.CreateInput("scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(8., 5.) if photo else Gf.Vec2f(1., 1.))
    normal.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(tiling.ConnectableAPI(), "result")
    normal.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2., 2., 2., 1.))
    normal.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1., -1., -1., 0.))
    normal.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    shader = UsdShade.Shader.Get(asset.stage, path + "/Surface")
    shader.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(normal.ConnectableAPI(), "rgb")
    return mat


def _body(pouch):
    cloth = _canvas(pouch, "NavyCanvas")
    print_mat = _canvas(pouch, "PrintedCanvas", photo=True)
    # Rounded horizontal sections, in mm, measured along depth and length.
    levels = [(0, 19, 88), (2, 23, 92), (8, 25, 95), (20, 26.7, 99),
              (38, 27.5, 102.5), (58, 26.5, 101), (68, 24, 97),
              (73, 21, 94), (76, 16, 91), (78, 10, 88)]
    vertices, faces, front, uv, panel_uv = [], [], [], [], []
    for z, rx, ry in levels:
        for sx, sy, start in ((1,1,0), (-1,1,90), (-1,-1,180), (1,-1,270)):
            for a in np.deg2rad(np.linspace(start, start+90, 6)):
                vertices.append(((sx*(rx-8)+8*math.cos(a))/1000,
                                 (sy*(ry-8)+8*math.sin(a))/1000, z/1000))
    n = 24
    for j in range(len(levels)-1):
        for i in range(n):
            k = (i+1)%n
            f = (j*n+i, j*n+k, (j+1)*n+k, (j+1)*n+i)
            if i == 11 and 1 <= j < 7:
                front.append(f)
                for v in f:
                    x,y,z = vertices[v]
                    # Project onto the printed panel of the undistorted purchase
                    # photo. Positive local Y appears on the left after spawn yaw.
                    panel_uv.append(((369-2520*y)/710, 1-(345-2500*z)/477))
            else:
                faces.append(f)
                axis = 1 if abs(vertices[f[1]][1]-vertices[f[0]][1]) > abs(vertices[f[1]][0]-vertices[f[0]][0]) else 0
                uv.extend((vertices[v][axis]*42, vertices[v][2]*42) for v in f)
    for ring in (list(reversed(range(n))), list(range(len(vertices)-n, len(vertices)))):
        faces.append(ring)
        uv.extend((vertices[v][0]*42, vertices[v][1]*42) for v in ring)
    _write_mesh(pouch.stage, pouch.root_path+"/Visual/WovenShell", vertices, faces, cloth, uvs=uv, uv_interp="faceVarying")
    _write_mesh(pouch.stage, pouch.root_path+"/Visual/StudyPanel", vertices, front, print_mat, uvs=panel_uv, uv_interp="faceVarying")
    piping = pouch.mat("IndigoPiping", (.045,.092,.19),roughness=.92)
    def edge(v,z):
        ix = np.interp(z, [row[0] for row in levels],[row[1] for row in levels])
        iy = np.interp(z, [row[0] for row in levels],[row[2]-8 for row in levels])
        return (-ix/1000.,v*iy/1000.,z/1000.)
    outline = [edge(-.95,2.),edge(.95,2.),edge(.997,5.)]
    outline += [edge(1.,z) for z in (8,20,38,58,68)]
    outline += [edge(.992,71.),edge(.95,73.),edge(-.95,73.),edge(-.992,71.)]
    outline += [edge(-1.,z) for z in (68,58,38,20,8)] + [edge(-.997,5.)]
    pouch.add_tube_sweep("SewnPanelPiping",outline,.00085,piping,closed_loop=True,segments=10)
    hull = _write_mesh(pouch.stage, pouch.root_path+"/Collision/CanvasHull", vertices, faces+front)
    hull.CreateVisibilityAttr("invisible")
    UsdPhysics.CollisionAPI.Apply(hull.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(hull.GetPrim()).CreateApproximationAttr("convexHull")


def _block(a, name, center, size, mat, bevel=0.0005):
    a.add_beveled_box(name, center, size, mat, bevel=bevel)
    a.add_col_box(name, center, size)


def solids(center, open_y, stroke, foot_z):
    pouch = MeshAsset("CanvasPouch", mass_kg=0.095)
    slider = MeshAsset("ZipperSlider", mass_kg=0.012)
    _body(pouch)
    tape = pouch.mat("BlackWebbing", (0.018,0.023,0.036), roughness=0.94)
    teeth = pouch.mat("MoldedAcetal", (0.015,0.016,0.020), roughness=0.53)
    metal = slider.mat("BlackPowderCoat", (0.020,0.021,0.025), roughness=0.64, metallic=0.28)
    # Continuous tape under the individual tooth crowns. Undercut returns
    # mechanically retain the shoe after breakaway and allow a 2.5 mm lift.
    run = stroke + 0.019
    for i, sign in enumerate((-1,1)):
        pouch.add_col_box(f"Tape{i}", (sign*0.0095,center,foot_z+0.0010), (0.004,run,0.0075))
        pouch.add_col_box(f"Return{i}", (sign*0.0082,center,foot_z+0.0048), (0.005,run,0.0012))
        _block(pouch, f"EndStop{i}", (0,center+sign*(stroke/2+0.008),foot_z+0.001),
               (0.011,0.0022,0.0068), teeth)
    for i,sign in enumerate((-1,1)):
        # The tape follows the turned-under shoulder beyond both travel stops.
        y0 = center+sign*(run/2)
        curve = [(0,y0+sign*dy,foot_z+dz) for dy,dz in
                 ((0,.0033),(.003,.0027),(.007,0.),(.011,-.006),(.014,-.015))]
        pouch.add_tube_sweep(f"TurnedEnd{i}",curve,.0037,tape,segments=12)
        for j,(a,b) in enumerate(zip(curve,curve[1:])):
            pouch.add_col_capsule(f"BoundEnd{i}_{j}",a,b,.0037)
    # Doubled-over webbing: the four matching contact plates leave an open loop.
    for name, y,z,dy,dz in (("Top",-.111,.046,.027,.003), ("Bottom",-.111,.037,.027,.003),
                             ("Fold",-.124,.0415,.003,.012), ("Seam",-.099,.0415,.004,.012)):
        _block(pouch, "Tail"+name, (0,y,z), (.016,dy,dz), tape)
    _block(slider, "Shoe", (0,0,0), (.0145,.013,.0028), metal)
    _block(slider, "Bridge", (0,0,.005), (.0016,.006,.010), metal)
    # A closed annular collider, tangent capsules around the same torus
    # centreline as the visual. The central 25 mm opening stays clear.
    theta = np.linspace(0., 2*math.pi, 32, endpoint=False)
    ring = [(0., .01475*math.cos(a), .024+.01475*math.sin(a)) for a in theta]
    slider.add_tube_sweep("RoundPull", ring, .00225, metal, segments=16, closed_loop=True)
    for i,a in enumerate(ring):
        slider.add_col_capsule(f"Ring{i}", a, ring[(i+1)%len(ring)], .00225)
    pouch.add_beveled_box("InnerGusset", (0,center,.0781), (.022,run,.0004), tape)
    return pouch, slider


def tooth_strip(side, stroke):
    """Physics guide leaf (invisible); visual zipper teeth & tape lips are rendered via dynamic interlocking stations."""
    asset = MeshAsset("ZipTape"+("A" if side < 0 else "B"), mass_kg=.003)
    for j,y in enumerate(np.arange(-.003,stroke+.003,.0047)):
        y += (.00235 if side>0 else 0.)
        asset.add_col_box(f"MoldedTooth{j}", (side*.0041,y,.0060), (.0053,.0030,.0018))
    return asset


def zip_station_asset(side: int, idx: int, seg_len: float):
    """Fine #5 zipper chain station (fabric tape lip + 4 staggered interlocking metallic-gunmetal teeth) that meshes shut behind the slider."""
    tag = ("L" if side < 0 else "R") + f"{idx:02d}"
    asset = MeshAsset(f"ZipChain_{tag}", kinematic=True)
    tape_mat = asset.mat("ZipWebbing", (0.020, 0.026, 0.044), roughness=0.90)
    tooth_mat = asset.mat("FineNickelTeeth", (0.54, 0.57, 0.62), roughness=0.30, metallic=0.82)
    # Flexible fabric tape lip extending from sewn pouch shoulder inward to tooth spine
    asset.add_beveled_box("TapeLip", (side * 0.0056, 0.0, 0.0052), (0.0068, seg_len + 0.0014, 0.0013), tape_mat, bevel=0.0003)
    asset.add_beveled_box("TapeBead", (side * 0.0023, 0.0, 0.0055), (0.0014, seg_len + 0.0012, 0.0018), tape_mat, bevel=0.0003)
    pitch = seg_len / 4.0
    for k in range(4):
        yk = -0.5 * seg_len + (k + (0.25 if side < 0 else 0.75)) * pitch
        # Tooth shank + interlocking crown crossing x=0 when closed (side*0.0009 with width 0.0026 -> 0.4 mm interlock!)
        asset.add_beveled_box(f"Shank{k}", (side * 0.0017, yk, 0.0061), (0.0022, pitch * 0.46, 0.0015), tooth_mat, bevel=0.00025)
        asset.add_beveled_box(f"Crown{k}", (side * 0.0006, yk, 0.0063), (0.0020, pitch * 0.56, 0.0016), tooth_mat, bevel=0.00030)
    asset.add_col_sphere("vis_marker", (0.0, 0.0, 0.0), 0.0004)
    return asset
