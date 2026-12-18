"""Convex cross-sections of the GW-C105 strip and the SSI-320 adapter, in metres."""
import math

import numpy as np
from pxr import UsdGeom, UsdPhysics
from shapely import constrained_delaunay_triangles
from shapely.geometry import Polygon, Point, box

from .mesh_kit import MeshAsset, _write_mesh

RIM = 0.045
SKIRT = 0.016
BODY = (0.038, 0.032, 0.034)
OUTLETS = (-0.034, 0.021, 0.076, 0.131)
STATION = OUTLETS[2]
PICK_XY = (0.072, -0.080)
PINS = ((-0.0068, -0.0022), (0.0068, -0.0022), (0.0, 0.0034))
BLADE = (0.0015, 0.0038)
SLOT = (0.0031, 0.0054)


def keyed(width, depth, corner):
    x, y = width / 2, depth / 2
    return Polygon(((-x,-y),(x,-y),(x,y-corner),(x-corner,y),(-x+corner,y),(-x,y-corner)))


def convex_parts(face):
    parts = list(constrained_delaunay_triangles(face).geoms)
    # Merge coplanar triangles into maximal convex cells, keeping holes empty.
    i = 0
    while i < len(parts):
        for j in range(i + 1, len(parts)):
            union = parts[i].union(parts[j])
            if union.geom_type == "Polygon" and abs(union.convex_hull.area - union.area) < 1e-13:
                parts[i] = union.convex_hull
                parts.pop(j)
                i = -1
                break
        i += 1
    return parts


def slab(asset, name, face, z0, z1, mat, xy=(0,0)):
    for index, cell in enumerate(convex_parts(face)):
        points = np.asarray(cell.exterior.coords[:-1]) + xy
        # Counterclockwise seen from the top.
        if not cell.exterior.is_ccw:
            points = points[::-1]
        n = len(points)
        vertices = np.vstack([np.column_stack((points, np.full(n,z))) for z in (z0,z1)])
        faces = [tuple(reversed(range(n))), tuple(range(n,2*n))]
        faces.extend((k,(k+1)%n,n+(k+1)%n,n+k) for k in range(n))
        tag = f"{name}_{index}"
        _write_mesh(asset.stage, f"{asset.root_path}/Visual/{tag}", vertices, faces, mat)
        col = _write_mesh(asset.stage, f"{asset.root_path}/Collision/{tag}", vertices, faces)
        col.CreateVisibilityAttr("invisible")
        UsdPhysics.CollisionAPI.Apply(col.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(col.GetPrim()).CreateApproximationAttr("convexHull")
        asset._bind_phys(col.GetPrim())


def block(asset, name, pos, size, mat, bevel=0.00035):
    asset.add_col_box(name,pos,size)
    asset.add_beveled_box(name,pos,size,mat,bevel=bevel)


def build():
    base = MeshAsset("GWC105", kinematic=True)
    metal = base.mat("AnodizedAluminium",(0.035,0.036,0.037),roughness=.55,metallic=.55)
    trim = base.mat("BrushedAluminum",(.73,.75,.77),roughness=.42,metallic=.48)
    coating = base.mat("PowderCoatedSteel",(.019,.021,.024),roughness=.73,metallic=.22)
    plastic = base.mat("Receptacle",(.023,.024,.025),roughness=.57)
    brass = base.mat("InletPins",(.58,.44,.20),metallic=.82)
    block(base,"LowerCase",(0,0,.0135),(.044,.370,.027),metal,.001)
    for sign in (-1,1):
        ear = box(-.022,-.01375,.022,.01375)
        for x in (-.014,0,.014):
            ear = ear.difference(box(x-.0025,-.006,x+.0025,.006))
        slab(base,"Ear"+("L" if sign<0 else "R"),ear,.041,.043,coating,(0,sign*.19875))
        cy = sign*.178
        base.add_beveled_box(f"TrimCrown{sign+1}",(0,cy,.04504),(.044,.014,.00016),trim)
        for side in (-1,1):
            base.add_beveled_box(f"TrimReturn{sign+1}_{side+1}",(side*.02203,cy,.0225),
                                 (.00018,.014,.045),trim)
    # The faceplate has real openings for all four IEC outlets and the inlet.
    from shapely.affinity import translate
    aperture = keyed(.0265,.0189,.0044)
    inlet_y = -.148
    face = box(-.022,-.185,.022,.185)
    for cy in (*OUTLETS,inlet_y):
        face = face.difference(translate(aperture,yoff=cy))
    slab(base,"UpperCase",face,.027,RIM-.0006,metal)
    for cy in OUTLETS:
        face=face.difference(translate(keyed(.031,.023,.005),yoff=cy))
    slab(base,"Faceplate",face,RIM-.0006,RIM,metal)
    island = keyed(.0189,.0115,.0030)
    for x,y in PINS:
        island = island.difference(box(x-SLOT[0]/2,y-SLOT[1]/2,x+SLOT[0]/2,y+SLOT[1]/2))
    guide = MeshAsset("C13TargetBezel",kinematic=True)
    deck = MeshAsset("C13TargetInsert",kinematic=True)
    for j,cy in enumerate(OUTLETS):
        target = cy == STATION
        a = guide if target else base
        b = deck if target else base
        xy = (0,0 if target else cy)
        am = a.mat("BlackBezel",(.020,.021,.022),roughness=.62)
        bm = b.mat("ContactInsulator",(.061,.062,.064),roughness=.61)
        slab(a,f"Bezel{j}",keyed(.031,.023,.005).difference(aperture),RIM-.0006,RIM,am,xy)
        slab(b,f"SlottedIsland{j}",island,.027,.0422,bm,xy)
    for j,(x,y) in enumerate(PINS):
        block(base,f"InletBlade{j}",(x,inlet_y+y,.035),(*BLADE,.012),brass)
    block(base,"SwitchBezel",(0,-.091,.046),(.029,.031,.002),plastic,.001)
    red=base.mat("RedRocker",(.50,.012,.006),roughness=.30,clearcoat=.32)
    from pxr import UsdShade,Sdf,Gf
    UsdShade.Shader.Get(base.stage,red.GetPath().AppendChild("Surface")).CreateInput(
        "emissiveColor",Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.28,.006,.002))
    block(base,"MasterSwitch",(0,-.091,.048),(.022,.023,.004),red,.0016)
    white=base.mat("SwitchLegend",(.86,.86,.83))
    base.add_beveled_box("On",(0,-.097,.0501),(.0007,.003,.0002),white,bevel=.00008)
    base.add_tube_sweep("Off",[(.0013*math.cos(t),-.085+.0013*math.sin(t),.0502)
                              for t in np.linspace(0,2*math.pi,24,endpoint=False)],.00024,white,closed_loop=True)
    cover = base.mat("ClearSwitchGuard",(.95,.97,.99),roughness=.13,opacity=.22,clearcoat=.9)
    for side in (-1,1):
        base.add_beveled_box(f"GuardSide{side+1}",(side*.013,-.091,.050),(.0011,.029,.006),cover)
        base.add_beveled_box(f"GuardEnd{side+1}",(0,-.091+side*.014,.050),(.027,.0011,.006),cover)
    base.add_beveled_box("HingedGuardLip",(0,-.103,.0531),(.027,.005,.00075),cover)
    plug=MeshAsset("SSI320",mass_kg=.042)
    black=plug.mat("FlameRetardantABS",(.032,.033,.035),roughness=.54)
    satin=plug.mat("BodyEdge",(.052,.054,.057),roughness=.46)
    pinmat=plug.mat("SolidBrass",(.68,.48,.17),metallic=.85,roughness=.31)
    slab(plug,"Shroud",keyed(.0242,.0166,.0042).difference(keyed(.0212,.0136,.00335)),0,SKIRT,black)
    for j,(x,y) in enumerate(PINS):
        block(plug,f"Blade{j}",(x,y,.009),(*BLADE,.014),pinmat,.00012)
    block(plug,"Body",(0,0,.031),(*BODY[:2],.030),black,.0024)
    for i in range(3):
        # Moulded parallel grip ribs on both sides.
        for sign in (-1,1):
            plug.add_beveled_box(f"Rib{i}_{int(sign>0)}",(0,sign*.0159,.025+i*.0025),
                                 (.026,.00038,.00075),satin,bevel=.00012)
    # Through apertures in the top cap reveal the dark shutter layer below.
    # The compound openings join a flat blade slot to a round-pin pocket.
    face = Polygon([(-.0188,-.0157),(.0188,-.0157),(.0188,.004),
                    (.016,.012),(.010,.0158),(-.010,.0158),(-.016,.012),(-.0188,.004)])
    top = face.buffer(-.0021).buffer(.0021,quad_segs=6)
    for side in (-1,1):
        cx = side*.0091
        blade = box(cx-.0035,-.0082,cx+.0035,-.0059)
        socket = blade.union(Point(cx-side*.0016,-.0056).buffer(.0026,quad_segs=8))
        top = top.difference(socket)
    earth = box(-.0017,.001,.0017,.0098).union(Point(0,.006).buffer(.0034,quad_segs=10))
    top = top.difference(earth)
    slab(plug,"SafetyDoorFace",top,.046,.050,satin)
    return {"base":base,"guide":guide,"deck":deck,"plug":plug}
