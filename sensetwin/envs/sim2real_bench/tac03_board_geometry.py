"""A3 desktop board and stand, and two-part Deli eraser shell."""
import math
from pathlib import Path

import numpy as np
from pxr import UsdGeom, UsdPhysics

from PIL import Image
from .mesh_kit import _write_mesh


def rounded(asset, name, sections, mat, with_collision=False):
    points=[]
    for width,length,r,z in sections:
        for i,(sx,sy) in enumerate(((1,1),(-1,1),(-1,-1),(1,-1))):
            for t in np.linspace(i*math.pi/2,(i+1)*math.pi/2,8):
                points.append((sx*(width/2-r)+r*math.cos(t),sy*(length/2-r)+r*math.sin(t),z))
    n=32
    faces=[tuple(reversed(range(n))),tuple(range(len(points)-n,len(points)))]
    faces.extend((j*n+i,j*n+(i+1)%n,(j+1)*n+(i+1)%n,(j+1)*n+i)
                 for j in range(len(sections)-1) for i in range(n))
    for layer in (("Visual","Collision") if with_collision else ("Visual",)):
        mesh=_write_mesh(asset.stage,f"{asset.root_path}/{layer}/{name}",np.array(points),
                         faces,mat if layer=="Visual" else None)
        if layer=="Collision":
            mesh.CreateVisibilityAttr("invisible")
            UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
            asset._bind_phys(mesh.GetPrim())


def board_details(board,stand):
    black=board.mat("BlackAnodizedFrame",(.025,.026,.027),roughness=.56,metallic=.45)
    caps=board.mat("MoldedBlackABS",(.018,.019,.020),roughness=.48)
    white=board.mat("Enamel",(.91,.92,.92),roughness=.33)
    rounded(board,"FrameBack",[(.298,.418,.007,-.008),(.300,.420,.007,-.007),
                               (.300,.420,.007,-.0025)],black,True)
    rounded(board,"EnamelFace",[(.292,.412,.005,-.003),(.292,.412,.005,0)],white)
    bounds=(.300,.420)
    for axis,span in enumerate(bounds):
        for side in (-1,1):
            p=[0.,0.,-.0015];p[axis]=side*(span/2-.002)
            size=[.292,.412,.004];size[axis]=.004
            board.add_col_box(f"Rail{axis}_{side+1}",p,size)
            board.add_beveled_box(f"Rail{axis}_{side+1}",p,size,black,bevel=.0009)
    for x in (-.143,.143):
        for y in (-.203,.203):
            name = f"CornerCap{int(x>0)}{int(y>0)}"
            rounded(board,name,[(.013,.013,.005,-.0078),(.014,.014,.0055,-.0065),
                                 (.014,.014,.0055,.0003),(.012,.012,.0048,.0011)],caps)
            UsdGeom.Xformable(board.stage.GetPrimAtPath(board.root_path+"/Visual/"+name)).AddTranslateOp(
                opSuffix="corner").Set((x,y,0))
    for side in (-1,1):
        suffix=str(side+1)
        orient=(-side*90,0,0)
        board.add_lathe("LockKnob"+suffix,[(.007,0),(.008,.001),(.008,.005),(.0065,.006), (0,.006)],
                        black,center=(0,side*.210,-.004),euler_deg=orient,segments=48)
        board.add_col_cylinder("Knob"+suffix,(0,side*.213,-.004),.008,.006,euler_deg=orient)
    steel=stand.mat("TubularSteel",(.028,.029,.031),roughness=.43,metallic=.58)
    pts=[(0,-.212,0),(.162,-.212,0)]
    for t in np.linspace(0,math.pi/2,8)[1:]:
        pts.append((.162+.008*math.sin(t),-.204-.008*math.cos(t),0))
    pts.append((.170,.204,0))
    for t in np.linspace(0,math.pi/2,8)[1:]:
        pts.append((.162+.008*math.cos(t),.204+.008*math.sin(t),0))
    pts.append((0,.212,0))
    stand.add_tube_sweep("BentUFrame",pts,.0033,steel)
    for i,(a,b) in enumerate(zip(pts,pts[1:])):
        stand.add_col_capsule(f"Tube{i}",a,b,.0033)


def eraser_details(eraser):
    felt=eraser.mat("DenseFelt",(.043,.044,.046),roughness=.99)
    seam=eraser.mat("CharcoalShell",(.053,.056,.058),roughness=.75)
    cap=eraser.mat("IvoryABS",(.87,.88,.85),roughness=.54)
    # The contact ribs collectively span the same 52 x 115 mm outer envelope.
    for i in range(8):
        x=(i-3.5)*.0065
        eraser.add_col_capsule(f"FeltRib{i}",(x,-.05425,.00325),(x,.05425,.00325),.00325)
    rounded(eraser,"FeltPad",[(.050,.113,.005,0),(.052,.115,.005,.0012),
                               (.052,.115,.005,.0065)],felt)
    rounded(eraser,"ShellBase",[(.051,.114,.006,.006),(.052,.115,.006,.008),
                               (.052,.115,.007,.012)],seam,True)
    rounded(eraser,"Grip",[(.051,.114,.007,.012),(.052,.115,.008,.014),
                           (.051,.112,.008,.023),(.046,.108,.008,.027),
                           (.040,.102,.008,.028)],cap,True)
    # Clean unbranded matte-ivory magnetic eraser cap (no commercial logo)
    rib = eraser.mat("IvoryGripRibs",(.76,.77,.74),roughness=.63)
    for side in (-1,1):
        for i,z in enumerate((.015,.0178,.0206)):
            x=side*(.02595-(z-.014)*.053)
            name=f"SideGrip{int(side>0)}_{i}"
            eraser.add_tube_sweep(name,[(x,-.043,z),(x,-.036,z),(x,.036,z),(x,.043,z)],.0005,rib)
            eraser.add_col_capsule(name,(x,-.043,z),(x,.043,z),.0005)
