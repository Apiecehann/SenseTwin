"""Metric meshes for the salt-filled 200 mL PET bottle and white closure."""
import math

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdLux

from .mesh_kit import MeshAsset, _write_mesh

CAP_BOTTOM = 0.113
PITCH = 0.00265
TURNS = 2.08
ROOT_Z = .1145


def helical_rib(asset, name, angles, z_start, root_radius, crest_radius, material):
    # Trapezoidal sections approximate the PET thread flanks, independently
    # convex between azimuth samples. The same vertices define render and contact.
    from .mesh_kit import _write_mesh
    profile = [(root_radius,-.00058),(crest_radius,-.00025),
               (crest_radius,.00025),(root_radius,.00058)]
    faces = [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
    edges = [[(r*math.cos(t),r*math.sin(t),z_start+PITCH*t/math.tau+z)
              for r,z in profile] for t in angles]
    for i,(a,b) in enumerate(zip(edges,edges[1:])):
        points = np.array(a+b)
        ordered = []
        for face in faces:
            pts = points[list(face)]
            direction = np.cross(pts[1]-pts[0],pts[2]-pts[0])
            ordered.append(face if np.dot(direction,pts.mean(0)-points.mean(0))>0 else face[::-1])
        for kind in ("Visual","Collision"):
            m = _write_mesh(asset.stage,f"{asset.root_path}/{kind}/{name}{i}",points,ordered,material if kind=="Visual" else None)
            if kind=="Collision":
                m.MakeInvisible()
                UsdPhysics.CollisionAPI.Apply(m.GetPrim())
                UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr("convexHull")


def bottle_assets():
    jar = MeshAsset("SaltBottle", mass_kg=0.252)
    cap = MeshAsset("WhiteClosure", mass_kg=0.0045)
    cap_mass = UsdPhysics.MassAPI(cap.root.GetPrim())
    cap_mass.CreateCenterOfMassAttr(Gf.Vec3f(0.,0.,.0095))
    cap_mass.CreateDiagonalInertiaAttr(Gf.Vec3f(.72e-6,.72e-6,1.20e-6))
    fill_mass = UsdPhysics.MassAPI(jar.root.GetPrim())
    fill_mass.CreateCenterOfMassAttr(Gf.Vec3f(0.,0.,.0530))
    fill_mass.CreateDiagonalInertiaAttr(Gf.Vec3f(.000285,.000285,.0000893))
    resin = jar.mat("ClearPET", (.91,.96,.96), opacity=.22, roughness=.14, ior=1.57,
                    clearcoat=.88,clearcoat_roughness=.08)
    neck = jar.mat("PETMouth", (.84, .86, .85), roughness=.53)
    salt = jar.mat("WhiteSalt", (.94, .94, .90), roughness=.99)
    pp = cap.mat("MatteWhitePP", (.91,.90,.88), roughness=.76)
    profile = [(0,0),(.021,0),(.0248,.0008),(.0266,.0028),(.0275,.006),
               (.0275,.073),(.0273,.082),(.0263,.089),(.0246,.095),
               (.0221,.1005),(.0191,.1055),(.0165,.109),(.0162,.110)]
    shell = jar.add_lathe("RoundedBottle", profile, resin, segments=80)
    tangent=np.gradient(np.asarray(profile),axis=0)
    tangent/=np.linalg.norm(tangent,axis=1,keepdims=True)
    shell.CreateNormalsAttr([Gf.Vec3f(float(dz*math.cos(t)),float(dz*math.sin(t)),float(-dr))
                             for dr,dz in tangent for t in np.linspace(0,math.tau,80,endpoint=False)])
    shell.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    inside = [(max(0,r-.00065),z+.0006 if z<.007 else z) for r,z in profile]
    jar.add_lathe("PackedWhiteSalt",inside+[(0,.110)],salt,segments=80)
    # The pad sees a circular wall. A separate planar PET foot supports the
    # filled bottle, and the lathed shoulder leaves room for the screw skirt.
    jar.add_col_cylinder("FlatFoot",(0,0,.0004),.021,.0008)
    jar.add_col_cylinder("FilledVolume",(0,0,.0395),.0275,.067)
    for name,section in (("Heel",[(0,.0008)]+profile[2:5]+[(0,.006)]),
                         ("Shoulder",[(0,.073)]+profile[5:]+[(0,.110)])):
        hull = jar.add_lathe(name,section,resin,segments=48)
        path = jar.root_path+"/Collision/"+name
        rename = Sdf.BatchNamespaceEdit()
        rename.Add(hull.GetPath(),path)
        jar.stage.GetRootLayer().Apply(rename)
        prim = jar.stage.GetPrimAtPath(path)
        UsdGeom.Imageable(prim).MakeInvisible()
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
    jar.add_lathe("Finish", [(.0162,.110),(.0183,.1103),(.0183,.1122),
                  (.0162,.1125),(.0162,.1238),(.0159,.1247),(.0147,.1247),
                  (.0145,.1238),(.0145,.109)], neck, segments=72)
    jar.add_col_hollow_wedges("Neck", .1169, .0162, .0162, .0138, wall=.00165, segments=16, closed_bottom=False)
    jar.add_col_hollow_wedges("Rim", .12425, .0162, .0159, .0009, wall=.00155, segments=16, closed_bottom=False)
    jar.add_col_hollow_wedges("SupportRing", .1111, .0183, .0183, .0019,
                              wall=.0038, segments=24, closed_bottom=False)
    jar.add_lathe("Contents", [(0,.1098),(.0146,.1098),(.0146,.1100),(0,.1100)], salt)
    helical_rib(jar,"Male",np.linspace(-.45*math.tau,(TURNS+1)*math.tau,86),ROOT_Z,.0161,.01755,neck)
    # Three internal thread segments sit in the same groove, one pitch apart
    # per full revolution. They transmit axial load directly to the male flank.
    for i in range(3):
        start = i*math.tau/3
        helical_rib(cap,f"Female{i}_",np.linspace(start,start+.46,4),
                    ROOT_Z-CAP_BOTTOM+PITCH/2,.01794,.01677,pp)
    # The breakaway band stays on the neck when the threaded cap rises.
    band = jar.mat("TamperBandPP",(.91,.90,.88),roughness=.68)
    jar.add_lathe("TamperBand",[(.01795,.11235),(.0186,.11235),(.01895,.11265),
                  (.01895,.11400),(.0186,.11425),(.01795,.11425)],band,segments=96)
    cap.add_lathe("ClosureCrown",[(.0179,.0016),(.01855,.0016),(.01855,.0137),
                  (.01835,.01455),(.0178,.015),(0,.015),(0,.0136),(.01775,.0136),
                  (.0179,.0016)],pp,segments=112)
    # Rounded rib crests remain inside the nominal 38-mm molded diameter.
    ribs=56
    samples=ribs*6
    points=[]
    for z,relief in ((.0020,0),(.0027,.00045),(.0129,.00045),(.01365,0)):
        for i in range(samples):
            angle=math.tau*i/samples
            radius=.01856+relief*(.5+.5*math.cos(ribs*angle))**1.6
            points.append((radius*math.cos(angle),radius*math.sin(angle),z))
    faces=[(j*samples+i,j*samples+(i+1)%samples,(j+1)*samples+(i+1)%samples,(j+1)*samples+i)
           for j in range(3) for i in range(samples)]
    _write_mesh(cap.stage,cap.root_path+"/Visual/KnurledGrip",np.asarray(points),faces,pp)
    cap.add_col_hollow_wedges("Skirt", .0068, .019, .019, .0136, wall=.00115,
                              segments=24, closed_bottom=False)
    cap.add_col_cylinder("FlatTop", (0,0,.0143), .0187, .0014)
    return jar, cap

def bottle_lighting(stage):
    # A vertical stripbox places a narrow highlight across the PET shoulder
    # and fluted closure, while the existing studio lights illuminate the salt.
    strip = UsdLux.RectLight.Define(stage,"/World/envs/env_0/LabStudio/BottleStrip")
    strip.CreateWidthAttr(.072)
    strip.CreateHeightAttr(.52)
    strip.CreateIntensityAttr(2900.)
    strip.CreateDiffuseAttr(.30)
    strip.CreateSpecularAttr(1.)
    strip.GetPrim().CreateAttribute("visibleInPrimaryRay",Sdf.ValueTypeNames.Bool).Set(False)
    eye,aim = Gf.Vec3d(.66,.22,.13),Gf.Vec3d(.43,0,.077)
    strip.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye,aim,Gf.Vec3d(0,0,1)).GetInverse())
