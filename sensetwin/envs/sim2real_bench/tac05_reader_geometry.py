"""Physical reader channel, purchase-photo label and beech stand; all lengths in metres."""
from pathlib import Path
import math

import numpy as np
from pxr import Sdf, UsdGeom, UsdPhysics
from .mesh_kit import MeshAsset, bind_pbr_material, _write_mesh

SLOT_X, GAP, FLOOR = -0.004, 0.0028, 0.013


def block(asset,name,center,size,material,bevel=0.0005):
    asset.add_col_box(name,center,size)
    return asset.add_beveled_box(name,center,size,material,bevel=bevel)


def decal(asset,material,points):
    _write_mesh(asset.stage,asset.root_path+"/Visual/ModelLabel",np.asarray(points),
                [(0,1,2,3)],material,uvs=[(0,0),(1,0),(1,1),(0,1)])


def guide_wall(asset, sign, height, material):
    # End flares and the bevel at the upper lip are part of the contact profile.
    outer=sign*.021
    rows=[(-.075,.0022),(-.069,0),(.069,0),(.075,.0022)]
    for j,((y0,f0),(y1,f1)) in enumerate(zip(rows,rows[1:])):
        for k,(z0,z1,b0,b1) in enumerate(((.007,height-.0013,0,0),(height-.0013,height,0,.0010))):
            pts=[]
            for z,flare in ((z0,b0),(z1,b1)):
                for y,f in ((y0,f0),(y1,f1)):
                    inner=SLOT_X+sign*(GAP/2+flare+f)
                    pts.extend(((min(outer,inner),y,z),(max(outer,inner),y,z)))
            faces=[(0,2,3,1),(4,5,7,6),(0,1,5,4),(2,6,7,3),(0,4,6,2),(1,3,7,5)]
            tag=f"Guide{sign+1}_{j}_{k}"
            _write_mesh(asset.stage,asset.root_path+"/Visual/"+tag,np.asarray(pts),faces,material)
            mesh=_write_mesh(asset.stage,asset.root_path+"/Collision/"+tag,np.asarray(pts),faces)
            mesh.CreateVisibilityAttr("invisible")
            UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")


def assets():
    reader=MeshAsset("RuizheyitongReader",kinematic=True)
    white=reader.mat("IvoryABS",(.75,.75,.72),roughness=.57)
    seam=reader.mat("LowerMoulding",(.58,.59,.57),roughness=.63)
    floor=reader.mat("GuideBed",(.16,.17,.16),roughness=.67)
    block(reader,"Plinth",(0,0,.0035),(.041,.149,.007),seam,.001)
    block(reader,"Bed",(0,0,.010),(.0415,.149,.006),floor)
    for sign,height in ((-1,.037),(1,.038)):
        guide_wall(reader,sign,height,white)
    # A magnetic swipe head is crowned along the travel axis. The blank PVC
    # passes its face just as a striped card would during a mechanical swipe.
    steel=reader.mat("ReadHeadMetal",(.39,.40,.41),metallic=.76,roughness=.38)
    span=[(-.008,.00155),(-.005,.00092),(0,.00058),(.005,.00092),(.008,.00155)]
    for j,((y0,x0),(y1,x1)) in enumerate(zip(span,span[1:])):
        pts=[(SLOT_X+x,y,z) for z in (.020,.030) for y,x0_ in ((y0,x0),(y1,x1))
             for x in (x0_,.00185)]
        faces=[(0,2,3,1),(4,5,7,6),(0,1,5,4),(2,6,7,3),(0,4,6,2),(1,3,7,5)]
        name="ReadHead"+str(j)
        _write_mesh(reader.stage,reader.root_path+"/Visual/"+name,np.asarray(pts),faces,steel)
        mesh=_write_mesh(reader.stage,reader.root_path+"/Collision/"+name,np.asarray(pts),faces)
        mesh.CreateVisibilityAttr("invisible")
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    for j,(y,col) in enumerate(((-.061,(.025,.28,.048)),(-.047,(.31,.016,.012)))):
        led=reader.mat("LED"+str(j),col,roughness=.25)
        reader.add_lathe("Indicator"+str(j),[(.0012,0),(.0012,.00015),(.0008,.00045),(0,.00055)],
                         led,center=(.009,y,.038),segments=24)
    label=bind_pbr_material(reader.stage,reader.mat_root+"/PrintedLabel",
                            texture_file=Path(__file__).with_name("tac05_reader_badge.png"),roughness=.65)
    decal(reader,label,[(.016,.046,.03806),(.016,.068,.03806),(.005,.068,.03806),(.005,.046,.03806)])
    mould = reader.mat("MouldPartingLine",(.41,.42,.40),roughness=.67)
    lip = reader.mat("IvoryRaisedLettering",(.68,.69,.66),roughness=.43)
    seam_points = [(.02106,y,z) for y,z in ((-.074,.007),(-.020,.007),(-.017,.0185),
                                             (.018,.0185),(.021,.007),(.074,.007))]
    reader.add_tube_sweep("ServicePanelSeam",seam_points,.00038,mould,segments=10)
    x,y,z=.009,-.005,.03814
    arrow=[(-.00135,-.017),(.00135,-.017),(.00135,.008),(.0036,.008),
           (0,.0155),(-.0036,.008),(-.00135,.008)]
    reader.add_extruded_polygon("SwipeArrow",[(x+dx,y+dy) for dx,dy in arrow],
                                z-.00010,z+.00044,lip)
    # A loose oval USB bundle lies behind the reader. Each turn is displaced
    # sideways by one cable diameter where the two runs lie on the felt.
    from scipy.interpolate import CubicSpline
    rubber=reader.mat("GreyCablePVC",(.44,.46,.47),roughness=.66)
    knots=[(-.020,-.052,.018),(-.030,-.055,.013),(-.037,-.049,.005)]
    for t in np.linspace(-math.pi/2,3.5*math.pi,41):
        u=(t+math.pi/2)/(4*math.pi)
        knots.append((-.079-.008*u+.018*math.cos(t),.002+.052*math.sin(t),.002+.003*u))
    knots.extend([(-.070,-.050,.005),(-.056,-.056,.0038),(-.055,-.073,.0035)])
    knots=np.asarray(knots)
    arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(knots,axis=0),axis=1))]
    cord=CubicSpline(arc,knots,axis=0)(np.linspace(0,arc[-1],145))
    cord[:,2]=np.maximum(cord[:,2],.0018)
    reader.add_tube_sweep("BundledUSBLead",cord,.0018,rubber,segments=12)
    for j in range(0,len(cord)-1,4):
        reader.add_col_capsule(f"Cable{j}",cord[j],cord[j+4],.0018)
    block(reader,"USBHandle",(-.055,-.082,.004),(.014,.019,.008),rubber,.0013)
    metal=reader.mat("USBMetal",(.54,.55,.57),metallic=.83)
    block(reader,"USBPlug",(-.055,-.096,.004),(.012,.010,.0045),metal,.0003)

    stand=MeshAsset("CardStand",kinematic=True)
    wood=bind_pbr_material(stand.stage,stand.mat_root+"/Beech",
                            texture_file=Path(__file__).with_name("tac05_beech.png"),roughness=.67)
    parts=[("Bed",0,.040,.005,.010)]
    for side in (-1,1):
        w=.020-.000775
        parts.append(("Wall"+str(side+1),side*(.000775+w/2),w,.015,.010))
    for name,x,w,z,h in parts:
        mesh=block(stand,name,(x,0,z),(w,.080,h),wood,.00023)
        pts=np.asarray(mesh.GetPointsAttr().Get())+np.array([x,0,z])
        ix=np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        offset=0
        uv=[]
        for n in mesh.GetFaceVertexCountsAttr().Get():
            face=pts[ix[offset:offset+n]]
            axis=np.abs(np.cross(face[1]-face[0],face[2]-face[0])).argmax()
            u=0.5+(face[:,1]/.081 if axis!=1 else face[:,0]/.081)
            v=0.5+(face[:,0]/.024 if axis==2 else face[:,2]/.023)
            uv.extend((float(a),float(b)) for a,b in zip(u,v))
            offset+=n
        UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st").Set(uv)

    card=MeshAsset("WhitePVC",mass_kg=.0048)
    card.set_friction(1.00,.85,.0)
    pvc=card.mat("BlankPVC",(.93,.94,.93),roughness=.44,clearcoat=.12)
    outline=[]
    for j,(a,b) in enumerate(((1,1),(-1,1),(-1,-1),(1,-1))):
        for t in np.linspace(j*math.pi/2,(j+1)*math.pi/2,9):
            outline.append((a*(.04275-.00318)+.00318*math.cos(t),b*(.027-.00318)+.00318*math.sin(t)))
    n=len(outline)
    pts=np.array([(x,y,z) for x in (-.00038,.00038) for y,z in outline])
    faces=[tuple(reversed(range(n))),tuple(range(n,2*n))]
    faces.extend((j,(j+1)%n,n+(j+1)%n,n+j) for j in range(n))
    _write_mesh(card.stage,card.root_path+"/Visual/Card",pts,faces,pvc)
    mesh=_write_mesh(card.stage,card.root_path+"/Collision/Card",pts,faces)
    mesh.CreateVisibilityAttr("invisible")
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    card._bind_phys(mesh.GetPrim())
    for actor in (reader,stand,card):
        for prim in actor.stage.Traverse():
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                prim.CreateAttribute("newton:contactGap",Sdf.ValueTypeNames.Float).Set(.00018)
    return tuple(o.export("tac05_"+o.root_name) for o in (reader,stand,card))
