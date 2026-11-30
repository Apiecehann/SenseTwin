"""Manufactured product surfaces for the charger scene (docs/02-tasks §52.5)."""
import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdShade
from sensetwin.sim.deps.charger_assets import rounded_box, finish, PIN_SIZE, PIN_X, PIN_CENTRE_Z, SLOT_SIZE, SLOT_MOUTH, SLOT_BEVEL

WHITE = (.79, .81, .83)
CASE = (.025, .030, .037)
PANEL = (.045, .052, .061)
BLACK = (.006, .008, .011)
SILVER = (.57, .61, .65)
COPPER = (.47, .29, .11)


def mesh(stage, path, points, faces, colour, metallic=0., roughness=.35, normals=None):
    points = np.asarray(points)
    faces = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
    area = np.linalg.norm(np.cross(points[faces[:, 1]]-points[faces[:, 0]],
                                  points[faces[:, 2]]-points[faces[:, 0]]), axis=1)
    faces = faces[area > 1e-14]
    obj = UsdGeom.Mesh.Define(stage, path)
    obj.CreatePointsAttr([tuple(p) for p in points])
    obj.CreateFaceVertexCountsAttr([3]*len(faces))
    obj.CreateFaceVertexIndicesAttr(faces.ravel().tolist())
    obj.CreateSubdivisionSchemeAttr('none')
    obj.CreateDoubleSidedAttr(True)
    if normals is not None:
        obj.CreateNormalsAttr([tuple(n) for n in normals])
        obj.SetNormalsInterpolation('vertex')
    finish(stage, obj.GetPrim(), colour, metallic, roughness)
    return obj


def solid(stage, path, centre, size, radius, colour, metallic=0., roughness=.35, **kw):
    segments = 10 if max(size) > .035 else 5 if max(size) > .008 else 3
    obj = rounded_box(stage, path, centre, size, radius, colour,
                      collision=False, segments=segments, metallic=metallic, **kw)
    finish(stage, obj.GetPrim(), colour, metallic, roughness)
    return obj


def contour(width, height, radius, centre=(0., 0.), z=0., segments=12):
    points = []
    for a in range(4):
        theta = np.linspace(a*np.pi/2, (a+1)*np.pi/2, segments+1)
        cx = (width/2-radius)*(1 if a in (0, 3) else -1)
        cy = (height/2-radius)*(1 if a in (0, 1) else -1)
        points.extend(np.c_[centre[0]+cx+radius*np.cos(theta),
                            centre[1]+cy+radius*np.sin(theta), np.full(len(theta), z)])
    return np.array(points)


def join(stage, path, first, second, colour, metallic=0., roughness=.35):
    n = len(first)
    faces = []
    for i in range(n):
        j = (i+1) % n
        faces.extend([(i, j, j+n), (i, j+n, i+n)])
    return mesh(stage, path, np.r_[first, second], faces, colour, metallic, roughness)


def plate(stage, path, size, centre, z, holes, colour, metallic=0.):
    """Flat rectangular surface with genuine rectangular openings."""
    x0, x1 = centre[0]-size[0]/2, centre[0]+size[0]/2
    y0, y1 = centre[1]-size[1]/2, centre[1]+size[1]/2
    xs = sorted(set([x0, x1]+[v for x,y,w,h in holes for v in (x-w/2, x+w/2)]))
    ys = sorted(set([y0, y1]+[v for x,y,w,h in holes for v in (y-h/2, y+h/2)]))
    assert all(x0-1e-8 <= x <= x1+1e-8 for x in xs)
    assert all(y0-1e-8 <= y <= y1+1e-8 for y in ys)
    points, faces = [], []
    for left, right in zip(xs, xs[1:]):
        for front, back in zip(ys, ys[1:]):
            mx, my = (left+right)/2, (front+back)/2
            if any(abs(mx-x) < w/2 and abs(my-y) < h/2 for x,y,w,h in holes):
                continue
            k = len(points)
            points.extend([(left,front,z),(right,front,z),(right,back,z),(left,back,z)])
            faces.extend([(k,k+1,k+2),(k,k+2,k+3)])
    return mesh(stage, path, points, faces, colour, metallic)


def flat_round(stage, path, size, radius, centre, z, holes, colour):
    outer = contour(*size, radius, centre, z)
    core = (size[0]-2*radius, size[1]-2*radius)
    inner = contour(*core, 0., centre, z)
    join(stage, path+'/border', outer, inner, colour)
    plate(stage, path+'/face', core, centre, z, holes, colour)


def opening(stage, path, centre, size, radius, top, bottom, colour, metallic=0., bevel=.00045):
    """Rounded mouth, bevel and full-depth interior walls; no cap."""
    square = contour(*size, 0., centre, top)
    mouth = contour(*size, radius, centre, top)
    inner = (size[0]-2*bevel, size[1]-2*bevel)
    r = max(radius-bevel, .0001)
    low = contour(*inner, r, centre, top-bevel)
    join(stage, path+'/corners', square, mouth, colour, metallic)
    join(stage, path+'/bevel', mouth, low, colour, metallic, .22 if metallic else .32)
    join(stage, path+'/walls', low, contour(*inner, r, centre, bottom), colour, metallic)


def wire(stage, path, points, radius, colour, metallic=0., closed=False):
    centres = np.asarray(points)
    if closed:
        centres = np.r_[centres, centres[:1]]
    vertices, normals, faces = [], [], []
    sides = 20
    for i, c in enumerate(centres):
        tangent = centres[min(i+1,len(centres)-1)]-centres[max(i-1,0)]
        tangent /= np.linalg.norm(tangent)
        guide = np.array([0.,0.,1.]) if abs(tangent[2]) < .9 else np.array([0.,1.,0.])
        across = np.cross(tangent, guide); across /= np.linalg.norm(across)
        up = np.cross(tangent, across)
        for a in np.arange(sides)*2*np.pi/sides:
            normal = across*np.cos(a)+up*np.sin(a)
            r = radius if np.isscalar(radius) else radius[i]
            vertices.append(c+r*normal); normals.append(normal)
    for i in range(len(centres)-1):
        for j in range(sides):
            a = i*sides+j; b = i*sides+(j+1)%sides
            faces.extend([(a,b,b+sides),(a,b+sides,a+sides)])
    return mesh(stage,path,vertices,faces,colour,metallic,.38,normals)


def prong(stage, root, x):
    frame = UsdGeom.Xform.Define(stage, root)
    frame.AddTranslateOp().Set(Gf.Vec3d(x,0,PIN_CENTRE_Z))
    frame.AddOrientOp().Set(Gf.Quatf(Gf.Rotation(Gf.Vec3d(1,1,1),120).GetQuat()))
    solid(stage,root+'/blade',(0,0,0),(PIN_SIZE[1],PIN_SIZE[2],PIN_SIZE[0]),.00035,SILVER,1.,.2,
          open_top=True,open_bottom=True)
    hole = (0.,-.005,.0024,.0024)
    for name,z in [('front',.002),('back',-.002)]:
        plate(stage,root+'/'+name,(.0063,.0213),(0,0),z,[hole],SILVER,1.)
        join(stage,root+'/'+name+'_rim',contour(.0024,.0024,0.,(0,-.005),z),
             contour(.0024,.0024,.0012,(0,-.005),z),SILVER,1.,.2)
    join(stage,root+'/bore',contour(.0024,.0024,.0012,(0,-.005),.002),
         contour(.0024,.0024,.0012,(0,-.005),-.002),SILVER,1.,.25)


def adapter(stage, root):
    solid(stage,root+'/shell',(0,0,0),(.048,.032,.055),.004,WHITE,roughness=.24,open_top=True)
    port = (0.,0.,.0104,.0046)
    plate(stage,root+'/top',(.040,.024),(0,0),.0275,[port],WHITE)
    opening(stage,root+'/port_seat',(0,0),(.0104,.0046),.0020,.0275,.024,
            (.18,.20,.22),bevel=.00045)
    opening(stage,root+'/usb_c_shell',(0,0),(.0094,.0036),.0017,.02715,.0228,
            SILVER,1.,bevel=.00020)
    solid(stage,root+'/port_back',(0,0,.0226),(.009,.0032,.0004),.00015,BLACK)
    solid(stage,root+'/tongue',(0,0,.0244),(.0066,.0007,.0031),.00025,(.08,.09,.105))
    for i,x in enumerate(np.linspace(-.0026,.0026,10)):
        solid(stage,root+f'/contact_{i}',(x,-.00040,.0254),(.00022,.0001,.0011),.00004,COPPER,1.)
    # The injection-moulded cap has a continuous parting seam and a shallow lip.
    seam = contour(.04804,.03204,.00402,z=-.0192,segments=20)
    wire(stage,root+'/cap_joint',seam,.00010,(.36,.39,.42),closed=True)
    join(stage,root+'/cap_band',contour(.04804,.03204,.00402,z=-.01935),
         contour(.04804,.03204,.00402,z=-.0233),(.73,.76,.79),roughness=.29)
    for name,x in zip(('left','right'),PIN_X):
        solid(stage,root+'/collar_'+name,(x,0,-.02765),(.006,.009,.0011),.0005,(.68,.70,.73))
        prong(stage,root+'/pin_'+name,x)


def strip(stage, root):
    solid(stage,root+'/housing',(0,0,.016),(.07,.32,.032),.003,CASE,roughness=.31,open_top=True)
    outlets = [(0,y,.057,.063) for y in (-.075,0,.075)]
    usb = [(x,.132,.011,.020) for x in (-.017,0,.017)]
    switch = (0.,-.133,.046,.028)
    plate(stage,root+'/deck',(.064,.314),(0,0),.032,outlets+usb+[switch],CASE)
    wire(stage,root+'/housing_joint',contour(.07003,.32003,.00302,z=.009,segments=20),
         .00012,(.075,.085,.10),closed=True)
    for i,(_,y,w,h) in enumerate(outlets):
        prefix = root+f'/outlet_{i}'
        opening(stage,prefix+'/seam',(0,y),(w,h),.0045,.032,.0312,BLACK,bevel=.00025)
        holes = [(x,y,*SLOT_MOUTH) for x in PIN_X] + [(0,y+.020,.006,.009)]
        flat_round(stage,prefix+'/panel',(.0558,.0618),.0034,(0,y),.032,holes,PANEL)
        for j,(x,cy,w,h) in enumerate(holes):
            bottom = .0082 if j < 2 else .028
            opening(stage,prefix+f'/slot_{j}',(x,cy),(w,h),.0005 if j < 2 else .00085,.032,bottom,PANEL,
                    bevel=SLOT_BEVEL if j < 2 else .0003)
            well_size=SLOT_SIZE if j < 2 else (w-.001,h-.001)
            solid(stage,prefix+f'/well_{j}',(x,cy,bottom),(*well_size,.0002),.00008,BLACK)
            if j < 2:
                spring_x=SLOT_SIZE[0]/2-.00015
                for side,dx in [('left',-spring_x),('right',spring_x)]:
                    solid(stage,prefix+f'/spring_{j}_{side}',(x+dx,cy,.016),(.0002,.005,.009),
                          .00008,COPPER,.85,.3)
    opening(stage,root+'/switch_frame',(0,-.133),(.046,.028),.003,.032,.030,BLACK,bevel=.0008)
    frame = UsdGeom.Xform.Define(stage,root+'/rocker')
    frame.AddTranslateOp().Set(Gf.Vec3d(0,-.133,.0326))
    frame.AddRotateXOp().Set(5.)
    solid(stage,root+'/rocker/cap',(0,0,0),(.042,.023,.0034),.0016,(.09,.10,.115),roughness=.24)
    a = np.linspace(np.pi/4, 7*np.pi/4, 45)
    wire(stage,root+'/rocker/power_arc',np.c_[.003*np.sin(a),.003*np.cos(a),np.full(len(a),.00175)],
         .00013,(.68,.73,.78))
    wire(stage,root+'/rocker/power_line',[(0,.0012,.00175),(0,.004,.00175)],.00013,(.68,.73,.78))
    led = solid(stage,root+'/led',(.025,-.132,.0323),(.0018,.004,.0007),.0003,(.035,.48,.12),roughness=.2)
    shader = UsdShade.Shader.Get(stage,str(led.GetPath())+'/Material/Surface')
    shader.CreateInput('emissiveColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.025,.25,.05))
    for i,(x,y,w,h) in enumerate(usb):
        prefix = root+f'/usb_{i}'
        opening(stage,prefix+'/rim',(x,y),(w,h),.0012,.032,.026,BLACK,bevel=.00045)
        opening(stage,prefix+'/metal',(x,y),(.0097,.0187),.00065,.0317,.0263,SILVER,1.,bevel=.0002)
        solid(stage,prefix+'/back',(x,y,.026),(.0085,.017,.0005),.0002,BLACK)
        solid(stage,prefix+'/tongue',(x-.0018,y,.0295),(.0025,.014,.0038),.00035,(.025,.18,.38))
        for j,dy in enumerate(np.linspace(-.005,.005,4)):
            solid(stage,prefix+f'/contact_{j}',(x-.00045,y+dy,.0303),(.00015,.0012,.0025),.00006,COPPER,1.)
    # A moulded boot transitions into a smooth cubic sweep instead of straight segments.
    controls = np.array([[0,.158,.016],[0,.178,.013],[.004,.201,.005],
                         [.024,.245,.0036],[.058,.30,.0036],[.075,.36,.0036]])
    smooth = []
    padded = np.r_[controls[:1],controls,controls[-1:]]
    for i in range(1,len(padded)-2):
        a,b,c,d = padded[i-1:i+3]
        for t in np.linspace(0,1,24,endpoint=False):
            smooth.append(.5*(2*b+(-a+c)*t+(2*a-5*b+4*c-d)*t*t+(-a+3*b-3*c+d)*t*t*t))
    smooth.append(controls[-1])
    wire(stage,root+'/cord',smooth,.0035,(.018,.021,.026))
    boot_y = np.linspace(.158,.184,12)
    wire(stage,root+'/boot_core',np.c_[np.zeros(12),boot_y,.016-(boot_y-.158)*.15],
         np.linspace(.0058,.0035,12),BLACK)
    for i,y in enumerate(np.linspace(.161,.181,8)):
        a = np.linspace(0,2*np.pi,49)[:-1]
        radius = .0058-i*.00024
        z = .016-(y-.158)*.15
        wire(stage,root+f'/boot_rib_{i}',np.c_[radius*np.cos(a),np.full(len(a),y),z+radius*np.sin(a)],
             .00055,BLACK,closed=True)


def add_product_details(stage, root, kind):
    path = '/'+root+'/product'
    UsdGeom.Xform.Define(stage,path)
    if kind == 'charger':
        adapter(stage,path)
    else:
        strip(stage,path)
