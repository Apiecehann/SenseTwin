"""Material-space sheet meshes and independent shape metrics (tasks section 48)."""
import numpy as np

CAPACITY = 2048
MODES = ('sheet_snap', 'sheet_drape', 'sheet_flatten', 'sheet_band', 'sheet_layers')
REFERENCES = dict(zip(MODES, ('Fling-and-Snap-Sheet', 'Drape-and-Pull-over-Edge',
                            'Flatten-Crumpled-Sheet', 'Straighten-and-Loop-Rope', 'Rub-Sheet-on-Sheet')))


def grid_mesh(x,y,z):
    x,y,z=np.broadcast_arrays(x,y,z)
    if x.ndim!=2 or min(x.shape)<2:
        raise ValueError('sheet grid requires two nontrivial axes')
    nx,ny=x.shape
    points=np.stack((x,y,z),axis=-1).reshape(-1,3)
    faces=[]
    for i in range(nx-1):
        for j in range(ny-1):
            a=i*ny+j
            faces.extend(((a,a+ny,a+ny+1),(a,a+ny+1,a+1)))
    return points.astype(np.float32),np.asarray(faces,np.int32)


def slack_sheet():
    """A 160 mm wide strip with 220 mm chord and about 246 mm arc length."""
    x,s=np.meshgrid(np.linspace(.42,.58,25),np.linspace(0.,1.,33),indexing='ij')
    return grid_mesh(x,-.103+.22*s,.025+.05*np.sin(np.pi*s))


def corrugated_sheet():
    x,s=np.meshgrid(np.linspace(.42,.58,25),np.linspace(0.,1.,33),indexing='ij')
    return grid_mesh(x,-.02+.216*s,.024+.012*(1.-np.cos(4*np.pi*s)))


def draped_sheet():
    """Rounded 15 mm crossbar, spread tails and a 16 mm horizontal clip exit."""
    x,s=np.meshgrid(np.linspace(.43,.57,25),np.linspace(-1.,1.,49),indexing='ij')
    # Both tails follow the tangent down the bar's vertical sides. The sampled
    # middle is a semicircle with the 1.5 mm particle radius outside the bar.
    tail=np.maximum(np.abs(s)-.4,0.)/.6
    central=np.clip(s/.4,-1.,1.)
    y=.08+.0165*np.sin(np.pi*central/2)
    z=.10+.0165*np.cos(np.pi*central/2)-.07*tail
    points,triangles=grid_mesh(x,y,z)
    grid=points.reshape(25,49,3)
    material=np.linspace(-1.,1.,49)
    free=np.abs(material)>.4
    progress=(1.-np.abs(material))/.6
    knee=(2.*(2./48.))/.6
    rise=np.clip((progress-knee)/(1.-knee),0.,1.)
    inward=np.where(progress<=knee,.016*progress/knee,.016+.024*rise)
    grid[:,free,1]=(.08+np.sign(material[free])*(.0565-inward[free]))[None,:]
    grid[:,free,2]=(.03+.07*rise[free])[None,:]
    return points,triangles


def curved_band():
    """A 12 mm wide, 300 degree curved band; not a volumetric rope."""
    across,t=np.meshgrid(np.linspace(-.006,.006,3),np.linspace(0.,5*np.pi/3,65),indexing='ij')
    radius=.06+across
    return grid_mesh(.5+radius*np.cos(t),.075+radius*np.sin(t),np.full_like(t,.025))


def mesh_edges(triangles):
    triangles=np.asarray(triangles)
    return np.unique(np.sort(np.concatenate((triangles[:,[0,1]],triangles[:,[1,2]],triangles[:,[2,0]])),axis=1),axis=0)


def edge_stretch(points,rest,triangles):
    edges=mesh_edges(triangles)
    denominator=np.linalg.norm(rest[edges[:,1]]-rest[edges[:,0]],axis=1)
    return np.linalg.norm(points[edges[:,1]]-points[edges[:,0]],axis=1)/denominator


def centreline(points,width_nodes,length_nodes):
    points=np.asarray(points)
    if points.shape!=(width_nodes*length_nodes,3):
        raise ValueError('sheet topology differs from its declared grid')
    return points.reshape(width_nodes,length_nodes,3).mean(0)


def straightness(points,width_nodes,length_nodes,material_length):
    line=centreline(points,width_nodes,length_nodes)
    return float(np.linalg.norm(line[-1]-line[0])/material_length)


def projected_area(points,triangles):
    """Approximate XY coverage union using 256 midpoint scanlines.

    Overlapping triangles cover the support only once. Each scanline intersects
    all projected triangles, then merges their Y intervals before integration.
    The fixed quadrature is translation invariant and has no raster cell padding.
    """
    face=np.asarray(points,dtype=float)[triangles,:2]
    if not len(face):
        return 0.
    left,right=float(face[:,:,0].min()),float(face[:,:,0].max())
    if right<=left:
        return 0.
    count=256
    dx=(right-left)/count
    end=np.roll(face,-1,axis=1)
    edge_x=end[:,:,0]-face[:,:,0]
    edge_min=np.minimum(face[:,:,0],end[:,:,0])
    edge_max=np.maximum(face[:,:,0],end[:,:,0])
    slope=np.divide(end[:,:,1]-face[:,:,1],edge_x,out=np.zeros_like(edge_x),where=edge_x!=0.)
    span_min,span_max=edge_min.min(axis=1),edge_max.max(axis=1)
    covered=0.
    for scan in left+(np.arange(count)+.5)*dx:
        active=(scan>=span_min) & (scan<span_max)
        if not active.any():
            continue
        crosses=(scan>=edge_min[active]) & (scan<edge_max[active])
        vertices=face[active]
        y=vertices[:,:,1]+(scan-vertices[:,:,0])*slope[active]
        low=np.where(crosses,y,np.inf).min(axis=1)
        high=np.where(crosses,y,-np.inf).max(axis=1)
        valid=(crosses.sum(axis=1)>=2) & (high>low)
        order=np.argsort(low[valid])
        low,high=low[valid][order],high[valid][order]
        if not len(low):
            continue
        previous=np.r_[-np.inf,np.maximum.accumulate(high)[:-1]]
        covered+=np.maximum(0.,high-np.maximum(low,previous)).sum()
    return float(covered*dx)


def sheet_spec(mode):
    if mode == 'sheet_layers':
        lx, ly = np.meshgrid(np.linspace(.39, .61, 29), np.linspace(-.05, .21, 35), indexing='ij')
        ux, uy = np.meshgrid(np.linspace(.43, .57, 21), np.linspace(-.01, .17, 25), indexing='ij')
        lower, lt = grid_mesh(lx, ly, np.full_like(lx, .0215))
        upper, ut = grid_mesh(ux, uy, np.full_like(ux, .025))
        fixed = np.flatnonzero((lx == lx.min()) | (lx == lx.max()) | (ly == ly.min()) | (ly == ly.max()))
        return dict(points=np.concatenate((lower, upper)), triangles=np.concatenate((lt, ut+len(lower))),
                    width_nodes=21, length_nodes=25, near=np.array([], dtype=int), far=np.array([], dtype=int),
                    material_ids=np.arange(len(lower), len(lower)+len(upper)), lower_ids=np.arange(len(lower)),
                    lower_triangles=lt, clip_centre=np.array((.45, -.17, .056), np.float32),
                    material_length=.18, fixed=fixed)
    factories = dict(zip(MODES[:4], (slack_sheet, draped_sheet, corrugated_sheet, curved_band)))
    points, triangles = factories[mode]()
    nx, ny = (3, 65) if mode == 'sheet_band' else (25, 49 if mode == 'sheet_drape' else 33)
    near = np.arange(nx)*ny
    far = near+ny-1
    centre = points[near].mean(0)+np.array((0., 0., .036))
    if mode == 'sheet_flatten':
        centre = np.array((.45, -.17, .056))
    line = centreline(points, nx, ny)
    return dict(points=points, triangles=triangles, width_nodes=nx, length_nodes=ny,
                near=near, far=far, clip_centre=centre.astype(np.float32),
                material_length=float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum()),
                fixed=far if mode in ('sheet_snap', 'sheet_band') else np.array([], dtype=int))


def tool_parts(mode):
    """Physical clamp jaws span the attached edge; a narrow handle stays graspable."""
    if mode in ('sheet_flatten', 'sheet_layers'):
        footprint = (.09, .08, .01) if mode == 'sheet_layers' else (.19, .06, .01)
        return (('foot', footprint, (0., 0., -.031)),
                ('handle', (.034, .025, .06), (0., 0., .004)))
    width = .02 if mode == 'sheet_band' else (.15 if mode == 'sheet_drape' else .17)
    return (('lower_jaw', (width, .012, .003), (0., 0., -.039)),
            ('upper_jaw', (width, .012, .003), (0., 0., -.033)),
            ('handle', (.034, .025, .06), (0., 0., -.0015)))


def press_depth_limit(mode):
    """Maximum travel from the 110 mm tool-root alignment height, in metres."""
    if mode not in ('sheet_flatten', 'sheet_layers'):
        raise ValueError('press travel is only defined for flat tools')
    return .050 if mode == 'sheet_layers' else .048


def vertical_surface_gaps(points, surface, triangles):
    """Exact vertical triangle projections; outside or inverted layers are not contacts."""
    points, surface = np.asarray(points), np.asarray(surface)
    faces = surface[triangles]
    a, b, c = faces[:, 0], faces[:, 1], faces[:, 2]
    u, v = b-a, c-a
    determinant = u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0]
    safe = np.where(np.abs(determinant) > 1e-12, determinant, np.nan)
    result = np.full(len(points), np.inf)
    for start in range(0, len(points), 32):
        query = points[start:start+32]
        offset = query[:, None, :2]-a[None, :, :2]
        w1 = (offset[:, :, 0]*v[:, 1]-offset[:, :, 1]*v[:, 0])/safe
        w2 = (u[:, 0]*offset[:, :, 1]-u[:, 1]*offset[:, :, 0])/safe
        inside = (w1 >= -1e-7) & (w2 >= -1e-7) & (w1+w2 <= 1.+1e-7)
        z = a[:, 2]+w1*u[:, 2]+w2*v[:, 2]
        gap = query[:, None, 2]-z
        gap = np.where(inside & (gap >= 0.) & np.isfinite(gap), gap, np.inf)
        result[start:start+len(query)] = gap.min(axis=1)
    return result


def clip_coefficients(masses, dt):
    """Stable explicit attachment limits; mass in kg, k in N/m, c in N s/m."""
    masses = np.asarray(masses, dtype=float)
    if not np.isfinite(dt) or dt <= 0. or not np.isfinite(masses).all() or np.any(masses <= 0.):
        raise ValueError('clip coefficients require positive finite masses and substep duration')
    stiffness = np.minimum(90., .25*masses/(dt*dt))
    damping = .6*np.sqrt(stiffness*masses)
    return stiffness.astype(np.float32), damping.astype(np.float32)
