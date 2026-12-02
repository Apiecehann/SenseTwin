"""Find a two-ply corner pinch without lowering either finger through cloth."""
import numpy as np
from scipy.spatial import ConvexHull
from sensetwin.envs.daily_manipulation.cloth_physics import NX


def ply_labels(grid_size=NX):
    i,j=np.unravel_index(np.arange(grid_size**2),(grid_size,grid_size))
    # A vertex on the shared fold line is not an independent second ply.
    return np.where(i==j,-1,(i>j).astype(int))


def two_ply_pickup(grid,rotation,width):
    points=np.asarray(grid).reshape(-1,3)
    labels=ply_labels(np.asarray(grid).shape[0])
    corner=grid[-1,-1].copy()
    local=points@rotation;base=corner@rotation
    hull=ConvexHull(points[:,:2]);planes=hull.equations
    candidates=[]
    for du in np.arange(-.10,-.005,.002):
        for dv in np.arange(-.035,.036,.002):
            uv=base[:2]+[du,dv]
            mask=(abs(local[:,0]-uv[0])<.011)&(abs(local[:,1]-uv[1])<.0025)
            if not mask.any():continue
            bottom=points[mask,2].min()
            mask&=points[:,2]<bottom+.024
            if not {0,1}.issubset(set(labels[mask])):continue
            xy=rotation[:2,:2]@uv
            if np.max(planes[:,:2]@xy+planes[:,2])>-.001:continue
            # Bound the open fingertip footprint, rather than just its centre.
            tips=np.array([xy+dx*rotation[:2,0]+(sign*width+dy)*rotation[:2,1]
                           for sign in (-1,1) for dx in (-.010,.010) for dy in (-.004,.004)])
            outside=np.max(tips@planes[:,:2].T+planes[:,2],axis=1)>.001
            if not outside.all():continue
            point=np.r_[xy,bottom+.002]
            candidates.append((float(np.linalg.norm(xy-corner[:2])),point,np.flatnonzero(mask)))
    if not candidates:raise ValueError('No accessible two-ply pinch inside the open fingers')
    _,point,ids=min(candidates,key=lambda item:item[0])
    return point,ids
