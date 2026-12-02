"""Material correspondences for a 37 cm square and two diagonal folds (§52)."""
import numpy as np

TOWEL_GRID_SIZE = 33


def fold_map(stage=2,grid_size=TOWEL_GRID_SIZE):
    if stage not in (0,1,2):raise ValueError('The square towel has exactly two folds')
    x,y=np.meshgrid(np.linspace(-.185,.185,grid_size),np.linspace(-.185,.185,grid_size),indexing='ij')
    if stage>=1:
        moving=x>y
        x,y=np.where(moving,y,x),np.where(moving,x,y)
    if stage>=2:
        moving=x+y>0.
        x,y=np.where(moving,-y,x),np.where(moving,-x,y)
    return np.stack((x,y),axis=-1).reshape(-1,2)


def correspondence(stage=2,grid_size=TOWEL_GRID_SIZE):
    ideal=fold_map(stage,grid_size)
    keys=np.rint(ideal/(.37/(grid_size-1))).astype(int)
    _,inverse=np.unique(keys,axis=0,return_inverse=True)
    return ideal,inverse


def overlay_error(points, ideal, inverse):
    points=np.asarray(points,dtype=np.float64)
    counts=np.bincount(inverse)
    centres=np.column_stack([np.bincount(inverse,weights=points[:,i])/counts for i in range(2)])
    errors=np.linalg.norm(points[:,:2]-centres[inverse],axis=1)
    # A rigid planar alignment does not reward a crumpled or shrunken towel.
    source=ideal-ideal.mean(0);target=points[:,:2]-points[:,:2].mean(0)
    u,_,vt=np.linalg.svd(source.T@target)
    rotation=u@vt
    if np.linalg.det(rotation)<0:
        u[:,-1]*=-1;rotation=u@vt
    shape=np.linalg.norm(source@rotation-target,axis=1)
    return float(errors.max()),float(np.quantile(shape,.95))
