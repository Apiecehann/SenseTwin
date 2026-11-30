"""Geometric framing of the workpiece, using the recorded camera pose."""
import itertools
import numpy as np
from scipy.spatial.transform import Rotation

SCENE_WORKSPACE=np.array(list(itertools.product((.20,.80),(-.46,.50),(.015,)))+
                         list(itertools.product((.23,.76),(-.27,.30),(.56,))))


def frame_margin(points,poses,camera):
    rotation=Rotation.from_quat(poses[:,3:]).as_matrix()
    local=np.einsum('nkj,nji->nki',points-poses[:,None,:3],rotation)
    depth=-local[:,:,2]
    scale=np.tan(np.radians(camera['fov_deg']/2))
    horizontal=local[:,:,0]/np.maximum(depth,1e-12)/scale
    vertical=local[:,:,1]/np.maximum(depth,1e-12)/scale*camera['width']/camera['height']
    margin=1-np.maximum(abs(horizontal),abs(vertical))
    return np.where(depth>camera['clipping_range'][0],margin,-np.inf).min(axis=1)


def camera_pose(camera):
    eye=np.asarray(camera['eye'],float);forward=np.asarray(camera['lookat'],float)-eye
    forward/=np.linalg.norm(forward)
    right=np.cross(forward,camera['up']);right/=np.linalg.norm(right)
    up=np.cross(right,forward)
    return np.r_[eye,Rotation.from_matrix(np.stack((right,up,-forward),axis=1)).as_quat()]


def workpiece_bounds(draw):
    task=draw['task']
    if task=='mug':
        from deps.daily_product_assets import mug_geometry
        info=mug_geometry(draw['config']['mug_variant'])
        radius=max(info['profile_r']);height=info['height']/2
        lower=np.minimum([-radius,-radius,-height],info['handle_curve'].min(0)-info['tube'])
        upper=np.maximum([radius,radius,height],info['handle_curve'].max(0)+info['tube'])
    elif task=='pick_place':lower,upper=(-.031725,-.031725,-.03),(.031725,.031725,.03)
    elif task=='charger':lower,upper=(-.024,-.016,-.0495),(.024,.016,.0275)
    else:raise ValueError(f'No rigid workpiece bounds for {task}')
    return np.array(list(itertools.product(*zip(lower,upper))))


def scene_coverage(recording,draw):
    camera=next(c for c in draw['cameras'] if c['name']=='scene')
    poses=recording.channels['diagnostics/daily/camera/scene/pose'][:,0]
    state=recording.channels['observation/privileged.scene_state'][:,0]
    margins=[]
    for start in range(0,len(state),256):
        batch=state[start:start+256]
        if draw['task']=='towel':
            from tasks.daily_manipulation.cloth import OFFSET
            count,remainder=divmod(batch.shape[1]-OFFSET,6)
            if remainder or count not in (33**2,65**2):
                raise ValueError('Recorded towel state has an unsupported particle count')
            points=batch[:,OFFSET:OFFSET+3*count].reshape(len(batch),count,3)
        else:
            points=np.einsum('nij,kj->nki',Rotation.from_quat(batch[:,3:7]).as_matrix(),workpiece_bounds(draw))+batch[:,None,:3]
        margins.extend(frame_margin(points,poses[start:start+256],camera).tolist())
    margins=np.asarray(margins)
    return dict(minimum_margin=float(margins.min()),cropped_frames=int((margins<0).sum()),frames=len(margins))
