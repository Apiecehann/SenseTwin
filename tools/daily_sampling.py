"""Reproducible episode draws and balanced accepted-episode quotas (§52)."""
from pathlib import Path
import math
import numpy as np
from scipy.spatial.transform import Rotation

TASKS = ('charger', 'towel', 'mug', 'pick_place')
MUGS = ('white','teal','wheat','olive','diamond','flowers','ink','stone')
PLATES = ('blue','yellow','leaves','dots','feather','chevron','chrysanthemum',
          'black-petals','floral-gold','rings-blush','rings-brush','rings-brown',
          'rings-terra','rings-teal','rings-rose','majolica')


def assets(directory):
    """Only draw assets whose required files exist; construction checks USD physics."""
    directory = Path(directory)
    backgrounds = sorted(p.parent.name for p in (directory/'models/audio-backgrounds').glob('*/Scene.usda'))
    textures = sorted(p.name for p in (directory/'models/audio-tabletops').iterdir()
                      if p.is_dir() and all((p/f'{p.name}_{c}.png').is_file()
                                           for c in ('Color','NormalGL','Roughness')))
    fabrics = [p for p in textures if p.startswith('Fabric')]
    if not backgrounds or not textures or not fabrics:
        raise ValueError('The shared background, tabletop and fabric libraries must all be present')
    return dict(background_id=backgrounds, tabletop_id=textures, curtain_id=fabrics)


def quota(keys, count):
    return {key: count//len(keys)+(i<count%len(keys)) for i,key in enumerate(keys)}


def next_under_quota(counts, targets, rng):
    available=[k for k in targets if counts.get(k,0)<targets[k]]
    if not available:
        return None
    ratios=np.array([counts.get(k,0)/targets[k] for k in available])
    tied=[k for k,r in zip(available,ratios) if r==ratios.min()]
    return tied[int(rng.integers(len(tied)))]


def ball(rng, radius):
    direction=rng.normal(size=3)
    return direction/np.linalg.norm(direction)*radius*rng.random()**(1/3)


def _camera_draw(rng, name):
    wrist=name=='wrist'
    eye=np.array([.055,0,.05] if wrist else [1.08,-1.02,.86])
    lookat=np.array([0,0,.115] if wrist else [.48,0,.18])
    up=np.array([-1.,0,0] if wrist else [0.,0,1.])
    shift=ball(rng,.003) if wrist else rng.uniform(-.05,.05,3)
    axis=rng.normal(size=3);axis/=np.linalg.norm(axis)
    angle=float(rng.uniform(-2 if wrist else -5,2 if wrist else 5))
    rotation=Rotation.from_rotvec(axis*math.radians(angle)).as_matrix()
    return dict(name=name,kind='camera',role='record',bind='Robot/panda_hand' if wrist else 'world',
        frame='relative',eye=(eye+shift).tolist(),
        lookat=(eye+shift+rotation@(lookat-eye)).tolist(),up=(rotation@up).tolist(),
        projection='perspective',fov_deg=float((86 if wrist else 64)+rng.uniform(-5 if wrist else -4,5 if wrist else 4)),
        width=960,height=720,clipping_range=[.003 if wrist else .005,1000.],update_period=0.)


def camera(rng,name):
    from tools.daily_visibility import SCENE_WORKSPACE,camera_pose,frame_margin
    for _ in range(256):
        candidate=_camera_draw(rng,name)
        if name=='wrist' or frame_margin(SCENE_WORKSPACE[None],camera_pose(candidate)[None],candidate)[0]>.02:
            return candidate
    raise ValueError('No sampled scene camera contains the workpiece workspace')


def sample(task, attempt, accepted_index, *, seed, pools, mug=None, peg=None, plate=None, route_side=None, appearance_index=None):
    """Reject infeasible initial overlap, while storing every actual sampled value."""
    task_index=TASKS.index(task)
    episode_seed=int(np.random.SeedSequence([seed,task_index,attempt]).generate_state(1)[0] % (2**31-1))
    rng=np.random.default_rng(episode_seed)
    xy=np.array([.43,-.17])+rng.uniform(-.05,.05,2)
    if task=='pick_place':
        while np.linalg.norm(xy-np.array([.52,-.17]))<.095:
            xy=np.array([.43,-.17])+rng.uniform(-.05,.05,2)
    support=np.array([.42,.14] if task=='charger' else [.48,.1 if task=='mug' else .15])
    support+=rng.uniform(-.035,.035,2)
    values=dict(approved_products=True,initial_xy=xy.tolist(),initial_yaw=float(rng.uniform(-25,25)),
        support_xy=support.tolist(),mass_multiplier=float(rng.uniform(.85,1.15)),
        friction_multiplier=float(rng.uniform(.8,1.2)),trajectory_amplitude=float(rng.uniform(.003,.008)),
        trajectory_angle=float(math.radians(rng.uniform(3,5))),trajectory_speed=float(rng.uniform(.8,1.2)),
        scenery='laboratory')
    # The collector continues the rotation across task boundaries as well as retries.
    appearance_index=accepted_index if appearance_index is None else appearance_index
    for key,items in pools.items():
        permutation=np.random.default_rng(seed+sum(map(ord,key))).permutation(len(items))
        values[key]=items[int(permutation[appearance_index%len(items)])]
    if task=='mug':
        values.update(mug_variant=mug,peg_id=int(peg))
    if task=='pick_place':
        values['plate_pattern']=plate
        values['route_side']=route_side or ('left','right')[accepted_index%2]
    if task=='towel':
        values.update(initial_xy=(np.array([.50,0])+rng.uniform(-.03,.03,2)).tolist(),
                      initial_yaw=float(rng.uniform(-10,10)),cloth_stiffness_multiplier=float(rng.uniform(.9,1.1)),
                      cloth_damping_multiplier=float(rng.uniform(.85,1.15)))
    return dict(seed=episode_seed,task=task,attempt=attempt,accepted_index=accepted_index,appearance_index=appearance_index,
                config=values,cameras=[camera(rng,name) for name in ('scene','wrist')])
