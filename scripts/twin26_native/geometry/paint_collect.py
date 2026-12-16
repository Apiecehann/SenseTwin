from scripts._cuda_env import ensure_venv_cuda_ld_path
ensure_venv_cuda_ld_path()
from pathlib import Path
import hashlib,json,sys,time
from unittest.mock import patch
import numpy as np
import sensetwin.envs.sim2real_bench as bench
OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
src=ROOT/'d01_expert_v2_QMPT5y0M'

import world
from capture_rgbd import prepare_episode_views, sensed_specs, read_sensed
from scoring import Score
from PIL import Image
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
paint=ROOT/'code/sensetwin/envs/sim2real_bench/d01_painted'
assert sha(Path(world.cubes.__file__))=='5f0d0a66c666671a676602597e852448496c72b2008a34c915d181fda6d22dd7'
assert len(list(paint.glob('*.png')))==9
palette=[paint/('d01_cube_'+s+'.usdc') for s in ['red','yellow','blue']]
from capture_rgbd import Capture
def load(k):return json.loads((OUT/'paint.json').read_text())[k]
def take(env,k,folder):
    row=load(k)
    env.task.sample_episode=lambda *_:world.spec(row)
    env.reset(seed=row['seed'],env_ids=[0])
    c=env.context(0);c.scripted=True
    prepare_episode_views(env,c.ep_spec)
    ctrl=env.task.controller_factory(c)
    env.settle(8)
    paths=[Path(c.scene[b].cfg.spawn.usd_path).resolve() for b in world.BLOCKS]
    assert paths==palette,paths
    sensors=sensed_specs(env,modalities=('rgb','depth'))
    sc=Score(c,row)
    assert all(wp.width==.026 for wp in ctrl.wps if wp.name in ('cross_to_top','hover_top','descend_top'))
    stream=Capture(env,c)
    xyz=[]
    for j in range(375):
        c.step_idx=j;c.time_s=j/30
        if j==0:env.advance(render=True)
        stream.before(j)
        xyz.append(np.stack([np.r_[p,q.as_quat()] for p,q in [world.pose(c,b) for b in world.BLOCKS]]))
        ctrl.step(c)
        stream.advance(j)
        sc.tick(c)
    stream.save(folder/k)
    np.save(folder/k/'poses.npy',xyz)
    ok,metrics=sc.finish()
    assert np.max(np.abs(np.array(xyz)[0,:,:2]*1000-np.array(row['poses'])[:,:2]))<1.5
    rec=dict(row=row,passed=bool(ok),metrics=metrics,paint=[str(p) for p in paths],camera=['scene','wrist'])
    (folder/k/'result.json').write_text(json.dumps(rec,indent=2,default=lambda a:a.tolist()))
    print('END',k,ok,metrics['xy_mm'],metrics['stable'],flush=True)
if __name__=='__main__':
    ids=sys.argv[2:];folder=OUT/sys.argv[1];folder.mkdir(exist_ok=True)
    (folder/'assets.json').write_text(json.dumps({p.name:sha(p) for p in sorted(paint.glob('*')) if p.is_file()},indent=2))
    factory=world._build_env
    def setup(*args,**kwargs):
        kwargs.update(camera_width=224,camera_height=224)
        return factory(*args,**kwargs)
    with patch.object(world,'_build_env',setup):
        env=world.build(load(ids[0]),headless=False)
    try:
        for k in ids:take(env,k,folder)
    finally:env.close()
