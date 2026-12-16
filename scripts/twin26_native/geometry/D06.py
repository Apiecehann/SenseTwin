"""Run one isolated single-pen variant in the Twin26 Newton process."""
from scripts._cuda_env import ensure_venv_cuda_ld_path
ensure_venv_cuda_ld_path()
from capture_rgbd import Capture,prepare_episode_views,camera_env,dest
from pathlib import Path
import importlib.util,hashlib,json,os,sys,time
import numpy as np
from sensetwin.envs.sim2real_bench import all_tasks
from sensetwin.envs.sim2real_bench.collector import _build_env
from sensetwin.envs.sim2real_bench.d06_control import pose
root=Path(__file__).resolve().parent
# In-process override only. Both registry and environment must see the same definition.
name='sensetwin.envs.sim2real_bench.d06_6817_v2'
spec=importlib.util.spec_from_file_location(name,root/'single.py')
mod=importlib.util.module_from_spec(spec)
sys.modules[name]=mod
spec.loader.exec_module(mod)
plan=os.environ.get('D06_PLAN')
cases={}
if plan:
    from planned import install
    cases=install(mod,root/plan)
    assert len(sys.argv)>1, "Pass one or more explicit layout names, or --all"
from sensetwin.envs.sim2real_bench import benchmark_env
import piper_profile
mod.HERE=root/'d06_6817_v2'
task=mod.task_3d_06_bimanual_pen_capping()
from types import SimpleNamespace
task.robot_profile = SimpleNamespace(configure=piper_profile.configure, configure_servo=piper_profile.configure_servo)
task.timed_waypoints=True
benchmark_env.task_from_cfg=lambda cfg: task
assert 'one black' in task.title_en and task.duration_s==16,task.title_en
env=_build_env(task,0,headless=False,camera_width=224,camera_height=224,tactile_type='none',record_tactile=False,tactile_res=(96,168),camera_profile='task_default')
try:
 for arg in (list(v['run'] for v in cases.values()) if cases and sys.argv[1:]==['--all'] else sys.argv[1:] or ['single']):
    # name:seed:cant_rad:tail_mm:raise_mm
    if cases:
        row=next(r for r in cases.values() if r['run']==arg)
        arg=row['run']+':'+row['seed']
    v=arg.split(':')
    if len(v)>2:mod.CANT=float(v[2]);mod.TAIL=float(v[3])/1000;mod.RAISE=float(v[4])/1000
    seed=int(v[1]) if len(v)>1 else 0
    out=root/'D06'/v[0]
    out.mkdir(exist_ok=False,parents=True)
    env.reset(seed=seed,env_ids=[0])
    c=env.context(0);c.scripted=True
    prepare_episode_views(env,c.ep_spec)
    ctrl=env.task.controller_factory(c)
    assert ctrl.piper and type(ctrl) is mod.Capping
    assert all(k in c.scene.keys() for k in ('body_black','cap_black')) and not any('blue' in k for k in c.scene.keys())
    env.settle(8,render=True)
    stream=Capture(env,c)
    print('START',arg,flush=True)
    t0=time.monotonic()
    frames=[];phase=[];errors=[]
    for i in range(480):
        c.step_idx=i;c.time_s=i/30
        stream.before(i)
        ctrl.step(c)
        stream.advance(i)
        b=pose(c,'body_black');cp=pose(c,'cap_black')
        d,e,a,h=mod.registration(b,cp)
        qs=np.concatenate([arm.robot.data.joint_pos.torch[0,arm.arm_ids+arm.finger_ids].detach().cpu().numpy() for arm in (c.servo.left,c.servo.right)])
        assert np.isfinite(qs).all()
        frames.append(np.r_[qs,b[0],b[1].as_quat(),cp[0],cp[1].as_quat()])
        phase.append(str(c.phase))
        errors.append([i,d,e,a,h,b[0][2],cp[0][2]])
        if i%100==0:print('STEP',i,phase[-1],np.round([d,e,a,h],5),flush=True)
        if i>ctrl.since+225 or (ctrl.phase in ('align','insert') and min(b[0][2],cp[0][2])<.028): break
    stream.save(out)
    ok,stats=env.task.check_success(c)
    cfg=dict(cant_rad=mod.CANT,tail_m=mod.TAIL,raise_m=mod.RAISE)
    info=dict(profile='D06-single',seed=seed,parameters=cfg,steps=len(frames),success=bool(ok),**stats)
    info['source_sha256']=hashlib.sha256((root/'single.py').read_bytes()).hexdigest()
    if cases:info['layout']=cases[seed]
    np.save(out/'trace.npy',frames);np.save(out/'errors.npy',errors)
    (out/'phase.json').write_text(json.dumps(phase))
    (out/'result.json').write_text(json.dumps(info,indent=2,default=float))
    print('DONE',arg,ok,stats['phase'],len(frames),round(time.monotonic()-t0,2),stats['pens']['black'],flush=True)
finally:env.close()
