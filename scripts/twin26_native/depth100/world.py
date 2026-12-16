"""Native simulation wrappers. Keep the active lab checkout unchanged."""
from pathlib import Path
import math
import numpy as np
from unittest.mock import patch
from sensetwin.envs.sim2real_bench import all_tasks,benchmark_env
from sensetwin.envs.sim2real_bench.collector import _build_env
from sensetwin.envs.sim2real_bench.randomization import EpisodeSpec,pose7_from_xyzyaw

from sensetwin.envs.sim2real_bench import task_kit
from sensetwin.envs.sim2real_bench import d01_expert as cubes, d04_cabinet
def all_tasks():
    result={}
    for t in [cubes.task_3d_01_stack_blocks_three(),d04_cabinet.task()]:
        t.timed_waypoints=True
        result[t.task_id]=t
    return result
from sensetwin.envs.sim2real_bench.d01_motion import pose
from sensetwin.envs.sim2real_bench.harness import BenchTaskDef
from layouts import ROOT
BLOCKS=['block_base','block_mid','block_top']
KEYS={'D01':BLOCKS,'D02':['mug','rack'],'D03':['target_book','bookshelf'],'D04':['block','cabinet'],'D05':['rose','vase']}
def roles(row):
    return dict(zip(BLOCKS,[BLOCKS['RYB'.index(v)] for v in row['target']]))
def apply_roles():
    def resolve(fn):
        def wrapped(c,k):
            return fn(c,c.ep_spec.params['roles'].get(k,k))
        return wrapped
    cubes.obj_pos=resolve(task_kit.obj_pos)
    cubes.obj_quat_xyzw=resolve(task_kit.obj_quat_xyzw)
def spec(row):
    t=row['task'];poses={}
    for k,(x,y,a) in zip(KEYS[t],row['poses']):
        poses[k]=pose7_from_xyzyaw(x*.001,y*.001,0,math.radians(a))

    return EpisodeSpec(row['seed'],row['variant'],entity_poses=poses,
                       params=dict(row=row,roles=roles(row) if t=='D01' else {}))
def build(row,headless=False):
    tag=row['task']
    task=next(q for k,q in all_tasks().items() if k.startswith('3d_'+tag[1:]+'_'))
    if tag=='D01':apply_roles()
    # Front-facing views. Keep camera transforms identical across instructions and modalities.
    framing={'D02':((.96,.51,.48),(.49,.025,.145),55.),
             'D03':((.45,.84,.43),(.422,.055,.273),59.),
             'D04':((.824,.714,.535),(.45,-.072,.17),55.),
             'D05':((1.15,.12,.70),(.465,-.065,.21),55.)}
    if tag in framing:task.camera_eye,task.camera_lookat,task.camera_fov=framing[tag]
    if tag in ('D02','D03','D04','D05'):
        from revise import adapt
        adapt(task,row)
    task.sample_episode=lambda *_:spec(row)
    with patch.object(benchmark_env,'task_from_cfg',lambda cfg:task):
        env=_build_env(task,0,headless=headless,tactile_type='none',record_tactile=False,
                      tactile_res=(96,168),camera_profile='task_default',camera_width=160,camera_height=120)
    return env
