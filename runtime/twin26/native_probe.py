"""Run a short, unscored policy integration on a non-test layout."""
import argparse
from contextlib import ExitStack
import json
from multiprocessing import Pipe
from multiprocessing.connection import Connection
import os
from pathlib import Path
import subprocess
import sys
import numpy as np


def plant(pipe, code, seed):
    if code[0]=='D' or seed in range(10000,10050):
        raise ValueError('Probe is restricted to non-test scenes')
    with ExitStack() as stack:
        blank = None
        if code.startswith('T'):
            import series_plan
            import t_eval_v2 as t
            from layout_regression import LOCK
            from physical_env import Plant
            if seed!=0 or t.sha(t.ROOT/'layouts.json')!=LOCK:
                raise ValueError('T training layout')
            row, = [x for x in json.loads((t.ROOT/'layouts.json').read_bytes())['rows']
                    if x['task']==code and x['seed']==seed and x['split']=='train']
            if series_plan.fingerprint(row)!=series_plan.fingerprint(series_plan.layout(code,seed)):
                raise ValueError('Changed scene')
            env = Plant(stack,t.ROOT,code,seed,row['scene'],policy_eval=True)
            blank = env.sensor.blank[env.sensor.indices]
            obs = env.observe()
        else:
            if code.startswith('O'):
                from adapter6 import LiveOmniAdapter
                from sensetwin.envs.sim2real_bench import resolve_task
                env = LiveOmniAdapter.for_policy(resolve_task(code),'cuda:0')
            elif code.startswith('A'):
                from sensetwin.learning.twin26.evaluation.audio import LiveAudioAdapter
                from sensetwin.learning.twin26.goals import AUDIO_IDS
                env = LiveAudioAdapter(AUDIO_IDS[code],target_count=3 if code=='A02' else None)
            else:
                raise ValueError(code)
            stack.callback(env.close)
            obs = env.reset(seed=seed)
        pipe.send((obs,blank))
        while True:
            action = pipe.recv()
            if action is None:
                break
            if code.startswith('T'):
                env.advance(action)
                obs,done,info = env.observe(),False,{}
            else:
                obs,done,info = env.step(action)
            pipe.send((obs,done,info.get('outcome')))
            if done:
                break


def probe(root, variant, steps):
    from deployment import load_policy
    from task_cache import load, require, sha
    from paths import CODE
    group = load(root/'complete.json')
    require(variant in group['plan']['variants'] and 1<=steps<=32,'Invalid integration request')
    require(sha(root/variant/'training.json')==group['training_sha256'][variant],'Changed training receipt')
    record, = [r for r in group['after'] if r['variant']==variant]
    live = load_policy(root/variant,expected_sha=record['policy_sha256'],allow_smoke=True)
    code = live.cfg['code']
    if code[0]=='D':
        raise ValueError('D simulator accepts held-out layouts only. Use parity for a training-only check.')
    seed = 0 if code[0]=='T' else 945
    if code[0]=='O':
        from paths import TRACKS
        scene = [0,619000,719000,319000,819000,919000][int(code[-1])]+seed
        for tier in ('omni7','reserve'):
            cfg = load(TRACKS['O']/'benchmark'/tier/'omni7-seeds.json')['tasks'][code]
            require(scene not in list(cfg['train'])+list(cfg['test'].values()),'Reserved layout')
    with ExitStack() as stack:
        left,right = Pipe()
        stack.callback(left.close)
        stack.callback(right.close)
        cmd = ['bash','-ec','source "$1/activate.sh" "$2"; exec python -Bu "$1/native_probe.py" --worker "$2" "$3" "$4"',
               'native',str(CODE),code,str(seed),str(right.fileno())]
        child = subprocess.Popen(cmd,pass_fds=(right.fileno(),))
        right.close()
        def receive():
            if not left.poll(480):
                raise TimeoutError('Native observation')
            return left.recv()
        done = False
        try:
            obs,blank = receive()
            live.reset(seed=seed,blank=blank if code[0]=='T' and live.cfg['pads'] else None)
            for t in range(steps):
                live.observe_tick(obs,tick=t)
                action = live.act_step(sample_seed=73)
                require(np.isfinite(action).all(),'Nonfinite command')
                left.send(action)
                obs,done,outcome = receive()
                if done:
                    break
        finally:
            if not done:
                try:
                    left.send(None)
                except (BrokenPipeError,ConnectionResetError):
                    pass
            rc = child.wait(timeout=180)
            require(rc==0,'Native process exited '+str(rc))
    report = dict(code=code,seed=seed,variant=variant,steps=t+1,terminal=done,
                  outcome=outcome,queries=live.replan_count,scored=False,sha256=record['policy_sha256'])
    print(json.dumps(report),flush=True)
    require(outcome!='sensor_failure' and t+1==steps and live.replan_count==(steps+3)//4,
            'Incomplete integration or sensor failure')


if __name__=='__main__':
    if sys.argv[1:2]==['--worker']:
        with Connection(int(sys.argv[4])) as pipe:
            plant(pipe,sys.argv[2],int(sys.argv[3]))
    else:
        p = argparse.ArgumentParser()
        p.add_argument('root',type=Path)
        p.add_argument('variant')
        p.add_argument('--steps',type=int,default=4)
        args = p.parse_args()
        probe(args.root.resolve(),args.variant,args.steps)
