"""Collect independent, audited daily episodes in the agreed order (§52)."""
import argparse
import collections
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
os.environ.setdefault('PXR_WORK_THREAD_LIMIT','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import yaml
from assets.cache import cache_root
from tools.daily_sampling import TASKS,MUGS,PLATES,assets,quota,next_under_quota,sample

CONFIGS=dict(zip(TASKS,('charger-socket','cloth-quarter-fold','hang-mug','obstacle-pick-place')))
CONTROLLERS={'charger':'charger_insertion','towel':'daily_cloth','mug':'daily_manipulation','pick_place':'daily_manipulation'}
INSTRUCTIONS={'charger':'Pick up the charger and fully insert both pins into the socket.',
 'towel':'Start with the single-layer 37 by 37 cm square towel, fold diagonally twice, and release the four-layer stack.',
 'mug':'Hang the mug by its handle on the front-facing rod of the middle tier and release it.',
 'pick_place':'Carry the question block around the barrier and place it inside the plate without moving the distractor.'}


def write_json(path,value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2),encoding='utf-8')
    temporary.replace(path)


def counts(episodes,key):
    return collections.Counter(e.get(key) for e in episodes)


def resume_plan(manifest,plan):
    """Permit adding tasks after an already completed execution prefix."""
    previous=manifest['plan']
    if previous==plan:return
    unchanged={k:v for k,v in previous.items() if k!='order'}=={k:v for k,v in plan.items() if k!='order'}
    prefix=plan['order'][:len(previous['order'])]==previous['order']
    completed=all(sum(e['task']==task for e in manifest['episodes'])==previous['successful_episodes_per_task']
                  for task in previous['order'])
    if not (unchanged and prefix and completed):
        raise ValueError('Resume plan differs from the existing collection; only a completed task prefix may be extended')
    manifest['plan']=plan


def attempt_recording(directory):
    output=(directory/'run.log').read_text(errors='replace')
    match=re.search(r'^\[run\] (runs/\S+)\s*$',output,re.MULTILINE)
    return ROOT/match.group(1)/'recording.rrd' if match else None


def run_attempt(task,draw,directory):
    from tools.daily_provenance import capture,resolved_assets
    provenance=capture(ROOT,draw)
    write_json(directory/'provenance.json',provenance)
    cfg=yaml.safe_load((ROOT/f'examples/configs/daily-{CONFIGS[task]}.yml').read_text())
    cfg.update(draw['config'])
    if task=='towel':cfg.pop('support_xy',None)
    cfg['collection_metadata_dir']=str(directory.resolve())
    contacts=[e for e in cfg['sensors']['entries'] if e['kind']!='camera']
    cfg['sensors'].update(entries=draw['cameras']+contacts,record_samples=False,renderer='ovrtx')
    cfg_path=directory/'task.yml';cfg_path.write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf-8')
    write_json(directory/'draw.json',draw)
    command=[sys.executable,'-u','tools/run_task.py','--task-config',str(cfg_path),
      '--controller',CONTROLLERS[task],'--mode','collect','--num-envs','1','--episodes','1',
      '--max-steps','9000','--seed',str(draw['seed']),'--device','cuda:0','--physics-preset','precise',
      '--camera','--video','--view','none','--deps','off','--diagnostics','force,daily',
      '--tag',f'daily-{task}-{draw["attempt"]:04d}']
    write_json(directory/'command.json',command)
    with (directory/'run.log').open('w') as log:
        process=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        write_json(directory/'process.json',dict(pid=process.pid))
        code=process.wait()
    write_json(directory/'process-result.json',dict(returncode=code))
    recording=attempt_recording(directory)
    if recording is not None and (recording.parent/'config.json').is_file():
        provenance['resolved_asset_sha256']=resolved_assets(recording.parent)
        write_json(directory/'provenance.json',provenance)
    return code,recording


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--out',type=Path,default=ROOT/'data/daily-four',help='Collection directory; existing matching plans resume')
    parser.add_argument('--count',type=int,default=50,help='Independent successful episodes per task')
    parser.add_argument('--seed',type=int,default=20261109,help='Root seed for independent draws')
    parser.add_argument('--tasks',default=','.join(TASKS),help='Comma separated tasks in execution order; completed task prefixes may be extended')
    parser.add_argument('--rods',default='2',help='Rod IDs for collection; default is the middle front rod. Quotas count actual supporting rods')
    parser.add_argument('--execute',action='store_true',help='Run physics and cameras after the reviewed task validation')
    parser.add_argument('--max-consecutive-failures',type=int,default=3,help='Stop for diagnosis after this many failed attempts')
    args=parser.parse_args()
    try:rods=[int(value) for value in args.rods.split(',')]
    except ValueError:parser.error('rod IDs must be comma separated integers')
    if not rods or len(set(rods))!=len(rods) or any(value not in range(6) for value in rods):
        parser.error('rod IDs must be distinct values from 0 to 5')
    selected=args.tasks.split(',')
    if args.count<1 or any(t not in TASKS for t in selected) or len(set(selected))!=len(selected):
        parser.error('invalid tasks or count, or duplicate tasks')
    if args.max_consecutive_failures<1:parser.error('max-consecutive-failures must be positive')
    args.out=args.out.resolve();args.out.mkdir(parents=True,exist_ok=True)
    pools=assets(cache_root())
    plan=dict(order=selected,successful_episodes_per_task=args.count,seed=args.seed,appearance_pools=pools,
              mug_quotas=quota(MUGS,args.count),rod_quotas=quota(rods,args.count),
              plate_quotas=quota(PLATES,args.count),route_quotas=quota(('left','right'),args.count),independent_physics_per_episode=True,
              appearance_rotation='global_accepted_episode')
    plan=json.loads(json.dumps(plan))
    manifest_path=args.out/'manifest.json'
    manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else dict(plan=plan,episodes=[],attempts=[])
    resume_plan(manifest,plan)
    write_json(args.out/'plan.json',plan)
    if not args.execute:
        print(json.dumps({'plan':str(args.out/'plan.json'),'tasks':selected,'count_each':args.count}));return 0
    from tools.daily_archive import audit,package
    lock=args.out/'collector.lock'
    if lock.exists():
        pid=int(lock.read_text())
        try:os.kill(pid,0)
        except ProcessLookupError:lock.unlink()
        else:raise RuntimeError(f'Collection process {pid} still exists; refusing a second collector')
    with lock.open('x') as stream:stream.write(str(os.getpid()))
    try:
        for task in selected:
            accepted=[e for e in manifest['episodes'] if e['task']==task]
            attempt=max([e['attempt'] for e in manifest['attempts'] if e['task']==task],default=-1)+1
            pending=[e for e in manifest['attempts'] if e['task']==task and e['status']=='quality_failure']
            if pending:attempt=min(e['attempt'] for e in pending)
            failures=0
            while len(accepted)<args.count:
                directory=args.out/'attempts'/task/f'attempt_{attempt:04d}'
                recovering=directory.exists()
                if not recovering:
                    for storage in (ROOT,args.out):
                        if shutil.disk_usage(storage).free<10*2**30:
                            raise RuntimeError(f'Less than 10 GiB free at {storage}; existing trajectories retained')
                directory.mkdir(parents=True,exist_ok=True)
                rng=np.random.default_rng(np.random.SeedSequence([args.seed,TASKS.index(task),attempt]))
                mug=next_under_quota(counts(accepted,'mug_variant'),quota(MUGS,args.count),rng) if task=='mug' else None
                peg=next_under_quota(counts(accepted,'actual_peg_id'),quota(rods,args.count),rng) if task=='mug' else None
                plate=next_under_quota(counts(accepted,'plate_pattern'),quota(PLATES,args.count),rng) if task=='pick_place' else None
                side=next_under_quota(counts(accepted,'route_side'),quota(('left','right'),args.count),rng) if task=='pick_place' else None
                draw=sample(task,attempt,len(accepted),seed=args.seed,pools=pools,mug=mug,peg=peg,plate=plate,
                            route_side=side,appearance_index=len(manifest['episodes']))
                draw['instruction']=INSTRUCTIONS[task]
                if recovering:
                    saved=json.loads((directory/'draw.json').read_text())
                    if draw!=saved:raise ValueError('Interrupted attempt has a different draw')
                report=dict(task=task,attempt=attempt,seed=draw['seed'],directory=str(directory),status='running')
                write_json(args.out/'status.json',{**report,'accepted':len(accepted),'target':args.count})
                print(f'[collect] {task} accepted={len(accepted)}/{args.count} attempt={attempt} seed={draw["seed"]}',flush=True)
                if recovering:
                    process_result=directory/'process-result.json'
                    process_state=directory/'process.json'
                    if process_result.exists():code=json.loads(process_result.read_text())['returncode']
                    else:
                        if process_state.exists():
                            pid=json.loads(process_state.read_text())['pid']
                            command_file=Path(f'/proc/{pid}/cmdline')
                            if command_file.exists() and str(directory).encode() in command_file.read_bytes():
                                raise RuntimeError(f'Attempt process {pid} is still running; retain its trajectory')
                        code=0 if (directory/'terminal-state.npz').exists() else -1
                    path=attempt_recording(directory) if (directory/'run.log').exists() else None
                else:code,path=run_attempt(task,draw,directory)
                report.update(returncode=code,recording=str(path) if path else None)
                if code or path is None or not path.is_file():
                    report.update(status='runtime_failure',physical_success=False,data_quality_pass=False)
                else:
                    recording,quality=audit(path,directory);report.update(quality)
                    report['status']='physical_failure' if not quality['physical_success'] else 'quality_failure'
                    if quality['physical_success'] and quality['data_quality_pass']:
                        terminal=json.loads((directory/'terminal-metrics.json').read_text())
                        actual=int(terminal.get('actual_peg_id',-1))
                        room=task!='mug' or counts(accepted,'actual_peg_id')[actual]<quota(rods,args.count).get(actual,0)
                        actual_side={-1:'left',1:'right'}.get(int(terminal.get('actual_route_side',0)))
                        if task=='pick_place':
                            room=actual_side is not None and counts(accepted,'route_side')[actual_side]<quota(('left','right'),args.count)[actual_side]
                        if room:
                            destination=args.out/'episodes'/task/f'episode_{len(accepted):03d}'
                            package(recording,directory,destination,draw,quality)
                            entry=dict(task=task,index=len(accepted),seed=draw['seed'],attempt=attempt,
                              directory=str(destination),actual_peg_id=actual,mug_variant=mug,plate_pattern=plate,route_side=actual_side,
                              **{k:draw['config'][k] for k in pools})
                            accepted.append(entry);manifest['episodes'].append(entry);report['status']='accepted'
                        else:report['status']='successful_extra_route_quota_full' if task=='pick_place' else 'successful_extra_rod_quota_full'
                manifest['attempts']=[e for e in manifest['attempts']
                                      if (e['task'],e['attempt'])!=(task,attempt)]
                manifest['attempts'].append(report);write_json(manifest_path,manifest)
                write_json(directory/'result.json',report)
                failures=0 if report['status']=='accepted' else failures+1
                if report['status']=='quality_failure':
                    raise RuntimeError('Physical success retained; repair its recording before collecting another trajectory')
                if failures>=args.max_consecutive_failures:
                    raise RuntimeError(f'{failures} consecutive failures: controller review required; see {directory}')
                attempt+=1
            write_json(args.out/'status.json',dict(task=task,status='complete',accepted=len(accepted),target=args.count))
        write_json(args.out/'status.json',dict(status='complete',counts={t:sum(e['task']==t for e in manifest['episodes']) for t in selected}))
        return 0
    finally:
        lock.unlink()


if __name__=='__main__':raise SystemExit(main())
