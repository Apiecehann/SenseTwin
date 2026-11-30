"""Collect one independently seeded ChargerSocket demonstration, including action supervision labels."""
import argparse
import csv
import fcntl
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def layout(seed, base):
    import numpy as np
    import yaml
    rng = np.random.default_rng(seed)
    task = yaml.safe_load(base.read_text())
    task.update(initial_xy=(rng.uniform(-.020,.020,2)+[.43,-.17]).tolist(),
                initial_yaw=float(rng.uniform(-25,25)),
                support_xy=(rng.uniform(-.015,.015,2)+[.42,.14]).tolist(),
                support_yaw=float(rng.uniform(-10,10)),grasp_offset_x=float(rng.uniform(-.0045,.0045)))
    planar = []
    for radius in (rng.uniform(.0015,.0045),.0014):
        theta = rng.uniform(0,2*math.pi)
        planar.append((radius*math.cos(theta),radius*math.sin(theta),math.radians(rng.uniform(-2.5,2.5))))
    return task,planar


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--kind',choices=('direct','probe','double','takeover','direct_funnel','probe_funnel','double_funnel'),required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--base',type=Path,default=Path('examples/charger-action-heads/task-seating.yml'))
    parser.add_argument('--model-run',type=Path,default=Path('runs/charger-action-heads/dinov3-ode-v2'))
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--max-steps',type=int,default=3000)
    parser.add_argument('--physics-only',action=argparse.BooleanOptionalAction,default=False,help='Exercise scripted recovery without cameras or a training export')
    args=parser.parse_args()
    if args.physics_only and args.kind=='takeover':
        parser.error('Policy takeover requires camera observations')
    import control
    import torch
    import yaml
    from control.charger_recovery import ChargerRecovery
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    task,probes=layout(args.seed,args.base)
    dest=args.output
    dest.mkdir(parents=True,exist_ok=True)
    sheet=dest/'task.yml'
    task['collection_metadata_dir']=str(dest.resolve())
    encoded=yaml.safe_dump(task,sort_keys=False)
    if sheet.exists() and sheet.read_text()!=encoded:
        raise ValueError('Output already contains a different layout')
    sheet.write_text(encoded)
    model=None
    if args.kind=='takeover':
        cfg=yaml.safe_load((args.model_run/'training.yml').read_text())
        sys.path.insert(0,str((args.model_run/('ODE-POLICY-'+cfg['upstream_commit'])).resolve()))
        from policy.charger_action_heads import ChargerActionController
        model=ChargerActionController(args.model_run/'policy.pt',args.device,args.seed)
    funnel = args.kind.endswith('_funnel')
    num_probes={'direct':0,'takeover':0,'probe':1,'double':2}[args.kind.removesuffix('_funnel')]
    if funnel:
        from control.charger_funnel import ChargerFunnel
        expert_class, expert_args = ChargerFunnel, (probes[:num_probes], args.seed)
    else:
        expert_class, expert_args = ChargerRecovery, (probes[:num_probes], model)
    (dest/'collection.json').write_text(json.dumps(dict(kind=args.kind,seed=args.seed,probes=probes[:num_probes]),indent=2))
    # Concurrent cold RTX starts can stall while compiling the scene materials.
    lock=None
    if not args.physics_only:
        lock=(ROOT/'temp/charger-recovery-camera-start.lock').open('a')
        fcntl.flock(lock,fcntl.LOCK_EX)
    with (dest/'actions.csv').open('x',newline='',buffering=1) as trace:
        writer=csv.writer(trace)
        extra = ('motion','ref_dz','entry_dz','entry_dx','entry_dy','entry_yaw','tight_ticks') if funnel else ()
        writer.writerow(('row','label','stage','phase','touches','contact_age','plug_x','plug_y','plug_z','force_N','gripper',*extra))
        class RecordedExpert(expert_class):
            def __init__(self):
                super().__init__(*expert_args)
                self.row=0
            def act(self,env):
                if lock is not None and not lock.closed and self.row==2:
                    lock.close()
                action=super().act(env)
                pos=(env.scene['specimen'].data.root_link_pose_w.torch[:,:3]-env.scene.env_origins)[0].tolist()
                values = ((self.motion,self.ref_dz,self.entry_height,*self.entry_xy,self.entry_yaw,self.bottom_count)
                          if funnel else ())
                writer.writerow((self.row,self.label,self.stage,self.phase,self.touches,self.contact_age,
                                 *pos,float(env.daily_support.read()[0]),float(action[0,-1]),*values))
                self.row+=1
                return action
        control.register_controller('charger_recovery_expert',RecordedExpert)
        from tools.run_task import main as run
        sensors = (['--no-camera','--no-video'] if args.physics_only else
                   ['--camera','--video','--video-env','all','--export','hdf5','--export-space','joint','--export-representation','absolute'])
        run(['--task-config',str(sheet),'--controller','charger_recovery_expert','--mode','collect',
             '--num-envs','1','--episodes','1','--max-steps',str(args.max_steps),'--seed',str(args.seed),
             '--device',args.device,'--physics-preset','precise',*sensors,
             '--view','none','--deps','off','--diagnostics','force,daily','--run-root',str(dest/'runs'),'--tag','recovery_expert'])


if __name__=='__main__':
    main()
