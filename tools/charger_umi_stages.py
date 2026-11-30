"""Run successive fixed-budget UMI continuation phases and retain all tests (section 17a)."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def artifacts(output, config):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from policy.umi_data import atomic_json
    history = json.loads((output/'history.json').read_text())['history']
    with (output/'training-loss.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['phase_epoch','phase_updates','train_mse','learning_rate'])
        writer.writerows([r['epoch'],r['updates'],r['train_loss'],r['learning_rate']] for r in history)
    fig, ax = plt.subplots(figsize=(9,4.5), layout='constrained')
    ax.plot([r['epoch'] for r in history],[r['train_loss'] for r in history])
    ax.set(xlabel='Epoch within phase', ylabel='Training noise-prediction MSE',
           title=f"Input perturbation {config['input_perturbation']} | {config['epochs']} additional epochs")
    ax.grid(alpha=.25)
    fig.savefig(output/'training-loss.png', dpi=160)
    plt.close(fig)
    # Measure the same final EMA weights under both noise conditions, with paired RNGs.
    import torch
    from policy.umi_data import ExpertWindows
    from policy.umi_dp import build_head
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    checkpoint = torch.load(output/'policy.pt', map_location='cuda', weights_only=True)
    model = build_head(checkpoint['config'],checkpoint['normalizer']).cuda().eval()
    model.load_state_dict(checkpoint['model'])
    metadata = json.loads((ROOT/config['feature_cache']/'cache.json').read_text())
    dataset = ExpertWindows(metadata, config['history_frames'], config['horizon'])
    indices = torch.randperm(len(dataset),generator=torch.Generator().manual_seed(719))[:1024].tolist()
    totals = {0.1:0.,0.:0.}
    with torch.inference_mode():
        for start in range(0,len(indices),32):
            rows = [dataset[i] for i in indices[start:start+32]]
            batch = {k:torch.stack([r[k] for r in rows]).cuda() for k in rows[0]}
            for perturbation in totals:
                model.config['input_perturbation'] = perturbation
                torch.manual_seed(1000+start)
                torch.cuda.manual_seed_all(1000+start)
                totals[perturbation] += float(model.loss(batch['features'],batch['states'],batch['actions']))*len(rows)
    atomic_json(output/'paired-mse.json', {'training_windows':len(indices),
        'mse_with_perturbation_0_1':totals[0.1]/len(indices),
        'mse_without_extra_perturbation':totals[0.]/len(indices),
        'weights':'final_ema','parameter_updates_during_measurement':0})
    del model,checkpoint,dataset
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--config',default='examples/charger-siglip2-extended/plan.yml',help='Sequential phase plan')
    parser.add_argument('--resume',action=argparse.BooleanOptionalAction,default=False,help='Continue interrupted stages without replacing existing outputs')
    args = parser.parse_args()
    import yaml
    from policy.umi_data import atomic_json
    plan = yaml.safe_load((ROOT/args.config).read_text())
    directory = ROOT/plan['output']
    directory.mkdir(parents=True,exist_ok=True)
    lock = (directory/'pipeline.lock').open('a')
    fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS='4',PXR_WORK_THREAD_LIMIT='1',TORCH_CUDNN_V8_API_DISABLED='1',
        HF_HOME=str(ROOT/'models/huggingface'),HF_ENDPOINT='https://hf-mirror.com',HF_HUB_OFFLINE='1')
    os.environ.update({k:env[k] for k in ['OMP_NUM_THREADS','PXR_WORK_THREAD_LIMIT','TORCH_CUDNN_V8_API_DISABLED','HF_HOME','HF_ENDPOINT','HF_HUB_OFFLINE']})

    def status(stage,**fields):
        value=dict(stage=stage,pid=os.getpid(),updated_at_unix=time.time(),**fields)
        atomic_json(directory/'status.json',value)
        print(json.dumps(value),flush=True)

    def run(label,command,output):
        atomic_json(output/(label+'-command.json'),command)
        with (output/(label+'.log')).open('a' if args.resume else 'w') as stream:
            process=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
            status(label,phase_output=str(output),child_pid=process.pid)
            result=process.wait()
        if result:raise RuntimeError(f'{label} exited {result}; see {output/(label+".log")}')

    try:
        for sheet in plan['phases']:
            config=yaml.safe_load((ROOT/sheet).read_text())
            output=ROOT/config['output']
            output.mkdir(parents=True,exist_ok=True)
            completed=output/'phase-summary.json'
            if completed.exists():
                if not args.resume:raise RuntimeError(f'Completed phase exists: {output}; use --resume')
                continue
            previous=json.loads((output/'status.json').read_text()) if (output/'status.json').exists() else {}
            if previous.get('stage')!='trained':
                command=[sys.executable,'-u','tools/train_umi_dp.py','--config',sheet,
                    '--output','','--dataset','','--expected-episodes','0','--epochs','0','--max-updates','0']
                if args.resume and (output/'last-training.pt').exists():command.append('--resume')
                elif not args.resume and (output/'policy.pt').exists():raise RuntimeError('Existing phase checkpoint; use --resume')
                run('train',command,output)
            status('artifacts',phase_output=str(output))
            artifacts(output,config)
            test_output=output/'test'
            if not (test_output/'summary.json').exists():
                if test_output.exists():
                    index=2
                    while (output/f'test-attempt-{index}').exists():index+=1
                    test_output=output/f'test-attempt-{index}'
                run('test',[sys.executable,'-u','tools/eval_umi_dp.py','--config',sheet,
                    '--checkpoint',str(output/'policy.pt'),'--output',str(test_output),
                    '--episodes',str(plan['test_episodes']),'--seed',str(plan['test_seed']),
                    '--max-steps',str(plan['test_max_steps']),'--device',config['device'],'--task-config',''],output)
            atomic_json(completed,{'config':sheet,'checkpoint':str(output/'policy.pt'),
                'input_perturbation':config['input_perturbation'],'additional_epochs':config['epochs'],
                'test_summary':str(test_output/'summary.json'),'loss_curve':str(output/'training-loss.png')})
        status('complete',phases=plan['phases'])
    except BaseException as exc:
        status('failed',error=f'{type(exc).__name__}: {exc}')
        raise


if __name__=='__main__':
    main()
