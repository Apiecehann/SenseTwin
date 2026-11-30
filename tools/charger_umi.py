"""Train and test the final EMA policy after successful expert collection (section 17)."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--config', default='examples/charger-siglip2-umi/training.yml', help='Shared policy configuration')
    parser.add_argument('--resume', action=argparse.BooleanOptionalAction, default=False, help='Resume the last completed training checkpoint')
    args = parser.parse_args()
    import yaml
    import h5py
    from policy.umi_data import atomic_json
    cfg = yaml.safe_load((ROOT/args.config).read_text())
    output = ROOT/cfg['output']
    output.mkdir(parents=True,exist_ok=True)
    lock = (output/'pipeline.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX|fcntl.LOCK_NB)
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS='4',PXR_WORK_THREAD_LIMIT='1',TORCH_CUDNN_V8_API_DISABLED='1',
               HF_HOME=str(ROOT/'models/huggingface'),HF_ENDPOINT='https://hf-mirror.com',HF_HUB_OFFLINE='1')

    # Prefer the active Python environment's CUDA libraries over older system copies.
    import site
    libraries = sorted({str(p) for base in site.getsitepackages()
                        for p in (Path(base)/'nvidia').glob('*/lib') if p.is_dir()})
    if libraries:
        env['LD_LIBRARY_PATH'] = os.pathsep.join(libraries + [
            value for value in [env.get('LD_LIBRARY_PATH', '')] if value])

    def status(stage,**fields):
        row=dict(stage=stage,pid=os.getpid(),updated_at_unix=time.time(),**fields)
        atomic_json(output/'pipeline-status.json',row)
        print(json.dumps(row),flush=True)

    def run(name,command):
        atomic_json(output/(name+'-command.json'),command)
        with (output/(name+'.log')).open('a' if args.resume else 'w') as log:
            process=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,
                                     stdout=log,stderr=subprocess.STDOUT)
            status(name,child_pid=process.pid,log=str(output/(name+'.log')))
            result=process.wait()
        if result:
            raise RuntimeError(f'{name} exited {result}; see {output/(name+".log")}')

    try:
        assert cfg['validation_fraction']==0
        with h5py.File(ROOT/cfg['dataset'],'r') as dataset:
            episodes=[k for k in dataset if k.startswith('episode_')]
            assert len(episodes)==cfg['expected_episodes']
            assert all(json.loads(dataset[k].attrs['meta'])['success'] for k in episodes)
            frames=sum(len(dataset[k]['action']) for k in episodes)
        if not args.resume and (output/'policy.pt').exists():
            raise RuntimeError('Existing policy found; use --resume or choose a new output')
        status('data-verified',successful_episodes=len(episodes),frames=frames)
        train=[sys.executable,'-u','tools/train_umi_dp.py','--config',args.config,
               '--output','','--dataset','','--expected-episodes','0','--epochs','0','--max-updates','0']
        if args.resume:train.append('--resume')
        run('train',train)
        run('test',[sys.executable,'-u','tools/eval_umi_dp.py','--config',args.config,
            '--checkpoint',str(output/'policy.pt'),'--output',str(output/'test'),
            '--episodes','5','--seed','20362114','--max-steps','3000','--device',cfg['device'],
            '--task-config',''])
        status('complete',checkpoint=str(output/'policy.pt'),test_summary=str(output/'test/summary.json'))
    except BaseException as exc:
        status('failed',error=f'{type(exc).__name__}: {exc}')
        raise


if __name__=='__main__':
    main()
