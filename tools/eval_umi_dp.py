"""Test the final UMI-derived EMA policy on independently randomized layouts."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--config', default='examples/charger-siglip2-umi/training.yml', help='Shared training/execution configuration')
    parser.add_argument('--checkpoint', default='runs/charger-siglip2-umi/policy.pt', help='Final EMA checkpoint')
    parser.add_argument('--output', default='runs/charger-siglip2-umi/test', help='Independent test outputs')
    parser.add_argument('--episodes', type=int, default=5, help='Number of independent test layouts')
    parser.add_argument('--seed', type=int, default=20362114, help='First independent test seed')
    parser.add_argument('--max-steps', type=int, default=3000, help='Maximum simulator steps per test episode')
    parser.add_argument('--device', default='cuda:0', help='Inference device')
    parser.add_argument('--task-config', default='', help='Exact task configuration used by an internal child')
    parser.add_argument('--child', action='store_true', help='Execute a single saved layout in this process')
    args = parser.parse_args()
    os.environ.update(OMP_NUM_THREADS='4', PXR_WORK_THREAD_LIMIT='1', TORCH_CUDNN_V8_API_DISABLED='1',
                      HF_HOME=str(ROOT/'models/huggingface'), HF_ENDPOINT='https://hf-mirror.com', HF_HUB_OFFLINE='1')
    import torch
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    if args.child:
        import control
        from policy.umi_controller import UmiDiffusionController
        control.register_controller('siglip2_umi_dp', lambda: UmiDiffusionController(args.checkpoint, args.device))
        from tools.run_task import main as run_task
        return run_task(['--task-config', args.task_config, '--controller', 'siglip2_umi_dp',
            '--mode', 'eval', '--num-envs', '1', '--episodes', '1', '--max-steps', str(args.max_steps),
            '--seed', str(args.seed), '--device', args.device, '--physics-preset', 'precise',
            '--camera', '--video', '--video-env', 'all', '--view', 'none', '--deps', 'off',
            '--diagnostics', 'force', '--run-root', args.output, '--tag', 'umi-dp-test'])
    import numpy as np
    import yaml
    from policy.umi_data import atomic_json
    config = yaml.safe_load((ROOT / args.config).read_text())
    base = yaml.safe_load((ROOT / config['task_config']).read_text())
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for index in range(args.episodes):
        seed = args.seed + index
        assert not 20262114 <= seed < 20262214, 'Test seed overlaps expert collection range'
        rng = np.random.default_rng(seed)
        task = dict(base)
        task['initial_xy'] = (np.array([.43, -.17]) + rng.uniform(-.015, .015, 2)).tolist()
        task['support_xy'] = (np.array([.42, .14]) + rng.uniform(0., 0., 2)).tolist()
        task['initial_yaw'] = float(rng.uniform(-5., 5.))
        directory = output / f'seed-{seed}'
        directory.mkdir(parents=True, exist_ok=False)
        sheet = directory / 'task.yml'
        sheet.write_text(yaml.safe_dump(task, sort_keys=False))
        command = [sys.executable, '-u', 'tools/eval_umi_dp.py', '--config', args.config,
            '--checkpoint', args.checkpoint, '--output', str(directory/'runs'), '--episodes', '1',
            '--seed', str(seed), '--max-steps', str(args.max_steps), '--device', args.device,
            '--task-config', str(sheet), '--child']
        atomic_json(directory/'command.json', command)
        with (directory/'test.log').open('w') as stream:
            child = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        if child.returncode:
            raise RuntimeError(f'Test seed {seed} failed to execute; see {directory}/test.log')
        summaries = list((directory/'runs').rglob('summary.json'))
        assert len(summaries) == 1
        result = json.loads(summaries[0].read_text())
        results.append({'seed': seed, 'task_config': str(sheet), 'result': result})
        atomic_json(output/'results.json', results)
        video = [sys.executable, 'tools/video_from_recording.py', str(summaries[0].parent),
                 '--per-episode', '--out', str(directory/'videos'), '--views', 'scene,wrist', '--no-panel']
        with (directory/'video.log').open('w') as stream:
            subprocess.run(video, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
    atomic_json(output/'summary.json', {'episodes': len(results),
        'successes': sum(row['result']['successes'] for row in results), 'checkpoint': args.checkpoint,
        'checkpoint_selection': 'final_ema_fixed_budget', 'results': results})
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
