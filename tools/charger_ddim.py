"""Collect, train and execute the ChargerSocket DDIM pilot (docs/09-policy §14)."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + '.tmp')
    pending.write_text(json.dumps(value, indent=2), encoding='utf-8')
    pending.replace(path)


def compatible(first, other):
    """Refuse combining trajectories from different action or observation contracts."""
    for field in ('space', 'representation', 'fps', 'state_layout', 'action_layout', 'robot'):
        if getattr(first, field) != getattr(other, field):
            raise ValueError(f'dataset {field} differs')
    if first.videos != other.videos:
        raise ValueError('dataset cameras differ')
    for field in ('spec_hash', 'task_id', 'observation_groups'):
        if first.source.get(field) != other.source.get(field):
            raise ValueError(f'dataset source {field} differs')


def run_child(name, arguments, directory):
    directory.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, '-u', *map(str, arguments)]
    write_json(directory / f'{name}-command.json', command)
    print(f'[pipeline] {name}: {" ".join(command)}', flush=True)
    with (directory / f'{name}.log').open('w') as stream:
        result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    write_json(directory / f'{name}-result.json', {'returncode': result.returncode})
    if result.returncode:
        raise RuntimeError(f'{name} exited {result.returncode}; see {directory / (name + ".log")}')


def find_run(parent, required):
    paths = sorted(Path(parent).rglob(required))
    if len(paths) != 1:
        raise RuntimeError(f'expected one {required} under {parent}, found {len(paths)}')
    return paths[0].parent


def merge_successes(paths, destination):
    from export import read_dataset, write_dataset
    datasets = [read_dataset(path) for path in paths]
    first = datasets[0]
    rows = []
    for dataset in datasets:
        compatible(first, dataset)
        for row in dataset.rows:
            if row.success:
                rows.append(replace(row, index=len(rows)))
    if len(rows) < 2:
        raise ValueError('need at least two successful episodes for an episode split')
    source = {**first.source, 'merged_sources': [str(p) for p in paths]}
    return write_dataset(replace(first, rows=tuple(rows), source=source), destination, 'hdf5')


def execute(cfg, status, collect_only=False):
    import numpy as np
    import yaml
    from export import read_dataset
    output = ROOT / cfg['output']
    task = yaml.safe_load((ROOT / cfg['task_config']).read_text())
    accepted = []
    for attempt in range(cfg['max_attempts']):
        if len(accepted) >= cfg['demonstrations']:
            break
        directory = output / 'attempts' / f'{attempt:03d}'
        directory.mkdir(parents=True, exist_ok=True)
        seed = cfg['collection_seed'] + attempt
        rng = np.random.default_rng(seed)
        episode = json.loads(json.dumps(task))
        episode['initial_xy'] = (np.array([.43, -.17]) + rng.uniform(-cfg['initial_offset_m'], cfg['initial_offset_m'], 2)).tolist()
        episode['support_xy'] = (np.array([.42, .14]) + rng.uniform(-cfg['support_offset_m'], cfg['support_offset_m'], 2)).tolist()
        episode['initial_yaw'] = float(rng.uniform(-cfg['initial_yaw_deg'], cfg['initial_yaw_deg']))
        episode['collection_metadata_dir'] = str(directory.resolve())
        sheet = directory / 'task.yml'
        if not sheet.exists():
            sheet.write_text(yaml.safe_dump(episode, sort_keys=False))
        marker = directory / 'collect-result.json'
        if not marker.exists() or json.loads(marker.read_text())['returncode'] != 0:
            status(stage='collect', attempt=attempt, accepted=len(accepted), target=cfg['demonstrations'])
            run_child('collect', ['tools/run_task.py', '--task-config', sheet, '--controller', 'charger_insertion',
                '--mode', 'collect', '--num-envs', '1', '--episodes', '1', '--max-steps', cfg['max_steps'],
                '--seed', seed, '--device', cfg['device'], '--physics-preset', 'precise', '--camera', '--video',
                '--video-env', 'all', '--view', 'none', '--deps', 'off', '--diagnostics', 'force,daily',
                '--export', 'hdf5', '--export-space', 'joint', '--export-representation', 'absolute',
                '--run-root', directory / 'runs', '--tag', 'expert'], directory)
        files = list((directory / 'runs').rglob('*.h5'))
        if len(files) != 1:
            raise RuntimeError(f'expected one dataset in {directory}, found {len(files)}')
        dataset = read_dataset(files[0])
        if dataset.rows and all(row.success for row in dataset.rows):
            accepted.append(files[0])
        write_json(directory / 'acceptance.json', {'accepted': files[0] in accepted, 'seed': seed})
    if len(accepted) != cfg['demonstrations']:
        raise RuntimeError(f'only {len(accepted)} successful demonstrations; refusing training')
    status(stage='merge', demonstrations=len(accepted))
    dataset = merge_successes(accepted, output / 'dataset')
    if collect_only:
        status(stage='collected', demonstrations=len(accepted), dataset=str(dataset),
               sources=[str(path) for path in accepted], training_started=False)
        return
    train_root = output / 'training'
    summaries = list(train_root.rglob('summary.json')) if train_root.exists() else []
    if not summaries:
        status(stage='train', dataset=str(dataset), steps=cfg['training_steps'])
        run_child('train', ['tools/train_task.py', '--dataset', dataset, '--model-config', cfg['model_config'],
            '--observation', 'policy', '--steps', cfg['training_steps'], '--batch-size', cfg['batch_size'],
            '--validation-fraction', cfg['validation_fraction'], '--learning-rate', cfg['learning_rate'],
            '--weight-decay', cfg['weight_decay'], '--device', cfg['device'], '--seed', cfg['training_seed'],
            '--run-root', train_root, '--tag', 'ddim-rgb', '--print-every', '1'], output)
    trained = find_run(train_root, 'summary.json')
    checkpoint = trained / 'policy.pt'
    if not checkpoint.is_file():
        raise RuntimeError('training summary exists without a checkpoint')
    eval_root = output / 'evaluation'
    if not list(eval_root.rglob('summary.json')):
        status(stage='evaluate', checkpoint=str(checkpoint))
        run_child('evaluate', ['tools/run_task.py', '--task-config', cfg['task_config'], '--checkpoint', checkpoint,
            '--mode', 'eval', '--num-envs', '1', '--episodes', cfg['evaluation_episodes'],
            '--max-steps', cfg['max_steps'] * cfg['evaluation_episodes'], '--seed', cfg['evaluation_seed'],
            '--device', cfg['device'], '--physics-preset', 'precise', '--camera', '--video', '--video-env', 'all',
            '--view', 'none', '--deps', 'off', '--diagnostics', 'force,plan', '--export', 'hdf5',
            '--export-space', 'joint', '--export-space', 'ee', '--export-representation', 'absolute',
            '--run-root', eval_root, '--tag', 'ddim-rgb'], output)
    evaluated = find_run(eval_root, 'summary.json')
    status(stage='video', checkpoint=str(checkpoint), evaluation=str(evaluated))
    run_child('video', ['tools/video_from_recording.py', evaluated, '--per-episode', '--out', output / 'videos'], output)
    videos = sorted(str(p) for p in (output / 'videos').rglob('*.mp4'))
    if not videos:
        raise RuntimeError('video tool completed without an MP4')
    status(stage='complete', checkpoint=str(checkpoint), evaluation=str(evaluated), videos=videos)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--config', default='examples/charger-ddim/pipeline.yml', help='Pipeline YAML configuration')
    parser.add_argument('--collect-only', action='store_true', help='Collect and merge successful expert data without training or evaluation')
    args = parser.parse_args(argv)
    import yaml
    cfg = yaml.safe_load(Path(args.config).read_text())
    output = ROOT / cfg['output']
    output.mkdir(parents=True, exist_ok=True)
    lock = output / 'pipeline.lock'
    if lock.exists():
        pid = int(lock.read_text())
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            lock.unlink()
        else:
            raise RuntimeError(f'pipeline process {pid} already exists')
    with lock.open('x') as stream:
        stream.write(str(os.getpid()))
    def status(**values):
        write_json(output / 'status.json', values)
        print('[pipeline] ' + json.dumps(values), flush=True)
    try:
        execute(cfg, status, collect_only=args.collect_only)
    except Exception as exc:
        status(stage='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        lock.unlink(missing_ok=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
