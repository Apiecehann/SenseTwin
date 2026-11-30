"""Train frozen-SigLIP UMI diffusion on successful expert data (policy section 17)."""
import argparse
import copy
import functools
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def save_torch(path, value):
    import torch
    pending = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, pending)
    pending.replace(path)


def reconstruction(model, dataset, device):
    import torch
    rows = []
    for index in [0, 50, 150, 250, 590, 700, 850, 950]:
        if index >= dataset.counts[0]:
            continue
        item = {k: v.unsqueeze(0).to(device) for k, v in dataset.sample(index, variant=0).items()}
        generator = torch.Generator(device=device).manual_seed(1337)
        prediction = model.sample(item['features'], item['states'], generator)
        error = (prediction - item['actions']).abs()[0]
        rows.append({'training_sample': index,
                     'joint_mae_deg': float(error[:, :7].mean() * 180 / math.pi),
                     'first_joint_max_error_deg': float(error[0, :7].max() * 180 / math.pi),
                     'gripper_mae': float(error[:, 7].mean()),
                     'predicted_first_gripper': float(prediction[0, 0, 7]),
                     'expert_first_gripper': float(item['actions'][0, 0, 7])})
    return rows


def execute(args):
    import fcntl
    import numpy as np
    import torch
    import yaml
    from policy.umi_data import atomic_json, cache_dataset, ExpertWindows
    from policy.umi_dp import build_head, learning_rate_multiplier
    from policy.umi_reference.ema_model import EMAModel

    config = yaml.safe_load(Path(args.config).read_text())
    if args.epochs:
        config['epochs'] = args.epochs
    if args.output:
        config['output'] = args.output
    if args.dataset:
        config['dataset'] = args.dataset
    if args.expected_episodes:
        config['expected_episodes'] = args.expected_episodes
    output = ROOT / config['output']
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / 'training.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    device = torch.device(config['device'])
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    seed = config['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    def progress(**values):
        values['pid'] = os.getpid()
        values['updated_at_unix'] = time.time()
        atomic_json(output / 'status.json', values)
        print(json.dumps(values), flush=True)

    writer = None
    try:
        assert config['validation_fraction'] == 0
        assert config['history_frames'] == len(config['history_offsets_frames'])
        assert config['history_offsets_frames'] == list(range(1-config['history_frames'], 1))
        assert config['execute_steps'] <= config['horizon']
        progress(stage='cache-preflight', target=config['expected_episodes'])
        cache = ROOT / config.get('feature_cache', str(output / 'cache'))
        metadata = cache_dataset(ROOT / config['dataset'], cache, config, device, progress)
        assert len(metadata['episodes']) == config['expected_episodes']
        dataset = ExpertWindows(metadata, config['history_frames'], config['horizon'])
        config.update(feature_dim=metadata['feature_dim'], state_dim=dataset.state_dim,
                      action_dim=dataset.action_dim)
        assert dataset.action_dim == 8, 'Expected seven joint targets plus gripper'
        loader = torch.utils.data.DataLoader(dataset, batch_size=config['batch_size'], shuffle=True,
                    num_workers=config['num_workers'], pin_memory=True, drop_last=False,
                    persistent_workers=config['num_workers'] > 0)
        # Cache creation must not alter the head initialization or shuffle seed.
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        model = build_head(config, dataset.normalizer).to(device)
        ema_model = copy.deepcopy(model).eval()
        ema = EMAModel(ema_model, update_after_step=0, inv_gamma=1., power=.75,
                       min_value=0., max_value=.9999)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'],
                    betas=(.95, .999), eps=1e-8, weight_decay=1e-6)
        initialization = {}
        if not args.resume and config.get('initialize_from'):
            from policy.umi_warmstart import warmstart
            initialization = warmstart(ROOT/config['initialize_from'], config, metadata,
                                       model, ema_model, optimizer, ema)
            atomic_json(output/'initialization.json', initialization)
        total_updates = config['epochs'] * len(loader)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, functools.partial(
                    learning_rate_multiplier, warmup=config['warmup_steps'], total=total_updates))
        history, updates, start_epoch = [], 0, 0
        if args.resume:
            saved = torch.load(output / 'last-training.pt', map_location=device, weights_only=True)
            assert saved['config'] == config, 'Resume configuration changed'
            model.load_state_dict(saved['model'])
            ema_model.load_state_dict(saved['ema'])
            optimizer.load_state_dict(saved['optimizer'])
            scheduler.load_state_dict(saved['scheduler'])
            ema.optimization_step = saved['ema_step']
            initialization = saved.get('initialization', {})
            history, updates, start_epoch = saved['history'], saved['updates'], saved['epoch']
            torch.set_rng_state(saved['torch_rng'].cpu())
            torch.cuda.set_rng_state_all([v.cpu() for v in saved['cuda_rng']])
        if config.get('tensorboard', False):
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(str(output / 'tensorboard'), flush_secs=15,
                                   purge_step=updates + 1 if args.resume else None)
            writer.add_text('run/config', json.dumps(config, indent=2), global_step=updates)

        atomic_json(output / 'config.json', config)
        atomic_json(output / 'provenance.json', {
            'frozen_encoder_sha256': metadata['encoder_sha256'],
            'frozen_hash_unchanged': metadata['frozen_hash_unchanged'],
            'training_episodes': len(metadata['episodes']), 'training_frames': dataset.frames,
            'training_windows': len(dataset), 'validation_episodes': 0,
            'optimizer_updates_planned': total_updates,
            'head_parameters': sum(p.numel() for p in model.parameters()),
            'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
            'encoder_in_optimizer': False,
            'feature_variants': metadata.get('feature_variants', 1),
            'feature_augmentation': config.get('feature_augmentation'),
            'image_transport': config.get('image_transport'),
            'initialization': initialization,
            'packages': {k: importlib.metadata.version(k) for k in ['torch','timm','diffusers','huggingface-hub']}})

        def checkpoint(epoch):
            payload = {'format': 'siglip2-umi-dp-v1', 'config': config,
                       'model': ema_model.state_dict(), 'normalizer': dataset.normalizer,
                       'encoder_sha256': metadata['encoder_sha256'],
                       'epoch': epoch, 'updates': updates, 'weights': 'ema',
                       'cumulative_epochs': initialization.get('origin_epochs', 0) + epoch,
                       'cumulative_updates': initialization.get('origin_updates', 0) + updates,
                       'validation_loss': None, 'training_episodes': len(metadata['episodes'])}
            save_torch(output / 'policy.pt', payload)
            save_torch(output / 'last-training.pt', {
                'config': config, 'model': model.state_dict(), 'ema': ema_model.state_dict(),
                'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                'ema_step': ema.optimization_step, 'history': history, 'updates': updates,
                'epoch': epoch, 'torch_rng': torch.get_rng_state(),
                'initialization': initialization,
                'cumulative_epochs': initialization.get('origin_epochs', 0) + epoch,
                'cumulative_updates': initialization.get('origin_updates', 0) + updates,
                'cuda_rng': torch.cuda.get_rng_state_all()})

        started = time.time()
        stop = False
        with (output / 'metrics.jsonl').open('a' if args.resume else 'w', buffering=1) as log:
            for epoch in range(start_epoch + 1, config['epochs'] + 1):
                model.train()
                loss_sum, examples, epoch_start = 0., 0, time.time()
                for batch in loader:
                    batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                    loss = model.loss(batch['features'], batch['states'], batch['actions'])
                    if not torch.isfinite(loss):
                        raise RuntimeError(f'Nonfinite training loss at update {updates}')
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    learning_rate = optimizer.param_groups[0]['lr']
                    optimizer.step()
                    scheduler.step()
                    ema.step(model)
                    updates += 1
                    count = len(batch['actions'])
                    loss_value = float(loss.detach())
                    loss_sum += loss_value * count
                    if writer is not None:
                        writer.add_scalar('train/noise_mse', loss_value, updates)
                        writer.add_scalar('train/learning_rate', learning_rate, updates)
                    examples += count
                    if updates == 1 or updates % config['log_every_updates'] == 0:
                        row = dict(epoch=epoch, updates=updates, train_loss=loss_value,
                                   learning_rate=learning_rate, ema_decay=ema.decay)
                        log.write(json.dumps(row) + '\n')
                        progress(stage='train', **row, total_updates=total_updates)
                    if args.max_updates and updates >= args.max_updates:
                        stop = True
                        break
                row = dict(epoch=epoch, updates=updates, train_loss=loss_sum/max(examples,1),
                           learning_rate=optimizer.param_groups[0]['lr'], wall_s=time.time()-epoch_start,
                           validation_loss=None)
                if epoch % config['action_diagnostic_every_epochs'] == 0 or stop or epoch == config['epochs']:
                    row['training_action_reconstruction'] = reconstruction(ema_model, dataset, device)
                if writer is not None:
                    writer.add_scalar('train/epoch_noise_mse', row['train_loss'], updates)
                    writer.flush()
                history.append(row)
                atomic_json(output / 'history.json', {'history': history, 'config': config,
                    'validation_episodes': 0, 'checkpoint_selection': 'final_ema_fixed_budget'})
                if epoch % config['checkpoint_every_epochs'] == 0 or stop or epoch == config['epochs']:
                    checkpoint(epoch)
                progress(stage='train', **row, total_updates=total_updates)
                if stop:
                    break
        progress(stage='smoke-complete' if args.max_updates else 'trained',
                 updates=updates, epochs=epoch, wall_s=time.time()-started,
                 checkpoint=str(output / 'policy.pt'), training_episodes=len(metadata['episodes']),
                 validation_episodes=0)
    except BaseException as exc:
        progress(stage='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        if writer is not None:
            writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--config', default='examples/charger-siglip2-umi/training.yml', help='Training YAML configuration')
    parser.add_argument('--output', default='', help='Override output directory')
    parser.add_argument('--dataset', default='', help='Override training HDF5 path')
    parser.add_argument('--expected-episodes', type=int, default=0, help='Override required successful episode count')
    parser.add_argument('--epochs', type=int, default=0, help='Override epoch budget')
    parser.add_argument('--max-updates', type=int, default=0, help='Bound a smoke run; zero runs full training')
    parser.add_argument('--resume', action='store_true', help='Resume the latest atomic training checkpoint')
    execute(parser.parse_args())


if __name__ == '__main__':
    main()
