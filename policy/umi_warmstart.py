"""Checked initialization of a new UMI training phase (policy section 17a)."""
from pathlib import Path
import json
import torch

ARCHITECTURE = ('model', 'vision_model', 'cameras', 'projection_dim', 'history_frames',
                'history_offsets_frames', 'horizon', 'diffusion_steps', 'feature_dim',
                'state_dim', 'action_dim', 'diffusion_step_embed_dim', 'down_dims',
                'kernel_size', 'n_groups')


def warmstart(path, config, metadata, model, ema_model, optimizer, ema):
    path = Path(path)
    saved = torch.load(path, map_location='cpu', weights_only=True)
    for name in ARCHITECTURE:
        if saved['config'][name] != config[name]:
            raise ValueError(f'Warm-start architecture mismatch: {name}')
    provenance = json.loads((path.parent/'provenance.json').read_text())
    if provenance['frozen_encoder_sha256'] != metadata['encoder_sha256']:
        raise ValueError('Warm-start frozen encoder identity changed')
    for name in ('action_scale', 'action_offset', 'state_scale', 'state_offset'):
        if not torch.equal(saved['model'][name], model.state_dict()[name].cpu()):
            raise ValueError(f'Warm-start normalizer mismatch: {name}')
    model.load_state_dict(saved['model'])
    ema_model.load_state_dict(saved['ema'])
    ema.optimization_step = saved['ema_step']
    carry_optimizer = config.get('carry_optimizer_state', True)
    if carry_optimizer:
        optimizer.load_state_dict(saved['optimizer'])
    for group in optimizer.param_groups:
        group['lr'] = config['learning_rate']
        group['initial_lr'] = config['learning_rate']
    return {'source': str(path.resolve()), 'source_epoch': saved['epoch'],
            'source_updates': saved['updates'],
            'origin_epochs': saved.get('cumulative_epochs', saved['epoch']),
            'origin_updates': saved.get('cumulative_updates', saved['updates']),
            'optimizer_moments_restored': carry_optimizer,
            'ema_step_restored': saved['ema_step'], 'schedule_restarted': True,
            'input_perturbation_before': saved['config']['input_perturbation'],
            'input_perturbation_after': config['input_perturbation']}
