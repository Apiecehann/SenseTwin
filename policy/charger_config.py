"""Resolve dataset-dependent training counts after the funnel collection has been audited."""
import json
from pathlib import Path


def resolve_counts(config, root):
    if config.get('action_mask_field') != 'supervised_action_funnel' or config.get('expected_frames') is not None:
        return config
    dataset = Path(root) / config['dataset_root']
    audit = json.loads((dataset / 'audit.json').read_text())
    mask = json.loads((dataset / 'mask-audit.json').read_text())
    updates = (mask['windows'] + config['batch_size'] - 1) // config['batch_size']
    if (len(audit['episodes']) != config['expected_episodes'] or audit['total_frames'] != mask['frames']
            or not updates or updates != mask['updates_per_epoch']):
        raise ValueError('The funnel collection and mask audit disagree on training counts')
    return dict(config, expected_frames=mask['frames'], total_updates=updates * config['minimum_epochs'])
