"""Validate funnel references against recorded socket-relative motion and construct action masks."""
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np


COUNTS = {'direct_funnel': 18, 'probe_funnel': 32, 'double_funnel': 10}


def funnel_mask(rows, actions):
    keep = np.array([row['label'] in ('expert', 'recovery') for row in rows])
    pickup = np.array([row['motion'] in ('pickup', 'lift_upright') for row in rows])
    delta = np.abs(np.diff(actions, axis=0, prepend=actions[:1]))
    stationary = pickup & keep & (delta[:, :7].max(axis=1) < .00025) & (delta[:, 7] < 1e-7)
    stationary[0] = False
    edges = np.flatnonzero(np.diff(np.r_[False, stationary, False]))
    for start, end in edges.reshape(-1, 2):
        keep[start:max(start, end-2)] = False
    return keep


def validate_funnel(rows, actions, xy, dz, events):
    mask = funnel_mask(rows, actions)
    motion = np.array([row['motion'] for row in rows])
    release = np.flatnonzero(motion == 'release')
    if not len(release) or int(rows[release[0]-1]['tight_ticks']) != 10:
        raise ValueError('Missing stable ten-frame bottom correction before release')
    release_error, final_error = np.hypot(xy, dz)[[release[0], -1]]
    if max(release_error, final_error) >= .22:
        raise ValueError(f'Release/final errors {release_error:.4f}/{final_error:.4f} mm')
    ref = np.array([float(row['ref_dz'])*1000 for row in rows])
    velocity = np.diff(ref, prepend=np.nan)
    final_start = events[-1]['unload_row'] if events else 0
    if events and not mask[final_start:].all():
        raise ValueError('The final recovery tail has missing supervision')
    if len(events) == 2 and mask[events[0]['unload_row']:final_start].any():
        raise ValueError('The intermediate biased recovery leaked into supervision')
    near = mask & (np.arange(len(rows)) < release[0]) & (xy < 15) & (dz >= 24) & (dz <= 40)
    lifting = near & (motion == 'unload_to_funnel')
    down = near & ~lifting
    if not down.any() or not np.all(velocity[down] < -.15):
        raise ValueError(f'Supervised approach/descent outside velocity contract: {velocity[down]}')
    if events and (not lifting.any() or not np.allclose(velocity[lifting], .45, atol=1e-6)):
        raise ValueError('Supervised unload outside upward velocity contract')
    # The wider band also forbids flat references above the opening.
    wide = mask & (np.arange(len(rows)) < release[0]) & (xy < 15) & (dz >= 23) & (dz <= 42)
    if not np.all(np.isfinite(velocity[wide]) & (np.abs(velocity[wide]) > 1e-7)):
        raise ValueError('Supervised near-socket stationary or undefined reference')
    return mask, dict(descending_rows=int(down.sum()), unload_rows=int(lifting.sum()),
                      slowest_descent_mm_step=float(velocity[down].max()),
                      release_3d_mm=float(release_error), final_3d_mm=float(final_error))


def write_sidecar(root, audit):
    import csv
    dataset = root/'dataset'
    masks = {}
    with h5py.File(dataset/'franka_panda.h5', 'r') as source:
        for i, row in enumerate(audit['episodes']):
            key = f'episode_{i:04d}'
            group = source[key]
            if json.loads(group.attrs['meta'])['seed'] != row['seed']:
                raise ValueError('Merged episode order differs from audit')
            with Path(row['trace']).open() as trace:
                mask = funnel_mask(list(csv.DictReader(trace)), group['action'][:])
            if len(mask) != row['frames'] or int(mask.sum()) != row['supervised_frames']:
                raise ValueError('Merged episode mask differs from the verified camera take')
            masks[key] = mask
    windows = sum(int(mask[:-7].sum()) for mask in masks.values())
    masks['seeds'] = np.array([r['seed'] for r in audit['episodes']], dtype=np.int64)
    masks['audit_sha256'] = np.array(hashlib.sha256((root/'audit.json').read_bytes()).hexdigest())
    dest = dataset/'supervised_action_funnel.npz'
    with dest.with_suffix('.partial').open('wb') as stream:
        np.savez_compressed(stream, **masks)
    dest.with_suffix('.partial').replace(dest)
    return windows
