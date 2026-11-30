"""Audited expert windows with legacy or full-grid caches (docs/09-policy §18b)."""
import hashlib
import json
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import torch

from policy.charger_action_heads import aligned_targets, chunk_start, grip_history_length, gripper_context, tracking_state
from policy.charger_features import SpatialFeatureStore, load_spatial_cache

ROOT = Path(__file__).resolve().parents[1]


def spatial_host_batch(store, indices, pinned=False):
    indices = np.asarray(indices, dtype=np.int64)
    flat = indices.reshape(-1)
    if np.any(flat < 0) or np.any(flat >= store.shape[0]):
        raise IndexError('Feature index outside the audited dataset')
    episodes = np.searchsorted(store.ends, flat, side='right')
    tensor = torch.empty((len(flat), *store.shape[1:]), dtype=torch.float16, pin_memory=pinned)
    output = tensor.numpy()
    # Copy directly into reusable pinned allocations, without per-episode fancy-index temporaries.
    for index, episode in enumerate(episodes):
        output[index] = store.arrays[episode][flat[index] - store.starts[episode]]
    return tensor.reshape(*indices.shape, *store.shape[1:])


def device_batch(batch, device):
    result = {'obs': {name: value.to(device, non_blocking=True).float() for name, value in batch['obs'].items()},
              'action': batch['action'].to(device, non_blocking=True)}
    if 'action_mask' in batch:
        result['action_mask'] = batch['action_mask'].to(device, non_blocking=True)
    return result


def training_batches(data, indices, device):
    if not isinstance(getattr(data, 'features', None), SpatialFeatureStore):
        for rows in indices:
            yield data.batch(rows, device)
        return
    # The worker performs no random sampling and no CUDA kernels. Checkpoint RNG/order are unchanged.
    iterator = iter(indices)
    pinned = str(device).startswith('cuda')
    with ThreadPoolExecutor(max_workers=1) as worker:
        rows = next(iterator, None)
        pending = None if rows is None else worker.submit(data.host_batch, rows, pinned=pinned)
        while pending is not None:
            host = pending.result()
            rows = next(iterator, None)
            pending = None if rows is None else worker.submit(data.host_batch, rows, pinned=pinned)
            yield device_batch(host, device)


class ExpertBatches:
    def __init__(self, config, method):
        base = ROOT / config['dataset_root']
        audit = json.loads((base / 'audit.json').read_text())
        assert len(audit['episodes']) == config.get('expected_episodes', 60)
        assert audit['total_frames'] == config.get('expected_frames', 60698)
        spatial = config.get('spatial_neck', 'linear') in ('spatial_softmax', 'hybrid_spatial', 'lite_hybrid_spatial')
        self.vision_preprocessing = None
        if spatial:
            cache_root, metadata = load_spatial_cache(config, ROOT)
            self.encoder_sha256 = metadata['encoder_sha256']
            self.features = SpatialFeatureStore(cache_root, metadata)
            cached_rows = metadata['episodes']
            if len(cached_rows) != len(audit['episodes']):
                raise ValueError('Spatial cache episode count differs from the audit')
            self.vision_preprocessing = {k: metadata[k] for k in ('input_size', 'image_mean', 'image_std')}
        else:
            first = json.loads((base / 'cache-first-10/cache.json').read_text())
            self.encoder_sha256 = audit['frozen_encoder_sha256']
            assert first['encoder_sha256'] == self.encoder_sha256 and first['frozen_hash_unchanged']
            assert first['feature_dim'] == 12288 and first['state_columns'] == list(range(9, 25))
            assert first['image_mean'] == first['image_std'] == [0.5] * 3 and first['input_size'] == [224, 224]
            signature = first['signature']
            assert signature['vision_model'] == config['vision_model'] and signature['cameras'] == config['cameras']
            first_rows = {row['seed']: row for row in first['episodes']}
            assert len(first_rows) == 10
            self.features = torch.empty(audit['total_frames'], 2, 12288)
        self.method, self.history, self.chunk = method, config['history_frames'], config['execute_steps']
        state_dim = config.get('state_dim', 16)
        grip_history = grip_history_length(config)
        self.expert_prefix = config.get("expert_prefix", False)
        if self.expert_prefix and (not config.get("action_mask") or method != "ode"):
            raise ValueError("Expert prefixes require masked ODE training")
        self.start_lag = config.get("max_joint_lag") if config.get("align_ode_start") else None
        if config.get("align_ode_start") and (self.start_lag is None or method != "ode" or not spatial):
            raise ValueError("Aligned ODE starts require a lag bound and spatial ODE data")
        self.measured = torch.empty(audit["total_frames"], 7) if self.start_lag is not None else None
        self.states = torch.empty(audit['total_frames'], state_dim)
        self.supervised = torch.empty(audit['total_frames'], dtype=torch.bool) if config.get('action_mask') else None
        self.commands = torch.empty(audit['total_frames'], 8)
        self.initial = torch.empty(len(audit['episodes']), 7)
        starts, times, episodes = [], [], []
        offset = 0
        mask_field = config.get('action_mask_field', 'supervised_action')
        external_mask = mask_field in ('supervised_action_v2', 'supervised_action_funnel')
        mask_path = base / 'dataset' / (mask_field + '.npz') if external_mask else None
        with ExitStack() as stack:
            source = stack.enter_context(h5py.File(base / 'dataset/franka_panda.h5', 'r'))
            sidecar = None
            if self.supervised is not None and external_mask and mask_path.exists():
                sidecar = stack.enter_context(np.load(mask_path, allow_pickle=False))
                expected_seeds = [row['seed'] for row in audit['episodes']]
                if (sidecar['audit_sha256'].item() != hashlib.sha256((base/'audit.json').read_bytes()).hexdigest()
                        or sidecar['seeds'].tolist() != expected_seeds):
                    raise ValueError('Action mask sidecar differs from the source audit')
            for index, episode in enumerate(audit['episodes']):
                raw = source[f'episode_{index:04d}']
                assert json.loads(raw.attrs['meta'])['seed'] == episode['seed']
                count = episode['frames']
                assert len(raw['action']) == count
                if spatial:
                    row = cached_rows[index]
                    if (row['name'], row['seed'], row['length']) != (f'episode_{index:04d}', episode['seed'], count):
                        raise ValueError('Spatial cache order differs from the expert dataset')
                    state = torch.from_numpy(raw['observation.state'][:, 9:25])
                    joints = torch.from_numpy(raw['observation.state'][:, :7])
                    if self.measured is not None:
                        self.measured[offset:offset + count] = joints
                    if state_dim in (23, 25):
                        prior = torch.cat((joints[:1], torch.from_numpy(raw['action'][:-1, :7])))
                        state = tracking_state(state, joints, prior)
                    if grip_history:
                        grip = torch.from_numpy(raw['action'][:, 7])
                        past = torch.cat((grip.new_ones(grip_history), grip[:-1]))
                        state = torch.cat((state, gripper_context(past.unfold(0, grip_history, 1))), dim=-1)
                    self.states[offset:offset + count] = state
                    self.commands[offset:offset + count] = torch.from_numpy(raw['action'][:])
                else:
                    row = episode['cache'] or first_rows[episode['seed']]
                    assert row['length'] == count
                    feature_path, vector_path = (ROOT / row[key] for key in ('feature_path', 'vectors_path'))
                    with np.load(vector_path) as vectors:
                        np.testing.assert_array_equal(vectors['state'], raw['observation.state'][:, 9:25])
                        np.testing.assert_array_equal(vectors['action'], raw['action'][:])
                        np.testing.assert_array_equal(vectors['timestamp'], raw['timestamp'][:])
                        self.states[offset:offset + count] = torch.from_numpy(vectors['state'])
                        self.commands[offset:offset + count] = torch.from_numpy(vectors['action'])
                    data = np.load(feature_path, mmap_mode='r')
                    assert data.shape == (count, 2, 12288) and data.dtype == np.float32
                    self.features[offset:offset + count].numpy()[:] = data
                self.initial[index] = torch.from_numpy(raw['observation.state'][0, :7])
                length = count - self.chunk + 1
                if length <= 0:
                    raise ValueError('Expert trajectory is shorter than the action chunk')
                sample_times = np.arange(length)
                if self.supervised is not None:
                    mask = (np.asarray(raw[mask_field]) if sidecar is None else sidecar[f'episode_{index:04d}'])
                    if mask.dtype != np.bool_:
                        raise ValueError('Expected a boolean expert action mask')
                    if mask.shape != (count,):
                        raise ValueError('Expected one expert supervision flag per applied action')
                    self.supervised[offset:offset + count] = torch.from_numpy(mask)
                    # A chunk receives supervision on each included expert action independently.
                    windows = np.lib.stride_tricks.sliding_window_view(mask,self.chunk)
                    sample_times = np.flatnonzero(windows[:, 0] if self.expert_prefix else windows.any(axis=1))
                starts.extend([offset] * len(sample_times))
                times.extend(sample_times.tolist())
                episodes.extend([index] * len(sample_times))
                offset += count
        assert offset == audit['total_frames'] == self.features.shape[0]
        self.starts, self.times, self.episodes = map(torch.tensor, (starts, times, episodes))

    def host_batch(self, indices, *, pinned=False):
        t = self.times[indices]
        starts = self.starts[indices]
        obs_rows = starts[:, None] + (t[:, None] + torch.arange(1 - self.history, 1)).clamp_min(0)
        if self.method == 'ode':
            command_rows = starts[:, None] + (t[:, None] + torch.arange(-1, self.chunk)).clamp_min(0)
            commands = self.commands[command_rows]
            reset = t == 0
            commands[reset, 0, 7] = 1
            absolute = self.initial[self.episodes[indices]].masked_fill(~reset[:, None], float('nan'))
        else:
            command_rows = starts[:, None] + (t[:, None] + torch.arange(1 - self.history, self.chunk)).clamp_min(0)
            commands = self.commands[command_rows]
            absolute = None
        action = aligned_targets(self.method, self.history, commands, absolute, self.chunk)
        if getattr(self, "start_lag", None) is not None:
            start = action[:, self.history - 1, :7]
            start.copy_(chunk_start(self.measured[starts + t], start, self.start_lag))
        features = (spatial_host_batch(self.features, obs_rows, pinned)
                    if isinstance(self.features, SpatialFeatureStore) else self.features[obs_rows])
        batch = {'obs': {'features': features, 'agent_pos': self.states[obs_rows]}, 'action': action}
        if getattr(self, 'supervised', None) is not None:
            rows = starts[:, None]+t[:, None]+torch.arange(self.chunk)
            mask = self.supervised[rows]
            if getattr(self, "expert_prefix", False):
                # Once the expert stops, later targets depend on an excluded intervention.
                mask = mask.long().cumprod(dim=1).bool()
            batch['action_mask'] = mask
        return batch

    def batch(self, indices, device):
        return device_batch(self.host_batch(indices, pinned=str(device).startswith('cuda')), device)
