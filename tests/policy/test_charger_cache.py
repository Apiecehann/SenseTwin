"""FP16 cache isolation, integrity and episode-safe history sampling."""
import json

import h5py
import numpy as np
import pytest
import torch
from torch import nn

from policy.charger_features import build_spatial_cache, load_spatial_cache, SpatialFeatureStore


class Encoder(nn.Module):
    def __init__(self, name, pool_grid=None):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(()), requires_grad=False)
        self.feature_shape = (2, 16, 16)
        self.input_size, self.mean, self.std = (256, 256), (.5,) * 3, (.5,) * 3

    def fingerprint(self):
        return 'frozen-fixture'

    @torch.no_grad()
    def forward(self, frames):
        return frames[:, 0, 0, 0].float()[:, None, None, None].expand(-1, 2, 16, 16)


def fixture(tmp_path, monkeypatch):
    import policy.umi_vision as vision
    monkeypatch.setattr(vision, 'FrozenSpatialVision', Encoder)
    base = tmp_path / 'dataset'
    (base / 'dataset').mkdir(parents=True)
    episodes = []
    with h5py.File(base / 'dataset/franka_panda.h5', 'w') as f:
        for index in range(2):
            seed, count = 10 + index, 12
            group = f.create_group(f'episode_{index:04d}')
            group.attrs['meta'] = json.dumps(dict(success=True, seed=seed))
            group['action'] = np.arange(count * 8).reshape(count, 8).astype('f4') / 100 + index
            group['observation.state'] = np.arange(count * 77).reshape(count, 77).astype('f4') / 100 + index
            group['timestamp'] = np.arange(count) / 30
            for camera, delta in (('scene', 0), ('wrist', 20)):
                values = np.arange(count, dtype='u1') + index * 100 + delta
                group['observation.images.' + camera] = np.broadcast_to(values[:, None, None, None], (count, 20, 24, 3))
            episodes.append(dict(seed=seed, frames=count))
    (base / 'audit.json').write_text(json.dumps(dict(episodes=episodes, total_frames=24)))
    return dict(dataset_root='dataset', feature_cache='spatial-cache', vision_model='fixture', cameras=['scene', 'wrist'],
                pool_grid=None, feature_shape=[2, 16, 16], cache_dtype='float16', cache_batch_size=4,
                expected_episodes=2, expected_frames=24, spatial_neck='spatial_softmax', history_frames=3, execute_steps=2)


def test_cache_is_fp16_mapped_and_batches_never_cross_episodes(tmp_path, monkeypatch):
    from policy import charger_data
    config = fixture(tmp_path, monkeypatch)
    metadata = build_spatial_cache(config, tmp_path, 'cpu', lambda row: None)
    assert metadata['total_frames'] == 24 and metadata['dtype'] == 'float16'
    root, loaded = load_spatial_cache(config, tmp_path)
    store = SpatialFeatureStore(root, loaded)
    assert all(isinstance(a, np.memmap) and a.dtype == np.float16 and not a.flags.writeable for a in store.arrays)
    assert store[torch.tensor([[0, 11], [12, 23]])].dtype == torch.float16
    assert store[torch.tensor([[0, 11], [12, 23]])][:, :, 0, 0, 0, 0].tolist() == [[0, 11], [100, 111]]
    monkeypatch.setattr(charger_data, 'ROOT', tmp_path)
    for method in ('ode', 'fm'):
        data = charger_data.ExpertBatches(config, method)
        batch = data.batch(torch.tensor([0, 11]), 'cpu')
        features = batch['obs']['features']
        assert features.dtype == torch.float32 and features.shape == (2, 3, 2, 2, 16, 16)
        assert features[0, :, 0, 0, 0, 0].tolist() == [0, 0, 0]
        assert features[1, :, 0, 0, 0, 0].tolist() == [100, 100, 100]
        assert torch.all(features[:, :, 1] - features[:, :, 0] == 20)
        # The first arm target is the current command for both upstream layouts.
        slot = 3 if method == 'ode' else 2
        assert torch.equal(batch['action'][:, slot, :7], data.commands[[0, 12], :7])
        indices = [torch.tensor([0, 11]), torch.tensor([10, 21, 1]), torch.tensor([2])]
        expected = [data.batch(rows, 'cpu') for rows in indices]
        rng = torch.get_rng_state().clone()
        actual = list(charger_data.training_batches(data, indices, 'cpu'))
        assert torch.equal(rng, torch.get_rng_state())
        assert len(actual) == len(expected)
        for before, after in zip(expected, actual):
            assert torch.equal(before['action'], after['action'])
            for name in before['obs']:
                assert torch.equal(before['obs'][name], after['obs'][name])
        sample = torch.tensor([[23, 0], [11, 12], [0, 0]])
        assert torch.equal(charger_data.spatial_host_batch(store, sample), store[sample])
        assert data.host_batch(indices[0])['obs']['features'].dtype == torch.float16


def test_cache_reuses_only_matching_complete_files_and_refuses_corruption(tmp_path, monkeypatch):
    config = fixture(tmp_path, monkeypatch)
    first = build_spatial_cache(config, tmp_path, 'cpu', lambda row: None)
    assert build_spatial_cache(config, tmp_path, 'cpu') == first
    changed = dict(config, cameras=['wrist', 'scene'])
    with pytest.raises(ValueError, match='incompatible'):
        build_spatial_cache(changed, tmp_path, 'cpu')
    array = np.load(tmp_path / 'spatial-cache' / first['episodes'][0]['feature_file'], mmap_mode='r+')
    array[0, 0, 0, 0, 0] = 99
    array.flush()
    del array
    with pytest.raises(ValueError, match='checksum'):
        SpatialFeatureStore(tmp_path / 'spatial-cache', first)


def test_cache_cannot_replace_existing_siglip_directory(tmp_path, monkeypatch):
    config = fixture(tmp_path, monkeypatch)
    old = tmp_path / 'dataset/cache-first-10'
    old.mkdir()
    (old / 'keep.txt').write_text('existing SigLIP data')
    with pytest.raises(ValueError, match='separate cache'):
        build_spatial_cache(dict(config, feature_cache='dataset/cache-first-10'), tmp_path, 'cpu')
    assert (old / 'keep.txt').read_text() == 'existing SigLIP data'
