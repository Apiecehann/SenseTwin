"""Episode-safe cached visual features and train-only action windows (section 17)."""
import json
import hashlib
from pathlib import Path
import h5py
import numpy as np
import torch
from policy.umi_dp import range_parameters


def atomic_json(path, value):
    path = Path(path)
    pending = path.with_suffix(path.suffix + '.tmp')
    pending.write_text(json.dumps(value, indent=2))
    pending.replace(path)


def policy_columns(manifest):
    blocks = [b for b in manifest['state']['blocks'] if b['name'].startswith('policy.')]
    assert blocks, 'Dataset publishes no policy state channels'
    return [b['offset'] + j for b in blocks for j in range(b['width'])]


def compatible_signature(saved, expected):
    """Accept only the audited equivalent legacy pooling implementation."""
    from policy.umi_vision import LEGACY_POOLING_CODE_SHA256
    saved = dict(saved)
    hashes = dict(saved.get('image_code_sha256', {}))
    if hashes.get('umi_vision.py') == LEGACY_POOLING_CODE_SHA256:
        hashes['umi_vision.py'] = expected.get('image_code_sha256', {}).get('umi_vision.py')
        saved['image_code_sha256'] = hashes
    return saved == expected


def cache_dataset(source, destination, config, device, progress):
    from policy.umi_vision import FrozenSpatialVision
    from policy.umi_images import augmentation_options, augment_frames
    augmentation, variants = augmentation_options(config)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    signature = {'source': str(Path(source).resolve()), 'size': Path(source).stat().st_size,
                 'mtime_ns': Path(source).stat().st_mtime_ns, 'vision_model': config['vision_model'],
                 'cameras': config['cameras']}
    if augmentation or config.get('image_transport'):
        signature.update(feature_augmentation=augmentation, feature_variants=variants,
                         image_transport=config.get('image_transport'), cache_format='umi-aug-v1')
        signature['image_code_sha256'] = {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ('umi_images.py', 'umi_vision.py', 'images.py')}
    finished = destination / 'cache.json'
    if finished.exists():
        cached = json.loads(finished.read_text())
        assert compatible_signature(cached['signature'], signature), 'Refusing incompatible feature cache'
        return cached
    vision = FrozenSpatialVision(config['vision_model']).to(device).eval()
    assert not any(p.requires_grad for p in vision.body.parameters())
    before = vision.fingerprint()
    episodes = []
    with h5py.File(source, 'r') as dataset:
        manifest = json.loads(dataset.attrs['manifest'])
        columns = policy_columns(manifest)
        names = sorted(k for k in dataset if k.startswith('episode_'))
        assert len(names) == config['expected_episodes'], (len(names), config['expected_episodes'])
        for index, name in enumerate(names):
            group = dataset[name]
            metadata = json.loads(group.attrs['meta'])
            assert metadata['success'], f'{name} is not a successful expert episode'
            length = len(group['action'])
            times = group['timestamp'][:]
            assert length >= config['horizon'] and np.all(np.diff(times) > 0)
            features_path = destination / (name + '-features.npy')
            episode_path = destination / (name + '-vectors.npz')
            marker = destination / (name + '.json')
            if not marker.exists():
                shape = (length, len(config['cameras']), vision.feature_dim)
                if variants > 1:
                    shape = (length, variants, len(config['cameras']), vision.feature_dim)
                feature_array = np.lib.format.open_memmap(
                    features_path, mode='w+', dtype=np.float32, shape=shape)
                for start in range(0, length, config['cache_batch_size']):
                    stop = min(length, start + config['cache_batch_size'])
                    for camera_index, camera in enumerate(config['cameras']):
                        frames = torch.from_numpy(group['observation.images.' + camera][start:stop]).to(device)
                        for variant in range(variants):
                            images = augment_frames(frames, augmentation, episode=index, variant=variant,
                                                    camera=camera_index, input_size=vision.input_size)
                            features = vision(images).cpu().numpy()
                            if variants == 1:
                                feature_array[start:stop, camera_index] = features
                            else:
                                feature_array[start:stop, variant, camera_index] = features
                feature_array.flush()
                del feature_array
                np.savez(episode_path, state=group['observation.state'][:, columns],
                         action=group['action'][:], timestamp=times)
                atomic_json(marker, {'length': length, 'encoder_sha256': before, 'signature': signature})
            marker_data = json.loads(marker.read_text())
            assert marker_data['encoder_sha256'] == before and marker_data['length'] == length
            if augmentation or config.get('image_transport'):
                assert compatible_signature(marker_data.get('signature', {}), signature), 'Refusing incompatible partial feature cache'
            episodes.append({'name': name, 'length': length, 'seed': metadata['seed'],
                             'feature_path': str(features_path), 'vectors_path': str(episode_path)})
            progress(stage='cache', cached_episodes=index + 1, target=len(names))
    after = vision.fingerprint()
    assert before == after, 'Frozen encoder changed during feature extraction'
    meta = {'signature': signature, 'encoder_sha256': before, 'frozen_hash_unchanged': True,
            'feature_dim': vision.feature_dim, 'feature_variants': variants, 'state_columns': columns,
            'image_mean': vision.mean, 'image_std': vision.std, 'input_size': vision.input_size,
            'episodes': episodes, 'validation_episodes': 0}
    atomic_json(finished, meta)
    del vision
    torch.cuda.empty_cache()
    return meta


class ExpertWindows(torch.utils.data.Dataset):
    def __init__(self, metadata, history_frames, horizon):
        self.history_frames, self.horizon = history_frames, horizon
        self.feature_variants = int(metadata.get('feature_variants', 1))
        self.features = [np.load(row['feature_path'], mmap_mode='r') for row in metadata['episodes']]
        self.vectors = [dict(np.load(row['vectors_path'])) for row in metadata['episodes']]
        self.counts = np.array([len(v['action']) - horizon + 1 for v in self.vectors])
        self.ends = self.counts.cumsum()
        states = torch.from_numpy(np.concatenate([v['state'] for v in self.vectors]))
        actions = torch.from_numpy(np.concatenate([v['action'] for v in self.vectors]))
        state_scale, state_offset = range_parameters(states)
        action_scale, action_offset = range_parameters(actions)
        self.normalizer = dict(state_scale=state_scale, state_offset=state_offset,
                               action_scale=action_scale, action_offset=action_offset)
        self.state_dim, self.action_dim = states.shape[-1], actions.shape[-1]
        self.frames = len(states)

    def __len__(self):
        return int(self.ends[-1])

    def __getitem__(self, index):
        variant = int(torch.randint(self.feature_variants, ()).item()) if self.feature_variants > 1 else 0
        return self.sample(index, variant=variant)

    def sample(self, index, *, variant=0):
        if not 0 <= variant < self.feature_variants:
            raise IndexError('Feature variant is outside the cached set')
        episode = int(np.searchsorted(self.ends, index, side='right'))
        t = index - (int(self.ends[episode-1]) if episode else 0)
        history = np.maximum(0, np.arange(t-self.history_frames+1, t+1))
        features = self.features[episode][history] if self.feature_variants == 1 else self.features[episode][history, variant]
        return {'features': torch.from_numpy(features.copy()),
                'states': torch.from_numpy(self.vectors[episode]['state'][history].copy()),
                'actions': torch.from_numpy(self.vectors[episode]['action'][t:t+self.horizon].copy())}
