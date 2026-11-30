"""Signed, memory-mapped full-grid feature caches (docs/09-policy §18b)."""
import hashlib
import json
from pathlib import Path
import shutil

import h5py
import numpy as np
import torch

from policy.umi_data import atomic_json


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def signature_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def signature(config, source, audit):
    return dict(source_sha256=file_sha256(source), source_size=source.stat().st_size,
                audit_sha256=file_sha256(audit), vision_model=config['vision_model'],
                cameras=config['cameras'], pool_grid=config['pool_grid'],
                feature_shape=config['feature_shape'], dtype=config['cache_dtype'],
                code_sha256={name: file_sha256(Path(__file__).with_name(name))
                             for name in ('umi_vision.py', 'images.py', 'charger_features.py')},
                matmul_precision='high', cache_batch_size=config['cache_batch_size'])


def check_file(root, row, shape, *, verify_hash=True):
    path = root / row['feature_file']
    data = np.load(path, mmap_mode='r', allow_pickle=False)
    if data.dtype != np.float16 or data.shape != (row['length'], *shape):
        raise ValueError(f'Feature shape/dtype mismatch: {path}')
    if verify_hash and file_sha256(path) != row['sha256']:
        raise ValueError(f'Feature checksum mismatch: {path}')
    return data


def load_spatial_cache(config, root):
    root = Path(root)
    cache_root = root / config['feature_cache']
    dataset = root / config['dataset_root']
    meta = json.loads((cache_root / 'cache.json').read_text())
    expected = signature(config, dataset / 'dataset/franka_panda.h5', dataset / 'audit.json')
    expected['encoder'] = meta['signature']['encoder']
    if meta.get('format') != 'charger-spatial-cache-v1' or meta['signature'] != expected:
        raise ValueError('Refusing an incompatible spatial feature cache')
    if meta['signature_sha256'] != signature_sha256(expected):
        raise ValueError('Spatial cache metadata signature is invalid')
    for key in ('encoder_sha256', 'input_size', 'image_mean', 'image_std', 'feature_shape'):
        if meta[key] != expected['encoder'][key]:
            raise ValueError(f'Spatial cache encoder metadata differs: {key}')
    if meta['cameras'] != config['cameras'] or meta['feature_shape'] != config['feature_shape']:
        raise ValueError('Spatial cache feature/camera contract differs')
    if not meta['frozen_hash_unchanged'] or meta['state_columns'] != list(range(9, 25)):
        raise ValueError('Frozen encoder/state contract is invalid')
    return cache_root, meta


def build_spatial_cache(config, root, device, progress=print):
    from policy.umi_vision import FrozenSpatialVision
    root = Path(root)
    dataset = root / config['dataset_root']
    source, audit_path = dataset / 'dataset/franka_panda.h5', dataset / 'audit.json'
    destination = (root / config['feature_cache']).resolve()
    # A new cache has its own leaf. It must never be the dataset or a legacy cache.
    if destination == dataset.resolve() or destination.name in ('cache', 'cache-first-10'):
        raise ValueError('Spatial features require a separate cache directory')
    if config.get('pool_grid', 4) is not None or config.get('cache_dtype') != 'float16':
        raise ValueError('The spatial cache contract is unpooled float16')
    destination.mkdir(parents=True, exist_ok=True)
    audit = json.loads(audit_path.read_text())
    if len(audit['episodes']) != config.get('expected_episodes', 60):
        raise ValueError('Unexpected number of audited expert episodes')
    if audit['total_frames'] != config.get('expected_frames', 60698):
        raise ValueError('Unexpected audited frame count')
    torch.set_float32_matmul_precision('high')
    expected = signature(config, source, audit_path)
    shape = (len(config['cameras']), *config['feature_shape'])
    vision = FrozenSpatialVision(config['vision_model'], pool_grid=None).to(device).eval()
    if list(vision.feature_shape) != config['feature_shape']:
        raise ValueError('Configured feature grid differs from the backbone')
    before = vision.fingerprint()
    assert not any(p.requires_grad for p in vision.parameters()) and not vision.training
    expected['encoder'] = dict(encoder_sha256=before, input_size=list(vision.input_size),
                               image_mean=list(vision.mean), image_std=list(vision.std),
                               feature_shape=list(vision.feature_shape))
    finished = destination / 'cache.json'
    if finished.exists():
        meta = json.loads(finished.read_text())
        if meta.get('format') != 'charger-spatial-cache-v1' or meta['signature'] != expected:
            raise ValueError('Refusing to overwrite an incompatible completed cache')
        for row in meta['episodes']:
            check_file(destination, row, shape)
        return meta
    plan = destination / 'signature.json'
    if plan.exists() and json.loads(plan.read_text()) != expected:
        raise ValueError('Refusing to overwrite an incompatible partial cache')
    if not plan.exists() and any(destination.iterdir()):
        raise ValueError('Refusing a non-empty directory without a spatial cache signature')
    atomic_json(plan, expected)
    required = audit['total_frames'] * int(np.prod(shape)) * 2
    present = sum(p.stat().st_size for p in destination.glob('episode_*-features.npy'))
    if shutil.disk_usage(destination).free < max(0, required - present) + 2 * 1024 ** 3:
        raise RuntimeError('Insufficient free disk space for the spatial cache')
    rows, total = [], 0
    with h5py.File(source, 'r') as hdf:
        for index, episode in enumerate(audit['episodes']):
            name = f'episode_{index:04d}'
            group = hdf[name]
            identity = json.loads(group.attrs['meta'])
            count = episode['frames']
            if not identity['success'] or identity['seed'] != episode['seed'] or len(group['action']) != count:
                raise ValueError(f'Audit/HDF5 episode mismatch: {name}')
            marker = destination / (name + '.json')
            if marker.exists():
                row = json.loads(marker.read_text())
                if row['signature'] != expected or row['encoder_sha256'] != before:
                    raise ValueError(f'Incompatible completed episode: {name}')
                check_file(destination, row, shape)
            else:
                path = destination / (name + '-features.npy')
                pending = path.with_suffix('.partial.npy')
                array = np.lib.format.open_memmap(pending, mode='w+', dtype=np.float16, shape=(count, *shape))
                for start in range(0, count, config['cache_batch_size']):
                    stop = min(count, start + config['cache_batch_size'])
                    for camera_index, camera in enumerate(config['cameras']):
                        # These are decoded recording pixels, never JPEG-encoded again.
                        frames = torch.from_numpy(group['observation.images.' + camera][start:stop]).to(device)
                        features = vision(frames).to(torch.float16)
                        if not torch.isfinite(features).all():
                            raise ValueError(f'Non-finite FP16 encoder features in {name}')
                        array[start:stop, camera_index] = features.cpu().numpy()
                array.flush()
                del array
                pending.replace(path)
                row = dict(name=name, seed=episode['seed'], length=count, feature_file=path.name,
                           sha256=file_sha256(path), signature=expected, encoder_sha256=before)
                atomic_json(marker, row)
            if (row['name'], row['seed'], row['length']) != (name, episode['seed'], count):
                raise ValueError('Episode metadata ordering changed')
            rows.append({k: v for k, v in row.items() if k != 'signature'})
            total += count
            progress(dict(stage='cache', episodes=len(rows), frames=total, total_frames=audit['total_frames']))
    if before != vision.fingerprint() or any(p.requires_grad for p in vision.parameters()):
        raise RuntimeError('Frozen encoder changed during cache generation')
    meta = dict(format='charger-spatial-cache-v1', signature=expected, episodes=rows,
                signature_sha256=signature_sha256(expected),
                total_frames=total, encoder_sha256=before, frozen_hash_unchanged=True,
                feature_shape=list(vision.feature_shape), dtype='float16', cameras=config['cameras'],
                input_size=list(vision.input_size), image_mean=list(vision.mean), image_std=list(vision.std),
                state_columns=list(range(9, 25)), validation_episodes=0)
    atomic_json(finished, meta)
    return meta


class SpatialFeatureStore:
    """Keep immutable FP16 mappings; allocate only the requested observation windows."""
    def __init__(self, root, metadata):
        shape = (len(metadata['cameras']), *metadata['feature_shape'])
        self.arrays = [check_file(root, row, shape) for row in metadata['episodes']]
        self.ends = np.cumsum([len(a) for a in self.arrays])
        self.starts = np.r_[0, self.ends[:-1]]
        self.shape = (int(self.ends[-1]), *shape)
        self.dtype = np.dtype('float16')

    def __getitem__(self, indices):
        indices = np.asarray(indices, dtype=np.int64)
        flat = indices.reshape(-1)
        if np.any(flat < 0) or np.any(flat >= self.shape[0]):
            raise IndexError('Feature index outside the audited dataset')
        episodes = np.searchsorted(self.ends, flat, side='right')
        values = np.empty((len(flat), *self.shape[1:]), dtype=np.float16)
        for episode in np.unique(episodes):
            mask = episodes == episode
            values[mask] = self.arrays[episode][flat[mask] - self.starts[episode]]
        return torch.from_numpy(values.reshape(*indices.shape, *self.shape[1:]))
