"""Image transport and temporal augmentation contracts for frozen-head training."""
import io
import json
from types import SimpleNamespace
import h5py
import numpy as np
import pytest
import torch
from PIL import Image
from policy.umi_images import augment_frames, recording_compatible_frames
from policy.umi_data import ExpertWindows, cache_dataset


def test_runtime_pixels_match_actual_recording_codec():
    from recording.recorder_frames import FramesMixin
    pixels = np.random.default_rng(9).integers(0, 256, (2, 3, 19, 23, 3), dtype=np.uint8)
    recorder = SimpleNamespace(quality=90, _rr=SimpleNamespace(EncodedImage=lambda **kw: kw['contents']))
    decoded = []
    for frame in pixels.reshape(-1, 19, 23, 3):
        data = FramesMixin._encoded_jpeg(recorder, frame)
        with Image.open(io.BytesIO(data)) as image:
            decoded.append(np.array(image))
    expected = torch.from_numpy(np.stack(decoded).reshape(pixels.shape))
    transport = dict(encoding='jpeg', quality=90, subsampling=0)
    assert torch.equal(recording_compatible_frames(torch.from_numpy(pixels), transport), expected)
    assert torch.equal(recording_compatible_frames(torch.from_numpy(pixels).float()/255, transport), expected)
    raw = torch.from_numpy(pixels)
    assert recording_compatible_frames(raw) is raw


def test_augmentation_is_temporally_consistent_and_batch_independent():
    frame = torch.arange(24*32*3).remainder(256).to(torch.uint8).reshape(1,24,32,3)
    frames = frame.repeat(3,1,1,1)
    options = dict(seed=42, crop_ratio=.95, brightness=.3, contrast=.4, saturation=.5, hue=.08)
    kwargs = dict(episode=2, variant=1, camera=0, input_size=(16,16))
    result = augment_frames(frames, options, **kwargs)
    assert torch.equal(result[0], result[1]) and torch.equal(result[1], result[2])
    assert torch.allclose(result[:1], augment_frames(frames[:1], options, **kwargs), atol=1e-6)
    assert result.shape == (3,16,16,3) and torch.isfinite(result).all()
    assert 0 <= result.min() <= result.max() <= 1
    assert augment_frames(frames, options, **dict(kwargs, variant=0)) is frames
    assert not torch.allclose(result, augment_frames(frames, options, **dict(kwargs, variant=2)))


def test_one_cached_variant_per_history_keeps_labels_and_camera_order(tmp_path):
    features = np.empty((8,4,2,1), dtype=np.float32)
    for variant in range(4):
        for camera in range(2):
            features[:,variant,camera,0] = np.arange(8) + 100*variant + 10*camera
    fp, vp = tmp_path/'features.npy', tmp_path/'vectors.npz'
    np.save(fp, features)
    np.savez(vp, state=np.arange(8,dtype=np.float32)[:,None], action=np.arange(8,dtype=np.float32)[:,None])
    ds = ExpertWindows(dict(feature_variants=4, episodes=[dict(feature_path=str(fp), vectors_path=str(vp))]),3,4)
    seen = set()
    torch.manual_seed(12)
    for _ in range(40):
        row = ds[2]
        residual = row['features'][:,0,0]-row['states'][:,0]
        assert residual.unique().numel() == 1
        seen.add(int(residual[0]/100))
        assert torch.equal(row['features'][:,1,0]-row['features'][:,0,0], torch.full((3,),10.))
        assert row['states'][:,0].tolist() == [0.,1.,2.]
        assert row['actions'][:,0].tolist() == [2.,3.,4.,5.]
    assert seen == {0,1,2,3}
    assert ds.sample(0,variant=0)['features'][:,0,0].tolist() == [0.,0.,0.]
    with pytest.raises(IndexError):
        ds.sample(0,variant=4)


def test_completed_and_partial_caches_reject_changed_augmentation(tmp_path, monkeypatch):
    import policy.umi_vision as vision_module
    class Vision(torch.nn.Module):
        def __init__(self, name):
            super().__init__()
            self.body = torch.nn.Linear(1,1).requires_grad_(False)
            self.feature_dim, self.input_size = 3, (4,4)
            self.mean, self.std = (0.,)*3, (1.,)*3
        def fingerprint(self):
            return 'frozen-fixture'
        def forward(self, frames):
            values = frames.float()/255 if frames.dtype == torch.uint8 else frames
            return values.mean((1,2))
    monkeypatch.setattr(vision_module, 'FrozenSpatialVision', Vision)
    source = tmp_path/'data.h5'
    with h5py.File(source,'w') as f:
        f.attrs['manifest'] = json.dumps({'state': {'blocks': [dict(name='policy.state',offset=0,width=2)]}})
        g=f.create_group('episode_0000');g.attrs['meta']=json.dumps(dict(success=True,seed=7))
        g['action']=np.zeros((20,8),np.float32);g['observation.state']=np.zeros((20,2),np.float32)
        g['timestamp']=np.arange(20,dtype=np.float64)/30
        g['observation.images.scene']=np.full((20,4,4,3),127,np.uint8)
    cfg=dict(vision_model='fixture',cameras=['scene'],expected_episodes=1,horizon=16,cache_batch_size=4,
             feature_augmentation=dict(variants=2,crop_ratio=1.,seed=42))
    destination=tmp_path/'cache'
    meta=cache_dataset(source,destination,cfg,'cpu',lambda **kw:None)
    assert meta['feature_variants']==2 and meta['frozen_hash_unchanged']
    a=np.load(meta['episodes'][0]['feature_path'])
    assert a.shape==(20,2,1,3) and np.allclose(a[:,0],a[:,1])
    changed=dict(cfg,feature_augmentation=dict(cfg['feature_augmentation'],crop_ratio=.9))
    with pytest.raises(AssertionError,match='incompatible feature cache'):
        cache_dataset(source,destination,changed,'cpu',lambda **kw:None)
    (destination/'cache.json').unlink()
    with pytest.raises(AssertionError,match='incompatible partial feature cache'):
        cache_dataset(source,destination,changed,'cpu',lambda **kw:None)

