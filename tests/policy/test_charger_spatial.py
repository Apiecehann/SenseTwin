"""Full patch grids, continuous coordinates and legacy checkpoint compatibility."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from policy.charger_action_heads import FeatureProjection, make_projection
from policy.charger_spatial import SpatialCameraNeck, SpatialFeatureProjection, SpatialSoftmax
from policy.umi_data import compatible_signature
from policy.umi_vision import FrozenSpatialVision, LEGACY_POOLING_CODE_SHA256


class PatchBackbone(nn.Module):
    def __init__(self, channels=768, prefix=5):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))
        self.num_features, self.num_prefix_tokens = channels, prefix
        self.patch_embed = SimpleNamespace(patch_size=(16, 16))
        self.pretrained_cfg = dict(mean=(.485, .456, .406), std=(.229, .224, .225), input_size=(3, 256, 256))

    def forward_features(self, frames):
        patches = torch.arange(256, dtype=frames.dtype).reshape(1, 256, 1).expand(len(frames), -1, self.num_features)
        prefix = torch.full((len(frames), self.num_prefix_tokens, self.num_features), 1e5)
        return torch.cat((prefix, patches * self.scale), dim=1)


@pytest.mark.parametrize('channels', [384, 768])
def test_full_grid_strips_all_prefix_tokens_and_locks_encoder(monkeypatch, channels):
    import policy.umi_vision as module
    monkeypatch.setattr(module.timm, 'create_model', lambda *a, **kw: PatchBackbone(channels))
    model = FrozenSpatialVision('dinov3-fixture', pool_grid=None)
    before = model.fingerprint()
    model.train(True)
    x = torch.rand(2, 32, 32, 3, requires_grad=True)
    features = model(x)
    assert features.shape == (2, channels, 16, 16)
    assert torch.equal(features[0, 0], torch.arange(256).reshape(16, 16).float())
    assert not features.requires_grad and not model.training and not model.body.training
    assert not any(p.requires_grad for p in model.parameters())
    assert model.fingerprint() == before


def test_legacy_pooling_and_projection_keep_shapes_weights_and_values(monkeypatch):
    import policy.umi_vision as module
    monkeypatch.setattr(module.timm, 'create_model', lambda *a, **kw: PatchBackbone())
    model = FrozenSpatialVision('fixture')
    grid = torch.arange(256).reshape(1, 1, 16, 16).float().expand(2, 768, -1, -1)
    assert torch.equal(model(torch.zeros(2, 32, 32, 3)), F.adaptive_avg_pool2d(grid, (4, 4)).flatten(1))
    original = FeatureProjection(128)
    replacement = make_projection(dict(projection_dim=128, cameras=['scene', 'wrist']))
    replacement.load_state_dict(original.state_dict(), strict=True)
    obs = dict(features=torch.randn(2, 2, 12288), agent_pos=torch.randn(2, 16))
    assert torch.equal(original(obs), replacement(obs))
    assert replacement.output_shape() == (272,)


def test_spatial_expectations_are_xy_ordered_normalized_and_monotone():
    module = SpatialSoftmax(16, 16, temperature=.1)
    logits = torch.zeros(3, 1, 16, 16)
    for row, (y, x) in enumerate(((5, 4), (5, 9), (11, 9))):
        logits[row, 0, y, x] = 100
    coordinates = module(logits)
    expected = torch.tensor([[-1+2*4/15, -1+2*5/15], [-1+2*9/15, -1+2*5/15], [-1+2*9/15, -1+2*11/15]])
    assert torch.allclose(coordinates, expected, atol=1e-6)
    assert coordinates[1, 0] > coordinates[0, 0] and coordinates[2, 1] > coordinates[1, 1]
    assert torch.allclose(module(torch.zeros_like(logits)), torch.zeros(3, 2), atol=1e-6)


def test_trainable_neck_tracks_translated_peak_and_has_no_batchnorm():
    neck = SpatialCameraNeck((2, 16, 16), width=4, hidden=8, keypoints=2, groups=8)
    with torch.no_grad():
        neck.local[0].weight.zero_(); neck.local[0].bias.zero_()
        neck.local[0].weight[:, 0, 1, 1] = 1
        neck.local[3].weight.fill_(1/8); neck.local[3].bias.zero_()
    maps = torch.zeros(3, 2, 16, 16)
    for row, (y, x) in enumerate(((5, 4), (5, 9), (11, 9))):
        maps[row, 0, y, x] = 10
    output = neck(maps).reshape(3, 2, 2)
    assert torch.all(output[1, :, 0] > output[0, :, 0])
    assert torch.all(output[2, :, 1] > output[1, :, 1])
    assert not any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in neck.modules())
    config = dict(feature_shape=[2, 16, 16], projection_dim=128, cameras=['scene', 'wrist'])
    projection = SpatialFeatureProjection(config)
    x = torch.randn(3, 2, 2, 16, 16, requires_grad=True)
    result = projection(dict(features=x, agent_pos=torch.zeros(3, 16)))
    assert result.shape == (3, 272)
    result.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_known_legacy_cache_signature_remains_compatible_only_for_unchanged_inputs():
    expected = dict(vision_model='siglip', cameras=['scene'], image_code_sha256={'umi_vision.py': 'current', 'images.py': 'same'})
    saved = dict(expected, image_code_sha256=dict(expected['image_code_sha256'], **{'umi_vision.py': LEGACY_POOLING_CODE_SHA256}))
    assert compatible_signature(saved, expected)
    assert saved['image_code_sha256']['umi_vision.py'] == LEGACY_POOLING_CODE_SHA256
    assert not compatible_signature(dict(saved, cameras=['wrist']), expected)
    assert not compatible_signature(dict(saved, image_code_sha256={'umi_vision.py': 'unknown'}), expected)
