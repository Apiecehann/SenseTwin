"""Sensor input must change the model, survive saving, and keep metric units."""
import numpy as np
import pytest
import torch

from policy.act_config import ACTConfig
from policy.act_policy import ACTPolicy
from policy.checkpoint import save_checkpoint, load_policy
from policy.encoders import EncoderCfg
from policy.metric_encoder import MetricEncoder
from policy.normalize import Normalizer


def config():
    return EncoderCfg(source="scene", group="pointcloud",
                      name="policy.metric_encoder:MetricEncoder", in_chans=4)


def test_preparation_does_not_scale_metres_like_rgb():
    encoder = MetricEncoder(config(), 32)
    values = torch.full((2, 8, 8, 4), 2.0)
    values[..., -1] = 1
    prepared = encoder.prepare(values)
    assert prepared.shape == (2, 4, 8, 8)
    assert torch.all(prepared[:, 0] == 2)
    result = encoder(prepared)
    assert result.features.shape == result.pos.shape == (2, 16, 32)


def test_act_uses_metric_input_and_restores_it_exactly(tmp_path):
    torch.manual_seed(42)
    cfg = ACTConfig(observation_dim=3, action_dim=2, chunk_size=2, hidden_dim=32,
                    nheads=4, dim_feedforward=64, encoder_layers=1, decoder_layers=1,
                    latent_dim=8, dropout=0, encoders=(config(),))
    normalizer = Normalizer.from_arrays(np.array([[0, 0, 0], [1, 1, 1]], np.float32),
                                        np.array([[0, 0], [1, 1]], np.float32))
    model = ACTPolicy(cfg, normalizer)
    observation = {"policy": torch.zeros(2, 3)}
    values = torch.ones(2, 1, 8, 8, 4)
    first = model.act(observation, sensed={"pointcloud": values})
    changed = values.clone()
    changed[..., 0] = 5
    second = model.act(observation, sensed={"pointcloud": changed})
    assert torch.max(torch.abs(first - second)) > 1e-6
    path = save_checkpoint(tmp_path / "model.pt", model)
    restored = load_policy(path)
    torch.testing.assert_close(restored.act(observation, sensed={"pointcloud": values}), first, rtol=0, atol=0)
    with pytest.raises(ValueError, match="none was handed"):
        restored.act(observation)
