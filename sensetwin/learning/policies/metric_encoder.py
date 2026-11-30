"""Small spatial encoder for metric sensor values and explicit validity masks."""
from __future__ import annotations

import torch
from torch import nn

from sensetwin.learning.policies.encoders_contract import EncoderBlock, EncoderOutput


class MetricEncoder(EncoderBlock):
    def __init__(self, config, hidden_dim):
        super().__init__()
        if config.pretrained:
            raise ValueError("MetricEncoder has no pretrained weights")
        self.channels = int(config.in_chans)
        self.output_dim = int(hidden_dim)
        options = config.option_map()
        self.mean = tuple(float(x) for x in options.get("mean", [0] * self.channels))
        self.std = tuple(float(x) for x in options.get("std", [1] * self.channels))
        if len(self.mean) != self.channels or len(self.std) != self.channels or any(x <= 0 for x in self.std):
            raise ValueError("metric normalization needs one mean and positive std per channel")
        if not torch.isfinite(torch.tensor((*self.mean, *self.std))).all():
            raise ValueError("metric normalization statistics must be finite")
        self.input_size = None
        self.body = nn.Sequential(
            nn.Conv2d(self.channels, 32, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(32, self.output_dim, 3, stride=2, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)))

    def prepare(self, frames, *, device=None):
        if frames.dtype == torch.uint8 or not torch.isfinite(frames).all():
            raise ValueError("metric sensor input must be finite floating-point values")
        return super().prepare(frames, device=device)

    def forward(self, values):
        feature = self.body(values)
        height, width = feature.shape[-2:]
        from sensetwin.learning.policies.encoders_blocks import _position_embedding
        positions = _position_embedding(feature)
        return EncoderOutput(feature.flatten(2).transpose(1, 2),
                             positions.flatten(2).transpose(1, 2), (height, width))
