"""Geometric camera readout over a full frozen patch grid (docs/09-policy §18b)."""
import math

import torch
from torch import nn


class SpatialSoftmax(nn.Module):
    def __init__(self, height, width, temperature=0.1, *, learn_temperature=False):
        super().__init__()
        if height < 2 or width < 2 or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError('SpatialSoftmax needs positive temperature and a non-degenerate grid')
        y, x = torch.meshgrid(torch.linspace(-1, 1, height), torch.linspace(-1, 1, width), indexing='ij')
        self.register_buffer('coordinates', torch.stack((x.flatten(), y.flatten()), dim=-1))
        self.height, self.width, self.temperature = height, width, float(temperature)

        if learn_temperature:
            self.log_temperature = nn.Parameter(torch.tensor(math.log(temperature)))
        else:
            self.register_parameter('log_temperature', None)

    def forward(self, logits):
        if logits.ndim != 4 or tuple(logits.shape[-2:]) != (self.height, self.width):
            raise ValueError('SpatialSoftmax input does not match its coordinate grid')
        temperature = self.temperature if self.log_temperature is None else (
            self.log_temperature.clamp(math.log(.02), 0.).exp())
        probability = (logits.flatten(2) / temperature).softmax(dim=-1)
        return (probability @ self.coordinates.to(probability.dtype)).flatten(1)


class SpatialCameraNeck(nn.Module):
    def __init__(self, feature_shape, width, hidden=32, keypoints=64, groups=8, temperature=0.1):
        super().__init__()
        channels, height, image_width = feature_shape
        if min(channels, hidden, keypoints, width, groups) < 1 or hidden % groups:
            raise ValueError('Positive dimensions and a GroupNorm group divisor are required')
        self.local = nn.Sequential(nn.Conv2d(channels, hidden, 3, padding=1),
                                   nn.GroupNorm(groups, hidden), nn.SiLU(), nn.Conv2d(hidden, keypoints, 1))
        self.spatial = SpatialSoftmax(height, image_width, temperature)
        self.project = nn.Identity() if 2 * keypoints == width else nn.Linear(2 * keypoints, width)

    def forward(self, features):
        return self.project(self.spatial(self.local(features)))


class HybridCameraNeck(nn.Module):
    def __init__(self, feature_shape, width, hidden=128, keypoints=32, appearance_dim=192,
                 groups=8, temperature=.1):
        super().__init__()
        channels, height, image_width = feature_shape
        if width != 2 * keypoints + appearance_dim:
            raise ValueError("Projection width must equal coordinates plus appearance")
        self.local = nn.Sequential(nn.Conv2d(channels, hidden, 3, padding=1),
                                   nn.GroupNorm(groups, hidden), nn.SiLU())
        self.keypoints = nn.Sequential(nn.Conv2d(hidden, keypoints, 1),
                                       SpatialSoftmax(height, image_width, temperature, learn_temperature=True))
        self.appearance = nn.Sequential(nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
                                        nn.Linear(hidden * 16, appearance_dim),
                                        nn.LayerNorm(appearance_dim), nn.SiLU())

    def forward(self, features):
        local = self.local(features)
        return torch.cat((self.keypoints(local), self.appearance(local)), dim=-1)


class LiteHybridCameraNeck(nn.Module):
    def __init__(self, feature_shape, width, temperature=.1):
        super().__init__()
        channels, height, image_width = feature_shape
        if width != 192:
            raise ValueError('Lite hybrid readout produces 128 coordinates and 64 appearance values')
        self.local = nn.Sequential(nn.Conv2d(channels,64,3,padding=1),nn.GroupNorm(8,64),nn.SiLU())
        self.keypoints = nn.Sequential(nn.Conv2d(64,64,1),SpatialSoftmax(height,image_width,temperature,learn_temperature=True))
        self.appearance = nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(64,64),nn.LayerNorm(64),nn.SiLU())

    def forward(self, features):
        local = self.local(features)
        return torch.cat((self.keypoints(local),self.appearance(local)),dim=-1)


class SpatialFeatureProjection(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.width = config['projection_dim']
        self.feature_shape = tuple(config['feature_shape'])
        self.camera_count = len(config['cameras'])
        self.state_dim = config.get('state_dim', 16)
        name = config.get('spatial_neck', 'spatial_softmax')
        neck = {'spatial_softmax': SpatialCameraNeck, 'hybrid_spatial': HybridCameraNeck, 'lite_hybrid_spatial': LiteHybridCameraNeck}[name]
        options = config.get(name, {})
        self.visual = nn.ModuleList(neck(self.feature_shape, self.width, **options)
                                    for _ in config['cameras'])

    def output_shape(self):
        return (self.camera_count * self.width + self.state_dim,)

    def forward(self, obs):
        features = obs['features']
        if tuple(features.shape[1:]) != (self.camera_count, *self.feature_shape):
            raise ValueError('Camera feature map shape/order does not match the configured neck')
        projected = [layer(features[:, index]) for index, layer in enumerate(self.visual)]
        return torch.cat([*projected, obs['agent_pos']], dim=-1)
