"""Frozen patch encoders with legacy pooling or complete spatial grids."""
import hashlib
import torch
from torch import nn
from torch.nn import functional as F
import timm
from policy.images import image_tensor

# The audited pooled implementation before full-grid support. Cache readers may
# accept this known equivalent implementation without rewriting historical data.
LEGACY_POOLING_CODE_SHA256 = '3e779b4cd66f045daad11dcf20777e2068d2c1186ad8fadadc6642a1ff8cd37f'


class FrozenSpatialVision(nn.Module):
    def __init__(self, model_name, pool_grid=4):
        super().__init__()
        if pool_grid is not None and (type(pool_grid) is not int or pool_grid < 1):
            raise ValueError('pool_grid must be a positive integer or None')
        self.pool_grid = pool_grid
        self.model_name = model_name
        self.body = timm.create_model(model_name, pretrained=True, num_classes=0)
        self.body.requires_grad_(False)
        self.body.eval()
        self.mean = tuple(self.body.pretrained_cfg['mean'])
        self.std = tuple(self.body.pretrained_cfg['std'])
        self.input_size = tuple(self.body.pretrained_cfg['input_size'][-2:])
        channels = int(self.body.num_features)
        if pool_grid is None:
            patch = self.body.patch_embed.patch_size
            height, width = (size // step for size, step in zip(self.input_size, patch))
            if height != width or any(size % step for size, step in zip(self.input_size, patch)):
                raise ValueError('Full spatial features require a square integral patch grid')
            self.feature_shape = (channels, height, width)
            self.feature_dim = channels * height * width
        else:
            self.feature_dim = channels * pool_grid ** 2
            self.feature_shape = (self.feature_dim,)
        self.eval()

    def train(self, mode=True):
        super().train(False)
        self.body.eval()
        return self

    def fingerprint(self):
        digest = hashlib.sha256()
        for name, value in sorted(self.body.state_dict().items()):
            digest.update(name.encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()

    @torch.no_grad()
    def forward(self, frames):
        prepared = image_tensor(frames, mean=self.mean, std=self.std,
                                size=self.input_size, device=next(self.body.parameters()).device)
        patches = self.body.forward_features(prepared)[:, self.body.num_prefix_tokens:]
        side = int(patches.shape[1] ** .5)
        assert side * side == patches.shape[1]
        grid = patches.transpose(1, 2).reshape(len(patches), -1, side, side)
        if self.pool_grid is None:
            if tuple(grid.shape[1:]) != self.feature_shape:
                raise ValueError(f'Backbone returned {tuple(grid.shape[1:])}; expected {self.feature_shape}')
            return grid
        return F.adaptive_avg_pool2d(grid, (self.pool_grid, self.pool_grid)).flatten(1)
