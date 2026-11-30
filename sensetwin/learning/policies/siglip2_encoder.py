"""Frozen pretrained SigLIP 2 with a trainable spatial adapter (policy section 15)."""
import torch
from torch import nn
from torch.nn import functional as F
from sensetwin.learning.policies.encoders_blocks import TimmEncoder
from sensetwin.learning.policies.encoders_contract import EncoderOutput


class FrozenSiglip2(TimmEncoder):
    def __init__(self, config, hidden_dim):
        if 'siglip' not in config.model or 'v2_webli' not in config.model:
            raise ValueError('this encoder requires a SigLIP 2 v2_webli model')
        super().__init__(config, hidden_dim)
        self.project = nn.Linear(int(self.body.num_features) * 16, hidden_dim)
        self.freeze()

    def freeze(self):
        self.body.requires_grad_(False)
        self.body.eval()

    def train(self, mode=True):
        super().train(mode)
        self.body.eval()
        return self

    def forward(self, values):
        with torch.no_grad():
            patches = self.body.forward_features(values)[:, self.prefix_tokens:]
            size = int(patches.shape[1] ** .5)
            if size * size != patches.shape[1]:
                raise ValueError('SigLIP 2 patch tokens must form a square grid')
            grid = patches.transpose(1, 2).reshape(len(values), -1, size, size)
            spatial = F.adaptive_avg_pool2d(grid, (4, 4)).flatten(1)
        return EncoderOutput(self.project(spatial)[:, None], None)
