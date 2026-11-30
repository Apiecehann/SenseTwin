"""Frozen-body mode and optimizer invariance without downloading a checkpoint."""
import torch
from torch import nn
from policy.siglip2_encoder import FrozenSiglip2


class Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 8)
    def forward_features(self, values):
        return self.linear(values.mean((2, 3)))[:, None].expand(-1, 196, -1)


def test_optimizer_cannot_change_frozen_body():
    encoder = FrozenSiglip2.__new__(FrozenSiglip2)
    nn.Module.__init__(encoder)
    encoder.body = Body()
    encoder.prefix_tokens = 0
    encoder.project = nn.Linear(128, 4)
    encoder.freeze()
    before = {k: v.clone() for k, v in encoder.body.state_dict().items()}
    project_before = encoder.project.weight.detach().clone()
    encoder.train()
    assert not encoder.body.training
    optimizer = torch.optim.AdamW([p for p in encoder.parameters() if p.requires_grad], lr=.01)
    output = encoder(torch.randn(2, 3, 224, 224)).features
    output.square().mean().backward()
    assert all(p.grad is None for p in encoder.body.parameters())
    optimizer.step()
    assert all(torch.equal(v, before[k]) for k, v in encoder.body.state_dict().items())
    assert not torch.equal(encoder.project.weight, project_before)
