"""The small things every diffusion case states the same way: a configuration, a normaliser, a policy, a block.

`tests/policy/test_diffusion.py`, `test_diffusion_model.py` and `test_diffusion_runtime.py` each build their own
model, so the few helpers all of them hand the same arguments to live here rather than being restated — the small
configuration a test measures against, the normaliser that states a range, an untrained policy, and the pooled
encoder block the two camera cases register under ``probe``.
"""

from __future__ import annotations

import torch

from torch import nn

from policy import DenoiserCfg, DiffusionConfig, DiffusionPolicy, Normalizer
from policy.encoders import EncoderBlock, EncoderCfg, EncoderOutput


def _config(**overrides) -> DiffusionConfig:
    """Returns a small configuration: two levels, four network steps, eight sampling steps."""
    fields = {
        "observation_dim": 5,
        "action_dim": 3,
        "chunk_size": 8,
        "denoiser": DenoiserCfg(width=16, depth=2, n_groups=8),
        "embed_dim": 8,
        "diffusion_steps": 8,
        "inference_steps": 8,
        "sample_seed": 1,
    }
    fields.update(overrides)
    return DiffusionConfig(**fields)


def _normalizer(observation_dim: int = 5, action_dim: int = 3, *, spread: float = 1.5) -> Normalizer:
    """Returns a normaliser that states a range, which is what a sampler needs."""
    return Normalizer(
        torch.zeros(observation_dim),
        torch.ones(observation_dim),
        torch.zeros(action_dim),
        torch.ones(action_dim),
        -spread * torch.ones(action_dim),
        spread * torch.ones(action_dim),
    )


def _policy(
    config: DiffusionConfig | None = None, *, normalizer: Normalizer | None = None, seed: int = 0, **kwargs
) -> DiffusionPolicy:
    """Returns an untrained policy with a normaliser that states a range, unless one is handed in."""
    torch.manual_seed(seed)
    return DiffusionPolicy(
        config or _config(), normalizer if normalizer is not None else _normalizer(), groups=("policy",), **kwargs
    )


class _Pooled(EncoderBlock):
    """A block in the case's own test file: one token per option, so a model with cameras is built without a backbone."""

    def __init__(self, config: EncoderCfg, hidden_dim: int) -> None:
        super().__init__()
        self.channels = int(config.in_chans)
        self.output_dim = int(hidden_dim)
        self.mean = (0.5,) * self.channels
        self.std = (0.5,) * self.channels
        self.input_size = None
        self.project = nn.Linear(self.channels, self.output_dim)
        self.tokens = int(config.option_map().get("tokens", 2))

    def forward(self, values: torch.Tensor) -> EncoderOutput:
        """Returns ``tokens`` copies of the mean pixel, projected."""
        pooled = self.project(values.mean(dim=(2, 3))).unsqueeze(1).repeat(1, self.tokens, 1)
        return EncoderOutput(pooled, None)
