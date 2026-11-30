"""The helpers every encoder case is built from: the model name timm is measured with, and a block of the test's own.

The four test files beside this one split the tier by subject, and the few things they all state the same way live here
rather than being restated — the timm model name a case builds, synthetic frames in the renderer's layout, a block that
emits a known number of tokens without a real backbone, and the smallest ACT configuration the architecture allows.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402
from policy.act import ACTConfig  # noqa: E402
from policy.encoders import EncoderBlock, EncoderCfg, EncoderOutput  # noqa: E402

_VIT = "vit_tiny_patch16_224"
"""A timm transformer: a 16-pixel patch grid, 192 features, one prefix token, and ``0.5`` input statistics."""


def _frames(batch: int = 2, height: int = 32, width: int = 40, *, dtype: torch.dtype = torch.uint8) -> torch.Tensor:
    """Returns frames in the renderer's own layout, ``(batch, height, width, 3)``.

    A counting ramp for bytes and a seeded uniform for floats, so a test that reads a pixel knows which one it is.
    """
    if dtype == torch.uint8:
        values = torch.arange(batch * height * width * 3, dtype=torch.float32).reshape(batch, height, width, 3)
        return (values % 256).to(torch.uint8)
    return torch.rand(batch, height, width, 3, dtype=dtype)


class _Pooled(EncoderBlock):
    """A block in the test's own file: one token per option, so a model can be built without a real backbone.

    ``options={"tokens": N}`` decides how many tokens it emits, which is the one thing the ACT-level tests need to be
    able to vary: a memory with two cameras of *different* cell counts is the case the attention split used to assume
    away.
    """

    def __init__(self, config: EncoderCfg, hidden_dim: int) -> None:
        super().__init__()
        self.channels = int(config.in_chans)
        self.output_dim = int(hidden_dim)
        self.mean = (0.5,) * self.channels
        self.std = (0.5,) * self.channels
        self.input_size = None
        self.project = nn.Linear(self.channels, self.output_dim)
        self.tokens = int(config.option_map().get("tokens", 2))
        self.lenient = bool(config.option_map().get("lenient", False))

    def forward(self, values: torch.Tensor) -> EncoderOutput:
        """Returns ``tokens`` copies of the mean pixel, projected."""
        pooled = self.project(values.mean(dim=(2, 3))).unsqueeze(1).repeat(1, self.tokens, 1)
        return EncoderOutput(pooled, None)


def _tiny_config(**overrides) -> ACTConfig:
    """Returns a small ACT configuration; the widths are the smallest the architecture allows."""
    fields = {
        "observation_dim": 4,
        "action_dim": 2,
        "chunk_size": 4,
        "hidden_dim": 8,
        "nheads": 2,
        "dim_feedforward": 16,
        "encoder_layers": 1,
        "decoder_layers": 1,
        "latent_dim": 2,
        "dropout": 0.0,
    }
    fields.update(overrides)
    return ACTConfig(**fields)
