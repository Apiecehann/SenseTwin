"""The tiny ACT the four files beside this one are built from: its configuration, its statistics and a seeded chunk.

The smallest configuration the architecture allows, per-channel statistics that are not the identity, one
seeded observation and one seeded chunk live here rather than being restated, because a case that changed one
would otherwise change the meaning of every file that reads it.
"""

from __future__ import annotations

from typing import Any, Sequence

import pytest

torch = pytest.importorskip("torch")

from policy.act import ACTConfig, ACTPolicy  # noqa: E402
from policy.normalize import Normalizer  # noqa: E402


_BATCH = 2
"""Environments per batch the tests use [-]; the shape tested is the one every other axis is read against."""


# ---------------------------------------------------------------------------- helpers


def _config(**overrides: Any) -> ACTConfig:
    """Returns a tiny ``ACTConfig``: an eight-wide model with one encoder layer and two decoder layers.

    The widths are the smallest the architecture allows - ``hidden_dim`` has to divide by ``nheads`` and by four - so a
    test costs milliseconds, and the two decoder layers are what lets the untrained first layer be compared against a
    trained second one.
    """
    fields: dict[str, Any] = {
        "observation_dim": 6,
        "action_dim": 3,
        "chunk_size": 4,
        "hidden_dim": 8,
        "nheads": 2,
        "dim_feedforward": 16,
        "encoder_layers": 1,
        "decoder_layers": 2,
        "latent_dim": 2,
        "dropout": 0.0,
    }
    fields.update(overrides)
    return ACTConfig(**fields)


def _normalizer(config: ACTConfig) -> Normalizer:
    """Returns per-channel statistics that are not the identity, so a skipped normalisation is visible.

    A mean of zeros and a deviation of ones is the identity map, and a wrapper that forgot to normalise at all would
    pass every test written against it. Every channel here has a different mean and a different deviation.
    """
    observation = torch.arange(config.observation_dim, dtype=torch.float32)
    action = torch.arange(config.action_dim, dtype=torch.float32)
    return Normalizer(
        observation_mean=0.5 + 0.25 * observation,
        observation_std=1.0 + 0.1 * observation,
        action_mean=-0.5 - 0.5 * action,
        action_std=0.5 + 0.25 * action,
    )


def _policy(config: ACTConfig, *, groups: Sequence[str] = ("policy",)) -> ACTPolicy:
    """Returns the wrapper over *config* with the non-trivial statistics above."""
    return ACTPolicy(config, _normalizer(config), groups=groups)


def _observation(
    config: ACTConfig, *, batch: int = _BATCH, seed: int = 0, group: str = "policy"
) -> dict[str, torch.Tensor]:
    """Returns one seeded observation batch under *group*, in the environment's units."""
    torch.manual_seed(seed)
    return {group: torch.randn(batch, config.observation_dim)}


def _chunk(
    config: ACTConfig,
    *,
    batch: int = _BATCH,
    seed: int = 1,
    length: int | None = None,
    pad_from: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns a seeded demonstrated chunk and its padding mask.

    ``pad_from`` marks every step from that column on as padding, which is how the tail of a chunk that ran past the
    end of its episode is marked; ``length`` overrides the model's own horizon.
    """
    length = config.chunk_size if length is None else int(length)
    torch.manual_seed(seed)
    actions = torch.randn(batch, length, config.action_dim)
    is_pad = torch.zeros(batch, length, dtype=torch.bool)
    if pad_from is not None:
        is_pad[:, pad_from:] = True
    return actions, is_pad
