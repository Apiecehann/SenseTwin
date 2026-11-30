"""The stand-in every ``policy.attribution`` case is measured against, and the frames it is handed.

A module whose every output is a tensor of plausible shape full of plausible numbers is measured against a policy
whose answer is **written down**: ``_Linear`` reads its frames linearly, so every weight is hand-computable, and
``_Attending`` adds the attention maps one method reads. ``_frames``, ``_weights`` and ``_masked`` are the frames, the
weights and the one-rectangle readout the test files beside this one share.
"""

from __future__ import annotations

from typing import Any

import pytest

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402

from policy.encoders import CAMERA_GROUP  # noqa: E402


_HEIGHT, _WIDTH, _CHANNELS = 8, 12, 3
"""A frame small enough to write the expected weights of by hand, and large enough to hold several cells."""


def _frames_of(sensed: dict[str, torch.Tensor] | None) -> torch.Tensor:
    """Returns the camera group's array out of the sensed input ``policy.attribution`` hands a policy. """
    assert sensed is not None
    return sensed[CAMERA_GROUP]


class _Linear(nn.Module):
    """A stand-in policy whose answer is one linear read of its frames.

    ``weights`` has the frames' own shape per camera, so ``answer = sum(frames * weights)`` and ``d answer / d pixel`` is
    the weight itself — the one case where every method here has an answer that can be written down before running it.
    """

    def __init__(self, weights: torch.Tensor, *, hidden: torch.Tensor | None = None) -> None:
        super().__init__()
        self.register_buffer("weights", weights)
        self.register_buffer("offset", torch.zeros(()) if hidden is None else hidden)

    def forward(self, observation: Any, sensed: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        images = _frames_of(sensed)
        value = (images * self.weights).sum(dim=(1, 2, 3, 4)) + self.offset
        return value.reshape(-1, 1, 1)


class _Attending(_Linear):
    """A stand-in that also answers with attention maps of a shape its test chose."""

    def __init__(self, weights: torch.Tensor, maps: tuple[torch.Tensor, ...]) -> None:
        super().__init__(weights)
        self.maps = maps

    def camera_attention(self) -> tuple[torch.Tensor, ...] | None:
        return self.maps


def _frames(batch: int = 1, cameras: int = 1, *, height: int = _HEIGHT, width: int = _WIDTH) -> torch.Tensor:
    """Returns frames in the renderer's own layout with every pixel distinct, so a weight can be traced to its pixel."""
    count = batch * cameras * height * width * _CHANNELS
    ramp = torch.arange(count, dtype=torch.float32).reshape(batch, cameras, height, width, _CHANNELS)
    return (ramp % 97.0) / 97.0


def _weights(cameras: int = 1, *, height: int = _HEIGHT, width: int = _WIDTH) -> torch.Tensor:
    """Returns a distinct positive weight per pixel and channel."""
    count = cameras * height * width * _CHANNELS
    return (torch.arange(count, dtype=torch.float32).reshape(cameras, height, width, _CHANNELS) + 1.0) / count


def _masked(height: int = _HEIGHT, width: int = _WIDTH, *, box: tuple[int, int, int, int]) -> torch.Tensor:
    """Returns per-camera weights that read one rectangle of the frame and nothing else."""
    weights = torch.zeros(1, height, width, _CHANNELS)
    top, left, bottom, right = box
    weights[:, top:bottom, left:right, :] = 1.0
    return weights
