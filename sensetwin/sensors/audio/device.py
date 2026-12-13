"""Shared Torch-device tensor access for online audio acquisition."""
from __future__ import annotations

from typing import Any

import torch

__all__ = ["device_tensor"]


def device_tensor(value: Any, device: str | torch.device) -> torch.Tensor:
    """Return a float32 Torch tensor already on the requested device."""
    tensor = _source_tensor(value)
    target = torch.device(device)
    if tensor.device != target:
        raise ValueError(f"audio tensor must be on {target}")
    if tensor.dtype != torch.float32:
        raise ValueError("audio tensor must have dtype float32")
    return tensor


def _source_tensor(value: Any) -> torch.Tensor:
    if hasattr(value, "torch"):
        return value.torch
    if isinstance(value, torch.Tensor):
        return value
    import warp as wp

    return wp.to_torch(value)
