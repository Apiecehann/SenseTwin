"""Host conversion helpers for runtime recording rows."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch


def host_values(values: Any) -> np.ndarray:
    return (
        values.detach()
        .to("cpu")
        .numpy()
        .astype(np.float32)
    )


def observation_group(
    env: Any,
    buffer: Mapping[str, torch.Tensor],
    group: str,
) -> torch.Tensor:
    values = buffer.get(group)
    if values is None:
        values = env.observation_manager.compute_group(group)
    values = _vector_values(group, values)
    return values.detach().to(device="cpu", dtype=torch.float32)


def _vector_values(group: str, values: Any) -> torch.Tensor:
    if isinstance(values, dict):
        raise ValueError(
            f"observation group {group!r} arrived as "
            f"{sorted(values)} rather than as one vector; a recorded "
            f"observation is a concatenation of groups, so every "
            f"group has to concatenate its terms"
        )
    if isinstance(values, torch.Tensor):
        return values
    return torch.as_tensor(np.asarray(values))
