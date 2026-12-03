"""Validate Pi0.5 states, cameras, and environment EEF observations."""

from __future__ import annotations

import numpy as np
import torch


def validate_state(states: np.ndarray, state_dim: int) -> None:
    """Checks the row width and finite values of a model state."""
    _validate_state_shape(states, state_dim)
    _validate_state_values(states)


def _validate_state_shape(
    states: np.ndarray,
    state_dim: int,
) -> None:
    if states.ndim != 2 or states.shape[1] != state_dim:
        raise ValueError(
            "Pi0.5 state must be (batch, "
            f"{state_dim}); got {states.shape}"
        )


def _validate_state_values(states: np.ndarray) -> None:
    if not np.isfinite(states).all():
        raise ValueError("Pi0.5 state contains NaN or Inf")


def validate_cameras(
    cameras: np.ndarray,
    *,
    batch_size: int,
    camera_count: int,
) -> None:
    """Checks the batch, camera, spatial, and channel shape."""
    _validate_camera_shape(
        cameras,
        batch_size=batch_size,
        camera_count=camera_count,
    )
    _validate_camera_channels(cameras)


def _validate_camera_shape(
    cameras: np.ndarray,
    *,
    batch_size: int,
    camera_count: int,
) -> None:
    expected_prefix = (batch_size, camera_count)
    if cameras.ndim != 5 or cameras.shape[:2] != expected_prefix:
        raise ValueError(
            "Pi0.5 cameras must be (batch, 2, H, W, 3); "
            f"got {cameras.shape}"
        )


def _validate_camera_channels(cameras: np.ndarray) -> None:
    if cameras.shape[-1] != 3:
        raise ValueError(
            f"Pi0.5 cameras must have 3 channels; got {cameras.shape}"
        )


def eef_observation(
    state: torch.Tensor | np.ndarray,
    *,
    num_envs: int,
    state_dim: int,
    device: torch.device,
) -> torch.Tensor:
    """Validates an environment-provided EEF state tensor."""
    tensor = (
        state
        if isinstance(state, torch.Tensor)
        else torch.as_tensor(state, device=device)
    )
    expected = (num_envs, state_dim)
    if tuple(tensor.shape) != expected:
        raise ValueError(
            f"EEF state must be {expected}; got {tuple(tensor.shape)}"
        )
    return tensor.to(dtype=torch.float32)


def action_metadata(mode: str) -> tuple[str, str]:
    """Returns the action space and representation after decoding."""
    if mode == "delta_eef":
        return "ee", "delta"
    return "joint", "absolute"
