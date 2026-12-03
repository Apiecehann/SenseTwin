"""Decode and validate action chunks returned by an OpenPI server."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

JOINT_DELTA_MODES = ("relative_joint", "delta_joint")
"""Modes whose arm columns are offsets from the inference-time state."""


def decode_chunk(
    response: Mapping[str, Any],
    *,
    index: int,
    state: np.ndarray,
    control_mode: str,
    chunk_size: int,
    action_dim: int,
    gripper_max_m: float,
) -> np.ndarray:
    """Returns one validated OpenPI chunk in model action units."""
    actions = response_actions(response, index)
    validate_actions(
        actions,
        chunk_size=chunk_size,
        action_dim=action_dim,
    )
    chunk = actions[:chunk_size].copy()
    if control_mode in JOINT_DELTA_MODES:
        chunk[:, :7] += state[:7]
    chunk[:, -1] = np.clip(chunk[:, -1], 0.0, float(gripper_max_m))
    return chunk


def response_actions(
    response: Mapping[str, Any],
    index: int,
) -> np.ndarray:
    """Returns a response's actions as a float array."""
    if "actions" not in response:
        raise ValueError(
            f"OpenPI response {index} has no 'actions'; got "
            f"{sorted(response)}"
        )
    return np.asarray(response["actions"], dtype=np.float32)


def validate_actions(
    actions: np.ndarray,
    *,
    chunk_size: int,
    action_dim: int,
) -> None:
    """Checks shape, horizon, and finite values."""
    _validate_shape(actions, action_dim)
    _validate_horizon(actions, chunk_size)
    _validate_values(actions)


def _validate_shape(actions: np.ndarray, action_dim: int) -> None:
    if actions.ndim != 2 or actions.shape[1] != action_dim:
        raise ValueError(
            f"OpenPI actions must be (T, {action_dim}); "
            f"got {actions.shape}"
        )


def _validate_horizon(actions: np.ndarray, chunk_size: int) -> None:
    if actions.shape[0] < chunk_size:
        raise ValueError(
            f"OpenPI returned {actions.shape[0]} actions but "
            f"Pi0.5 requires at least {chunk_size}"
        )


def _validate_values(actions: np.ndarray) -> None:
    if not np.isfinite(actions).all():
        raise ValueError("OpenPI actions contain NaN or Inf")
