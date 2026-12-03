"""Maps one aligned real-world observation to policy inputs."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from sensetwin.learning.policies.encoders import CAMERA_GROUP

__all__ = ["prepare_policy_inputs"]


def prepare_policy_inputs(
    aligned: dict[str, Any],
    policy: Any,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor] | None]:
    """Returns state and sensed groups in the policy's declared order."""
    state = _policy_state(aligned, policy)
    groups = policy.groups or ("policy",)
    observation = _observation_dict(state, groups, device)
    sensors = policy.sensors
    if not sensors.has_sensors:
        return observation, None
    return observation, _sensed_dict(aligned, sensors, device)


def _policy_state(
    aligned: dict[str, Any],
    policy: Any,
) -> np.ndarray:
    raw_state = np.asarray(
        aligned["observation.state"],
        dtype=np.float32,
    ).ravel()
    observation_dim = int(policy.config.observation_dim)
    strict = bool(getattr(policy, "strict_state_width", False))
    if strict and len(raw_state) != observation_dim:
        raise ValueError(
            f"policy requires a {observation_dim}D state; "
            f"got {len(raw_state)}"
        )
    return _resize_state(raw_state, observation_dim)


def _resize_state(raw_state: np.ndarray, size: int) -> np.ndarray:
    if len(raw_state) < size:
        padded = np.zeros((size,), dtype=np.float32)
        padded[: len(raw_state)] = raw_state
        return padded
    if len(raw_state) > size:
        return raw_state[:size]
    return raw_state


def _observation_dict(
    state: np.ndarray,
    groups: Any,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    values = {groups[0]: torch.from_numpy(state).unsqueeze(0)}
    values.update({
        group: torch.zeros((1, 0), dtype=torch.float32)
        for group in groups[1:]
    })
    return {
        name: tensor.to(device)
        for name, tensor in values.items()
    }


def _sensed_dict(
    aligned: dict[str, Any],
    sensors: Any,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    by_group: dict[str, list[torch.Tensor]] = {}
    for entry in sensors.effective_encoders():
        tensor = _sensor_tensor(entry, aligned, device)
        by_group.setdefault(entry.group, []).append(tensor)
    return {
        group: torch.stack(items, dim=0).unsqueeze(0)
        for group, items in by_group.items()
    }


def _sensor_tensor(
    entry: Any,
    aligned: dict[str, Any],
    device: torch.device,
) -> torch.Tensor:
    if entry.group == CAMERA_GROUP:
        return _camera_tensor(entry.source, aligned, device)
    return _other_sensor_tensor(entry, aligned, device)


def _camera_tensor(
    source: str,
    aligned: dict[str, Any],
    device: torch.device,
) -> torch.Tensor:
    image = aligned["images"].get(source)
    if image is None:
        raise KeyError(
            f"Checkpoint requires camera view {source!r}, "
            "missing from aligned['images']"
        )
    array = np.array(image, dtype=np.uint8, copy=True)
    return torch.from_numpy(array).to(device)


def _other_sensor_tensor(
    entry: Any,
    aligned: dict[str, Any],
    device: torch.device,
) -> torch.Tensor:
    key = f"{entry.group}:{entry.source}"
    value = aligned["sensors"].get(key)
    if value is None:
        raise KeyError(
            f"Checkpoint requires sensor {key!r}, "
            "missing from aligned['sensors']"
        )
    array = _sensor_array(np.asarray(value), int(entry.in_chans))
    return torch.from_numpy(np.array(array, copy=True)).to(device)


def _sensor_array(raw: np.ndarray, channels: int) -> np.ndarray:
    if raw.ndim != 2:
        return raw
    if raw.shape[-1] == channels:
        return raw[:, None, :]
    return raw[:, :, None]
