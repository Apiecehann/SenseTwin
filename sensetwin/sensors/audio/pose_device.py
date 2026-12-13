"""Resolve placed microphone poses directly on a Torch device."""
from __future__ import annotations

from typing import Any

import torch

from sensetwin.sensors.audio.audio_pose import (
    _body_index,
    _resolve_asset,
    validate_audio_pose,
)
from sensetwin.sensors.audio.device import device_tensor

__all__ = ["resolve_audio_poses_device"]


def resolve_audio_poses_device(
    env: Any,
    *,
    bind: str = "",
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
    num_envs: int | None = None,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Return world ``(E, 7)`` poses without reading device tensors on host."""
    canonical, position, quaternion = validate_audio_pose(bind, pos, rot)
    count = int(env.num_envs if num_envs is None else num_envs)
    target = torch.device(device)
    local = torch.tensor(
        (*position, *quaternion), dtype=torch.float32, device=target
    )
    if canonical == "world":
        return local.expand(count, -1)
    ref = _resolve_asset(env, canonical)
    parent = _bound_pose_device(env, ref, count, target)
    return _compose(parent, local)


def _bound_pose_device(env: Any, ref: Any, count: int, device: torch.device):
    data = getattr(ref.asset, "data", None)
    if ref.body:
        return _body_pose(data, ref, count, device)
    return _root_pose(env, ref, count, device)


def _body_pose(data: Any, ref: Any, count: int, device: torch.device):
    poses = getattr(data, "body_link_pose_w", None)
    if poses is None:
        raise RuntimeError(f"Audio body {ref.body!r} has no runtime pose")
    tensor = device_tensor(poses, device)
    index = _body_index(ref)
    if tensor.ndim != 3 or index >= tensor.shape[1]:
        raise ValueError("Audio body poses must have shape (E, B, 7)")
    rows = tensor[:, index, :]
    return _match_count(rows, count)


def _root_pose(env: Any, ref: Any, count: int, device: torch.device):
    data = getattr(ref.asset, "data", None)
    poses = getattr(data, "root_link_pose_w", None)
    if poses is not None:
        return _match_count(device_tensor(poses, device), count)
    position = getattr(data, "root_pos_w", None)
    quaternion = getattr(data, "root_quat_w", None)
    if position is not None and quaternion is not None:
        return _root_from_parts(position, quaternion, count, device)
    return _configured_pose(env, ref, count, device)


def _root_from_parts(position: Any, quaternion: Any, count: int, device):
    pos = device_tensor(position, device)
    quat = device_tensor(quaternion, device)
    xyzw = quat[..., [1, 2, 3, 0]]
    return _match_count(torch.cat((pos, xyzw), dim=-1), count)


def _configured_pose(env: Any, ref: Any, count: int, device):
    state = getattr(ref.cfg, "init_state", None)
    position = getattr(state, "pos", (0.0, 0.0, 0.0))
    quaternion = getattr(state, "rot", (0.0, 0.0, 0.0, 1.0))
    local = torch.tensor(
        (*position, *quaternion[1:], quaternion[0]),
        dtype=torch.float32,
        device=device,
    )
    origins = getattr(getattr(env, "scene", None), "env_origins", None)
    if origins is None:
        return local.expand(count, -1)
    origin = device_tensor(origins, device)
    pose = local.expand(count, -1).clone()
    pose[:, :3] += origin
    return pose


def _match_count(pose: torch.Tensor, count: int) -> torch.Tensor:
    _require_pose_shape(pose)
    if len(pose) == 1:
        return pose.expand(count, -1)
    if len(pose) != count:
        raise ValueError("audio pose does not match num_envs")
    return pose


def _require_pose_shape(pose: torch.Tensor) -> None:
    if pose.ndim != 2:
        raise ValueError("audio pose must have shape (E, 7)")
    if pose.shape[1] != 7:
        raise ValueError("audio pose must have shape (E, 7)")


def _compose(parent: torch.Tensor, local: torch.Tensor) -> torch.Tensor:
    position = local[:3].expand(parent.shape[0], -1)
    quaternion = local[3:].expand(parent.shape[0], -1)
    rotated = _rotate(parent[:, 3:], position)
    quaternion = _quaternion_product(parent[:, 3:], quaternion)
    return torch.cat((parent[:, :3] + rotated, quaternion), dim=-1)


def _rotate(quaternion: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    xyz, w = quaternion[:, :3], quaternion[:, 3:]
    t = 2.0 * torch.cross(xyz, vector.expand_as(xyz), dim=-1)
    return vector + w * t + torch.cross(xyz, t, dim=-1)


def _quaternion_product(
    left: torch.Tensor, right: torch.Tensor
) -> torch.Tensor:
    xyz = (
        left[:, 3:4] * right[:, :3]
        + right[:, 3:4] * left[:, :3]
        + torch.cross(left[:, :3], right[:, :3], dim=-1)
    )
    w = left[:, 3] * right[:, 3] - (left[:, :3] * right[:, :3]).sum(-1)
    return torch.cat((xyz, w[:, None]), dim=-1)
