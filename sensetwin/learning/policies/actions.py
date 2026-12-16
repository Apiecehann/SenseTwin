"""Convert a model action to the action channel an environment reads."""

from __future__ import annotations

from typing import Any

import torch

__all__ = ["EE", "JOINT", "in_channel"]

JOINT = "joint"
"""Joint-space actions are resolved joint targets [rad]."""

EE = "ee"
"""End-effector actions carry a base-frame tool-pose delta."""


def in_channel(
    chunk: torch.Tensor,
    env: Any,
    *,
    space: str = "",
    representation: str = "",
    gripper_qpos: bool = False,
) -> torch.Tensor:
    """Returns model actions in the environment's action-channel units.

    Args:
        chunk: One emitted action row or a model-shaped chunk.
        env: Environment receiving the action.
        space: Empty for a model that already answers the channel.
        representation: How the model anchored its action.
        gripper_qpos: Whether the final value is an absolute opening [m].

    Returns:
        The same leading dimensions in the environment's action units.
    """
    if not space:
        return chunk
    converter = _converter(space)
    return converter(
        chunk,
        env,
        representation=representation,
        gripper_qpos=gripper_qpos,
    )


def _converter(space: str):
    """Returns the converter for a declared action space."""
    if space == EE:
        return _delta_eef
    if space == JOINT:
        return _joint
    raise ValueError(f"unknown action space {space!r}")


def _joint(
    chunk: torch.Tensor,
    env: Any,
    *,
    representation: str,
    gripper_qpos: bool,
) -> torch.Tensor:
    """Converts resolved joint targets and an optional opening."""
    if representation not in ("", "absolute"):
        raise ValueError(
            "joint actions reaching the controller are absolute after "
            f"policy decoding; got {representation!r}"
        )
    bench_robot_mode = getattr(getattr(env, "task", None), "robot_mode", None)
    if not callable(getattr(env, "arm_channel_actions", None)) and bench_robot_mode in (
        "franka_robotiq",
        "aloha_bimanual",
    ):
        converted = chunk.clone()
        if bench_robot_mode == "franka_robotiq" and int(chunk.shape[-1]) == 8 and gripper_qpos:
            from sensetwin.learning.twin26.contracts import angle_for_width

            converted[..., 7] = angle_for_width(chunk[..., 7].clamp(0.0, 0.085) * 0.5).to(converted.dtype)
        elif bench_robot_mode == "aloha_bimanual" and int(chunk.shape[-1]) == 14 and gripper_qpos:
            converted[..., 6] = chunk[..., 6].clamp(0.0, 0.07)
            converted[..., 13] = chunk[..., 13].clamp(0.0, 0.07)
        return converted
    arm_dim = _arm_dim(env, chunk)
    converted = chunk.clone()
    converted[..., :arm_dim] = _arm_channel(
        env,
        chunk[..., :arm_dim],
    )
    if not gripper_qpos:
        return converted
    converted[..., arm_dim:] = _gripper_channel(
        env,
        chunk[..., arm_dim:],
    )
    return converted


def _arm_dim(env: Any, chunk: torch.Tensor) -> int:
    action = getattr(getattr(env, "spec", None), "action", None)
    arm_dim = int(getattr(action, "arm_dim", 0))
    if arm_dim < 1:
        raise ValueError("the task declares no arm action channels")
    if int(chunk.shape[-1]) < arm_dim:
        raise ValueError(
            f"the chunk is {int(chunk.shape[-1])} channels wide; "
            f"the arm block is {arm_dim}"
        )
    return arm_dim


def _arm_channel(env: Any, targets: torch.Tensor) -> torch.Tensor:
    convert = getattr(env, "arm_channel_actions", None)
    if not callable(convert):
        raise ValueError("the environment does not expose arm_channel_actions")
    return convert(targets)


def _gripper_channel(env: Any, widths: torch.Tensor) -> torch.Tensor:
    convert = getattr(env, "gripper_channel_actions", None)
    if not callable(convert):
        raise ValueError(
            "the environment does not expose gripper_channel_actions"
        )
    return convert(widths)


def _delta_eef(
    chunk: torch.Tensor,
    env: Any,
    *,
    representation: str,
    gripper_qpos: bool,
) -> torch.Tensor:
    """Converts one emitted end-effector delta row to the env action."""
    del gripper_qpos
    if representation != "delta":
        raise ValueError(
            "the end-effector adapter accepts delta actions; got "
            f"{representation!r}"
        )
    convert = getattr(env, "delta_eef_channels", None)
    if not callable(convert):
        raise ValueError(
            "the environment does not expose delta_eef_channels"
        )
    return convert(chunk)
