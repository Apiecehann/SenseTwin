"""Stable HDF5 metadata schema for Sim2Real Bench collection."""

from __future__ import annotations

from typing import Any


def episode_meta(
    index: int,
    task: Any,
    tactile_type: str,
    steps: int,
    control_hz: int,
    metrics: dict[str, Any],
    spec: Any,
    impulses: int,
    render: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Builds one episode's meta attribute."""
    meta = {
        "index": index,
        "task": task.task_id,
        "task_id": task.task_id,
        "modality": task.modality,
        "robot_mode": task.robot_mode,
        "tactile_type": tactile_type,
        "length": steps,
        "control_hz": control_hz,
        "success": True,
        "metrics": metrics,
        "spec": spec.to_meta_dict(),
        "impulses": impulses,
    }
    if render is not None:
        meta["render"] = render
    return meta


def manifest(
    task: Any,
    tactile_type: str,
    state_dim: int,
    action_dim: int,
    episodes: int,
    render: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Builds the dataset-level policy manifest."""
    prefix = (
        "aloha_vx300s"
        if task.robot_mode == "aloha_bimanual"
        else "franka_robotiq"
    )
    kind = str(tactile_type).lower().strip()
    robot = prefix if kind == "none" else f"{prefix}_{kind}"
    if task.robot_mode == "aloha_bimanual" and action_dim == 14:
        arms = _aloha_arms()
        blocks = _aloha_blocks()
    else:
        joints = max(1, action_dim - 1)
        arms = _franka_arms(joints, action_dim)
        blocks = _franka_blocks(joints, action_dim)
    document = {
        "robot": {"name": robot, "arms": arms},
        "space": "joint",
        "representation": "absolute",
        "chunk_size": 20,
        "fps": 30.0,
        "num_episodes": episodes,
        "tasks": [task.task_id],
        "reconstruction": {},
        "source": {
            "task_id": task.task_id,
            "robot": robot,
            "groups": ["policy"],
        },
        "state": {
            "blocks": [
                {
                    "name": "policy.state",
                    "kind": "position",
                    "channels": [
                        f"policy.state.{index}"
                        for index in range(state_dim)
                    ],
                    "offset": 0,
                    "width": state_dim,
                }
            ],
            "dimension": state_dim,
        },
        "action": {"blocks": blocks, "dimension": action_dim},
    }
    if render is not None:
        document["render"] = render
    return document


def _aloha_arms() -> list[dict[str, Any]]:
    return [
        {
            "name": side,
            "joint_names": [
                f"{side}_j{index}" for index in range(6)
            ],
            "gripper_joint_names": [
                f"{side}_finger_l",
                f"{side}_finger_r",
            ],
            "gripper_command_names": ["gripper"],
            "ee_body": "",
        }
        for side in ("left", "right")
    ]


def _franka_arms(
    joints: int,
    action_dim: int,
) -> list[dict[str, Any]]:
    return [
        {
            "name": "arm",
            "joint_names": [
                f"joint_{index}" for index in range(joints)
            ],
            "gripper_joint_names": ["left_finger", "right_finger"],
            "gripper_command_names": (
                ["gripper"] if action_dim > 1 else []
            ),
            "ee_body": "",
        }
    ]


def _aloha_blocks() -> list[dict[str, Any]]:
    return [
        {
            "name": "left.joints",
            "kind": "position",
            "channels": [f"left.left_j{i}" for i in range(6)],
            "offset": 0,
            "width": 6,
        },
        {
            "name": "left.gripper",
            "kind": "command",
            "channels": ["left.gripper"],
            "offset": 6,
            "width": 1,
        },
        {
            "name": "right.joints",
            "kind": "position",
            "channels": [f"right.right_j{i}" for i in range(6)],
            "offset": 7,
            "width": 6,
        },
        {
            "name": "right.gripper",
            "kind": "command",
            "channels": ["right.gripper"],
            "offset": 13,
            "width": 1,
        },
    ]


def _franka_blocks(
    joints: int,
    action_dim: int,
) -> list[dict[str, Any]]:
    blocks = [
        {
            "name": "arm.joints",
            "kind": "position",
            "channels": [f"arm.joint_{i}" for i in range(joints)],
            "offset": 0,
            "width": joints,
        }
    ]
    if action_dim > joints:
        blocks.append(
            {
                "name": "arm.gripper",
                "kind": "command",
                "channels": ["arm.gripper"],
                "offset": joints,
                "width": 1,
            }
        )
    return blocks
