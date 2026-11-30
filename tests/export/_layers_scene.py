"""The synthetic robot and episode every export-layer case builds its own copy of.

`tests/export/test_layers.py` and the files beside it are one subject split by layer, so the few values they all
state the same way live here rather than being restated: the robot the channel arithmetic is checked against, and the
episode builder (with the quaternion path it accumulates) whose drift, jumpiness and length each case chooses."""

from __future__ import annotations

import math

import numpy as np

from export import (
    ArmSpec,
    Episode,
    RobotSpec,
)
from export.rotations import (
    quat_multiply,
    rotation_vector_to_quat,
)


_STEPS = 40
_CHUNK = 8
_ROUND_TRIP_SPACINGS = 4.0
_ONE_SPACING = float(np.spacing(np.float32(1.0)))


def _robot(arms: int = 2, joints: int = 3) -> RobotSpec:
    """Returns a robot of *arms* arms with *joints* joints each, two gripper joints and one gripper command."""
    names = ("left", "right") if arms == 2 else ("arm",)
    return RobotSpec(
        name="test_bot",
        arms=tuple(
            ArmSpec(
                name=name,
                joint_names=tuple(f"j{index}" for index in range(joints)),
                gripper_joint_names=("finger1", "finger2"),
                gripper_command_names=("gripper",),
                ee_body=f"{name}_hand",
            )
            for name in names
        ),
    )


def _quaternion_path(length: int, seed: int, step: float = 0.02) -> np.ndarray:
    """Returns ``(length, 4)`` unit quaternions accumulated from small random rotation vectors [rad]."""
    rng = np.random.default_rng(seed)
    out = np.empty((length, 4), dtype=np.float64)
    quat = np.array([0.0, 0.0, 0.0, 1.0])
    for step_index in range(length):
        quat = quat_multiply(quat, rotation_vector_to_quat(rng.normal(0.0, step, 3)))
        out[step_index] = quat
    return out


def _episode(
    index: int = 0,
    length: int = _STEPS,
    seed: int = 1,
    *,
    arms: int = 2,
    joints: int = 3,
    with_ee: bool = True,
    jumpy: bool = False,
    state: np.ndarray | None = None,
    action: np.ndarray | None = None,
    task: str = "move cup",
) -> Episode:
    """Builds one synthetic episode in the recorded layout.

    ``jumpy`` gives every action step an independent draw instead of a small offset from the state, which is what
    makes a delta chain round: a smooth trajectory's consecutive differences are often exactly representable in
    float32, and an exact difference hides the accumulation the delta representation is supposed to pay for.
    """
    rng = np.random.default_rng(seed)
    width = arms * joints
    if state is None:
        state = rng.uniform(-2.0, 2.0, (length, width)).astype(np.float32)
    if action is None:
        offsets = rng.uniform(-2.0, 2.0, (length, width)) if jumpy else rng.uniform(-0.5, 0.5, (length, width))
        action = (state + offsets).astype(np.float32)
    ee_state = ee_action = None
    if with_ee:
        poses = np.empty((length, arms, 7), dtype=np.float64)
        for arm in range(arms):
            poses[:, arm, :3] = np.tile([0.5, -0.2, 0.15], (length, 1))
            poses[:, arm, 3:] = _quaternion_path(length, seed + 10 * arm)
        ee_state = poses.astype(np.float32)
        ee_action = poses.copy()
        ee_action[:, :, :3] += 0.002
        for arm in range(arms):
            offset = np.tile([0.0, 0.0, 2e-3], (length, 1))
            ee_action[:, arm, 3:] = quat_multiply(poses[:, arm, 3:], rotation_vector_to_quat(offset))
        ee_action = ee_action.astype(np.float32)
    return Episode(
        index=index,
        arm_count=arms,
        state_joint=state,
        state_gripper=np.abs(rng.uniform(0.0, 0.04, (length, arms * 2))).astype(np.float32),
        action_joint=action,
        action_gripper=rng.uniform(-1.0, 1.0, (length, arms)).astype(np.float32),
        fps=30.0,
        ee_state=ee_state,
        ee_action=ee_action,
        task=task,
    )


def _slice(block) -> slice:
    """Returns the channel range of a block."""
    return slice(block.offset, block.offset + block.width)


def _spacing(values: np.ndarray) -> float:
    """Returns the float32 spacing (one ulp) of the largest magnitude in *values*."""
    return float(np.spacing(np.float32(np.abs(values).max())))


def _rotation_error(original: np.ndarray, recovered: np.ndarray) -> float:
    """Returns the largest angle [rad] between two ``(T, 4)`` quaternion blocks.

    Both sides are normalised before the dot product, because a quaternion and its negation are the same rotation and
    because a float32 unit quaternion is not exactly unit: without normalising, a pair of *identical* quaternions
    reports a ~7e-4 rad difference, which is exactly the false positive ``export/dataset.py`` produces.
    """
    left = np.asarray(original, dtype=np.float64)
    right = np.asarray(recovered, dtype=np.float64)
    left = left / np.linalg.norm(left, axis=-1, keepdims=True)
    right = right / np.linalg.norm(right, axis=-1, keepdims=True)
    cosine = np.abs(np.sum(left * right, axis=-1)).clip(0.0, 1.0)
    return float(2.0 * np.arccos(cosine).max())


def _axis_angle_matrix(axis: tuple[float, float, float], angle: float) -> np.ndarray:
    """Returns a ``(3, 3)`` Rodrigues rotation written out by hand, so it cannot share a bug with the module."""
    x, y, z = np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)
    cosine, sine = math.cos(angle), math.sin(angle)
    rest = 1.0 - cosine
    return np.array(
        [
            [cosine + x * x * rest, x * y * rest - z * sine, x * z * rest + y * sine],
            [y * x * rest + z * sine, cosine + y * y * rest, y * z * rest - x * sine],
            [z * x * rest - y * sine, z * y * rest + x * sine, cosine + z * z * rest],
        ]
    )


def _unit(axis: tuple[float, float, float]) -> np.ndarray:
    """Returns a unit vector, so a test can say which way the rotation points rather than only how far."""
    vector = np.asarray(axis, dtype=np.float64)
    return vector / np.linalg.norm(vector)
