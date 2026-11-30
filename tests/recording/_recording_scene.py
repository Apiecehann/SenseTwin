"""The run every case here writes and reads: the robot, one snapshot, and the frames of one step.

`tests/recording/test_recording.py` and the files beside it each write their own recording per case, so the few
things they all state the same way live here rather than being restated — the robot, the environment count, the
frame size, the helper that builds one snapshot, its camera frames and depth plane, and the recorder factory.
"""

from __future__ import annotations

import numpy as np

from export.episode import ArmSpec, ObservationBlock, RobotSpec
from export.record import BatchStep
from recording.recorder import RunRecorder


ENVS = 3
JOINTS = 3
FINGERS = 2
HEIGHT = 6
WIDTH = 8


def _robot() -> RobotSpec:
    return RobotSpec(
        name="test",
        arms=(
            ArmSpec(
                name="arm",
                joint_names=tuple(f"panda_joint{i}" for i in range(JOINTS)),
                gripper_joint_names=tuple(f"finger{i}" for i in range(FINGERS)),
                gripper_command_names=("gripper",),
                ee_body="panda_hand",
            ),
        ),
    )


def _step(step: int, *, envs: int = ENVS, ee: bool = False, observation: np.ndarray | None = None,
          blocks: tuple[ObservationBlock, ...] = (),
          scene_pose: dict[str, np.ndarray] | None = None) -> BatchStep:
    """Builds one snapshot whose every channel says which step and environment it came from."""
    env_ids = np.arange(envs, dtype=np.int64)
    return BatchStep(
        env_ids=env_ids,
        joint_position=np.arange(envs * JOINTS, dtype=np.float32).reshape(envs, JOINTS) + step * 0.5,
        gripper_position=np.arange(envs * FINGERS, dtype=np.float32).reshape(envs, FINGERS) + step * 0.25,
        action_joint=np.arange(envs * JOINTS, dtype=np.float32).reshape(envs, JOINTS) + step * 0.125,
        action_gripper=np.full((envs, 1), step * 0.75, dtype=np.float32),
        ee_state=np.arange(envs * 7, dtype=np.float32).reshape(envs, 1, 7) + step if ee else None,
        ee_action=np.arange(envs * 7, dtype=np.float32).reshape(envs, 1, 7) - step if ee else None,
        observation=observation,
        observation_blocks=blocks,
        scene_pose=scene_pose,
    )


def _scene_pose(step: int, bodies: tuple[str, ...], *, envs: int = ENVS) -> dict[str, np.ndarray]:
    """A pose per body whose every component says which step, environment and body it came from.

    The bodies are offset by 100 so that a channel served from the wrong body is a visibly different array rather than
    a plausible one.
    """
    return {
        body: np.arange(envs * 7, dtype=np.float32).reshape(envs, 7) + step + 100 * index
        for index, body in enumerate(bodies)
    }


def _frame(step: int, *, envs: int = ENVS) -> np.ndarray:
    """A camera-sized frame whose every environment, row and channel differ, and which steps apart by 30 levels."""
    frame = np.zeros((envs, HEIGHT, WIDTH, 3), dtype=np.uint8)
    for env in range(envs):
        frame[env, :, :, 0] = np.arange(HEIGHT)[:, None] * 7 + step
        frame[env, :, :, 1] = np.arange(WIDTH)[None, :] * 5 + env * 20
        frame[env, :, :, 2] = 20 + step * 30
    return frame


def _depth(step: int, *, envs: int = ENVS) -> np.ndarray:
    """A depth plane whose values are exactly representable in float32, so a round trip can be exact."""
    plane = np.zeros((envs, HEIGHT, WIDTH), dtype=np.float32)
    plane[:] = 0.25 + np.float32(step) * 0.5
    return plane


def _recorder(path, **overrides) -> RunRecorder:
    settings = {
        "robot": _robot(),
        "fps": 30.0,
        "num_envs": ENVS,
        "task": "demo",
        "identity": {"run_id": "test-run", "task_id": "unit"},
    }
    settings.update(overrides)
    return RunRecorder(path, **settings)

