"""Adapt a live environment into episode rows for recording and export."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch

from sensetwin.learning.export.episode import (
    ArmSpec,
    Episode,
    RobotSpec,
)
from sensetwin.learning.export.record import BatchStep, TrajectoryRecorder
from sensetwin.learning.recording.schema import EpisodeEvent
from sensetwin.runtime.record_schema import (
    ORIENTATION_BODY,
    TOOL_BODIES,
    blocks_for_groups,
    body_pose,
    scene_body_names,
    scene_joint_names,
    scene_joints,
)
from sensetwin.runtime.record_robot import bind_robot
from sensetwin.runtime.record_values import (
    host_values as _host_values,
    observation_group as _observation_group,
)

__all__ = [
    "EpisodeRecorder",
    "blocks_for_groups",
    "body_pose",
    "scene_body_names",
]


class EpisodeRecorder:
    """Collect finished episodes from one vectorized environment."""

    def __init__(
        self,
        env: Any,
        *,
        fps: float,
        task: str = "",
        robot_name: str = "franka_panda",
        arm_name: str = "arm",
        record_ee: bool = True,
        tool_bodies: Sequence[str] = TOOL_BODIES,
        orientation_body: str = ORIENTATION_BODY,
        observe_groups: Sequence[str] = (),
        record_scene: bool = True,
        sink: Any = None,
    ) -> None:
        layout = bind_robot(
            env,
            robot_name=robot_name,
            tool_bodies=tool_bodies,
            orientation_body=orientation_body,
            record_ee=record_ee,
        )
        self.arm_ids = layout.arm_ids
        self.finger_ids = layout.finger_ids
        self.groups = tuple(str(name) for name in observe_groups)
        self.observation_blocks = blocks_for_groups(env, self.groups)
        self.scene_bodies = (
            scene_body_names(env) if record_scene else ()
        )
        self.scene_joints = scene_joint_names(env, record_scene)
        self._robot_asset = layout.robot
        self._orientation_row = layout.orientation_row
        self._tool_point = layout.tool_point
        self._command_columns = layout.command_columns
        self.robot = RobotSpec(
            name=layout.robot_name,
            arms=(
                ArmSpec(
                    name=arm_name,
                    joint_names=layout.arm_names,
                    gripper_joint_names=layout.finger_names,
                    gripper_command_names=layout.command_names,
                    ee_body=layout.orientation_body,
                ),
            ),
        )
        self.fk = layout.fk
        self.recorder = TrajectoryRecorder(
            self.robot,
            fps=fps,
            task=task,
            observation_blocks=self.observation_blocks,
        )
        self.sink = sink
        self._rows = 0
        self._state: dict[str, Any] | None = None
        self._device_indices: dict[tuple[int, ...], torch.Tensor] = {}

    def attach(self, sink: Any) -> None:
        """Adds a second consumer for rows written from here on."""
        if self._rows:
            raise RuntimeError(
                f"{self._rows} step(s) have already been taken, so a "
                f"second consumer attached now would hold a recording "
                f"that starts in the middle of an episode"
            )
        self.sink = sink

    @property
    def episodes(self) -> tuple[Episode, ...]:
        """Episodes closed so far."""
        return self.recorder.episodes

    @property
    def pending(self) -> dict[int, int]:
        """Buffered step counts by environment."""
        return self.recorder.pending

    def before_step(self, env: Any) -> None:
        """Reads measured state before the environment advances."""
        data = env.scene["robot"].data
        joints = data.joint_pos.torch
        state = self._joint_state(joints)
        self._state = {
            "state_joint": state[0],
            "state_gripper": state[1],
            "ee_state": (
                self._tool_poses() if self.fk is not None else None
            ),
            "observation": self._observations(env),
            "scene_pose": self._scene_poses(env),
            "scene_joint": scene_joints(env, self.scene_joints),
        }

    def after_step(
        self,
        env: Any,
        actions: torch.Tensor,
    ) -> None:
        """Buffers one row from the commanded state after a step."""
        if self._state is None:
            raise RuntimeError(
                "after_step was called without a before_step; the row "
                "would have no state"
            )
        snapshot = self._snapshot(env, actions)
        self.recorder.observe(snapshot)
        self._log_row(snapshot)
        self._rows += 1
        self._state = None

    def close(
        self,
        env_id: int,
        *,
        success: bool,
        extra: Mapping[str, Any] | None = None,
    ) -> Episode | None:
        """Closes one environment's episode."""
        episode = self.recorder.close(
            env_id,
            success=success,
            extra=extra,
        )
        if episode is not None and self.sink is not None:
            self.sink.log_episodes(
                [
                    EpisodeEvent(
                        env_id=int(env_id),
                        index=episode.index,
                        length=episode.length,
                        success=episode.success,
                        extra=dict(episode.extra),
                    )
                ]
            )
        return episode

    def discard(self, env_id: int) -> None:
        """Discards one environment's buffered rows."""
        self.recorder.discard(env_id)
        if self.sink is not None:
            # Keep the sink's row count aligned with the episode buffer.
            # Otherwise the next episode reports a length that includes rows
            # already discarded here.
            self.sink.discard(env_id)

    def _observations(self, env: Any) -> np.ndarray | None:
        if not self.groups:
            return None
        buffer = getattr(env, "obs_buf", None) or {}
        parts = [
            _observation_group(env, buffer, group)
            for group in self.groups
        ]
        return torch.cat(parts, dim=-1).numpy().astype(np.float32)

    def _scene_poses(
        self,
        env: Any,
    ) -> dict[str, np.ndarray] | None:
        if not self.scene_bodies:
            return None
        return {
            name: body_pose(env, name)
            for name in self.scene_bodies
        }

    def _tool_poses(self) -> np.ndarray:
        poses = self._robot_asset.data.body_link_pose_w.torch
        position = self._tool_point.position(poses)
        rotation = poses[:, self._orientation_row, 3:7]
        values = torch.cat([position, rotation], dim=-1)
        host = _host_values(values)
        return host[:, None, :]

    def _snapshot(
        self,
        env: Any,
        actions: torch.Tensor,
    ) -> BatchStep:
        target = env.scene["robot"].data.joint_pos_target.torch
        action_joint, action_gripper = self._action_values(
            target, actions
        )
        return BatchStep(
            env_ids=np.arange(int(env.num_envs), dtype=np.int64),
            joint_position=self._state["state_joint"],
            gripper_position=self._state["state_gripper"],
            action_joint=action_joint,
            action_gripper=action_gripper,
            ee_state=self._state["ee_state"],
            ee_action=self._forward_action(target),
            observation=self._state["observation"],
            observation_blocks=(
                self.observation_blocks if self.groups else ()
            ),
            scene_pose=self._state["scene_pose"],
            scene_joint=self._state["scene_joint"],
        )

    def _forward_action(
        self,
        target: torch.Tensor,
    ) -> np.ndarray | None:
        """Evaluates the arm target while ignoring gripper columns."""
        if self.fk is None:
            return None
        arm_target = target[:, self._indices(self.arm_ids, target.device)]
        return self.fk.evaluate_numpy(arm_target)

    def _indices(
        self,
        columns: tuple[int, ...],
        device: torch.device,
    ) -> torch.Tensor:
        key = tuple(int(column) for column in columns)
        cache = getattr(self, "_device_indices", None)
        if cache is None:
            cache = self._device_indices = {}
        index = cache.get(key)
        if index is None or index.device != device:
            index = torch.tensor(key, dtype=torch.int64, device=device)
            cache[key] = index
        return index

    def _joint_state(
        self,
        joints: torch.Tensor,
    ) -> tuple[np.ndarray, np.ndarray]:
        columns = self.arm_ids + self.finger_ids
        values = _host_values(joints[:, self._indices(columns, joints.device)])
        split = len(self.arm_ids)
        return values[:, :split], values[:, split:]

    def _action_values(
        self,
        target: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[np.ndarray, np.ndarray]:
        arm = target[:, self._indices(self.arm_ids, target.device)]
        commands = self._command_columns
        gripper = actions[:, self._indices(commands, actions.device)]
        values = _host_values(torch.cat([arm, gripper], dim=-1))
        split = len(self.arm_ids)
        return values[:, :split], values[:, split:]

    def _log_row(self, snapshot: BatchStep) -> None:
        if self.sink is not None:
            # The recording receives the same snapshot already handed to
            # export. One read of environment state prevents the two consumers
            # from disagreeing about this step.
            self.sink.log_row(snapshot)
