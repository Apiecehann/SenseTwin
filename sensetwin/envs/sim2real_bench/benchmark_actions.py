"""State, action and native sensed reads for Bench environments."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from .benchmark_scoring import score
from sensetwin.envs.sim2real_bench.benchmark_surfaces import (
    read_cameras,
)


class _ActionsMixin:
    """Maps dataset-order rows to the Bench robot and sensors."""

    def read_state(self) -> torch.Tensor:
        if self.task.robot_mode == "franka_robotiq":
            return self._read_franka_state()
        return self._read_aloha_state()

    def read_cameras(self) -> torch.Tensor:
        return read_cameras(self)

    def read_state_action(
        self,
        env_id: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Returns one environment's state and commanded action."""
        index = int(env_id)
        state = self.read_state()[index].detach().cpu().numpy()
        if self.task.robot_mode == "franka_robotiq":
            art = self.scene["robot"]
            arm = list(self.servo.arm_ids)
            driver = list(self.servo.driver_ids[:1])
            target = art.data.joint_pos_target.torch[index, arm + driver]
            return state, target.detach().cpu().numpy()
        parts = []
        for name in ("robot_left", "robot_right"):
            art = self.scene[name]
            servo = getattr(
                self.servo,
                name.removeprefix("robot_"),
            )
            parts.append(
                art.data.joint_pos_target.torch[
                    index,
                    servo.arm_ids + servo.finger_ids[:1],
                ]
            )
        target = torch.cat(parts)
        return state, target.detach().cpu().numpy()

    def sensed_group(self, name: str) -> torch.Tensor | None:
        if name in ("tactile", "tactile_depth"):
            return self._read_tactile(name)
        return None

    def arm_channel_actions(
        self,
        targets: torch.Tensor,
        *,
        clip: float | None = None,
    ) -> torch.Tensor:
        del clip
        return targets

    def context(self, env_id: int) -> Any:
        return self._episodes[int(env_id)].context

    def check_episode(self, env_id: int) -> tuple[bool, dict[str, Any]]:
        state = self._episodes[int(env_id)]
        return score(self.task, state.context)

    def _dimensions(self) -> tuple[int, int]:
        if self.task.robot_mode == "franka_robotiq":
            return 22, 8
        return 40, 14

    def _targets(self, action: torch.Tensor) -> torch.Tensor:
        values = torch.as_tensor(
            action, dtype=torch.float32, device=self.device
        )
        expected = (self.num_envs, self.action_manager.total_action_dim)
        if tuple(values.shape) != expected:
            raise ValueError(
                f"Bench action must be {expected}, got "
                f"{tuple(values.shape)}"
            )
        return values

    def _apply_targets(self, targets: torch.Tensor) -> None:
        if self.task.robot_mode == "franka_robotiq":
            self._apply_franka_targets(targets)
        else:
            self._apply_aloha_targets(targets)

    def _apply_franka_targets(self, targets: torch.Tensor) -> None:
        robot = self.scene["robot"]
        full = robot.data.joint_pos.torch.clone()
        servo = self.servo
        positive = servo.driver_ids + servo.spring_ids
        negative = servo.coupler_ids + servo.follower_ids
        angle = targets[:, 7:8]
        full[:, servo.arm_ids + positive + negative] = torch.cat(
            (
                targets[:, :7],
                angle.expand(-1, len(positive)),
                (-angle).expand(-1, len(negative)),
            ),
            dim=1,
        )
        robot.set_joint_position_target(full)

    def _apply_aloha_targets(self, targets: torch.Tensor) -> None:
        for offset, name in ((0, "robot_left"), (7, "robot_right")):
            robot = self.scene[name]
            servo = getattr(
                self.servo, "left" if offset == 0 else "right"
            )
            full = robot.data.joint_pos.torch.clone()
            arm = targets[:, offset : offset + 6]
            grip = targets[:, offset + 6 : offset + 7]
            fingers = grip.expand(-1, len(servo.finger_ids))
            full[:, servo.arm_ids + servo.finger_ids] = torch.cat(
                (arm, fingers), dim=1
            )
            robot.set_joint_position_target(full)

    def _read_franka_state(self) -> torch.Tensor:
        robot = self.scene["robot"]
        data = robot.data
        arm = self.servo.arm_ids
        driver = self.servo.driver_ids[:1]
        q = data.joint_pos.torch[:, arm + driver]
        qd = data.joint_vel.torch[:, arm]
        pose = data.body_link_pose_w.torch[:, self.servo.hand_id]
        tool = self.servo.tool.position(data.body_link_pose_w.torch)
        return torch.cat([q, qd, tool, pose[:, 3:7]], dim=-1)

    def _read_aloha_state(self) -> torch.Tensor:
        parts = []
        for name in ("robot_left", "robot_right"):
            robot = self.scene[name]
            data = robot.data
            servo = getattr(self.servo, name.removeprefix("robot_"))
            pose = data.body_link_pose_w.torch[:, servo.hand_id]
            tool = servo.tool.position(data.body_link_pose_w.torch)
            joints = servo.arm_ids + servo.finger_ids[:1]
            parts.extend(
                (
                    data.joint_pos.torch[:, joints],
                    data.joint_vel.torch[:, servo.arm_ids],
                    tool,
                    pose[:, 3:7],
                )
            )
        return torch.cat(parts, dim=-1)

    def _tactile_type(self) -> str:
        robot = str(getattr(self.cfg, "robot", "")).lower()
        if "xense" in robot:
            return "xense"
        if "gelsight" in robot:
            return "gelsight"
        return "none"

    def _read_tactile(self, name: str) -> torch.Tensor:
        if self.visual_tactile is None:
            raise ValueError(
                f"sensed group {name!r} is unavailable for "
                f"{self.task.task_id}"
            )
        rows = []
        model = self.sim.physics_manager.get_model()
        state = self.sim.physics_manager.get_state_0()
        for env_id, pad_forces in enumerate(self._force_rows()):
            read = self.visual_tactile.read(
                model,
                state,
                self.scene,
                force_n=max(pad_forces.values(), default=0.0),
                pad_forces=pad_forces or None,
                env_index=env_id,
            )
            rows.append(self._tactile_row(name, read))
        return torch.from_numpy(
            np.ascontiguousarray(np.stack(rows))
        ).to(self.device)

    def _force_rows(self) -> list[dict[str, float]]:
        if self.num_envs == 1:
            return [self._pad_forces_at(0, None)]
        forces = self._last_pad_forces
        if not forces:
            return [{} for _ in range(self.num_envs)]
        rows = torch.stack(tuple(forces.values()), dim=1).tolist()
        return [dict(zip(forces, row, strict=True)) for row in rows]

    def tactile_read(
        self,
        env_id: int = 0,
        *,
        force_n: float | None = None,
        pad_forces: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Returns the calibrated tactile snapshot for one world."""
        if self.visual_tactile is None:
            raise ValueError(
                f"tactile is unavailable for {self.task.task_id}"
            )
        index = int(env_id)
        pad_forces = self._pad_forces_at(index, pad_forces)
        peak = _peak_force(pad_forces, force_n)
        return self.visual_tactile.read(
            self.sim.physics_manager.get_model(),
            self.sim.physics_manager.get_state_0(),
            self.scene,
            force_n=peak,
            pad_forces=pad_forces or None,
            env_index=index,
        )

    def _pad_forces_at(
        self,
        env_id: int,
        pad_forces: dict[str, float] | None,
    ) -> dict[str, float]:
        if pad_forces is not None:
            return pad_forces
        return {
            key: float(values[env_id].item())
            for key, values in self._last_pad_forces.items()
        }

    def _tactile_row(self, name: str, read: dict[str, Any]) -> np.ndarray:
        if name == "tactile":
            return np.stack(
                (read["left"].frame.rgb, read["right"].frame.rgb)
            )
        return np.stack(
            (
                read["left"].diagnostics.depth_m[..., None],
                read["right"].diagnostics.depth_m[..., None],
            )
        )


def _peak_force(
    pad_forces: dict[str, float],
    force_n: float | None,
) -> float:
    if force_n is not None:
        return float(force_n)
    return max(pad_forces.values(), default=0.0)
