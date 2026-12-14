"""Approach a block, then push it at one constant Cartesian speed."""

from __future__ import annotations

from typing import Any

import torch

from sensetwin.envs.controllers.cartesian import PoseServo

PUSH_SPEED_M_S = 0.015
APPROACH_STEPS = 60
DESCEND_STEPS = 40
APPROACH_TOLERANCE_M = 0.012
DESCEND_TOLERANCE_M = 0.008


class UniformPushController:
    """Translate the tool along world y at a fixed commanded speed."""

    def __init__(self) -> None:
        self.reset()

    def reset(self, env_ids: Any = None) -> None:
        self.servo = None
        self.phase = "approach"
        self.tick = 0
        self.push_target = None

    def transition(self, phase: str) -> None:
        self.phase = phase
        self.tick = 0

    def act(self, env: Any) -> torch.Tensor:
        self._initialize(env)
        self.tick += 1
        target = self._target(env)
        self.servo.max_tool_step = (
            0.003 if self.phase == "push" else 0.008
        )
        return self.servo.act(
            env, target, self.rotation, env.cfg.gripper_closed_q
        )

    def _initialize(self, env: Any) -> None:
        if self.servo is not None:
            return
        self.servo = PoseServo(env, max_tool_step=0.008)
        self.rotation = torch.tensor(
            ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
            device=env.device,
        ).expand(env.num_envs, -1, -1)
        self.start = self.servo.position(env).clone()
        block = env.scene["specimen"].data.root_link_pose_w.torch
        self.above = block[:, :3].clone()
        self.above[:, 1] -= 0.075
        self.above[:, 2] = env.scene.env_origins[:, 2] + 0.12
        self.pre = block[:, :3].clone()
        self.pre[:, 1] -= 0.060
        self.pre[:, 2] = env.scene.env_origins[:, 2] + 0.070

    def _target(self, env: Any) -> torch.Tensor:
        if self.phase == "approach":
            return self._approach_target(env)
        if self.phase == "descend":
            return self._descend_target(env)
        return self._push_target(env)

    def _approach_target(self, env: Any) -> torch.Tensor:
        fraction = min(self.tick / APPROACH_STEPS, 1.0)
        target = self.start + (self.above - self.start) * fraction
        error = (self.servo.position(env) - target).norm(dim=1).max()
        if self.tick >= APPROACH_STEPS and bool(error < APPROACH_TOLERANCE_M):
            self.transition("descend")
        return target

    def _descend_target(self, env: Any) -> torch.Tensor:
        fraction = min(self.tick / DESCEND_STEPS, 1.0)
        target = self.above + (self.pre - self.above) * fraction
        error = (self.servo.position(env) - target).norm(dim=1).max()
        if self.tick >= DESCEND_STEPS and bool(error < DESCEND_TOLERANCE_M):
            self.push_target = self.servo.position(env).clone()
            self.transition("push")
        return target

    def _push_target(self, env: Any) -> torch.Tensor:
        if self.push_target is None:
            self.push_target = self.servo.position(env).clone()
        control_dt = float(env.cfg.sim.dt) * float(env.cfg.decimation)
        self.push_target[:, 1] += PUSH_SPEED_M_S * control_dt
        return self.push_target.clone()
