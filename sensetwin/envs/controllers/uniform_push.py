"""Approach a block, then push it at one constant Cartesian speed."""

from __future__ import annotations

from typing import Any

import torch

from sensetwin.envs.controllers.cartesian import PoseServo
from sensetwin.robots.kinematics import orientation_error

PUSH_SPEED_M_S = 0.08
APPROACH_STEPS = 60
DESCEND_STEPS = 40
CLOSE_STEPS = 10
APPROACH_TOLERANCE_M = 0.012
DESCEND_TOLERANCE_M = 0.008
ORIENTATION_TOLERANCE_RAD = 0.02
PUSH_LEAD_SCALE = 1.045
PUSH_LEAD_START = 0.94
PUSH_LEAD_RAMP_STEPS = 10


class UniformPushController:
    """Translate the tool along world y at a fixed commanded speed."""

    def __init__(self) -> None:
        self.reset()

    def reset(self, env_ids: Any = None) -> None:
        self.servo = None
        self.phase = "approach"
        self.tick = 0
        self.push_target = None
        self.push_tick = 0

    def transition(self, phase: str) -> None:
        self.phase = phase
        self.tick = 0
        self.push_tick = 0

    def act(self, env: Any) -> torch.Tensor:
        self._initialize(env)
        if self.phase != "push":
            self.tick += 1
        phase = self.phase
        target = self._target(env)
        self.servo.gain = 1.0 if phase == "push" else 0.6
        self._velocity_feedforward(phase)
        self.servo.max_tool_step, width = self._command(env, phase)
        return self.servo.act(env, target, self.rotation, width)

    def _velocity_feedforward(self, phase: str) -> None:
        if phase != "push":
            self.servo.lead_scale = 1.0
            return
        self.push_tick += 1
        fraction = min(self.push_tick / PUSH_LEAD_RAMP_STEPS, 1.0)
        start = PUSH_LEAD_START
        self.servo.lead_scale = start + (PUSH_LEAD_SCALE - start) * fraction

    def _command(self, env: Any, phase: str) -> tuple[float, float]:
        max_step = 0.003 if phase == "push" else 0.008
        width = (
            env.cfg.gripper_open_q
            if phase in ("approach", "descend")
            else env.cfg.gripper_closed_q
        )
        return max_step, width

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
        handlers = {
            "approach": self._approach_target,
            "descend": self._descend_target,
            "close": self._close_target,
            "push": self._push_target,
        }
        return handlers[self.phase](env)

    def _ready(
        self, env: Any, target: torch.Tensor, tolerance: float
    ) -> bool:
        position_error = (self.servo.position(env) - target).norm(dim=1)
        rotation_error = orientation_error(
            self.servo.rotation(env), self.rotation
        ).norm(dim=1)
        arrived = (position_error < tolerance) & (
            rotation_error < ORIENTATION_TOLERANCE_RAD
        )
        return bool(arrived.all())

    def _approach_target(self, env: Any) -> torch.Tensor:
        fraction = min(self.tick / APPROACH_STEPS, 1.0)
        target = self.start + (self.above - self.start) * fraction
        if self.tick >= APPROACH_STEPS and self._ready(
            env, target, APPROACH_TOLERANCE_M
        ):
            self.transition("descend")
        return target

    def _descend_target(self, env: Any) -> torch.Tensor:
        fraction = min(self.tick / DESCEND_STEPS, 1.0)
        target = self.above + (self.pre - self.above) * fraction
        if self.tick >= DESCEND_STEPS and self._ready(
            env, target, DESCEND_TOLERANCE_M
        ):
            self.transition("close")
        return target

    def _close_target(self, env: Any) -> torch.Tensor:
        if self.tick >= CLOSE_STEPS:
            self.push_target = self.servo.position(env).clone()
            self.transition("push")
        return self.pre.clone()

    def _push_target(self, env: Any) -> torch.Tensor:
        if self.push_target is None:
            self.push_target = self.servo.position(env).clone()
        control_dt = float(env.cfg.sim.dt) * float(env.cfg.decimation)
        self.push_target[:, 1] += PUSH_SPEED_M_S * control_dt
        return self.push_target.clone()
