"""Privileged contact-pushing reference (docs/06-control §8)."""

import torch

from sensetwin.envs.controllers.cartesian import PoseServo
from sensetwin.robots.kinematics import orientation_error


class PushScriptedController:
    def __init__(self):
        self.reset()

    def reset(self, env_ids=None):
        self.servo = None
        self.tick = 0
        self.phase = "approach"
        self.last_phase = "unstarted"
        self.retreat = None

    @property
    def total_steps(self):
        return 750

    @property
    def finished(self):
        return False

    def act(self, env):
        if self.servo is None:
            self.servo = PoseServo(env, max_tool_step=0.004)
            self.rotation = torch.tensor(
                ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
                device=env.device,
            ).expand(env.num_envs, -1, -1)
            self.start = self.servo.position(env).clone()
            self.initial = env.scene["block"].data.root_link_pose_w.torch[:, :3].clone()
        self.tick += 1
        self.last_phase = self.phase
        block = env.scene["block"].data.root_link_pose_w.torch[:, :3]
        target = self.initial.clone()
        target[:, 1] -= 0.060
        target[:, 2] = env.scene.env_origins[:, 2] + 0.070
        if self.phase == "approach":
            target[:, 2] += 0.12
            target = self.start + (target - self.start) * min(self.tick / 90, 1)
            ready = ((self.servo.position(env) - target).norm(dim=1) < 0.005) & (
                orientation_error(self.servo.rotation(env), self.rotation).norm(dim=1)
                < 0.02
            )
            if self.tick >= 90 and bool(ready.all()):
                self.phase = "descend"
                self.tick = 0
        elif self.phase == "descend":
            target[:, 2] += 0.12 * max(1 - self.tick / 60, 0)
            if self.tick >= 60 and bool(
                ((self.servo.position(env) - target).norm(dim=1) < 0.003).all()
            ):
                self.phase = "push"
                self.tick = 0
        elif self.phase == "push":
            error = env._reference_pos_torch[:, 1] - block[:, 1]
            target[:, 0] = block[:, 0]
            target[:, 1] = block[:, 1] - 0.035 + error.clamp(0, 0.002)
            if bool((error < 0.004).all()):
                self.retreat = self.servo.position(env).clone()
                self.phase = "withdraw_settle"
        else:
            target = self.retreat.clone()
            target[:, 1] -= 0.08
            target[:, 2] += 0.12
        return self.servo.act(env, target, self.rotation, env.cfg.gripper_closed_q)
