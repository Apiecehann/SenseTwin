"""Handle grasp and contact-driven passive drawer cycle (docs/06-control §8)."""

import torch
from sensetwin.envs.controllers.cartesian import PoseServo
from sensetwin.robots.kinematics import orientation_error


class DrawerScriptedController:
    def __init__(self):
        self.reset()

    def reset(self, env_ids=None):
        self.servo = None
        self.tick = 0
        self.stage = "approach"
        self.last_phase = "unstarted"
        self.travel = 0.0

    @property
    def total_steps(self):
        return 900

    @property
    def finished(self):
        return False

    def act(self, env):
        if self.servo is None:
            self.servo = PoseServo(env, max_tool_step=0.003)
            self.start = self.servo.position(env).clone()
            self.rotation = torch.tensor(
                ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, -1.0)), device=env.device
            ).expand(env.num_envs, -1, -1)
        self.tick += 1
        target = env._reference_pos_torch.clone()
        target[:, 2] += 0.05
        width = env.cfg.gripper_open_q
        if self.stage == "approach":
            target[:, 2] += 0.12
            target = self.start + (target - self.start) * min(self.tick / 100, 1)
            aligned = (
                orientation_error(self.servo.rotation(env), self.rotation).norm(dim=1)
                < 0.02
            )
            arrived = (self.servo.position(env) - target).norm(dim=1) < 0.005
            if self.tick >= 100 and bool((aligned & arrived).all()):
                self.stage = "descend"
                self.tick = 0
        elif self.stage == "descend":
            target[:, 2] += 0.12 * max(1 - self.tick / 90, 0)
            if self.tick >= 110:
                self.stage = "grasp"
                self.tick = 0
        elif self.stage == "grasp":
            frac = min(self.tick / 100.0, 1.0)
            width = env.cfg.gripper_open_q + frac * (
                env.cfg.gripper_closed_q - env.cfg.gripper_open_q
            )
            presses = env.pad_presses() if hasattr(env, "pad_presses") else None
            gripped = (
                bool((presses > 0.0002).all())
                if presses is not None
                else bool((env.jaw_forces() > 1).all())
            )
            if self.tick >= 120 and gripped:
                self.stage = "open"
                self.tick = 0
        elif self.stage == "open":
            width = env.cfg.gripper_closed_q
            self.travel = min(self.travel + 0.001, 0.113)
            target[:, 0] -= self.travel
            if bool(env.opened.all()):
                self.stage = "close"
                self.tick = 0
        elif self.stage == "close":
            width = env.cfg.gripper_closed_q
            self.travel = max(self.travel - 0.001, 0.0015)
            target[:, 0] -= self.travel
            if self.tick > 120 and bool(
                (env.scene["drawer"].data.joint_pos.torch[:, 0].abs() < 0.0028).all()
            ):
                self.stage = "release"
                self.tick = 0
        else:
            target[:, 2] += min(max(self.tick - 30, 0) * 0.002, 0.12)
        self.last_phase = self.stage
        return self.servo.act(env, target, self.rotation, width)
