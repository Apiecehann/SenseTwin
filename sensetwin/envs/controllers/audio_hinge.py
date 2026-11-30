"""Grasp and follow the handle's passive revolute arc."""

import math
import torch
from sensetwin.envs.controllers.drawer import DrawerScriptedController
from sensetwin.envs.controllers.cartesian import PoseServo
from sensetwin.robots.kinematics import orientation_error


class AudioHingeController(DrawerScriptedController):
    def act(self, env):
        if self.servo is None:
            self.servo = PoseServo(env, max_tool_step=0.002)
            self.start = self.servo.position(env).clone()
            self.rotation = torch.tensor(
                ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0)), device=env.device
            )[None]
            self.centering = torch.zeros((env.num_envs, 3), device=env.device)
        self.tick += 1
        base = env.scene.env_origins + torch.tensor(
            env.cfg.scene.hinge.init_state.pos, device=env.device
        )
        hx, hy, _ = env.cfg.handle_offset
        target = env._reference_pos_torch.clone()
        target[:, 2] += 0.05
        width = env.cfg.gripper_open_q
        rotation = self.rotation
        if self.stage == "approach":
            target[:, 2] += 0.12
            target = self.start + (target - self.start) * min(self.tick / 100.0, 1.0)
            arrived = (self.servo.position(env) - target).norm(dim=1) < 0.005
            aligned = (
                orientation_error(self.servo.rotation(env), rotation).norm(dim=1) < 0.03
            )
            if self.tick >= 120 and bool((arrived & aligned).all()):
                self.stage, self.tick = "descend", 0
        elif self.stage == "descend":
            angle = env.scene["hinge"].data.joint_pos.torch[:, 0]
            target[:, 0] = base[:, 0] + hx * angle.cos() - hy * angle.sin()
            target[:, 1] = base[:, 1] + hx * angle.sin() + hy * angle.cos()
            target[:, 2] += 0.12 * max(0.0, 1 - self.tick / 100.0)
            if self.tick >= 120 and bool(
                ((self.servo.position(env) - target).norm(dim=1) < 0.005).all()
            ):
                self.stage, self.tick = "grasp", 0
        elif self.stage == "grasp":
            angle = env.scene["hinge"].data.joint_pos.torch[:, 0]
            target[:, 0] = base[:, 0] + hx * angle.cos() - hy * angle.sin()
            target[:, 1] = base[:, 1] + hx * angle.sin() + hy * angle.cos()
            force = env.jaw_forces()
            bias = ((force[:, 0] - force[:, 1]) * 0.00001).clamp(-0.0001, 0.0001)
            self.centering = (
                self.centering + bias[:, None] * self.rotation[:, :, 1]
            ).clamp(-0.008, 0.008)
            target += self.centering
            width = max(env.cfg.gripper_closed_q, width - self.tick * 0.0004)
            pad_ok = hasattr(env, "pad_presses") and bool((env.pad_presses() > 0.0002).all())
            if self.tick >= 100 and (bool((env.jaw_forces() > 0.5).all()) or pad_ok):
                self.stage, self.tick = "open", 0
        elif self.stage in ("open", "close"):
            width = env.cfg.gripper_closed_q
            self.travel = (
                min(self.travel + 0.004, 1.0)
                if self.stage == "open"
                else max(self.travel - 0.004, 0.005)
            )
            angle = -self.travel
            c, s = math.cos(angle), math.sin(angle)
            target[:, 0] = base[:, 0] + hx * c - hy * s
            target[:, 1] = base[:, 1] + hx * s + hy * c
            yaw = torch.tensor(
                ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)), device=env.device
            )[None]
            rotation = yaw @ self.rotation
            if self.stage == "open" and bool(env.opened.all()):
                self.stage, self.tick = "close", 0
            elif (
                self.stage == "close"
                and self.tick > 220
                and bool(
                    (env.scene["hinge"].data.joint_pos.torch[:, 0].abs() < 0.035).all()
                )
            ):
                self.stage, self.tick = "release", 0
        else:
            target[:, 2] += min(max(self.tick - 30, 0) * 0.002, 0.12)
        self.last_phase = self.stage
        return self.servo.act(env, target, rotation, width)
