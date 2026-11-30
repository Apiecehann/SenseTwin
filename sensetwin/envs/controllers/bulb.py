"""Grasp, clockwise turns and open-hand regrips (docs/06-control §7)."""

import math

import torch

from sensetwin.envs.controllers.cartesian import PoseServo, axial_grasp_target, captured_upright_target, grasp_surface_width, regrip_width, wrist_near_limit
from sensetwin.envs.controllers.scripted import PickPlaceScriptedController
from sensetwin.robots.kinematics import orientation_error, quat_to_matrix


class BulbScriptedController:
    def __init__(self):
        self.reset()

    def reset(self, env_ids=None):
        self.pick = PickPlaceScriptedController(gravity_compensation=True)
        self.servo = None
        self.step_index = 0
        self.last_phase = "unstarted"
        self.release_ticks = 0
        self.release_rotation = None
        self.release_position = None

    @property
    def total_steps(self):
        return 14400

    @property
    def finished(self):
        return self.release_ticks >= 100

    def act(self, env):
        if env.cfg.meta.task_id not in ("SenseTwin-Bulb-v0", "OSL-Bulb-Warp-v0"):
            raise ValueError("bulb_scripted requires the bulb task")
        if self.servo is None and self.pick.phase != "release":
            action = self.pick.act(env)
            self.last_phase = self.pick.last_phase
            return action
        bulb = env.scene["bulb"].data.root_link_pose_w.torch
        socket = env.scene["socket"].data.root_link_pose_w.torch
        if self.servo is None:
            self.servo = PoseServo(env, max_tool_step=0.002)
            self.base_rotation = self.servo.rotation(env).clone()
        closed, opened = env.cfg.gripper_closed_q, env.cfg.gripper_open_q
        seated = (bulb[:, 2] - socket[:, 2] <= env.cfg.seat_z).all()
        turned = (env._thread_turn >= env.cfg.minimum_thread_turn).all()
        if self.release_position is None and bool(seated & turned):
            self.release_position = self.servo.position(env).clone()
            self.release_rotation = self.servo.rotation(env).clone()
            self.release_width = grasp_surface_width(env)
        if self.release_position is not None:
            self.last_phase = "release_and_retreat"
            self.release_ticks += 1
            target = self.release_position.clone()
            target[:, 2] += min(max(self.release_ticks - 50, 0) * 0.002, 0.08)
            width = min(opened, self.release_width + self.release_ticks * 0.0005)
            return self.servo.act(env, target, self.release_rotation, width)
        tick = self.step_index % 780
        self.step_index += 1
        if 15 < tick < 180 and wrist_near_limit(env):
            self.step_index += 180 - tick
            tick = 180
        if tick == 0:
            r = quat_to_matrix(bulb[:, 3:])
            self.turn_start_yaw = torch.atan2(r[:, 1, 0], r[:, 0, 0])
            inverse = r.transpose(1, 2)
            self.grasp_rotation = inverse @ self.servo.rotation(env)
            self.grasp_offset = torch.einsum(
                "nij,nj->ni", inverse, self.servo.position(env) - bulb[:, :3]
            )
        if tick < 180:
            self.last_phase = "twist"
            angle = -1.65 * min(tick / 160, 1.0)
            target, desired_rotation = captured_upright_target(
                bulb,
                socket[:, :2],
                self.turn_start_yaw + angle,
                self.grasp_offset,
                self.grasp_rotation,
                0.0003,
            )
            width = closed
        else:
            if tick == 180:
                self.surface_width = grasp_surface_width(env)
                self.open_ticks = 0
                self.unwind_position = self.servo.position(env).clone()
                self.unwind_rotation = self.servo.rotation(env).clone()
                self.return_position, self.return_rotation = axial_grasp_target(
                    bulb,
                    self.base_rotation,
                    torch.full_like(bulb[:, 2], env.cfg.grasp_z_offset),
                )
                self.return_hover_z = (
                    torch.maximum(
                        self.unwind_position[:, 2], self.return_position[:, 2]
                    )
                    + 0.08
                )
            width = opened
            if tick < 210:
                self.last_phase = "release_for_regrip"
                self.open_ticks += 1
                width = min(opened, self.surface_width + self.open_ticks * 0.0005)
                if tick == 209 and width < opened:
                    self.step_index -= 1
                target = self.unwind_position
                desired_rotation = self.unwind_rotation
            elif tick < 270:
                self.last_phase = "clear_bulb"
                target = self.unwind_position.clone()
                target[:, 2] += 0.08 * min((tick - 210 + 1) / 50, 1.0)
                desired_rotation = self.unwind_rotation
            elif tick < 430:
                if bool(
                    (
                        self.servo.position(env)[:, 2]
                        < self.unwind_position[:, 2] + 0.07
                    ).any()
                ):
                    self.step_index -= 1
                    target = self.unwind_position.clone()
                    target[:, 2] += 0.08
                    self.last_phase = "clear_bulb"
                    return self.servo.act(env, target, self.unwind_rotation, opened)
                self.last_phase = "unwind"
                target = self.return_position.clone()
                target[:, 2] = self.return_hover_z
                angle = -1.65 * (1 - (tick - 270) / 160)
                rotation = torch.tensor(
                    (
                        (math.cos(angle), -math.sin(angle), 0),
                        (math.sin(angle), math.cos(angle), 0),
                        (0, 0, 1),
                    ),
                    device=env.device,
                    dtype=torch.float32,
                ).unsqueeze(0)
                desired_rotation = rotation @ self.base_rotation
            elif tick < 500:
                if tick == 430:
                    self.return_position, self.return_rotation = axial_grasp_target(
                        bulb,
                        self.base_rotation,
                        torch.full_like(bulb[:, 2], env.cfg.grasp_z_offset),
                    )
                    self.return_hover_z = (
                        torch.maximum(
                            self.unwind_position[:, 2], self.return_position[:, 2]
                        )
                        + 0.08
                    )
                self.last_phase = "return_to_bulb"
                target = self.return_position.clone()
                fraction = min((tick - 430) / 60, 1.0)
                target[:, 2] = (
                    self.return_hover_z * (1 - fraction)
                    + self.return_position[:, 2] * fraction
                )
                desired_rotation = self.return_rotation
                if tick == 430 and self._return_error(env, target):
                    self.step_index -= 1
                    self.last_phase = "align_above_bulb"
            else:
                if tick == 500 and self._return_error(env, self.return_position):
                    self.step_index -= 1
                    self.last_phase = "return_to_bulb"
                    return self.servo.act(
                        env, self.return_position, self.return_rotation, opened
                    )
                self.last_phase = "regrip"
                target = self.return_position
                desired_rotation = self.return_rotation
                width = regrip_width(opened, closed, self.surface_width, tick - 500)
        return self.servo.act(env, target, desired_rotation, width)

    def _return_error(self, env, target):
        position = (self.servo.position(env) - target).norm(dim=-1)
        angle = orientation_error(self.servo.rotation(env), self.return_rotation).norm(
            dim=-1
        )
        return bool(((position > 0.002) | (angle > 0.02)).any())
