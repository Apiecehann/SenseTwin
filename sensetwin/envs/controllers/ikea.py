"""Sequential top grasps and torque-carrying regrips (docs/06-control §7)."""

import math

import torch

from sensetwin.envs.controllers.cartesian import PoseServo, axial_grasp_target, grasp_surface_width, regrip_width, upright_grasp_target, wrist_near_limit
from sensetwin.envs.controllers.scripted import PickPlaceScriptedController
from sensetwin.robots.kinematics import orientation_error, quat_to_matrix


class _LegPick(PickPlaceScriptedController):
    def __init__(self, index):
        super().__init__(gravity_compensation=True)
        self.index = index

    def _object_positions(self, env, attribute):
        if attribute == "reference_slot":
            return env.leg_target(self.index)
        if attribute == "target_slot":
            return env.scene[f"leg_{self.index}"].data.root_link_pose_w.torch[:, :3]
        return super()._object_positions(env, attribute)

    def _object_rotations(self, env, attribute):
        if attribute == "target_slot":
            return quat_to_matrix(
                env.scene[f"leg_{self.index}"].data.root_link_pose_w.torch[:, 3:]
            )
        return super()._object_rotations(env, attribute)

    def _object_axis_point(self, env, attribute, height):
        if attribute == "target_slot":
            axis = self._object_rotations(env, attribute)[:, :, 2]
            return (
                self._object_positions(env, attribute)
                + axis * (height / axis[:, 2].clamp(min=0.2))[:, None]
            )
        return super()._object_axis_point(env, attribute, height)

    def _ensure_ready(self, env):
        fresh = self.tool is None
        super()._ensure_ready(env)
        if fresh:
            rotation = quat_to_matrix(
                env.scene["robot"].data.body_link_pose_w.torch[:, self.hand_body_id, 3:]
            )
            self._closing_axis = rotation[:, :, 0].clone()


class IkeaTableScriptedController:
    turn_direction = -1.0
    axial_press = 0.0003

    def __init__(self):
        self.reset()

    def reset(self, env_ids=None):
        self.index = 0
        self.pick = _LegPick(0)
        self.servo = None
        self.tick = 0
        self.release_ticks = 0
        self.alignment_ticks = 0
        self.regrip_ready_ticks = 0
        self.entry_position = None
        self.entry_rotation = None
        self.entry_height = None
        self.entry_hold_z = None
        self.entry_ticks = 0
        self.last_phase = "unstarted"
        self.releasing = False

    @property
    def total_steps(self):
        return 36000

    @property
    def finished(self):
        return self.index >= 4

    def act(self, env):
        env.active_leg.fill_(min(self.index, 3))
        if self.index >= 4:
            self.last_phase = "complete"
            return self.servo.act(
                env,
                self.release_position,
                self.release_rotation,
                env.cfg.gripper_open_q,
            )
        if self.servo is None and self.pick.phase != "release":
            action = self.pick.act(env)
            self.last_phase = f"leg_{self.index}_{self.pick.last_phase}"
            return action
        leg = env.scene[f"leg_{self.index}"].data.root_link_pose_w.torch
        if self.servo is None:
            self.servo = PoseServo(env, max_tool_step=0.002)
            self.rotation = self.servo.rotation(env).clone()
            self.offset = self.servo.position(env) - leg[:, :3]
            self.grasp_height = (self.offset * quat_to_matrix(leg[:, 3:])[:, :, 2]).sum(
                -1
            )
            self.entry_height = (
                env.leg_target(self.index)[:, 2] + env.cfg.place_z_offset
            )
            self.entry_position = self.servo.position(env).clone()
            self.entry_position[:, 2] += (self.entry_height - leg[:, 2]).clamp(min=0.0)
            self.entry_rotation = self.servo.rotation(env).clone()
            self.entry_hold_z = self.entry_position[:, 2].clone()
            self.entry_ticks = 0
        if bool(env.attached[:, self.index].all()) and not self.releasing:
            self.releasing = True
            self.release_position = self.servo.position(env).clone()
            self.release_rotation = self.servo.rotation(env).clone()
        if self.releasing:
            self.last_phase = f"leg_{self.index}_release"
            self.release_ticks += 1
            target = self.release_position.clone()
            target[:, 2] += min(max(self.release_ticks - 30, 0) * 0.002, 0.12)
            action = self.servo.act(
                env, target, self.release_rotation, env.cfg.gripper_open_q
            )
            if self.release_ticks >= 100:
                self.release_position = target
                self.index += 1
                if self.index < 4:
                    self.pick = _LegPick(self.index)
                    self.servo = None
                    self.tick = 0
                    self.release_ticks = 0
                    self.releasing = False
            return action
        if self.entry_position is not None:
            velocity = env.scene[f"leg_{self.index}"].data.root_com_vel_w.torch
            cleared = (leg[:, 2] >= self.entry_height - 0.001) & (
                velocity[:, 2].abs() < 0.01
            )
            self.entry_ticks = self.entry_ticks + 1 if bool(cleared.all()) else 0
            if self.entry_ticks < 10:
                self.last_phase = f"leg_{self.index}_clear_stud"
                return self.servo.act(
                    env,
                    self.entry_position,
                    self.entry_rotation,
                    env.cfg.gripper_closed_q,
                )
            self.entry_position = None
        tick = self.tick % 630
        if tick == 0:
            rotation = quat_to_matrix(leg[:, 3:])
            xy = env.leg_target(self.index)[:, :2]
            velocity = env.scene[f"leg_{self.index}"].data.root_com_vel_w.torch
            aligned = (
                (rotation[:, 2, 2] > math.cos(math.radians(0.5)))
                & ((leg[:, :2] - xy).norm(dim=-1) < 0.001)
                & (velocity[:, 3:].norm(dim=-1) < 0.02)
            )
            self.alignment_ticks = (
                self.alignment_ticks + 1 if bool(aligned.all()) else 0
            )
            if self.alignment_ticks < 10:
                self.last_phase = f"leg_{self.index}_align_thread"
                target, desired_rotation = upright_grasp_target(
                    self.servo,
                    env,
                    leg,
                    xy,
                    torch.atan2(rotation[:, 1, 0], rotation[:, 0, 0]),
                    0.0,
                )
                if self.entry_hold_z is not None:
                    target[:, 2] = self.entry_hold_z
                return self.servo.act(
                    env, target, desired_rotation, env.cfg.gripper_closed_q
                )
            self.alignment_ticks = 0
            self.entry_hold_z = None
        self.tick += 1
        if 15 < tick < 180 and wrist_near_limit(env):
            self.tick += 180 - tick
            tick = 180
        opened, closed = env.cfg.gripper_open_q, env.cfg.gripper_closed_q
        if tick == 0:
            r = quat_to_matrix(leg[:, 3:])
            self.turn_start_yaw = torch.atan2(r[:, 1, 0], r[:, 0, 0])
        if tick < 180:
            # Robotiq needs its faster ramp after the longer entry clearance.
            # Panda keeps its measured seating trajectory (0.7875 rad/s).
            ramp_ticks = {"panda": 160, "robotiq": 126}[env.robot_profile.gripper_kind]
            angle = self.turn_direction * 4.2 * min(tick / ramp_ticks, 1.0)
            width = closed
            press = self.axial_press
            phase = "twist"
        elif tick < 210:
            angle = self.turn_direction * 4.2
            width = opened
            press = 0.0
            phase = "release_regrip"
        elif tick < 370:
            angle = self.turn_direction * 4.2 * (1 - min((tick - 210) / 80, 1.0))
            width = opened
            press = 0.0
            phase = "unwind"
        else:
            angle = 0.0
            width = regrip_width(
                opened, closed, self.surface_width, tick - 370, free_step=0.001
            )
            press = 0.0
            phase = "regrip"
            if tick == 370:
                self.regrip_ready_ticks = 0
            ready = width <= closed + 1e-9 and bool((env.jaw_forces() > 2.0).all())
            self.regrip_ready_ticks = self.regrip_ready_ticks + 1 if ready else 0
            if self.regrip_ready_ticks >= 10:
                self.tick += (-self.tick) % 630
        self.last_phase = f"leg_{self.index}_{phase}"
        r = torch.tensor(
            (
                (math.cos(angle), -math.sin(angle), 0.0),
                (math.sin(angle), math.cos(angle), 0.0),
                (0.0, 0.0, 1.0),
            ),
            device=env.device,
            dtype=torch.float32,
        ).unsqueeze(0)
        offset = torch.einsum("nij,nj->ni", r, self.offset)
        target = leg[:, :3] + offset
        target[:, :2] = env.leg_target(self.index)[:, :2] + offset[:, :2]
        target[:, 2] -= press
        if tick == 180:
            self.surface_width = grasp_surface_width(env)
            self.unwind_position = self.servo.position(env).clone()
            self.unwind_rotation = self.servo.rotation(env).clone()
        desired_rotation = r @ self.rotation
        if tick < 180:
            target, desired_rotation = upright_grasp_target(
                self.servo,
                env,
                leg,
                env.leg_target(self.index)[:, :2],
                self.turn_start_yaw + angle,
                press,
            )
        if tick >= 210:
            target, desired_rotation = axial_grasp_target(
                leg, desired_rotation, self.grasp_height
            )
        if 180 <= tick < 210:
            target = self.unwind_position
            desired_rotation = self.unwind_rotation
        if 290 <= tick < 370:
            angular_error = orientation_error(
                self.servo.rotation(env), desired_rotation
            ).norm(dim=1)
            hand_speed = (
                env.scene["robot"]
                .data.body_com_vel_w.torch[:, env.ee_body_id, 3:]
                .norm(dim=1)
            )
            if bool(((angular_error < 0.025) & (hand_speed < 0.1)).all()):
                self.tick += 370 - tick - 1
        return self.servo.act(env, target, desired_rotation, width)
