"""Knife grasp and seven measured cutting strokes (docs/06-control §7)."""

import torch

from sensetwin.envs.controllers.cartesian import PoseServo, held_pose_target
from sensetwin.envs.controllers.fruit_geometry import blade_frame, edge_target
from sensetwin.robots.kinematics import quat_to_matrix, orientation_error
from sensetwin.envs.fruit.geometry import HANDLE


class SliceFruitScriptedController:
    def __init__(self):
        self.reset()

    def reset(self, env_ids=None):
        self.servo = None
        self.tick = 0
        self.last_phase = "unstarted"
        self.offset = None
        self.slice_index = None
        self.stroke_tick = 0
        self.withdraw_tick = 0
        self.withdraw_pose = None
        self.done_tick = 0
        self.press_aim = None

    @property
    def total_steps(self):
        return 9000

    @property
    def finished(self):
        return self.done_tick >= 240

    def act(self, env):
        if self.servo is None:
            self.servo = PoseServo(env, max_tool_step=0.002)
            self.rotation = torch.tensor(
                ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, -1.0)), device=env.device
            ).unsqueeze(0)
            self.start = self.servo.position(env).clone()
        knife = env.scene["knife"].data.root_link_pose_w.torch
        grasp = knife[:, :3] + torch.einsum(
            "nij,j->ni",
            quat_to_matrix(knife[:, 3:]),
            torch.tensor(HANDLE, device=env.device),
        )
        grasp[:, 2] += 0.045
        t = self.tick
        self.tick += 1
        closed, opened = env.cfg.gripper_closed_q, env.cfg.gripper_open_q
        width = opened
        if t < 120:
            self.last_phase = "approach_handle"
            goal = grasp.clone()
            goal[:, 2] += 0.12
            target = self.start + (goal - self.start) * ((t + 1) / 120)
        elif t < 240:
            self.last_phase = "descend_handle"
            target = grasp.clone()
            target[:, 2] += 0.12 * (1 - (t - 120) / 120)
        elif t < 360:
            self.last_phase = "grasp_handle"
            target = grasp
            width = max(closed, opened - (t - 240) * 0.0004)
        elif t < 480:
            self.last_phase = "lift_knife"
            if self.offset is None:
                self.offset = self.servo.position(env) - knife[:, :3]
                self.lift_start = self.servo.position(env).clone()
            target = self.lift_start.clone()
            target[:, 2] += 0.15 * min((t - 360) / 100, 1.0)
            width = closed
        else:
            width = closed
            # Peel both tips before shortening the supported middle section.
            order = torch.tensor((0, 6, 1, 5, 2, 4, 3), device=env.device)
            pending = order[~env.cut.all(dim=0)[order]]
            index = int(pending[0]) if pending.numel() else 6
            if self.slice_index is None:
                self.slice_index = index
                self.stroke_tick = 0
            current = self.slice_index
            cut = bool(env.cut[:, current].all())
            if cut:
                if self.withdraw_pose is None:
                    self.withdraw_pose = knife.clone()
                self.withdraw_tick += 1
            edge_z = (
                knife[:, None, 2]
                + torch.einsum(
                    "nij,kj->nki", quat_to_matrix(knife[:, 3:]), env.edge_local
                )[:, :, 2]
            )
            clear = bool((edge_z.min(dim=1).values >= env.cfg.board_top + 0.075).all())
            if cut and clear and self.withdraw_tick >= 80 and pending.numel():
                self.slice_index = index
                self.stroke_tick = self.withdraw_tick = 0
                self.withdraw_pose = None
                current = index
                cut = False
            if self.stroke_tick == 0:
                self.press_aim = None
                normal = quat_to_matrix(
                    env.scene[f"piece_{current + 1}"].data.root_link_pose_w.torch[:, 3:]
                )[:, :, 0]
                self.knife_rotation = blade_frame(normal)
            phase = self.stroke_tick
            self.stroke_tick += 1
            aim = env.plane_aim(current)
            if 200 <= phase < 380:
                if self.press_aim is None:
                    self.press_aim = aim.clone()
                aim = self.press_aim
            if not pending.numel():
                self.done_tick += 1
            if cut or phase < 200 or phase >= 380:
                self.last_phase = f"slice_{current}_{'withdraw' if cut or phase >= 380 else 'approach'}"
                height = torch.full_like(aim[:, 2], 0.09)
            else:
                self.last_phase = f"slice_{current}_press"
                bottom = torch.maximum(
                    aim[:, 2] - 0.015,
                    torch.full_like(aim[:, 2], env.cfg.board_top + 0.001),
                )
                height = 0.09 + (bottom - aim[:, 2] - 0.09) * min(
                    (phase - 200) / 150, 1.0
                )
            if cut:
                # A detached piece must not steer an embedded blade sideways.
                target = self.withdraw_pose[:, :3].clone()
                target[:, 2] += 0.09 * min(self.withdraw_tick / 60, 1.0)
                desired_rotation = quat_to_matrix(self.withdraw_pose[:, 3:])
            else:
                target = edge_target(aim, self.knife_rotation, env.edge_local, height)
                desired_rotation = self.knife_rotation
            if not cut and phase == 199:
                arrived = (knife[:, :3] - target).norm(dim=1) < 0.006
                aligned = (
                    orientation_error(
                        quat_to_matrix(knife[:, 3:]), desired_rotation
                    ).norm(dim=1)
                    < 0.04
                )
                if not bool((arrived & aligned).all()):
                    self.stroke_tick = 199
            if not cut and self.stroke_tick >= 480:
                self.stroke_tick = 0
            target, self.rotation = held_pose_target(
                self.servo, env, knife, target, desired_rotation
            )
        # A timed approach can reach the descent window before the hand is
        # above the handle. Keep the endpoint until the measured pose arrives;
        # otherwise the descending fingers push the knife out of the grasp.
        if t in (119, 239):
            arrived = (self.servo.position(env) - target).norm(dim=1) < 0.006
            aligned = (
                orientation_error(self.servo.rotation(env), self.rotation).norm(dim=1)
                < 0.05
            )
            if not bool((arrived & aligned).all()):
                self.tick = t
        if t == 359 and not bool((env.jaw_forces() > 0.5).all()):
            self.tick = t
        if t == 479 and not bool((knife[:, 2] > 0.12).all()):
            self.tick = t
        return self.servo.act(env, target, self.rotation, width)
