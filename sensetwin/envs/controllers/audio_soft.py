"""Joint-action references for material loading, release and recovery."""

import math
import torch
from sensetwin.envs.controllers.cartesian import PoseServo, held_pose_target
from sensetwin.envs.controllers.scripted import PickPlaceScriptedController
from sensetwin.robots.kinematics import quat_to_matrix
from sensetwin.sensors.tactile.backends.newton_audio_soft import CLIP_MODES, VOLUME_MODES


class AudioSoftController:
    def __init__(self):
        self.reset()

    def reset(self, env_ids=None):
        self.pick = PickPlaceScriptedController(gravity_compensation=True)
        self.servo = None
        self.tick = 0
        self.phase = "align"
        self.last_phase = "unstarted"
        self.press = 0.0
        self.twist_angle = 0.0

    @property
    def total_steps(self):
        return 1800

    @property
    def finished(self):
        return False

    def transition(self, name):
        self.phase, self.tick = name, 0

    def act(self, env):
        mode = env.cfg.interaction
        clip = mode in CLIP_MODES
        stop = (
            ("lift", "transport", "place", "release", "retreat")
            if clip
            else ("place", "release", "retreat")
        )
        if self.servo is None and self.pick.phase not in stop:
            action = self.pick.act(env)
            self.last_phase = self.pick.last_phase
            return action
        if self.servo is None:
            self.servo = PoseServo(env, max_tool_step=0.0015)
            self.start = (
                env.scene["specimen"].data.root_link_pose_w.torch[:, :3].clone()
            )
            self.height = self.start[:, 2].clone()
            if mode in ("soft_twist", "sheet_fold"):
                body = env.scene["specimen"].data.root_link_pose_w.torch
                inverse = quat_to_matrix(body[:, 3:]).transpose(1, 2)
                self.grasp_offset = torch.einsum(
                    "nij,nj->ni", inverse, self.servo.position(env) - body[:, :3]
                )
                self.grasp_rotation = inverse @ self.servo.rotation(env)
                self.transition("lift_clear" if mode == "soft_twist" else "fold_lift")
        self.tick += 1
        self.last_phase = self.phase
        body = env.scene["specimen"].data.root_link_pose_w.torch
        goal = self.start.clone()
        rotation = torch.eye(3, device=env.device)[None]
        if clip:
            t = min(self.tick / 180.0, 1.0)
            if mode == "soft_stretch":
                # Ramp the load up, hold, then return the same grip to rest.
                amplitude = (
                    min(t * 2, 1.0)
                    if self.tick < 240
                    else max(0.0, 1 - (self.tick - 240) / 180.0)
                )
                goal[:, 1] -= 0.055 * amplitude
            elif mode == "soft_twist":
                goal[:, 1] += 0.06
                goal[:, 2] += 0.13
                current = quat_to_matrix(body[:, 3:])
                measured_angle = torch.atan2(current[:, 0, 2], current[:, 0, 0])
                arrived = bool(((body[:, :3] - goal).norm(dim=1) < 0.015).all())
                aligned = bool(((measured_angle - self.twist_angle).abs() < 0.12).all())
                if self.phase == "lift_clear" and arrived:
                    self.transition("twist")
                elif self.phase == "twist":
                    if arrived and aligned:
                        self.twist_angle = min(0.85, self.twist_angle + 0.003)
                    if float(env.soft_metrics[0, 2]) > 0.6:
                        self.transition("hold_twist")
                elif self.phase == "hold_twist" and self.tick >= 60:
                    self.transition("untwist")
                elif self.phase == "untwist":
                    if aligned:
                        self.twist_angle = max(0.0, self.twist_angle - 0.003)
                    if self.twist_angle == 0.0 and aligned:
                        self.transition("return_edge")
                elif self.phase in ("return_edge", "lower"):
                    goal[:, 1] = self.start[:, 1]
                    if self.phase == "lower":
                        goal[:, 2] = self.start[:, 2]
                    elif bool(((body[:, :3] - goal).norm(dim=1) < 0.008).all()):
                        self.transition("lower")
                c, s = math.cos(self.twist_angle), math.sin(self.twist_angle)
                rotation = torch.tensor(
                    ((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c)), device=env.device
                )[None]
            elif mode == "sheet_fold":
                goal[:, 2] += 0.065
                if self.phase == "fold":
                    goal[:, 1] += 0.18
                elif self.phase == "lower":
                    goal[:, 2] = self.start[:, 2]
                arrived = bool(((body[:, :3] - goal).norm(dim=1) < 0.008).all())
                if arrived and self.phase == "fold_lift":
                    self.transition("fold")
                elif arrived and self.phase == "fold":
                    self.transition("unfold")
                elif arrived and self.phase == "unfold":
                    # Return the edge above the board before lowering it;
                    # dragging the clip through a folded pile can trap it.
                    self.transition("lower")
            elif mode == "sheet_drag":
                goal[:, 1] -= 0.12 * t
            elif mode == "peel":
                goal[:, 1] -= 0.055 * t
                goal[:, 2] += 0.20 * t
            elif mode == "tear":
                goal[:, 0] -= 0.09 * t
                goal[:, 2] += 0.13 * t
        else:
            goal[:, 0] = env.scene.env_origins[:, 0] + 0.5
            goal[:, 1] = env.scene.env_origins[:, 1] + 0.08
            if mode == "latch":
                goal[:, 1] = env.scene.env_origins[:, 1] + 0.04
            top = float(env.rest_particles[:, 2].max())
            rest = top + 0.03
            if mode == "wipe":
                rest = 0.063
            if self.phase == "align":
                goal[:, 2] = rest + 0.06
                if bool(((body[:, :3] - goal).norm(dim=1) < 0.007).all()):
                    self.height = body[:, 2].clone()
                    self.transition("descend")
            elif self.phase == "descend":
                depth = 0.027 if mode == "sheet_crumple" else 0.018
                self.height = torch.maximum(
                    self.height - 0.0006, torch.full_like(self.height, rest - depth)
                )
                goal[:, 2] = self.height
                if float(env.soft_metrics[0, 10]) > 0.1:
                    self.press = float(rest - self.height[0])
                    self.transition("load")
            elif self.phase == "load":
                load = float(env.soft_metrics[0, 10])
                depth = (
                    0.006
                    if mode == "wipe"
                    else (0.027 if mode == "sheet_crumple" else 0.022)
                )
                self.press = max(
                    0.0,
                    min(
                        depth,
                        self.press + max(-0.0001, min(0.0001, (1.5 - load) * 0.00004)),
                    ),
                )
                goal[:, 2] = rest - self.press
                if mode in ("wipe", "sheet_rub"):
                    goal[:, 1] += 0.045 * math.sin(self.tick / 35.0)
                if self.tick >= 360:
                    self.transition("withdraw")
            else:
                goal[:, 2] = rest + 0.10
        if mode in ("soft_twist", "sheet_fold"):
            point = goal + torch.einsum("nij,nj->ni", rotation, self.grasp_offset)
            orientation = rotation @ self.grasp_rotation
        else:
            point, orientation = held_pose_target(self.servo, env, body, goal, rotation)
        return self.servo.act(env, point, orientation, env.cfg.gripper_closed_q)
