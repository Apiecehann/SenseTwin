"""Physical grasp, vessel tilt, translation or submerged paddle motion."""

import math
import torch
from sensetwin.envs.controllers.cartesian import PoseServo, held_pose_target
from sensetwin.envs.controllers.scripted import PickPlaceScriptedController


class AudioContentsController:
    def __init__(self):
        self.reset()

    def reset(self, env_ids=None):
        self.pick = PickPlaceScriptedController(gravity_compensation=True)
        self.servo = None
        self.phase = "align"
        self.last_phase = "unstarted"
        self.tick = 0

    @property
    def total_steps(self):
        return 1800

    @property
    def finished(self):
        return False

    def act(self, env):
        mode = env.cfg.interaction
        stop = (
            ("lift", "transport", "place", "release", "retreat")
            if mode == "fill"
            else ("place", "release", "retreat")
        )
        if self.servo is None and self.pick.phase not in stop:
            action = self.pick.act(env)
            self.last_phase = self.pick.last_phase
            return action
        if self.servo is None:
            self.servo = PoseServo(
                env, max_tool_step=0.006 if mode == "shake" else 0.003
            )
            if mode == "fill":
                self.carry_xy = (
                    env.scene["specimen"].data.root_link_pose_w.torch[:, :2].clone()
                )
                self.phase = "raise"
        body = env.scene["specimen"].data.root_link_pose_w.torch
        goal = env.scene.env_origins + torch.tensor(
            (0.5, 0.06, 0.21), device=env.device
        )
        pour_sign = float(getattr(env.cfg, "pour_angle_sign", -1.0))
        if mode in ("pour", "fill"):
            # Put the lip over the receiver while pouring away from the palm.
            goal[:, 1] = env.scene.env_origins[:, 1] + 0.1 + 0.04 * pour_sign
        if mode == "granular_pour":
            # Let the pouring lip and the falling beads stay over the basin;
            # pouring from the generic carry height overshoots its far rim.
            goal[:, 1] = 0.0
            goal[:, 2] = 0.16
        if mode == "fill":
            goal[:, 2] = 0.34
            if self.phase == "raise":
                goal[:, :2] = self.carry_xy
        if mode == "stir":
            goal[:, 1] = 0.1
            goal[:, 2] = 0.078
        rotation = torch.eye(3, device=env.device)[None]
        self.tick += 1
        if self.phase == "raise":
            # The outlet tray is taller than the ordinary pick-place carry
            # height. Clear its rim before moving the source across it.
            if bool((body[:, 2] > 0.33).all()):
                self.phase, self.tick = "align", 0
        elif self.phase == "align":
            if bool(((body[:, :3] - goal).norm(dim=1) < 0.008).all()):
                self.phase, self.tick = "interact", 0
        else:
            if mode in ("pour", "fill", "granular_pour"):
                maximum = 2.15 if mode == "granular_pour" else 1.85
                angle = pour_sign * min(self.tick * 0.007, maximum)
                # Hold the downward mouth while grains clear the rim. A timed
                # reversal can throw a still-packed cluster out of the receiver.
                if self.tick > 420 and mode != "granular_pour":
                    angle = pour_sign * max(0.0, 1.85 - (self.tick - 420) * 0.007)
                c, s = math.cos(angle), math.sin(angle)
                rotation = torch.tensor(
                    ((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c)), device=env.device
                )[None]
            elif mode == "stir":
                if self.tick < 360:
                    goal[:, 0] += 0.035 * math.sin(self.tick / 25.0)
                    goal[:, 1] += 0.035 * math.cos(self.tick / 25.0)
                else:
                    goal[:, 2] = 0.23
            else:
                if self.tick < 360:
                    period = 7.0 if mode == "shake" else 14.0
                    goal[:, 0] += 0.06 * math.sin(self.tick / period)
                # After the strokes, return to the central pose and stop.
                # Acceptance measures the contents rather than this clock.
        self.last_phase = self.phase
        point, orientation = held_pose_target(self.servo, env, body, goal, rotation)
        return self.servo.act(env, point, orientation, env.cfg.gripper_closed_q)
