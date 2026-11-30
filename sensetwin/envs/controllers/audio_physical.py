"""Robot-driven rigid audio interactions (docs/06-control §8)."""

import torch

from sensetwin.envs.controllers.cartesian import PoseServo, held_pose_target
from sensetwin.envs.controllers.scripted import PickPlaceScriptedController


class AudioPhysicalController:
    def __init__(self):
        self.reset()

    def reset(self, env_ids=None):
        self.pick = PickPlaceScriptedController(gravity_compensation=True)
        self.servo = None
        self.phase = "align"
        self.last_phase = "unstarted"
        self.tick = 0
        self.cycles = 0
        self.release = None
        self.press_offset = 0.001

    @property
    def total_steps(self):
        return 1350

    @property
    def finished(self):
        return False

    def transition(self, phase):
        self.phase, self.tick = phase, 0

    def act(self, env):
        # Stop before the ordinary placement: the specimen has been grasped,
        # lifted and transported by the same controller used by other tasks.
        if self.servo is None and self.pick.phase not in (
            "place",
            "release",
            "retreat",
        ):
            action = self.pick.act(env)
            self.last_phase = self.pick.last_phase
            return action
        body = env.scene["specimen"].data.root_link_pose_w.torch
        support = env.scene["support"].data.root_link_pose_w.torch
        if self.servo is None:
            self.servo = PoseServo(env, max_tool_step=0.003)
            self.height = body[:, 2].clone()
        self.tick += 1
        self.last_phase = self.phase
        goal = support[:, :3].clone()
        resting_z = (
            support[:, 2] + env.cfg.support_half_height + env.cfg.specimen_half_size
        )
        sliding = env.cfg.interaction in ("slide", "scrape")
        if sliding:
            goal[:, 1] -= 0.075
        goal[:, 2] = self.height
        if self.phase == "align":
            goal[:, 2] = resting_z + 0.065
            if bool(((body[:, :3] - goal).norm(dim=1) < 0.006).all()):
                self.height = body[:, 2].clone()
                self.transition("descend")
        elif self.phase == "descend":
            self.height = torch.maximum(
                self.height - 0.0015, resting_z - env.cfg.press_depth
            )
            goal[:, 2] = self.height
            if bool(env.contact.all()):
                if env.cfg.interaction == "place":
                    self.release = self.servo.position(env).clone()
                    self.release_rotation = self.servo.rotation(env).clone()
                    self.transition("release")
                else:
                    self.transition("slide" if sliding else "lift")
        elif self.phase == "lift":
            self.height = torch.minimum(self.height + 0.002, resting_z + 0.065)
            goal[:, 2] = self.height
            if bool((body[:, 2] > resting_z + 0.05).all()):
                self.cycles += 1
                self.transition(
                    "withdraw" if self.cycles >= env.cfg.required_impacts else "descend"
                )
        elif self.phase == "slide":
            # Move, hold still, then restart, with measured displacement scored by the task.
            cycle = self.tick % 360
            travel = min(cycle, 150) if cycle < 180 else max(0, 150 - (cycle - 180))
            goal[:, 1] += travel * 0.001
            load = float(env.normal_force.mean())
            self.press_offset = min(
                0.008,
                max(
                    -env.cfg.contact_tolerance,
                    self.press_offset
                    + max(-0.0002, min(0.0002, (3.0 - load) * 0.00008)),
                ),
            )
            goal[:, 2] = resting_z - self.press_offset
            if env.cfg.interaction == "scrape":
                goal[:, 2] = resting_z + env.cfg.surface_relief - env.cfg.press_depth
            if self.tick >= 180 and bool(
                (env.slide_distance >= env.cfg.minimum_slide + 0.02).all()
            ):
                self.final_xy = goal[:, :2].clone()
                self.transition("withdraw")
        elif self.phase == "release":
            goal = self.release.clone()
            goal[:, 2] += min(max(self.tick - 20, 0) * 0.002, 0.16)
            return self.servo.act(
                env, goal, self.release_rotation, env.cfg.gripper_open_q
            )
        elif self.phase == "withdraw":
            if sliding:
                goal[:, :2] = self.final_xy
            goal[:, 2] = resting_z + 0.10
        rotation = torch.eye(3, device=env.device).expand(env.num_envs, -1, -1)
        target, orientation = held_pose_target(self.servo, env, body, goal, rotation)
        return self.servo.act(env, target, orientation, env.cfg.gripper_closed_q)
