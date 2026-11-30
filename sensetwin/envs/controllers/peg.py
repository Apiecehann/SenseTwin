"""Measured peg alignment and slow insertion (docs/06-control §8)."""

import torch
from sensetwin.envs.controllers.cartesian import PoseServo, held_pose_target
from sensetwin.envs.controllers.scripted import PickPlaceScriptedController


class PegScriptedController:
    def __init__(self):
        self.reset()

    def reset(self, env_ids=None):
        self.pick = PickPlaceScriptedController(gravity_compensation=True)
        self.servo = None
        self.tick = 0
        self.align_ticks = 0
        self.release_ticks = 0
        self.last_phase = "unstarted"

    @property
    def total_steps(self):
        return 1350

    @property
    def finished(self):
        return False

    def act(self, env):
        if self.servo is None and self.pick.phase != "release":
            action = self.pick.act(env)
            self.last_phase = self.pick.last_phase
            return action
        peg = env.scene["peg"].data.root_link_pose_w.torch
        socket = env.scene["socket"].data.root_link_pose_w.torch
        if self.servo is None:
            self.servo = PoseServo(env, max_tool_step=0.002)
            self.entry_z = peg[:, 2].clone()
        identity = torch.eye(3, device=env.device).expand(env.num_envs, -1, -1)
        goal = socket[:, :3].clone()
        goal[:, 2] = self.entry_z
        self.tick += 1
        error = (peg[:, :2] - socket[:, :2]).norm(dim=1)
        if self.release_ticks or bool(
            ((peg[:, 2] - socket[:, 2]) < env.cfg.seat_z + 0.001).all()
        ):
            if not self.release_ticks:
                self.release_position = self.servo.position(env).clone()
                self.release_rotation = self.servo.rotation(env).clone()
            self.release_ticks += 1
            self.last_phase = "release_withdraw"
            target = self.release_position.clone()
            target[:, 2] += min(max(self.release_ticks - 30, 0) * 0.002, 0.12)
            return self.servo.act(
                env, target, self.release_rotation, env.cfg.gripper_open_q
            )
        if self.align_ticks < 20:
            self.last_phase = "align"
            self.align_ticks = (
                self.align_ticks + 1 if bool((error < 0.0006).all()) else 0
            )
        else:
            self.last_phase = "insert"
            self.entry_z = torch.maximum(
                self.entry_z - 0.0003, socket[:, 2] + env.cfg.seat_z - 0.0005
            )
            goal[:, 2] = self.entry_z
        target, rotation = held_pose_target(self.servo, env, peg, goal, identity)
        return self.servo.act(env, target, rotation, env.cfg.gripper_closed_q)
