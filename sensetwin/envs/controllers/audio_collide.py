"""Short robot contact stroke followed by free collision (control section 8)."""

import torch

from sensetwin.envs.controllers.cartesian import PoseServo
from sensetwin.robots.kinematics import orientation_error


class AudioCollideController:
    def __init__(self):
        self.reset()

    def reset(self, env_ids=None):
        self.servo = None
        self.phase, self.last_phase, self.tick = "approach", "unstarted", 0

    @property
    def total_steps(self):
        return 900

    @property
    def finished(self):
        return False

    def transition(self, name):
        self.phase, self.tick = name, 0

    def act(self, env):
        if self.servo is None:
            self.servo = PoseServo(env, max_tool_step=0.004)
            self.rotation = torch.tensor(((0., 1., 0.), (1., 0., 0.), (0., 0., -1.)),
                                         device=env.device).expand(env.num_envs, -1, -1)
            self.start = self.servo.position(env).clone()
            self.initial = env.scene["specimen"].data.root_link_pose_w.torch[:, :3].clone()
        self.tick += 1
        self.last_phase = self.phase
        body = env.scene["specimen"].data.root_link_pose_w.torch[:, :3]
        target = self.initial.clone()
        target[:, 1] -= 0.060
        target[:, 2] = env.scene.env_origins[:, 2] + 0.070
        if self.phase == "approach":
            target[:, 2] += 0.12
            target = self.start + (target-self.start) * min(self.tick/75, 1)
            ready = (self.servo.position(env)-target).norm(dim=1) < 0.004
            ready &= orientation_error(self.servo.rotation(env), self.rotation).norm(dim=1) < 0.02
            if self.tick >= 75 and bool(ready.all()):
                self.transition("descend")
        elif self.phase == "descend":
            target[:, 2] += 0.12 * max(1-self.tick/50, 0)
            if self.tick >= 50 and bool(((self.servo.position(env)-target).norm(dim=1) < 0.003).all()):
                self.stroke = self.servo.position(env).clone()
                self.transition("accelerate")
        elif self.phase == "accelerate":
            self.servo.max_tool_step = 0.04
            target = self.stroke.clone()
            target[:, 1] += min(0.002 * self.tick ** 2, 0.20)
            if bool((body[:, 1] - self.initial[:, 1] > 0.065).all()):
                self.retreat = self.servo.position(env).clone()
                self.transition("withdraw_settle")
                target = self.retreat.clone()
                target[:, 1] -= 0.08
                target[:, 2] += 0.14
        else:
            self.servo.max_tool_step = 0.012
            target = self.retreat.clone()
            target[:, 1] -= 0.08
            target[:, 2] += 0.14
        return self.servo.act(env, target, self.rotation, env.cfg.gripper_closed_q)
