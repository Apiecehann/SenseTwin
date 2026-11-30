"""Contact-driven button press with a fixed passive spring rest (docs/06-control §8)."""

import torch
from sensetwin.envs.controllers.cartesian import PoseServo


class ButtonScriptedController:
    def __init__(self):
        self.reset()

    def reset(self, env_ids=None):
        self.servo = None
        self.tick = 0
        self.press_tick = 0
        self.withdraw = False
        self.last_phase = "unstarted"

    @property
    def total_steps(self):
        return 600

    @property
    def finished(self):
        return False

    def act(self, env):
        if self.servo is None:
            self.servo = PoseServo(env, max_tool_step=0.003)
            self.rotation = torch.tensor(
                ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, -1.0)), device=env.device
            ).expand(env.num_envs, -1, -1)
            self.start = self.servo.position(env).clone()
        target = env._reference_pos_torch.clone()
        # Panda finger origins sit above the contact tips; approach stays clear.
        target[:, 2] += 0.05
        t = self.tick
        self.tick += 1
        if t < 100:
            self.last_phase = "approach"
            target[:, 2] += 0.10
            target = self.start + (target - self.start) * min((t + 1) / 100, 1)
        elif not self.withdraw:
            self.last_phase = "press_hold"
            if bool((env.scene["button"].data.joint_pos.torch[:, 0] > -0.014).any()):
                self.press_tick += 1
            target[:, 2] += 0.10 - min(self.press_tick * 0.0007, 0.15)
            if bool(env.pressed.all()):
                self.withdraw = True
        else:
            self.last_phase = "withdraw_return"
            target[:, 2] += 0.13
        return self.servo.act(env, target, self.rotation, env.cfg.gripper_closed_q)
