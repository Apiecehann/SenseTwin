"""Robot joint commands for rolling, collision, release and loaded rotation."""

import math
import torch
from sensetwin.envs.controllers.cartesian import PoseServo, held_pose_target
from sensetwin.envs.controllers.push import PushScriptedController
from sensetwin.envs.controllers.scripted import PickPlaceScriptedController
from sensetwin.robots.kinematics import quat_to_matrix


class _SceneView:
    def __init__(self, scene):
        self.source = scene

    def __getitem__(self, name):
        return self.source["specimen" if name == "block" else name]

    def __getattr__(self, name):
        return getattr(self.source, name)


class _PushView:
    def __init__(self, env):
        self.env, self.scene = env, _SceneView(env.scene)

    def __getattr__(self, name):
        return getattr(self.env, name)


class AudioMotionController:
    def __init__(self):
        self.reset()

    def reset(self, env_ids=None):
        self.pick = PickPlaceScriptedController(gravity_compensation=True)
        self.push = PushScriptedController()
        self.servo = None
        self.phase = "align"
        self.last_phase = "unstarted"
        self.tick = 0
        self.press = 0.001
        self.yaw = 0.0
        self.supported_ticks = 0

    @property
    def total_steps(self):
        return 1350

    @property
    def finished(self):
        return False

    def transition(self, name):
        self.phase, self.tick = name, 0

    def act(self, env):
        mode = env.cfg.interaction
        if mode in ("roll", "collide"):
            action = self.push.act(_PushView(env))
            self.last_phase = self.push.last_phase
            return action
        if self.servo is None and self.pick.phase not in (
            "place",
            "release",
            "retreat",
        ):
            action = self.pick.act(env)
            self.last_phase = self.pick.last_phase
            return action
        if self.servo is None:
            self.servo = PoseServo(env, max_tool_step=0.003)
            self.height = (
                env.scene["specimen"].data.root_link_pose_w.torch[:, 2].clone()
            )
            self.grasp_offset = (
                self.servo.position(env)
                - env.scene["specimen"].data.root_link_pose_w.torch[:, :3]
            )
            self.grasp_rotation = self.servo.rotation(env).clone()
        self.tick += 1
        self.last_phase = self.phase
        body = env.scene["specimen"].data.root_link_pose_w.torch
        base = env.scene["support"].data.root_link_pose_w.torch
        goal = base[:, :3].clone()
        rest = base[:, 2] + 0.04
        goal[:, 2] = rest + 0.065
        if mode == "bounce":
            goal[:, 2] = rest + 0.20
        if mode == "roll_ramp":
            goal[:, 1] -= 0.10
            goal[:, 2] = env.scene.env_origins[:, 2] + 0.18
        if self.phase == "align":
            if bool(((body[:, :3] - goal).norm(dim=1) < 0.006).all()):
                self.height = body[:, 2].clone()
                if mode == "roll_ramp":
                    self.transition("lower_ramp")
                elif mode == "spin":
                    self.transition("descend")
                else:
                    self.hand = self.servo.position(env).clone()
                    self.hand_rotation = self.servo.rotation(env).clone()
                    self.transition("release")
        elif self.phase == "lower_ramp":
            # Place the sphere on the uphill end, accounting for the inclined
            # normal and its radius; do not drop it onto the ramp from above.
            local = torch.tensor((0., -.10, .035), device=env.device)
            resting = base[:, :3] + torch.einsum("bij,j->bi", quat_to_matrix(base[:, 3:]), local)
            self.height = torch.maximum(self.height - .001, resting[:, 2])
            goal = resting.clone()
            goal[:, 2] = self.height
            velocity = env.scene["specimen"].data.root_com_vel_w.torch
            supported = ((body[:, :3] - resting).norm(dim=1) < .008) & (env.normal_force > .05)
            supported &= velocity[:, :3].norm(dim=1) < .025
            self.supported_ticks = self.supported_ticks + 1 if bool(supported.all()) else 0
            if self.supported_ticks >= 8:
                self.hand = self.servo.position(env).clone()
                self.hand_rotation = self.servo.rotation(env).clone()
                self.transition("release")
        elif self.phase == "descend":
            self.height = torch.maximum(self.height - 0.0015, rest - 0.004)
            goal[:, 2] = self.height
            if bool((env.normal_force > 0.1).all()):
                self.transition("spin")
        elif self.phase == "spin":
            load = float(env.normal_force.mean())
            self.press = min(
                0.008,
                max(0.0, self.press + max(-0.0002, min(0.0002, (3 - load) * 0.00008))),
            )
            goal[:, 2] = rest - self.press
            self.yaw = 0.65 * math.sin(self.tick / 30.0)
            if self.tick >= 240 and bool((env.motion[:, 4] > 2.1).all()):
                self.transition("withdraw")
        elif self.phase == "withdraw":
            goal[:, 2] = rest + 0.10
        elif self.phase == "release":
            goal = self.hand.clone()
            delay = 20 if mode == "roll_ramp" else 0
            goal[:, 2] += min(max(self.tick - delay, 0) * 0.004, 0.18)
            return self.servo.act(env, goal, self.hand_rotation, env.cfg.gripper_open_q)
        if mode in ("bounce", "roll_ramp"):
            # A sphere has no controlled grasp orientation. Keep the wrist at
            # its grasp orientation instead of chasing the ball's free spin.
            return self.servo.act(
                env,
                goal + self.grasp_offset,
                self.grasp_rotation,
                env.cfg.gripper_closed_q,
            )
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        rotation = torch.tensor(
            ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)), device=env.device
        ).expand(env.num_envs, -1, -1)
        point, orientation = held_pose_target(self.servo, env, body, goal, rotation)
        return self.servo.act(env, point, orientation, env.cfg.gripper_closed_q)
