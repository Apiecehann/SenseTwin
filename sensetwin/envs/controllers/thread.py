"""Contact-only forward, released hold, reverse and removal (docs/06-control §8)."""

from sensetwin.envs.controllers.ikea import IkeaTableScriptedController
from sensetwin.envs.controllers.cartesian import grasp_surface_width, regrip_width
from sensetwin.robots.kinematics import quat_to_matrix


class ThreadCycleScriptedController:
    def __init__(self):
        self.reset()

    def reset(self, env_ids=None):
        self.forward = IkeaTableScriptedController()
        self.reverse = None
        self.stage = "forward"
        self.tick = 0
        self.last_phase = "unstarted"

    @property
    def total_steps(self):
        return 7200

    @property
    def finished(self):
        return False

    def act(self, env):
        leg = env.scene["leg_0"].data.root_link_pose_w.torch
        if self.stage == "forward":
            if not bool(env.engaged.all()):
                action = self.forward.act(env)
                self.last_phase = "forward_" + self.forward.last_phase
                return action
            self.servo = self.forward.servo
            self.hold = self.servo.position(env).clone()
            self.rotation = self.servo.rotation(env).clone()
            self.surface = grasp_surface_width(env)
            self.stage = "released_hold"
            self.tick = 0
        self.tick += 1
        opened, closed = env.cfg.gripper_open_q, env.cfg.gripper_closed_q
        if self.stage == "released_hold":
            self.last_phase = self.stage
            width = min(opened, self.surface + self.tick * 0.0005)
            if bool(env.retained.all()):
                self.stage = "regrip"
                self.tick = 0
            return self.servo.act(env, self.hold, self.rotation, width)
        if self.stage == "regrip":
            self.last_phase = self.stage
            width = regrip_width(opened, closed, self.surface, self.tick)
            if (
                self.tick > 100
                and width <= closed
                and bool((env.jaw_forces() > 2).all())
            ):
                self.reverse = IkeaTableScriptedController()
                self.reverse.turn_direction = 1.0
                self.reverse.axial_press = -0.0003
                self.reverse.servo = self.servo
                self.reverse.rotation = self.servo.rotation(env).clone()
                self.reverse.offset = self.servo.position(env) - leg[:, :3]
                self.reverse.grasp_height = (
                    self.reverse.offset * quat_to_matrix(leg[:, 3:])[:, :, 2]
                ).sum(-1)
                self.stage = "reverse"
            return self.servo.act(env, self.hold, self.rotation, width)
        if self.stage == "reverse":
            delta = leg[:, :3] - env.leg_target(0)
            clear = (delta[:, 2] > 0.026) & (env.turns[:, 0] < env.entry_turn + 0.3)
            if not bool(clear.all()):
                action = self.reverse.act(env)
                self.last_phase = "reverse_" + self.reverse.last_phase
                return action
            self.stage = "withdraw"
            self.tick = 0
            self.hold = self.servo.position(env).clone()
            self.rotation = self.servo.rotation(env).clone()
        self.last_phase = "withdraw"
        target = self.hold.clone()
        target[:, 2] += min(self.tick * 0.002, 0.10)
        return self.servo.act(env, target, self.rotation, closed)
