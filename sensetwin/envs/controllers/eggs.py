"""Sequential egg transport followed by a contact-driven lid push (docs/06-control §7)."""

import math

import torch

from sensetwin.envs.controllers.cartesian import PoseServo
from sensetwin.envs.controllers.scripted import PickPlaceScriptedController


class _EggPick(PickPlaceScriptedController):
    def _ensure_ready(self, env):
        super()._ensure_ready(env)
        self._wait_for_width = env.robot_profile.gripper_kind == "robotiq"

    def _gripper_channel(self, phase, env):
        if phase.until_grasped and self._wait_for_width:
            centre = self._object_positions(env, "target_slot")
            tool = self.tool.position(env.scene["robot"].data.body_link_pose_w.torch)
            error = (tool[:, :2] - centre[:, :2]).norm(dim=-1)
            # Source mesh radial extent is 21.0794 mm. Account for the measured
            # centring error before the first contact can report a force.
            near = self._gripper_width <= 0.0211 + error + 0.001
            self._touched = self._touched | near
        return super()._gripper_channel(phase, env)

    def _advance_if_done(self, phase, current):
        if phase.until_grasped and self._wait_for_width:
            closed = float(self.gripper_action.closed_width)
            if bool((self._gripper_width > closed + 1e-6).any()):
                self._phase_steps += 1
                return
        super()._advance_if_done(phase, current)

    def _object_positions(self, env, attribute):
        if attribute == "reference_slot":
            target = env.reference_reset_pos.clone()
            target[:, 2] -= env.cfg.place_z_offset
            return target
        return super()._object_positions(env, attribute)


class EggCartonScriptedController:
    def __init__(self):
        self.reset()

    def reset(self, env_ids=None):
        self.egg = 0
        self.pick = _EggPick(gravity_compensation=True)
        self.servo = None
        self.step_index = 0
        self.last_phase = "unstarted"

    @property
    def total_steps(self):
        return 2700

    @property
    def finished(self):
        return self.egg >= 3 and self.step_index >= 1140

    def act(self, env):
        if self.egg < 3:
            env.select_egg(self.egg)
            if not self.pick.finished:
                action = self.pick.act(env)
                self.last_phase = f"egg_{self.egg}_{self.pick.last_phase}"
                return action
            self.egg += 1
            self.pick = _EggPick(gravity_compensation=True)
            if self.egg < 3:
                return self.act(env)
        if self.servo is None:
            self.servo = PoseServo(env, max_tool_step=0.003)
            self.start = self.servo.position(env).clone()
            self.robotiq = env.robot_profile.gripper_kind == "robotiq"
            self.clearance_rotation = self.servo.rotation(env).clone()
            self.lid_normal_offset = 0.012 if self.robotiq else 0.038
            hand_axes = (
                ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, -1.0))
                if self.robotiq
                else ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0))
            )
            self.rotation = (
                torch.tensor(hand_axes, device=env.device)
                .unsqueeze(0)
                .expand(env.num_envs, -1, -1)
            )
        # The lid rotates about local X. Push its outside face along the closing
        # arc; only arm joints receive targets, the passive hinge receives contact.
        base = env.scene["carton"].data.body_link_pose_w.torch[
            :, env.carton_body_id, :3
        ]
        tick = self.step_index
        self.step_index += 1
        width = env.cfg.gripper_closed_q
        rotation = self.rotation
        if tick < 240:
            if self.robotiq:
                width = env.cfg.gripper_open_q
            clear = self.start.clone()
            clear[:, 2] = base[:, 2] + 0.28
            if tick < 120:
                self.last_phase = "clear_carton"
                target = self.start + (clear - self.start) * ((tick + 1) / 120)
                if self.robotiq:
                    rotation = self.clearance_rotation
                    if tick == 119 and bool(
                        (self.servo.position(env)[:, 2] < base[:, 2] + 0.27).any()
                    ):
                        self.step_index -= 1
            else:
                self.last_phase = "approach_lid"
                goal = base + torch.tensor((0.0, 0.22, 0.28), device=env.device)
                target = clear + (goal - clear) * ((tick - 120 + 1) / 120)
                if (
                    self.robotiq
                    and tick == 239
                    and bool(
                        ((self.servo.position(env) - goal).norm(dim=-1) > 0.01).any()
                    )
                ):
                    self.step_index -= 1
        elif tick < 420:
            self.last_phase = "reach_behind_lid"
            a = math.radians(env.cfg.lid_open_deg)
            outside = base + torch.tensor(
                (
                    0.0,
                    0.060 - 0.09 * math.cos(a) - 0.065 * math.sin(a),
                    0.046 - 0.09 * math.sin(a) + 0.065 * math.cos(a) + 0.045,
                ),
                device=env.device,
            )
            high = base + torch.tensor((0.0, 0.22, 0.28), device=env.device)
            target = high + (outside - high) * min((tick - 240 + 1) / 180, 1.0)
        elif tick < 1140:
            self.last_phase = "close_lid"
            actual = float(
                env.scene["carton"].data.joint_pos.torch[:, env.lid_joint_id].mean()
            )
            a = min(0.0, actual + 0.08)
            # Push the outside face. Both profiles' active pad centres lie
            # about 45 mm below their resolved tool point.
            radius = 0.09
            normal_offset = self.lid_normal_offset
            target = base + torch.tensor(
                (
                    0.0,
                    0.060 - radius * math.cos(a) - normal_offset * math.sin(a),
                    0.046 - radius * math.sin(a) + normal_offset * math.cos(a) + 0.045,
                ),
                device=env.device,
            )
        else:
            self.last_phase = "retreat"
            target = base + torch.tensor((0.0, -0.04, 0.17), device=env.device)
        return self.servo.act(env, target, rotation, width)
