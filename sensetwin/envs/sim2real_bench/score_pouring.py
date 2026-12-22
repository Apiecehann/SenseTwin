"""Observe the policy-driven pitcher and its continuum liquid."""

import math

import numpy as np
import torch

from sensetwin.robots.robotiq import width_for_angle
from sensetwin.sim.backends.newton_welds import relative_pose

from .aud01_observe import TARGET, observe, sample_turn
from .benchmark_scoring import Tracker
from .task_kit import obj_quat_xyzw, quat_up_z


def place(c, name, pose, velocity=(0.,) * 6):
    ids = torch.tensor([c.env_id], device=c.device)
    state = torch.tensor([pose], dtype=torch.float32, device=c.device)
    origins = getattr(c.scene, "env_origins", None)
    if origins is not None and not c.scripted:
        state[0, :3] += origins[c.env_id]
    entity = c.scene[name]
    entity.write_root_pose_to_sim_index(root_pose=state, env_ids=ids)
    speed = state.new_tensor([velocity])
    entity.write_root_velocity_to_sim_index(root_velocity=speed, env_ids=ids)
    return state


class MeasuredPinch:
    """Keep the measured grasp transform while both jaws remain closed."""

    def __init__(self, body, weld):
        self.body = body
        self.weld = weld
        self.held_width = None

    def update(self, c, pinch):
        if self.held_width is None and pinch <= .025:
            return False
        return self._measure(c)

    def _measure(self, c):
        arm = c.servo
        data = arm.robot.data
        angle = data.joint_pos.torch[c.env_id, arm.driver_ids[0]]
        width = width_for_angle(float(angle))
        if self.held_width is None:
            self._grasp(c, data, width)
        elif width > self.held_width + .003:
            c.task.weld_bank.set_enabled(
                self.weld, False, env_ids=[c.env_id]
            )
            self.held_width = None
            return True
        return False

    def _grasp(self, c, data, width):
        ids = [c.env_id]
        palm = data.body_link_pose_w.torch[ids, c.servo.hand_id]
        body = c.scene[self.body].data.root_link_pose_w.torch[ids]
        c.task.weld_bank.set_enabled(
            self.weld, True, env_ids=ids,
            relative_poses=relative_pose(palm, body),
        )
        self.held_width = width


class Pouring(Tracker):
    def __init__(self, c):
        from .aud01_pouring import start

        c.turn = None
        c.rim_clearance = math.inf
        c.release_up = None
        c.pinch_loads = []
        c.phase_frames = {}
        self.grasp = MeasuredPinch("kettle", "handle_grasp")
        start(c)

    def after(self, c):
        observe(c)
        sample_turn(c)
        volume = c.continuum_water.latest.cup_ml
        c.fill_fraction = float(np.clip(volume / TARGET, 0, 1))
        self._grasp_evidence(c)

    def _grasp_evidence(self, c):
        forces = [c.pair_forces.get(k, 0.) for k in (
            "left_handle", "right_handle",
        )]
        c.pinch_loads.append(forces)
        if self.grasp.update(c, min(forces)):
            c.release_up = quat_up_z(obj_quat_xyzw(c, "kettle"))
