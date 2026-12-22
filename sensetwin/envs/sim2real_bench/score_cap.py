"""Bottle seal torque, thread travel and loaded carry evidence."""

import math
import numpy as np
from sensetwin.sim.backends.newton_pair_force import PairNormalForce
from sensetwin.sim.backends.newton_welds import relative_pose
from .benchmark_scoring import Tracker
from .tac06_contacts import normals, pad_resultant, pad_monitors, tool
from .task_kit import obj_pos, obj_quat_xyzw, quat_up_z, quat_rotate_vec
from .tac_08_bimanual_bottle_cap import PARK, PITCH


def relative(c):
    return relative_pose(
        *(
            c.scene[k].data.root_link_pose_w.torch[[c.env_id]]
            for k in ("jar", "cap")
        )
    )


class Cap(Tracker):
    def __init__(self, c):
        pad_monitors(
            c,
            (
                "/SaltBottle/Collision/FilledVolume",
                "/WhiteClosure/Collision/",
            ),
        )
        self.thread = PairNormalForce(
            c.sim.physics_manager,
            ("/SaltBottle/Collision/Male",),
            ("/WhiteClosure/Collision/Female",),
            c.scene.num_envs,
            c.device,
        )
        pose = relative(c)
        c.task.weld_bank.set_enabled(
            "screw", True, env_ids=[c.env_id], relative_poses=pose
        )
        self.height = pose[0, 2].item()
        c.breakaway_target = c.ep_spec.params.get("breakaway_nm", 0.100)
        c.turns_required = c.ep_spec.params.get("turns_to_free", 2.1)
        c.base_start = obj_pos(c, "jar")
        c.cap_angle = c.max_rise = c.max_body_drift = c.max_clamped_slip = (
            0.0
        )
        c.max_axis_error = c.max_radial_error = c.max_tilt = (
            c.max_flank_load
        ) = 0.0
        c.carry_tilt_deg = c.carry_shift_m = 0.0
        c.break_load = c.exit_load = None
        c.broken = c.free = c.lift_clear = c.lost_grip = False
        c.max_torque = c.max_left = c.max_right = 0.0
        self.previous = self.stroke = self.grasp = None
        self.placed = False

    def after(self, c):
        pad_resultant(c, "left")
        _, torque = pad_resultant(c, "right", torque_body="cap")
        left, right = min(normals(c, "left")), min(normals(c, "right"))
        c.max_torque = max(c.max_torque, torque)
        c.max_left, c.max_right = (
            max(c.max_left, left),
            max(c.max_right, right),
        )
        rel = relative(c)[0].detach().cpu().numpy()
        drift = float(np.linalg.norm(obj_pos(c, "jar") - c.base_start))
        c.max_body_drift = max(c.max_body_drift, drift)
        if not c.free:
            self.turn(c, rel, left, right, torque)
            self.slip(c, right)
        if c.free and not self.placed:
            self.carry(c, rel, right)

    def turn(self, c, rel, left, right, torque):
        angle = 2 * math.atan2(float(rel[5]), float(rel[6]))
        if self.previous is not None:
            c.cap_angle += math.remainder(angle - self.previous, math.tau)
        self.previous = angle
        rise = float(rel[2]) - self.height
        c.max_rise = max(c.max_rise, rise)
        self.breakaway(c, rel, rise, left, right, torque)
        self.exit(c, rise, right, torque)

    def breakaway(self, c, rel, rise, left, right, torque):
        if c.broken:
            self.thread_load(c, rel, rise)
        elif all((torque >= c.breakaway_target, min(left, right) > 1.0)):
            c.broken, c.break_load = True, torque
            c.task.weld_bank.set_enabled("screw", False, env_ids=[c.env_id])

    def exit(self, c, rise, right, torque):
        if all(
            (
                c.broken,
                c.cap_angle >= math.tau * c.turns_required,
                rise >= PITCH * c.turns_required - 0.0006,
                right > 1.0,
            )
        ):
            c.exit_load = torque
            c.free = True

    def thread_load(self, c, rel, rise):
        eccentricity = float(np.linalg.norm(rel[:2]))
        pitch_error = abs(rise - PITCH * c.cap_angle / math.tau)
        tilt = math.degrees(
            math.acos(np.clip(quat_up_z(rel[3:]), -1.0, 1.0))
        )
        c.max_radial_error = max(c.max_radial_error, eccentricity)
        c.max_axis_error = max(c.max_axis_error, pitch_error)
        c.max_tilt = max(c.max_tilt, tilt)
        flank = self.thread.read()[c.env_id].item()
        c.max_flank_load = max(c.max_flank_load, flank)

    def slip(self, c, right):
        if right <= 1.0:
            self.stroke = None
            return
        wrist = (
            c.servo.right.hand_rot()[c.env_id, :, 1].detach().cpu().numpy()
        )
        q = obj_quat_xyzw(c, "jar")
        jaw = math.atan2(wrist[1], wrist[0]) - 2 * math.atan2(q[2], q[3])
        if self.stroke is None:
            self.stroke = jaw - c.cap_angle
        gap = math.remainder(jaw - c.cap_angle - self.stroke, math.tau)
        c.max_clamped_slip = max(c.max_clamped_slip, abs(gap))

    def carry(self, c, rel, right):
        cap = obj_pos(c, "cap")
        self.relative_grip(c, cap)
        if rel[2] > 0.143 and right > 1.0:
            c.lift_clear = True
        if c.lift_clear and right < 0.15:
            gap = np.linalg.norm(cap[:2] - c.base_start[:2] - PARK[:2])
            self.placed = all((gap < 0.018, abs(cap[2]) < 0.005))
            c.lost_grip |= not self.placed

    def relative_grip(self, c, cap):
        wrist = c.servo.right.hand_rot()[c.env_id].detach().cpu().numpy()
        offset = wrist.T @ (cap - tool(c, "right"))
        q = obj_quat_xyzw(c, "cap")
        vertical = wrist.T @ quat_rotate_vec(q, (0, 0, 1))
        if self.grasp is None:
            self.grasp = offset, vertical
        shift = float(np.linalg.norm(offset - self.grasp[0]))
        angle = math.degrees(
            math.acos(np.clip(vertical @ self.grasp[1], -1.0, 1.0))
        )
        c.carry_shift_m = max(c.carry_shift_m, shift)
        c.carry_tilt_deg = max(c.carry_tilt_deg, angle)
