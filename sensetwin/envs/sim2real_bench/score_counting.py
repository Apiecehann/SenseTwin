"""Observe loaded jar kinematics and release packed pills by measured tilt."""

import math

import numpy as np
from scipy.spatial.transform import Rotation

from sensetwin.sim.backends.newton_welds import relative_pose

from .aud01_props import visual_hulls
from .aud02_controller import _cup_contact
from .aud02_wrist import jar_lip, wrist_model
from .benchmark_scoring import Tracker
from .score_pouring import MeasuredPinch, place
from .task_kit import obj_pos, obj_quat_xyzw, quat_rotate_vec, quat_up_z


def pack(c):
    bottle = c.scene["pill_bottle"].data.root_link_pose_w.torch
    q = obj_quat_xyzw(c, "pill_bottle")
    rot = Rotation.from_quat(q)
    origin = obj_pos(c, "pill_bottle")
    for i in range(6):
        a = i * math.pi / 3
        offset = [.0124 * math.cos(a), .0124 * math.sin(a), .0745]
        pos = origin + rot.apply(offset)
        pill = place(c, f"pill_{i}", [*pos, *q])
        local = relative_pose(bottle[[c.env_id]], pill)
        c.task.weld_bank.set_enabled(
            f"packed_{i}", True, env_ids=[c.env_id], relative_poses=local
        )


def low_lip(c):
    axis = quat_rotate_vec(obj_quat_xyzw(c, "pill_bottle"), (0, 0, 1))
    return jar_lip(obj_pos(c, "pill_bottle"), axis)


def _unjam(c, up):
    if up > .20:
        c.pack_ready = True
    available = set(range(6)) - c.unpacked
    if not all((c.pack_ready, up <= -.37, available)):
        return
    lip = low_lip(c)
    offset = lip - obj_pos(c, "steel_cup")
    c.release_lips.append(offset.round(4).tolist())
    i = min(sorted(available),
            key=lambda j: np.linalg.norm(obj_pos(c, f"pill_{j}") - lip))
    c.task.weld_bank.set_enabled(f"packed_{i}", False, env_ids=[c.env_id])
    c.pack_ready = False
    c.achieved_tips.append(round(float(up), 3))
    c.unpacked.add(i)
    c.release_times.append(round(c.time_s, 4))


def _hear(c, i):
    pos = obj_pos(c, f"pill_{i}") - obj_pos(c, "steel_cup")
    if _cup_contact(c, i, pos):
        c.counted.add(i)
        c.emit(.00085 * 9.81 * .07, f"capsule_{i}_steel")
        c.impact_times.append(round(c.time_s, 4))


def _clearance(c, shells):
    links = c.servo.robot.data.body_link_pose_w.torch
    poses = links[c.env_id, [i for i, _ in shells]].cpu().numpy()
    vertical = Rotation.from_quat(poses[:, 3:]).as_matrix()[:, 2, :]
    low = min(float((points @ axis).min() + pose[2])
              for (_, points), axis, pose in zip(shells, vertical, poses))
    low -= float(c.scene.env_origins[c.env_id, 2])
    c.clearance[c.phase] = min(low, c.clearance.get(c.phase, math.inf))


class Counting(Tracker):
    def __init__(self, c):
        pack(c)
        c.wrist_diagnostics = {}
        c.planned_up = c.planned_lip = None
        c.bilateral_load = 0.
        c.min_jar_up = 1.
        c.target = c.ep_spec.params.get("n_target", 3)
        c.clearance = {}
        c.dosing_joints = []
        c.tracking_error = np.zeros(2)
        c.counted = set()
        c.impact_times = []
        c.release_lips = []
        c.unpacked = set()
        c.pack_ready = True
        c.achieved_tips = []
        c.release_times = []
        robot = c.servo.robot
        names = tuple(f"fr3_link{i}" for i in (4, 5, 6, 7))
        hulls = visual_hulls(robot.cfg.spawn.usd_path, names)
        self.shells = [(robot.body_names.index(n), hulls[n]) for n in names]
        self.predict = None
        self.grasp = MeasuredPinch("pill_bottle", "jar_pinch")

    def contact(self, c, time):
        _clearance(c, self.shells)
        up = quat_up_z(obj_quat_xyzw(c, "pill_bottle"))
        if up > .20:
            return
        if self.predict is None:
            self.predict, _ = wrist_model(c, self.shells)
        joints = c.servo.robot.data.joint_pos.torch
        q = joints[c.env_id, c.servo.arm_ids].cpu().numpy()
        c.dosing_joints.append(q.copy())
        axis, lip, _ = self.predict(q)
        error = [abs(axis[2] - up), np.linalg.norm(low_lip(c) - lip)]
        c.tracking_error = np.maximum(c.tracking_error, error)

    def after(self, c):
        up = quat_up_z(obj_quat_xyzw(c, "pill_bottle"))
        c.min_jar_up = min(c.min_jar_up, up)
        pinch = min(c.pair_forces.get(k, 0.)
                    for k in ("left_jar", "right_jar"))
        c.bilateral_load = max(c.bilateral_load, pinch)
        self.grasp.update(c, pinch)
        _unjam(c, up)
        for i in sorted(c.unpacked - c.counted):
            _hear(c, i)

    def result(self, c):
        if not c.dosing_joints:
            return False, {"released": len(c.unpacked), "dosing": False}
        return super().result(c)
