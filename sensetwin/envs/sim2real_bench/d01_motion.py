"""Measured poses and physical contact observations for single-arm placement tasks."""

import os
from collections import Counter
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation
from .task_kit import obj_pos, obj_quat_xyzw


def pose(c, name):
    return obj_pos(c, name), Rotation.from_quat(obj_quat_xyzw(c, name))


def tcp(c):
    return c.servo.tool_pos()[0].detach().cpu().numpy().copy()


class Observation:
    """Read actual solver contacts at control frames; retain phase and diagnostic counters."""

    def __init__(self, c, bodies, groups):
        solver = c.sim.physics_manager._solver
        self.data = solver.mjw_data
        names = [solver.mj_model.geom(i).name or "" for i in range(solver.mj_model.ngeom)]
        self.names = names
        self.groups = {k: {i for i, n in enumerate(names) if pat in n} for k, pat in groups.items()}
        if any(not v for v in self.groups.values()):
            raise RuntimeError(f"Unresolved collision groups: {self.groups}; compiled geoms: {names}")
        self.geom = wp.to_torch(self.data.contact.geom)
        self.dist = wp.to_torch(self.data.contact.dist)
        self.bodies = bodies
        self.hits = Counter()
        self.frames = {}
        self.pairs = set()
        self.step = -1
        self.debug = lambda c: {}
        c.on_contact_substep = self.contact
        self.extra = lambda c: None
        c.observation = self
        c.on_post_physics = self.observe

    def touching(self, name1, name2):
        a, b = self.groups[name1], self.groups[name2]
        return any((i in a and j in b) or (j in a and i in b) for i, j in self.pairs)

    def contact(self, c, time):
        if c.step_idx != self.step:
            self.step = c.step_idx
            self.pairs.clear()
        n = int(self.data.nacon.numpy()[0])
        ids = self.geom[:n].cpu().numpy()
        self.pairs.update(map(tuple, ids[self.dist[:n].cpu().numpy() <= 0.0002].tolist()))

    def observe(self, c):
        first = c.phase not in self.frames
        self.frames.setdefault(c.phase, c.step_idx)
        self.extra(c)
        if os.getenv("D01_D04_TRACE") and (first or c.step_idx % 15 == 0):
            print(
                "TRACE",
                c.step_idx,
                c.phase,
                "tcp",
                tcp(c).round(3),
                [
                    (k, obj_pos(c, k).round(3).tolist(), obj_quat_xyzw(c, k).round(2).tolist())
                    for k in self.bodies
                ],
                dict(self.hits),
                self.debug(c),
                getattr(c.servo, "tracking", {}),
                flush=True,
            )


def placed_tcp(c, name, target, orientation):
    # Account for compliant pads by observing the current grasp displacement.
    p, r = pose(c, name)
    return np.asarray(target) + orientation.apply(r.inv().apply(tcp(c) - p))


class LimitedArm:
    """Bounded Cartesian resolved-rate control against the live FR3 Jacobian."""

    def __init__(self, ctx, *, direct_spline: bool = False):
        self.arm = ctx.servo
        self.direct_spline = bool(direct_spline)
        self.robot = self.arm.robot
        self.qids = self.arm.arm_ids

    def __getattr__(self, k):
        return getattr(self.arm, k)

    def command(
        self,
        position,
        rotation,
        half_width,
        *,
        max_tool_step=0.009,
        orientation_weight=0.5,
        symmetric_jaws=True,
        closing_weight=0.8,
        **kwargs,
    ):
        import torch
        from scipy.optimize import lsq_linear
        from sensetwin.robots.robotiq import angle_for_width
        from .servos import _gravity_offset_for_arm

        a = self.arm
        data = self.robot.data
        poses = data.body_link_pose_w.torch
        jac = data.body_link_jacobian_w.torch
        linear = a.tool.linear_jacobian(jac, self.qids, poses)[0].cpu().numpy()
        angular = a.tool.angular_jacobian(jac, self.qids)[0].cpu().numpy()
        q = data.joint_pos.torch[0, self.qids].cpu().numpy()
        lim = data.joint_pos_limits.torch[0, self.qids].cpu().numpy()
        current = Rotation.from_matrix(a.hand_rot()[0].cpu().numpy())
        target = Rotation.from_matrix(rotation.cpu().numpy().reshape(3, 3))
        delta = target * current.inv()
        if symmetric_jaws:
            other = target * Rotation.from_euler("z", np.pi) * current.inv()
            if other.magnitude() < delta.magnitude():
                delta = other
        dp = position.cpu().numpy().reshape(3) - a.tool_pos()[0].cpu().numpy()
        if os.getenv("D01_D04_TRACE"):
            margins = np.minimum(q - lim[:, 0], lim[:, 1] - q)
            self.tracking = {
                "tcp_error_mm": round(1000 * np.linalg.norm(dp), 1),
                "attitude_error_deg": round(np.rad2deg(delta.magnitude()), 1),
                "min_joint_margin": round(float(min(margins)), 3),
                "limiting_joint": int(np.argmin(margins)) + 1,
            }
        dist = float(np.linalg.norm(dp))
        ang_mag = float(delta.magnitude())
        if self.direct_spline:
            dp *= min(1.0, float(max_tool_step) / max(dist, 1e-8))
            dr = delta.as_rotvec() * min(1.0, 0.038 / max(ang_mag, 1e-8))
        else:
            pos_np = position.cpu().numpy().reshape(3)
            prev_pos = getattr(self, "_prev_target_pos", None)
            v_ref = float(np.linalg.norm(pos_np - prev_pos)) if prev_pos is not None else 0.0
            if v_ref > 0.022:
                v_ref = 0.0
            self._prev_target_pos = pos_np.copy()
            if v_ref > 1e-5:
                eff_tool_step = min(float(max_tool_step), max(0.0008, v_ref + dist * 0.65))
            else:
                eff_tool_step = min(float(max_tool_step), max(0.0006, dist * 0.34))
            dp *= min(1.0, eff_tool_step / max(dist, 1e-8))

            prev_rot = getattr(self, "_prev_target_rot", None)
            ang_ref = float((target * prev_rot.inv()).magnitude()) if prev_rot is not None else 0.0
            if ang_ref > 0.12:
                ang_ref = 0.0
            self._prev_target_rot = target
            if ang_ref > 1e-4:
                eff_rot_step = min(0.038, max(0.001, ang_ref + ang_mag * 0.65))
            else:
                eff_rot_step = min(0.038, max(0.001, ang_mag * 0.36))
            dr = delta.as_rotvec() * min(1.0, eff_rot_step / max(ang_mag, 1e-8))
        # Constrain all seven joints together with C1-smoothed lead feedforward (zero waypoint overshoot/snap).
        lead = a.lead[0].cpu().numpy()
        grav = _gravity_offset_for_arm(self.robot, self.qids)[0].cpu().numpy()
        lo = np.minimum(-1e-6, np.maximum(-0.038, (lim[:, 0] + 0.175 - q) / lead))
        hi = np.maximum(1e-6, np.minimum(0.038, (lim[:, 1] - 0.175 - q) / lead))
        weight = 0.22
        ns_q = getattr(self, "nullspace_q", None)
        if ns_q is None:
            ns_rhs = np.zeros(7)
        else:
            j_task = np.vstack((linear, angular * weight))
            p_null = np.eye(7) - j_task.T @ np.linalg.solve(j_task @ j_task.T + 1e-6 * np.eye(6), j_task)
            dq_ns = p_null @ np.clip(0.36 * (np.asarray(ns_q, dtype=np.float64) - q), -0.044, 0.044)
            ns_rhs = 0.024 * dq_ns
        matrix = np.vstack((linear, angular * weight, np.eye(7) * 0.024))
        rhs = np.r_[dp, dr * weight, ns_rhs]
        dq = lsq_linear(matrix, rhs, bounds=(lo, hi), method="bvls").x
        if getattr(self, "_dq_ema", None) is None or self._dq_ema.shape != dq.shape:
            self._dq_ema = np.zeros_like(dq)
        self._dq_ema = dq if self.direct_spline else (0.32 * self._dq_ema + 0.68 * dq)
        full = data.joint_pos.torch.clone()
        q_cmd = q + dq + (lead - 1.0) * self._dq_ema
        arm_goal = np.clip(q_cmd, lim[:, 0] + 0.175, lim[:, 1] - 0.175) + grav
        full[:, self.qids] = torch.as_tensor(arm_goal, dtype=full.dtype, device=full.device)
        target_hw = float(half_width)
        cur_hw = getattr(self, "_cmd_grip", None)
        if cur_hw is None or self.direct_spline:
            cur_hw = target_hw
        else:
            cur_hw = cur_hw + max(-0.0030, min(0.0150, target_hw - cur_hw))
        self._cmd_grip = cur_hw
        angle = float(angle_for_width(cur_hw))
        full[:, a.driver_ids] = angle
        self.robot.set_joint_position_target(full)

    def reset_filter(self, grip: float | None = None):
        self._dq_ema = None
        self._prev_target_pos = None
        self._prev_target_rot = None
        self._cmd_grip = float(grip) if grip is not None else None
