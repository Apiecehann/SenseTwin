"""Control-rate kinematics and ready/contact audit for scripted Bench episodes."""
from __future__ import annotations

import numpy as np

from .inter_arm import InterArmGate


class _Kinematics:
    """Sample measured arm joints and calibrated world TCPs at the control rate."""

    def __init__(self, servo, mode, dt):
        self.dt = dt
        self.arms = [servo] if mode == "franka_robotiq" else [servo.left, servo.right]
        self.limits = np.concatenate([
            a.robot.data.joint_pos_limits.torch[0, a.arm_ids].cpu().numpy() for a in self.arms
        ])
        self.q, self.tcp, self.phases = [], [], []

    def sample(self, phase):
        self.tcp.append(np.stack([a.tool_pos()[0].detach().cpu().numpy() for a in self.arms]))
        self.q.append(np.concatenate([
            a.robot.data.joint_pos.torch[0, a.arm_ids].detach().cpu().numpy() for a in self.arms
        ]))
        self.phases.append(phase)

    def metrics(self):
        q = np.asarray(self.q, dtype=np.float64)
        tcp = np.asarray(self.tcp, dtype=np.float64)
        path = np.linalg.norm(np.diff(tcp, axis=0), axis=2).sum(axis=0)
        dq = np.diff(q, axis=0)
        v = np.abs(dq) / self.dt
        margin = np.minimum(q - self.limits[:, 0], self.limits[:, 1] - q)
        mi, mj = np.unravel_index(np.argmin(margin), margin.shape)
        vi, vj = np.unravel_index(np.argmax(v), v.shape) if v.size else (0, 0)
        return {
            "max_tcp_z_m": float(tcp[:, :, 2].max()),
            "min_tcp_z_m": float(tcp[:, :, 2].min()),
            "tcp_path_length_m": float(path.max()),
            "max_joint_span_deg": float(np.rad2deg(np.ptp(q, axis=0).max())),
            "joint_path_l2_rad": float(np.linalg.norm(dq, axis=1).sum()),
            "peak_joint_vel_rad_s": float(v.max(initial=0)),
            "p98_joint_vel_rad_s": float(np.percentile(v, 98)) if v.size else 0.0,
            **({"min_wrist_rotate_margin_deg": float(np.rad2deg(margin[:, [5, 11]].min()))}
               if len(self.arms) == 2 else {}),
            "min_joint_limit_margin_deg": float(np.rad2deg(margin[mi, mj])),
            "start_tcp_m": tcp[0].tolist(),
            "start_q_rad": q[0].tolist(),
            "peak_velocity_step_phase_joint": [int(vi), self.phases[min(vi + 1, len(q) - 1)], int(vj)],
            "min_margin_step_phase_joint": [int(mi) - 1, self.phases[mi], int(mj)],
        }


def _ready_contacts(sim, entities):
    """Count actual robot/prop contacts at the settled initial state."""
    solver = sim.physics_manager._solver
    model, data = solver.mj_model, solver.mjw_data
    names = [model.geom(i).name or "" for i in range(model.ngeom)]
    props = tuple("/" + cfg.prim_path.rsplit("/", 1)[-1] + "/" for cfg in entities.values())
    robot = {i for i, n in enumerate(names) if any(p in n for p in ("/Robot/", "/RobotLeft/", "/RobotRight/"))}
    objects = {i for i, n in enumerate(names) if any(p in n for p in props)}
    if not robot or not objects:
        raise ValueError("Missing ready-pose robot or prop collision geometry")
    count = int(data.nacon.numpy()[0])
    pairs = data.contact.geom.numpy()[:count]
    touching = data.contact.dist.numpy()[:count] <= 0.0
    return sum(1 for i, j in pairs[touching]
               if (i in robot and j in objects) or (j in robot and i in objects))


class EpisodeAudit:
    def __init__(self, ctx):
        self.ctx = ctx
        self.motion = _Kinematics(ctx.servo, ctx.task.robot_mode, ctx.dt)
        self.motion.sample("ready")
        self.ready = None
        if getattr(ctx, "tabletop_ready", False):
            self.ready = _ready_contacts(ctx.sim, ctx.scene.benchmark_entity_cfgs)
        if ctx.task.robot_mode == "aloha_bimanual":
            ctx.collision_gate = InterArmGate(ctx)
            ctx.collision_gate.sample(-1, "ready")

    def finish(self, success, metrics):
        frames = {}
        for index, phase in enumerate(self.motion.phases[1:]):
            frames.setdefault(phase, index)
        metrics.setdefault("phase_frames", frames)
        metrics["kinematics"] = self.motion.metrics()
        if getattr(self.ctx, "waypoint_deadlines", None):
            metrics["waypoint_deadlines"] = list(self.ctx.waypoint_deadlines)
        if self.ready is not None:
            metrics["ready_robot_prop_contacts"] = self.ready
        if self.ctx.collision_gate is not None:
            return self.ctx.collision_gate.apply(success, metrics)
        return success
