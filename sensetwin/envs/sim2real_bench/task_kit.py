"""Shared waypoint controllers, pose helpers, and rigid object factories for the 25 Sim2Real tasks."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch

from sensetwin.sim.backends import UsdPhysicsRigidBodyCfg, RigidObjectCfg, UsdFileCfg
from sensetwin.envs.kit import contact_material


def yaw_quat(yaw_rad: float) -> tuple[float, float, float, float]:
    """Return IsaacLab-Newton (x, y, z, w) quaternion for pure Z rotation."""
    return (0.0, 0.0, math.sin(yaw_rad * 0.5), math.cos(yaw_rad * 0.5))


def euler_quat(rx: float = 0.0, ry: float = 0.0, rz: float = 0.0) -> tuple[float, float, float, float]:
    """Return IsaacLab-Newton (x, y, z, w) quaternion for intrinsic ZYX Euler angles [rad]."""
    cx, sx = math.cos(rx * 0.5), math.sin(rx * 0.5)
    cy, sy = math.cos(ry * 0.5), math.sin(ry * 0.5)
    cz, sz = math.cos(rz * 0.5), math.sin(rz * 0.5)
    x = sx * cy * cz - cx * sy * sz
    y = cx * sy * cz + sx * cy * sz
    z = cx * cy * sz - sx * sy * cz
    w = cx * cy * cz + sx * sy * sz
    return (x, y, z, w)


def rigid_cfg(
    prim_name: str,
    usd_path: str,
    pos: tuple[float, float, float],
    rot: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
    *,
    kinematic: bool = False,
    linear_damping: float = 0.2,
    angular_damping: float = 0.3,
) -> RigidObjectCfg:
    """A bench object with the USD rigid-body anchor only.

    ``linear_damping`` and ``angular_damping`` stay in the signature because the
    task definitions state them, but the MuJoCo solver takes per-body damping
    from its model rather than a spawn schema and never received these values;
    the retired PhysX fragment carrying them is gone.
    """
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{prim_name}",
        spawn=UsdFileCfg(
            usd_path=usd_path,
            rigid_props=UsdPhysicsRigidBodyCfg(kinematic_enabled=kinematic),
            physics_material=contact_material(),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=pos, rot=rot),
    )


def obj_pos(ctx, name: str) -> np.ndarray:
    return ctx.scene[name].data.root_link_pose_w.torch[0, :3].detach().cpu().numpy().astype(np.float64)


def obj_quat_xyzw(ctx, name: str) -> np.ndarray:
    return ctx.scene[name].data.root_link_pose_w.torch[0, 3:7].detach().cpu().numpy().astype(np.float64)


def quat_yaw(q_xyzw: np.ndarray) -> float:
    x, y, z, w = [float(v) for v in q_xyzw]
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def quat_up_z(q_xyzw: np.ndarray) -> float:
    """World Z component of body's local +Z axis (1.0 = upright, 0.0 = lying flat)."""
    x, y, z, w = [float(v) for v in q_xyzw]
    return 1.0 - 2.0 * (x * x + y * y)


def quat_rotate_vec(q_xyzw: np.ndarray, v: tuple[float, float, float] | np.ndarray) -> np.ndarray:
    """Rotate 3D vector v by quaternion (x, y, z, w)."""
    x, y, z, w = [float(val) for val in q_xyzw]
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return np.array(
        [
            vx + w * tx + (y * tz - z * ty),
            vy + w * ty + (z * tx - x * tz),
            vz + w * tz + (x * ty - y * tx),
        ],
        dtype=np.float64,
    )


def _eval_vec(v, ctx) -> torch.Tensor:
    val = v(ctx) if callable(v) else v
    if isinstance(val, torch.Tensor):
        return val.to(device=ctx.device, dtype=torch.float32)
    return torch.tensor([float(x) for x in val], device=ctx.device, dtype=torch.float32)


def _eval_rot(r, ctx) -> torch.Tensor | None:
    if r is None:
        return None
    return _eval_vec(r, ctx)


def _eval_float(v, ctx) -> float:
    return float(v(ctx) if callable(v) else v)


@dataclass
class FrankaWaypoint:
    name: str
    pos: Any                  # (x,y,z) or callable(ctx)->(x,y,z)
    rot: Any                  # (3,3) tensor or callable(ctx)->(3,3)
    width: Any                # half-width [m] or callable(ctx)->float
    tol: float = 0.015
    ori_tol: float | None = None
    dwell: int = 0            # steps to hold after reaching tol
    max_steps: int = 55
    speed: float = 0.018      # max_tool_step [m/control_step]
    ori_weight: float = 0.35
    symmetric_jaws: bool = True
    closing_weight: float = 0.65
    on_enter: Callable[[Any], None] | None = None
    on_step: Callable[[Any, int], None] | None = None
    on_exit: Callable[[Any], None] | None = None


class _WaypointSequence:
    """Shared phase progression that refuses an unreached waypoint."""

    def _init_sequence(self, waypoints: list[Any]) -> None:
        self.wps = waypoints
        self.idx = 0
        self.phase_steps = 0
        self.dwell_count = 0
        self.entered = False
        self.failed = False
        self.failure: str | None = None
        self.history: list[str] = []

    def _begin_phase(self, wp: Any, ctx: Any) -> None:
        if self.entered:
            return
        self.entered = True
        self.phase_steps = 0
        self.dwell_count = 0
        self.history.append(wp.name)
        if wp.on_enter is not None:
            wp.on_enter(ctx)

    def _advance_phase(self, wp: Any, ctx: Any, reached: bool) -> None:
        if not reached:
            self._fail_if_timed_out(wp)
            return
        self.dwell_count += 1
        if not self._phase_complete(wp):
            return
        self._finish_phase(wp, ctx)

    def _phase_complete(self, wp: Any) -> bool:
        held = self.dwell_count >= max(1, wp.dwell)
        return held and self.idx < len(self.wps) - 1

    def _finish_phase(self, wp: Any, ctx: Any) -> None:
        if wp.on_exit is not None:
            wp.on_exit(ctx)
        self.idx += 1
        self.entered = False

    def _fail_if_timed_out(self, wp: Any) -> None:
        if self.phase_steps < wp.max_steps:
            return
        self.failed = True
        self.failure = (
            f"{wp.name} did not reach its target within "
            f"{wp.max_steps} steps"
        )


class FrankaWaypointController(_WaypointSequence):
    """Event-driven Cartesian waypoint state machine for Franka+Robotiq."""

    def __init__(self, waypoints: list[FrankaWaypoint]):
        self._init_sequence(waypoints)

    def step(self, ctx):
        if self.failed:
            return
        wp = self.wps[min(self.idx, len(self.wps) - 1)]
        ctx.phase = wp.name
        self._begin_phase(wp, ctx)

        tgt = _eval_vec(wp.pos, ctx)
        rot = _eval_rot(wp.rot, ctx)
        w = _eval_float(wp.width, ctx)
        ctx.servo.command(
            tgt, rot, w,
            max_tool_step=wp.speed,
            orientation_weight=wp.ori_weight,
            symmetric_jaws=wp.symmetric_jaws,
            closing_weight=wp.closing_weight,
        )
        if wp.on_step is not None:
            wp.on_step(ctx, self.phase_steps)

        reached = self._at_target(wp, ctx.servo, tgt, rot)
        self.phase_steps += 1
        self._advance_phase(wp, ctx, reached)

    def _at_target(
        self,
        wp: Any,
        servo: Any,
        tgt: Any,
        rot: Any,
    ) -> bool:
        err = float((servo.tool_pos()[0] - tgt).norm().item())
        if wp.ori_tol is None or rot is None:
            return err <= wp.tol
        ori_err = servo.ori_err_rad(
            rot,
            symmetric_jaws=wp.symmetric_jaws,
            closing_weight=wp.closing_weight,
        )
        return err <= wp.tol and ori_err <= wp.ori_tol


@dataclass
class BimanualWaypoint:
    name: str
    left_pos: Any
    left_rot: Any
    left_grip: Any
    right_pos: Any
    right_rot: Any
    right_grip: Any
    tol: float = 0.018
    ori_tol: float | None = None
    dwell: int = 0
    max_steps: int = 60
    speed: float = 0.016
    ori_weight: float = 0.28
    symmetric_jaws: bool = True
    on_enter: Callable[[Any], None] | None = None
    on_step: Callable[[Any, int], None] | None = None
    on_exit: Callable[[Any], None] | None = None


class BimanualWaypointController(_WaypointSequence):
    """Synchronized dual-arm Cartesian waypoint state machine for opposing ALOHA ViperX 300S."""

    def __init__(self, waypoints: list[BimanualWaypoint]):
        self._init_sequence(waypoints)

    def step(self, ctx):
        if self.failed:
            return
        wp = self.wps[min(self.idx, len(self.wps) - 1)]
        ctx.phase = wp.name
        self._begin_phase(wp, ctx)

        lp = _eval_vec(wp.left_pos, ctx)
        lr = _eval_rot(wp.left_rot, ctx)
        lg = _eval_float(wp.left_grip, ctx)
        rp = _eval_vec(wp.right_pos, ctx)
        rr = _eval_rot(wp.right_rot, ctx)
        rg = _eval_float(wp.right_grip, ctx)

        ctx.servo.left.command(
            lp, lr, lg,
            max_tool_step=wp.speed,
            orientation_weight=wp.ori_weight,
            symmetric_jaws=wp.symmetric_jaws,
        )
        ctx.servo.right.command(
            rp, rr, rg,
            max_tool_step=wp.speed,
            orientation_weight=wp.ori_weight,
            symmetric_jaws=wp.symmetric_jaws,
        )
        if wp.on_step is not None:
            wp.on_step(ctx, self.phase_steps)

        reached = self._at_target(
            wp,
            ctx.servo,
            lp,
            rp,
            lr,
            rr,
        )
        self.phase_steps += 1
        self._advance_phase(wp, ctx, reached)

    def _at_target(
        self,
        wp: Any,
        servo: Any,
        left_pos: Any,
        right_pos: Any,
        left_rot: Any,
        right_rot: Any,
    ) -> bool:
        err_l = float(
            (servo.left.tool_pos()[0] - left_pos).norm().item()
        )
        err_r = float(
            (servo.right.tool_pos()[0] - right_pos).norm().item()
        )
        if wp.ori_tol is None:
            return err_l <= wp.tol and err_r <= wp.tol
        ori_l = servo.left.ori_err_rad(
            left_rot,
            symmetric_jaws=wp.symmetric_jaws,
        )
        ori_r = servo.right.ori_err_rad(
            right_rot,
            symmetric_jaws=wp.symmetric_jaws,
        )
        return (
            err_l <= wp.tol
            and err_r <= wp.tol
            and ori_l <= wp.ori_tol
            and ori_r <= wp.ori_tol
        )
