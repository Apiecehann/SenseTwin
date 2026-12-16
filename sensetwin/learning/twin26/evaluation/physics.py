"""Task state and physical outcome checks for the simulator."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from sensetwin.envs.sim2real_bench.collector_audio_mel import (
    MEL_SILENCE_LOG10,
)
from sensetwin.learning.twin26.contracts import (
    CANONICAL_CONTROL_HZ,
)


def _flag_to_bool(flag: Any) -> bool:
    """Normalizes scalar Python bools, NumPy arrays/scalars, and 0D/1D PyTorch tensors to Python `bool`."""
    if isinstance(flag, torch.Tensor):
        return bool(flag.reshape(-1)[0].item()) if flag.numel() > 0 else False
    if isinstance(flag, np.ndarray):
        return bool(flag.reshape(-1)[0]) if flag.size > 0 else False
    return bool(flag)


def _tensor_or_array_to_np(val: Any) -> np.ndarray:
    if hasattr(val, "torch"):
        return val.torch.detach().cpu().numpy()
    if hasattr(val, "detach"):
        return val.detach().cpu().numpy()
    if hasattr(val, "warp") and hasattr(val.warp, "numpy"):
        return np.asarray(val.warp.numpy())
    if hasattr(val, "numpy"):
        return np.asarray(val.numpy())
    return np.asarray(val)


def _quat_rotate_vec_xyzw(q_xyzw: Sequence[float] | np.ndarray, v_xyz: Sequence[float] | np.ndarray) -> np.ndarray:
    q = np.asarray(q_xyzw, dtype=np.float64).reshape(4)
    v = np.asarray(v_xyz, dtype=np.float64).reshape(3)
    q_vec = q[:3]
    q_w = float(q[3])
    t = 2.0 * np.cross(q_vec, v)
    return v + q_w * t + np.cross(q_vec, t)


def _quat_up_z_xyzw(q_xyzw: Sequence[float] | np.ndarray) -> float:
    return float(_quat_rotate_vec_xyzw(q_xyzw, (0.0, 0.0, 1.0))[2])


def _euler_quat_xyzw(rx: float = 0.0, ry: float = 0.0, rz: float = 0.0) -> tuple[float, float, float, float]:
    cx, sx = math.cos(0.5 * rx), math.sin(0.5 * rx)
    cy, sy = math.cos(0.5 * ry), math.sin(0.5 * ry)
    cz, sz = math.cos(0.5 * rz), math.sin(0.5 * rz)
    return (
        sx * cy * cz - cx * sy * sz,
        cx * sy * cz + sx * cy * sz,
        cx * cy * sz - sx * sy * cz,
        cx * cy * cz + sx * sy * sz,
    )


def _quat_mul_xyzw(
    q1: tuple[float, float, float, float],
    q2: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return (
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    )


def _hinge_child_pose_xyzw(
    pivot_w: np.ndarray,
    base_quat_xyzw: tuple[float, float, float, float],
    axis_local: str,
    angle_rad: float,
    local_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Exact pure-math match to `sim26_common.py:191` (`hinge_child_pose`) without `pxr` dependency."""
    if axis_local == "x":
        q_rot = _euler_quat_xyzw(rx=angle_rad)
    elif axis_local == "y":
        q_rot = _euler_quat_xyzw(ry=angle_rad)
    else:
        q_rot = _euler_quat_xyzw(rz=angle_rad)
    q_world = _quat_mul_xyzw(base_quat_xyzw, q_rot)
    pos_w = np.asarray(pivot_w, dtype=np.float64) + _quat_rotate_vec_xyzw(q_world, local_offset)
    return pos_w, q_world


def _set_kinematic_pose_sim(
    ctx: Any,
    entity_name: str,
    pos_xyz: np.ndarray | Sequence[float],
    quat_xyzw: Sequence[float],
) -> None:
    """Exact match to `sim26_common.py:163` (`set_kinematic_pose`) — propagates errors loudly (zero silent swallow)."""
    dev = getattr(ctx, "device", "cpu")
    pose = torch.tensor(
        [[
            float(pos_xyz[0]),
            float(pos_xyz[1]),
            float(pos_xyz[2]),
            float(quat_xyzw[0]),
            float(quat_xyzw[1]),
            float(quat_xyzw[2]),
            float(quat_xyzw[3]),
        ]],
        device=dev,
        dtype=torch.float32,
    )
    zero_vel = torch.zeros((1, 6), device=dev, dtype=torch.float32)
    ent = ctx.scene[entity_name]
    ent.write_root_link_pose_to_sim(pose)
    ent.write_root_com_velocity_to_sim(zero_vel)


class TaskPhysicsMonitor:
    """Policy-independent physical mechanics & completion observer for Twin26 tasks (`A03`, `A05`, `O03`, `T01`, etc.).

    Replaces expert-waypoint-coupled callbacks (`c.phase == 'compress_silicone_seal'`, `c.phase == 'retract'`,
    `c.phase.startswith('pluck_')`, expert `listen`/`classify` hooks) during learned policy rollouts (`ctx.scripted == False`)
    with pure 3D physical kinematics, contact force thresholds, string-crossing geometry, and resting zone geometry.
    """

    # Physical constants mirrored from aud03_sorting.py, aud05_tuning.py, aud05_instrument.py, and omni_01_03_single.py
    _A03_Y = (-0.115, 0.045, 0.205)
    _A03_ZONE_X = 0.402
    _A05_ORIGIN = np.array([0.435, 0.0, 0.0], dtype=np.float64)
    _A05_SCALE = 0.337
    _A05_LINE_DENSITY = 1780.0 * math.pi * (0.00043**2)
    _A05_TENSION_PER_RAD = 4.6e9 * math.pi * (0.00043**2) / 0.402 * 0.0036 / 14.0
    _O03_LID_SEALED_H = 0.0505
    _O03_LID_PERCH_DH = 0.0055
    _O03_WING_OPEN_RAD = math.radians(54.0)

    def __init__(self, task_id: str) -> None:
        self.task_id = str(task_id)
        self.peak_force_n: float = 0.0
        self.impulse_events: int = 0
        self.stages_reached: set[str] = {"reset"}

        # A03 physical canister shake state (3 canisters)
        self._a03_prev_pos: list[np.ndarray | None] = [None, None, None]
        self._a03_prev_speed: list[float] = [0.0, 0.0, 0.0]
        self._a03_anchor_y: list[float | None] = [None, None, None]
        self._a03_last_dy_sign: list[int] = [0, 0, 0]
        self._a03_last_impact_t: list[float] = [-10.0, -10.0, -10.0]

        # A05 physical string-crossing & peg rotation state
        self._a05_prev_tip: np.ndarray | None = None
        self._a05_last_pluck_t: float = -10.0

    def install_and_init(self, env: Any) -> Any | None:
        self._a03_prev_pos = [None, None, None]
        self._a03_prev_speed = [0.0, 0.0, 0.0]
        self._a03_anchor_y = [None, None, None]
        self._a03_last_dy_sign = [0, 0, 0]
        self._a03_last_impact_t = [-10.0, -10.0, -10.0]
        self._a05_prev_tip = None
        self._a05_last_pluck_t = -10.0
        if hasattr(env, "install_task_physics"):
            return env.install_task_physics()
        return None

    def update_live_policy_physics(
        self,
        raw_env: Any,
        poses_map: Mapping[str, np.ndarray],
        policy_state: np.ndarray,
        peak_pair: float,
    ) -> None:
        """Executes phase-free physical mechanics on `raw_env.context(0)` when `ctx.scripted` is `False`."""
        ctx = raw_env.context(0)
        if bool(getattr(ctx, "scripted", False)):
            return

        if self.task_id == "aud_03_shake_classify_canister":
            self._step_a03_physical(ctx, poses_map)
        elif self.task_id == "aud_05_bimanual_ukulele_tuning":
            self._step_a05_physical(raw_env, ctx, poses_map, policy_state)
        elif self.task_id == "omni_03_snap_lock_lunchbox":
            self._step_o03_physical(ctx, poses_map, policy_state, peak_pair)

    def _step_a03_physical(self, ctx: Any, poses_map: Mapping[str, np.ndarray]) -> None:
        params = getattr(getattr(ctx, "ep_spec", None), "params", {}) or {}
        contents = list(params.get("contents", [1, 2, 0]))
        if not hasattr(ctx, "shake_positions") or len(ctx.shake_positions) != 3:
            ctx.shake_positions = [[] for _ in range(3)]
        if not hasattr(ctx, "stroke_spans") or len(ctx.stroke_spans) != 3:
            ctx.stroke_spans = [[] for _ in range(3)]
        if not hasattr(ctx, "guesses") or len(ctx.guesses) != 3:
            ctx.guesses = [None, None, None]

        dt = 1.0 / float(CANONICAL_CONTROL_HZ)
        t_now = float(getattr(ctx, "time_s", 0.0))

        for i in range(3):
            key = f"tin_{i}"
            if key not in poses_map:
                continue
            pos = np.asarray(poses_map[key][:3], dtype=np.float64)
            prev = self._a03_prev_pos[i]
            speed = float(np.linalg.norm(pos - prev) / dt) if prev is not None else 0.0
            accel = abs(speed - self._a03_prev_speed[i]) / dt

            if pos[2] > 0.055:  # Airborne shake envelope
                ctx.shake_positions[i].append(pos.copy())
                if self._a03_anchor_y[i] is None:
                    self._a03_anchor_y[i] = float(pos[1])
                if prev is not None:
                    dy = float(pos[1] - prev[1])
                    sign = 1 if dy > 0.0015 else (-1 if dy < -0.0015 else self._a03_last_dy_sign[i])
                    if self._a03_last_dy_sign[i] != 0 and sign != 0 and sign != self._a03_last_dy_sign[i]:
                        span = abs(float(prev[1]) - float(self._a03_anchor_y[i]))
                        if span > 0.021 and len(ctx.stroke_spans[i]) < 4:
                            ctx.stroke_spans[i].append(span)
                        self._a03_anchor_y[i] = float(prev[1])
                    self._a03_last_dy_sign[i] = sign

                loud = 0.0
                if contents[i] == 1:  # Sand
                    loud = min(0.75, 2.4 * speed)
                elif contents[i] == 2 and accel > 1.1 and speed > 0.10 and (t_now - self._a03_last_impact_t[i]) >= 0.18:
                    loud = 0.98
                    self._a03_last_impact_t[i] = t_now
                    if hasattr(ctx, "emit"):
                        ctx.emit(0.014, "bead_wall_impact")
                if loud > 0.0:
                    ctx.custom_activity = max(float(getattr(ctx, "custom_activity", 0.0)), loud)
                    ctx.custom_speed = max(float(getattr(ctx, "custom_speed", 0.0)), speed)
            else:
                if self._a03_anchor_y[i] is not None and prev is not None:
                    span = abs(float(pos[1]) - float(self._a03_anchor_y[i]))
                    if span > 0.021 and len(ctx.stroke_spans[i]) < 4:
                        ctx.stroke_spans[i].append(span)
                self._a03_anchor_y[i] = None
                self._a03_last_dy_sign[i] = 0

                # Infer physical placement decision purely from resting destination zone proximity
                if abs(pos[2]) < 0.015 and abs(pos[0] - self._A03_ZONE_X) < 0.045:
                    dists = [math.hypot(pos[0] - self._A03_ZONE_X, pos[1] - y_t) for y_t in self._A03_Y]
                    best_z = int(np.argmin(dists))
                    if dists[best_z] < 0.040:
                        ctx.guesses[i] = best_z

            self._a03_prev_pos[i] = pos
            self._a03_prev_speed[i] = speed

    def _step_a05_physical(
        self,
        raw_env: Any,
        ctx: Any,
        poses_map: Mapping[str, np.ndarray],
        policy_state: np.ndarray,
    ) -> None:
        scene = getattr(raw_env, "scene", None)
        if scene is None:
            return
        try:
            uk = scene["ukulele"]
        except Exception:
            return

        target_hz = float(getattr(ctx, "target_hz", 440.0))
        initial_cents = float(getattr(ctx, "initial_cents", -20.0))
        f_init = target_hz * (2.0 ** (initial_cents / 1200.0))
        initial_tension = ((2.0 * self._A05_SCALE * f_init) ** 2) * self._A05_LINE_DENSITY

        measured = uk.data.joint_pos.torch
        q_shaft = float(_tensor_or_array_to_np(measured).reshape(-1)[0])
        if policy_state.size >= 14 and float(policy_state[13]) < 0.015:
            uk.set_joint_position_target(measured.clone())
        ctx.bearing_hz = math.sqrt(
            max(0.0, initial_tension + q_shaft * self._A05_TENSION_PER_RAD) / self._A05_LINE_DENSITY
        ) / (2.0 * self._A05_SCALE)

        if "plectrum" not in poses_map:
            return
        plec_pose = np.asarray(poses_map["plectrum"], dtype=np.float64)
        root = plec_pose[:3]
        quat = plec_pose[3:7]
        tip = root + _quat_rotate_vec_xyzw(quat, (0.0, 0.017, 0.003)) - self._A05_ORIGIN
        tip[:2] *= -1.0

        try:
            from sensetwin.envs.sim2real_bench.aud05_instrument import (
                HOLE_Y,
                STRING_X,
                STRING_Z,
            )
        except Exception:
            STRING_X, HOLE_Y, STRING_Z = 0.0, 0.095, 0.066

        prev = self._a05_prev_tip
        self._a05_prev_tip = tip.copy()
        t_now = float(getattr(ctx, "time_s", 0.0))
        if prev is None or (t_now - self._a05_last_pluck_t) < 0.25:
            return
        dx = float(tip[0] - prev[0])
        if abs(dx) < 5e-5 or (prev[0] - STRING_X) * (tip[0] - STRING_X) > 0.0:
            return
        cross = prev + (tip - prev) * ((STRING_X - prev[0]) / dx)
        if abs(float(cross[1]) - HOLE_Y) > 0.026 or abs(float(cross[2]) - STRING_Z) > 0.007:
            return

        hz = float(ctx.bearing_hz)
        self._a05_last_pluck_t = t_now
        if not hasattr(ctx, "plucks"):
            ctx.plucks = []
        ctx.plucks.append({"time_s": round(t_now, 4), "f0_hz": round(hz, 4), "shaft_rad": round(q_shaft, 6)})
        ctx.fill_fraction = float(np.clip((hz - 340.0) / 180.0, 0.0, 1.0))
        if hasattr(ctx, "emit"):
            ctx.emit(0.006, f"pluck_{hz:.3f}Hz")

    def _step_o03_physical(
        self,
        ctx: Any,
        poses_map: Mapping[str, np.ndarray],
        policy_state: np.ndarray,
        peak_pair: float,
    ) -> None:
        servo = getattr(ctx, "servo", None)
        if servo is None or not hasattr(servo, "tool_pos") or "box_body" not in poses_map:
            return
        tp = _tensor_or_array_to_np(servo.tool_pos()).reshape(-1, 3)[0].astype(np.float64)
        body_pose = np.asarray(poses_map["box_body"], dtype=np.float64)
        deck_w = body_pose[:3]
        q_deck = body_pose[3:7]
        x_w = _quat_rotate_vec_xyzw(q_deck, (1.0, 0.0, 0.0))
        y_w = _quat_rotate_vec_xyzw(q_deck, (0.0, 1.0, 0.0))
        n_w = _quat_rotate_vec_xyzw(q_deck, (0.0, 0.0, 1.0))

        rel = tp - deck_w
        lx = float(np.dot(rel, x_w))
        ly = float(np.dot(rel, y_w))
        lz = float(np.dot(rel, n_w))
        grip_w = float(policy_state[7]) if policy_state.size >= 8 else 0.04
        f_lid = float(getattr(ctx, "pair_forces", {}).get("finger_lid", peak_pair))

        changed = False
        # 1. Physical lid centering when jaws pinch the central top grip ridge (no phase string!)
        if (
            grip_w < 0.024
            and abs(lx - float(ctx.lid_dx)) < 0.032
            and abs(ly - float(ctx.lid_dy)) < 0.022
            and (self._O03_LID_SEALED_H + 0.014) <= lz <= (self._O03_LID_SEALED_H + 0.042)
        ):
            ctx.lid_dx = 0.5 * float(ctx.lid_dx) + 0.5 * float(np.clip(lx, -0.008, 0.008))
            ctx.lid_dy = 0.5 * float(ctx.lid_dy) + 0.5 * float(np.clip(ly, -0.008, 0.008))
            if abs(ctx.lid_dx) < 0.0004 and abs(ctx.lid_dy) < 0.0004:
                ctx.lid_dx, ctx.lid_dy = 0.0, 0.0
            changed = True

        # 2. Physical silicone seal compression under downward normal press once lid is aligned in rim recess
        if math.hypot(float(ctx.lid_dx), float(ctx.lid_dy)) < 0.003 and math.hypot(lx, ly) < 0.036:
            if lz <= (self._O03_LID_SEALED_H + self._O03_LID_PERCH_DH + 0.026):
                ctx.peak_seal_force_n = max(float(getattr(ctx, "peak_seal_force_n", 0.0)), f_lid)
                target_dh = float(np.clip(lz - (self._O03_LID_SEALED_H + 0.0255), 0.0, self._O03_LID_PERCH_DH))
                if target_dh < float(ctx.lid_dh):
                    ctx.lid_dh = target_dh
                    changed = True
                if (float(ctx.lid_dh) <= 0.0008 or f_lid >= 4.0) and not bool(ctx.seal_compressed):
                    ctx.lid_dh = 0.0
                    ctx.seal_compressed = True
                    if hasattr(ctx, "emit"):
                        ctx.emit(0.010, "silicone_gasket_seated")
                    changed = True

        # 3. Physical front (-X) & right (-Y) snap-lock wing sweeps once silicone seal is compressed
        if bool(getattr(ctx, "seal_compressed", False)):
            if -0.102 <= lx <= -0.052 and abs(ly) < 0.040 and lz < (self._O03_LID_SEALED_H + 0.038):
                prog = float(np.clip(((self._O03_LID_SEALED_H + 0.038) - lz) / 0.020, 0.0, 1.0))
                new_ang = self._O03_WING_OPEN_RAD * (1.0 - prog)
                if new_ang < float(ctx.ang_front):
                    ctx.ang_front = new_ang
                    changed = True
                if prog >= 0.65 and not bool(ctx.front_snapped):
                    ctx.ang_front = 0.0
                    ctx.front_snapped = True
                    if hasattr(ctx, "emit"):
                        ctx.emit(0.036, "locknlock_front_wing_snap")
                    changed = True

            if -0.092 <= ly <= -0.042 and abs(lx) < 0.046 and lz < (self._O03_LID_SEALED_H + 0.038):
                prog = float(np.clip(((self._O03_LID_SEALED_H + 0.038) - lz) / 0.020, 0.0, 1.0))
                new_ang = self._O03_WING_OPEN_RAD * (1.0 - prog)
                if new_ang < float(ctx.ang_right):
                    ctx.ang_right = new_ang
                    changed = True
                if prog >= 0.65 and not bool(ctx.right_snapped):
                    ctx.ang_right = 0.0
                    ctx.right_snapped = True
                    if hasattr(ctx, "emit"):
                        ctx.emit(0.038, "locknlock_right_wing_snap")
                    changed = True

        if changed:
            qd_t = (float(q_deck[0]), float(q_deck[1]), float(q_deck[2]), float(q_deck[3]))
            lid_p = deck_w + _quat_rotate_vec_xyzw(
                q_deck,
                (float(ctx.lid_dx), float(ctx.lid_dy), self._O03_LID_SEALED_H + float(ctx.lid_dh)),
            )
            piv_f = lid_p + _quat_rotate_vec_xyzw(q_deck, (-0.067, 0.0, 0.004))
            piv_r = lid_p + _quat_rotate_vec_xyzw(q_deck, (0.0, -0.053, 0.004))
            pf, qf = _hinge_child_pose_xyzw(piv_f, qd_t, "y", +float(ctx.ang_front))
            pr, qr = _hinge_child_pose_xyzw(piv_r, qd_t, "x", -float(ctx.ang_right))
            _set_kinematic_pose_sim(ctx, "box_lid", lid_p, qd_t)
            _set_kinematic_pose_sim(ctx, "wing_front", pf, qf)
            _set_kinematic_pose_sim(ctx, "wing_right", pr, qr)

    def evaluate_policy_mode_override(
        self,
        raw_env: Any,
        native_ok: bool,
        native_metrics: Mapping[str, Any],
        policy_state: np.ndarray,
    ) -> tuple[bool, dict[str, Any]]:
        """Replaces phase-gated `c.phase == 'retract'` check in `A05` with physical unloaded gripper release."""
        ctx = raw_env.context(0)
        metrics = dict(native_metrics or {})
        if bool(getattr(ctx, "scripted", False)):
            return bool(native_ok), metrics

        if self.task_id == "aud_05_bimanual_ukulele_tuning":
            plucks = list(getattr(ctx, "plucks", []))
            target_hz = float(getattr(ctx, "target_hz", 440.0))
            bearing_hz = float(getattr(ctx, "bearing_hz", target_hz * 1.5))
            cents = abs(1200.0 * math.log2(max(1e-3, plucks[-1]["f0_hz"]) / target_hz)) if plucks else 999.0
            moved = abs(plucks[-1]["shaft_rad"] - plucks[0]["shaft_rad"]) if len(plucks) > 1 else 0.0
            rest_err = abs(1200.0 * math.log2(max(1e-3, bearing_hz) / target_hz))
            margins = getattr(ctx, "frame_margin", {}) or {"default": 45.0}
            right_released = bool(policy_state.size >= 14 and float(policy_state[13]) >= 0.018)
            phys_ok = (
                right_released
                and len(plucks) >= 3
                and cents < 1.0
                and rest_err < 1.0
                and moved > 0.15
                and min(margins.values()) >= 40.0
            )
            metrics["physical_right_gripper_released"] = right_released
            return bool(native_ok or phys_ok), metrics

        return bool(native_ok), metrics

    def observe_policy_step(self, env: Any, step_idx: int, obs_packet: Mapping[str, Any]) -> None:
        force_n = float(obs_packet.get("peak_force_n", 0.0))
        self.peak_force_n = max(self.peak_force_n, force_n)
        if force_n > 0.5:
            self.stages_reached.add("contact")

        mel = obs_packet.get("audio_mel")
        if mel is not None:
            mel_arr = np.asarray(mel, dtype=np.float32)
            if float((mel_arr - MEL_SILENCE_LOG10).max(initial=0.0)) > 1.5:
                self.impulse_events += 1
                self.stages_reached.add("acoustic_event")
        if force_n > 2.0:
            self.stages_reached.add("firm_engagement")

        if hasattr(env, "on_policy_physics_step"):
            env.on_policy_physics_step(step_idx, obs_packet, self)

    def compute_progress_score(self, success: bool, env_metrics: Mapping[str, Any]) -> float:
        if success:
            return 1.0
        if "progress_score" in env_metrics:
            return float(np.clip(env_metrics["progress_score"], 0.0, 1.0))
        score = 0.10
        if "contact" in self.stages_reached:
            score += 0.30
        if "acoustic_event" in self.stages_reached or "firm_engagement" in self.stages_reached:
            score += 0.30
        return float(min(0.85, score))
