"""Twin26 Closed-Loop Evaluator: `LiveBenchmarkEnvAdapter`, `HandoffFingerprint`, & Strict Paired Causal Interventions."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from sensetwin.envs.sim2real_bench.collector_audio import synthesize_fast_audio_mel
from sensetwin.envs.sim2real_bench.collector_audio_mel import (
    CausalMelStream,
    MEL_BINS,
    MEL_SILENCE_LOG10,
)
from sensetwin.learning.twin26.adapter import UnifiedTwin26PolicyAdapter
from sensetwin.learning.twin26.contracts import (
    CANONICAL_CONTROL_HZ,
    CANONICAL_EXECUTE_STEPS,
    ImageContract,
    MIN_RESOLUTION_PX,
    codec_for_robot_mode,
)
from sensetwin.learning.twin26.dataset_protocol import REAL_QUAD_PAD_SUFFIXES
from sensetwin.learning.twin26.event_memory import CAUSAL_INTERVENTIONS, StreamingEventBank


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


_CANONICAL_STRATUM_ENTITY: dict[str, str] = {
    "3d_01_stack_blocks_three": "block_base",
    "3d_02_hang_mug": "mug",
    "3d_03_roofed_bookshelf": "target_book",
    "3d_04_cabinet_door_place": "block",
    "3d_05_tulip_vase": "rose",
    "3d_06_bimanual_pen_capping": "body_red",
    "3d_07_bimanual_fold_glasses": "glasses",
    "tac_07_bimanual_damped_box": "base",
}


def extract_episode_causal_stratum(
    task_id: str,
    variant_id: int,
    ep_params: Mapping[str, Any] | None = None,
    object_poses: np.ndarray | None = None,
    *,
    entity_poses: Mapping[str, Any] | None = None,
) -> str:
    """Determines the task-specific physical causal condition stratum for `swap_same` vs `swap_mismatch` pairing.

    Continuous physical stop/torque parameters (such as O01 `hidden_washer_m` in `[2, 5] mm` or T08 `breakaway_nm`)
    are binned into predefined physical regime bands so 50-seed suites have balanced multi-seed strata with zero singletons.
    When `entity_poses` is provided, selects an explicit named primary entity independent of dict insertion vs sort order.
    """
    params = dict(ep_params or {})
    if "initial_cents" in params:
        return "pitch_sharp" if float(params["initial_cents"]) >= 0.0 else "pitch_flat"
    if "n_target" in params:
        return f"n_target_{int(params['n_target'])}"
    if "pre_fill_drops" in params:
        return f"pre_fill_{int(params['pre_fill_drops'])}"
    if "hidden_pad_m" in params:
        # Discrete {0, 4, 8, 12} mm pad heights in A04; bin to nearest 2 mm band if continuous
        pad_mm = float(params["hidden_pad_m"]) * 1000.0
        band_mm = int(round(pad_mm / 4.0) * 4)
        return f"hidden_pad_{band_mm}.0mm"
    if "hidden_washer_m" in params:
        # O01 samples hidden_washer_m ~ Uniform(2.0 mm, 5.0 mm): predefined 1 mm physical thickness bands
        w_mm = float(params["hidden_washer_m"]) * 1000.0
        if w_mm < 3.0:
            return "washer_thin_2to3mm"
        if w_mm < 4.0:
            return "washer_mid_3to4mm"
        return "washer_thick_4to5mm"
    if "contents" in params:
        return "contents_" + "_".join(str(x) for x in params["contents"])
    if "size_profile" in params:
        return f"profile_{params['size_profile']}"
    if "breakaway_nm" in params:
        return "breakaway_hi" if float(params["breakaway_nm"]) >= 0.102 else "breakaway_lo"
    if "peg_len_m" in params:
        peg_mm = round(float(params["peg_len_m"]) * 1000.0, 1)
        return f"peg_{peg_mm}mm"
    if "reader_yaw_deg" in params:
        return "reader_yaw_pos" if float(params["reader_yaw_deg"]) >= 0.0 else "reader_yaw_neg"
    if "cracked_bowl_idx" in params:
        return f"cracked_{int(params['cracked_bowl_idx'])}"
    if "velcro_idx" in params:
        return f"velcro_{int(params['velcro_idx'])}"
    if "has_beads" in params:
        return f"beads_{int(bool(params['has_beads']))}"
    if "turns_to_free" in params:
        return "turns_hi" if float(params["turns_to_free"]) >= 1.5 else "turns_lo"
    if "snag_y_frac" in params:
        return "snag_hi" if float(params["snag_y_frac"]) >= 0.5 else "snag_lo"
    for disc_key in (
        "target_count",
        "pill_count",
        "target_clicks",
        "detent_pitch_deg",
        "roughness_class",
        "surface_id",
        "f_crush_n",
    ):
        if disc_key in params:
            val = params[disc_key]
            if isinstance(val, float):
                thresh = 1.70 if disc_key == "f_crush_n" else 30.0
                return f"{disc_key}_hi" if val >= thresh else f"{disc_key}_lo"
            return f"{disc_key}_{val}"
    for cont_key in (
        "target_fill",
        "target_level",
        "perch_dxy",
        "insert_offset_mm",
        "stand_azimuth_deg",
        "socket_thread_yaw",
    ):
        if cont_key in params:
            val = params[cont_key]
            lead = float(val[0]) if isinstance(val, (list, tuple)) else float(val)
            return f"{cont_key}_pos" if lead >= 0.0 else f"{cont_key}_neg"
    if "jack_h_mm" in params or int(variant_id) != 0:
        return f"variant_{int(variant_id)}"

    primary_pose: np.ndarray | None = None
    if entity_poses:
        pref_key = _CANONICAL_STRATUM_ENTITY.get(task_id)
        chosen_key = pref_key if (pref_key is not None and pref_key in entity_poses) else sorted(entity_poses)[0]
        primary_pose = np.asarray(entity_poses[chosen_key], dtype=np.float64).reshape(-1)
    elif object_poses is not None and object_poses.size > 0:
        primary_pose = np.asarray(object_poses, dtype=np.float64).reshape(-1)

    if task_id == "3d_05_tulip_vase" and primary_pose is not None and primary_pose.size >= 1:
        return "rose_x_far" if float(primary_pose[0]) >= 0.445 else "rose_x_near"
    if primary_pose is not None and primary_pose.size >= 7:
        qx, qy, qz, qw = (
            float(primary_pose[3]),
            float(primary_pose[4]),
            float(primary_pose[5]),
            float(primary_pose[6]),
        )
        qnorm = qx * qx + qy * qy + qz * qz + qw * qw
        if qnorm > 0.5:
            yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
            if abs(yaw) > 1e-6:
                return f"v{int(variant_id)}_yaw_pos" if yaw >= 0.0 else f"v{int(variant_id)}_yaw_neg"
    if primary_pose is not None and primary_pose.size >= 2 and abs(float(primary_pose[1])) > 1e-6:
        return f"v{int(variant_id)}_y_pos" if float(primary_pose[1]) >= 0.0 else f"v{int(variant_id)}_y_neg"
    return f"variant_{int(variant_id)}"


def validate_donor_strata_coverage(
    strata_by_seed: Mapping[int, str],
    interventions: Sequence[str],
) -> dict[str, int]:
    """Validates upfront before donor dispatch that `swap_same` has zero singletons and `swap_mismatch` has >=2 strata."""
    counts: dict[str, int] = {}
    for st in strata_by_seed.values():
        counts[str(st)] = counts.get(str(st), 0) + 1
    if "swap_same" in interventions:
        singletons = [
            f"seed={s} ({st})"
            for s, st in strata_by_seed.items()
            if counts.get(str(st), 0) < 2
        ]
        if singletons:
            raise ValueError(
                f"Causal intervention 'swap_same' blocked before dispatch: singleton causal_stratum episodes "
                f"lack a distinct-seed same-condition donor: {singletons[:8]} (strata_counts={counts})"
            )
    if "swap_mismatch" in interventions and len(counts) < 2:
        raise ValueError(
            f"Causal intervention 'swap_mismatch' blocked before dispatch: requires >=2 distinct causal_stratum "
            f"groups across evaluated seeds, got strata_counts={counts}"
        )
    return counts


@dataclass(frozen=True, slots=True)
class HandoffFingerprint:
    """Physical & sensory state digest recorded at `handoff_step` during `paired_contact_start` rollouts."""

    episode_seed: int
    handoff_step: int
    robot_state: np.ndarray
    object_poses: np.ndarray
    history_digest: str

    def compare(
        self,
        other: "HandoffFingerprint",
        *,
        qpos_atol: float = 1e-4,
        pose_atol: float = 1e-4,
    ) -> tuple[bool, dict[str, Any]]:
        if self.episode_seed != other.episode_seed or self.handoff_step != other.handoff_step:
            return False, {"matched": False, "reason": "seed_or_step_mismatch"}
        q_err = float(np.max(np.abs(self.robot_state - other.robot_state))) if self.robot_state.size else 0.0
        p_err = float(np.max(np.abs(self.object_poses - other.object_poses))) if self.object_poses.size else 0.0
        hist_ok = self.history_digest == other.history_digest
        matched = (q_err <= qpos_atol) and (p_err <= pose_atol) and hist_ok
        return matched, {
            "matched": matched,
            "max_qpos_err_rad": q_err,
            "max_object_pose_err_m": p_err,
            "history_digest_matched": hist_ok,
        }


def compute_event_bank_digest(bank: StreamingEventBank) -> str:
    h = hashlib.sha256()
    for a in bank._audio_raw:
        h.update(np.ascontiguousarray(np.round(a, 5)).tobytes())
    for t in bank._tactile_raw:
        h.update(np.ascontiguousarray(np.round(t, 5)).tobytes())
    return h.hexdigest()[:24]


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
            from sensetwin.envs.sim2real_bench.aud05_instrument import HOLE_Y, STRING_X, STRING_Z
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


class LiveBenchmarkEnvAdapter:
    """Bridges native `BenchmarkEnv` (scalar/tensor 5-tuple `step`, `None` `reset`, `sensed` 3D capture, `root_link_pose_w`)."""

    IS_SYNTHETIC = False

    def __init__(
        self,
        raw_env: Any,
        *,
        image_hw: tuple[int, int] = (MIN_RESOLUTION_PX, MIN_RESOLUTION_PX),
        variant_env_builder: Callable[[int], Any] | None = None,
        initial_variant_id: int = 0,
    ) -> None:
        ImageContract().validate_hw(image_hw[0], image_hw[1], source="LiveBenchmarkEnvAdapter.image_hw")
        self.raw_env = raw_env
        self.task = raw_env.task
        self.task_id = str(self.task.task_id)
        self.robot_mode = str(self.task.robot_mode)
        self.codec = codec_for_robot_mode(self.robot_mode)
        self.image_hw = (int(image_hw[0]), int(image_hw[1]))
        self._variant_env_builder = variant_env_builder
        self._current_variant_id = int(initial_variant_id)
        self.mel_stream = CausalMelStream(sr=48000)
        self.physics_monitor = TaskPhysicsMonitor(self.task_id)
        self._expert: Any | None = None
        self._sensed_specs: Any | None = None
        self._step_idx: int = 0
        self._times: list[float] = []
        self._forces: list[float] = []
        self._speeds: list[float] = []
        self._activities: list[float] = []
        self._prev_entities: dict[str, np.ndarray] = {}
        self._tactile_baseline: np.ndarray | None = None
        self._episode_stratum: str | None = None
        self._seed: int = 0

    @classmethod
    def from_task_id(
        cls,
        task_id: str,
        *,
        width: int = MIN_RESOLUTION_PX,
        height: int = MIN_RESOLUTION_PX,
        tactile_res: tuple[int, int] = (MIN_RESOLUTION_PX, MIN_RESOLUTION_PX),
        device: str = "cuda:0",
        tactile_type: str = "xense",
        variant_id: int | None = None,
    ) -> "LiveBenchmarkEnvAdapter":
        ic = ImageContract()
        ic.validate_hw(height, width, source=f"LiveBenchmarkEnvAdapter.{task_id}.camera")
        ic.validate_hw(tactile_res[0], tactile_res[1], source=f"LiveBenchmarkEnvAdapter.{task_id}.tactile")

        from sensetwin.envs.sim2real_bench import all_tasks
        from sensetwin.envs.sim2real_bench.benchmark_config import benchmark_cfg
        from sensetwin.envs.sim2real_bench.benchmark_env import BenchmarkEnv

        task = all_tasks()[task_id]
        use_tac = tactile_type != "none" and task.modality in ("tactile", "omni")
        num_variants = max(1, int(getattr(task, "num_variants", 1)))

        def _make_variant_env(vid: int):
            cfg = benchmark_cfg(
                task,
                num_envs=1,
                variant_id=int(vid),
                camera_profile="lab_real2sim",
                width=int(width),
                height=int(height),
                tactile_type=tactile_type if use_tac else "none",
                tactile_enabled=use_tac,
                tactile_res=(int(tactile_res[0]), int(tactile_res[1])),
                include_cameras=True,
                include_wrist=True,
                dual_wrist=(task.robot_mode == "aloha_bimanual"),
                device=device,
            )
            return BenchmarkEnv(cfg)

        init_vid = 0 if variant_id is None else int(variant_id)
        var_builder = _make_variant_env if (variant_id is None and num_variants > 1) else None
        return cls(
            _make_variant_env(init_vid),
            image_hw=(int(height), int(width)),
            variant_env_builder=var_builder,
            initial_variant_id=init_vid,
        )

    def _requires_pointcloud(self) -> bool:
        mod = str(getattr(self.task, "modality", "")).lower()
        return mod in ("geometric", "3d", "omni") or self.task_id.startswith(("3d_", "omni_"))

    def reset(self, *, seed: int = 0) -> dict[str, Any]:
        self._seed = int(seed)
        num_variants = max(1, int(getattr(self.task, "num_variants", 1)))
        if self._variant_env_builder is not None and num_variants > 1:
            desired_vid = int(self._seed) % num_variants
            if desired_vid != self._current_variant_id:
                self.close()
                self.raw_env = self._variant_env_builder(desired_vid)
                self._current_variant_id = desired_vid
                self._sensed_specs = None
        self._step_idx = 0
        self._episode_stratum: str | None = None
        self._times.clear()
        self._forces.clear()
        self._speeds.clear()
        self._activities.clear()
        self._tactile_baseline = None
        self.mel_stream.reset()
        self.physics_monitor.install_and_init(self)

        self.raw_env.reset(seed=self._seed, env_ids=[0])
        ctx = self.raw_env.context(0)
        ctx.scripted = True
        self._expert = self.task.controller_factory(ctx)
        self.raw_env.settle(8)
        if self._sensed_specs is None and not hasattr(self.raw_env, "read_sensed"):
            try:
                from sensetwin.envs.sensed import sensed_specs

                self._sensed_specs = sensed_specs(self.raw_env, modalities=("rgb", "depth"))
            except Exception:
                self._sensed_specs = None

        self._prev_entities = self._read_entity_poses_map()
        return self._collect_observation(peak_pair=0.0, peak_pad={})

    def _read_entity_poses_map(self) -> dict[str, np.ndarray]:
        scene = getattr(self.raw_env, "scene", None)
        if scene is None:
            raise RuntimeError(f"LiveBenchmarkEnv for {self.task_id} has no scene — refusing zero object_poses")
        names = list(getattr(scene, "benchmark_entity_names", ()) or ())
        if not names:
            cfgs = getattr(scene, "benchmark_entity_cfgs", None) or {}
            names = list(cfgs.keys())
        if not names:
            raise RuntimeError(
                f"LiveBenchmarkEnv scene for {self.task_id} exposes no benchmark_entity_names or benchmark_entity_cfgs"
            )

        poses: dict[str, np.ndarray] = {}
        for name in sorted(names):
            ent = scene[name]
            data = getattr(ent, "data", None)
            if data is None:
                raise RuntimeError(f"Benchmark entity {name!r} in {self.task_id} has no .data")
            # Native BenchmarkEnv uses root_link_pose_w (collector_entities.py:45); fallback to root_pose_w for wrappers
            pose_src = getattr(data, "root_link_pose_w", None)
            if pose_src is None:
                pose_src = getattr(data, "root_pose_w", None)
            if pose_src is None:
                raise RuntimeError(
                    f"Benchmark entity {name!r} in {self.task_id} exposes neither root_link_pose_w nor root_pose_w"
                )
            arr = _tensor_or_array_to_np(pose_src).astype(np.float32).reshape(-1, 7)[0]
            if not np.isfinite(arr).all():
                raise RuntimeError(f"Non-finite pose on benchmark entity {name!r} in {self.task_id}: {arr}")
            poses[str(name)] = arr
        return poses

    def _flat_object_poses(self, poses_map: Mapping[str, np.ndarray] | None = None) -> np.ndarray:
        mp = poses_map if poses_map is not None else self._read_entity_poses_map()
        if not mp:
            raise RuntimeError(f"Empty entity pose map in {self.task_id} — refusing zero HandoffFingerprint")
        return np.concatenate([mp[k] for k in sorted(mp)], axis=0).astype(np.float32)

    def _measure_post_step_dynamics(self) -> tuple[float, dict[str, float], float, float, dict[str, np.ndarray]]:
        peak_pair = 0.0
        for val in getattr(self.raw_env, "_last_pair_forces", {}).values():
            peak_pair = max(peak_pair, float(_tensor_or_array_to_np(val).reshape(-1)[0]))
        peak_pad = {
            k: float(_tensor_or_array_to_np(v).reshape(-1)[0])
            for k, v in getattr(self.raw_env, "_last_pad_forces", {}).items()
        }
        cur_map = self._read_entity_poses_map()
        ctx = self.raw_env.context(0)
        max_spd = float(getattr(ctx, "custom_speed", 0.0))
        for k, cur_p in cur_map.items():
            if k in self._prev_entities:
                disp = float(np.linalg.norm(cur_p[:3] - self._prev_entities[k][:3]))
                max_spd = max(max_spd, disp * float(CANONICAL_CONTROL_HZ))
        self._prev_entities = cur_map
        custom_act = float(getattr(ctx, "custom_activity", 0.0))
        active = custom_act if custom_act > 0.0 else (1.0 if (peak_pair > 0.2 or max_spd > 0.015) else 0.0)
        return peak_pair, peak_pad, max_spd, active, cur_map

    def _read_cameras_dict(self) -> dict[str, np.ndarray]:
        views = tuple(self.raw_env.cfg.sensors.observe)
        flat = _tensor_or_array_to_np(self.raw_env.read_cameras())[0]
        h, w = self.image_hw
        per_view = h * w * 3
        imgs: dict[str, np.ndarray] = {}
        for idx, vname in enumerate(views):
            chunk = flat[idx * per_view : (idx + 1) * per_view].reshape(h, w, 3)
            imgs[vname] = np.clip(np.rint(chunk * 255.0), 0.0, 255.0).astype(np.uint8)
        return imgs

    def _read_tactile_pads(self, peak_pair: float, peak_pad: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
        n_pads = len(self.codec.tactile_pads)
        h, w = self.image_hw
        if getattr(self.raw_env, "visual_tactile", None) is None:
            neutral = np.full((n_pads, h, w, 3), 128, dtype=np.uint8)
            return neutral, neutral.copy()

        snap = self.raw_env.tactile_read(
            0,
            force_n=max(peak_pad.values(), default=peak_pair),
            pad_forces=peak_pad or None,
        )
        if n_pads == 4 and "pads" in snap and all(k in snap["pads"] for k in REAL_QUAD_PAD_SUFFIXES):
            raw_pads = np.stack([snap["pads"][k].frame.rgb for k in REAL_QUAD_PAD_SUFFIXES], axis=0).astype(np.uint8)
        else:
            raw_pads = np.stack([snap["left"].frame.rgb, snap["right"].frame.rgb], axis=0).astype(np.uint8)
            if n_pads == 4 and raw_pads.shape[0] == 2:
                raise RuntimeError("Bimanual LiveBenchmarkEnv tactile_read returned only 2 pads instead of 4 quad pads")

        if self._tactile_baseline is None:
            self._tactile_baseline = raw_pads.astype(np.float32)
        diff = np.clip(np.rint((raw_pads.astype(np.float32) - self._tactile_baseline) * 2.0 + 128.0), 0.0, 255.0).astype(
            np.uint8
        )
        return diff, raw_pads

    def _capture_3d_pointcloud(self) -> np.ndarray:
        requires_3d = self._requires_pointcloud()
        if hasattr(self.raw_env, "capture_pointcloud_np"):
            pts = np.asarray(self.raw_env.capture_pointcloud_np(num_points=512), dtype=np.float32)
            if pts.ndim != 2 or pts.shape[1] < 3 or not np.isfinite(pts).all():
                raise RuntimeError(f"Invalid pointcloud shape/values from raw_env.capture_pointcloud_np: {pts.shape}")
            return pts

        try:
            from sensetwin.envs.pointcloud_capture import capture_pointclouds

            if hasattr(self.raw_env, "read_sensed"):
                sensed = self.raw_env.read_sensed()
            else:
                from sensetwin.envs.sensed import read_sensed, sensed_specs

                if self._sensed_specs is None:
                    self._sensed_specs = sensed_specs(self.raw_env, modalities=("rgb", "depth"))
                sensed = read_sensed(self.raw_env, self._sensed_specs)

            captured = capture_pointclouds(
                self.raw_env,
                (0,),
                sensed=sensed,
                num_points=512,
            )[0].points
            if captured is None:
                if requires_3d:
                    raise RuntimeError(
                        f"3D pointcloud capture returned None for required 3D/Omni task {self.task_id!r}"
                    )
                return np.zeros((512, 6), dtype=np.float32)
            pts = np.asarray(captured, dtype=np.float32)
            if not np.isfinite(pts).all():
                raise RuntimeError(f"Non-finite 3D pointcloud captured in {self.task_id!r}")
            return pts
        except Exception as exc:
            if requires_3d:
                raise RuntimeError(
                    f"Synchronized 3D pointcloud capture failed for required 3D/Omni task {self.task_id!r}: {exc}"
                ) from exc
            return np.zeros((512, 6), dtype=np.float32)

    def _synthesize_step_mel(self) -> np.ndarray:
        if not self._times:
            return np.full((MEL_BINS, 16, 1), MEL_SILENCE_LOG10, dtype=np.float32)
        ctx = self.raw_env.context(0)
        mel_all = synthesize_fast_audio_mel(
            getattr(self.task, "audio_meta", None),
            np.asarray(self._times, dtype=np.float64),
            np.asarray(self._forces, dtype=np.float64),
            np.asarray(self._speeds, dtype=np.float64),
            np.asarray(self._activities, dtype=np.float64),
            list(getattr(ctx, "custom_events", [])),
            max(0.1, len(self._times) / float(CANONICAL_CONTROL_HZ)),
            len(self._times),
            int(self._seed),
        )
        return mel_all[-1]

    def _collect_observation(
        self,
        *,
        peak_pair: float,
        peak_pad: dict[str, float],
        poses_map: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        raw_state = _tensor_or_array_to_np(self.raw_env.read_state())[0]
        policy_state = np.asarray(self.codec.sim_state_to_policy_state(raw_state), dtype=np.float32)
        imgs = self._read_cameras_dict()
        tac_diff, tac_raw = self._read_tactile_pads(peak_pair, peak_pad)
        mel = self._synthesize_step_mel()
        pc = self._capture_3d_pointcloud()
        flat_poses = self._flat_object_poses(poses_map)

        ctx = self.raw_env.context(0)
        ep_spec = getattr(ctx, "ep_spec", None)
        var_id = int(getattr(ep_spec, "variant_id", getattr(self.raw_env, "variant_id", self._current_variant_id)))
        if getattr(self, "_episode_stratum", None) is None:
            ep_params = getattr(ep_spec, "params", None)
            named_poses = getattr(ep_spec, "entity_poses", None) or poses_map or self._prev_entities
            self._episode_stratum = extract_episode_causal_stratum(
                self.task_id,
                var_id,
                ep_params,
                flat_poses,
                entity_poses=named_poses,
            )
        stratum = self._episode_stratum
        return {
            "state": policy_state,
            "images": imgs,
            "tactile": tac_diff,
            "tactile_raw": tac_raw,
            "pointcloud": pc,
            "audio_mel": mel,
            "object_poses": flat_poses,
            "peak_force_n": float(max(peak_pad.values(), default=peak_pair)),
            "variant_id": var_id,
            "causal_stratum": stratum,
        }

    def step_expert(self) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        if self._expert is None:
            raise RuntimeError("reset() must be called before step_expert()")
        ctx = self.raw_env.context(0)
        ctx.scripted = True
        ctx.step_idx = self._step_idx
        ctx.time_s = self._step_idx / float(CANONICAL_CONTROL_HZ)
        ctx.custom_activity = 0.0
        ctx.custom_speed = 0.0
        self._expert.step(ctx)
        self.raw_env.advance(render=True)
        self._step_idx += 1

        peak_pair, peak_pad, spd, active, poses_map = self._measure_post_step_dynamics()
        self._times.append(float(self._step_idx) / float(CANONICAL_CONTROL_HZ))
        self._forces.append(peak_pair)
        self._speeds.append(spd)
        self._activities.append(active)

        obs = self._collect_observation(peak_pair=peak_pair, peak_pad=peak_pad, poses_map=poses_map)
        success, metrics = self.raw_env.check_episode(0)
        return obs, bool(success), {"success": bool(success), **dict(metrics or {})}

    def step(self, policy_action: np.ndarray) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        ctx = self.raw_env.context(0)
        ctx.scripted = False
        # Clear any retained expert waypoint phase name or pending pitch stop target at handoff!
        ctx.phase = "policy_rollout"
        if hasattr(ctx, "turn_stop"):
            ctx.turn_stop = None
        ctx.step_idx = self._step_idx
        ctx.time_s = self._step_idx / float(CANONICAL_CONTROL_HZ)
        ctx.custom_activity = 0.0
        ctx.custom_speed = 0.0

        sim_target_1d = np.asarray(self.codec.policy_action_to_sim_target(policy_action), dtype=np.float32).reshape(
            1, self.codec.action_dim
        )
        target_t = torch.as_tensor(sim_target_1d, dtype=torch.float32, device=self.raw_env.device)

        if hasattr(self.raw_env, "step"):
            step_out = self.raw_env.step(target_t)
            if isinstance(step_out, tuple) and len(step_out) == 5:
                _, _, term, trunc, _ = step_out
                env_done = _flag_to_bool(term) or _flag_to_bool(trunc)
            else:
                env_done = False
        else:
            self.raw_env._apply_targets(target_t)
            self.raw_env.advance(render=True)
            env_done = False

        self._step_idx += 1
        raw_state = _tensor_or_array_to_np(self.raw_env.read_state())[0]
        policy_state = np.asarray(self.codec.sim_state_to_policy_state(raw_state), dtype=np.float32)

        peak_pair_pre = 0.0
        for val in getattr(self.raw_env, "_last_pair_forces", {}).values():
            peak_pair_pre = max(peak_pair_pre, float(_tensor_or_array_to_np(val).reshape(-1)[0]))
        poses_pre = self._read_entity_poses_map()
        self.physics_monitor.update_live_policy_physics(self.raw_env, poses_pre, policy_state, peak_pair_pre)

        peak_pair, peak_pad, spd, active, poses_map = self._measure_post_step_dynamics()
        self._times.append(float(self._step_idx) / float(CANONICAL_CONTROL_HZ))
        self._forces.append(peak_pair)
        self._speeds.append(spd)
        self._activities.append(active)

        obs = self._collect_observation(peak_pair=peak_pair, peak_pad=peak_pad, poses_map=poses_map)
        native_ok, metrics = self.raw_env.check_episode(0)
        success, out_metrics = self.physics_monitor.evaluate_policy_mode_override(
            self.raw_env,
            bool(native_ok),
            dict(metrics or {}),
            policy_state,
        )
        return obs, bool(success or env_done), {"success": bool(success), **out_metrics}

    def close(self) -> None:
        close_fn = getattr(self.raw_env, "close", None)
        if callable(close_fn):
            close_fn()


class SyntheticBenchEnv:
    """Deterministic `>=224x224` synthetic environment explicitly marked `IS_SYNTHETIC = True` (`publication_eligible=False`)."""

    IS_SYNTHETIC = True

    def __init__(
        self,
        *,
        task_id: str = "omni_03_snap_lock_lunchbox",
        robot_mode: str = "franka_robotiq",
        image_hw: tuple[int, int] = (MIN_RESOLUTION_PX, MIN_RESOLUTION_PX),
        max_steps: int = 24,
        handoff_step: int = 8,
    ) -> None:
        self.task_id = task_id
        self.robot_mode = robot_mode
        self.codec = codec_for_robot_mode(robot_mode)
        self.image_hw = (int(image_hw[0]), int(image_hw[1]))
        self.max_steps = int(max_steps)
        self.handoff_step = int(handoff_step)
        self._seed = 0
        self._step = 0
        self._variant_id = 0
        self._cue_sign = 1.0
        self._state = np.zeros((self.codec.state_dim,), dtype=np.float32)
        self._obj_pose = np.array([0.45, 0.0, 0.12, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        self.closed = False

    def reset(self, *, seed: int = 0) -> dict[str, Any]:
        self._seed = int(seed)
        self._step = 0
        self._variant_id = int(self._seed % 2)
        self._cue_sign = 1.0 if (self._variant_id == 0) else -1.0
        self._state = np.zeros((self.codec.state_dim,), dtype=np.float32)
        self._state[-1] = 0.04
        self._obj_pose = np.array([0.45, 0.02 * self._cue_sign, 0.12, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        return self.observe()

    def step_expert(self) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        act = self._state.copy()
        if self._step < self.handoff_step:
            act[0] += 0.02
        else:
            act[0] += 0.05 * self._cue_sign
        return self.step(act)

    def observe(self) -> dict[str, Any]:
        h, w = self.image_hw
        rng = np.random.default_rng((self._seed * 1009 + self._step) & 0xFFFFFFFF)
        rgb = np.full((h, w, 3), 120, dtype=np.uint8)
        rgb[:16, :16, 0] = np.uint8(128 + 40 * self._step % 100)
        imgs = {cam: rgb.copy() for cam in self.codec.cameras}

        n_pads = len(self.codec.tactile_pads)
        tac = np.full((n_pads, h, w, 3), 128, dtype=np.uint8)
        mel = np.full((MEL_BINS, 16, 1), MEL_SILENCE_LOG10, dtype=np.float32)
        force_n = 0.0

        if self._step in (max(0, self.handoff_step - 2), max(0, self.handoff_step - 1)):
            force_n = 4.5
            if self._cue_sign > 0:
                mel[32:, 8:, 0] = -1.5
                tac[:, 60:160, 60:160, 0] = 220
            else:
                mel[:32, 8:, 0] = -1.5
                tac[:, 60:160, 60:160, 2] = 36

        pc = rng.uniform(-0.1, 0.1, size=(256, 6)).astype(np.float32)
        pc[:, :3] += self._obj_pose[:3]
        pc[:, 3:] = 0.5
        return {
            "state": self._state.copy(),
            "images": imgs,
            "tactile": tac,
            "tactile_raw": tac.copy(),
            "pointcloud": pc,
            "audio_mel": mel,
            "object_poses": self._obj_pose.copy(),
            "peak_force_n": force_n,
            "variant_id": self._variant_id,
            "causal_stratum": f"variant_{self._variant_id}",
        }

    def step(self, policy_action: np.ndarray) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        act = np.asarray(policy_action, dtype=np.float32).reshape(-1)
        self._state[: act.size] = 0.5 * self._state[: act.size] + 0.5 * act
        self._step += 1
        target_goal = 0.15 * self._cue_sign
        dist = abs(float(self._state[0]) - target_goal)
        success = bool(self._step >= self.handoff_step + 4 and dist < 0.12)
        done = success or (self._step >= self.max_steps)
        progress = float(np.clip(1.0 - dist / 0.30, 0.0, 1.0))
        return self.observe(), done, {"success": success, "progress_score": progress, "goal_dist": dist}

    def close(self) -> None:
        self.closed = True


class Twin26ClosedLoopEvaluator:
    """Runs `full_episode` and `paired_contact_start` evaluations with strict `HandoffFingerprint` exclusion."""

    def __init__(
        self,
        env_factory: Callable[[], Any],
        *,
        task_id: str,
        robot_mode: str,
        max_steps: int,
        handoff_step: int = 8,
        train_seed: int = 0,
        execution_backend: str = "in_process",
        checkpoint_publication_eligible: bool = True,
    ) -> None:
        self.env_factory = env_factory
        self.task_id = task_id
        self.robot_mode = robot_mode
        self.codec = codec_for_robot_mode(robot_mode)
        self.max_steps = int(max_steps)
        self.handoff_step = int(handoff_step)
        self.train_seed = int(train_seed)
        self.execution_backend = execution_backend
        self.checkpoint_publication_eligible = bool(checkpoint_publication_eligible)

    def _capture_fingerprint(
        self,
        obs: Mapping[str, Any],
        bank: StreamingEventBank,
        *,
        seed: int,
        step: int,
    ) -> HandoffFingerprint:
        if "object_poses" not in obs or obs["object_poses"] is None:
            raise ValueError("paired_contact_start requires explicit physical 'object_poses' in observation")
        st = np.asarray(self.codec.sim_state_to_policy_state(np.asarray(obs["state"], dtype=np.float32)), dtype=np.float32)
        obj = np.asarray(obs["object_poses"], dtype=np.float32)
        if obj.size == 0:
            raise ValueError("paired_contact_start requires non-empty 'object_poses' for HandoffFingerprint")
        return HandoffFingerprint(
            episode_seed=int(seed),
            handoff_step=int(step),
            robot_state=st.copy(),
            object_poses=obj.copy(),
            history_digest=compute_event_bank_digest(bank),
        )

    def run_single_episode(
        self,
        adapter: UnifiedTwin26PolicyAdapter,
        *,
        seed: int,
        mode: str = "full_episode",
        intervention: str = "clean",
        reference_fingerprint: HandoffFingerprint | None = None,
        donor_mel_frames: list[np.ndarray] | None = None,
        donor_tac_frames: list[np.ndarray] | None = None,
        donor_tac_raw_frames: list[np.ndarray] | None = None,
        donor_tac_descs: list[np.ndarray] | None = None,
    ) -> dict[str, Any]:
        if mode not in ("full_episode", "paired_contact_start"):
            raise ValueError(f"mode must be 'full_episode' or 'paired_contact_start'; got {mode!r}")
        if intervention not in CAUSAL_INTERVENTIONS:
            raise ValueError(f"Unknown intervention {intervention!r}")

        env = self.env_factory()
        is_synthetic = bool(getattr(env, "IS_SYNTHETIC", False))
        try:
            monitor = TaskPhysicsMonitor(self.task_id)
            obs = env.reset(seed=int(seed))
            monitor.install_and_init(env)
            variant_id = int(obs.get("variant_id", 0))
            causal_stratum = str(
                obs.get("causal_stratum")
                or extract_episode_causal_stratum(self.task_id, variant_id, obs.get("ep_params"), obs.get("object_poses"))
            )

            prefix_bank = StreamingEventBank(
                history_steps=72,
                num_tactile_pads=len(self.codec.tactile_pads),
                intervention="clean",
                seed=seed,
            )
            adapter.reset(seed=seed)
            adapter.event_bank.intervention = intervention
            if donor_mel_frames is not None:
                adapter.attach_raw_swap_donors(
                    donor_mel_frames,
                    donor_tac_frames,
                    donor_tac_descs,
                    donor_tac_raw_frames=donor_tac_raw_frames,
                )

            step = 0
            done = False
            info: dict[str, Any] = {}
            fingerprint: HandoffFingerprint | None = None
            handoff_match_report: dict[str, Any] | None = None
            latencies_ms: list[float] = []

            if mode == "paired_contact_start":
                while step < min(self.handoff_step, self.max_steps) and not done:
                    mel_arr = np.asarray(obs["audio_mel"], dtype=np.float32)
                    mel2d = mel_arr[:, :, 0] if mel_arr.ndim == 3 else mel_arr
                    prefix_bank.push_tick(mel2d, np.asarray(obs["tactile"], dtype=np.uint8))
                    adapter.observe_tick(obs, update_event_bank=False, notify_worker=False)
                    obs, done, info = env.step_expert()
                    step += 1

                mel_arr = np.asarray(obs["audio_mel"], dtype=np.float32)
                mel2d = mel_arr[:, :, 0] if mel_arr.ndim == 3 else mel_arr
                prefix_bank.push_tick(mel2d, np.asarray(obs["tactile"], dtype=np.uint8))
                fingerprint = self._capture_fingerprint(obs, prefix_bank, seed=seed, step=step)

                if reference_fingerprint is not None:
                    _, handoff_match_report = reference_fingerprint.compare(fingerprint)
                else:
                    handoff_match_report = {"matched": True, "is_reference": True}

                forked_bank = prefix_bank.clone(intervention=intervention, seed=seed)
                adapter.executor.clear()
                adapter.event_bank = forked_bank
                if donor_mel_frames is not None:
                    adapter.attach_raw_swap_donors(
                        donor_mel_frames,
                        donor_tac_frames,
                        donor_tac_descs,
                        donor_tac_raw_frames=donor_tac_raw_frames,
                    )

            while not done and step < self.max_steps:
                if not (mode == "paired_contact_start" and step == self.handoff_step):
                    adapter.observe_tick(obs, update_event_bank=True, notify_worker=True)
                else:
                    adapter.observe_tick(obs, update_event_bank=False, notify_worker=True)

                monitor.observe_policy_step(env, step, obs)
                t0 = time.perf_counter()
                act = adapter.act_step(sample_seed=seed * 100 + step, return_sim_target=False)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                obs, done, info = env.step(act)
                step += 1

            success = bool(info.get("success", False))
            ps = monitor.compute_progress_score(success, info)
            return {
                "seed": int(seed),
                "variant_id": variant_id,
                "causal_stratum": causal_stratum,
                "mode": mode,
                "intervention": intervention,
                "is_synthetic_env": is_synthetic,
                "steps": step,
                "success": success,
                "progress_score": round(ps, 4),
                "replans": int(adapter.replan_count),
                "execute_steps": CANONICAL_EXECUTE_STEPS,
                "mean_step_latency_ms": round(float(np.mean(latencies_ms)) if latencies_ms else 0.0, 3),
                "p95_step_latency_ms": round(float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0, 3),
                "fingerprint": fingerprint,
                "handoff_match": handoff_match_report,
                "recorded_mel_frames": [m.copy() for m in adapter._mel_ring],
                "recorded_tac_frames": [tf.copy() for tf in adapter._tac_ring],
                "recorded_tac_raw_frames": [tr.copy() for tr in adapter._tac_raw_ring],
                "recorded_tactile_descs": [t.copy() for t in adapter.event_bank._tactile_raw],
            }
        finally:
            close_fn = getattr(env, "close", None)
            if callable(close_fn):
                close_fn()

    def evaluate_suite(
        self,
        adapter: UnifiedTwin26PolicyAdapter,
        *,
        seeds: Sequence[int] = (10000, 10001, 10002, 10003),
        mode: str = "full_episode",
        interventions: Sequence[str] = ("clean",),
        reference_fingerprints: Mapping[int, HandoffFingerprint] | None = None,
        out_json: str | Path | None = None,
    ) -> dict[str, Any]:
        """Evaluates across seeds & interventions, ALWAYS executing `'clean'` first and excluding mismatched handoffs."""
        per_intervention: dict[str, Any] = {}
        ref_fps: dict[int, HandoffFingerprint] = dict(reference_fingerprints or {})
        clean_histories: list[dict[str, Any]] = []
        any_synthetic = False

        ordered_interventions = list(dict.fromkeys(["clean", *interventions]))

        for intv in ordered_interventions:
            all_trials: list[dict[str, Any]] = []
            matched_trials: list[dict[str, Any]] = []
            mismatches = 0

            for idx, s in enumerate(seeds):
                donor_mel = None
                donor_tac_f = None
                donor_tac_raw_f = None
                donor_tac_d = None
                if intv in ("swap_same", "swap_mismatch"):
                    cur_hist = next((h for h in clean_histories if h["seed"] == int(s)), None)
                    if cur_hist is None:
                        raise RuntimeError(f"Missing clean reference history for seed={s} before {intv}")
                    cur_stratum = cur_hist["causal_stratum"]
                    candidates = [
                        h
                        for h in clean_histories
                        if (
                            (h["causal_stratum"] == cur_stratum)
                            if intv == "swap_same"
                            else (h["causal_stratum"] != cur_stratum)
                        )
                        and h["seed"] != int(s)
                    ]
                    if not candidates:
                        req_desc = (
                            f"another evaluated seed sharing causal_stratum={cur_stratum!r}"
                            if intv == "swap_same"
                            else f"another evaluated seed with causal_stratum != {cur_stratum!r}"
                        )
                        raise ValueError(
                            f"Causal intervention {intv!r} on seed={s} requires {req_desc}; "
                            "refusing arbitrary donor fallback"
                        )
                    donor = candidates[idx % len(candidates)]
                    donor_mel = donor["recorded_mel_frames"]
                    donor_tac_f = donor["recorded_tac_frames"]
                    donor_tac_raw_f = donor["recorded_tac_raw_frames"]
                    donor_tac_d = donor["recorded_tactile_descs"]

                res = self.run_single_episode(
                    adapter,
                    seed=int(s),
                    mode=mode,
                    intervention=intv,
                    reference_fingerprint=ref_fps.get(int(s)),
                    donor_mel_frames=donor_mel,
                    donor_tac_frames=donor_tac_f,
                    donor_tac_raw_frames=donor_tac_raw_f,
                    donor_tac_descs=donor_tac_d,
                )
                any_synthetic = any_synthetic or bool(res["is_synthetic_env"])

                if intv == "clean":
                    if res["fingerprint"] is not None and int(s) not in ref_fps:
                        ref_fps[int(s)] = res["fingerprint"]
                    clean_histories.append(res)

                is_matched = True
                if mode == "paired_contact_start" and res["handoff_match"] is not None:
                    is_matched = bool(res["handoff_match"]["matched"])
                    if not is_matched:
                        mismatches += 1

                clean_trial = {
                    k: v
                    for k, v in res.items()
                    if k
                    not in (
                        "fingerprint",
                        "recorded_mel_frames",
                        "recorded_tac_frames",
                        "recorded_tac_raw_frames",
                        "recorded_tactile_descs",
                    )
                }
                clean_trial["paired_valid"] = is_matched
                all_trials.append(clean_trial)
                if is_matched:
                    matched_trials.append(clean_trial)

            if intv == "clean" and any(x in ordered_interventions for x in ("swap_same", "swap_mismatch")):
                validate_donor_strata_coverage(
                    {int(h["seed"]): str(h["causal_stratum"]) for h in clean_histories},
                    ordered_interventions,
                )

            if intv not in interventions:
                continue

            sr = float(np.mean([1.0 if tr["success"] else 0.0 for tr in matched_trials])) if matched_trials else 0.0
            ps = float(np.mean([tr["progress_score"] for tr in matched_trials])) if matched_trials else 0.0
            per_intervention[intv] = {
                "episodes_attempted": len(all_trials),
                "paired_matched_episodes": len(matched_trials),
                "unpaired_excluded_episodes": mismatches,
                "handoff_mismatches": mismatches,
                "pairing_coverage_rate": (
                    round(len(matched_trials) / max(1, len(all_trials)), 4)
                    if mode == "paired_contact_start"
                    else 1.0
                ),
                "success_rate": round(sr, 4),
                "mean_progress_score": round(ps, 4),
                "trials": all_trials,
            }

        eval_backend = "synthetic" if any_synthetic else "live_benchmark_env"
        pub_eligible = (
            self.checkpoint_publication_eligible
            and eval_backend == "live_benchmark_env"
            and self.execution_backend in ("in_process", "external_real")
        )

        report = {
            "schema_version": "twin26.eval_report.v2",
            "task_id": self.task_id,
            "robot_mode": self.robot_mode,
            "policy_id": adapter.descriptor.policy_id,
            "display_name": adapter.descriptor.display_name,
            "train_seed": self.train_seed,
            "mode": mode,
            "eval_backend": eval_backend,
            "execution_backend": self.execution_backend,
            "publication_eligible": bool(pub_eligible),
            "contracts": {
                "min_resolution_px": MIN_RESOLUTION_PX,
                "chunk_size": 8,
                "execute_steps": 4,
                "control_hz": 30,
                "replan_hz": 7.5,
            },
            "results_by_intervention": per_intervention,
        }
        if out_json is not None:
            out_p = Path(out_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        return report
