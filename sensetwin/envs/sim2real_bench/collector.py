"""Unified Hot-Reset Multi-Episode Headless Stress-Tester & OSL Multi-Modal HDF5 Collector for Sim2Real Bench.

Key features:
  - Groups randomized episodes by `variant_id` so OVRTX / Newton initializes ONLY ONCE per geometry variant,
    then hot-resets robot + dynamic + kinematic objects in <50 ms per episode (10x+ faster than cold restart!).
  - Mounts BOTH third-person `camera_scene` AND authentic bolted eye-in-hand `camera_wrist` (Franka/Robotiq or ALOHA 2).
  - Records synchronized 30 Hz OSL HDF5 matching `tools/collect_omni01_scarlett_xlr_h5.py` + `policy/` loaders:
      observation.state, action, observation.images.scene, observation.images.wrist (+ wrist_left/right for ALOHA),
      pointcloud_fused:workspace (512x6 GPU FPS), tactile RGB+depth (128x128), force:jaw_6d, audio:mic (64x16 Log-Mel).
  - Strict quality gate: retries failed seeds and ONLY saves verified `success=True` episodes!
"""
from __future__ import annotations

import json
import os
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from sensetwin.paths import REPO_ROOT
from types import SimpleNamespace
from typing import Any

import h5py
from .inter_arm import InterArmGate

import numpy as np
import scipy.signal
import torch
from PIL import Image

from isaaclab.sim import SimulationContext
from isaaclab.sim.utils import get_current_stage
from isaaclab_experimental.envs.interactive_scene_warp import InteractiveSceneWarp

from sensetwin.envs.cfg_manipulation import ManipulationTaskCfg
from sensetwin.envs.kit import table_cfg
from sensetwin.envs.sim2real_bench.aloha_workcell import (
    ALOHA2_LEFT_BASE_POS,
    ALOHA2_LEFT_BASE_YAW,
    ALOHA2_RIGHT_BASE_POS,
    ALOHA2_RIGHT_BASE_YAW,
    ALOHA2_TABLE_POS,
    ALOHA2_TABLE_SIZE,
    install_aloha2_workcell,
)
from sensetwin.envs.sim2real_bench.mesh_kit import install_lab_studio
from sensetwin.envs.sim2real_bench.multimodal_sensors import (
    MetricDepthPointCloudSensor,
    VisuoTactileSensor,
    compute_tactile_diff_u8,
)
from sensetwin.envs.sim2real_bench.randomization import EpisodeSpec
from sensetwin.envs.sim2real_bench.servos import AlohaBimanualServo, FrankaRobotiqServo
from sensetwin.robots.robotiq import width_for_angle
from sensetwin.sensors.kinds import SensorCfg
from sensetwin.sensors.presets import (
    LAB_REAL2SIM_WRIST_EYE,
    LAB_REAL2SIM_WRIST_LOOKAT,
    LAB_REAL2SIM_WRIST_UP,
    REALSENSE_D405_FOV_DEG,
    ROBOTIQ_BASE_BIND,
)
from sensetwin.sensors.vision.camera import camera_cfg, camera_mounts, pre_render_ovrtx_cameras
from sensetwin.sim.deps import AssetBaseCfg, DomeLightCfg, InteractiveSceneCfg, configclass
from sensetwin.sim.deps.newton_pair_force import PairNormalForce

WS_ROOT = Path(os.environ.get("WORLDSONUS_ROOT", str(REPO_ROOT / "third-party" / "worldsonus-physics")))
MAPPER_ROOT = Path(os.environ.get("PHYSICAL_MAPPER_ROOT", str(REPO_ROOT / "third-party" / "physical-mapper")))
try:
    if WS_ROOT.is_dir() and str(WS_ROOT) not in sys.path:
        sys.path.insert(0, str(WS_ROOT))
except OSError:
    pass


def _build_mel_filterbank(sr: int = 48000, n_fft: int = 1024, n_mels: int = 64, fmin: float = 60.0, fmax: float = 20000.0) -> np.ndarray:
    def hz_to_mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel_to_hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz = mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        fl, fc, fr = bins[m - 1], bins[m], bins[m + 1]
        if fc == fl:
            fc = fl + 1
        if fr == fc:
            fr = fc + 1
        for k in range(fl, min(fc, fb.shape[1])):
            fb[m - 1, k] = (k - fl) / float(fc - fl)
        for k in range(fc, min(fr, fb.shape[1])):
            fb[m - 1, k] = (fr - k) / float(fr - fc)
    return fb


_MEL_FB = _build_mel_filterbank()


def waveform_to_causal_logmel(wave_48k: np.ndarray, total_steps: int, sr: int = 48000) -> np.ndarray:
    """Convert 48 kHz waveform to (total_steps, 64, 16, 1) causal Log-Mel aligned at 30 Hz."""
    _, _, Zxx = scipy.signal.stft(wave_48k, fs=sr, nperseg=1024, noverlap=1024 - 200, boundary="zeros")
    power = np.abs(Zxx) ** 2
    mel_spec = np.log10(_MEL_FB @ power + 1e-8).astype(np.float32)
    out = np.full((total_steps, 64, 16, 1), -8.0, dtype=np.float32)
    n_cols = mel_spec.shape[1]
    for step in range(total_steps):
        end_col = min(n_cols, (step + 1) * 8)
        start_col = end_col - 16
        if start_col >= 0:
            out[step, :, :, 0] = mel_spec[:, start_col:end_col]
        elif end_col > 0:
            valid = mel_spec[:, 0:end_col]
            out[step, :, -valid.shape[1] :, 0] = valid
    return out


@torch.no_grad()
def fast_gpu_fps(xyz_np: np.ndarray, rgb_u8: np.ndarray, device: torch.device, n_pts: int = 512) -> np.ndarray:
    """ROI-focused GPU farthest-point sampling returning (n_pts, 6) float32 [x, y, z, r01, g01, b01]."""
    if len(xyz_np) == 0:
        return np.zeros((n_pts, 6), dtype=np.float32)
    roi = (
        (xyz_np[:, 0] >= 0.16) & (xyz_np[:, 0] <= 0.78)
        & (xyz_np[:, 1] >= -0.34) & (xyz_np[:, 1] <= 0.34)
        & (xyz_np[:, 2] >= -0.008) & (xyz_np[:, 2] <= 0.45)
    )
    if roi.sum() >= n_pts:
        xyz_use, rgb_use = xyz_np[roi], rgb_u8[roi]
    else:
        xyz_use, rgb_use = xyz_np, rgb_u8
    if len(xyz_use) > 4096:
        stride = len(xyz_use) // 4096
        xyz_use = xyz_use[::stride][:4096]
        rgb_use = rgb_use[::stride][:4096]
    pts = torch.from_numpy(xyz_use).to(device, dtype=torch.float32)
    n = pts.shape[0]
    if n < n_pts:
        rep = (n_pts + n - 1) // n
        pts_rep = pts.repeat(rep, 1)[:n_pts].cpu().numpy()
        rgb_rep = np.tile(rgb_use, (rep, 1))[:n_pts].astype(np.float32) / 255.0
        return np.concatenate([pts_rep, rgb_rep], axis=-1)
    sel = torch.zeros(n_pts, dtype=torch.long, device=device)
    dist = torch.full((n,), 1e10, dtype=torch.float32, device=device)
    far = 0
    for i in range(n_pts):
        sel[i] = far
        d = ((pts - pts[far : far + 1]) ** 2).sum(dim=-1)
        dist = torch.minimum(dist, d)
        far = int(torch.argmax(dist).item())
    idx = sel.cpu().numpy()
    return np.concatenate([xyz_use[idx].astype(np.float32), rgb_use[idx].astype(np.float32) / 255.0], axis=-1)


def _lookat_opengl_quat_xyzw(
    eye: tuple[float, float, float] | np.ndarray,
    lookat: tuple[float, float, float] | np.ndarray,
    up: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 1.0),
) -> tuple[float, float, float, float]:
    """Convert `(eye, lookat, up)` into an exact OpenGL camera-to-world quaternion `(x, y, z, w)` for IsaacLab Newton."""
    e = np.asarray(eye, dtype=np.float64)
    l = np.asarray(lookat, dtype=np.float64)
    u = np.asarray(up, dtype=np.float64)
    fwd = l - e
    fwd /= np.linalg.norm(fwd) + 1e-12
    right = np.cross(fwd, u)
    right /= np.linalg.norm(right) + 1e-12
    up_o = np.cross(right, fwd)
    up_o /= np.linalg.norm(up_o) + 1e-12
    R = np.column_stack([right, up_o, -fwd])
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    return (float(x / n), float(y / n), float(z / n), float(w / n))


def make_named_world_camera(
    name: str,
    eye: tuple[float, float, float],
    lookat: tuple[float, float, float],
    fov_deg: float,
    width: int = 320,
    height: int = 240,
    dt: float = 1.0 / 30.0,
    up: tuple[float, float, float] = (0.0, 0.0, 1.0),
):
    entry = SensorCfg(
        name=name, kind="camera", role="record", bind="world",
        eye=eye, lookat=lookat, up=up,
        projection="perspective", fov_deg=fov_deg, width=width, height=height,
        clipping_range=(0.005, 1000.0), update_period=dt,
    )
    return camera_cfg(camera_mounts((entry,))[0], update_period=dt, renderer="ovrtx")


def make_wrist_camera(
    name: str,
    robot_mode: str,
    side: str = "single",
    width: int = 320,
    height: int = 240,
    dt: float = 1.0 / 30.0,
):
    """Authentic bolted eye-in-hand RealSense D405 (hand-eye calibrated) / ALOHA wrist camera."""
    if robot_mode == "franka_robotiq":
        # Exact hand-eye calibrated RealSense D405 bolted to Robotiq 2F-85 base (`assets/franka_fr3/handeye/`)
        entry = SensorCfg(
            name=name, kind="camera", role="record",
            bind=ROBOTIQ_BASE_BIND, frame="relative",
            eye=LAB_REAL2SIM_WRIST_EYE,
            lookat=LAB_REAL2SIM_WRIST_LOOKAT,
            up=LAB_REAL2SIM_WRIST_UP,
            projection="perspective", fov_deg=REALSENSE_D405_FOV_DEG, width=width, height=height,
            clipping_range=(0.026, 100.0), update_period=dt,
        )
    else:
        arm_root = "RobotLeft" if side == "left" else "RobotRight"
        bind = (
            f"{arm_root}/Geometry/aloha_base_link/aloha_shoulder_link/aloha_upper_arm_link/"
            f"aloha_upper_forearm_link/aloha_lower_forearm_link/aloha_wrist_link/aloha_gripper_link"
        )
        entry = SensorCfg(
            name=name, kind="camera", role="record",
            bind=bind, frame="relative",
            eye=(0.032, 0.0, 0.056),
            lookat=(0.190, 0.0, -0.015),
            up=(0.0, 0.0, 1.0),
            projection="perspective", fov_deg=72.0, width=width, height=height,
            clipping_range=(0.015, 100.0), update_period=dt,
        )
    return camera_cfg(camera_mounts((entry,))[0], update_period=dt, renderer="ovrtx")


def _extract_rgb_u8(cam_sensor) -> np.ndarray:
    rgb = cam_sensor.data.output["rgb"][0][..., :3].detach().cpu().numpy()
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(rgb)


def _read_robot_state_action(
    scene,
    servo,
    robot_mode: str,
    state_mode: str = "real8",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read synchronized proprioceptive state, commanded action, and full auxiliary telemetry.

    In `state_mode="real8"` (Sim2Real-aligned default for Franka+Robotiq):
      - `state`:  8-D `[q_arm(7), full_gripper_width_m(1)]` matching `real_world/aligner.py` 1:1
      - `action`: 8-D `[qt_arm(7), target_full_gripper_width_m(1)]` in physical meters `[0, 0.085]`
      - `extra`:  16-D `[dq_arm(7), ee_p(3), ee_q(4), q_drv_rad(1), qt_drv_rad(1)]`
    """
    if robot_mode == "franka_robotiq":
        art = scene["robot"]
        q_arm = art.data.joint_pos.torch[0, servo.arm_ids].detach().cpu().numpy().astype(np.float32)
        dq_arm = art.data.joint_vel.torch[0, servo.arm_ids].detach().cpu().numpy().astype(np.float32)
        qt_arm = art.data.joint_pos_target.torch[0, servo.arm_ids].detach().cpu().numpy().astype(np.float32)
        q_drv = float(art.data.joint_pos.torch[0, servo.driver_ids[0]].item()) if servo.driver_ids else 0.0
        qt_drv = float(art.data.joint_pos_target.torch[0, servo.driver_ids[0]].item()) if servo.driver_ids else 0.0
        w_cur_m = float(np.clip(2.0 * float(width_for_angle(torch.tensor(q_drv, dtype=torch.float32)).item()), 0.0, 0.085))
        w_tgt_m = float(np.clip(2.0 * float(width_for_angle(torch.tensor(qt_drv, dtype=torch.float32)).item()), 0.0, 0.085))
        ee_p = servo.tool_pos()[0].detach().cpu().numpy().astype(np.float32)
        ee_q = art.data.body_link_pose_w.torch[0, servo.hand_id, 3:7].detach().cpu().numpy().astype(np.float32)
        extra = np.concatenate([dq_arm, ee_p, ee_q, [q_drv, qt_drv]]).astype(np.float32)  # 16-D
        if state_mode == "full22":
            state = np.concatenate([q_arm, [q_drv], dq_arm, ee_p, ee_q]).astype(np.float32)  # 22-D legacy
            action = np.concatenate([qt_arm, [qt_drv]]).astype(np.float32)                  # 8-D legacy
        else:
            state = np.concatenate([q_arm, [w_cur_m]]).astype(np.float32)                   # 8-D real-aligned
            action = np.concatenate([qt_arm, [w_tgt_m]]).astype(np.float32)                 # 8-D real-aligned
        return state, action, extra
    else:
        st_parts, act_parts, ext_parts = [], [], []
        for rname, arm_s in (("robot_left", servo.left), ("robot_right", servo.right)):
            art = scene[rname]
            q_a = art.data.joint_pos.torch[0, arm_s.arm_ids].detach().cpu().numpy().astype(np.float32)
            dq_a = art.data.joint_vel.torch[0, arm_s.arm_ids].detach().cpu().numpy().astype(np.float32)
            qt_a = art.data.joint_pos_target.torch[0, arm_s.arm_ids].detach().cpu().numpy().astype(np.float32)
            q_f = float(art.data.joint_pos.torch[0, arm_s.finger_ids[0]].item())
            qt_f = float(art.data.joint_pos_target.torch[0, arm_s.finger_ids[0]].item())
            ee_p = arm_s.tool_pos()[0].detach().cpu().numpy().astype(np.float32)
            ee_q = art.data.body_link_pose_w.torch[0, arm_s.hand_id, 3:7].detach().cpu().numpy().astype(np.float32)
            if state_mode == "full22":
                st_parts.append(np.concatenate([q_a, [q_f], dq_a, ee_p, ee_q]))
            else:
                st_parts.append(np.concatenate([q_a, [q_f]]))
            act_parts.append(np.concatenate([qt_a, [qt_f]]))
            ext_parts.append(np.concatenate([dq_a, ee_p, ee_q]))
        return (
            np.concatenate(st_parts).astype(np.float32),
            np.concatenate(act_parts).astype(np.float32),
            np.concatenate(ext_parts).astype(np.float32),
        )


def _hot_reset_episode(
    sim,
    scene,
    servo,
    entities: dict[str, Any],
    default_entity_poses: dict[str, torch.Tensor],
    spec: EpisodeSpec,
    robot_mode: str,
    sim_dt: float,
    headless: bool,
):
    """Sub-50ms in-place reset of robot joints (+noise) and all dynamic/kinematic rigid entities."""
    device = "cuda:0"
    zero_vel = torch.zeros((1, 6), dtype=torch.float32, device=device)

    # 0. Clear MuJoCo-Warp internal solver buffers (qacc_warmstart, qfrc_applied, ctrl, act, xfrc_applied)
    #    so active contact impulses from the previous episode never poison episode N+1!
    try:
        pm = sim.physics_manager
        solver = pm.get_solver() if hasattr(pm, "get_solver") else getattr(pm, "_solver", None)
        state_0 = pm.get_state_0() if hasattr(pm, "get_state_0") else getattr(pm, "_state_0", None)
        if solver is not None and state_0 is not None and hasattr(solver, "reset"):
            solver.reset(state_0)
    except Exception:
        pass

    # 1. Reset robot arm(s) with optional start joint noise
    arm_map = [("robot", servo)] if robot_mode == "franka_robotiq" else [("robot_left", servo.left), ("robot_right", servo.right)]
    for rname, arm_s in arm_map:
        art = scene.articulations[rname]
        q_init = art.data.default_joint_pos.torch.clone()
        q_vel = torch.zeros_like(art.data.default_joint_vel.torch)
        noise = spec.robot_joint_noise.get(rname)
        if noise is not None and len(noise) == len(arm_s.arm_ids):
            lim = art.data.joint_pos_limits.torch[:, arm_s.arm_ids]
            dn = torch.tensor(noise, dtype=torch.float32, device=device).unsqueeze(0)
            q_init[:, arm_s.arm_ids] = (q_init[:, arm_s.arm_ids] + dn).clamp(lim[:, :, 0] + 0.05, lim[:, :, 1] - 0.05)
        art.write_joint_state_to_sim(q_init, q_vel)
        art.set_joint_position_target(q_init)

    # 2. Reset all rigid objects (both dynamic and kinematic fixtures!)
    for ename in entities:
        ent = scene[ename]
        if not hasattr(ent, "write_root_pose_to_sim"):
            continue
        if ename in spec.entity_poses:
            p7 = torch.tensor([spec.entity_poses[ename]], dtype=torch.float32, device=device)
        else:
            p7 = default_entity_poses[ename].clone()
        ent.write_root_pose_to_sim(p7)
        if hasattr(ent, "write_root_velocity_to_sim"):
            ent.write_root_velocity_to_sim(zero_vel)

    scene.write_data_to_sim()
    sim.forward()
    scene.update(0.0)
    # Refit Newton BVH immediately so 3D pointcloud & GelSight rays see newly moved kinematic fixtures
    try:
        model = sim.physics_manager.get_model()
        state = sim.physics_manager.get_state_0()
        if model.bvh_shapes is None:
            model.bvh_build_shapes(state)
        else:
            model.bvh_refit_shapes(state)
    except Exception:
        pass
    if not headless:
        try:
            sim.render_context.reset_transform_cadence()
        except Exception:
            pass

    # 3. Settle physics cleanly for 8 sub-frames
    for _ in range(8):
        sim.step(render=False)
        scene.update(sim_dt)


def _synthesize_fast_audio_mel(
    audio_meta,
    times_a: np.ndarray,
    forces_a: np.ndarray,
    speeds_a: np.ndarray,
    act_a: np.ndarray,
    impulses: list[tuple[float, float, str]],
    duration_s: float,
    total_steps: int,
    seed: int,
) -> np.ndarray:
    """Fast (<0.2s/ep) 48 kHz Clatter physical synthesis -> (T, 64, 16, 1) causal Log-Mel."""
    try:
        from worldsonus.physical_synthesis import SR, PhysicalSynthesizer, SynthesisConfig, causal_hold, impulse_train
        _has_ws = MAPPER_ROOT.is_dir()
    except Exception:
        _has_ws = False
    if not _has_ws:
        sr = 48000
        n_s = max(4800, int(round(duration_s * sr)))
        t_s = np.arange(n_s, dtype=np.float64) / float(sr)
        rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
        f_i = np.interp(t_s, times_a, forces_a) if len(times_a) else np.zeros_like(t_s)
        v_i = np.interp(t_s, times_a, speeds_a) if len(times_a) else np.zeros_like(t_s)
        a_i = np.interp(t_s, times_a, act_a) if len(times_a) else np.zeros_like(t_s)
        env = np.clip(f_i / 25.0, 0.0, 1.5) * np.clip(v_i / 0.2, 0.05, 1.5) * (a_i > 0.02)
        wav = rng.standard_normal(n_s) * 0.03 * env
        f0 = 780.0 / max(0.25, float(getattr(audio_meta, "mass_kg", 0.15)) ** 0.33)
        decay = 18.0 * float(getattr(audio_meta, "damping_scale", 1.0))
        for ti, ei, _ in impulses:
            i0 = int(round(float(ti) * sr))
            if 0 <= i0 < n_s and ei > 0.0:
                ln = min(int(0.18 * sr), n_s - i0)
                dt = np.arange(ln, dtype=np.float64) / float(sr)
                amp = min(0.65, math.sqrt(float(ei)) * 1.8)
                wav[i0 : i0 + ln] += amp * np.exp(-decay * dt) * (
                    0.65 * np.sin(2.0 * math.pi * f0 * dt) + 0.35 * np.sin(2.0 * math.pi * 2.41 * f0 * dt)
                )
        return waveform_to_causal_logmel(wav.astype(np.float32), total_steps, sr=sr)

    n_chunks = (int(round(duration_s * SR)) + 4799) // 4800
    n_samples = n_chunks * 4800
    s_times = np.arange(n_samples, dtype=np.float64) / float(SR)
    f_s = causal_hold(times_a, forces_a, s_times, end_time=duration_s)
    v_s = causal_hold(times_a, speeds_a, s_times, end_time=duration_s)
    a_s = causal_hold(times_a, act_a, s_times, end_time=duration_s)
    inputs = np.zeros((n_samples, 4), dtype=np.float64)
    inputs[:, 0] = np.where(a_s > 0.05, f_s, 0.0)
    inputs[:, 1] = np.where(a_s > 0.05, v_s, 0.0)
    inputs[:, 2] = a_s
    inputs[:, 3] = 0.0002
    ev = [(float(t), float(e)) for t, e, _ in impulses if 0.0 <= t < duration_s and e > 0.0]
    energy = impulse_train(ev, n_samples)

    synth = PhysicalSynthesizer(
        MAPPER_ROOT,
        SynthesisConfig(
            material=audio_meta.material,
            mechanism=audio_meta.mechanism,
            seed=int(seed),
            mass_kg=float(audio_meta.mass_kg),
            damping_scale=float(audio_meta.damping_scale),
            source_gain=1.2,
            shaker_preset=int(audio_meta.shaker_preset),
            texture_cutoff_hz=float(audio_meta.texture_cutoff_hz),
        ),
    )
    wave_48k = np.concatenate([synth.push(energy[k : k + 4800], inputs[k : k + 4800]) for k in range(0, n_samples, 4800)])
    synth.close()
    return waveform_to_causal_logmel(wave_48k, total_steps, sr=SR)


def collect_benchmark_dataset(
    task,
    *,
    num_episodes: int = 10,
    base_seed: int = 1000,
    headless: bool = False,
    out_dir: Path | None = None,
    max_attempts_per_ep: int = 3,
    record_all_modalities: bool = True,
    tactile_res: int | tuple[int, int] | None = None,
    tactile_type: str = "xense",
    tactile_repr: str = "diff",
    tactile_diff_gain: float = 2.0,
    state_mode: str = "real8",
    camera_profile: str = "lab_real2sim",
    pc_points: int = 512,
    variant_ids: list[int] | None = None,
) -> dict[str, Any]:
    """Run multi-episode randomized stress-test (`headless=True`) or Sim2Real-aligned OSL HDF5 collection (`headless=False`)."""
    from sensetwin.envs.sim2real_bench.harness import (
        OUT_ROOT,
        Mp4PipeWriter,
        _apply_episode_appearance,
        build_per_pad_force_monitors,
        hide_sensor_guides,
        make_aloha_cfg,
        make_franka_robotiq_cfg,
        resolve_task_camera_with_up,
    )

    t_wall0 = time.monotonic()
    tactile_type = str(tactile_type).lower().strip()
    tactile_repr = str(tactile_repr).lower().strip()
    state_mode = str(state_mode).lower().strip()
    if tactile_res is None:
        tac_size_wh: tuple[int, int] = (96, 168) if tactile_type == "xense" else (160, 120)
    elif isinstance(tactile_res, (tuple, list)):
        tac_size_wh = (int(tactile_res[0]), int(tactile_res[1]))
    else:
        tac_size_wh = (int(tactile_res), int(tactile_res))

    out_dir = out_dir or (OUT_ROOT / task.task_id / ("stress_test" if headless else "dataset_osl"))
    out_dir.mkdir(parents=True, exist_ok=True)
    h5_path = out_dir / f"{task.task_id}_episodes.h5"
    driver_dir = out_dir / "contact_drivers"
    vis_dir = out_dir / "visuals"
    if not headless:
        driver_dir.mkdir(parents=True, exist_ok=True)
        vis_dir.mkdir(parents=True, exist_ok=True)

    sim_dt = 1.0 / 240.0
    control_hz = 30
    decimation = int(round((1.0 / control_hz) / sim_dt))
    total_steps = int(round(task.duration_s * control_hz))
    n_variants = max(1, int(getattr(task, "num_variants", 1)))
    active_vids = [int(v) % n_variants for v in variant_ids] if variant_ids else list(range(n_variants))
    # Preserve order while deduplicating
    active_vids = list(dict.fromkeys(active_vids))

    # Distribute target episodes evenly across selected geometry variants so OVRTX initializes only once per variant!
    variant_targets: dict[int, int] = defaultdict(int)
    for idx in range(num_episodes):
        variant_targets[active_vids[idx % len(active_vids)]] += 1

    # Match real hardware gripper stroke to task modality (GelSight Mini pads reduce jaw opening from 85mm to ~62mm),
    # while `--tactile-type none` loads the bare stock Robotiq 2F-85 / ALOHA fingers with zero tactile housings.
    use_tactile_hw = (tactile_type != "none") and (task.modality in ("tactile", "omni"))
    record_tactile = (tactile_type != "none") and (record_all_modalities or use_tactile_hw)
    eye, lookat, cam_up, cam_fov = resolve_task_camera_with_up(task, camera_profile=camera_profile)

    saved_count = 0
    total_attempts = 0
    ep_summaries: list[dict[str, Any]] = []
    hf = None if headless else h5py.File(h5_path, "w")

    try:
        for vid in sorted(variant_targets.keys()):
            need_n = variant_targets[vid]
            if need_n <= 0:
                continue

            sim_cfg = ManipulationTaskCfg().sim
            sim_cfg.dt = sim_dt
            sim_cfg.render_interval = decimation
            sim_cfg.device = "cuda:0"
            sim_cfg.physics.num_substeps = task.physics_substeps
            solver = sim_cfg.physics.solver_cfg
            solver.impratio = 10.0
            solver.iterations = 80
            solver.nconmax = 2048
            solver.njmax = 8192
            sim_cfg.physics.collision_cfg.rigid_contact_max = 4096

            entities = task.build_entities_variant(vid) if getattr(task, "build_entities_variant", None) else task.build_entities()
            tbl = table_cfg()
            if task.robot_mode == "aloha_bimanual":
                tbl.spawn.size = ALOHA2_TABLE_SIZE
                tbl.init_state.pos = ALOHA2_TABLE_POS
            else:
                tbl.spawn.size = (0.96, 1.44, 0.05)
                tbl.init_state.pos = (0.34, 0.0, -0.025)

            attrs: dict[str, Any] = {
                "table": tbl,
                "light": AssetBaseCfg(prim_path="/World/Light", spawn=DomeLightCfg(color=(0.92, 0.94, 0.98), intensity=550.0)),
            }
            if not headless:
                attrs["camera_scene"] = make_named_world_camera(
                    "scene", eye, lookat, cam_fov, width=320, height=240, dt=1.0 / control_hz, up=cam_up
                )
                if task.robot_mode == "franka_robotiq":
                    attrs["camera_wrist"] = make_wrist_camera("wrist", task.robot_mode, "single", width=320, height=240, dt=1.0 / control_hz)
                else:
                    attrs["camera_wrist_left"] = make_wrist_camera("wrist_left", task.robot_mode, "left", width=320, height=240, dt=1.0 / control_hz)
                    attrs["camera_wrist_right"] = make_wrist_camera("wrist_right", task.robot_mode, "right", width=320, height=240, dt=1.0 / control_hz)

            if task.robot_mode == "franka_robotiq":
                attrs["robot"] = make_franka_robotiq_cfg("{ENV_REGEX_NS}/Robot", tactile=use_tactile_hw, tactile_type=tactile_type)
            else:
                attrs["robot_left"] = make_aloha_cfg(
                    "{ENV_REGEX_NS}/RobotLeft", ALOHA2_LEFT_BASE_POS, ALOHA2_LEFT_BASE_YAW, tactile=use_tactile_hw, tactile_type=tactile_type
                )
                attrs["robot_right"] = make_aloha_cfg(
                    "{ENV_REGEX_NS}/RobotRight", ALOHA2_RIGHT_BASE_POS, ALOHA2_RIGHT_BASE_YAW, tactile=use_tactile_hw, tactile_type=tactile_type
                )

            attrs.update(entities)
            annotations = {k: Any for k in attrs}
            SceneCls = configclass(type(f"Scene_{task.task_id}_v{vid}", (InteractiveSceneCfg,), {"__annotations__": annotations, **attrs}))

            sim = SimulationContext(sim_cfg)
            scene = InteractiveSceneWarp(SceneCls(num_envs=1, env_spacing=2.5, replicate_physics=True, clone_in_fabric=False))
            from isaaclab_newton.physics import NewtonManager
            NewtonManager.request_extended_contact_attribute("force")
            NewtonManager._report_contacts = True

            sim.reset()
            scene.reset()
            for rname in ("robot", "robot_left", "robot_right"):
                if rname in scene.articulations:
                    art = scene.articulations[rname]
                    art.write_joint_state_to_sim(art.data.default_joint_pos, art.data.default_joint_vel)
                    art.set_joint_position_target(art.data.default_joint_pos)
            scene.write_data_to_sim()
            sim.forward()
            scene.update(0.0)
            NewtonManager._report_contacts = True
            if sim.physics_manager.get_contacts().force is None:
                sim.physics_manager._initialize_contacts()
            hide_sensor_guides(sim.physics_manager.get_model(), sim.physics_manager.get_state_0())

            # Snapshot default root poses for clean hot resets
            default_entity_poses: dict[str, torch.Tensor] = {}
            for ename in entities:
                ent = scene[ename]
                if hasattr(ent, "data") and hasattr(ent.data, "root_link_pose_w"):
                    default_entity_poses[ename] = ent.data.root_link_pose_w.torch[0:1, :7].clone()

            if not headless:
                stage = get_current_stage()
                if task.robot_mode == "aloha_bimanual":
                    install_aloha2_workcell(stage, scene.env_origins[0].tolist())
                else:
                    install_lab_studio(stage, scene.env_origins[0].tolist(), robot_mode=task.robot_mode)
                if task.post_scene_hook is not None:
                    task.post_scene_hook(stage)
                for cam_k in ("camera_scene", "camera_wrist", "camera_wrist_left", "camera_wrist_right"):
                    if cam_k in scene.sensors:
                        rend = sim.render_context.get_renderer(scene[cam_k].cfg.renderer_cfg)
                        if getattr(rend, "invalidate_stage", None) is not None:
                            rend.invalidate_stage()
                sim.render_context.reset_transform_cadence()

            servo = (
                FrankaRobotiqServo(scene["robot"], dt=1.0 / control_hz)
                if task.robot_mode == "franka_robotiq"
                else AlohaBimanualServo(scene["robot_left"], scene["robot_right"], dt=1.0 / control_hz)
            )

            pair_monitors: dict[str, PairNormalForce] = {}
            for pname, body_a, body_b in task.contact_pairs:
                try:
                    pair_monitors[pname] = PairNormalForce(sim.physics_manager, body_a, body_b, 1, "cuda:0")
                except Exception:
                    pass

            pad_monitors = (
                build_per_pad_force_monitors(sim.physics_manager, task.robot_mode, entities, "cuda:0")
                if record_tactile
                else {}
            )

            pc_sensor = None if headless else MetricDepthPointCloudSensor(
                eye=eye, lookat=lookat, fov_deg=cam_fov, width=240, height=180, up=cam_up
            )
            gs_sensor = None if (headless or not record_tactile) else VisuoTactileSensor(
                robot_mode=task.robot_mode, tactile_type=tactile_type, res=tac_size_wh
            )
            dev_t = torch.device("cuda:0")

            appearance_layer = None
            camera_was_jittered = False
            collected_this_var = 0
            attempt_local = 0
            max_local_attempts = need_n * max_attempts_per_ep

            while collected_this_var < need_n and attempt_local < max_local_attempts:
                t_ep0 = time.monotonic()
                ep_seed = base_seed + vid * 10000 + attempt_local
                attempt_local += 1
                total_attempts += 1
                rng = np.random.default_rng(ep_seed)

                if getattr(task, "sample_episode", None) is not None:
                    spec = task.sample_episode(rng, vid, ep_seed)
                else:
                    spec = EpisodeSpec(seed=ep_seed, variant_id=vid)

                _hot_reset_episode(sim, scene, servo, entities, default_entity_poses, spec, task.robot_mode, sim_dt, headless)

                if not headless:
                    jitter = any(spec.cam_eye_jitter) or any(spec.cam_lookat_jitter)
                    if jitter or camera_was_jittered:
                        ep_eye = np.add(eye, spec.cam_eye_jitter)
                        ep_lookat = np.add(lookat, spec.cam_lookat_jitter)
                        q_gl = _lookat_opengl_quat_xyzw(ep_eye, ep_lookat, cam_up)
                        pos_t = torch.as_tensor(ep_eye, device="cuda:0", dtype=torch.float32).unsqueeze(0)
                        quat_t = torch.as_tensor(q_gl, device="cuda:0", dtype=torch.float32).unsqueeze(0)
                        scene["camera_scene"].set_world_poses(pos_t, quat_t, convention="opengl")
                        pc_sensor = MetricDepthPointCloudSensor(
                            eye=ep_eye, lookat=ep_lookat, fov_deg=cam_fov, width=240, height=180, up=cam_up
                        )
                    camera_was_jittered = jitter
                    appearance = (
                        spec.light_scale != 1.0
                        or "light_color_rgb" in spec.params
                        or "table_rgb" in spec.params
                        or "table_texture_path" in spec.params
                    )
                    if appearance or appearance_layer is not None:
                        from pxr import Sdf, Usd
                        if appearance_layer is None:
                            appearance_layer = Sdf.Layer.CreateAnonymous("episode_appearance.usda")
                            stage.GetSessionLayer().subLayerPaths.insert(0, appearance_layer.identifier)
                        appearance_layer.Clear()
                        with Usd.EditContext(stage, appearance_layer):
                            _apply_episode_appearance(stage, spec)
                        renderer = sim.render_context.get_renderer(scene["camera_scene"].cfg.renderer_cfg)
                        if hasattr(renderer, "invalidate_stage"):
                            renderer.invalidate_stage()
                ctx = SimpleNamespace(
                    task=task, sim=sim, scene=scene, servo=servo,
                    pair_monitors=pair_monitors, pair_forces={k: 0.0 for k in pair_monitors},
                    pad_forces={k: 0.0 for k in pad_monitors}, max_finger_force=0.0, on_post_physics=None,
                    dt=1.0 / control_hz, step_idx=0, time_s=0.0, device="cuda:0",
                    custom_events=[], custom_activity=0.0, custom_speed=0.0, fill_fraction=0.0,
                    phase="init", ep_spec=spec,
                )
                ctx.emit = lambda energy_j, kind="event": ctx.custom_events.append((float(ctx.time_s), float(energy_j), str(kind)))
                controller = task.controller_factory(ctx)
                gate = InterArmGate(ctx) if task.robot_mode == "aloha_bimanual" else None
                if gate is not None:
                    gate.sample(-1, "ready")
                contact_substep = getattr(ctx, "on_contact_substep", None)

                prev_obj_pos: dict[str, np.ndarray] = {}
                for ename in entities:
                    ent = scene[ename]
                    if hasattr(ent, "data") and hasattr(ent.data, "root_link_pose_w"):
                        prev_obj_pos[ename] = ent.data.root_link_pose_w.torch[0, :3].detach().cpu().numpy().copy()

                buf_state, buf_act, buf_extra = [], [], []
                buf_scene, buf_wrist, buf_wl, buf_wr = [], [], [], []
                buf_pc, buf_tl, buf_tr, buf_tl_raw, buf_tr_raw, buf_tl_diff, buf_tr_diff = [], [], [], [], [], [], []
                buf_tdl, buf_tdr, buf_jf = [], [], []
                buf_quad_rgb: dict[str, list[np.ndarray]] = defaultdict(list)
                buf_quad_dep: dict[str, list[np.ndarray]] = defaultdict(list)
                times, forces, speeds, activities = [], [], [], []
                last_pc = None
                last_tac = None
                tac_base_l: np.ndarray | None = None
                tac_base_r: np.ndarray | None = None
                peak_qa_indent = -1.0
                peak_qa_pack: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

                save_preview_video = (not headless) and (collected_this_var == 0) and (vid < 3)
                save_preview_png = (not headless) and ((vid == 0 and collected_this_var < 2) or (collected_this_var == 0 and vid < 3))
                mp4_w = (
                    Mp4PipeWriter(vis_dir / f"v{vid}_ep0_dual_view.mp4", 640, 240, fps=control_hz)
                    if save_preview_video else None
                )
                cam_views = ("scene", "wrist") if task.robot_mode == "franka_robotiq" else ("scene", "wrist_left", "wrist_right")
                env_proxy = SimpleNamespace(scene=scene)

                sim_diverged = False
                for step in range(total_steps):
                    ctx.step_idx = step
                    ctx.time_s = step / float(control_hz)
                    ctx.custom_activity = 0.0
                    ctx.custom_speed = 0.0

                    try:
                        controller.step(ctx)
                    except (torch._C._LinAlgError, ValueError, RuntimeError) as exc:
                        if "not finite" in str(exc).lower() or "nan" in str(exc).lower():
                            sim_diverged = True
                            break
                        raise
                    scene.write_data_to_sim()

                    max_force = 0.0
                    pad_force_peaks = {k: 0.0 for k in pad_monitors}
                    for pname in pair_monitors:
                        ctx.pair_forces[pname] = 0.0
                    for sub in range(decimation):
                        do_render = (not headless) and (sub == decimation - 1)
                        sim.step(render=do_render)
                        scene.update(sim_dt)
                        if gate is not None:
                            gate.contacts(step)
                        for pname, pm in pair_monitors.items():
                            val = float(pm.read().max().item())
                            if math.isfinite(val):
                                if val > ctx.pair_forces[pname]:
                                    ctx.pair_forces[pname] = val
                                if val > max_force:
                                    max_force = val
                        if contact_substep is not None:
                            contact_substep(ctx, ctx.time_s + (sub + 1)*sim_dt)
                        for pk, pmon in pad_monitors.items():
                            fv = float(pmon.read().max().item())
                            if math.isfinite(fv) and fv > pad_force_peaks[pk]:
                                pad_force_peaks[pk] = fv
                    if gate is not None:
                        gate.sample(step, ctx.phase)
                    max_fin = max(pad_force_peaks.values(), default=0.0)
                    ctx.pad_forces = dict(pad_force_peaks)
                    ctx.max_finger_force = max_fin
                    if getattr(ctx, 'on_post_physics', None) is not None:
                        ctx.on_post_physics(ctx)

                    max_sp = ctx.custom_speed
                    for ename in entities:
                        ent = scene[ename]
                        if hasattr(ent, "data") and hasattr(ent.data, "root_link_pose_w"):
                            p = ent.data.root_link_pose_w.torch[0, :3].detach().cpu().numpy()
                            if ename in prev_obj_pos:
                                sp = float(np.linalg.norm(p - prev_obj_pos[ename]) * control_hz)
                                if sp > max_sp:
                                    max_sp = sp
                            prev_obj_pos[ename] = p.copy()

                    act_val = float(ctx.custom_activity) if ctx.custom_activity > 0.0 else (
                        float(min(1.0, max_sp / 0.15)) if (max_force > 0.25 and max_sp > 0.025) else 0.0
                    )
                    times.append(ctx.time_s)
                    forces.append(max_force if (act_val > 0.0 or max_sp > 0.015) else 0.0)
                    speeds.append(max_sp if max_sp > 0.012 else 0.0)
                    activities.append(act_val)

                    if not headless:
                        st_v, ac_v, ext_v = _read_robot_state_action(scene, servo, task.robot_mode, state_mode=state_mode)
                        buf_state.append(st_v)
                        buf_act.append(ac_v)
                        buf_extra.append(ext_v)

                        try:
                            pre_render_ovrtx_cameras(env_proxy, cam_views)
                        except Exception:
                            pass
                        sc_rgb = _extract_rgb_u8(scene["camera_scene"])
                        buf_scene.append(sc_rgb)
                        if task.robot_mode == "franka_robotiq":
                            wr_rgb = _extract_rgb_u8(scene["camera_wrist"])
                            buf_wrist.append(wr_rgb)
                        else:
                            wl_rgb = _extract_rgb_u8(scene["camera_wrist_left"])
                            wr_rgb = _extract_rgb_u8(scene["camera_wrist_right"])
                            buf_wl.append(wl_rgb)
                            buf_wr.append(wr_rgb)
                            # Visual Screen-Left (-Y = RobotRight) on left, Screen-Right (+Y = RobotLeft) on right!
                            wr_comb = np.asarray(
                                Image.fromarray(np.concatenate([wr_rgb, wl_rgb], axis=1)).resize((320, 240), Image.Resampling.BILINEAR),
                                dtype=np.uint8,
                            )
                            buf_wrist.append(wr_comb)

                        dual_img = np.concatenate([sc_rgb, buf_wrist[-1]], axis=1) if (mp4_w is not None or save_preview_png) else None
                        if mp4_w is not None and dual_img is not None:
                            mp4_w.write(dual_img)
                        if save_preview_png and dual_img is not None:
                            if step == total_steps // 2:
                                Image.fromarray(dual_img).save(vis_dir / f"v{vid}_ep{collected_this_var}_mid_dual.png")
                            elif step == total_steps - 2:
                                Image.fromarray(dual_img).save(vis_dir / f"v{vid}_ep{collected_this_var}_end_dual.png")

                        model_n = sim.physics_manager.get_model()
                        state_n = sim.physics_manager.get_state_0()
                        if step % 2 == 0 or last_pc is None:
                            cap_pc = pc_sensor.capture(model_n, state_n, sc_rgb)
                            last_pc = fast_gpu_fps(cap_pc["points_xyz"], cap_pc["points_rgb"], dev_t, n_pts=pc_points)
                        # Full 30 Hz optical tactile sampling so transient delicate contacts are never skipped!
                        if gs_sensor is not None:
                            last_tac = gs_sensor.read(
                                model_n, state_n, scene,
                                force_n=max(max_fin, max_force),
                                pad_forces=pad_force_peaks if pad_force_peaks else None,
                            )
                        buf_pc.append(last_pc)
                        if last_tac is not None:
                            raw_l = last_tac["left"]["rgb"]
                            raw_r = last_tac["right"]["rgb"]
                            if tac_base_l is None:
                                tac_base_l = raw_l.copy()
                                tac_base_r = raw_r.copy()
                            diff_l = compute_tactile_diff_u8(raw_l, tac_base_l, gain=tactile_diff_gain)
                            diff_r = compute_tactile_diff_u8(raw_r, tac_base_r, gain=tactile_diff_gain)
                            buf_tl_raw.append(raw_l)
                            buf_tr_raw.append(raw_r)
                            buf_tl_diff.append(diff_l)
                            buf_tr_diff.append(diff_r)
                            if tactile_repr == "diff":
                                buf_tl.append(diff_l)
                                buf_tr.append(diff_r)
                            else:
                                buf_tl.append(raw_l)
                                buf_tr.append(raw_r)
                            buf_tdl.append((last_tac["left"]["indent_mm"] * 1e-3)[..., None].astype(np.float32))
                            buf_tdr.append((last_tac["right"]["indent_mm"] * 1e-3)[..., None].astype(np.float32))
                            cur_ind = max(float(last_tac["left"]["peak_mm"]), float(last_tac["right"]["peak_mm"]))
                            if save_preview_png and cur_ind > peak_qa_indent:
                                peak_qa_indent = cur_ind
                                peak_qa_pack = (sc_rgb.copy(), buf_wrist[-1].copy(), raw_l.copy(), raw_r.copy(), diff_l.copy(), diff_r.copy())
                            if task.robot_mode == "aloha_bimanual":
                                for pk, pv in last_tac["pads"].items():
                                    buf_quad_rgb[pk].append(pv["rgb"])
                                    buf_quad_dep[pk].append((pv["indent_mm"] * 1e-3)[..., None].astype(np.float32))
                        buf_jf.append(np.array([max_fin, max_force, max_sp * 10.0, act_val * 10.0, ctx.fill_fraction, 0.0], dtype=np.float32))

                if mp4_w is not None:
                    mp4_w.close()
                if save_preview_png:
                    if peak_qa_pack is not None:
                        sc_p, wr_p, rl_p, rr_p, dl_p, dr_p = peak_qa_pack
                        h_q = 240
                        def _fit_h(arr: np.ndarray) -> np.ndarray:
                            nw = max(48, int(round(arr.shape[1] * (h_q / float(arr.shape[0])))))
                            return np.asarray(Image.fromarray(arr).resize((nw, h_q), Image.Resampling.BILINEAR), dtype=np.uint8)
                        qa_strip = np.concatenate([sc_p, wr_p, _fit_h(rl_p), _fit_h(rr_p), _fit_h(dl_p), _fit_h(dr_p)], axis=1)
                        Image.fromarray(qa_strip).save(vis_dir / f"v{vid}_ep{collected_this_var}_sim2real_qa.jpg", quality=92)
                    elif buf_scene and buf_wrist:
                        # Bare stock gripper (`--tactile-type none`): save grasp-peak dual RGB QA card (Scene | Wrist)
                        mid_i = min(len(buf_scene) - 1, max(0, int(len(buf_scene) * 0.42)))
                        qa_strip = np.concatenate([buf_scene[mid_i], buf_wrist[mid_i]], axis=1)
                        Image.fromarray(qa_strip).save(vis_dir / f"v{vid}_ep{collected_this_var}_sim2real_qa.jpg", quality=92)

                if sim_diverged:
                    ok, metrics = False, {"sim_diverged": True, "step": int(ctx.step_idx), "phase": str(ctx.phase)}
                else:
                    ok, metrics = task.check_success(ctx)
                if gate is not None:
                    ok = gate.apply(ok, metrics)
                ep_dt = round(time.monotonic() - t_ep0, 2)
                ep_info = {
                    "attempt": total_attempts,
                    "saved_idx": saved_count if ok else None,
                    "variant_id": vid,
                    "seed": ep_seed,
                    "success": bool(ok),
                    "elapsed_s": ep_dt,
                    "metrics": metrics,
                    "spec": spec.to_meta_dict(),
                }
                ep_summaries.append(ep_info)
                print(
                    f"[{task.task_id}] v{vid} seed={ep_seed} {'PASS' if ok else 'FAIL'} "
                    f"({collected_this_var + (1 if ok else 0)}/{need_n}) dt={ep_dt}s metrics={metrics}",
                    flush=True,
                )

                if ok:
                    if not headless and hf is not None:
                        times_a = np.asarray(times, dtype=np.float64)
                        forces_a = np.asarray(forces, dtype=np.float64)
                        speeds_a = np.asarray(speeds, dtype=np.float64)
                        act_a = np.asarray(activities, dtype=np.float64)
                        impulses = list(ctx.custom_events)
                        df = np.diff(forces_a, prepend=0.0)
                        last_t = -1.0
                        for idx in range(4, len(df)):
                            if df[idx] > 2.0 and (speeds_a[idx] > 0.025 or forces_a[idx - 1] < 0.25):
                                if times_a[idx] - last_t >= 0.12:
                                    e_j = float(min(0.08, max(0.002, 0.0018 * df[idx] * (0.15 + speeds_a[idx]))))
                                    impulses.append((float(times_a[idx]), e_j, "contact_impact"))
                                    last_t = float(times_a[idx])
                        impulses.sort(key=lambda x: x[0])

                        mel_arr = _synthesize_fast_audio_mel(
                            task.audio_meta, times_a, forces_a, speeds_a, act_a, impulses,
                            task.duration_s, total_steps, ep_seed,
                        )
                        np.savez(
                            driver_dir / f"ep_{saved_count:04d}_driver.npz",
                            times=times_a, force_n=forces_a, speed_m_s=speeds_a, activity=act_a,
                            impulse_times=np.asarray([e[0] for e in impulses], dtype=np.float64),
                            impulse_energy_j=np.asarray([e[1] for e in impulses], dtype=np.float64),
                            duration_s=np.asarray([task.duration_s], dtype=np.float64),
                        )

                        st_arr = np.asarray(np.stack(buf_state), dtype=np.float32)
                        ac_arr = np.asarray(np.stack(buf_act), dtype=np.float32)
                        ts_arr = np.arange(total_steps, dtype=np.float64) / float(control_hz)
                        grp = hf.create_group(f"episode_{saved_count:04d}")
                        grp.create_dataset("observation.state", data=st_arr, compression="gzip", compression_opts=1)
                        grp.create_dataset("action", data=ac_arr, compression="gzip", compression_opts=1)
                        grp.create_dataset("timestamp", data=ts_arr)
                        grp.create_dataset("observation.images.scene", data=np.stack(buf_scene), compression="gzip", compression_opts=1)
                        grp.create_dataset("observation.images.wrist", data=np.stack(buf_wrist), compression="gzip", compression_opts=1)
                        if buf_wl:
                            grp.create_dataset("observation.images.wrist_left", data=np.stack(buf_wl), compression="gzip", compression_opts=1)
                            grp.create_dataset("observation.images.wrist_right", data=np.stack(buf_wr), compression="gzip", compression_opts=1)

                        sens_root = grp.create_group("observation.sensors")
                        timing_arr = np.column_stack([ts_arr, ts_arr, ts_arr, np.ones_like(ts_arr)]).astype(np.float64)
                        pose_arr = np.tile(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32), (total_steps, 1))

                        def _write_sensor_grp(s_key: str, s_arr: np.ndarray, compress: bool = True) -> None:
                            import json as _json
                            g_part, _, s_part = s_key.partition(":")
                            sg = sens_root.create_group(s_key)
                            sg.attrs["spec"] = _json.dumps({
                                "group": g_part,
                                "source": s_part,
                                "dtype": str(s_arr.dtype),
                                "shape": [int(x) for x in s_arr.shape[1:]],
                            }, sort_keys=True)
                            kw = {"compression": "gzip", "compression_opts": 1} if compress else {}
                            sg.create_dataset("values", data=s_arr, **kw)
                            sg.create_dataset("timing", data=timing_arr)
                            sg.create_dataset("pose", data=pose_arr)

                        _write_sensor_grp("pointcloud_fused:workspace", np.asarray(np.stack(buf_pc), dtype=np.float32))
                        if buf_extra:
                            _write_sensor_grp("proprio_extra:arm", np.asarray(np.stack(buf_extra), dtype=np.float32), compress=False)
                        if buf_tl:
                            _write_sensor_grp("tactile:pad_left", np.asarray(np.stack(buf_tl), dtype=np.uint8))
                            _write_sensor_grp("tactile:pad_right", np.asarray(np.stack(buf_tr), dtype=np.uint8))
                            _write_sensor_grp("tactile_raw:pad_left", np.asarray(np.stack(buf_tl_raw), dtype=np.uint8))
                            _write_sensor_grp("tactile_raw:pad_right", np.asarray(np.stack(buf_tr_raw), dtype=np.uint8))
                            _write_sensor_grp("tactile_diff:pad_left", np.asarray(np.stack(buf_tl_diff), dtype=np.uint8))
                            _write_sensor_grp("tactile_diff:pad_right", np.asarray(np.stack(buf_tr_diff), dtype=np.uint8))
                            _write_sensor_grp("tactile_depth:pad_left", np.asarray(np.stack(buf_tdl), dtype=np.float32))
                            _write_sensor_grp("tactile_depth:pad_right", np.asarray(np.stack(buf_tdr), dtype=np.float32))
                            for pk, q_rgb in buf_quad_rgb.items():
                                _write_sensor_grp(f"tactile:{pk}", np.asarray(np.stack(q_rgb), dtype=np.uint8))
                            for pk, q_dep in buf_quad_dep.items():
                                _write_sensor_grp(f"tactile_depth:{pk}", np.asarray(np.stack(q_dep), dtype=np.float32))
                        _write_sensor_grp("force:jaw_6d", np.asarray(np.stack(buf_jf), dtype=np.float32), compress=False)
                        mel_4d = mel_arr[..., None] if mel_arr.ndim == 3 else mel_arr
                        _write_sensor_grp("audio:mic", np.asarray(mel_4d, dtype=np.float32))

                        grp.attrs["meta"] = json.dumps({
                            "index": saved_count,
                            "task": task.task_id,
                            "task_id": task.task_id,
                            "modality": task.modality,
                            "robot_mode": task.robot_mode,
                            "tactile_type": tactile_type if record_tactile else "none",
                            "tactile_repr": tactile_repr,
                            "tactile_diff_gain": float(tactile_diff_gain),
                            "tactile_size_wh": list(tac_size_wh),
                            "state_mode": state_mode,
                            "gripper_unit": "width_m" if state_mode == "real8" else "driver_rad",
                            "camera_profile": camera_profile,
                            "length": total_steps,
                            "control_hz": control_hz,
                            "success": True,
                            "metrics": metrics,
                            "spec": spec.to_meta_dict(),
                            "impulses": len(impulses),
                        }, ensure_ascii=False)

                        d_st = int(st_arr.shape[1])
                        d_ac = int(ac_arr.shape[1])
                        is_bi = task.robot_mode in ("bimanual", "aloha_bimanual")
                        if tactile_type == "none":
                            rob_name = "aloha_vx300s" if is_bi else "franka_robotiq"
                        else:
                            rob_name = f"aloha_vx300s_{tactile_type}" if is_bi else f"franka_robotiq_{tactile_type}"
                        if is_bi and d_ac == 14:
                            arms_spec = [
                                {"name": "left", "joint_names": [f"left_j{i}" for i in range(6)], "gripper_joint_names": ["left_finger_l", "left_finger_r"], "gripper_command_names": ["gripper"], "ee_body": ""},
                                {"name": "right", "joint_names": [f"right_j{i}" for i in range(6)], "gripper_joint_names": ["right_finger_l", "right_finger_r"], "gripper_command_names": ["gripper"], "ee_body": ""},
                            ]
                            act_blocks = [
                                {"name": "left.joints", "kind": "position", "channels": [f"left.left_j{i}" for i in range(6)], "offset": 0, "width": 6},
                                {"name": "left.gripper", "kind": "command", "channels": ["left.gripper"], "offset": 6, "width": 1},
                                {"name": "right.joints", "kind": "position", "channels": [f"right.right_j{i}" for i in range(6)], "offset": 7, "width": 6},
                                {"name": "right.gripper", "kind": "command", "channels": ["right.gripper"], "offset": 13, "width": 1},
                            ]
                        else:
                            n_j = max(1, d_ac - 1)
                            arms_spec = [
                                {"name": "arm", "joint_names": [f"joint_{i}" for i in range(n_j)], "gripper_joint_names": ["left_finger", "right_finger"], "gripper_command_names": ["gripper"] if d_ac > 1 else [], "ee_body": ""},
                            ]
                            act_blocks = [{"name": "arm.joints", "kind": "position", "channels": [f"arm.joint_{i}" for i in range(n_j)], "offset": 0, "width": n_j}]
                            if d_ac > n_j:
                                act_blocks.append({"name": "arm.gripper", "kind": "command", "channels": ["arm.gripper"], "offset": n_j, "width": 1})

                        manifest_dict = {
                            "robot": {"name": rob_name, "arms": arms_spec},
                            "space": "joint",
                            "representation": "absolute",
                            "chunk_size": 20,
                            "fps": float(control_hz),
                            "num_episodes": saved_count + 1,
                            "tasks": [task.task_id],
                            "reconstruction": {},
                            "source": {"task_id": task.task_id, "robot": rob_name, "groups": ["policy"]},
                            "sim2real_contract": {
                                "state_mode": state_mode,
                                "gripper_unit": "width_m" if state_mode == "real8" else "driver_rad",
                                "camera_profile": camera_profile,
                                "image_size_wh": [320, 240],
                                "tactile_type": tactile_type if record_tactile else "none",
                                "tactile_repr": tactile_repr,
                                "tactile_diff_gain": float(tactile_diff_gain),
                                "tactile_size_wh": list(tac_size_wh),
                                "tactile_hz": float(control_hz),
                                "pc_points": int(pc_points),
                            },
                            "state": {
                                "blocks": [{"name": "policy.state", "kind": "position", "channels": [f"policy.state.{i}" for i in range(d_st)], "offset": 0, "width": d_st}],
                                "dimension": d_st,
                            },
                            "action": {"blocks": act_blocks, "dimension": d_ac},
                        }
                        manifest_json = json.dumps(manifest_dict, sort_keys=True)
                        hf.attrs["manifest"] = manifest_json
                        if "meta" not in hf:
                            hf.create_group("meta")
                        hf["meta"].attrs["manifest"] = manifest_json
                        hf.flush()
                    collected_this_var += 1
                    saved_count += 1

            sim.clear_instance()
    finally:
        if hf is not None:
            hf.close()

    pass_rate = saved_count / max(1, total_attempts)
    summary = {
        "task_id": task.task_id,
        "mode": "headless_stress" if headless else "osl_hdf5_collect",
        "target_episodes": num_episodes,
        "saved_episodes": 0 if headless else saved_count,
        "passed_episodes": saved_count,
        "total_attempts": total_attempts,
        "pass_rate": round(pass_rate, 4),
        "num_variants": n_variants,
        "h5_path": str(h5_path) if not headless else None,
        "sim2real_contract": {
            "state_mode": state_mode,
            "gripper_unit": "width_m" if state_mode == "real8" else "driver_rad",
            "camera_profile": camera_profile,
            "tactile_type": tactile_type if record_tactile else "none",
            "tactile_repr": tactile_repr,
            "tactile_diff_gain": float(tactile_diff_gain),
            "tactile_size_wh": list(tac_size_wh),
            "tactile_hz": float(control_hz),
            "pc_points": int(pc_points),
        },
        "elapsed_s": round(time.monotonic() - t_wall0, 2),
        "episodes": ep_summaries,
    }
    (out_dir / "collection_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[{task.task_id}] COLLECTION_DONE saved={saved_count}/{num_episodes} "
        f"attempts={total_attempts} pass_rate={pass_rate*100:.1f}% elapsed={summary['elapsed_s']}s",
        flush=True,
    )
    return summary
