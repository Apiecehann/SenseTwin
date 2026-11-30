"""Collect 8 randomized-pose omni_01_scarlett_xlr episodes into standard OSL multimodal HDF5.

Task: 15° Focusrite Scarlett Audio Interface + Shrouded Neutrik XLR Blind Latch Docking
Modalities recorded synchronously at 30 Hz across 8 distinct episodes (285 steps each):
  - observation.images.scene:  (T, 240, 320, 3) uint8  Studio OVRTX overview camera
  - observation.images.wrist:  (T, 240, 320, 3) uint8  Close-up OVRTX shroud macro camera
  - pointcloud_fused:workspace:(T, 512, 6) float32     GPU FPS 3D XYZ+RGB in manipulation ROI
  - tactile:pad_left / right:  (T, 128, 128, 3) uint8  High-res GelSight Mini optical tactile
  - tactile_depth:pad_left/r:  (T, 128, 128, 1) float32 Ground-truth elastomer indentation [m]
  - force:jaw_6d:              (T, 6) float32          [F_pinch, F_scarlett_shroud, F_table, dF, speed, activity]
  - audio:mic:                 (T, 64, 16, 1) float32  48 kHz Clatter/WorldSonus metal_2 causal Log-Mel
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import scipy.signal
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
WS_ROOT = Path("/root/gpufree-data/audio-research/worldsonus-physics")
MAPPER_ROOT = Path("/root/gpufree-data/audio-research/physical-mapper")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(WS_ROOT))

from deps import AssetBaseCfg, DomeLightCfg, InteractiveSceneCfg, configclass
from isaaclab.sim import SimulationContext
from isaaclab.sim.utils import get_current_stage
from isaaclab_experimental.envs.interactive_scene_warp import InteractiveSceneWarp
from isaaclab_newton.physics import NewtonManager
from deps.newton_pair_force import PairNormalForce
from tasks.cfg_manipulation import ManipulationTaskCfg
from tasks.kit import table_cfg
from hardware.sensors.camera import camera_cfg, camera_mounts
from hardware.sensors.kinds import SensorCfg
from tasks.sim2real_bench.harness import (
    Mp4PipeWriter,
    hide_sensor_guides,
    make_franka_robotiq_cfg,
)


def make_named_ovrtx_camera(name: str, eye: tuple[float, float, float], lookat: tuple[float, float, float], fov_deg: float, width: int = 320, height: int = 240, dt: float = 1.0 / 30.0):
    entry = SensorCfg(
        name=name, kind="camera", role="record", bind="world",
        eye=eye, lookat=lookat, up=(0.0, 0.0, 1.0),
        projection="perspective", fov_deg=fov_deg, width=width, height=height,
        clipping_range=(0.005, 1000.0), update_period=dt,
    )
    return camera_cfg(camera_mounts((entry,))[0], update_period=dt, renderer="ovrtx")
from tasks.sim2real_bench.mesh_kit import install_lab_studio
from tasks.sim2real_bench.multimodal_sensors import GelSightDualTactileSensor, MetricDepthPointCloudSensor
from tasks.sim2real_bench.servos import FrankaRobotiqServo, top_down_franka
from tasks.sim2real_bench.task_kit import FrankaWaypoint, FrankaWaypointController, obj_pos, rigid_cfg, yaw_quat
from tasks.sim2real_bench.tasks_omni import _make_scarlett_xlr_assets
from worldsonus.physical_synthesis import SR, PhysicalSynthesizer, SynthesisConfig, causal_hold, impulse_train


def build_mel_filterbank(sr: int = 48000, n_fft: int = 1024, n_mels: int = 64, fmin: float = 60.0, fmax: float = 20000.0) -> np.ndarray:
    def hz_to_mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)
    def mel_to_hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz = mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        f_left, f_center, f_right = bins[m - 1], bins[m], bins[m + 1]
        if f_center == f_left:
            f_center = f_left + 1
        if f_right == f_center:
            f_right = f_center + 1
        for k in range(f_left, min(f_center, fb.shape[1])):
            fb[m - 1, k] = (k - f_left) / float(f_center - f_left)
        for k in range(f_center, min(f_right, fb.shape[1])):
            fb[m - 1, k] = (f_right - k) / float(f_right - f_center)
    return fb


MEL_FB = build_mel_filterbank()


def waveform_to_causal_logmel(wave_48k: np.ndarray, total_steps: int) -> np.ndarray:
    """Convert 48 kHz waveform to (total_steps, 64, 16, 1) causal Log-Mel aligned at 30 Hz (1600 samples/step)."""
    # Hop = 200 samples -> exactly 8 STFT frames per 30 Hz control step!
    _, _, Zxx = scipy.signal.stft(wave_48k, fs=SR, nperseg=1024, noverlap=1024 - 200, boundary="zeros")
    power = np.abs(Zxx) ** 2  # (513, N_stft)
    mel_spec = np.log10(MEL_FB @ power + 1e-8).astype(np.float32)  # (64, N_stft) in [-8, 0]
    out = np.full((total_steps, 64, 16, 1), -8.0, dtype=np.float32)
    n_cols = mel_spec.shape[1]
    for step in range(total_steps):
        end_col = min(n_cols, (step + 1) * 8)
        start_col = end_col - 16
        if start_col >= 0:
            out[step, :, :, 0] = mel_spec[:, start_col:end_col]
        else:
            valid = mel_spec[:, 0:end_col]
            out[step, :, -valid.shape[1] :, 0] = valid
    return out


@torch.no_grad()
def fast_gpu_fps_512(xyz_np: np.ndarray, rgb_u8: np.ndarray, device: torch.device) -> np.ndarray:
    """ROI-focused 512-point FPS returning (512, 6) float32 [x, y, z, r01, g01, b01]."""
    roi = (
        (xyz_np[:, 0] >= 0.16) & (xyz_np[:, 0] <= 0.74)
        & (xyz_np[:, 1] >= -0.28) & (xyz_np[:, 1] <= 0.28)
        & (xyz_np[:, 2] >= -0.008) & (xyz_np[:, 2] <= 0.42)
    )
    if roi.sum() >= 512:
        xyz_use = xyz_np[roi]
        rgb_use = rgb_u8[roi]
    else:
        xyz_use = xyz_np
        rgb_use = rgb_u8
    if len(xyz_use) == 0:
        return np.zeros((512, 6), dtype=np.float32)
    # Pre-decimate to at most 4096 points before exact GPU FPS -> <0.4 ms/frame!
    if len(xyz_use) > 4096:
        stride = len(xyz_use) // 4096
        xyz_use = xyz_use[::stride][:4096]
        rgb_use = rgb_use[::stride][:4096]

    pts = torch.from_numpy(xyz_use).to(device, dtype=torch.float32)
    N = pts.shape[0]
    if N < 512:
        rep = (512 + N - 1) // N
        pts = pts.repeat(rep, 1)[:512]
        rgb_f = np.tile(rgb_use, (rep, 1))[:512].astype(np.float32) / 255.0
        return np.concatenate([pts.cpu().numpy(), rgb_f], axis=-1)

    sel = torch.zeros(512, dtype=torch.long, device=device)
    dist = torch.full((N,), 1e10, dtype=torch.float32, device=device)
    far = 0
    for i in range(512):
        sel[i] = far
        d = ((pts - pts[far : far + 1]) ** 2).sum(dim=-1)
        dist = torch.minimum(dist, d)
        far = int(torch.argmax(dist).item())
    idx = sel.cpu().numpy()
    return np.concatenate([xyz_use[idx].astype(np.float32), rgb_use[idx].astype(np.float32) / 255.0], axis=-1)


def main():
    out_dir = REPO_ROOT / "outputs" / "omni01_scarlett_xlr_8demos"
    ds_dir = out_dir / "dataset"
    vis_dir = out_dir / "visuals"
    ds_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0")
    sim_dt = 1.0 / 240.0
    control_hz = 30
    decimation = 8
    duration_s = 9.5
    total_steps = int(round(duration_s * control_hz))  # 285 steps

    scarlett_usd, xlr_usd = _make_scarlett_xlr_assets()
    yaw_s = math.radians(15.0)
    c_y, s_y = math.cos(yaw_s), math.sin(yaw_s)
    R_s = np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]])
    scarlett_pos = np.array([0.58, 0.06, 0.0])
    dock_center = scarlett_pos + R_s @ np.array([-0.036, -0.025, 0.024])

    cam_eye = (1.16, -0.44, 0.52)
    cam_lookat = (0.48, 0.0, 0.06)
    cam_fov = 50.0

    # Macro shroud close-up camera ("wrist" slot) aimed directly at the 15° Scarlett socket & GelSight jaws!
    close_eye = (0.76, -0.25, 0.20)
    close_lookat = (0.50, 0.01, 0.035)
    close_fov = 38.0

    sim_cfg = ManipulationTaskCfg().sim
    sim_cfg.dt = sim_dt
    sim_cfg.render_interval = decimation
    sim_cfg.device = "cuda:0"
    sim_cfg.physics.num_substeps = 4
    solver = sim_cfg.physics.solver_cfg
    solver.impratio = 10.0
    solver.iterations = 40
    solver.nconmax = 2048
    solver.njmax = 8192
    sim_cfg.physics.collision_cfg.rigid_contact_max = 4096

    tbl = table_cfg()
    tbl.spawn.size = (0.96, 1.44, 0.05)
    tbl.init_state.pos = (0.34, 0.0, -0.025)

    attrs = {
        "table": tbl,
        "light": AssetBaseCfg(prim_path="/World/Light", spawn=DomeLightCfg(color=(0.92, 0.94, 0.98), intensity=550.0)),
        "camera_scene": make_named_ovrtx_camera("scene", eye=cam_eye, lookat=cam_lookat, fov_deg=cam_fov, width=640, height=480, dt=1.0 / control_hz),
        "robot": make_franka_robotiq_cfg("{ENV_REGEX_NS}/Robot", tactile=True),
        "scarlett": rigid_cfg("FocusriteScarlett", scarlett_usd, tuple(scarlett_pos), rot=yaw_quat(yaw_s), kinematic=True),
        "xlr": rigid_cfg("NeutrikXLR", xlr_usd, (0.39, -0.09, 0.013)),
    }
    SceneCls = configclass(type("Scene_Omni01_Multi", (InteractiveSceneCfg,), {"__annotations__": {k: object for k in attrs}, **attrs}))

    sim = SimulationContext(sim_cfg)
    scene = InteractiveSceneWarp(SceneCls(num_envs=1, env_spacing=2.5, replicate_physics=True, clone_in_fabric=False))
    NewtonManager.request_extended_contact_attribute("force")
    NewtonManager._report_contacts = True

    sim.reset()
    scene.reset()
    art = scene["robot"]
    art.write_joint_state_to_sim(art.data.default_joint_pos, art.data.default_joint_vel)
    art.set_joint_position_target(art.data.default_joint_pos)
    scene.write_data_to_sim()
    sim.forward()
    scene.update(0.0)
    if sim.physics_manager.get_contacts().force is None:
        sim.physics_manager._initialize_contacts()
    hide_sensor_guides(sim.physics_manager.get_model(), sim.physics_manager.get_state_0())

    stage = get_current_stage()
    install_lab_studio(stage, scene.env_origins[0].tolist(), robot_mode="franka_robotiq")
    rend = sim.render_context.get_renderer(scene["camera_scene"].cfg.renderer_cfg)
    if getattr(rend, "invalidate_stage", None) is not None:
        rend.invalidate_stage()
    sim.render_context.reset_transform_cadence()

    servo = FrankaRobotiqServo(art, dt=1.0 / control_hz)
    pm_scarlett = PairNormalForce(sim.physics_manager, ("NeutrikXLR",), ("FocusriteScarlett",), 1, "cuda:0")
    pm_table = PairNormalForce(sim.physics_manager, ("NeutrikXLR",), ("Table",), 1, "cuda:0")
    pm_finger = PairNormalForce(sim.physics_manager, ("left_pad", "right_pad"), ("FocusriteScarlett", "NeutrikXLR"), 1, "cuda:0")

    pc_sensor = MetricDepthPointCloudSensor(eye=cam_eye, lookat=cam_lookat, fov_deg=cam_fov, width=240, height=180)
    gs_sensor = GelSightDualTactileSensor(robot_mode="franka_robotiq", res=128, device="cuda:0")

    rng = np.random.default_rng(20261128)
    n_episodes = 5
    h5_path = ds_dir / "omni01_scarlett_xlr.h5"
    mp4_writer = Mp4PipeWriter(out_dir / "video_ep0_dual.mp4", 640, 240, fps=control_hz)

    ep_summaries = []
    with h5py.File(h5_path, "w") as hf:
        for ep_i in range(n_episodes):
            t_ep0 = time.monotonic()
            # Episode 0 uses canonical layout; episodes 1..7 randomize XLR pickup pose & axial grasp point!
            if ep_i == 0:
                dx_p, dy_p, yaw_pick = 0.0, 0.0, 0.0
                grasp_shift_x = -0.008
                feel_dy = 0.003
            else:
                dx_p = float(rng.uniform(-0.032, 0.028))
                dy_p = float(rng.uniform(-0.035, 0.030))
                yaw_pick = float(rng.uniform(-0.24, 0.24))  # ±14 deg initial plug yaw!
                grasp_shift_x = float(rng.uniform(-0.013, -0.003))  # shifts cylindrical barrel & latch across GelSight!
                feel_dy = float(rng.uniform(0.002, 0.005))

            # Reset robot & NeutrikXLR root pose cleanly
            art.write_joint_state_to_sim(art.data.default_joint_pos, art.data.default_joint_vel)
            art.set_joint_position_target(art.data.default_joint_pos)
            xlr_ent = scene["xlr"]
            root_pose = xlr_ent.data.default_root_state[:, :7].clone()
            root_pose[0, 0] = 0.39 + dx_p
            root_pose[0, 1] = -0.09 + dy_p
            root_pose[0, 2] = 0.013
            q_xyzw = yaw_quat(yaw_pick)
            root_pose[0, 3:] = torch.tensor(q_xyzw, device=device, dtype=root_pose.dtype)
            xlr_ent.write_root_pose_to_sim(root_pose)
            xlr_ent.write_root_velocity_to_sim(torch.zeros((1, 6), device=device, dtype=root_pose.dtype))
            scene.write_data_to_sim()
            for _ in range(10):
                sim.step(render=False)
                scene.update(sim_dt)
            servo = FrankaRobotiqServo(art, dt=1.0 / control_hz)

            # Compensate docking target for axial grasp shift so plug nose lands identically in the 15° shroud
            delta_g = grasp_shift_x - (-0.008)
            sock_entry = scarlett_pos + R_s @ np.array([-0.118 + delta_g, -0.025, 0.032])
            sock_feel = scarlett_pos + R_s @ np.array([-0.094 + delta_g, -0.025 + feel_dy, 0.032])
            sock_align = scarlett_pos + R_s @ np.array([-0.094 + delta_g, -0.025, 0.032])
            sock_dock = scarlett_pos + R_s @ np.array([-0.044 + delta_g, -0.025, 0.032])

            ctx = SimpleNamespace(
                scene=scene, servo=servo, device="cuda:0",
                step_idx=0, time_s=0.0, custom_events=[], pair_forces={},
                custom_activity=0.0, custom_speed=0.0, fill_fraction=0.0, phase="init",
            )
            ctx.emit = lambda e_j, kind="event": ctx.custom_events.append((float(ctx.time_s), float(e_j), str(kind)))

            rot_pick = top_down_franka(yaw=yaw_pick, device="cuda:0")
            rot_dock = top_down_franka(yaw=yaw_s, device="cuda:0")
            c_p, s_p = math.cos(yaw_pick), math.sin(yaw_pick)
            g_off_xy = np.array([c_p * grasp_shift_x, s_p * grasp_shift_x, 0.0])

            wps = [
                FrankaWaypoint("hover_xlr", lambda c, go=g_off_xy: obj_pos(c, "xlr") + go + np.array([0, 0, 0.11]), rot_pick, 0.038, max_steps=42),
                FrankaWaypoint("descend_xlr", lambda c, go=g_off_xy: np.array([obj_pos(c, "xlr")[0] + go[0], obj_pos(c, "xlr")[1] + go[1], 0.023]), rot_pick, 0.038, tol=0.010, max_steps=38, speed=0.012),
                FrankaWaypoint("grasp_xlr", lambda c, go=g_off_xy: np.array([obj_pos(c, "xlr")[0] + go[0], obj_pos(c, "xlr")[1] + go[1], 0.023]), rot_pick, 0.0085, dwell=14, max_steps=22, speed=0.006, on_enter=lambda c: c.emit(0.008, "grip_xlr")),
                FrankaWaypoint("lift_rotate_15deg", sock_entry + np.array([0, 0, 0.05]), rot_dock, 0.0085, tol=0.014, ori_tol=0.06, dwell=6, max_steps=55, speed=0.012, ori_weight=0.65),
                FrankaWaypoint("approach_shroud", sock_entry, rot_dock, 0.0085, tol=0.010, ori_tol=0.06, dwell=4, max_steps=38, speed=0.010, ori_weight=0.65),
                FrankaWaypoint(
                    "blind_tactile_feel", sock_feel, rot_dock, 0.0085, tol=0.010, dwell=4, max_steps=30, speed=0.007, ori_weight=0.60,
                    on_enter=lambda c: c.emit(0.012, "shroud_rim_contact"),
                    on_step=lambda c, _k: setattr(c, "custom_activity", 0.50),
                ),
                FrankaWaypoint("align_axis", sock_align, rot_dock, 0.0085, tol=0.007, dwell=4, max_steps=24, speed=0.006, ori_weight=0.60),
                FrankaWaypoint(
                    "dock_and_latch_click", sock_dock, rot_dock, 0.0085, tol=0.010, dwell=8, max_steps=56, speed=0.006, ori_weight=0.60,
                    on_step=lambda c, _k: setattr(c, "custom_activity", 0.70),
                    on_exit=lambda c: c.emit(0.032, "xlr_latch_lock_click"),
                ),
                FrankaWaypoint("release_xlr", sock_dock, rot_dock, 0.038, dwell=10, max_steps=16, speed=0.006),
                FrankaWaypoint("retract", sock_entry + np.array([-0.04, 0, 0.12]), rot_dock, 0.038, dwell=12, max_steps=38, speed=0.015),
            ]
            controller = FrankaWaypointController(wps)

            buf_scene, buf_wrist, buf_pc = [], [], []
            buf_tl, buf_tr, buf_tdl, buf_tdr = [], [], [], []
            buf_jf, buf_act = [], []
            times, forces_tot, speeds, activities = [], [], [], []
            prev_xlr_p = obj_pos(ctx, "xlr").copy()
            best_tac_snap = None
            best_tac_sc = -1.0
            last_pc_512 = None
            last_snap_t = None

            for step in range(total_steps):
                ctx.step_idx = step
                ctx.time_s = step / float(control_hz)
                ctx.custom_activity = 0.0
                controller.step(ctx)
                scene.write_data_to_sim()

                f_scar, f_tbl, f_fin = 0.0, 0.0, 0.0
                for sub in range(decimation):
                    sim.step(render=(sub == decimation - 1))
                    scene.update(sim_dt)
                    v_s = float(pm_scarlett.read().max().item())
                    v_t = float(pm_table.read().max().item())
                    v_f = float(pm_finger.read().max().item())
                    if math.isfinite(v_s) and v_s > f_scar:
                        f_scar = v_s
                    if math.isfinite(v_t) and v_t > f_tbl:
                        f_tbl = v_t
                    if math.isfinite(v_f) and v_f > f_fin:
                        f_fin = v_f

                cur_p = obj_pos(ctx, "xlr")
                sp = float(np.linalg.norm(cur_p - prev_xlr_p) * control_hz)
                prev_xlr_p = cur_p.copy()

                hd_rgb = scene["camera_scene"].data.output["rgb"][0][..., :3].detach().cpu().numpy()
                if hd_rgb.dtype != np.uint8:
                    hd_rgb = np.clip(hd_rgb * 255.0, 0, 255).astype(np.uint8)
                sc_rgb = hd_rgb[::2, ::2].copy()  # (240, 320, 3)

                # Project active XLR + gripper midpoint into 640x480 HD frame for dynamic gripper-following close-up!
                focus_w = cur_p + np.array([0.0, 0.0, 0.025])
                d_cam = pc_sensor.R_c2w.T @ (focus_w - pc_sensor.eye)
                zc = max(0.15, float(-d_cam[2]))
                fx_hd = 0.5 * 640.0 / math.tan(math.radians(cam_fov) * 0.5)
                cx_u = int(np.clip(320.0 + fx_hd * (d_cam[0] / zc), 100, 540))
                cy_v = int(np.clip(240.0 - fx_hd * (d_cam[1] / zc), 75, 405))
                crop_hd = hd_rgb[cy_v - 75 : cy_v + 75, cx_u - 100 : cx_u + 100]  # (150, 200, 3) native HD crop
                wr_rgb = np.asarray(Image.fromarray(crop_hd).resize((320, 240), Image.Resampling.BILINEAR), dtype=np.uint8)

                if ep_i == 0:
                    mp4_writer.write(np.concatenate([sc_rgb, wr_rgb], axis=1))

                f_peak = max(f_fin, f_scar)
                if step % 2 == 0 or last_pc_512 is None:
                    model_n = sim.physics_manager.get_model()
                    state_n = sim.physics_manager.get_state_0()
                    cap_pc = pc_sensor.capture(model_n, state_n, sc_rgb)
                    last_pc_512 = fast_gpu_fps_512(cap_pc["points_xyz"], cap_pc["points_rgb"], device)
                    last_snap_t = gs_sensor.read(model_n, state_n, scene, force_n=f_peak)
                pc_512 = last_pc_512
                snap_t = last_snap_t
                if ep_i == 0 and step % 2 == 0:
                    sc_t = max(snap_t["left"]["peak_mm"], snap_t["right"]["peak_mm"]) * 10.0 + 0.1 * f_peak
                    if sc_t > best_tac_sc:
                        best_tac_sc = sc_t
                        best_tac_snap = snap_t
                        Image.fromarray(np.concatenate([sc_rgb, wr_rgb], axis=1)).save(vis_dir / "ep0_dual_camera_keyframe.png")

                buf_scene.append(sc_rgb)
                buf_wrist.append(wr_rgb)
                buf_pc.append(pc_512)
                buf_tl.append(snap_t["left"]["rgb"])
                buf_tr.append(snap_t["right"]["rgb"])
                buf_tdl.append((snap_t["left"]["indent_mm"] * 1e-3)[..., None].astype(np.float32))
                buf_tdr.append((snap_t["right"]["indent_mm"] * 1e-3)[..., None].astype(np.float32))
                buf_jf.append(np.array([f_fin, f_scar, f_tbl, sp * 10.0, ctx.custom_activity * 10.0, 0.0], dtype=np.float32))
                q_arm = art.data.joint_pos[0, :8].detach().cpu().numpy().astype(np.float32)
                buf_act.append(q_arm)

                times.append(ctx.time_s)
                forces_tot.append(max(f_scar, f_tbl, f_fin * 0.35))
                speeds.append(sp if sp > 0.010 else 0.0)
                activities.append(max(ctx.custom_activity, 0.35 if (f_scar > 0.8 and sp > 0.015) else 0.0))

            if ep_i == 0 and best_tac_snap is not None:
                gs_sensor.render_tactile_panel(best_tac_snap, vis_dir / "ep0_tactile_128_panel.png", title="omni_01_scarlett_xlr (128x128)")

            # Synthesize authentic 48 kHz metal_2 physical contact audio for this episode!
            times_a = np.asarray(times, dtype=np.float64)
            forces_a = np.asarray(forces_tot, dtype=np.float64)
            speeds_a = np.asarray(speeds, dtype=np.float64)
            act_a = np.asarray(activities, dtype=np.float64)
            impulses = list(ctx.custom_events)
            df = np.diff(forces_a, prepend=0.0)
            last_t = -1.0
            for idx in range(4, len(df)):
                if df[idx] > 1.8 and (speeds_a[idx] > 0.02 or forces_a[idx - 1] < 0.3):
                    if times_a[idx] - last_t >= 0.12:
                        impulses.append((float(times_a[idx]), float(min(0.08, max(0.003, 0.002 * df[idx]))), "impact"))
                        last_t = float(times_a[idx])
            impulses.sort(key=lambda x: x[0])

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
                SynthesisConfig(material="metal_2", mechanism="impact", seed=1000 + ep_i, mass_kg=0.12, damping_scale=1.6, source_gain=1.2, shaker_preset=11, texture_cutoff_hz=12000.0),
            )
            wave_48k = np.concatenate([synth.push(energy[k : k + 4800], inputs[k : k + 4800]) for k in range(0, n_samples, 4800)])
            synth.close()
            mel_arr = waveform_to_causal_logmel(wave_48k, total_steps)

            final_p = obj_pos(ctx, "xlr")
            xy_err = float(np.linalg.norm(final_p[:2] - dock_center[:2]))
            ok = bool((xy_err < 0.060) and (0.008 < final_p[2] < 0.050))

            grp = hf.create_group(f"episode_{ep_i:04d}")
            grp.create_dataset("action", data=np.stack(buf_act))
            grp.create_dataset("observation.images.scene", data=np.stack(buf_scene))
            grp.create_dataset("observation.images.wrist", data=np.stack(buf_wrist))
            grp.create_dataset("observation.sensors/pointcloud_fused:workspace/values", data=np.stack(buf_pc))
            grp.create_dataset("observation.sensors/tactile:pad_left/values", data=np.stack(buf_tl))
            grp.create_dataset("observation.sensors/tactile:pad_right/values", data=np.stack(buf_tr))
            grp.create_dataset("observation.sensors/tactile_depth:pad_left/values", data=np.stack(buf_tdl))
            grp.create_dataset("observation.sensors/tactile_depth:pad_right/values", data=np.stack(buf_tdr))
            grp.create_dataset("observation.sensors/force:jaw_6d/values", data=np.stack(buf_jf))
            grp.create_dataset("observation.sensors/audio:mic/values", data=mel_arr)
            grp.attrs["meta"] = json.dumps({"index": ep_i, "length": total_steps, "success": ok, "xy_err_m": round(xy_err, 4), "task": "omni_01_scarlett_xlr"})

            ep_summaries.append({"episode": ep_i, "success": ok, "xy_err_m": round(xy_err, 4), "impulses": len(impulses), "elapsed_s": round(time.monotonic() - t_ep0, 1)})
            print(f"[omni01 ep {ep_i}/7] success={ok} xy_err={xy_err*1000:.1f}mm impulses={len(impulses)} elapsed={ep_summaries[-1]['elapsed_s']}s", flush=True)

    mp4_writer.close()
    (out_dir / "summary.json").write_text(json.dumps({"episodes": ep_summaries, "h5": str(h5_path)}, indent=2))
    sim.clear_instance()
    print("OMNI01_COLLECTION_DONE")


if __name__ == "__main__":
    main()
